//! Live PICA200 command-list executor, vertex-shader interpreter, TEV rasterizer,
//! and GX `DISPLAY_TRANSFER` / LCD framebuffer converter.

use crate::dvlb::float24_to_f32;
use crate::gpu_vulkan::{
    GpuVertex, PipelineKey, ReadbackTag, StencilDynState, TevGpuUniforms, TexKey, VulkanGpuRenderer,
};
use crate::regs::{PicaCmdHeader, PicaState};
use crate::texture::{decode_texture_rgba8, morton_index, TextureFormat};

/// Fast non-cryptographic 64-bit hash to avoid redundant CPU texture decoding & GPU re-uploads.
#[inline]
fn fast_tex_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let step = (bytes.len() / 512).max(1);
    let mut i = 0;
    while i < bytes.len() {
        let w = if i + 8 <= bytes.len() {
            let v = u64::from_le_bytes([
                bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
                bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
            ]);
            i += 8 * step;
            v
        } else {
            let v = bytes[i] as u64;
            i += 1;
            v
        };
        h ^= w;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Convert a 3DS physical address (as stored in PICA200 registers) to a guest virtual address.
#[inline]
pub fn paddr_to_va(paddr: u32) -> Option<u32> {
    if (0x1800_0000..0x1860_0000).contains(&paddr) {
        Some(paddr + 0x0700_0000) // VRAM -> 0x1F00_0000..0x1F60_0000
    } else if (0x2000_0000..0x2800_0000).contains(&paddr) {
        Some(paddr - 0x0C00_0000) // FCRAM -> 0x1400_0000..0x1C00_0000
    } else if (0x1FF0_0000..0x1FF8_0000).contains(&paddr) {
        Some(paddr) // DSP RAM
    } else {
        None
    }
}

#[inline]
fn expand_5(v: u32) -> u8 {
    (((v & 0x1F) << 3) | ((v & 0x1F) >> 2)) as u8
}
#[inline]
fn expand_6(v: u32) -> u8 {
    (((v & 0x3F) << 2) | ((v & 0x3F) >> 4)) as u8
}
#[inline]
fn expand_4(v: u32) -> u8 {
    (((v & 0xF) << 4) | (v & 0xF)) as u8
}

#[inline]
fn read_tex_fmt(raw: u32) -> TextureFormat {
    match raw & 0xF {
        0 => TextureFormat::Rgba8,
        1 => TextureFormat::Rgb8,
        2 => TextureFormat::Rgba5551,
        3 => TextureFormat::Rgb565,
        4 => TextureFormat::Rgba4,
        5 => TextureFormat::Ia8,
        6 => TextureFormat::Hilo8,
        7 => TextureFormat::I8,
        8 => TextureFormat::A8,
        9 => TextureFormat::Ia4,
        10 => TextureFormat::I4,
        11 => TextureFormat::A4,
        12 => TextureFormat::Etc1,
        _ => TextureFormat::Etc1A4,
    }
}

/// Persistent register/primitive state across invocations of a single PICA200 shader draw.
/// Geometry shaders (e.g. MK7's `SPBD` stripe/ribbon shader `hash_02814728`) rely on `temp` (`r0..r15`)
/// and the 3-slot `gs_vtx` buffer persisting across vertices within a draw call.
struct ShaderExecState {
    temp: [[f32; 4]; 16],
    gs_vtx: [[[f32; 4]; 16]; 3],
    gs_vtx_id: usize,
    gs_prim_emit: bool,
    gs_winding: bool,
}

impl ShaderExecState {
    fn new() -> Self {
        Self {
            temp: [[0.0; 4]; 16],
            gs_vtx: [[[0.0, 0.0, 0.0, 1.0]; 16]; 3],
            gs_vtx_id: 0,
            gs_prim_emit: false,
            gs_winding: false,
        }
    }
}

/// Pre-decoded PICA200 vertex shader instruction to eliminate per-vertex bit-unpacking & table lookups.
#[derive(Clone, Copy, Default)]
struct DecodedVsInsn {
    op: u8,
    dest: u8,
    mask: u8,
    idx_mode: u8,
    s1: u8,
    s1_swz: u8,
    s1_neg: bool,
    s2: u8,
    s2_swz: u8,
    s2_neg: bool,
    s3: u8,
    s3_swz: u8,
    s3_neg: bool,
    dst_pc: u16,
    cnt: u16,
    cond_bits: u8,
}

fn decode_shader_table(code: &[u32; 512], op_descs: &[u32; 128], out: &mut [DecodedVsInsn; 512]) {
    for pc in 0..512 {
        let insn = code[pc];
        let op = ((insn >> 26) & 0x3F) as u8;
        out[pc] = if op >= 0x30 {
            let m_op = op_descs[(insn & 0x1F) as usize];
            let (s2, s3, idx_mode_s2, idx_mode_s3) = if op < 0x38 {
                (((insn >> 12) & 0x1F) as u8, ((insn >> 5) & 0x7F) as u8, 0u8, ((insn >> 22) & 3) as u8)
            } else {
                (((insn >> 10) & 0x7F) as u8, ((insn >> 5) & 0x1F) as u8, ((insn >> 22) & 3) as u8, 0u8)
            };
            DecodedVsInsn {
                op,
                dest: ((insn >> 24) & 0x1F) as u8,
                mask: (m_op & 0xF) as u8,
                idx_mode: idx_mode_s2 | (idx_mode_s3 << 4),
                s1: ((insn >> 17) & 0x1F) as u8,
                s1_swz: ((m_op >> 5) & 0xFF) as u8,
                s1_neg: ((m_op >> 4) & 1) != 0,
                s2,
                s2_swz: ((m_op >> 14) & 0xFF) as u8,
                s2_neg: ((m_op >> 13) & 1) != 0,
                s3,
                s3_swz: ((m_op >> 23) & 0xFF) as u8,
                s3_neg: ((m_op >> 22) & 1) != 0,
                dst_pc: 0,
                cnt: 0,
                cond_bits: 0,
            }
        } else {
            let op_desc = op_descs[(insn & 0x7F) as usize];
            // PICA200 Format 1i (`0x18..=0x1B`: DPHI, DSTI, SGEI, SLTI) uses a 5-bit src1 and 7-bit src2.
            let (s1, s2) = if (0x18..=0x1B).contains(&op) {
                (((insn >> 14) & 0x1F) as u8, ((insn >> 7) & 0x7F) as u8)
            } else {
                (((insn >> 12) & 0x7F) as u8, ((insn >> 7) & 0x1F) as u8)
            };
            DecodedVsInsn {
                op,
                dest: ((insn >> 21) & 0x1F) as u8,
                mask: (op_desc & 0xF) as u8,
                idx_mode: ((insn >> 19) & 3) as u8,
                s1,
                s1_swz: ((op_desc >> 5) & 0xFF) as u8,
                s1_neg: ((op_desc >> 4) & 1) != 0,
                s2,
                s2_swz: ((op_desc >> 14) & 0xFF) as u8,
                s2_neg: ((op_desc >> 13) & 1) != 0,
                s3: 0,
                s3_swz: 0,
                s3_neg: false,
                dst_pc: ((insn >> 10) & 0xFFF) as u16,
                cnt: (insn & 0xFF) as u16,
                cond_bits: ((insn >> 21) & 0x3F) as u8,
            }
        };
    }
}

/// Complete PICA200 rasterizer state (register file + uploaded VS program/uniforms + latest LCD snapshots).
pub struct PicaRasterizer {
    pub regs: PicaState,
    pub vs_code: [u32; 512],
    pub vs_code_idx: usize,
    pub vs_op_descs: [u32; 128],
    pub vs_op_idx: usize,
    vs_decoded: [DecodedVsInsn; 512],
    vs_dirty: bool,
    pub vs_floats: [[f32; 4]; 96],
    pub vs_float_idx: usize,
    pub vs_float_f32_mode: bool,
    pub vs_float_buf: [u32; 4],
    pub vs_float_buf_len: usize,
    /// PICA200 Geometry Shader program memory, operand descriptors, and float uniforms (`0x280..0x2AD`).
    pub gs_code: [u32; 512],
    pub gs_code_idx: usize,
    pub gs_op_descs: [u32; 128],
    pub gs_op_idx: usize,
    gs_decoded: [DecodedVsInsn; 512],
    gs_dirty: bool,
    pub gs_floats: [[f32; 4]; 96],
    pub gs_float_idx: usize,
    pub gs_float_f32_mode: bool,
    pub gs_float_buf: [u32; 4],
    pub gs_float_buf_len: usize,
    pub fixed_attrs: [[f32; 4]; 16],
    pub fixed_attr_idx: usize,
    pub fixed_attr_buf: [u32; 3],
    pub fixed_attr_buf_len: usize,
    /// Optional hardware Vulkan 1.2 GPU renderer (runs 6-stage TEV on the GPU instead of CPU).
    pub vk_gpu: Option<VulkanGpuRenderer>,
    /// Reusable per-draw vertex buffer to avoid heap allocation on every draw call.
    gpu_verts_buf: Vec<GpuVertex>,
    /// Reusable primitive assembly buffer for TriangleStrip / TriangleFan draws.
    tri_asm_buf: Vec<GpuVertex>,
    /// Reusable generation-stamped post-transform vertex cache (avoids 24 KB memset per draw).
    vc_tag: Box<[u64; 1024]>,
    vc_val: Box<[GpuVertex; 1024]>,
    vc_gen: u64,
    /// Decoded texture cache keyed by `(paddr, width, height, fmt)` -> `(last_gen, content_hash, rgba8)`.
    tex_cache: std::collections::HashMap<(u32, u16, u16, u8), (u64, u64, Vec<u8>)>,
    pub tex_gen: u64,
    /// Optional shared live flags toggled from the F1 ImGui settings overlay.
    pub skip_right_eye_enabled: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    pub tex3d_linear_enabled: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    pub render_scale_setting: Option<std::sync::Arc<std::sync::atomic::AtomicU32>>,
    /// Optional custom PNG texture dumper / hot-reloadable replacement pack.
    pub tex_pack: Option<std::sync::Arc<std::sync::Mutex<crate::texpack::TexturePack>>>,
    pub tex_pack_reload: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Latest un-rotated `RGBA8` screen snapshots ready for SDL2 upload.
    pub top_rgba: Vec<u8>,
    pub bottom_rgba: Vec<u8>,
    pub top_size: (u32, u32),
    pub bottom_size: (u32, u32),
    pub top_dirty: bool,
    pub bottom_dirty: bool,
    pub frames_transferred: u64,
    pub pixels_drawn: u64,
    saw_top_right: bool,
    skip_right_eye_pass: bool,
}

impl Default for PicaRasterizer {
    fn default() -> Self {
        Self::new()
    }
}

impl PicaRasterizer {
    pub fn new() -> Self {
        Self {
            regs: PicaState::default(),
            vs_code: [0; 512],
            vs_code_idx: 0,
            vs_op_descs: [0; 128],
            vs_op_idx: 0,
            vs_decoded: [DecodedVsInsn::default(); 512],
            vs_dirty: true,
            vs_floats: [[0.0; 4]; 96],
            vs_float_idx: 0,
            vs_float_f32_mode: false,
            vs_float_buf: [0; 4],
            vs_float_buf_len: 0,
            gs_code: [0; 512],
            gs_code_idx: 0,
            gs_op_descs: [0; 128],
            gs_op_idx: 0,
            gs_decoded: [DecodedVsInsn::default(); 512],
            gs_dirty: true,
            gs_floats: [[0.0; 4]; 96],
            gs_float_idx: 0,
            gs_float_f32_mode: false,
            gs_float_buf: [0; 4],
            gs_float_buf_len: 0,
            fixed_attrs: [[0.0, 0.0, 0.0, 1.0]; 16],
            fixed_attr_idx: 0,
            fixed_attr_buf: [0; 3],
            fixed_attr_buf_len: 0,
            vk_gpu: None,
            gpu_verts_buf: Vec::with_capacity(4096),
            tri_asm_buf: Vec::with_capacity(4096),
            vc_tag: vec![0u64; 1024].into_boxed_slice().try_into().unwrap(),
            vc_val: vec![GpuVertex::default(); 1024].into_boxed_slice().try_into().unwrap(),
            vc_gen: 1,
            tex_cache: std::collections::HashMap::new(),
            tex_gen: 0,
            skip_right_eye_enabled: None,
            tex3d_linear_enabled: None,
            render_scale_setting: None,
            tex_pack: None,
            tex_pack_reload: None,
            top_rgba: vec![0; 400 * 240 * 4],
            bottom_rgba: vec![0; 320 * 240 * 4],
            top_size: (400, 240),
            bottom_size: (320, 240),
            top_dirty: false,
            bottom_dirty: false,
            frames_transferred: 0,
            pixels_drawn: 0,
            saw_top_right: false,
            skip_right_eye_pass: false,
        }
    }

    /// Execute a PICA200 command list with live access to guest memory for vertex buffers,
    /// textures, and color/depth render targets.
    ///
    /// # Safety
    /// `mem_base` must point to the 4 GiB guest virtual address space backing.
    pub unsafe fn execute_command_list(&mut self, mem_base: *mut u8, list_bytes: &[u8]) {
        self.tex_gen = self.tex_gen.wrapping_add(1);
        let mut budget = 524_288usize;
        let mut max_depth = 0usize;
        self.execute_command_list_iter(mem_base, list_bytes, &mut budget, &mut max_depth);
    }

    /// Execute a PICA200 command list using an explicit stack so deeply chained
    /// `GPUREG_CMDBUF_JUMP` (0x23C/0x23D) lists never overflow or drop trailing draws.
    unsafe fn execute_command_list_iter(
        &mut self,
        mem_base: *mut u8,
        initial: &[u8],
        budget: &mut usize,
        max_depth: &mut usize,
    ) {
        let mut stack: Vec<(&[u8], usize)> = Vec::with_capacity(64);
        stack.push((initial, 0));
        while let Some((list_bytes, mut i)) = stack.pop() {
            if stack.len() > *max_depth {
                *max_depth = stack.len();
            }
            let word_count = list_bytes.len() / 4;
            while i + 1 < word_count && *budget > 0 {
                *budget -= 1;
                let p0 = u32::from_le_bytes([
                    list_bytes[i * 4],
                    list_bytes[i * 4 + 1],
                    list_bytes[i * 4 + 2],
                    list_bytes[i * 4 + 3],
                ]);
                let hw = u32::from_le_bytes([
                    list_bytes[(i + 1) * 4],
                    list_bytes[(i + 1) * 4 + 1],
                    list_bytes[(i + 1) * 4 + 2],
                    list_bytes[(i + 1) * 4 + 3],
                ]);
                let hdr = PicaCmdHeader::from_u32(hw);
                i += 2;
                let mut jump_sub: Option<&[u8]> = None;
                if let Some(sub) = self.write_reg(mem_base, hdr.reg_id, p0, hdr.mask) {
                    jump_sub = Some(sub);
                }
                for e in 0..hdr.extra_params {
                    if i >= word_count || *budget == 0 {
                        break;
                    }
                    *budget -= 1;
                    let val = u32::from_le_bytes([
                        list_bytes[i * 4],
                        list_bytes[i * 4 + 1],
                        list_bytes[i * 4 + 2],
                        list_bytes[i * 4 + 3],
                    ]);
                    let reg = if hdr.consecutive {
                        hdr.reg_id.wrapping_add(1 + e)
                    } else {
                        hdr.reg_id
                    };
                    if let Some(sub) = self.write_reg(mem_base, reg, val, hdr.mask) {
                        jump_sub = Some(sub);
                    }
                    i += 1;
                }
                if (i & 1) != 0 {
                    i += 1;
                }
                if let Some(sub) = jump_sub {
                    if stack.len() < 1024 {
                        // Tail-call optimize when caller has no remaining commands to keep stack tiny.
                        if i + 1 < word_count {
                            stack.push((list_bytes, i));
                        }
                        stack.push((sub, 0));
                        break;
                    }
                }
            }
        }
    }

    unsafe fn write_reg<'a>(
        &mut self,
        mem_base: *mut u8,
        reg: u16,
        value: u32,
        mask: u8,
    ) -> Option<&'a [u8]> {
        let idx = reg as usize;
        if idx >= self.regs.regs.len() {
            return None;
        }
        let mut byte_mask = 0u32;
        for b in 0..4 {
            if (mask & (1 << b)) != 0 {
                byte_mask |= 0xFF << (b * 8);
            }
        }
        self.regs.regs[idx] = (self.regs.regs[idx] & !byte_mask) | (value & byte_mask);

        match reg {
            // GS float uniform config/data (`0x290..0x298`)
            0x290 => {
                self.gs_float_f32_mode = (value & 0x8000_0000) != 0;
                self.gs_float_idx = (value & 0x7F) as usize;
                self.gs_float_buf_len = 0;
            }
            0x291..=0x298 => {
                self.gs_float_buf[self.gs_float_buf_len] = value;
                self.gs_float_buf_len += 1;
                if self.gs_float_f32_mode && self.gs_float_buf_len == 4 {
                    if self.gs_float_idx < 96 {
                        self.gs_floats[self.gs_float_idx] = [
                            f32::from_bits(self.gs_float_buf[3]),
                            f32::from_bits(self.gs_float_buf[2]),
                            f32::from_bits(self.gs_float_buf[1]),
                            f32::from_bits(self.gs_float_buf[0]),
                        ];
                    }
                    self.gs_float_idx = (self.gs_float_idx + 1).min(96);
                    self.gs_float_buf_len = 0;
                } else if !self.gs_float_f32_mode && self.gs_float_buf_len == 3 {
                    let b0 = self.gs_float_buf[0];
                    let b1 = self.gs_float_buf[1];
                    let b2 = self.gs_float_buf[2];
                    let w = float24_to_f32((b0 >> 8) & 0x00FF_FFFF);
                    let z = float24_to_f32(((b0 & 0xFF) << 16) | (b1 >> 16));
                    let y = float24_to_f32(((b1 & 0xFFFF) << 8) | (b2 >> 24));
                    let x = float24_to_f32(b2 & 0x00FF_FFFF);
                    if self.gs_float_idx < 96 {
                        self.gs_floats[self.gs_float_idx] = [x, y, z, w];
                    }
                    self.gs_float_idx = (self.gs_float_idx + 1).min(96);
                    self.gs_float_buf_len = 0;
                }
            }
            // GS program memory (`0x29B..0x2A3`)
            0x29B => self.gs_code_idx = (value & 0x1FF) as usize,
            0x29C..=0x2A3 => {
                if self.gs_code_idx < 512 {
                    self.gs_code[self.gs_code_idx] = value;
                    self.gs_dirty = true;
                }
                self.gs_code_idx = (self.gs_code_idx + 1).min(512);
            }
            // GS operand descriptors (`0x2A5..0x2AD`)
            0x2A5 => self.gs_op_idx = (value & 0x7F) as usize,
            0x2A6..=0x2AD => {
                if self.gs_op_idx < 128 {
                    self.gs_op_descs[self.gs_op_idx] = value;
                    self.gs_dirty = true;
                }
                self.gs_op_idx = (self.gs_op_idx + 1).min(128);
            }
            // VS float uniform config/data
            0x2C0 => {
                self.vs_float_f32_mode = (value & 0x8000_0000) != 0;
                self.vs_float_idx = (value & 0x7F) as usize;
                self.vs_float_buf_len = 0;
            }
            0x2C1..=0x2C8 => {
                self.vs_float_buf[self.vs_float_buf_len] = value;
                self.vs_float_buf_len += 1;
                if self.vs_float_f32_mode && self.vs_float_buf_len == 4 {
                    if self.vs_float_idx < 96 {
                        self.vs_floats[self.vs_float_idx] = [
                            f32::from_bits(self.vs_float_buf[3]),
                            f32::from_bits(self.vs_float_buf[2]),
                            f32::from_bits(self.vs_float_buf[1]),
                            f32::from_bits(self.vs_float_buf[0]),
                        ];
                    }
                    self.vs_float_idx = (self.vs_float_idx + 1).min(96);
                    self.vs_float_buf_len = 0;
                } else if !self.vs_float_f32_mode && self.vs_float_buf_len == 3 {
                    // PICA200 packed 4x float24 arrives MSB-first: W, Z, Y, X.
                    let b0 = self.vs_float_buf[0];
                    let b1 = self.vs_float_buf[1];
                    let b2 = self.vs_float_buf[2];
                    let w = float24_to_f32((b0 >> 8) & 0x00FF_FFFF);
                    let z = float24_to_f32(((b0 & 0xFF) << 16) | (b1 >> 16));
                    let y = float24_to_f32(((b1 & 0xFFFF) << 8) | (b2 >> 24));
                    let x = float24_to_f32(b2 & 0x00FF_FFFF);
                    if self.vs_float_idx < 96 {
                        self.vs_floats[self.vs_float_idx] = [x, y, z, w];
                    }
                    self.vs_float_idx = (self.vs_float_idx + 1).min(96);
                    self.vs_float_buf_len = 0;
                }
            }
            // VS program memory
            0x2CB => self.vs_code_idx = (value & 0x1FF) as usize,
            0x2CC..=0x2D3 => {
                if self.vs_code_idx < 512 {
                    self.vs_code[self.vs_code_idx] = value;
                    self.vs_dirty = true;
                }
                self.vs_code_idx = (self.vs_code_idx + 1).min(512);
            }
            // VS operand descriptors (swizzle table)
            0x2D5 => self.vs_op_idx = (value & 0x7F) as usize,
            0x2D6..=0x2DD => {
                if self.vs_op_idx < 128 {
                    self.vs_op_descs[self.vs_op_idx] = value;
                    self.vs_dirty = true;
                }
                self.vs_op_idx = (self.vs_op_idx + 1).min(128);
            }
            // Fixed vertex attribute queue
            0x232 => {
                self.fixed_attr_idx = (value & 0xF) as usize;
                self.fixed_attr_buf_len = 0;
            }
            0x233..=0x235 => {
                self.fixed_attr_buf[self.fixed_attr_buf_len] = value;
                self.fixed_attr_buf_len += 1;
                if self.fixed_attr_buf_len == 3 {
                    let b0 = self.fixed_attr_buf[0];
                    let b1 = self.fixed_attr_buf[1];
                    let b2 = self.fixed_attr_buf[2];
                    let w = float24_to_f32((b0 >> 8) & 0x00FF_FFFF);
                    let z = float24_to_f32(((b0 & 0xFF) << 16) | (b1 >> 16));
                    let y = float24_to_f32(((b1 & 0xFFFF) << 8) | (b2 >> 24));
                    let x = float24_to_f32(b2 & 0x00FF_FFFF);
                    if self.fixed_attr_idx < 16 {
                        self.fixed_attrs[self.fixed_attr_idx] = [x, y, z, w];
                    }
                    self.fixed_attr_buf_len = 0;
                }
            }
            // GPUREG_CMDBUF_JUMP0 (0x23C) / JUMP1 (0x23D) — nested PICA200 sub-command buffers!
            0x23C if mask != 0 && value != 0 => {
                let sz_bytes = ((self.regs.regs[0x238] & 0x00FF_FFFF) as usize) * 8;
                let addr_p = self.regs.regs[0x23A] << 3;
                self.regs.regs[0x238] = 0;
                if let (Some(va), true) = (paddr_to_va(addr_p), sz_bytes >= 8 && sz_bytes <= 0x10_0000) {
                    return Some(std::slice::from_raw_parts(mem_base.add(va as usize), sz_bytes));
                }
            }
            0x23D if mask != 0 && value != 0 => {
                let sz_bytes = ((self.regs.regs[0x239] & 0x00FF_FFFF) as usize) * 8;
                let addr_p = self.regs.regs[0x23B] << 3;
                self.regs.regs[0x239] = 0;
                if let (Some(va), true) = (paddr_to_va(addr_p), sz_bytes >= 8 && sz_bytes <= 0x10_0000) {
                    return Some(std::slice::from_raw_parts(mem_base.add(va as usize), sz_bytes));
                }
            }
            // GPUREG_DRAWARRAYS (0x22E) / GPUREG_DRAWELEMENTS (0x22F)
            // Real PICA200 triggers on any write to 0x22E/0x22F regardless of value;
            // MK7's SPBD particle renderer writes 0x0000_0000 to 0x22F for every batch!
            0x22E if mask != 0 => {
                self.regs.draw_calls += 1;
                self.draw(mem_base, false);
            }
            0x22F if mask != 0 => {
                self.regs.draw_calls += 1;
                self.draw(mem_base, true);
            }
            _ => {}
        }
        None
    }

    /// Execute a GX `DISPLAY_TRANSFER` (`0x03`) converting the PICA200 tiled render target
    /// into a linear 3DS LCD framebuffer and refreshing our live `RGBA8` screen snapshots.
    ///
    /// # Safety
    /// Guest addresses referenced by `src`/`dst` must be mapped RW if non-zero.
    pub unsafe fn display_transfer(
        &mut self,
        mem_base: *mut u8,
        src_va: u32,
        dst_va: u32,
        in_dim: u32,
        out_dim: u32,
        flags: u32,
    ) {
        let in_w = (in_dim & 0xFFFF) as usize;
        let in_h = (in_dim >> 16) as usize;
        let out_w = (out_dim & 0xFFFF) as usize;
        let out_h = (out_dim >> 16) as usize;
        if src_va == 0 || dst_va == 0 || in_w == 0 || in_h == 0 || out_w == 0 || out_h == 0 {
            return;
        }
        let in_fmt = (flags >> 8) & 7;
        let out_fmt = (flags >> 12) & 7;
        let bpp = |f: u32| -> usize {
            match f {
                0 => 4, // RGBA8
                1 => 3, // RGB8
                _ => 2, // RGB565 / RGB5A1 / RGBA4
            }
        };
        let in_bpp = bpp(in_fmt);
        let out_bpp = bpp(out_fmt);
        let flip_v = (flags & 1) != 0;
        let is_linear_src = (flags & 2) != 0;
        let copy_w = in_w.min(out_w).min(512);
        let copy_h = in_h.min(out_h).min(512);
        let tiles_x = in_w.div_ceil(8);

        let mut gpu_used = false;
        if let Some(gpu) = self.vk_gpu.as_mut() {
            // Skip GPU flush & readback (and arm skipping next right-eye draw pass) for discarded right-eye 3D buffer.
            let is_top_right = out_h >= 400
                && copy_w >= 240
                && matches!(dst_va, 0x1F03_4000 | 0x1F0C_4000 | 0x1F35_C000);
            if is_top_right {
                self.saw_top_right = true;
                self.skip_right_eye_pass = false;
                return;
            }
            // Fail-safe: if a bottom or top-left transfer arrives while skipping right-eye, disarm immediately.
            if self.skip_right_eye_pass {
                self.skip_right_eye_pass = false;
                self.saw_top_right = false;
            }
            if let Some(scale_atom) = self.render_scale_setting.as_ref() {
                gpu.sync_render_scale(scale_atom.load(std::sync::atomic::Ordering::Relaxed));
            }
            if let Some(rel) = self.tex_pack_reload.as_ref() {
                if rel.swap(false, std::sync::atomic::Ordering::AcqRel) {
                    if let Some(tp) = self.tex_pack.as_ref() {
                        if let Ok(mut pack) = tp.lock() {
                            pack.reload();
                        }
                    }
                    self.tex_cache.clear();
                    self.tex_gen = self.tex_gen.wrapping_add(1);
                }
            }
            if let Some((tk, row_off)) = gpu.resolve_display_source(src_va, in_w, in_h, in_bpp) {
                let s = gpu.render_scale();
                let su = s as usize;
                let is_top = out_h >= 400 && copy_w >= 240;
                let is_bot = !is_top && out_h >= 320 && copy_w >= 240;
                let rb_tag = if is_top {
                    Some(ReadbackTag {
                        is_top: true,
                        scale: s,
                        row_off: row_off * su,
                        x_pad: if in_h >= 416 && in_h <= 432 { 16 * su } else { 0 },
                        tw: tk.1 as usize * su,
                        th: tk.2 as usize * su,
                    })
                } else if is_bot {
                    Some(ReadbackTag {
                        is_top: false,
                        scale: s,
                        row_off: row_off * su,
                        x_pad: 0,
                        tw: tk.1 as usize * su,
                        th: tk.2 as usize * su,
                    })
                } else {
                    None
                };
                if gpu.flush_target_async(tk, rb_tag).is_ok() {
                    // Zero-copy drain directly from the HOST_CACHED Vulkan readback buffer (eliminates extra 11 MiB/frame memcpy at 4x).
                    let top_rgba = &mut self.top_rgba;
                    let bot_rgba = &mut self.bottom_rgba;
                    let top_size = &mut self.top_size;
                    let bot_size = &mut self.bottom_size;
                    let top_dirty = &mut self.top_dirty;
                    let bot_dirty = &mut self.bottom_dirty;
                    gpu.drain_completed_rb_zero_copy(|tag, rb| {
                        let tw = tag.tw;
                        let th = tag.th;
                        if rb.len() >= tw * th * 4 {
                            let ts = tag.scale.max(1) as usize;
                            let tw_out = (if tag.is_top { 400 } else { 320 }) * ts;
                            let th_out = 240 * ts;
                            let needed = tw_out * th_out * 4;
                            let dst_buf = if tag.is_top { &mut *top_rgba } else { &mut *bot_rgba };
                            if dst_buf.len() != needed {
                                dst_buf.resize(needed, 0);
                            }
                            let src_u32 = std::slice::from_raw_parts(rb.as_ptr() as *const u32, tw * th);
                            let dst_u32 = std::slice::from_raw_parts_mut(dst_buf.as_mut_ptr() as *mut u32, tw_out * th_out);
                            const BLK: usize = 16;
                            let base_y = tag.row_off + tag.x_pad;
                            let max_cx = tw - 1;
                            let max_cy = th - 1;
                            for sy0 in (0..th_out).step_by(BLK) {
                                let sy1 = (sy0 + BLK).min(th_out);
                                for sx0 in (0..tw_out).step_by(BLK) {
                                    let sx1 = (sx0 + BLK).min(tw_out);
                                    for sy in sy0..sy1 {
                                        let cx = sy.min(max_cx);
                                        let dst_row = (th_out - 1 - sy) * tw_out;
                                        for sx in sx0..sx1 {
                                            let cy = (base_y + sx).min(max_cy);
                                            *dst_u32.get_unchecked_mut(dst_row + sx) =
                                                *src_u32.get_unchecked(cy * tw + cx);
                                        }
                                    }
                                }
                            }
                            if tag.is_top {
                                *top_size = (tw_out as u32, th_out as u32);
                                *top_dirty = true;
                            } else {
                                *bot_size = (tw_out as u32, th_out as u32);
                                *bot_dirty = true;
                            }
                        }
                    });
                    if is_top {
                        self.frames_transferred += 1;
                        let skip_en = self
                            .skip_right_eye_enabled
                            .as_ref()
                            .map(|a| a.load(std::sync::atomic::Ordering::Relaxed))
                            .unwrap_or(true);
                        if self.saw_top_right && skip_en {
                            self.skip_right_eye_pass = true;
                        }
                        if let Some(lin_flag) = self.tex3d_linear_enabled.as_ref() {
                            gpu.sync_linear_filter(lin_flag.load(std::sync::atomic::Ordering::Relaxed));
                        }
                        gpu_used = true;
                    } else if is_bot {
                        gpu_used = true;
                    }
                }
            }
        }
        if gpu_used {
            return;
        }

        // Fallback: read from guest VRAM (CPU rasterizer or CPU/y2r-written buffers) and update guest RAM.
        let src_ptr = mem_base.add(src_va as usize);
        let dst_ptr = mem_base.add(dst_va as usize);

        let read_rgba = |x: usize, y: usize| -> [u8; 4] {
            let off = if is_linear_src {
                (y * in_w + x) * in_bpp
            } else {
                let tile_idx = (y / 8) * tiles_x + (x / 8);
                (tile_idx * 64 + morton_index(x, y)) * in_bpp
            };
            match in_fmt {
                0 => [*src_ptr.add(off + 3), *src_ptr.add(off + 2), *src_ptr.add(off + 1), *src_ptr.add(off)],
                1 => [*src_ptr.add(off + 2), *src_ptr.add(off + 1), *src_ptr.add(off), 255],
                // GX DISPLAY_TRANSFER formats: 2 = RGB565, 3 = RGB5A1 (opposite of PICA200 0x117!)
                2 => {
                    let v = std::ptr::read_unaligned(src_ptr.add(off) as *const u16) as u32;
                    [expand_5(v >> 11), expand_6(v >> 5), expand_5(v), 255]
                }
                3 => {
                    let v = std::ptr::read_unaligned(src_ptr.add(off) as *const u16) as u32;
                    [expand_5(v >> 11), expand_5(v >> 6), expand_5(v >> 1), if v & 1 != 0 { 255 } else { 0 }]
                }
                _ => {
                    let v = std::ptr::read_unaligned(src_ptr.add(off) as *const u16) as u32;
                    [expand_4(v >> 12), expand_4(v >> 8), expand_4(v >> 4), expand_4(v)]
                }
            }
        };

        // Write linear output to guest destination buffer.
        for y in 0..copy_h {
            let sy = if flip_v { copy_h - 1 - y } else { y };
            for x in 0..copy_w {
                let px = read_rgba(x, sy);
                let doff = (y * out_w + x) * out_bpp;
                match out_fmt {
                    0 => {
                        *dst_ptr.add(doff) = px[3];
                        *dst_ptr.add(doff + 1) = px[2];
                        *dst_ptr.add(doff + 2) = px[1];
                        *dst_ptr.add(doff + 3) = px[0];
                    }
                    1 => {
                        *dst_ptr.add(doff) = px[2];
                        *dst_ptr.add(doff + 1) = px[1];
                        *dst_ptr.add(doff + 2) = px[0];
                    }
                    2 => {
                        let v = (((px[0] as u16) >> 3) << 11)
                            | (((px[1] as u16) >> 2) << 5)
                            | ((px[2] as u16) >> 3);
                        std::ptr::write_unaligned(dst_ptr.add(doff) as *mut u16, v);
                    }
                    3 => {
                        let v = (((px[0] as u16) >> 3) << 11)
                            | (((px[1] as u16) >> 3) << 6)
                            | (((px[2] as u16) >> 3) << 1)
                            | u16::from(px[3] >= 128);
                        std::ptr::write_unaligned(dst_ptr.add(doff) as *mut u16, v);
                    }
                    _ => {
                        let v = (((px[0] as u16) >> 4) << 12)
                            | (((px[1] as u16) >> 4) << 8)
                            | (((px[2] as u16) >> 4) << 4)
                            | ((px[3] as u16) >> 4);
                        std::ptr::write_unaligned(dst_ptr.add(doff) as *mut u16, v);
                    }
                }
            }
        }

        // Update live un-rotated RGBA8 preview snapshot:
        // On 3DS, the top screen is 400x240 stored inside a 256x416 buffer (rows 16..416)
        // and the bottom screen is 320x240 stored as 240x320 (out_h >= 320).
        if out_h >= 400 && copy_w >= 240 {
            let is_top_right = matches!(dst_va, 0x1F03_4000 | 0x1F0C_4000 | 0x1F35_C000);
            if !is_top_right {
                if self.top_rgba.len() != 400 * 240 * 4 {
                    self.top_rgba.resize(400 * 240 * 4, 0);
                }
                let x_pad = if in_h >= 416 && in_h <= 432 { 16 } else { 0 };
                for sx in 0..400usize {
                    let src_x = (sx + x_pad).min(in_h - 1);
                    for sy in 0..240usize {
                        let px = read_rgba(sy, src_x);
                        let dst_i = ((239 - sy) * 400 + sx) * 4;
                        self.top_rgba[dst_i..dst_i + 4].copy_from_slice(&px);
                    }
                }
                self.top_size = (400, 240);
                self.top_dirty = true;
                self.frames_transferred += 1;
            }
        } else if out_h >= 320 && copy_w >= 240 {
            if self.bottom_rgba.len() != 320 * 240 * 4 {
                self.bottom_rgba.resize(320 * 240 * 4, 0);
            }
            for sx in 0..320usize {
                for sy in 0..240usize {
                    let px = read_rgba(sy, sx);
                    let dst_i = ((239 - sy) * 320 + sx) * 4;
                    self.bottom_rgba[dst_i..dst_i + 4].copy_from_slice(&px);
                }
            }
            self.bottom_size = (320, 240);
            self.bottom_dirty = true;
        }
    }

    /// Notify the hardware Vulkan renderer about a GX `MEMORY_FILL` clear.
    pub fn memory_fill(
        &mut self,
        start1: u32,
        val1: u32,
        _end1: u32,
        start2: u32,
        val2: u32,
        _end2: u32,
        ctrl: u32,
    ) {
        if let Some(gpu) = self.vk_gpu.as_mut() {
            gpu.notify_memory_fill(start1, val1, start2, val2, ctrl);
        }
    }

    /// Execute a GX `TEXTURE_COPY` (`0x04`).
    ///
    /// # Safety
    /// Guest addresses referenced by `src`/`dst` must be mapped RW if non-zero.
    pub unsafe fn texture_copy(
        &mut self,
        mem_base: *mut u8,
        src_va: u32,
        dst_va: u32,
        size: u32,
        in_dim: u32,
        out_dim: u32,
        _flags: u32,
    ) {
        if src_va == 0 || dst_va == 0 || size == 0 {
            return;
        }
        let in_w = ((in_dim & 0xFFFF) as usize).max(1);
        let in_gap = (in_dim >> 16) as usize;
        let out_w = ((out_dim & 0xFFFF) as usize).max(1);
        let out_gap = (out_dim >> 16) as usize;
        let len = (size as usize).min(0x0060_0000);
        if in_gap == 0 && out_gap == 0 {
            std::ptr::copy(mem_base.add(src_va as usize), mem_base.add(dst_va as usize), len);
        } else {
            let mut rem = len;
            let mut so = 0usize;
            let mut doff = 0usize;
            while rem > 0 {
                let row = rem.min(in_w).min(out_w);
                std::ptr::copy(
                    mem_base.add(src_va as usize + so),
                    mem_base.add(dst_va as usize + doff),
                    row,
                );
                so += in_w + in_gap;
                doff += out_w + out_gap;
                rem = rem.saturating_sub(in_w);
            }
        }
    }

    /// Rasterize the currently bound vertex array / index buffer into the active VRAM color buffer.
    unsafe fn draw(&mut self, mem_base: *mut u8, indexed: bool) {
        if self.skip_right_eye_pass && self.vk_gpu.is_some() {
            return;
        }
        if self.vs_dirty {
            self.rebuild_vs_decoded();
        }
        let gs_enabled = (self.regs.regs[0x229] & 2) != 0
            && (self.regs.regs[0x229] & 0x100) == 0
            && ((self.regs.regs[0x28A] & 0xFFF) as usize) < 512;
        if gs_enabled && self.gs_dirty {
            self.rebuild_gs_decoded();
        }
        let r = &self.regs.regs;
        let num_vtx = (r[0x228] as usize).min(8192);
        if num_vtx == 0 || (!gs_enabled && num_vtx < 3) {
            return;
        }
        let color_paddr = r[0x11D] << 3;
        let Some(color_va) = paddr_to_va(color_paddr) else {
            return;
        };
        let depth_va = paddr_to_va(r[0x11C] << 3);
        let fb_w = (r[0x11E] & 0x0FFF) as usize;
        let fb_h = (((r[0x11E] >> 12) & 0x03FF) + 1) as usize;
        if fb_w == 0 || fb_h == 0 || fb_w > 1024 || fb_h > 1024 {
            return;
        }
        let color_fmt = (r[0x117] >> 16) & 7; // 0=RGBA8, 1=RGB8, 2=RGB5A1, 3=RGB565, 4=RGBA4
        let color_bpp = match color_fmt {
            0 => 4,
            1 => 3,
            _ => 2,
        };
        let tiles_x = fb_w.div_ceil(8);

        // Viewport parameters (float24)
        let vp_w = float24_to_f32(r[0x041]);
        let vp_h = float24_to_f32(r[0x043]);
        let vp_x = (r[0x068] & 0x3FF) as f32;
        let vp_y = ((r[0x068] >> 16) & 0x3FF) as f32;
        let depth_scale = float24_to_f32(r[0x04D]);
        let depth_off = float24_to_f32(r[0x04E]);

        // Load vertex attributes
        let vtx_base_paddr = r[0x200] << 3;
        let vtx_offset = r[0x22A];
        let fmt_lo = r[0x201];
        let fmt_hi = r[0x202];
        let total_attrs = ((fmt_hi >> 28) & 0xF) as usize + 1;
        let attr_fmt = |idx: usize| -> (u32, u32) {
            let word = if idx < 8 { fmt_lo } else { fmt_hi };
            let shift = (idx & 7) * 4;
            let nib = (word >> shift) & 0xF;
            (nib & 3, ((nib >> 2) & 3) + 1) // (type: 0=i8,1=u8,2=i16,3=f32, count: 1..4)
        };

        let read_index = |i: usize| -> usize {
            if !indexed {
                return vtx_offset as usize + i;
            }
            let idx_cfg = r[0x227];
            let is_u16 = (idx_cfg & 0x8000_0000) != 0;
            let off = idx_cfg & 0x0FFF_FFFF;
            let Some(iva) = paddr_to_va(vtx_base_paddr.wrapping_add(off)) else {
                return i;
            };
            if is_u16 {
                std::ptr::read_unaligned(mem_base.add(iva as usize + i * 2) as *const u16) as usize
            } else {
                *mem_base.add(iva as usize + i) as usize
            }
        };

        // Pre-decode output semantic mapping (`0x050..0x056` + `0x04F` total output regs)
        let mut pos_reg: Option<usize> = Some(0);
        let mut col_reg: Option<usize> = None;
        let mut tex0_reg: Option<usize> = None;
        let mut tex1_reg: Option<usize> = None;
        let mut tex2_reg: Option<usize> = None;
        let num_out = ((r[0x04F] & 0x7) as usize) + 1;
        for out_i in 0..num_out.min(7) {
            let map_w = r[0x050 + out_i];
            for comp in 0..4usize {
                let sem = (map_w >> (comp * 8)) & 0x1F;
                match sem {
                    0 => pos_reg = Some(out_i),
                    8..=11 => col_reg = Some(out_i),
                    12..=13 => tex0_reg = Some(out_i),
                    14..=15 => tex1_reg = Some(out_i),
                    22..=23 => tex2_reg = Some(out_i),
                    _ => {}
                }
            }
        }

        // Check texture units 0, 1, and 2
        let tex0_enabled = (r[0x080] & 1) != 0 && (r[0x085] != 0);
        let tex1_enabled = ((r[0x080] >> 1) & 1) != 0 && (r[0x095] != 0);
        let tex2_enabled = ((r[0x080] >> 2) & 1) != 0 && (r[0x09D] != 0);
        let mut tex0_gpu_meta: Option<(TexKey, u64)> = None;
        let mut tex1_gpu_meta: Option<(TexKey, u64)> = None;
        let mut tex2_gpu_meta: Option<(TexKey, u64)> = None;
        let mut decode_unit = |paddr_reg: usize, dim_reg: usize, param_reg: usize, fmt_reg: usize| -> Option<((u32, u16, u16, u8), TexKey, u64)> {
            let paddr = r[paddr_reg] << 3;
            let dim = r[dim_reg];
            let tw = ((dim >> 16) & 0x7FF) as usize;
            let th = (dim & 0x7FF) as usize;
            let tfmt_raw = (r[fmt_reg] & 0xF) as u8;
            let (Some(tva), true) = (paddr_to_va(paddr), tw > 0 && th > 0 && tw <= 1024 && th <= 1024) else {
                return None;
            };
            let key = (paddr, tw as u16, th as u16, tfmt_raw);
            let tfmt = read_tex_fmt(tfmt_raw as u32);
            let mut out_w = tw;
            let mut out_h = th;
            let content_hash = if let Some(entry) = self.tex_cache.get(&key) {
                if entry.0 == self.tex_gen {
                    entry.1
                } else {
                    let byte_sz = match tfmt {
                        TextureFormat::Rgba8 => tw * th * 4,
                        TextureFormat::Rgb8 => tw * th * 3,
                        TextureFormat::Etc1 | TextureFormat::I4 | TextureFormat::A4 => (tw * th) / 2,
                        TextureFormat::Etc1A4 | TextureFormat::I8 | TextureFormat::A8 | TextureFormat::Ia4 => tw * th,
                        _ => tw * th * 2,
                    };
                    let slice = std::slice::from_raw_parts(mem_base.add(tva as usize), byte_sz);
                    let h = fast_tex_hash(slice);
                    if entry.1 == h {
                        self.tex_cache.get_mut(&key).unwrap().0 = self.tex_gen;
                    } else {
                        let mut rgba = decode_texture_rgba8(slice, tw, th, tfmt);
                        if let Some(tp) = self.tex_pack.as_ref() {
                            if let Ok(mut pack) = tp.lock() {
                                pack.maybe_dump(h, tw as u32, th as u32, &rgba);
                                if let Some((rw, rh, repl)) = pack.maybe_replace(h, tw as u32, th as u32) {
                                    out_w = rw as usize;
                                    out_h = rh as usize;
                                    rgba = repl.to_vec();
                                }
                            }
                        }
                        self.tex_cache.insert(key, (self.tex_gen, h, rgba));
                    }
                    h
                }
            } else {
                let byte_sz = match tfmt {
                    TextureFormat::Rgba8 => tw * th * 4,
                    TextureFormat::Rgb8 => tw * th * 3,
                    TextureFormat::Etc1 | TextureFormat::I4 | TextureFormat::A4 => (tw * th) / 2,
                    TextureFormat::Etc1A4 | TextureFormat::I8 | TextureFormat::A8 | TextureFormat::Ia4 => tw * th,
                    _ => tw * th * 2,
                };
                let slice = std::slice::from_raw_parts(mem_base.add(tva as usize), byte_sz);
                let h = fast_tex_hash(slice);
                let mut rgba = decode_texture_rgba8(slice, tw, th, tfmt);
                if let Some(tp) = self.tex_pack.as_ref() {
                    if let Ok(mut pack) = tp.lock() {
                        pack.maybe_dump(h, tw as u32, th as u32, &rgba);
                        if let Some((rw, rh, repl)) = pack.maybe_replace(h, tw as u32, th as u32) {
                            out_w = rw as usize;
                            out_h = rh as usize;
                            rgba = repl.to_vec();
                        }
                    }
                }
                if self.tex_cache.len() > 1024 {
                    let cur_gen = self.tex_gen;
                    self.tex_cache.retain(|_, (g, _, _)| *g == cur_gen);
                }
                self.tex_cache.insert(key, (self.tex_gen, h, rgba));
                h
            };
            // Derive actual texture dimensions from cached RGBA buffer so HD replacement PNGs upload properly.
            if let Some((_, _, cached_rgba)) = self.tex_cache.get(&key) {
                if cached_rgba.len() != out_w * out_h * 4 && out_w == tw && out_h == th {
                    if let Some(tp) = self.tex_pack.as_ref() {
                        if let Ok(mut pack) = tp.lock() {
                            if let Some((rw, rh, _)) = pack.maybe_replace(content_hash, tw as u32, th as u32) {
                                out_w = rw as usize;
                                out_h = rh as usize;
                            }
                        }
                    }
                }
            }
            let tparam = r[param_reg];
            let tk = TexKey {
                paddr,
                w: out_w as u16,
                h: out_h as u16,
                fmt: tfmt_raw,
                wrap_s: ((tparam >> 12) & 3) as u8,
                wrap_t: ((tparam >> 8) & 3) as u8,
            };
            Some((key, tk, content_hash))
        };
        let tex0_key = if tex0_enabled {
            decode_unit(0x085, 0x082, 0x083, 0x08E).map(|(k, tk, h)| {
                tex0_gpu_meta = Some((tk, h));
                k
            })
        } else {
            None
        };
        let tex1_key = if tex1_enabled {
            decode_unit(0x095, 0x092, 0x093, 0x096).map(|(k, tk, h)| {
                tex1_gpu_meta = Some((tk, h));
                k
            })
        } else {
            None
        };
        let tex2_key = if tex2_enabled {
            decode_unit(0x09D, 0x09A, 0x09B, 0x09E).map(|(k, tk, h)| {
                tex2_gpu_meta = Some((tk, h));
                k
            })
        } else {
            None
        };
        let tex0 = tex0_key.and_then(|key| self.tex_cache.get(&key).map(|(_, _, v)| (key.1 as usize, key.2 as usize, v.as_slice())));
        let tex1 = tex1_key.and_then(|key| self.tex_cache.get(&key).map(|(_, _, v)| (key.1 as usize, key.2 as usize, v.as_slice())));
        let tex2 = tex2_key.and_then(|key| self.tex_cache.get(&key).map(|(_, _, v)| (key.1 as usize, key.2 as usize, v.as_slice())));

        // Gather input register loader slots (`0x2BB`/`0x2BC` map loader attr -> VS input reg)
        let vs_in_lo = r[0x2BB];
        let vs_in_hi = r[0x2BC];
        let get_in_reg = |slot: usize| -> usize {
            let w = if slot < 8 { vs_in_lo } else { vs_in_hi };
            ((w >> ((slot & 7) * 4)) & 0xF) as usize
        };

        let tex2_use_uv1 = ((r[0x080] >> 13) & 1) != 0;
        #[derive(Clone, Copy)]
        struct ShadedVtx {
            sx: f32,
            sy: f32,
            sz: f32,
            _w: f32,
            inv_w: f32,
            _clip: [f32; 4],
            color: [f32; 4],
            uv: [f32; 2],
        }
        let inv_fw = 2.0 / (fb_w as f32);
        let inv_fh = 2.0 / (fb_h as f32);
        let vp_sx = vp_w * inv_fw;
        let vp_ox = (vp_x + vp_w) * inv_fw - 1.0;
        let vp_sy = -vp_h * inv_fh;
        let vp_oy = (fb_h as f32 - 1.0 - vp_y - vp_h) * inv_fh - 1.0;
        // Precompute base input registers from fixed_attrs permuted through GPUREG_VS_ATTR_IN_REG.
        let mut v_in_base = [[0.0f32, 0.0, 0.0, 1.0]; 16];
        for (s, fa) in self.fixed_attrs.iter().enumerate() {
            let dst = if s < 12 { get_in_reg(s) } else { s };
            v_in_base[dst] = *fa;
        }
        // Hoist active loader attribute descriptors outside the per-vertex loop.
        #[derive(Clone, Copy)]
        struct AttrOp {
            base_ptr: *const u8,
            stride: usize,
            rel_off: usize,
            ty: u8,
            ncomp: u8,
            dst_reg: u8,
        }
        let mut attr_ops = [AttrOp { base_ptr: std::ptr::null(), stride: 0, rel_off: 0, ty: 0, ncomp: 0, dst_reg: 0 }; 32];
        let mut attr_op_len = 0usize;
        for loader in 0..12usize {
            let lo = r[0x203 + loader * 3];
            let cfg1 = r[0x204 + loader * 3];
            let cfg2 = r[0x205 + loader * 3];
            let count = ((cfg2 >> 28) & 0xF) as usize;
            let stride = ((cfg2 >> 16) & 0xFF) as usize;
            if count == 0 || stride == 0 {
                continue;
            }
            let Some(ava) = paddr_to_va(vtx_base_paddr.wrapping_add(lo)) else {
                continue;
            };
            let base_ptr = mem_base.add(ava as usize) as *const u8;
            let mut rel_off = 0usize;
            for c in 0..count {
                let nib = if c < 8 {
                    (cfg1 >> (c * 4)) & 0xF
                } else {
                    (cfg2 >> ((c - 8) * 4)) & 0xF
                };
                if nib >= 12 {
                    rel_off += ((nib - 11) * 4) as usize;
                    continue;
                }
                let attr_idx = nib as usize;
                if attr_idx < total_attrs && attr_op_len < 32 {
                    let (ty, ncomp) = attr_fmt(attr_idx);
                    attr_ops[attr_op_len] = AttrOp {
                        base_ptr,
                        stride,
                        rel_off,
                        ty: ty as u8,
                        ncomp: ncomp as u8,
                        dst_reg: get_in_reg(attr_idx) as u8,
                    };
                    attr_op_len += 1;
                    rel_off += match ty {
                        0 | 1 => ncomp as usize,
                        2 => ncomp as usize * 2,
                        _ => ncomp as usize * 4,
                    };
                }
            }
        }
        let active_ops = &attr_ops[..attr_op_len];

        let mut verts = Vec::with_capacity(if self.vk_gpu.is_some() { 0 } else { num_vtx });
        let prim = (r[0x25E] >> 8) & 3;
        let use_vk = self.vk_gpu.is_some();
        let mut raw_gv: Vec<GpuVertex> = Vec::new();
        if use_vk {
            raw_gv = std::mem::take(&mut self.gpu_verts_buf);
            raw_gv.clear();
            raw_gv.reserve(num_vtx);
        }
        let vs_main = (r[0x2BA] & 0xFFF) as usize;
        let has_vs = self.vs_code[vs_main] != 0 || self.vs_code[vs_main.wrapping_add(1)] != 0;
        let gs_main = (r[0x28A] & 0xFFF) as usize;
        let gs_num_in = ((r[0x289] & 0xF) as usize) + 1;
        let gs_perm_lo = r[0x28B];
        let gs_perm_hi = r[0x28C];
        let gs_in_map = |slot: usize| -> usize {
            let w = if slot < 8 { gs_perm_lo } else { gs_perm_hi };
            ((w >> ((slot & 7) * 4)) & 0xF) as usize
        };
        let mut gs_state = ShaderExecState::new();
        // Generation-stamped direct-mapped post-transform vertex cache (disabled for GS draws).
        let use_vcache = use_vk && !gs_enabled && indexed && num_vtx >= 6;
        let vc_gen_bits = if use_vcache {
            self.vc_gen = self.vc_gen.wrapping_add(1);
            if self.vc_gen == 0 {
                self.vc_tag.fill(0);
                self.vc_gen = 1;
            }
            self.vc_gen << 32
        } else {
            0
        };
        for i in 0..num_vtx {
            let vidx = read_index(i);
            let slot = vidx & 1023;
            let key = vc_gen_bits | (vidx as u64);
            if use_vcache && self.vc_tag[slot] == key {
                raw_gv.push(self.vc_val[slot]);
                continue;
            }
            let mut v_in = v_in_base;
            for op in active_ops {
                let ptr = op.base_ptr.add(vidx * op.stride + op.rel_off);
                let mut val = [0.0f32, 0.0, 0.0, 1.0];
                let nc = op.ncomp as usize;
                match op.ty {
                    0 => {
                        for k in 0..nc {
                            val[k] = *ptr.add(k) as i8 as f32;
                        }
                    }
                    1 => {
                        for k in 0..nc {
                            val[k] = *ptr.add(k) as f32;
                        }
                    }
                    2 => {
                        for k in 0..nc {
                            val[k] = std::ptr::read_unaligned(ptr.add(k * 2) as *const i16) as f32;
                        }
                    }
                    _ => {
                        for k in 0..nc {
                            val[k] = f32::from_bits(std::ptr::read_unaligned(ptr.add(k * 4) as *const u32));
                        }
                    }
                }
                v_in[op.dst_reg as usize] = val;
            }

            let v_out = if has_vs {
                self.run_vertex_shader(vs_main, &v_in)
            } else {
                v_in
            };

            // Expand primitive through the PICA200 Geometry Shader when `GPUREG_GEOSTAGE_CONFIG` (0x229 bit 1) is set!
            if gs_enabled && use_vk {
                let mut gs_in = [[0.0f32, 0.0, 0.0, 1.0]; 16];
                for s in 0..gs_num_in.min(16) {
                    gs_in[gs_in_map(s)] = v_out[s];
                }
                let push_gv = |vo: &[[f32; 4]; 16], dst: &mut Vec<GpuVertex>| {
                    let pos = vo[pos_reg.unwrap_or(0)];
                    let col = col_reg.map(|c| vo[c]).unwrap_or([1.0, 1.0, 1.0, 1.0]);
                    let uv = tex0_reg.map(|t| [vo[t][0], vo[t][1]]).unwrap_or([0.0, 0.0]);
                    let uv1 = tex1_reg.map(|t| [vo[t][0], vo[t][1]]).unwrap_or(uv);
                    let uv2 = if tex2_use_uv1 {
                        uv1
                    } else {
                        tex2_reg.map(|t| [vo[t][0], vo[t][1]]).unwrap_or(uv)
                    };
                    let clip = [
                        pos[0] * vp_sx + pos[3] * vp_ox,
                        pos[1] * vp_sy + pos[3] * vp_oy,
                        pos[2] * depth_scale + pos[3] * depth_off,
                        pos[3],
                    ];
                    dst.push(GpuVertex {
                        pos: clip,
                        color: col,
                        uv: [uv[0], 1.0 - uv[1]],
                        uv1: [uv1[0], 1.0 - uv1[1]],
                        uv2: [uv2[0], 1.0 - uv2[1]],
                    });
                };
                self.run_geometry_shader(gs_main, &gs_in, &mut gs_state, |a, b, c| {
                    push_gv(a, &mut raw_gv);
                    push_gv(b, &mut raw_gv);
                    push_gv(c, &mut raw_gv);
                });
                continue;
            }

            let pos = v_out[pos_reg.unwrap_or(0)];
            let col = col_reg.map(|c| v_out[c]).unwrap_or([1.0, 1.0, 1.0, 1.0]);
            let uv = tex0_reg.map(|t| [v_out[t][0], v_out[t][1]]).unwrap_or([0.0, 0.0]);
            let uv1 = tex1_reg.map(|t| [v_out[t][0], v_out[t][1]]).unwrap_or(uv);
            let uv2 = if tex2_use_uv1 {
                uv1
            } else {
                tex2_reg.map(|t| [v_out[t][0], v_out[t][1]]).unwrap_or(uv)
            };
            let clip = [
                pos[0] * vp_sx + pos[3] * vp_ox,
                pos[1] * vp_sy + pos[3] * vp_oy,
                pos[2] * depth_scale + pos[3] * depth_off,
                pos[3],
            ];
            if use_vk {
                let gv = GpuVertex {
                    pos: clip,
                    color: col,
                    uv: [uv[0], 1.0 - uv[1]],
                    uv1: [uv1[0], 1.0 - uv1[1]],
                    uv2: [uv2[0], 1.0 - uv2[1]],
                };
                if use_vcache {
                    self.vc_tag[slot] = key;
                    self.vc_val[slot] = gv;
                }
                raw_gv.push(gv);
            } else {
                let w = if pos[3].abs() > 1e-6 { pos[3] } else { 1.0 };
                let inv_w = 1.0 / w;
                let ndc_x = pos[0] * inv_w;
                let ndc_y = pos[1] * inv_w;
                let ndc_z = pos[2] * inv_w;
                let sx = vp_x + (ndc_x + 1.0) * vp_w;
                let sy = (fb_h as f32 - 1.0) - (vp_y + (ndc_y + 1.0) * vp_h);
                let sz = (ndc_z * depth_scale + depth_off).clamp(0.0, 1.0);
                verts.push(ShadedVtx {
                    sx,
                    sy,
                    sz,
                    _w: w,
                    inv_w,
                    _clip: clip,
                    color: col,
                    uv,
                });
            }
        }

        let depth_test = (r[0x107] & 1) != 0;
        let depth_write = (r[0x107] & (1 << 12)) != 0;
        let depth_func = (r[0x107] >> 4) & 7;
        let alpha_test = (r[0x104] & 1) != 0;
        let alpha_ref = ((r[0x104] >> 8) & 0xFF) as f32 / 255.0;
        let blend_enable = (r[0x100] & 0x0100) != 0;
        let blend_reg = r[0x101];
        let blend_src_rgb = (blend_reg >> 16) & 0xF;
        let blend_dst_rgb = (blend_reg >> 20) & 0xF;
        let blend_op_rgb = blend_reg & 7;
        let blend_op_a = (blend_reg >> 8) & 7;
        let blend_src_a = (blend_reg >> 24) & 0xF;
        let blend_dst_a = (blend_reg >> 28) & 0xF;
        let cull_mode = (r[0x040] & 3) as u8;
        let sten_reg = r[0x105];
        let sten_op_reg = r[0x106];
        let stencil_enable = (sten_reg & 1) != 0;
        let stencil_func = ((sten_reg >> 4) & 7) as u8;
        let stencil_dyn = StencilDynState {
            write_mask: (sten_reg >> 8) & 0xFF,
            reference: (sten_reg >> 16) & 0xFF,
            compare_mask: (sten_reg >> 24) & 0xFF,
        };
        let stencil_sfail = (sten_op_reg & 7) as u8;
        let stencil_zfail = ((sten_op_reg >> 4) & 7) as u8;
        let stencil_zpass = ((sten_op_reg >> 8) & 7) as u8;
        const TEV_BASES: [usize; 6] = [0x0C0, 0x0C8, 0x0D0, 0x0D8, 0x0F0, 0x0F8];
        let tev_buf_reg = r[0x0E0];
        let tev_buf_init = [
            (r[0x0FD] & 0xFF) as f32 / 255.0,
            ((r[0x0FD] >> 8) & 0xFF) as f32 / 255.0,
            ((r[0x0FD] >> 16) & 0xFF) as f32 / 255.0,
            ((r[0x0FD] >> 24) & 0xFF) as f32 / 255.0,
        ];

        // Hardware AOT Vulkan GPU fast path: submit assembled triangles directly with zero allocations!
        if let Some(gpu) = self.vk_gpu.as_mut() {
            let mut ubo = TevGpuUniforms::default();
            for (si, &base) in TEV_BASES.iter().enumerate() {
                ubo.stage_regs[si] = [r[base], r[base + 1], r[base + 2], r[base + 4]];
                let k = r[base + 3];
                ubo.konsts[si] = [
                    (k & 0xFF) as f32 / 255.0,
                    ((k >> 8) & 0xFF) as f32 / 255.0,
                    ((k >> 16) & 0xFF) as f32 / 255.0,
                    ((k >> 24) & 0xFF) as f32 / 255.0,
                ];
            }
            ubo.buf_init = tev_buf_init;
            let light_en = u32::from((r[0x08F] & 1) != 0);
            let tex_bits = u32::from(tex0_gpu_meta.is_some())
                | (u32::from(tex1_gpu_meta.is_some()) << 1)
                | (u32::from(tex2_gpu_meta.is_some()) << 2);
            let alpha_func = (r[0x104] >> 4) & 7;
            let bc = r[0x103];
            let blend_color = [
                (bc & 0xFF) as f32 / 255.0,
                ((bc >> 8) & 0xFF) as f32 / 255.0,
                ((bc >> 16) & 0xFF) as f32 / 255.0,
                ((bc >> 24) & 0xFF) as f32 / 255.0,
            ];
            ubo.misc = [
                tev_buf_reg,
                tex_bits,
                u32::from(alpha_test) | (alpha_func << 1),
                light_en,
            ];
            ubo.misc_f = [alpha_ref, 0.0, 0.0, 0.0];
            let pkey = PipelineKey {
                blend_enable,
                op_rgb: blend_op_rgb as u8,
                op_a: blend_op_a as u8,
                src_rgb: blend_src_rgb as u8,
                dst_rgb: blend_dst_rgb as u8,
                src_a: blend_src_a as u8,
                dst_a: blend_dst_a as u8,
                depth_test,
                depth_write,
                depth_func: depth_func as u8,
                cull_mode,
                stencil_enable,
                stencil_func,
                stencil_sfail,
                stencil_zfail,
                stencil_zpass,
            };
            let tex_arg = match (tex0_gpu_meta, tex0) {
                (Some((tk, hash)), Some((_, _, data))) => Some((tk, data, hash)),
                _ => None,
            };
            let tex1_arg = match (tex1_gpu_meta, tex1) {
                (Some((tk, hash)), Some((_, _, data))) => Some((tk, data, hash)),
                _ => None,
            };
            let tex2_arg = match (tex2_gpu_meta, tex2) {
                (Some((tk, hash)), Some((_, _, data))) => Some((tk, data, hash)),
                _ => None,
            };
            let (tri_count, submit_res) = if gs_enabled {
                let n3 = (raw_gv.len() / 3) * 3;
                (n3 / 3, gpu.queue_draw(color_va, depth_va, fb_w as u32, fb_h as u32, pkey, &raw_gv[..n3], &ubo, blend_color, stencil_dyn, tex_arg, tex1_arg, tex2_arg))
            } else {
                match prim {
                1 => {
                    let mut tmp = std::mem::take(&mut self.tri_asm_buf);
                    tmp.clear();
                    tmp.reserve(raw_gv.len().saturating_sub(2) * 3);
                    for i in 0..raw_gv.len().saturating_sub(2) {
                        if (i & 1) == 0 {
                            tmp.extend_from_slice(&[raw_gv[i], raw_gv[i + 1], raw_gv[i + 2]]);
                        } else {
                            tmp.extend_from_slice(&[raw_gv[i + 1], raw_gv[i], raw_gv[i + 2]]);
                        }
                    }
                    let tc = tmp.len() / 3;
                    let res = gpu.queue_draw(color_va, depth_va, fb_w as u32, fb_h as u32, pkey, &tmp, &ubo, blend_color, stencil_dyn, tex_arg, tex1_arg, tex2_arg);
                    self.tri_asm_buf = tmp;
                    (tc, res)
                }
                2 => {
                    let mut tmp = std::mem::take(&mut self.tri_asm_buf);
                    tmp.clear();
                    tmp.reserve(raw_gv.len().saturating_sub(2) * 3);
                    for i in 1..raw_gv.len().saturating_sub(1) {
                        tmp.extend_from_slice(&[raw_gv[0], raw_gv[i], raw_gv[i + 1]]);
                    }
                    let tc = tmp.len() / 3;
                    let res = gpu.queue_draw(color_va, depth_va, fb_w as u32, fb_h as u32, pkey, &tmp, &ubo, blend_color, stencil_dyn, tex_arg, tex1_arg, tex2_arg);
                    self.tri_asm_buf = tmp;
                    (tc, res)
                }
                _ => {
                    let n3 = (raw_gv.len() / 3) * 3;
                    (n3 / 3, gpu.queue_draw(color_va, depth_va, fb_w as u32, fb_h as u32, pkey, &raw_gv[..n3], &ubo, blend_color, stencil_dyn, tex_arg, tex1_arg, tex2_arg))
                }
            }
            };
            self.gpu_verts_buf = raw_gv;
            if submit_res.is_ok() {
                self.pixels_drawn += tri_count as u64;
                return;
            }
        }

        // Primitive assembly (CPU fallback only)
        let mut tris: Vec<[ShadedVtx; 3]> = Vec::new();
        match prim {
            1 => {
                for i in 0..verts.len().saturating_sub(2) {
                    if (i & 1) == 0 {
                        tris.push([verts[i], verts[i + 1], verts[i + 2]]);
                    } else {
                        tris.push([verts[i + 1], verts[i], verts[i + 2]]);
                    }
                }
            }
            2 => {
                for i in 1..verts.len().saturating_sub(1) {
                    tris.push([verts[0], verts[i], verts[i + 1]]);
                }
            }
            _ => {
                for chunk in verts.chunks_exact(3) {
                    tris.push([chunk[0], chunk[1], chunk[2]]);
                }
            }
        }
        let color_ptr = mem_base.add(color_va as usize);
        let depth_ptr = depth_va.map(|va| mem_base.add(va as usize));

        // Texture wrap modes from GPUREG_TEXUNIT0_PARAM (0x083)
        let tex0_param = r[0x083];
        let wrap_t = (tex0_param >> 8) & 3;
        let wrap_s = (tex0_param >> 12) & 3;
        let wrap_coord = |c: f32, mode: u32| -> f32 {
            match mode {
                0 | 1 => c.clamp(0.0, 1.0), // ClampToEdge / ClampToBorder
                3 => {
                    // MirroredRepeat
                    let m = c.rem_euclid(2.0);
                    if m > 1.0 { 2.0 - m } else { m }
                }
                _ => c.rem_euclid(1.0), // Repeat
            }
        };

        // Pre-decode active TEV stages (0x0C0, 0x0C8, 0x0D0, 0x0D8, 0x0F0, 0x0F8).
        let tev_src_val = |src_id: u32, primary: [f32; 4], t0: [f32; 4], prev: [f32; 4], prev_buf: [f32; 4], konst: [f32; 4]| -> [f32; 4] {
            match src_id {
                0 => primary,
                1 | 2 => primary,
                3 => t0,
                4 | 5 => t0,
                0xD => prev_buf,
                0xE => konst,
                0xF => prev,
                _ => prev,
            }
        };
        let tev_op_rgb = |op: u32, c: [f32; 4]| -> [f32; 3] {
            match op {
                0 => [c[0], c[1], c[2]],
                1 => [1.0 - c[0], 1.0 - c[1], 1.0 - c[2]],
                2 => [c[3], c[3], c[3]],
                3 => [1.0 - c[3], 1.0 - c[3], 1.0 - c[3]],
                4 => [c[0], c[0], c[0]],
                5 => [1.0 - c[0], 1.0 - c[0], 1.0 - c[0]],
                6 => [c[1], c[1], c[1]],
                7 => [1.0 - c[1], 1.0 - c[1], 1.0 - c[1]],
                8 => [c[2], c[2], c[2]],
                9 => [1.0 - c[2], 1.0 - c[2], 1.0 - c[2]],
                _ => [c[0], c[1], c[2]],
            }
        };
        let tev_op_a = |op: u32, c: [f32; 4]| -> f32 {
            match op {
                0 => c[3],
                1 => 1.0 - c[3],
                2 => c[0],
                3 => 1.0 - c[0],
                4 => c[1],
                5 => 1.0 - c[1],
                6 => c[2],
                7 => 1.0 - c[2],
                _ => c[3],
            }
        };
        let combine_3 = |func: u32, a: f32, b: f32, d: f32| -> f32 {
            match func {
                0 => a,                                       // Replace
                1 => a * b,                                   // Modulate
                2 => (a + b).clamp(0.0, 1.0),                 // Add
                3 => (a + b - 0.5).clamp(0.0, 1.0),           // AddSigned
                4 => (a * d + b * (1.0 - d)).clamp(0.0, 1.0), // Interpolate
                5 => (a - b).clamp(0.0, 1.0),                 // Subtract
                8 => (a * b + d).clamp(0.0, 1.0),             // MultAdd
                9 => ((a + b) * d).clamp(0.0, 1.0),           // AddMult
                _ => a,
            }
        };
        let combine_dot3 = |a: [f32; 3], b: [f32; 3]| -> f32 {
            (4.0 * ((a[0] - 0.5) * (b[0] - 0.5) + (a[1] - 0.5) * (b[1] - 0.5) + (a[2] - 0.5) * (b[2] - 0.5)))
                .clamp(0.0, 1.0)
        };
        let blend_factor = |f: u32, src: [f32; 4], dst: [f32; 3]| -> [f32; 3] {
            match f {
                0 => [0.0, 0.0, 0.0],
                1 => [1.0, 1.0, 1.0],
                2 => [src[0], src[1], src[2]],
                3 => [1.0 - src[0], 1.0 - src[1], 1.0 - src[2]],
                4 => dst,
                5 => [1.0 - dst[0], 1.0 - dst[1], 1.0 - dst[2]],
                6 => [src[3], src[3], src[3]],
                7 => [1.0 - src[3], 1.0 - src[3], 1.0 - src[3]],
                _ => [src[3], src[3], src[3]],
            }
        };

        for [v0, v1, v2] in tris {
            let area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v2.sx - v0.sx) * (v1.sy - v0.sy);
            if area.abs() < 1e-4 {
                continue;
            }
            // Ensure consistent CCW winding for the exact top-left fill rule so adjacent
            // triangles sharing an edge never leave a crack or double-blend a diagonal seam.
            let (a, b, c, inv_area) = if area > 0.0 {
                (v0, v1, v2, 1.0 / area)
            } else {
                (v0, v2, v1, -1.0 / area)
            };
            let is_top_left = |p0: ShadedVtx, p1: ShadedVtx| -> bool {
                let dy = p1.sy - p0.sy;
                let dx = p1.sx - p0.sx;
                (dy < 0.0) || (dy == 0.0 && dx > 0.0)
            };
            let bias0 = if is_top_left(b, c) { 0.0 } else { -1e-6 };
            let bias1 = if is_top_left(c, a) { 0.0 } else { -1e-6 };
            let bias2 = if is_top_left(a, b) { 0.0 } else { -1e-6 };
            let min_x = a.sx.min(b.sx).min(c.sx).floor().max(0.0) as usize;
            let max_x = a.sx.max(b.sx).max(c.sx).ceil().min(fb_w as f32 - 1.0) as usize;
            let min_y = a.sy.min(b.sy).min(c.sy).floor().max(0.0) as usize;
            let max_y = a.sy.max(b.sy).max(c.sy).ceil().min(fb_h as f32 - 1.0) as usize;

            for y in min_y..=max_y {
                let py = y as f32 + 0.5;
                for x in min_x..=max_x {
                    let px = x as f32 + 0.5;
                    let w0 = ((b.sx - px) * (c.sy - py) - (c.sx - px) * (b.sy - py)) * inv_area;
                    let w1 = ((c.sx - px) * (a.sy - py) - (a.sx - px) * (c.sy - py)) * inv_area;
                    let w2 = ((a.sx - px) * (b.sy - py) - (b.sx - px) * (a.sy - py)) * inv_area;
                    if w0 + bias0 < 0.0 || w1 + bias1 < 0.0 || w2 + bias2 < 0.0 {
                        continue;
                    }
                    let (v0, v1, v2) = (a, b, c);
                    let z = w0 * v0.sz + w1 * v1.sz + w2 * v2.sz;
                    let tile_idx = (y / 8) * tiles_x + (x / 8);
                    let px_idx = tile_idx * 64 + morton_index(x, y);

                    if let Some(dp) = depth_ptr {
                        if depth_test {
                            let old_d = std::ptr::read_unaligned(dp.add(px_idx * 2) as *const u16);
                            let new_d = (z.clamp(0.0, 1.0) * 65535.0) as u16;
                            if new_d > old_d {
                                continue;
                            }
                            if depth_write {
                                std::ptr::write_unaligned(dp.add(px_idx * 2) as *mut u16, new_d);
                            }
                        }
                    }

                    let primary = [
                        (w0 * v0.color[0] + w1 * v1.color[0] + w2 * v2.color[0]).clamp(0.0, 1.0),
                        (w0 * v0.color[1] + w1 * v1.color[1] + w2 * v2.color[1]).clamp(0.0, 1.0),
                        (w0 * v0.color[2] + w1 * v1.color[2] + w2 * v2.color[2]).clamp(0.0, 1.0),
                        (w0 * v0.color[3] + w1 * v1.color[3] + w2 * v2.color[3]).clamp(0.0, 1.0),
                    ];
                    let t0 = if let Some((tw, th, tdata)) = tex0 {
                        let inv_w_i = w0 * v0.inv_w + w1 * v1.inv_w + w2 * v2.inv_w;
                        let u = (w0 * v0.uv[0] * v0.inv_w + w1 * v1.uv[0] * v1.inv_w + w2 * v2.uv[0] * v2.inv_w) / inv_w_i.max(1e-6);
                        let v = (w0 * v0.uv[1] * v0.inv_w + w1 * v1.uv[1] * v1.inv_w + w2 * v2.uv[1] * v2.inv_w) / inv_w_i.max(1e-6);
                        let uw = wrap_coord(u, wrap_s);
                        let vw = wrap_coord(v, wrap_t);
                        let tx = (uw * (tw as f32 - 1.0)).clamp(0.0, tw as f32 - 1.0) as usize;
                        let ty = ((1.0 - vw) * (th as f32 - 1.0)).clamp(0.0, th as f32 - 1.0) as usize;
                        let ti = (ty * tw + tx) * 4;
                        [
                            tdata[ti] as f32 / 255.0,
                            tdata[ti + 1] as f32 / 255.0,
                            tdata[ti + 2] as f32 / 255.0,
                            tdata[ti + 3] as f32 / 255.0,
                        ]
                    } else {
                        [1.0, 1.0, 1.0, 1.0]
                    };

                    // Evaluate all 6 PICA200 TEV stages
                    let mut c = primary;
                    let mut prev_buf = tev_buf_init;
                    let mut pending_buf = tev_buf_init;
                    for (si, &base) in TEV_BASES.iter().enumerate() {
                        let src_reg = r[base];
                        let op_reg = r[base + 1];
                        let comb_reg = r[base + 2];
                        let konst_reg = r[base + 3];
                        let scale_reg = r[base + 4];
                        let konst = [
                            (konst_reg & 0xFF) as f32 / 255.0,
                            ((konst_reg >> 8) & 0xFF) as f32 / 255.0,
                            ((konst_reg >> 16) & 0xFF) as f32 / 255.0,
                            ((konst_reg >> 24) & 0xFF) as f32 / 255.0,
                        ];
                        let s0 = tev_src_val(src_reg & 0xF, primary, t0, c, prev_buf, konst);
                        let s1 = tev_src_val((src_reg >> 4) & 0xF, primary, t0, c, prev_buf, konst);
                        let s2 = tev_src_val((src_reg >> 8) & 0xF, primary, t0, c, prev_buf, konst);
                        let a0 = tev_src_val((src_reg >> 16) & 0xF, primary, t0, c, prev_buf, konst);
                        let a1 = tev_src_val((src_reg >> 20) & 0xF, primary, t0, c, prev_buf, konst);
                        let a2 = tev_src_val((src_reg >> 24) & 0xF, primary, t0, c, prev_buf, konst);
                        let c0 = tev_op_rgb(op_reg & 0xF, s0);
                        let c1 = tev_op_rgb((op_reg >> 4) & 0xF, s1);
                        let c2 = tev_op_rgb((op_reg >> 8) & 0xF, s2);
                        let al0 = tev_op_a((op_reg >> 12) & 0x7, a0);
                        let al1 = tev_op_a((op_reg >> 16) & 0x7, a1);
                        let al2 = tev_op_a((op_reg >> 20) & 0x7, a2);
                        let f_rgb = comb_reg & 0xF;
                        let f_a = (comb_reg >> 16) & 0xF;
                        let sc_rgb = match scale_reg & 3 { 1 => 2.0, 2 => 4.0, _ => 1.0 };
                        let sc_a = match (scale_reg >> 16) & 3 { 1 => 2.0, 2 => 4.0, _ => 1.0 };
                        let upd_any = si < 4 && (tev_buf_reg & ((1 << (8 + si)) | (1 << (12 + si)))) != 0;
                        if si >= 1 && !upd_any && f_rgb == 0 && (src_reg & 0xF) == 0xF && f_a == 0 && ((src_reg >> 16) & 0xF) == 0xF {
                            prev_buf = pending_buf;
                            continue;
                        }
                        let next_c = if f_rgb == 6 || f_rgb == 7 {
                            let d = (combine_dot3(c0, c1) * sc_rgb).clamp(0.0, 1.0);
                            let a_out = if f_rgb == 7 {
                                (combine_dot3(c0, c1) * sc_a).clamp(0.0, 1.0)
                            } else {
                                (combine_3(f_a, al0, al1, al2) * sc_a).clamp(0.0, 1.0)
                            };
                            [d, d, d, a_out]
                        } else {
                            [
                                (combine_3(f_rgb, c0[0], c1[0], c2[0]) * sc_rgb).clamp(0.0, 1.0),
                                (combine_3(f_rgb, c0[1], c1[1], c2[1]) * sc_rgb).clamp(0.0, 1.0),
                                (combine_3(f_rgb, c0[2], c1[2], c2[2]) * sc_rgb).clamp(0.0, 1.0),
                                (combine_3(f_a, al0, al1, al2) * sc_a).clamp(0.0, 1.0),
                            ]
                        };
                        let next_cur_buf = pending_buf;
                        if si < 4 {
                            if (tev_buf_reg & (1 << (8 + si))) != 0 {
                                pending_buf[0] = next_c[0];
                                pending_buf[1] = next_c[1];
                                pending_buf[2] = next_c[2];
                            }
                            if (tev_buf_reg & (1 << (12 + si))) != 0 {
                                pending_buf[3] = next_c[3];
                            }
                        }
                        prev_buf = next_cur_buf;
                        c = next_c;
                    }

                    if alpha_test && c[3] <= alpha_ref {
                        continue;
                    }
                    let dst_off = px_idx * color_bpp;
                    if blend_enable {
                        let old = match color_fmt {
                            0 => [
                                *color_ptr.add(dst_off + 3) as f32 / 255.0,
                                *color_ptr.add(dst_off + 2) as f32 / 255.0,
                                *color_ptr.add(dst_off + 1) as f32 / 255.0,
                            ],
                            1 => [
                                *color_ptr.add(dst_off + 2) as f32 / 255.0,
                                *color_ptr.add(dst_off + 1) as f32 / 255.0,
                                *color_ptr.add(dst_off) as f32 / 255.0,
                            ],
                            3 => {
                                let v = std::ptr::read_unaligned(color_ptr.add(dst_off) as *const u16) as u32;
                                [expand_5(v >> 11) as f32 / 255.0, expand_6(v >> 5) as f32 / 255.0, expand_5(v) as f32 / 255.0]
                            }
                            _ => {
                                let v = std::ptr::read_unaligned(color_ptr.add(dst_off) as *const u16) as u32;
                                [expand_4(v >> 12) as f32 / 255.0, expand_4(v >> 8) as f32 / 255.0, expand_4(v >> 4) as f32 / 255.0]
                            }
                        };
                        let sf = blend_factor(blend_src_rgb, c, old);
                        let df = blend_factor(blend_dst_rgb, c, old);
                        c[0] = (c[0] * sf[0] + old[0] * df[0]).clamp(0.0, 1.0);
                        c[1] = (c[1] * sf[1] + old[1] * df[1]).clamp(0.0, 1.0);
                        c[2] = (c[2] * sf[2] + old[2] * df[2]).clamp(0.0, 1.0);
                    }

                    let r8 = (c[0] * 255.0) as u8;
                    let g8 = (c[1] * 255.0) as u8;
                    let b8 = (c[2] * 255.0) as u8;
                    let a8 = (c[3] * 255.0) as u8;
                    match color_fmt {
                        0 => {
                            *color_ptr.add(dst_off) = a8;
                            *color_ptr.add(dst_off + 1) = b8;
                            *color_ptr.add(dst_off + 2) = g8;
                            *color_ptr.add(dst_off + 3) = r8;
                        }
                        1 => {
                            *color_ptr.add(dst_off) = b8;
                            *color_ptr.add(dst_off + 1) = g8;
                            *color_ptr.add(dst_off + 2) = r8;
                        }
                        2 => {
                            let v = (((r8 as u16) >> 3) << 11)
                                | (((g8 as u16) >> 3) << 6)
                                | (((b8 as u16) >> 3) << 1)
                                | u16::from(a8 >= 128);
                            std::ptr::write_unaligned(color_ptr.add(dst_off) as *mut u16, v);
                        }
                        3 => {
                            let v = (((r8 as u16) >> 3) << 11)
                                | (((g8 as u16) >> 2) << 5)
                                | ((b8 as u16) >> 3);
                            std::ptr::write_unaligned(color_ptr.add(dst_off) as *mut u16, v);
                        }
                        _ => {
                            let v = (((r8 as u16) >> 4) << 12)
                                | (((g8 as u16) >> 4) << 8)
                                | (((b8 as u16) >> 4) << 4)
                                | ((a8 as u16) >> 4);
                            std::ptr::write_unaligned(color_ptr.add(dst_off) as *mut u16, v);
                        }
                    }
                    self.pixels_drawn += 1;
                }
            }
        }
    }

    /// Pre-decode all 512 PICA200 VS instructions once per shader/desc upload.
    fn rebuild_vs_decoded(&mut self) {
        decode_shader_table(&self.vs_code, &self.vs_op_descs, &mut self.vs_decoded);
        self.vs_dirty = false;
    }

    fn rebuild_gs_decoded(&mut self) {
        decode_shader_table(&self.gs_code, &self.gs_op_descs, &mut self.gs_decoded);
        self.gs_dirty = false;
    }

    #[inline]
    fn run_vertex_shader(&self, main_offset: usize, input: &[[f32; 4]; 16]) -> [[f32; 4]; 16] {
        let int_u = [
            self.regs.regs[0x2B1],
            self.regs.regs[0x2B2],
            self.regs.regs[0x2B3],
            self.regs.regs[0x2B4],
        ];
        let mut state = ShaderExecState::new();
        self.run_pica_shader(
            &self.vs_decoded,
            &self.vs_floats,
            self.regs.regs[0x2B0],
            int_u,
            main_offset,
            input,
            &mut state,
            None::<fn(&[[f32; 4]; 16], &[[f32; 4]; 16], &[[f32; 4]; 16])>,
        )
    }

    #[inline]
    fn run_geometry_shader<F: FnMut(&[[f32; 4]; 16], &[[f32; 4]; 16], &[[f32; 4]; 16])>(
        &self,
        main_offset: usize,
        input: &[[f32; 4]; 16],
        state: &mut ShaderExecState,
        emit_tri: F,
    ) {
        let int_u = [
            self.regs.regs[0x281],
            self.regs.regs[0x282],
            self.regs.regs[0x283],
            self.regs.regs[0x284],
        ];
        self.run_pica_shader(
            &self.gs_decoded,
            &self.gs_floats,
            self.regs.regs[0x280],
            int_u,
            main_offset,
            input,
            state,
            Some(emit_tri),
        );
    }

    /// Execute pre-decoded PICA200 VS/GS shader bytecode from `main_offset` using zero heap allocations.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn run_pica_shader<F: FnMut(&[[f32; 4]; 16], &[[f32; 4]; 16], &[[f32; 4]; 16])>(
        &self,
        decoded: &[DecodedVsInsn; 512],
        floats: &[[f32; 4]; 96],
        bool_u: u32,
        int_u: [u32; 4],
        main_offset: usize,
        input: &[[f32; 4]; 16],
        state: &mut ShaderExecState,
        mut emit_tri: Option<F>,
    ) -> [[f32; 4]; 16] {
        let temp = &mut state.temp;
        let mut out = [[0.0f32, 0.0, 0.0, 1.0]; 16];
        let gs_vtx = &mut state.gs_vtx;
        let gs_vtx_id = &mut state.gs_vtx_id;
        let gs_prim_emit = &mut state.gs_prim_emit;
        let gs_winding = &mut state.gs_winding;
        let mut addr_reg = [0i32; 2];
        let mut cmp = [false; 2];
        let mut call_stack = [(0usize, 0usize); 8];
        let mut call_sp = 0usize;
        let mut loop_stack = [(0usize, 0usize, 0u32, 0i32, 0i32); 4];
        let mut loop_sp = 0usize;
        let mut if_stack = [(0usize, 0usize); 8];
        let mut if_sp = 0usize;
        let mut pc = main_offset;

        #[inline(always)]
        fn apply_swz(base: [f32; 4], swz: u8, neg: bool) -> [f32; 4] {
            if swz == 0x1B && !neg {
                return base;
            }
            let r0 = base[((swz >> 6) & 3) as usize];
            let r1 = base[((swz >> 4) & 3) as usize];
            let r2 = base[((swz >> 2) & 3) as usize];
            let r3 = base[(swz & 3) as usize];
            if neg { [-r0, -r1, -r2, -r3] } else { [r0, r1, r2, r3] }
        }

        let read_src = |idx: u8, swz: u8, neg: bool, idx_mode: u8, temp: &[[f32; 4]; 16], ar: [i32; 2], lreg: i32| -> [f32; 4] {
            let base = if idx < 0x10 {
                input[idx as usize]
            } else if idx < 0x20 {
                temp[(idx - 0x10) as usize]
            } else {
                let mut cidx = (idx - 0x20) as i32;
                match idx_mode {
                    1 => cidx += ar[0],
                    2 => cidx += ar[1],
                    3 => cidx += lreg,
                    _ => {}
                }
                if (cidx as usize) < 96 {
                    floats[cidx as usize]
                } else {
                    [0.0; 4]
                }
            };
            apply_swz(base, swz, neg)
        };

        let write_dst = |dest: u8, mask: u8, val: [f32; 4], temp: &mut [[f32; 4]; 16], out: &mut [[f32; 4]; 16]| {
            let target = if dest < 0x10 {
                &mut out[dest as usize]
            } else if dest < 0x20 {
                &mut temp[(dest - 0x10) as usize]
            } else {
                return;
            };
            if mask == 0xF {
                *target = val;
            } else {
                if (mask & 8) != 0 { target[0] = val[0]; }
                if (mask & 4) != 0 { target[1] = val[1]; }
                if (mask & 2) != 0 { target[2] = val[2]; }
                if (mask & 1) != 0 { target[3] = val[3]; }
            }
        };

        let eval_cond = |cond_op: u8, refx: bool, refy: bool, cmp: [bool; 2]| -> bool {
            match cond_op {
                0 => cmp[0] == refx || cmp[1] == refy,
                1 => cmp[0] == refx && cmp[1] == refy,
                2 => cmp[0] == refx,
                _ => cmp[1] == refy,
            }
        };

        for _step in 0..4096 {
            if pc >= 512 {
                break;
            }
            let d = decoded[pc];
            let lreg = if loop_sp > 0 { loop_stack[loop_sp - 1].4 } else { 0 };
            let op = d.op;
            let dest = d.dest;
            let dest_mask = d.mask;
            let idx_mode = d.idx_mode;
            let s1_idx = d.s1;
            let src1_swz = d.s1_swz;
            let src1_neg = d.s1_neg;
            let s2_idx = d.s2;
            let src2_swz = d.s2_swz;
            let src2_neg = d.s2_neg;

            match op {
                0x00 => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, 0, temp, addr_reg, lreg);
                    write_dst(dest, dest_mask, [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]], temp, &mut out);
                }
                0x01 => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, 0, temp, addr_reg, lreg);
                    let v = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                    write_dst(dest, dest_mask, [v, v, v, v], temp, &mut out);
                }
                0x02 => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, 0, temp, addr_reg, lreg);
                    let v = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
                    write_dst(dest, dest_mask, [v, v, v, v], temp, &mut out);
                }
                0x03 => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, 0, temp, addr_reg, lreg);
                    let v = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + b[3];
                    write_dst(dest, dest_mask, [v, v, v, v], temp, &mut out);
                }
                0x04 => {
                    // DST: [1.0, a.y * b.y, a.z, b.w]
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, 0, temp, addr_reg, lreg);
                    write_dst(dest, dest_mask, [1.0, a[1] * b[1], a[2], b[3]], temp, &mut out);
                }
                0x05 => {
                    // EX2: 2^a.x (used heavily for particle/flame/attenuation curves)
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let v = a[0].clamp(-126.0, 126.0).exp2();
                    write_dst(dest, dest_mask, [v, v, v, v], temp, &mut out);
                }
                0x06 => {
                    // LG2: log2(a.x)
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let v = if a[0] > 0.0 { a[0].log2() } else { -128.0 };
                    write_dst(dest, dest_mask, [v, v, v, v], temp, &mut out);
                }
                0x08 => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, 0, temp, addr_reg, lreg);
                    write_dst(dest, dest_mask, [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]], temp, &mut out);
                }
                0x09 => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, 0, temp, addr_reg, lreg);
                    write_dst(dest, dest_mask, [
                        if a[0] >= b[0] { 1.0 } else { 0.0 },
                        if a[1] >= b[1] { 1.0 } else { 0.0 },
                        if a[2] >= b[2] { 1.0 } else { 0.0 },
                        if a[3] >= b[3] { 1.0 } else { 0.0 },
                    ], temp, &mut out);
                }
                0x0A => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, 0, temp, addr_reg, lreg);
                    write_dst(dest, dest_mask, [
                        if a[0] < b[0] { 1.0 } else { 0.0 },
                        if a[1] < b[1] { 1.0 } else { 0.0 },
                        if a[2] < b[2] { 1.0 } else { 0.0 },
                        if a[3] < b[3] { 1.0 } else { 0.0 },
                    ], temp, &mut out);
                }
                0x0B => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    write_dst(dest, dest_mask, [a[0].floor(), a[1].floor(), a[2].floor(), a[3].floor()], temp, &mut out);
                }
                0x0C => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, 0, temp, addr_reg, lreg);
                    write_dst(dest, dest_mask, [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2]), a[3].max(b[3])], temp, &mut out);
                }
                0x0D => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, 0, temp, addr_reg, lreg);
                    write_dst(dest, dest_mask, [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2]), a[3].min(b[3])], temp, &mut out);
                }
                0x0E => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let r = if a[0].abs() > 1e-12 { 1.0 / a[0] } else { 0.0 };
                    write_dst(dest, dest_mask, [r, r, r, r], temp, &mut out);
                }
                0x0F => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let r = if a[0] > 1e-12 { 1.0 / a[0].sqrt() } else { 0.0 };
                    write_dst(dest, dest_mask, [r, r, r, r], temp, &mut out);
                }
                0x12 => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    if (dest_mask & 8) != 0 { addr_reg[0] = a[0].clamp(-128.0, 127.0) as i32; }
                    if (dest_mask & 4) != 0 { addr_reg[1] = a[1].clamp(-128.0, 127.0) as i32; }
                }
                0x13 => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    write_dst(dest, dest_mask, a, temp, &mut out);
                }
                0x18 => {
                    // DPHI (Format 1i: idx_mode applies to src2)
                    let a = read_src(s1_idx, src1_swz, src1_neg, 0, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, idx_mode, temp, addr_reg, lreg);
                    let v = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + b[3];
                    write_dst(dest, dest_mask, [v, v, v, v], temp, &mut out);
                }
                0x19 => {
                    // DSTI (Format 1i: idx_mode applies to src2)
                    let a = read_src(s1_idx, src1_swz, src1_neg, 0, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, idx_mode, temp, addr_reg, lreg);
                    write_dst(dest, dest_mask, [1.0, a[1] * b[1], a[2], b[3]], temp, &mut out);
                }
                0x1A => {
                    // SGEI (Format 1i: idx_mode applies to src2)
                    let a = read_src(s1_idx, src1_swz, src1_neg, 0, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, idx_mode, temp, addr_reg, lreg);
                    write_dst(dest, dest_mask, [
                        if a[0] >= b[0] { 1.0 } else { 0.0 },
                        if a[1] >= b[1] { 1.0 } else { 0.0 },
                        if a[2] >= b[2] { 1.0 } else { 0.0 },
                        if a[3] >= b[3] { 1.0 } else { 0.0 },
                    ], temp, &mut out);
                }
                0x1B => {
                    // SLTI (Format 1i: idx_mode applies to src2)
                    let a = read_src(s1_idx, src1_swz, src1_neg, 0, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, idx_mode, temp, addr_reg, lreg);
                    write_dst(dest, dest_mask, [
                        if a[0] < b[0] { 1.0 } else { 0.0 },
                        if a[1] < b[1] { 1.0 } else { 0.0 },
                        if a[2] < b[2] { 1.0 } else { 0.0 },
                        if a[3] < b[3] { 1.0 } else { 0.0 },
                    ], temp, &mut out);
                }
                0x21 => {}
                0x22 => break,
                0x24 => {
                    let dst = d.dst_pc as usize;
                    let cnt = d.cnt as usize;
                    if call_sp < 8 && cnt > 0 {
                        call_stack[call_sp] = (pc + 1, dst + cnt);
                        call_sp += 1;
                        pc = dst;
                        continue;
                    }
                }
                0x25 => {
                    let dst = d.dst_pc as usize;
                    let cnt = d.cnt as usize;
                    let cb = d.cond_bits;
                    if eval_cond((cb >> 1) & 3, (cb & 16) != 0, (cb & 8) != 0, cmp) && call_sp < 8 && cnt > 0 {
                        call_stack[call_sp] = (pc + 1, dst + cnt);
                        call_sp += 1;
                        pc = dst;
                        continue;
                    }
                }
                0x26 => {
                    let dst = d.dst_pc as usize;
                    let cnt = d.cnt as usize;
                    let bid = (d.cond_bits >> 1) & 0xF;
                    if ((bool_u >> bid) & 1) != 0 && call_sp < 8 && cnt > 0 {
                        call_stack[call_sp] = (pc + 1, dst + cnt);
                        call_sp += 1;
                        pc = dst;
                        continue;
                    }
                }
                0x27 => {
                    let bid = (d.cond_bits >> 1) & 0xF;
                    let else_pc = d.dst_pc as usize;
                    let else_len = d.cnt as usize;
                    if ((bool_u >> bid) & 1) == 0 {
                        pc = else_pc;
                        continue;
                    } else if else_len > 0 && if_sp < 8 {
                        if_stack[if_sp] = (else_pc, else_pc + else_len);
                        if_sp += 1;
                    }
                }
                0x28 => {
                    let cb = d.cond_bits;
                    let else_pc = d.dst_pc as usize;
                    let else_len = d.cnt as usize;
                    if !eval_cond((cb >> 1) & 3, (cb & 16) != 0, (cb & 8) != 0, cmp) {
                        pc = else_pc;
                        continue;
                    } else if else_len > 0 && if_sp < 8 {
                        if_stack[if_sp] = (else_pc, else_pc + else_len);
                        if_sp += 1;
                    }
                }
                0x29 => {
                    let lid = ((d.cond_bits >> 1) & 3) as usize;
                    let dst = d.dst_pc as usize;
                    let iu = int_u[lid];
                    let cnt = iu & 0xFF;
                    let start = ((iu >> 8) & 0xFF) as i32;
                    let step = ((iu >> 16) & 0xFF) as u8 as i8 as i32;
                    if loop_sp < 4 {
                        loop_stack[loop_sp] = (pc + 1, dst, cnt, step, start);
                        loop_sp += 1;
                    } else {
                        pc = dst + 1;
                        continue;
                    }
                }
                0x2A => {
                    // PICA200 Geometry Shader EMIT
                    if let Some(cb) = emit_tri.as_mut() {
                        if *gs_vtx_id < 3 {
                            gs_vtx[*gs_vtx_id] = out;
                        }
                        if *gs_prim_emit {
                            if *gs_winding {
                                cb(&gs_vtx[1], &gs_vtx[0], &gs_vtx[2]);
                            } else {
                                cb(&gs_vtx[0], &gs_vtx[1], &gs_vtx[2]);
                            }
                        }
                    }
                }
                0x2B => {
                    // PICA200 Geometry Shader SETEMIT: vtxid=bits 24..25, prim_emit=bit 23, winding=bit 22
                    *gs_vtx_id = ((d.cond_bits >> 3) & 3) as usize;
                    *gs_prim_emit = (d.cond_bits & 4) != 0;
                    *gs_winding = (d.cond_bits & 2) != 0;
                }
                0x2C => {
                    let cb = d.cond_bits;
                    if eval_cond((cb >> 1) & 3, (cb & 16) != 0, (cb & 8) != 0, cmp) {
                        pc = d.dst_pc as usize;
                        continue;
                    }
                }
                0x2D => {
                    let bid = (d.cond_bits >> 1) & 0xF;
                    let cond = ((bool_u >> bid) & 1) != 0;
                    let inv = (d.cnt & 1) != 0;
                    if cond != inv {
                        pc = d.dst_pc as usize;
                        continue;
                    }
                }
                0x2E | 0x2F => {
                    let a = read_src(s1_idx, src1_swz, src1_neg, idx_mode, temp, addr_reg, lreg);
                    let b = read_src(s2_idx, src2_swz, src2_neg, 0, temp, addr_reg, lreg);
                    let op_x = (d.cond_bits >> 3) & 7;
                    let op_y = d.cond_bits & 7;
                    let c = |x: f32, y: f32, co: u8| match co {
                        0 => x == y,
                        1 => x != y,
                        2 => x < y,
                        3 => x <= y,
                        4 => x > y,
                        5 => x >= y,
                        _ => true,
                    };
                    cmp[0] = c(a[0], b[0], op_x);
                    cmp[1] = c(a[1], b[1], op_y);
                }
                0x30..=0x3F => {
                    let a = read_src(d.s1, d.s1_swz, d.s1_neg, 0, temp, addr_reg, lreg);
                    let b = read_src(d.s2, d.s2_swz, d.s2_neg, idx_mode & 3, temp, addr_reg, lreg);
                    let c = read_src(d.s3, d.s3_swz, d.s3_neg, idx_mode >> 4, temp, addr_reg, lreg);
                    write_dst(dest, dest_mask, [a[0] * b[0] + c[0], a[1] * b[1] + c[1], a[2] * b[2] + c[2], a[3] * b[3] + c[3]], temp, &mut out);
                }
                _ => {}
            }

            pc += 1;
            if if_sp > 0 {
                let (else_pc, end_pc) = if_stack[if_sp - 1];
                if pc == else_pc {
                    if_sp -= 1;
                    pc = end_pc;
                }
            }
            if loop_sp > 0 {
                let last = &mut loop_stack[loop_sp - 1];
                if pc > last.1 {
                    if last.2 > 0 {
                        last.2 -= 1;
                        last.4 += last.3;
                        pc = last.0;
                    } else {
                        loop_sp -= 1;
                    }
                }
            }
            if call_sp > 0 {
                let (ret_pc, end_pc) = call_stack[call_sp - 1];
                if pc >= end_pc {
                    call_sp -= 1;
                    pc = ret_pc;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_1i_slti_decodes_and_indexes_src2() {
        let mut r = PicaRasterizer::new();
        // op=0x1B (SLTI), dst=0x00 (o0), idx=1 (a0), s1=0x10 (r0), s2=0x21 (c1), od=0
        let slti = (0x1Bu32 << 26) | (0x00 << 21) | (1 << 19) | (0x10 << 14) | (0x21 << 7);
        // op=0x12 (MOVA), mask=0x8 (x), s1=0x20 (c0), od=1
        let mova = (0x12u32 << 26) | (0x20 << 12) | 1;
        // op=0x13 (MOV), dst=0x10 (r0), s1=0x00 (v0), od=0
        let mov_r0 = (0x13u32 << 26) | (0x10 << 21) | (0x00 << 12);
        let end = 0x22u32 << 26;
        r.vs_code[0] = mova;
        r.vs_code[1] = mov_r0;
        r.vs_code[2] = slti;
        r.vs_code[3] = end;
        r.vs_op_descs[0] = 0x0000_000F | (0x1B << 5) | (0x1B << 14);
        r.vs_op_descs[1] = 0x0000_0008 | (0x1B << 5);
        r.vs_floats[0] = [1.0, 0.0, 0.0, 0.0]; // a0 = 1 -> c1 + 1 = c2
        r.vs_floats[1] = [0.0, 0.0, 0.0, 0.0];
        r.vs_floats[2] = [5.0, 1.0, 3.0, 3.0];
        decode_shader_table(&r.vs_code, &r.vs_op_descs, &mut r.vs_decoded);

        let mut vin = [[0.0f32; 4]; 16];
        vin[0] = [4.0, 2.0, 3.0, 1.0];
        let out = r.run_vertex_shader(0, &vin);
        assert_eq!(out[0], [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn jmpu_respects_invert_bit() {
        let mut r = PicaRasterizer::new();
        // JMPU !b0 -> pc=2 (skip pc=1)
        let jmpu_inv = (0x2Du32 << 26) | (2 << 10) | 1;
        let mov_bad = (0x13u32 << 26) | (0x00 << 21) | (0x20 << 12);
        let mov_ok = (0x13u32 << 26) | (0x00 << 21) | (0x21 << 12);
        let end = 0x22u32 << 26;
        r.vs_code[0] = jmpu_inv;
        r.vs_code[1] = mov_bad;
        r.vs_code[2] = mov_ok;
        r.vs_code[3] = end;
        r.vs_op_descs[0] = 0x0000_000F | (0x1B << 5);
        r.vs_floats[0] = [9.0; 4];
        r.vs_floats[1] = [7.0; 4];
        r.regs.regs[0x2B0] = 0; // b0 = false -> inverted JMPU MUST jump
        decode_shader_table(&r.vs_code, &r.vs_op_descs, &mut r.vs_decoded);
        let out = r.run_vertex_shader(0, &[[0.0; 4]; 16]);
        assert_eq!(out[0], [7.0; 4]);
    }

    #[test]
    fn gs_state_persists_temp_and_vertices_across_invocations() {
        let mut r = PicaRasterizer::new();
        // Vertex shader program doubles as a minimal GS:
        // If r0.x == 0: store v0 into o0, emit vtx0 (no prim), save v0 to r0.
        // Else: emit vtx1 (no prim), emit vtx2 (prim=1) using stored r0.
        let mut st = ShaderExecState::new();
        // pc0: MOV o0, r0; pc1: SETEMIT vtxid=0, prim=0; pc2: EMIT; pc3: MOV r0, v0; pc4: END
        r.gs_code[0] = (0x13u32 << 26) | (0x00 << 21) | (0x10 << 12);
        r.gs_code[1] = (0x2Bu32 << 26) | (0 << 24);
        r.gs_code[2] = 0x2Au32 << 26;
        r.gs_code[3] = (0x13u32 << 26) | (0x10 << 21) | (0x00 << 12);
        r.gs_code[4] = 0x22u32 << 26;
        r.gs_op_descs[0] = 0x0000_000F | (0x1B << 5);
        decode_shader_table(&r.gs_code, &r.gs_op_descs, &mut r.gs_decoded);

        let mut in0 = [[0.0f32; 4]; 16];
        in0[0] = [1.0, 2.0, 3.0, 1.0];
        let mut tris = 0usize;
        r.run_geometry_shader(0, &in0, &mut st, |_, _, _| tris += 1);
        assert_eq!(st.temp[0], [1.0, 2.0, 3.0, 1.0]);
        assert_eq!(st.gs_vtx[0][0], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(tris, 0);

        // Second invocation reads previous r0 into o0 and emits vtx0 again.
        let mut in1 = [[0.0f32; 4]; 16];
        in1[0] = [5.0, 6.0, 7.0, 1.0];
        r.run_geometry_shader(0, &in1, &mut st, |_, _, _| tris += 1);
        assert_eq!(st.gs_vtx[0][0], [1.0, 2.0, 3.0, 1.0]);
        assert_eq!(st.temp[0], [5.0, 6.0, 7.0, 1.0]);
    }
}
