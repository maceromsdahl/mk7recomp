//! PICA200 register state, command buffer decoder, and compact `TevStateKey` manifest format.

/// Compact, copyright-free key describing a PICA200 fixed-function fragment/TEV pipeline state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct TevStageKey {
    pub src_rgb: u16,
    pub src_alpha: u16,
    pub op_rgb: u16,
    pub op_alpha: u16,
    pub combine_rgb: u8,
    pub combine_alpha: u8,
    pub scale_rgb: u8,
    pub scale_alpha: u8,
}

impl Default for TevStageKey {
    fn default() -> Self {
        Self {
            src_rgb: 0,
            src_alpha: 0,
            op_rgb: 0,
            op_alpha: 0,
            combine_rgb: 0,   // Replace
            combine_alpha: 0, // Replace
            scale_rgb: 0,     // 1x
            scale_alpha: 0,   // 1x
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct TevStateKey {
    pub stages: [TevStageKey; 6],
    pub alpha_test_enable: u8,
    pub alpha_test_func: u8,
    pub fog_mode: u8,
    pub blend_enable: u8,
    pub depth_test_enable: u8,
    pub depth_func: u8,
    pub cull_mode: u8,
    pub tex_enable_mask: u8,
}

impl Default for TevStateKey {
    fn default() -> Self {
        Self {
            stages: [TevStageKey::default(); 6],
            alpha_test_enable: 0,
            alpha_test_func: 7, // Always
            fog_mode: 0,
            blend_enable: 1,
            depth_test_enable: 1,
            depth_func: 3, // LessOrEqual
            cull_mode: 0,
            tex_enable_mask: 0x01,
        }
    }
}

impl TevStateKey {
    /// Produce a small seed set of common MK7 TEV pipeline states (copyright-free register keys).
    pub fn seed_manifest() -> Vec<Self> {
        let mut keys = Vec::with_capacity(8);
        // 1. Default textured replace
        keys.push(Self::default());
        // 2. Textured modulate with primary vertex color (UI / particles / tracks)
        let mut modulate = Self::default();
        modulate.stages[0].combine_rgb = 1;
        modulate.stages[0].combine_alpha = 1;
        keys.push(modulate);
        // 3. Untextured vertex color (debug / fade quads / shadows)
        let mut untex = Self::default();
        untex.tex_enable_mask = 0;
        keys.push(untex);
        // 4. Alpha-tested foliage / fences
        let mut alpha_cut = modulate;
        alpha_cut.alpha_test_enable = 1;
        alpha_cut.alpha_test_func = 4; // Greater
        keys.push(alpha_cut);
        // 5. Fog-enabled track surface
        let mut fog = modulate;
        fog.fog_mode = 5;
        keys.push(fog);
        // 6. Multi-texture stage 0 + 1 modulate (specular/lightmap)
        let mut multi = modulate;
        multi.tex_enable_mask = 0x03;
        multi.stages[1].combine_rgb = 1;
        keys.push(multi);
        // 7. Additive blend (boosts / sparks / glow)
        let mut add = modulate;
        add.stages[0].combine_rgb = 2; // Add
        keys.push(add);
        // 8. Depth-off UI overlay
        let mut ui = modulate;
        ui.depth_test_enable = 0;
        ui.alpha_test_enable = 0;
        keys.push(ui);
        keys
    }

    /// Serialize copyright-free TEV register-state keys to a compact `MK7T` manifest blob.
    pub fn encode_manifest(keys: &[Self]) -> Vec<u8> {
        const ENTRY_BYTES: usize = 6 * 12 + 8;
        let mut out = Vec::with_capacity(12 + keys.len() * ENTRY_BYTES);
        out.extend_from_slice(b"MK7T");
        out.extend_from_slice(&1u32.to_le_bytes()); // format version
        out.extend_from_slice(&(keys.len() as u32).to_le_bytes());
        for k in keys {
            for st in &k.stages {
                out.extend_from_slice(&st.src_rgb.to_le_bytes());
                out.extend_from_slice(&st.src_alpha.to_le_bytes());
                out.extend_from_slice(&st.op_rgb.to_le_bytes());
                out.extend_from_slice(&st.op_alpha.to_le_bytes());
                out.push(st.combine_rgb);
                out.push(st.combine_alpha);
                out.push(st.scale_rgb);
                out.push(st.scale_alpha);
            }
            out.extend_from_slice(&[
                k.alpha_test_enable,
                k.alpha_test_func,
                k.fog_mode,
                k.blend_enable,
                k.depth_test_enable,
                k.depth_func,
                k.cull_mode,
                k.tex_enable_mask,
            ]);
        }
        out
    }

    /// Deserialize a `MK7T` manifest blob produced by `encode_manifest`.
    pub fn decode_manifest(bytes: &[u8]) -> Option<Vec<Self>> {
        const ENTRY_BYTES: usize = 6 * 12 + 8;
        if bytes.len() < 12 || &bytes[0..4] != b"MK7T" {
            return None;
        }
        let ver = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if ver != 1 {
            return None;
        }
        let count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if bytes.len() < 12 + count * ENTRY_BYTES {
            return None;
        }
        let mut keys = Vec::with_capacity(count);
        let mut off = 12usize;
        for _ in 0..count {
            let mut stages = [TevStageKey::default(); 6];
            for st in &mut stages {
                st.src_rgb = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                st.src_alpha = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
                st.op_rgb = u16::from_le_bytes([bytes[off + 4], bytes[off + 5]]);
                st.op_alpha = u16::from_le_bytes([bytes[off + 6], bytes[off + 7]]);
                st.combine_rgb = bytes[off + 8];
                st.combine_alpha = bytes[off + 9];
                st.scale_rgb = bytes[off + 10];
                st.scale_alpha = bytes[off + 11];
                off += 12;
            }
            let key = Self {
                stages,
                alpha_test_enable: bytes[off],
                alpha_test_func: bytes[off + 1],
                fog_mode: bytes[off + 2],
                blend_enable: bytes[off + 3],
                depth_test_enable: bytes[off + 4],
                depth_func: bytes[off + 5],
                cull_mode: bytes[off + 6],
                tex_enable_mask: bytes[off + 7],
            };
            off += 8;
            keys.push(key);
        }
        Some(keys)
    }

    pub fn load_manifest_or_seed(path: &std::path::Path) -> Vec<Self> {
        std::fs::read(path)
            .ok()
            .and_then(|b| Self::decode_manifest(&b))
            .unwrap_or_else(Self::seed_manifest)
    }

    pub fn save_manifest(path: &std::path::Path, keys: &[Self]) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, Self::encode_manifest(keys))
    }
}

/// Decoded PICA200 command-list packet header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PicaCmdHeader {
    pub reg_id: u16,
    pub mask: u8,
    pub extra_params: u16,
    pub consecutive: bool,
}

impl PicaCmdHeader {
    pub fn from_u32(v: u32) -> Self {
        Self {
            reg_id: (v & 0xFFFF) as u16,
            mask: ((v >> 16) & 0xF) as u8,
            extra_params: ((v >> 20) & 0x7FF) as u16,
            consecutive: (v >> 31) != 0,
        }
    }
}

/// Tracks PICA200 register file (`0x000..=0x2FF`) updated by `gsp::Gpu` command lists.
pub struct PicaState {
    pub regs: [u32; 0x300],
    pub draw_calls: u64,
}

impl Default for PicaState {
    fn default() -> Self {
        Self {
            regs: [0; 0x300],
            draw_calls: 0,
        }
    }
}

impl PicaState {
    /// Execute a raw PICA200 command buffer (slice of little-endian `u32` words).
    pub fn process_command_list(&mut self, words: &[u32]) {
        let mut i = 0usize;
        while i + 1 < words.len() {
            let param0 = words[i];
            let hdr = PicaCmdHeader::from_u32(words[i + 1]);
            i += 2;
            self.write_reg(hdr.reg_id, param0, hdr.mask);

            for e in 0..hdr.extra_params {
                if i >= words.len() {
                    break;
                }
                let reg = if hdr.consecutive {
                    hdr.reg_id.wrapping_add(1 + e)
                } else {
                    hdr.reg_id
                };
                self.write_reg(reg, words[i], hdr.mask);
                i += 1;
            }
            // PICA200 command packets are 8-byte aligned.
            if (i & 1) != 0 {
                i += 1;
            }
        }
    }

    fn write_reg(&mut self, reg: u16, value: u32, mask: u8) {
        let idx = reg as usize;
        if idx >= self.regs.len() {
            return;
        }
        let mut byte_mask = 0u32;
        for b in 0..4 {
            if (mask & (1 << b)) != 0 {
                byte_mask |= 0xFF << (b * 8);
            }
        }
        self.regs[idx] = (self.regs[idx] & !byte_mask) | (value & byte_mask);
        // GPUREG_DRAWARRAYS (0x22E) / GPUREG_DRAWELEMENTS (0x22F)
        if reg == 0x022E || reg == 0x022F {
            self.draw_calls += 1;
        }
    }
}
