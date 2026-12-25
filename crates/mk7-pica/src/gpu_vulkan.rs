//! Real AOT-compiled Vulkan 1.2 hardware GPU renderer for PICA200 draw calls.
//!
//! - Pre-compiles the full 6-stage TEV `VkGraphicsPipeline` matrix before launch,
//!   persisting `VkPipelineCache` to disk so subsequent launches have zero driver stall.
//! - Batches all draws per frame into a single `VkCommandBuffer` on the GPU (RTX 3050 etc.)
//!   with persistent mapped vertex/UBO ring buffers and cached GPU textures.
//! - Handles `MEMORY_FILL` clears and `DISPLAY_TRANSFER` readbacks (including shared
//!   `256x416` top + bottom render-target slicing and `x_pad = 16` top alignment).

use std::collections::HashMap;
use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};

use ash::{vk, Entry};

use crate::gpu_shaders::{emit_passthrough_vs_spirv, emit_tev6_fs_spirv};
use crate::{PicaError, Result};

const MAX_VERTS_PER_FRAME: usize = 262_144;
const MAX_DRAWS_PER_FRAME: usize = 4_096;
const UBO_STRIDE: usize = 256;
const STAGING_BYTES: usize = 8 * 1024 * 1024;
const READBACK_BYTES: usize = 16 * 1024 * 1024;
const MAX_TEX_SETS: u32 = 1024;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuVertex {
    pub pos: [f32; 4],   // clip space: [cx * w, cy * w, cz * w, w]
    pub color: [f32; 4], // primary RGBA
    pub uv: [f32; 2],    // tex0 V-flipped for Vulkan OriginUpperLeft
    pub uv1: [f32; 2],   // tex1 V-flipped for Vulkan OriginUpperLeft
    pub uv2: [f32; 2],   // tex2 V-flipped for Vulkan OriginUpperLeft
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TevGpuUniforms {
    pub stage_regs: [[u32; 4]; 6], // [src, op, comb, scale]
    pub konsts: [[f32; 4]; 6],
    pub buf_init: [f32; 4],
    pub misc: [u32; 4],   // [buf_reg, tex_enabled, alpha_test_enable, 0]
    pub misc_f: [f32; 4], // [alpha_ref, 0, 0, 0]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub blend_enable: bool,
    pub op_rgb: u8,
    pub op_a: u8,
    pub src_rgb: u8,
    pub dst_rgb: u8,
    pub src_a: u8,
    pub dst_a: u8,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_func: u8,
    pub cull_mode: u8,
    pub stencil_enable: bool,
    pub stencil_func: u8,
    pub stencil_sfail: u8,
    pub stencil_zfail: u8,
    pub stencil_zpass: u8,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StencilDynState {
    pub write_mask: u32,
    pub reference: u32,
    pub compare_mask: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TexKey {
    pub paddr: u32,
    pub w: u16,
    pub h: u16,
    pub fmt: u8,
    pub wrap_s: u8,
    pub wrap_t: u8,
}

struct GpuTexture {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    sampler: vk::Sampler,
    desc_set: vk::DescriptorSet,
    tex1_set: vk::DescriptorSet,
    gen: u64,
    _w: u32,
    _h: u32,
}

struct GpuTarget {
    color_image: vk::Image,
    color_mem: vk::DeviceMemory,
    color_view: vk::ImageView,
    depth_image: vk::Image,
    depth_mem: vk::DeviceMemory,
    depth_view: vk::ImageView,
    fb: vk::Framebuffer,
    w: u32,
    h: u32,
    depth_va: Option<u32>,
    pending_clear_color: Option<[f32; 4]>,
    pending_clear_depth: Option<f32>,
    layout_inited: bool,
}

struct PendingUpload {
    tex_key: TexKey,
    src_offset: usize,
    size: usize,
    w: u32,
    h: u32,
}

struct PendingDraw {
    pipeline_key: PipelineKey,
    first_vertex: u32,
    vertex_count: u32,
    ubo_offset: u32,
    blend_color: [f32; 4],
    stencil: StencilDynState,
    desc_set: vk::DescriptorSet,
    tex1_set: vk::DescriptorSet,
    tex2_set: vk::DescriptorSet,
    target_key: (u32, u32, u32), // (color_va, w, h)
}

/// Tag identifying which 3DS screen a queued async GPU readback belongs to.
#[derive(Clone, Copy, Debug)]
pub struct ReadbackTag {
    pub is_top: bool,
    pub scale: u32,
    pub row_off: usize,
    pub x_pad: usize,
    pub tw: usize,
    pub th: usize,
}

struct FrameSlot {
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    in_flight: bool,
    readback_buf: vk::Buffer,
    readback_mem: vk::DeviceMemory,
    readback_ptr: *const u8,
    pending_rb: Option<(ReadbackTag, usize)>,
}

const FRAME_SLOTS: usize = 2;

pub struct VulkanGpuRenderer {
    _entry: Entry,
    instance: ash::Instance,
    _phys: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    _qf_idx: u32,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    gpu_name: String,

    pipeline_cache: vk::PipelineCache,
    cache_path: PathBuf,
    depth_format: vk::Format,
    render_pass: vk::RenderPass,
    render_pass_load: vk::RenderPass,
    desc_layout: vk::DescriptorSetLayout,
    tex1_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    desc_pool: vk::DescriptorPool,

    vs_mod: vk::ShaderModule,
    fs_mod: vk::ShaderModule,
    pipelines: HashMap<PipelineKey, vk::Pipeline>,

    cmd_pool: vk::CommandPool,
    slots: [FrameSlot; FRAME_SLOTS],
    cur_slot: usize,
    completed_rb: Vec<(ReadbackTag, Vec<u8>)>,
    free_rb_bufs: Vec<Vec<u8>>,

    vtx_buf: vk::Buffer,
    vtx_mem: vk::DeviceMemory,
    vtx_ptr: *mut GpuVertex,
    vtx_count: usize,

    ubo_buf: vk::Buffer,
    ubo_mem: vk::DeviceMemory,
    ubo_ptr: *mut u8,
    ubo_count: usize,

    stage_buf: vk::Buffer,
    stage_mem: vk::DeviceMemory,
    stage_ptr: *mut u8,
    stage_used: usize,

    white_tex: GpuTexture,
    textures: HashMap<TexKey, GpuTexture>,
    targets: HashMap<(u32, u32, u32), GpuTarget>,
    pending_uploads: Vec<PendingUpload>,
    pending_draws: Vec<PendingDraw>,
    active_target: Option<(u32, u32, u32)>,
    readback_cache: Vec<u8>,
    last_readback_target: Option<(u32, u32, u32)>,
    frame_dirty: bool,
    pub gpu_flushes: u64,
    pub gpu_draws: u64,
    pub aot_pipelines: usize,
    linear_filter: bool,
    render_scale: u32,
}

unsafe impl Send for VulkanGpuRenderer {}

fn map_blend_factor(pica_f: u32) -> vk::BlendFactor {
    match pica_f {
        0 => vk::BlendFactor::ZERO,
        1 => vk::BlendFactor::ONE,
        2 => vk::BlendFactor::SRC_COLOR,
        3 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        4 => vk::BlendFactor::DST_COLOR,
        5 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        6 => vk::BlendFactor::SRC_ALPHA,
        7 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        8 => vk::BlendFactor::DST_ALPHA,
        9 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        10 => vk::BlendFactor::CONSTANT_COLOR,
        11 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        12 => vk::BlendFactor::CONSTANT_ALPHA,
        13 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        14 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        _ => vk::BlendFactor::SRC_ALPHA,
    }
}

fn map_blend_op(pica_op: u8) -> vk::BlendOp {
    match pica_op & 7 {
        1 => vk::BlendOp::SUBTRACT,
        2 => vk::BlendOp::REVERSE_SUBTRACT,
        3 => vk::BlendOp::MIN,
        4 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

fn map_compare_op(func: u8) -> vk::CompareOp {
    match func & 7 {
        0 => vk::CompareOp::NEVER,
        1 => vk::CompareOp::ALWAYS,
        2 => vk::CompareOp::EQUAL,
        3 => vk::CompareOp::NOT_EQUAL,
        4 => vk::CompareOp::LESS,
        5 => vk::CompareOp::LESS_OR_EQUAL,
        6 => vk::CompareOp::GREATER,
        _ => vk::CompareOp::GREATER_OR_EQUAL,
    }
}

fn map_stencil_op(op: u8) -> vk::StencilOp {
    match op & 7 {
        1 => vk::StencilOp::ZERO,
        2 => vk::StencilOp::REPLACE,
        3 => vk::StencilOp::INCREMENT_AND_CLAMP,
        4 => vk::StencilOp::DECREMENT_AND_CLAMP,
        5 => vk::StencilOp::INVERT,
        6 => vk::StencilOp::INCREMENT_AND_WRAP,
        7 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => vk::StencilOp::KEEP,
    }
}

fn map_wrap(mode: u8) -> vk::SamplerAddressMode {
    match mode {
        0 | 1 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        3 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        _ => vk::SamplerAddressMode::REPEAT,
    }
}

impl VulkanGpuRenderer {
    /// Initialize the hardware Vulkan 1.2 PICA200 renderer and pre-compile all common
    /// 6-stage TEV `VkGraphicsPipeline`s AOT into `cache_path`.
    pub fn new_aot(cache_path: &Path) -> Result<Self> {
        let entry = unsafe { Entry::load() }.map_err(|e| PicaError::Vulkan(e.to_string()))?;
        let app_name = CString::new("mk7recomp").unwrap();
        let eng_name = CString::new("mk7-pica-vk").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .engine_name(&eng_name)
            .api_version(vk::API_VERSION_1_2);
        let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&inst_info, None) }
            .map_err(|e| PicaError::Vulkan(format!("create_instance: {e}")))?;

        let phys_list = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| PicaError::Vulkan(format!("enum phys: {e}")))?;
        if phys_list.is_empty() {
            unsafe { instance.destroy_instance(None) };
            return Err(PicaError::Vulkan("no Vulkan devices".into()));
        }

        let mut phys = phys_list[0];
        let mut best_score = 0u32;
        let mut gpu_name = String::new();
        for &pd in &phys_list {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
                _ => 0,
            };
            if score > best_score || gpu_name.is_empty() {
                best_score = score;
                phys = pd;
                let cs = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) };
                gpu_name = cs.to_string_lossy().into_owned();
            }
        }

        let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };
        let qfs = unsafe { instance.get_physical_device_queue_family_properties(phys) };
        let qf_idx = qfs
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .unwrap_or(0) as u32;
        let prios = [1.0f32];
        let q_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qf_idx)
            .queue_priorities(&prios)];
        let dev_info = vk::DeviceCreateInfo::default().queue_create_infos(&q_info);
        let device = unsafe { instance.create_device(phys, &dev_info, None) }
            .map_err(|e| PicaError::Vulkan(format!("create_device: {e}")))?;
        let queue = unsafe { device.get_device_queue(qf_idx, 0) };

        let init_cache = fs::read(cache_path).unwrap_or_default();
        let pc_info = vk::PipelineCacheCreateInfo::default().initial_data(&init_cache);
        let pipeline_cache = unsafe { device.create_pipeline_cache(&pc_info, None) }
            .map_err(|e| PicaError::Vulkan(format!("create_pipeline_cache: {e}")))?;

        let depth_format = {
            let candidates = [
                vk::Format::D32_SFLOAT_S8_UINT,
                vk::Format::D24_UNORM_S8_UINT,
            ];
            let mut chosen = vk::Format::D32_SFLOAT_S8_UINT;
            for f in candidates {
                let fp = unsafe { instance.get_physical_device_format_properties(phys, f) };
                if fp
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
                {
                    chosen = f;
                    break;
                }
            }
            chosen
        };
        let render_pass_load = Self::create_render_pass(&device, depth_format, false)?;
        let render_pass = render_pass_load;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let dl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let desc_layout = unsafe { device.create_descriptor_set_layout(&dl_info, None) }
            .map_err(|e| PicaError::Vulkan(format!("create_desc_layout: {e}")))?;
        let t1_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let tex1_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&t1_bindings),
                None,
            )
        }
        .map_err(|e| PicaError::Vulkan(format!("create_tex1_layout: {e}")))?;
        let dls = [desc_layout, tex1_layout, tex1_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&dls);
        let pipe_layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| PicaError::Vulkan(format!("create_pipe_layout: {e}")))?;

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .descriptor_count(MAX_TEX_SETS),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(MAX_TEX_SETS * 2),
        ];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(MAX_TEX_SETS * 2)
            .pool_sizes(&pool_sizes);
        let desc_pool = unsafe { device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| PicaError::Vulkan(format!("create_desc_pool: {e}")))?;

        let vs_spv = emit_passthrough_vs_spirv();
        let fs_spv = emit_tev6_fs_spirv();
        let vs_mod = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_spv), None)
        }
        .map_err(|e| PicaError::Vulkan(format!("vs module: {e}")))?;
        let fs_mod = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fs_spv), None)
        }
        .map_err(|e| PicaError::Vulkan(format!("fs module: {e}")))?;

        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qf_idx)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(|e| PicaError::Vulkan(format!("create_cmd_pool: {e}")))?;
        let cmd_bufs = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(FRAME_SLOTS as u32),
            )
        }
        .map_err(|e| PicaError::Vulkan(format!("alloc cmd_buf: {e}")))?;

        let host_flags = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;

        let make_slot = |cmd_buf: vk::CommandBuffer| -> Result<FrameSlot> {
            let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
                .map_err(|e| PicaError::Vulkan(format!("create_fence: {e}")))?;
            let (readback_buf, readback_mem, readback_ptr) = Self::create_mapped_buffer(
                &device,
                &mem_props,
                READBACK_BYTES as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                host_flags | vk::MemoryPropertyFlags::HOST_CACHED,
            )
            .or_else(|_| {
                Self::create_mapped_buffer(
                    &device,
                    &mem_props,
                    READBACK_BYTES as u64,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    host_flags,
                )
            })?;
            Ok(FrameSlot {
                cmd_buf,
                fence,
                in_flight: false,
                readback_buf,
                readback_mem,
                readback_ptr,
                pending_rb: None,
            })
        };
        let slot0 = make_slot(cmd_bufs[0])?;
        let slot1 = make_slot(cmd_bufs[1])?;

        // 2x-partitioned host-visible ring buffers so CPU frame N+1 never overwrites in-flight GPU frame N.
        let (vtx_buf, vtx_mem, vtx_raw) = Self::create_mapped_buffer(
            &device,
            &mem_props,
            (FRAME_SLOTS * MAX_VERTS_PER_FRAME * std::mem::size_of::<GpuVertex>()) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            host_flags,
        )?;
        let (ubo_buf, ubo_mem, ubo_ptr) = Self::create_mapped_buffer(
            &device,
            &mem_props,
            (FRAME_SLOTS * MAX_DRAWS_PER_FRAME * UBO_STRIDE) as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            host_flags,
        )?;
        let (stage_buf, stage_mem, stage_ptr) = Self::create_mapped_buffer(
            &device,
            &mem_props,
            (FRAME_SLOTS * STAGING_BYTES) as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            host_flags,
        )?;

        let mut this = Self {
            _entry: entry,
            instance,
            _phys: phys,
            device,
            queue,
            _qf_idx: qf_idx,
            mem_props,
            gpu_name,
            pipeline_cache,
            cache_path: cache_path.to_path_buf(),
            depth_format,
            render_pass,
            render_pass_load,
            desc_layout,
            tex1_layout,
            pipe_layout,
            desc_pool,
            vs_mod,
            fs_mod,
            pipelines: HashMap::new(),
            cmd_pool,
            slots: [slot0, slot1],
            cur_slot: 0,
            completed_rb: Vec::with_capacity(4),
            free_rb_bufs: Vec::with_capacity(4),
            vtx_buf,
            vtx_mem,
            vtx_ptr: vtx_raw as *mut GpuVertex,
            vtx_count: 0,
            ubo_buf,
            ubo_mem,
            ubo_ptr,
            ubo_count: 0,
            stage_buf,
            stage_mem,
            stage_ptr,
            stage_used: 0,
            white_tex: unsafe { std::mem::zeroed() },
            textures: HashMap::new(),
            targets: HashMap::new(),
            pending_uploads: Vec::new(),
            pending_draws: Vec::new(),
            active_target: None,
            readback_cache: Vec::new(),
            last_readback_target: None,
            frame_dirty: false,
            gpu_flushes: 0,
            gpu_draws: 0,
            aot_pipelines: 0,
            linear_filter: true,
            render_scale: 1,
        };

        // Create 1x1 white fallback texture and upload immediately.
        let white = this.alloc_texture_obj(1, 1, 0, 0, 0)?;
        this.white_tex = white;
        unsafe {
            std::ptr::copy_nonoverlapping([255u8, 255, 255, 255].as_ptr(), this.stage_ptr, 4);
            this.immediate_upload_texture(this.white_tex.image, 0, 1, 1)?;
        }

        // Pre-compile common PICA200 pipeline matrix AOT before launch so gameplay hits zero stalls!
        let blend_modes = [
            (false, 1u8, 0u8), // opaque
            (true, 6, 7),      // src_a, 1 - src_a (UI/fade/alpha)
            (true, 6, 1),      // src_a, 1 (additive glow/sparks)
            (true, 1, 7),      // 1, 1 - src_a (premultiplied)
            (true, 1, 1),      // 1, 1 (additive)
            (true, 4, 0),      // dst_col, 0 (multiply)
        ];
        for &(be, sr, dr) in &blend_modes {
            for &dt in &[false, true] {
                for &dw in &[false, true] {
                    let funcs: &[u8] = if dt { &[1, 4, 5] } else { &[4] };
                    for &df in funcs {
                        let key = PipelineKey {
                            blend_enable: be,
                            op_rgb: 0,
                            op_a: 0,
                            src_rgb: sr,
                            dst_rgb: dr,
                            src_a: sr,
                            dst_a: dr,
                            depth_test: dt,
                            depth_write: dw,
                            depth_func: df,
                            cull_mode: 0,
                            stencil_enable: false,
                            stencil_func: 1,
                            stencil_sfail: 0,
                            stencil_zfail: 0,
                            stencil_zpass: 0,
                        };
                        this.get_or_create_pipeline(key)?;
                        this.aot_pipelines += 1;
                    }
                }
            }
        }
        this.save_pipeline_cache();
        Ok(this)
    }

    pub fn gpu_name(&self) -> &str {
        &self.gpu_name
    }

    fn save_pipeline_cache(&self) {
        if let Ok(bytes) = unsafe { self.device.get_pipeline_cache_data(self.pipeline_cache) } {
            if let Some(p) = self.cache_path.parent() {
                let _ = fs::create_dir_all(p);
            }
            let _ = fs::write(&self.cache_path, &bytes);
        }
    }

    fn find_mem_type(
        props: &vk::PhysicalDeviceMemoryProperties,
        type_bits: u32,
        req: vk::MemoryPropertyFlags,
    ) -> Result<u32> {
        for i in 0..props.memory_type_count {
            if (type_bits & (1 << i)) != 0
                && props.memory_types[i as usize].property_flags.contains(req)
            {
                return Ok(i);
            }
        }
        Err(PicaError::Vulkan("no matching memory type".into()))
    }

    fn create_mapped_buffer(
        device: &ash::Device,
        props: &vk::PhysicalDeviceMemoryProperties,
        size: u64,
        usage: vk::BufferUsageFlags,
        mem_flags: vk::MemoryPropertyFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8)> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = unsafe { device.create_buffer(&info, None) }
            .map_err(|e| PicaError::Vulkan(format!("create_buffer: {e}")))?;
        let req = unsafe { device.get_buffer_memory_requirements(buf) };
        let mt = Self::find_mem_type(props, req.memory_type_bits, mem_flags)?;
        let mem = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mt),
                None,
            )
        }
        .map_err(|e| PicaError::Vulkan(format!("alloc_mem: {e}")))?;
        unsafe {
            device
                .bind_buffer_memory(buf, mem, 0)
                .map_err(|e| PicaError::Vulkan(format!("bind_buf: {e}")))?;
            let ptr = device
                .map_memory(mem, 0, size, vk::MemoryMapFlags::empty())
                .map_err(|e| PicaError::Vulkan(format!("map_mem: {e}")))?;
            Ok((buf, mem, ptr as *mut u8))
        }
    }

    fn create_render_pass(
        device: &ash::Device,
        depth_format: vk::Format,
        clear: bool,
    ) -> Result<vk::RenderPass> {
        let load_op = if clear {
            vk::AttachmentLoadOp::CLEAR
        } else {
            vk::AttachmentLoadOp::LOAD
        };
        let atts = [
            vk::AttachmentDescription::default()
                .format(vk::Format::R8G8B8A8_UNORM)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(load_op)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(depth_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(load_op)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(load_op)
                .stencil_store_op(vk::AttachmentStoreOp::STORE)
                .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref)];
        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&atts)
            .subpasses(&subpass);
        unsafe { device.create_render_pass(&rp_info, None) }
            .map_err(|e| PicaError::Vulkan(format!("create_rp: {e}")))
    }

    fn get_or_create_pipeline(&mut self, key: PipelineKey) -> Result<vk::Pipeline> {
        if let Some(&p) = self.pipelines.get(&key) {
            return Ok(p);
        }
        let entry = CString::new("main").unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.vs_mod)
                .name(&entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(self.fs_mod)
                .name(&entry),
        ];
        let bind_desc = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<GpuVertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let attr_desc = [
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(1)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(16),
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(2)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(32),
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(3)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(40),
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(4)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(48),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bind_desc)
            .vertex_attribute_descriptions(&attr_desc);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let cull_mode = match key.cull_mode & 3 {
            1 => vk::CullModeFlags::FRONT,
            2 => vk::CullModeFlags::BACK,
            3 => vk::CullModeFlags::FRONT_AND_BACK,
            _ => vk::CullModeFlags::NONE,
        };
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(cull_mode)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let compare_op = map_compare_op(key.depth_func);
        let sten_op = vk::StencilOpState {
            fail_op: map_stencil_op(key.stencil_sfail),
            pass_op: map_stencil_op(key.stencil_zpass),
            depth_fail_op: map_stencil_op(key.stencil_zfail),
            compare_op: map_compare_op(key.stencil_func),
            compare_mask: 0xFF,
            write_mask: 0xFF,
            reference: 0,
        };
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(key.depth_test)
            .depth_write_enable(key.depth_write)
            .depth_compare_op(compare_op)
            .stencil_test_enable(key.stencil_enable)
            .front(sten_op)
            .back(sten_op);
        let sr = map_blend_factor(key.src_rgb as u32);
        let dr = map_blend_factor(key.dst_rgb as u32);
        let sa = map_blend_factor(key.src_a as u32);
        let da = map_blend_factor(key.dst_a as u32);
        let cb_att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(key.blend_enable)
            .src_color_blend_factor(sr)
            .dst_color_blend_factor(dr)
            .color_blend_op(map_blend_op(key.op_rgb))
            .src_alpha_blend_factor(sa)
            .dst_alpha_blend_factor(da)
            .alpha_blend_op(map_blend_op(key.op_a))
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cb_att);
        let dyn_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        let dyn_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dyn_info)
            .layout(self.pipe_layout)
            .render_pass(self.render_pass)
            .subpass(0)];
        let pipe = unsafe {
            self.device
                .create_graphics_pipelines(self.pipeline_cache, &info, None)
        }
        .map_err(|(_, e)| PicaError::Vulkan(format!("create_pipeline: {e}")))?[0];
        self.pipelines.insert(key, pipe);
        Ok(pipe)
    }

    fn alloc_image(
        &self,
        w: u32,
        h: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView)> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { self.device.create_image(&info, None) }
            .map_err(|e| PicaError::Vulkan(format!("create_image: {e}")))?;
        let req = unsafe { self.device.get_image_memory_requirements(image) };
        let mt = Self::find_mem_type(
            &self.mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mt),
                None,
            )
        }
        .map_err(|e| PicaError::Vulkan(format!("alloc_img_mem: {e}")))?;
        unsafe { self.device.bind_image_memory(image, memory, 0) }
            .map_err(|e| PicaError::Vulkan(format!("bind_img: {e}")))?;
        let view = unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .map_err(|e| PicaError::Vulkan(format!("create_view: {e}")))?;
        Ok((image, memory, view))
    }

    /// Live-switch PICA200 3D texture filtering between Linear and Nearest.
    pub fn sync_linear_filter(&mut self, linear: bool) {
        if self.linear_filter == linear {
            return;
        }
        self.linear_filter = linear;
        for si in 0..FRAME_SLOTS {
            let _ = self.finish_slot(si, true);
        }
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        let old: Vec<TexKey> = self.textures.keys().copied().collect();
        for k in old {
            if let Some(t) = self.textures.remove(&k) {
                self.destroy_tex(t);
            }
        }
        self.pending_draws.clear();
        self.pending_uploads.clear();
        self.vtx_count = 0;
        self.ubo_count = 0;
        self.stage_used = 0;
        self.frame_dirty = false;
    }

    fn alloc_texture_obj(
        &self,
        w: u32,
        h: u32,
        wrap_s: u8,
        wrap_t: u8,
        gen: u64,
    ) -> Result<GpuTexture> {
        let (image, memory, view) = self.alloc_image(
            w,
            h,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )?;
        let vk_filter = if self.linear_filter {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };
        let sampler = unsafe {
            self.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk_filter)
                    .min_filter(vk_filter)
                    .address_mode_u(map_wrap(wrap_s))
                    .address_mode_v(map_wrap(wrap_t))
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| PicaError::Vulkan(format!("create_sampler: {e}")))?;
        let layouts = [self.desc_layout, self.tex1_layout];
        let dsets = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.desc_pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| PicaError::Vulkan(format!("alloc_ds: {e}")))?;
        let desc_set = dsets[0];
        let tex1_set = dsets[1];
        let ubo_info = [vk::DescriptorBufferInfo::default()
            .buffer(self.ubo_buf)
            .offset(0)
            .range(UBO_STRIDE as u64)];
        let img_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(view)
            .sampler(sampler)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .buffer_info(&ubo_info),
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(tex1_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&img_info),
        ];
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        Ok(GpuTexture {
            image,
            memory,
            view,
            sampler,
            desc_set,
            tex1_set,
            gen,
            _w: w,
            _h: h,
        })
    }

    fn destroy_tex(&self, t: GpuTexture) {
        unsafe {
            let _ = self.device.free_descriptor_sets(self.desc_pool, &[t.desc_set, t.tex1_set]);
            self.device.destroy_sampler(t.sampler, None);
            self.device.destroy_image_view(t.view, None);
            self.device.destroy_image(t.image, None);
            self.device.free_memory(t.memory, None);
        }
    }

    fn immediate_upload_texture(&self, img: vk::Image, offset: u64, w: u32, h: u32) -> Result<()> {
        let slot = &self.slots[0];
        unsafe {
            self.device
                .reset_command_buffer(slot.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| PicaError::Vulkan(e.to_string()))?;
            self.device
                .begin_command_buffer(
                    slot.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| PicaError::Vulkan(e.to_string()))?;
            self.record_tex_upload(slot.cmd_buf, img, offset, w, h);
            self.device
                .end_command_buffer(slot.cmd_buf)
                .map_err(|e| PicaError::Vulkan(e.to_string()))?;
            let cmds = [slot.cmd_buf];
            self.device
                .reset_fences(&[slot.fence])
                .map_err(|e| PicaError::Vulkan(e.to_string()))?;
            self.device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&cmds)],
                    slot.fence,
                )
                .map_err(|e| PicaError::Vulkan(e.to_string()))?;
            self.device
                .wait_for_fences(&[slot.fence], true, u64::MAX)
                .map_err(|e| PicaError::Vulkan(e.to_string()))?;
        }
        Ok(())
    }

    fn record_tex_upload(&self, cb: vk::CommandBuffer, img: vk::Image, offset: u64, w: u32, h: u32) {
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_dst = [vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .image(img)
            .subresource_range(range)];
        unsafe {
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst,
            );
            let region = [vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })];
            self.device.cmd_copy_buffer_to_image(
                cb,
                self.stage_buf,
                img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
            );
            let to_read = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .image(img)
                .subresource_range(range)];
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_read,
            );
        }
    }

    pub fn render_scale(&self) -> u32 {
        self.render_scale
    }

    /// Live-update the native internal render resolution multiplier (`1..=4`).
    /// Reallocates offscreen color/depth render targets cleanly on next draw without touching the window size.
    pub fn sync_render_scale(&mut self, new_scale: u32) {
        let clamped = new_scale.clamp(1, 4);
        if clamped == self.render_scale {
            return;
        }
        unsafe {
            let _ = self.device.device_wait_idle();
            for s in &mut self.slots {
                s.in_flight = false;
                s.pending_rb = None;
            }
            for (_, tgt) in self.targets.drain() {
                self.device.destroy_framebuffer(tgt.fb, None);
                self.device.destroy_image_view(tgt.color_view, None);
                self.device.destroy_image(tgt.color_image, None);
                self.device.free_memory(tgt.color_mem, None);
                self.device.destroy_image_view(tgt.depth_view, None);
                self.device.destroy_image(tgt.depth_image, None);
                self.device.free_memory(tgt.depth_mem, None);
            }
        }
        self.completed_rb.clear();
        self.pending_draws.clear();
        self.pending_uploads.clear();
        self.active_target = None;
        self.last_readback_target = None;
        self.vtx_count = 0;
        self.ubo_count = 0;
        self.stage_used = 0;
        self.frame_dirty = false;
        self.render_scale = clamped;
    }

    fn ensure_target(&mut self, key: (u32, u32, u32)) -> Result<()> {
        if self.targets.contains_key(&key) {
            return Ok(());
        }
        let s = self.render_scale;
        let w = key.1.saturating_mul(s);
        let h = key.2.saturating_mul(s);
        let (color_image, color_mem, color_view) = self.alloc_image(
            w,
            h,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )?;
        let (depth_image, depth_mem, depth_view) = self.alloc_image(
            w,
            h,
            self.depth_format,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        )?;
        let atts = [color_view, depth_view];
        let fb = unsafe {
            self.device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(self.render_pass)
                    .attachments(&atts)
                    .width(w)
                    .height(h)
                    .layers(1),
                None,
            )
        }
        .map_err(|e| PicaError::Vulkan(format!("create_fb: {e}")))?;
        self.targets.insert(
            key,
            GpuTarget {
                color_image,
                color_mem,
                color_view,
                depth_image,
                depth_mem,
                depth_view,
                fb,
                w,
                h,
                depth_va: None,
                pending_clear_color: Some([0.0, 0.0, 0.0, 1.0]),
                pending_clear_depth: Some(1.0),
                layout_inited: false,
            },
        );
        Ok(())
    }

    /// Record a GX `MEMORY_FILL` clear affecting any active GPU render target or depth buffer.
    pub fn notify_memory_fill(&mut self, start1: u32, val1: u32, start2: u32, val2: u32, ctrl: u32) {
        let w1 = (ctrl >> 8) & 3;
        let decode_color = |val: u32, width: u32| -> [f32; 4] {
            match width {
                0 => {
                    let r = ((val >> 11) & 0x1F) as f32 / 31.0;
                    let g = ((val >> 5) & 0x3F) as f32 / 63.0;
                    let b = (val & 0x1F) as f32 / 31.0;
                    [r, g, b, 1.0]
                }
                1 => [
                    ((val >> 16) & 0xFF) as f32 / 255.0,
                    ((val >> 8) & 0xFF) as f32 / 255.0,
                    (val & 0xFF) as f32 / 255.0,
                    1.0,
                ],
                _ => [
                    ((val >> 24) & 0xFF) as f32 / 255.0,
                    ((val >> 16) & 0xFF) as f32 / 255.0,
                    ((val >> 8) & 0xFF) as f32 / 255.0,
                    (val & 0xFF) as f32 / 255.0,
                ],
            }
        };
        let w2 = (ctrl >> 24) & 3;
        let depth_clear_val = if w2 == 0 {
            ((val2 & 0xFFFF) as f32 / 65_535.0).clamp(0.0, 1.0)
        } else {
            ((val2 & 0x00FF_FFFF) as f32 / 16_777_215.0).clamp(0.0, 1.0)
        };
        let hits_range = |addr: u32, base: u32, span: u32| {
            addr != 0 && addr >= base && addr < base.saturating_add(span)
        };
        let target_hits = |cva: u32, w: u32, h: u32, dva: Option<u32>| -> (bool, bool) {
            let span = w * h * 4;
            let hit_c = hits_range(start1, cva, span);
            let hit_d = match dva {
                Some(d) => hits_range(start2, d, span) || hits_range(start1, d, span),
                None => {
                    start2 != 0
                        && start2 >= cva.saturating_sub(0x40_0000)
                        && start2 < cva.saturating_add(0x40_0000)
                }
            };
            (hit_c, hit_d)
        };
        // Flush any queued draws targeting a buffer that is about to be cleared so mid-frame
        // clears (e.g. 2D UI pass followed by 3D garage/race pass) happen in exact chronological order!
        let mut to_flush = Vec::new();
        for (&(cva, w, h), tgt) in self.targets.iter() {
            let (hit_c, hit_d) = target_hits(cva, w, h, tgt.depth_va);
            if hit_c || hit_d {
                to_flush.push((cva, w, h));
            }
        }
        if !self.pending_draws.is_empty() {
            for tk in to_flush {
                if self.pending_draws.iter().any(|d| d.target_key == tk) {
                    let _ = self.flush_target(tk, false);
                }
            }
        }
        for (&(cva, w, h), tgt) in self.targets.iter_mut() {
            let (hit_c, hit_d) = target_hits(cva, w, h, tgt.depth_va);
            if hit_c {
                tgt.pending_clear_color = Some(decode_color(val1, w1));
            }
            if hit_d {
                tgt.pending_clear_depth = Some(depth_clear_val);
            }
        }
    }

    /// Queue a single PICA200 draw call onto the GPU command batch (no CPU rasterization).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_draw(
        &mut self,
        color_va: u32,
        depth_va: Option<u32>,
        fb_w: u32,
        fb_h: u32,
        pipe_key: PipelineKey,
        verts: &[GpuVertex],
        ubo: &TevGpuUniforms,
        blend_color: [f32; 4],
        stencil: StencilDynState,
        tex_rgba: Option<(TexKey, &[u8], u64)>,
        tex1_rgba: Option<(TexKey, &[u8], u64)>,
        tex2_rgba: Option<(TexKey, &[u8], u64)>,
    ) -> Result<()> {
        if verts.is_empty() {
            return Ok(());
        }
        // Flush cleanly if our per-frame ring buffers fill up.
        if self.vtx_count + verts.len() > MAX_VERTS_PER_FRAME
            || self.ubo_count + 1 > MAX_DRAWS_PER_FRAME
            || self.pending_uploads.len() > 256
        {
            if let Some(tk) = self.active_target {
                let _ = self.flush_target(tk, false);
            }
        }
        let target_key = (color_va, fb_w, fb_h);
        self.ensure_target(target_key)?;
        if let (Some(dva), Some(tgt)) = (depth_va, self.targets.get_mut(&target_key)) {
            tgt.depth_va = Some(dva);
        }
        self.active_target = Some(target_key);

        let desc_set = self.upload_or_get_tex(tex_rgba, false)?;
        let tex1_set = self.upload_or_get_tex(tex1_rgba, true)?;
        let tex2_set = self.upload_or_get_tex(tex2_rgba, true)?;

        // Wait only on the currently selected slot (N - 2) if still in flight, keeping GPU pipelined.
        self.ensure_cur_slot_ready()?;
        let slot_vtx_base = self.cur_slot * MAX_VERTS_PER_FRAME;
        let slot_ubo_base = self.cur_slot * MAX_DRAWS_PER_FRAME * UBO_STRIDE;

        let first_vertex = (slot_vtx_base + self.vtx_count) as u32;
        unsafe {
            std::ptr::copy_nonoverlapping(
                verts.as_ptr(),
                self.vtx_ptr.add(slot_vtx_base + self.vtx_count),
                verts.len(),
            );
        }
        self.vtx_count += verts.len();

        let ubo_offset = (slot_ubo_base + self.ubo_count * UBO_STRIDE) as u32;
        unsafe {
            let dst = self.ubo_ptr.add(ubo_offset as usize) as *mut TevGpuUniforms;
            std::ptr::write(dst, *ubo);
        }
        self.ubo_count += 1;

        self.pending_draws.push(PendingDraw {
            pipeline_key: pipe_key,
            first_vertex,
            vertex_count: verts.len() as u32,
            ubo_offset,
            blend_color,
            stencil,
            desc_set,
            tex1_set,
            tex2_set,
            target_key,
        });
        self.frame_dirty = true;
        self.gpu_draws += 1;
        Ok(())
    }

    fn upload_or_get_tex(
        &mut self,
        tex_rgba: Option<(TexKey, &[u8], u64)>,
        is_tex1: bool,
    ) -> Result<vk::DescriptorSet> {
        let Some((tkey, pixels, gen)) = tex_rgba else {
            return Ok(if is_tex1 {
                self.white_tex.tex1_set
            } else {
                self.white_tex.desc_set
            });
        };
        let need_upload = self.textures.get(&tkey).map(|t| t.gen != gen).unwrap_or(true);
        if !self.textures.contains_key(&tkey) {
            if self.textures.len() >= (MAX_TEX_SETS as usize - 16) {
                // Flush pending draws before destroying textures so no queued descriptor set is freed in use.
                if let Some(tk) = self.active_target {
                    let _ = self.flush_target_async(tk, None);
                }
                for si in 0..FRAME_SLOTS {
                    let _ = self.finish_slot(si, true);
                }
                unsafe { let _ = self.device.device_wait_idle(); }
                let old: Vec<TexKey> = self.textures.keys().take(128).copied().collect();
                for k in old {
                    if let Some(t) = self.textures.remove(&k) {
                        self.destroy_tex(t);
                    }
                }
            }
            let nt = self.alloc_texture_obj(
                tkey.w as u32,
                tkey.h as u32,
                tkey.wrap_s,
                tkey.wrap_t,
                gen.wrapping_sub(1),
            )?;
            self.textures.insert(tkey, nt);
        }
        if need_upload {
            self.ensure_cur_slot_ready()?;
            let mut aligned = (self.stage_used + 15) & !15;
            if aligned + pixels.len() > STAGING_BYTES {
                if let Some(tk) = self.active_target {
                    let _ = self.flush_target_async(tk, None);
                }
                self.ensure_cur_slot_ready()?;
                aligned = (self.stage_used + 15) & !15;
            }
            let slot_stage_base = self.cur_slot * STAGING_BYTES;
            if aligned + pixels.len() <= STAGING_BYTES {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        pixels.as_ptr(),
                        self.stage_ptr.add(slot_stage_base + aligned),
                        pixels.len(),
                    );
                }
                self.stage_used = aligned + pixels.len();
                if let Some(t) = self.textures.get_mut(&tkey) {
                    t.gen = gen;
                }
                self.pending_uploads.push(PendingUpload {
                    tex_key: tkey,
                    src_offset: slot_stage_base + aligned,
                    size: pixels.len(),
                    w: tkey.w as u32,
                    h: tkey.h as u32,
                });
            }
        }
        Ok(self
            .textures
            .get(&tkey)
            .map(|t| if is_tex1 { t.tex1_set } else { t.desc_set })
            .unwrap_or(if is_tex1 {
                self.white_tex.tex1_set
            } else {
                self.white_tex.desc_set
            }))
    }

    /// Drain the completed readback buffer for `slot_idx` if it has finished on the GPU.
    fn finish_slot(&mut self, slot_idx: usize, wait: bool) -> Result<()> {
        if !self.slots[slot_idx].in_flight {
            return Ok(());
        }
        let fence = self.slots[slot_idx].fence;
        unsafe {
            if wait {
                self.device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| PicaError::Vulkan(e.to_string()))?;
            } else if !self
                .device
                .get_fence_status(fence)
                .map_err(|e| PicaError::Vulkan(e.to_string()))?
            {
                return Ok(());
            }
        }
        self.slots[slot_idx].in_flight = false;
        if let Some((tag, rb_len)) = self.slots[slot_idx].pending_rb.take() {
            if rb_len > 0 && rb_len <= READBACK_BYTES {
                let mut buf = self.free_rb_bufs.pop().unwrap_or_default();
                buf.resize(rb_len, 0);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.slots[slot_idx].readback_ptr,
                        buf.as_mut_ptr(),
                        rb_len,
                    );
                }
                self.completed_rb.push((tag, buf));
            }
        }
        Ok(())
    }

    /// Zero-copy readback drain: invokes `f(tag, mapped_readback_bytes)` directly on the
    /// `HOST_CACHED` Vulkan readback buffer without an intermediate `memcpy` into a `Vec<u8>`.
    pub fn drain_completed_rb_zero_copy<F>(&mut self, mut f: F)
    where
        F: FnMut(ReadbackTag, &[u8]),
    {
        // Iterate oldest-to-newest so async frame readbacks never present out of order.
        for k in 0..FRAME_SLOTS {
            let si = (self.cur_slot + k) % FRAME_SLOTS;
            if !self.slots[si].in_flight {
                continue;
            }
            let fence = self.slots[si].fence;
            let done = unsafe { self.device.get_fence_status(fence).unwrap_or(false) };
            if !done {
                continue;
            }
            self.slots[si].in_flight = false;
            if let Some((tag, rb_len)) = self.slots[si].pending_rb.take() {
                if rb_len > 0 && rb_len <= READBACK_BYTES {
                    let slice = unsafe {
                        std::slice::from_raw_parts(self.slots[si].readback_ptr, rb_len)
                    };
                    f(tag, slice);
                }
            }
        }
        while let Some((tag, buf)) = self.pop_completed_rb() {
            f(tag, &buf);
            self.recycle_rb_buf(buf);
        }
    }

    fn ensure_cur_slot_ready(&mut self) -> Result<()> {
        self.finish_slot(self.cur_slot, true)
    }

    /// Pop the next completed async GPU readback, if any.
    pub fn pop_completed_rb(&mut self) -> Option<(ReadbackTag, Vec<u8>)> {
        if self.completed_rb.is_empty() {
            None
        } else {
            Some(self.completed_rb.remove(0))
        }
    }

    pub fn recycle_rb_buf(&mut self, buf: Vec<u8>) {
        if self.free_rb_bufs.len() < 4 {
            self.free_rb_bufs.push(buf);
        }
    }

    /// Submit all queued draws + texture uploads asynchronously to the active GPU slot.
    /// Does NOT stall waiting for the just-submitted work; the CPU immediately moves to the
    /// alternate slot so CPU command-list execution and RTX 3050 rendering overlap fully.
    pub fn flush_target_async(&mut self, target_key: (u32, u32, u32), rb_tag: Option<ReadbackTag>) -> Result<()> {
        let readback = rb_tag.is_some();
        if self.pending_draws.is_empty() && self.pending_uploads.is_empty() && !readback {
            return Ok(());
        }
        self.ensure_target(target_key)?;
        let mut unique_keys = Vec::new();
        for d in &self.pending_draws {
            if !self.pipelines.contains_key(&d.pipeline_key) && !unique_keys.contains(&d.pipeline_key) {
                unique_keys.push(d.pipeline_key);
            }
        }
        for k in unique_keys {
            self.get_or_create_pipeline(k)?;
        }
        // Only waits if frame N-2 is still busy (normally already signaled -> ~0.00ms!).
        self.ensure_cur_slot_ready()?;
        let slot_idx = self.cur_slot;
        let cb = self.slots[slot_idx].cmd_buf;
        let fence = self.slots[slot_idx].fence;
        let rb_buf = self.slots[slot_idx].readback_buf;

        let dev = &self.device;
        unsafe {
            dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| PicaError::Vulkan(e.to_string()))?;
            dev.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| PicaError::Vulkan(e.to_string()))?;

            let uploads = std::mem::take(&mut self.pending_uploads);
            for up in uploads {
                let _ = up.size;
                if let Some(t) = self.textures.get(&up.tex_key) {
                    self.record_tex_upload(cb, t.image, up.src_offset as u64, up.w, up.h);
                }
            }

            for tgt in self.targets.values_mut() {
                if !tgt.layout_inited {
                    let c_bar = vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .image(tgt.color_image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        });
                    let db = vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                        .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                        .image(tgt.depth_image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        });
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                            | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[c_bar, db],
                    );
                    tgt.layout_inited = true;
                }
                if let Some(col) = tgt.pending_clear_color.take() {
                    let to_dst = [vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .image(tgt.color_image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })];
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_dst,
                    );
                    dev.cmd_clear_color_image(
                        cb,
                        tgt.color_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue { float32: col },
                        &[vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }],
                    );
                    let to_att = [vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .image(tgt.color_image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })];
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_att,
                    );
                }
                if let Some(dval) = tgt.pending_clear_depth.take() {
                    let to_dst = [vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .image(tgt.depth_image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })];
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_dst,
                    );
                    dev.cmd_clear_depth_stencil_image(
                        cb,
                        tgt.depth_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearDepthStencilValue {
                            depth: dval,
                            stencil: 0,
                        },
                        &[vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }],
                    );
                    let to_att = [vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                        .image(tgt.depth_image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })];
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_att,
                    );
                }
            }

            let mut open_tgt: Option<(u32, u32, u32)> = None;
            let mut last_pipe = vk::Pipeline::null();
            let draws = std::mem::take(&mut self.pending_draws);
            for d in draws {
                if open_tgt != Some(d.target_key) {
                    if open_tgt.is_some() {
                        dev.cmd_end_render_pass(cb);
                    }
                    let tgt = &self.targets[&d.target_key];
                    dev.cmd_begin_render_pass(
                        cb,
                        &vk::RenderPassBeginInfo::default()
                            .render_pass(self.render_pass)
                            .framebuffer(tgt.fb)
                            .render_area(vk::Rect2D {
                                offset: vk::Offset2D { x: 0, y: 0 },
                                extent: vk::Extent2D {
                                    width: tgt.w,
                                    height: tgt.h,
                                },
                            }),
                        vk::SubpassContents::INLINE,
                    );
                    dev.cmd_set_viewport(
                        cb,
                        0,
                        &[vk::Viewport {
                            x: 0.0,
                            y: 0.0,
                            width: tgt.w as f32,
                            height: tgt.h as f32,
                            min_depth: 0.0,
                            max_depth: 1.0,
                        }],
                    );
                    dev.cmd_set_scissor(
                        cb,
                        0,
                        &[vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: tgt.w,
                                height: tgt.h,
                            },
                        }],
                    );
                    dev.cmd_bind_vertex_buffers(cb, 0, &[self.vtx_buf], &[0]);
                    last_pipe = vk::Pipeline::null();
                    open_tgt = Some(d.target_key);
                }
                let pipe = self.pipelines[&d.pipeline_key];
                if pipe != last_pipe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    last_pipe = pipe;
                }
                dev.cmd_set_blend_constants(cb, &d.blend_color);
                dev.cmd_set_stencil_compare_mask(
                    cb,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    d.stencil.compare_mask,
                );
                dev.cmd_set_stencil_write_mask(
                    cb,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    d.stencil.write_mask,
                );
                dev.cmd_set_stencil_reference(
                    cb,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    d.stencil.reference,
                );
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipe_layout,
                    0,
                    &[d.desc_set, d.tex1_set, d.tex2_set],
                    &[d.ubo_offset],
                );
                dev.cmd_draw(cb, d.vertex_count, 1, d.first_vertex, 0);
            }
            if open_tgt.is_some() {
                dev.cmd_end_render_pass(cb);
            }

            let rb_len = if readback {
                let tgt = &self.targets[&target_key];
                let bytes = (tgt.w * tgt.h * 4) as usize;
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                dev.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .image(tgt.color_image)
                        .subresource_range(range)],
                );
                dev.cmd_copy_image_to_buffer(
                    cb,
                    tgt.color_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    rb_buf,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: tgt.w,
                            height: tgt.h,
                            depth: 1,
                        })],
                );
                dev.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .image(tgt.color_image)
                        .subresource_range(range)],
                );
                bytes
            } else {
                0
            };

            dev.end_command_buffer(cb)
                .map_err(|e| PicaError::Vulkan(e.to_string()))?;
            dev.reset_fences(&[fence])
                .map_err(|e| PicaError::Vulkan(e.to_string()))?;
            dev.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&[cb])],
                fence,
            )
            .map_err(|e| PicaError::Vulkan(e.to_string()))?;

            self.slots[slot_idx].in_flight = true;
            self.slots[slot_idx].pending_rb = rb_tag.map(|t| (t, rb_len));
            self.cur_slot = (slot_idx + 1) % FRAME_SLOTS;
            // Zero-copy harvest happens via `drain_completed_rb_zero_copy` right after flush.
        }
        self.vtx_count = 0;
        self.ubo_count = 0;
        self.stage_used = 0;
        self.frame_dirty = false;
        self.gpu_flushes += 1;
        Ok(())
    }

    /// Synchronous flush + readback wrapper kept for callers/tests expecting immediate `last_readback()`.
    pub fn flush_target(&mut self, target_key: (u32, u32, u32), readback: bool) -> Result<()> {
        let s = self.render_scale as usize;
        let tag = readback.then_some(ReadbackTag {
            is_top: true,
            scale: self.render_scale,
            row_off: 0,
            x_pad: 0,
            tw: target_key.1 as usize * s,
            th: target_key.2 as usize * s,
        });
        self.flush_target_async(target_key, tag)?;
        if readback {
            let just_submitted = (self.cur_slot + FRAME_SLOTS - 1) % FRAME_SLOTS;
            self.finish_slot(just_submitted, true)?;
            while let Some((_t, buf)) = self.pop_completed_rb() {
                self.readback_cache = buf;
                self.last_readback_target = Some(target_key);
            }
        }
        Ok(())
    }

    /// Resolve a GX `DISPLAY_TRANSFER` source address (`src_va`) to a live GPU render target
    /// (`(color_va, w, h)`) plus row offset (e.g., `0x1f104000` slices row 96 of `0x1f0f8000`).
    pub fn resolve_display_source(&self, src_va: u32, in_w: usize, in_h: usize, in_bpp: usize) -> Option<((u32, u32, u32), usize)> {
        for &(cva, w, h) in self.targets.keys() {
            let bpp_est = in_bpp.max(2);
            let span = (w as usize) * (h as usize) * bpp_est;
            if src_va >= cva && (src_va as usize) < (cva as usize) + span {
                let row_off = ((src_va - cva) as usize) / ((in_w.max(w as usize)) * bpp_est);
                let _ = in_h;
                return Some(((cva, w, h), row_off));
            }
        }
        None
    }

    pub fn last_readback(&self) -> &[u8] {
        &self.readback_cache
    }
}

impl Drop for VulkanGpuRenderer {
    fn drop(&mut self) {
        self.save_pipeline_cache();
        unsafe {
            let _ = self.device.device_wait_idle();
            for (_, tgt) in self.targets.drain() {
                self.device.destroy_framebuffer(tgt.fb, None);
                self.device.destroy_image_view(tgt.color_view, None);
                self.device.destroy_image(tgt.color_image, None);
                self.device.free_memory(tgt.color_mem, None);
                self.device.destroy_image_view(tgt.depth_view, None);
                self.device.destroy_image(tgt.depth_image, None);
                self.device.free_memory(tgt.depth_mem, None);
            }
            let textures = std::mem::take(&mut self.textures);
            for (_, t) in textures {
                self.destroy_tex(t);
            }
            let wt = std::mem::replace(&mut self.white_tex, std::mem::zeroed());
            if wt.image != vk::Image::null() {
                self.destroy_tex(wt);
            }
            for (_, p) in self.pipelines.drain() {
                self.device.destroy_pipeline(p, None);
            }
            self.device.destroy_shader_module(self.vs_mod, None);
            self.device.destroy_shader_module(self.fs_mod, None);
            self.device.destroy_buffer(self.vtx_buf, None);
            self.device.free_memory(self.vtx_mem, None);
            self.device.destroy_buffer(self.ubo_buf, None);
            self.device.free_memory(self.ubo_mem, None);
            self.device.destroy_buffer(self.stage_buf, None);
            self.device.free_memory(self.stage_mem, None);
            for s in &self.slots {
                self.device.destroy_buffer(s.readback_buf, None);
                self.device.free_memory(s.readback_mem, None);
                self.device.destroy_fence(s.fence, None);
            }
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_pipeline_layout(self.pipe_layout, None);
            self.device.destroy_descriptor_set_layout(self.tex1_layout, None);
            self.device.destroy_descriptor_set_layout(self.desc_layout, None);
            let _ = self.render_pass_load;
            self.device.destroy_render_pass(self.render_pass, None);
            self.device.destroy_pipeline_cache(self.pipeline_cache, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
