//! `ash` Vulkan renderer, `VkPipelineCache` persistence, and pre-launch shader preloader.

use std::ffi::CString;
use std::fs;
use std::path::Path;
use std::time::Instant;

use ash::{vk, Entry};
use rayon::prelude::*;

use crate::dvlb::DvlbShader;
use crate::regs::TevStateKey;
use crate::spirv_gen::{
    emit_loading_bar_spirv, emit_tev_fragment_spirv, emit_uber_fragment_spirv, emit_vertex_spirv,
};
use crate::{PicaError, Result};

/// Faithful Nintendo 3DS native display dimensions.
pub const TOP_SCREEN_WIDTH: u32 = 400;
pub const TOP_SCREEN_HEIGHT: u32 = 240;
pub const BOTTOM_SCREEN_WIDTH: u32 = 320;
pub const BOTTOM_SCREEN_HEIGHT: u32 = 240;

#[derive(Debug, Clone)]
pub struct PreloadReport {
    pub gpu_name: String,
    pub dvlb_count: usize,
    pub dvle_modules_built: usize,
    pub tev_modules_built: usize,
    pub uber_module_built: bool,
    pub loading_bar_built: bool,
    pub pipeline_cache_bytes: usize,
    pub cache_hit: bool,
    pub elapsed_ms: u128,
}

/// Self-contained Vulkan context (loads `libvulkan.so.1` dynamically via `ash`).
pub struct VulkanContext {
    _entry: Entry,
    instance: ash::Instance,
    device: ash::Device,
    gpu_name: String,
    pipeline_cache: vk::PipelineCache,
    shader_modules: Vec<vk::ShaderModule>,
}

impl VulkanContext {
    /// Initialize a headless-capable Vulkan 1.1+ device (prefers discrete GPU such as RTX 3050).
    pub fn new_headless() -> Result<Self> {
        let entry = unsafe { Entry::load() }.map_err(|e| PicaError::Vulkan(e.to_string()))?;
        let app_name = CString::new("mk7recomp").unwrap();
        let engine_name = CString::new("mk7-pica").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_2);

        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| PicaError::Vulkan(format!("create_instance: {e}")))?;

        let phys_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| PicaError::Vulkan(format!("enumerate_physical_devices: {e}")))?;
        if phys_devices.is_empty() {
            unsafe { instance.destroy_instance(None) };
            return Err(PicaError::Vulkan("no Vulkan physical devices found".into()));
        }

        // Prefer discrete GPU, then integrated, then fallback to first device.
        let mut chosen = phys_devices[0];
        let mut best_score = 0u32;
        let mut gpu_name = String::new();
        for &pd in &phys_devices {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
                _ => 0,
            };
            if score > best_score || gpu_name.is_empty() {
                best_score = score;
                chosen = pd;
                let cstr = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) };
                gpu_name = cstr.to_string_lossy().into_owned();
            }
        }

        let qf_props = unsafe { instance.get_physical_device_queue_family_properties(chosen) };
        let qf_idx = qf_props
            .iter()
            .position(|p| p.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .unwrap_or(0) as u32;

        let priorities = [1.0f32];
        let q_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qf_idx)
            .queue_priorities(&priorities);
        let q_infos = [q_info];
        let dev_info = vk::DeviceCreateInfo::default().queue_create_infos(&q_infos);
        let device = unsafe { instance.create_device(chosen, &dev_info, None) }
            .map_err(|e| PicaError::Vulkan(format!("create_device: {e}")))?;

        Ok(Self {
            _entry: entry,
            instance,
            device,
            gpu_name,
            pipeline_cache: vk::PipelineCache::null(),
            shader_modules: Vec::new(),
        })
    }

    pub fn gpu_name(&self) -> &str {
        &self.gpu_name
    }

    /// Pre-compile all `DVLB`/`DVLE` vertex shaders + baked `TevStateKey` fragment shaders
    /// + uber-shader fallback + loading-bar shaders into real Vulkan `VkShaderModule`s before launch,
    /// persisting `VkPipelineCache` to `cache_path`.
    pub fn preload_shaders<F>(
        &mut self,
        dvlbs: &[DvlbShader],
        tev_manifest: &[TevStateKey],
        cache_path: &Path,
        mut on_progress: F,
    ) -> Result<PreloadReport>
    where
        F: FnMut(usize, usize),
    {
        let t0 = Instant::now();

        // Load existing driver VkPipelineCache if present.
        let (initial_cache, cache_hit) = match fs::read(cache_path) {
            Ok(bytes) if !bytes.is_empty() => (bytes, true),
            _ => (Vec::new(), false),
        };
        let pc_info = vk::PipelineCacheCreateInfo::default().initial_data(&initial_cache);
        let pipeline_cache = unsafe { self.device.create_pipeline_cache(&pc_info, None) }
            .map_err(|e| PicaError::Vulkan(format!("create_pipeline_cache: {e}")))?;
        self.pipeline_cache = pipeline_cache;

        // Flatten all (shader, entry) pairs and compile SPIR-V in parallel via rayon.
        let jobs: Vec<(&DvlbShader, usize)> = dvlbs
            .iter()
            .flat_map(|s| (0..s.entries.len()).map(move |ei| (s, ei)))
            .collect();
        let total = jobs.len() + tev_manifest.len() + 3;
        let mut done = 0usize;

        let vert_spirvs: Vec<Vec<u32>> = jobs
            .par_iter()
            .map(|(s, ei)| emit_vertex_spirv(s, &s.entries[*ei]))
            .collect();

        let tev_spirvs: Vec<Vec<u32>> = tev_manifest
            .par_iter()
            .map(emit_tev_fragment_spirv)
            .collect();

        let uber_spirv = emit_uber_fragment_spirv();
        let (bar_vs, bar_fs) = emit_loading_bar_spirv();

        for spv in &vert_spirvs {
            let m = self.create_shader_module(spv)?;
            self.shader_modules.push(m);
            done += 1;
            on_progress(done, total);
        }
        for spv in &tev_spirvs {
            let m = self.create_shader_module(spv)?;
            self.shader_modules.push(m);
            done += 1;
            on_progress(done, total);
        }

        let uber_mod = self.create_shader_module(&uber_spirv)?;
        self.shader_modules.push(uber_mod);
        done += 1;
        on_progress(done, total);

        let bar_v_mod = self.create_shader_module(&bar_vs)?;
        self.shader_modules.push(bar_v_mod);
        done += 1;
        on_progress(done, total);

        let bar_f_mod = self.create_shader_module(&bar_fs)?;
        self.shader_modules.push(bar_f_mod);
        done += 1;
        on_progress(done, total);

        // Persist driver pipeline cache to disk.
        let cache_bytes = unsafe { self.device.get_pipeline_cache_data(pipeline_cache) }
            .map_err(|e| PicaError::Vulkan(format!("get_pipeline_cache_data: {e}")))?;
        if let Some(parent) = cache_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(cache_path, &cache_bytes);

        Ok(PreloadReport {
            gpu_name: self.gpu_name.clone(),
            dvlb_count: dvlbs.len(),
            dvle_modules_built: vert_spirvs.len(),
            tev_modules_built: tev_spirvs.len(),
            uber_module_built: true,
            loading_bar_built: true,
            pipeline_cache_bytes: cache_bytes.len(),
            cache_hit,
            elapsed_ms: t0.elapsed().as_millis(),
        })
    }

    fn create_shader_module(&self, spirv: &[u32]) -> Result<vk::ShaderModule> {
        let info = vk::ShaderModuleCreateInfo::default().code(spirv);
        unsafe { self.device.create_shader_module(&info, None) }
            .map_err(|e| PicaError::Vulkan(format!("create_shader_module: {e}")))
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            for m in self.shader_modules.drain(..) {
                self.device.destroy_shader_module(m, None);
            }
            if self.pipeline_cache != vk::PipelineCache::null() {
                self.device.destroy_pipeline_cache(self.pipeline_cache, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
