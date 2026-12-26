//! PICA200 command processor, `DVLB`/TEV -> SPIR-V translator, Morton/ETC1 texture decoder,
//! and `ash` Vulkan renderer with pre-launch shader loading.

use thiserror::Error;

pub mod audio;
pub mod dvlb;
pub mod gpu_shaders;
pub mod gpu_vulkan;
pub mod imgui_sdl;
pub mod paths;
pub mod raster;
pub mod regs;
pub mod runtime_deps;
pub mod settings;
pub mod spirv_gen;
pub mod texpack;
pub mod texture;
pub mod vulkan;
pub mod window;

pub use audio::{SdlAudioOut, AUDIO_CHANNELS, AUDIO_SAMPLE_RATE};
pub use dvlb::{float24_to_f32, DvlbShader, DvleConst, DvleEntry};
pub use gpu_vulkan::{GpuVertex, PipelineKey, TevGpuUniforms, TexKey, VulkanGpuRenderer};
pub use raster::{paddr_to_va, PicaRasterizer};
pub use regs::{PicaCmdHeader, PicaState, TevStageKey, TevStateKey};
pub use settings::{
    AppSettings, AudioSettings, BindAction, ControllerSettings, GraphicsSettings, Keybinds,
    ScreenLayout,
};
pub use spirv_gen::{
    emit_loading_bar_spirv, emit_tev_fragment_spirv, emit_uber_fragment_spirv, emit_vertex_spirv,
};
pub use texpack::TexturePack;
pub use texture::{decode_texture_rgba8, morton_index, TextureFormat};
pub use vulkan::{
    PreloadReport, VulkanContext, BOTTOM_SCREEN_HEIGHT, BOTTOM_SCREEN_WIDTH, TOP_SCREEN_HEIGHT,
    TOP_SCREEN_WIDTH,
};
pub use window::{DualScreenWindow, WindowInput, DUAL_SCREEN_HEIGHT, DUAL_SCREEN_WIDTH};

#[derive(Debug, Error)]
pub enum PicaError {
    #[error("invalid PICA200 shader: {0}")]
    InvalidShader(&'static str),
    #[error("Vulkan error: {0}")]
    Vulkan(String),
}

pub type Result<T> = std::result::Result<T, PicaError>;
