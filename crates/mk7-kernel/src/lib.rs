//! HLE Nintendo 3DS kernel, IPC services, DSP-ADPCM decoder, and `y2r:u` YUV->RGB converter.

pub mod dsp;
pub mod fs;
pub mod handles;
pub mod hid;
pub mod ipc;
pub mod kernel;
pub mod services;
pub mod y2r;

pub use dsp::{decode_adpcm_stream, AdpcmState, DspState};
pub use fs::{FsBackend, ARCHIVE_ROMFS, ARCHIVE_SAVEDATA, ARCHIVE_SDMC};
pub use handles::{HandleTable, KObject, ResetType, ServiceKind, RESULT_OK};
pub use hid::{buttons, HidInputState};
pub use ipc::{make_ipc_header, CmdBuf};
pub use kernel::{
    Kernel, PendingThread, SvcArgs, APP_HEAP_BASE, DSP_RAM_BASE, DSP_RAM_SIZE, GSP_SHARED_MEM,
    HID_SHARED_MEM, LINEAR_HEAP_BASE, MAIN_STACK_TOP, SHARED_PAGE_BASE, TLS_BASE, VRAM_BASE,
    VRAM_SIZE,
};
pub use services::{GpuBackend, NullGpuBackend};
pub use y2r::{yuv420_to_rgba8, Y2rState};
