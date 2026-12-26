//! Self-contained Cranelift ARMv6K/VFPv2 -> native AOT compiler and pure-Rust ELF/COFF/Mach-O object loader.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use mk7_arm11::Function;
use thiserror::Error;

pub mod cpu;
pub mod lift;
pub mod loader;
pub mod os_mem;

pub use cpu::{CpuState, DispatchFn, FallbackFn, GuestMemory, SvcFn};
pub use lift::{compile_functions_to_objects, compile_single_object, CompiledBundle, CODEGEN_VERSION};
pub use loader::{CompiledFn, LoadedModule};

#[derive(Debug, Error)]
pub enum CodegenError {
    #[error("Cranelift compile error: {0}")]
    Cranelift(String),
    #[error("object loader error: {0}")]
    Loader(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, CodegenError>;

/// Persist compiled `.o` shards to a single cache file (`MK7O` header + shard byte blobs).
pub fn save_cache<P: AsRef<Path>>(path: P, bundle: &CompiledBundle) -> Result<()> {
    if let Some(parent) = path.as_ref().parent() {
        fs::create_dir_all(parent)?;
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"MK7O");
    out.extend_from_slice(&CODEGEN_VERSION.to_le_bytes());
    out.extend_from_slice(&(bundle.objects.len() as u32).to_le_bytes());
    for obj in &bundle.objects {
        out.extend_from_slice(&(obj.len() as u64).to_le_bytes());
        out.extend_from_slice(obj);
    }
    fs::write(path, out)?;
    Ok(())
}

/// Load cached `.o` shards from disk if the magic and `CODEGEN_VERSION` match.
pub fn load_cache<P: AsRef<Path>>(path: P) -> Result<Option<Vec<Vec<u8>>>> {
    let Ok(data) = fs::read(path) else {
        return Ok(None);
    };
    if data.len() < 12 || &data[0..4] != b"MK7O" {
        return Ok(None);
    }
    let ver = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    if ver != CODEGEN_VERSION {
        return Ok(None);
    }
    let count = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
    let mut off = 12usize;
    let mut objects = Vec::with_capacity(count);
    for _ in 0..count {
        if off + 8 > data.len() {
            return Ok(None);
        }
        let len = u64::from_le_bytes([
            data[off],
            data[off + 1],
            data[off + 2],
            data[off + 3],
            data[off + 4],
            data[off + 5],
            data[off + 6],
            data[off + 7],
        ]) as usize;
        off += 8;
        if off + len > data.len() {
            return Ok(None);
        }
        objects.push(data[off..off + len].to_vec());
        off += len;
    }
    Ok(Some(objects))
}

/// Compile (or load from disk cache) and map all ARM11 functions into executable memory.
pub fn compile_or_load_cached<P: AsRef<Path>>(
    cache_path: P,
    functions: &[Function],
    host_symbols: &HashMap<&'static str, usize>,
) -> Result<(LoadedModule, bool)> {
    if let Some(objects) = load_cache(&cache_path)? {
        let module = LoadedModule::load_objects(&objects, host_symbols)?;
        return Ok((module, true));
    }
    let bundle = compile_functions_to_objects(functions)?;
    let _ = save_cache(&cache_path, &bundle);
    let module = LoadedModule::load_objects(&bundle.objects, host_symbols)?;
    Ok((module, false))
}
