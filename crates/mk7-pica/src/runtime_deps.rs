//! Cross-platform Vulkan loader discovery, macOS MoltenVK first-run bootstrap,
//! and portability extension setup.

use std::ffi::CStr;

use ash::{vk, Entry};

use crate::{PicaError, Result};

#[cfg(target_os = "macos")]
const MOLTENVK_VERSION: &str = "v1.4.2";
#[cfg(target_os = "macos")]
const MOLTENVK_URL: &str =
    "https://github.com/KhronosGroup/MoltenVK/releases/download/v1.4.2/MoltenVK-macos.tar";
#[cfg(target_os = "macos")]
const MOLTENVK_SHA256: &str =
    "f95765a6229cb7b915990a2890ce12ebe36a730b021545d3d52ae69ce4c4024e";

/// Load the Vulkan entry point (`ash::Entry`), with platform-specific discovery:
/// - **Linux**: system `libvulkan.so.1`.
/// - **Windows**: driver-supplied `vulkan-1.dll` (with actionable error if missing).
/// - **macOS**: system Vulkan/MoltenVK, Homebrew MoltenVK, cached runtime dylib, or
///   first-run SHA-256-verified download from the official `KhronosGroup/MoltenVK` release.
pub fn load_vulkan_entry() -> Result<Entry> {
    match unsafe { Entry::load() } {
        Ok(entry) => return Ok(entry),
        Err(err) => {
            #[cfg(target_os = "windows")]
            {
                return Err(PicaError::Vulkan(format!(
                    "failed to load vulkan-1.dll ({err}). Please install or update your GPU driver (NVIDIA, AMD, or Intel) to enable Vulkan support."
                )));
            }
            #[cfg(target_os = "macos")]
            {
                let _ = err;
                return load_or_bootstrap_moltenvk();
            }
            #[cfg(not(any(target_os = "windows", target_os = "macos")))]
            {
                return Err(PicaError::Vulkan(err.to_string()));
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn load_or_bootstrap_moltenvk() -> Result<Entry> {
    use std::path::Path;

    let cached = crate::paths::runtime_dir().join("libMoltenVK.dylib");
    let candidates = [
        std::path::PathBuf::from("/opt/homebrew/lib/libMoltenVK.dylib"),
        std::path::PathBuf::from("/usr/local/lib/libMoltenVK.dylib"),
        cached.clone(),
    ];
    for p in &candidates {
        if p.exists() {
            if let Ok(entry) = unsafe { Entry::load_from(p) } {
                return Ok(entry);
            }
        }
    }

    bootstrap_moltenvk(&cached)?;
    if !Path::new(&cached).exists() {
        return Err(PicaError::Vulkan(
            "MoltenVK bootstrap finished without producing libMoltenVK.dylib".into(),
        ));
    }
    unsafe { Entry::load_from(&cached) }
        .map_err(|e| PicaError::Vulkan(format!("failed to load downloaded MoltenVK: {e}")))
}

#[cfg(target_os = "macos")]
fn bootstrap_moltenvk(dest_dylib: &std::path::Path) -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::fs;
    use std::process::Command;

    let runtime_dir = dest_dylib
        .parent()
        .ok_or_else(|| PicaError::Vulkan("invalid MoltenVK destination path".into()))?;
    fs::create_dir_all(runtime_dir)
        .map_err(|e| PicaError::Vulkan(format!("create runtime dir: {e}")))?;

    let tar_path = runtime_dir.join(format!("MoltenVK-{MOLTENVK_VERSION}-macos.tar"));
    eprintln!(
        "[vulkan] Vulkan/MoltenVK not found on system; downloading official MoltenVK {MOLTENVK_VERSION}..."
    );
    let dl = Command::new("/usr/bin/curl")
        .args(["-fsSL", "--retry", "3", "-o"])
        .arg(&tar_path)
        .arg(MOLTENVK_URL)
        .status()
        .map_err(|e| PicaError::Vulkan(format!("failed to invoke curl: {e}")))?;
    if !dl.success() {
        let _ = fs::remove_file(&tar_path);
        return Err(PicaError::Vulkan(format!(
            "failed to download MoltenVK from {MOLTENVK_URL} (curl exit: {dl})"
        )));
    }

    let tar_bytes = fs::read(&tar_path).map_err(|e| {
        let _ = fs::remove_file(&tar_path);
        PicaError::Vulkan(format!("failed to read downloaded MoltenVK archive: {e}"))
    })?;
    let actual_sha = hex::encode(Sha256::digest(&tar_bytes));
    drop(tar_bytes);
    if actual_sha != MOLTENVK_SHA256 {
        let _ = fs::remove_file(&tar_path);
        return Err(PicaError::Vulkan(format!(
            "MoltenVK SHA-256 mismatch: expected {MOLTENVK_SHA256}, got {actual_sha}"
        )));
    }

    let list_out = Command::new("/usr/bin/tar")
        .arg("-tf")
        .arg(&tar_path)
        .output()
        .map_err(|e| {
            let _ = fs::remove_file(&tar_path);
            PicaError::Vulkan(format!("failed to list MoltenVK archive: {e}"))
        })?;
    if !list_out.status.success() {
        let _ = fs::remove_file(&tar_path);
        return Err(PicaError::Vulkan("failed to inspect MoltenVK tarball".into()));
    }
    let listing = String::from_utf8_lossy(&list_out.stdout);
    let entry_path = listing
        .lines()
        .find(|l| l.ends_with("dynamic/dylib/macOS/libMoltenVK.dylib"))
        .map(str::to_string);
    let Some(entry_path) = entry_path else {
        let _ = fs::remove_file(&tar_path);
        return Err(PicaError::Vulkan(
            "could not locate dynamic/dylib/macOS/libMoltenVK.dylib inside archive".into(),
        ));
    };

    let extract_out = Command::new("/usr/bin/tar")
        .arg("-xf")
        .arg(&tar_path)
        .arg("-O")
        .arg(&entry_path)
        .output()
        .map_err(|e| {
            let _ = fs::remove_file(&tar_path);
            PicaError::Vulkan(format!("failed to extract libMoltenVK.dylib: {e}"))
        })?;
    let _ = fs::remove_file(&tar_path);
    if !extract_out.status.success() || extract_out.stdout.is_empty() {
        return Err(PicaError::Vulkan(
            "tar extraction of libMoltenVK.dylib failed".into(),
        ));
    }

    fs::write(dest_dylib, &extract_out.stdout)
        .map_err(|e| PicaError::Vulkan(format!("failed to write libMoltenVK.dylib: {e}")))?;
    eprintln!(
        "[vulkan] Verified and installed MoltenVK {MOLTENVK_VERSION} to {}",
        dest_dylib.display()
    );
    Ok(())
}

/// Create a Vulkan `Instance`, enabling `VK_KHR_portability_enumeration` on macOS (MoltenVK)
/// when advertised by the loader.
pub fn create_vulkan_instance(
    entry: &Entry,
    app_info: &vk::ApplicationInfo<'_>,
) -> Result<ash::Instance> {
    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut exts: Vec<*const std::ffi::c_char> = Vec::new();
    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut flags = vk::InstanceCreateFlags::empty();

    #[cfg(target_os = "macos")]
    {
        if let Ok(props) = unsafe { entry.enumerate_instance_extension_properties(None) } {
            let target = ash::khr::portability_enumeration::NAME;
            if props.iter().any(|p| {
                let name = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };
                name == target
            }) {
                exts.push(target.as_ptr());
                flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
            }
        }
    }

    let inst_info = vk::InstanceCreateInfo::default()
        .application_info(app_info)
        .flags(flags)
        .enabled_extension_names(&exts);
    unsafe { entry.create_instance(&inst_info, None) }
        .map_err(|e| PicaError::Vulkan(format!("create_instance: {e}")))
}

/// Return required device extension names for `phys` (enables `VK_KHR_portability_subset` on
/// MoltenVK when advertised, as required by the Vulkan specification).
pub fn required_device_extensions(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
) -> Vec<*const std::ffi::c_char> {
    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut exts = Vec::new();
    #[cfg(target_os = "macos")]
    {
        const PORTABILITY_SUBSET: &CStr = c"VK_KHR_portability_subset";
        if let Ok(props) = unsafe { instance.enumerate_device_extension_properties(phys) } {
            if props.iter().any(|p| {
                let name = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };
                name == PORTABILITY_SUBSET
            }) {
                exts.push(PORTABILITY_SUBSET.as_ptr());
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (instance, phys, CStr::from_bytes_with_nul(b"\0"));
    }
    exts
}
