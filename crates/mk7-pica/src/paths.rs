//! Unified cross-platform config, data, and cache directories for `mk7recomp`.
//!
//! - **Linux**: `XDG_CONFIG_HOME` / `XDG_DATA_HOME` / `XDG_CACHE_HOME` (with `~/.config`, `~/.local/share`, `~/.cache` fallbacks)
//! - **Windows**: `%APPDATA%\mk7recomp` (config & data), `%LOCALAPPDATA%\mk7recomp\cache` (cache)
//! - **macOS**: `~/Library/Application Support/mk7recomp` (config & data), `~/Library/Caches/mk7recomp` (cache)

use std::path::PathBuf;

const APP_NAME: &str = "mk7recomp";

fn env_nonempty(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

#[cfg(target_os = "windows")]
fn resolve_config_dir() -> PathBuf {
    env_nonempty("APPDATA")
        .or_else(|| env_nonempty("USERPROFILE").map(|h| h.join("AppData").join("Roaming")))
        .map(|p| p.join(APP_NAME))
        .unwrap_or_else(|| PathBuf::from(APP_NAME))
}

#[cfg(target_os = "macos")]
fn resolve_config_dir() -> PathBuf {
    env_nonempty("HOME")
        .map(|h| h.join("Library").join("Application Support").join(APP_NAME))
        .unwrap_or_else(|| PathBuf::from(APP_NAME))
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
fn resolve_config_dir() -> PathBuf {
    env_nonempty("XDG_CONFIG_HOME")
        .map(|p| p.join(APP_NAME))
        .or_else(|| env_nonempty("HOME").map(|h| h.join(".config").join(APP_NAME)))
        .unwrap_or_else(|| PathBuf::from("."))
}

#[cfg(target_os = "windows")]
fn resolve_data_dir() -> PathBuf {
    resolve_config_dir()
}

#[cfg(target_os = "macos")]
fn resolve_data_dir() -> PathBuf {
    resolve_config_dir()
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
fn resolve_data_dir() -> PathBuf {
    env_nonempty("XDG_DATA_HOME")
        .map(|p| p.join(APP_NAME))
        .or_else(|| env_nonempty("HOME").map(|h| h.join(".local").join("share").join(APP_NAME)))
        .unwrap_or_else(|| PathBuf::from("save"))
}

#[cfg(target_os = "windows")]
fn resolve_cache_dir() -> PathBuf {
    env_nonempty("LOCALAPPDATA")
        .or_else(|| env_nonempty("USERPROFILE").map(|h| h.join("AppData").join("Local")))
        .map(|p| p.join(APP_NAME).join("cache"))
        .unwrap_or_else(|| PathBuf::from("cache"))
}

#[cfg(target_os = "macos")]
fn resolve_cache_dir() -> PathBuf {
    env_nonempty("HOME")
        .map(|h| h.join("Library").join("Caches").join(APP_NAME))
        .unwrap_or_else(|| PathBuf::from("cache"))
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
fn resolve_cache_dir() -> PathBuf {
    env_nonempty("XDG_CACHE_HOME")
        .map(|p| p.join(APP_NAME))
        .or_else(|| env_nonempty("HOME").map(|h| h.join(".cache").join(APP_NAME)))
        .unwrap_or_else(|| PathBuf::from("cache"))
}

/// Directory for user configuration (`settings.json`).
pub fn config_dir() -> PathBuf {
    resolve_config_dir()
}

/// Directory for persistent user data (saves, texture packs, runtime libraries).
pub fn data_dir() -> PathBuf {
    resolve_data_dir()
}

/// Directory for regenerable caches (`.mk7o`, `vk_pipeline_cache.bin`, target lists).
pub fn cache_dir() -> PathBuf {
    resolve_cache_dir()
}

/// Path to `settings.json`.
pub fn settings_path() -> PathBuf {
    config_dir().join("settings.json")
}

/// Root directory for PNG texture dump/load packs.
pub fn textures_dir() -> PathBuf {
    data_dir().join("textures")
}

/// Directory for downloaded optional runtime libraries (e.g. `libMoltenVK.dylib` on macOS).
pub fn runtime_dir() -> PathBuf {
    data_dir().join("runtime")
}

/// Format a target-isolated `.mk7o` cache filename so caches never collide across OS/arch.
pub fn object_cache_filename(sha16: &str) -> String {
    format!(
        "{}_{}-{}.mk7o",
        sha16,
        std::env::consts::ARCH,
        std::env::consts::OS
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_end_with_app_components() {
        assert!(settings_path().ends_with("settings.json"));
        assert!(textures_dir().ends_with("textures"));
        assert!(runtime_dir().ends_with("runtime"));
        let obj = object_cache_filename("0123456789abcdef");
        assert!(obj.starts_with("0123456789abcdef_"));
        assert!(obj.contains(std::env::consts::ARCH));
        assert!(obj.contains(std::env::consts::OS));
        assert!(obj.ends_with(".mk7o"));
    }
}
