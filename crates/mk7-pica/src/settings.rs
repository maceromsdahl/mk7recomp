//! User-configurable keybinds and live graphics settings, persisted to JSON.

use std::fs;
use std::path::{Path, PathBuf};

use sdl2::keyboard::Scancode;
use serde::{Deserialize, Serialize};

/// All rebindable 3DS actions in display order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindAction {
    A,
    B,
    X,
    Y,
    L,
    R,
    Start,
    Select,
    CpadUp,
    CpadDown,
    CpadLeft,
    CpadRight,
    DpadUp,
    DpadDown,
    DpadLeft,
    DpadRight,
}

impl BindAction {
    pub const ALL: [BindAction; 16] = [
        BindAction::CpadUp,
        BindAction::CpadDown,
        BindAction::CpadLeft,
        BindAction::CpadRight,
        BindAction::A,
        BindAction::B,
        BindAction::R,
        BindAction::L,
        BindAction::X,
        BindAction::Y,
        BindAction::Start,
        BindAction::Select,
        BindAction::DpadUp,
        BindAction::DpadDown,
        BindAction::DpadLeft,
        BindAction::DpadRight,
    ];

    pub fn label(self) -> &'static str {
        match self {
            BindAction::A => "A (Accelerate / Confirm)",
            BindAction::B => "B (Brake / Back)",
            BindAction::X => "X",
            BindAction::Y => "Y",
            BindAction::L => "L (Item)",
            BindAction::R => "R (Hop / Drift)",
            BindAction::Start => "Start (Pause)",
            BindAction::Select => "Select",
            BindAction::CpadUp => "Circle Pad Up",
            BindAction::CpadDown => "Circle Pad Down",
            BindAction::CpadLeft => "Circle Pad Left",
            BindAction::CpadRight => "Circle Pad Right",
            BindAction::DpadUp => "D-Pad Up",
            BindAction::DpadDown => "D-Pad Down",
            BindAction::DpadLeft => "D-Pad Left",
            BindAction::DpadRight => "D-Pad Right",
        }
    }

    pub fn button_bit(self) -> u32 {
        match self {
            BindAction::A => 1 << 0,
            BindAction::B => 1 << 1,
            BindAction::Select => 1 << 2,
            BindAction::Start => 1 << 3,
            BindAction::DpadRight => 1 << 4,
            BindAction::DpadLeft => 1 << 5,
            BindAction::DpadUp => 1 << 6,
            BindAction::DpadDown => 1 << 7,
            BindAction::R => 1 << 8,
            BindAction::L => 1 << 9,
            BindAction::X => 1 << 10,
            BindAction::Y => 1 << 11,
            BindAction::CpadRight => 1 << 28,
            BindAction::CpadLeft => 1 << 29,
            BindAction::CpadUp => 1 << 30,
            BindAction::CpadDown => 1 << 31,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Keybinds {
    pub a: String,
    pub b: String,
    pub x: String,
    pub y: String,
    pub l: String,
    pub r: String,
    pub start: String,
    pub select: String,
    pub cpad_up: String,
    pub cpad_down: String,
    pub cpad_left: String,
    pub cpad_right: String,
    pub dpad_up: String,
    pub dpad_down: String,
    pub dpad_left: String,
    pub dpad_right: String,
}

impl Default for Keybinds {
    fn default() -> Self {
        Self {
            a: "Z".into(),
            b: "X".into(),
            x: "I".into(),
            y: "U".into(),
            l: "Q".into(),
            r: "E".into(),
            start: "Return".into(),
            select: "Tab".into(),
            cpad_up: "Up".into(),
            cpad_down: "Down".into(),
            cpad_left: "Left".into(),
            cpad_right: "Right".into(),
            dpad_up: "W".into(),
            dpad_down: "S".into(),
            dpad_left: "A".into(),
            dpad_right: "D".into(),
        }
    }
}

impl Keybinds {
    pub fn get_name(&self, action: BindAction) -> &str {
        match action {
            BindAction::A => &self.a,
            BindAction::B => &self.b,
            BindAction::X => &self.x,
            BindAction::Y => &self.y,
            BindAction::L => &self.l,
            BindAction::R => &self.r,
            BindAction::Start => &self.start,
            BindAction::Select => &self.select,
            BindAction::CpadUp => &self.cpad_up,
            BindAction::CpadDown => &self.cpad_down,
            BindAction::CpadLeft => &self.cpad_left,
            BindAction::CpadRight => &self.cpad_right,
            BindAction::DpadUp => &self.dpad_up,
            BindAction::DpadDown => &self.dpad_down,
            BindAction::DpadLeft => &self.dpad_left,
            BindAction::DpadRight => &self.dpad_right,
        }
    }

    pub fn set_scancode(&mut self, action: BindAction, sc: Scancode) {
        let name = sc.name();
        let slot = match action {
            BindAction::A => &mut self.a,
            BindAction::B => &mut self.b,
            BindAction::X => &mut self.x,
            BindAction::Y => &mut self.y,
            BindAction::L => &mut self.l,
            BindAction::R => &mut self.r,
            BindAction::Start => &mut self.start,
            BindAction::Select => &mut self.select,
            BindAction::CpadUp => &mut self.cpad_up,
            BindAction::CpadDown => &mut self.cpad_down,
            BindAction::CpadLeft => &mut self.cpad_left,
            BindAction::CpadRight => &mut self.cpad_right,
            BindAction::DpadUp => &mut self.dpad_up,
            BindAction::DpadDown => &mut self.dpad_down,
            BindAction::DpadLeft => &mut self.dpad_left,
            BindAction::DpadRight => &mut self.dpad_right,
        };
        *slot = name.to_string();
    }

    pub fn scancode(&self, action: BindAction) -> Option<Scancode> {
        Scancode::from_name(self.get_name(action))
    }
}

/// Supported host presentation frame rate presets (`60` is native 3DS rate).
pub const FRAME_RATE_PRESETS: [u32; 5] = [60, 100, 144, 240, 360];

pub fn frame_rate_label(fps: u32) -> &'static str {
    match fps {
        60 => "60 FPS (native)",
        100 => "100 FPS",
        144 => "144 FPS",
        240 => "240 FPS",
        360 => "360 FPS",
        _ => "60 FPS (native)",
    }
}

pub fn clamp_frame_rate_preset(fps: u32) -> u32 {
    if FRAME_RATE_PRESETS.contains(&fps) {
        fps
    } else {
        60
    }
}

/// Dual-screen presentation layout presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ScreenLayout {
    #[default]
    Stacked,
    SideBySide,
    TopWithPip,
    TopOnly,
}

impl ScreenLayout {
    pub const ALL: [ScreenLayout; 4] = [
        ScreenLayout::Stacked,
        ScreenLayout::SideBySide,
        ScreenLayout::TopWithPip,
        ScreenLayout::TopOnly,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ScreenLayout::Stacked => "Stacked (Classic)",
            ScreenLayout::SideBySide => "Side-by-Side (16:9)",
            ScreenLayout::TopWithPip => "Top + Bottom PiP",
            ScreenLayout::TopOnly => "Top Screen Only",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioSettings {
    pub enabled: bool,
    pub volume: f32,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            volume: 0.8,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ControllerSettings {
    pub enabled: bool,
    pub deadzone: f32,
    /// When `true`, East button (`B` on Xbox) maps to 3DS `A` (physical Nintendo layout).
    pub nintendo_face_layout: bool,
}

impl Default for ControllerSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            deadzone: 0.15,
            nintendo_face_layout: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphicsSettings {
    /// Initial integer window scale (`1` = 400x480, `2` = 800x960, `3` = 1200x1440).
    pub window_scale: u32,
    /// Native internal GPU render resolution multiplier (`1` = 400x240, `2` = 800x480, `3` = 1200x720, `4` = 1600x960).
    pub render_scale: u32,
    pub fullscreen: bool,
    pub vsync: bool,
    /// Presentation scaling filter (`false` = Nearest/crisp, `true` = Linear/smooth).
    pub present_linear_filter: bool,
    /// PICA200 Vulkan 3D texture filtering (`true` = Linear, `false` = Nearest).
    pub tex3d_linear_filter: bool,
    /// Skip discarded stereoscopic right-eye pass for maximum single-screen performance.
    pub skip_right_eye_pass: bool,
    /// Show compact FPS counter in the top-left corner.
    pub show_fps: bool,
    /// Show detailed performance stats card (guest/host FPS, frame time sparkline, draw calls, cache stats).
    pub show_perf_stats: bool,
    /// Dual-screen presentation layout preset.
    pub screen_layout: ScreenLayout,
    /// Host presentation target frame rate (`60` native, or `100`/`144`/`240`/`360`).
    pub frame_rate: u32,
    /// GPU temporal frame interpolation between consecutive 60 Hz guest frames when `frame_rate > 60`.
    pub interpolation: bool,
    /// Legacy 60 FPS cap flag kept for JSON backward compatibility.
    pub limit_60fps: bool,
    /// Dump decoded textures as PNGs to `~/.local/share/mk7recomp/textures/dump/` (Phase C).
    pub dump_textures: bool,
    /// Replace decoded textures with matching PNGs from `~/.local/share/mk7recomp/textures/load/` (Phase C).
    pub replace_textures: bool,
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self {
            window_scale: 2,
            render_scale: 2,
            fullscreen: false,
            vsync: true,
            present_linear_filter: false,
            tex3d_linear_filter: true,
            skip_right_eye_pass: true,
            show_fps: false,
            show_perf_stats: false,
            screen_layout: ScreenLayout::Stacked,
            frame_rate: 60,
            interpolation: true,
            limit_60fps: true,
            dump_textures: false,
            replace_textures: false,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub keybinds: Keybinds,
    pub graphics: GraphicsSettings,
    pub audio: AudioSettings,
    pub controller: ControllerSettings,
}

impl AppSettings {
    pub fn default_path() -> PathBuf {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            PathBuf::from(xdg).join("mk7recomp").join("settings.json")
        } else if let Ok(home) = std::env::var("HOME") {
            PathBuf::from(home)
                .join(".config")
                .join("mk7recomp")
                .join("settings.json")
        } else {
            PathBuf::from("settings.json")
        }
    }

    pub fn load_or_default(path: &Path) -> Self {
        let Ok(text) = fs::read_to_string(path) else {
            return Self::default();
        };
        let mut s: Self = serde_json::from_str(&text).unwrap_or_default();
        s.graphics.window_scale = s.graphics.window_scale.clamp(1, 3);
        s.graphics.render_scale = s.graphics.render_scale.clamp(1, 4);
        s.graphics.frame_rate = clamp_frame_rate_preset(s.graphics.frame_rate);
        s.audio.volume = if s.audio.volume.is_finite() {
            s.audio.volume.clamp(0.0, 1.5)
        } else {
            0.8
        };
        s.controller.deadzone = if s.controller.deadzone.is_finite() {
            s.controller.deadzone.clamp(0.0, 0.5)
        } else {
            0.15
        };
        s
    }

    pub fn save(&self, path: &Path) {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = fs::write(path, json);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_keybinds_resolve_to_valid_scancodes() {
        let kb = Keybinds::default();
        for action in BindAction::ALL {
            assert!(
                kb.scancode(action).is_some(),
                "default keybind {:?} -> {:?} did not resolve to an SDL2 scancode",
                action,
                kb.get_name(action)
            );
        }
    }

    #[test]
    fn settings_json_round_trip() {
        let mut s = AppSettings::default();
        s.keybinds.set_scancode(BindAction::A, Scancode::Space);
        s.graphics.window_scale = 3;
        s.graphics.render_scale = 4;
        s.graphics.present_linear_filter = true;
        s.graphics.show_fps = true;
        s.graphics.frame_rate = 360;
        s.graphics.interpolation = false;
        let json = serde_json::to_string(&s).unwrap();
        let back: AppSettings = serde_json::from_str(&json).unwrap();
        assert_eq!(back.keybinds.scancode(BindAction::A), Some(Scancode::Space));
        assert_eq!(back.graphics.window_scale, 3);
        assert_eq!(back.graphics.render_scale, 4);
        assert!(back.graphics.present_linear_filter);
        assert!(back.graphics.show_fps);
        assert_eq!(back.graphics.frame_rate, 360);
        assert!(!back.graphics.interpolation);
    }

    #[test]
    fn frame_rate_presets_and_labels() {
        assert_eq!(FRAME_RATE_PRESETS, [60, 100, 144, 240, 360]);
        assert_eq!(frame_rate_label(60), "60 FPS (native)");
        assert_eq!(frame_rate_label(100), "100 FPS");
        assert_eq!(frame_rate_label(144), "144 FPS");
        assert_eq!(frame_rate_label(240), "240 FPS");
        assert_eq!(frame_rate_label(360), "360 FPS");
        assert_eq!(clamp_frame_rate_preset(120), 60);
        assert_eq!(clamp_frame_rate_preset(240), 240);
    }
}
