//! Faithful 3DS dual-screen SDL2 presenter (`400x240` top + `320x240` bottom)
//! with pre-launch Vulkan shader loading progress bar, live framebuffer upload,
//! Dear ImGui F1 settings overlay (keybinds + graphics options), and keyboard/mouse input polling.

use std::ffi::c_void;
use std::path::PathBuf;
use std::time::Instant;

use sdl2::keyboard::Scancode;
use sdl2::pixels::Color;
use sdl2::rect::Rect;
use sdl2::render::{Canvas, TextureCreator};
use sdl2::sys;
use sdl2::video::{FullscreenType, Window, WindowContext};
use sdl2::EventPump;

use crate::audio::{SdlAudioOut, AUDIO_CHANNELS, AUDIO_SAMPLE_RATE};
use crate::imgui_sdl::{DetectedController, ImguiSdlOverlay, PerfSnapshot};
use crate::settings::{clamp_frame_rate_preset, AppSettings, BindAction, ScreenLayout};
use crate::vulkan::{
    BOTTOM_SCREEN_HEIGHT, BOTTOM_SCREEN_WIDTH, TOP_SCREEN_HEIGHT, TOP_SCREEN_WIDTH,
};
use crate::{PicaError, Result};

/// Compute the temporal interpolation blend alpha (`0..=255`) between previous and current frames.
pub fn interpolation_alpha(elapsed_secs: f32, est_dt_secs: f32) -> u8 {
    let dt = est_dt_secs.max(1.0 / 240.0);
    let t = (elapsed_secs / dt).clamp(0.0, 1.0);
    (t * 255.0).round() as u8
}

/// Owned streaming `SDL_Texture` using `XBGR8888` (`[R, G, B, X]` on little-endian)
/// so alpha bytes left `< 255` by guest UI/fade passes never corrupt temporal blending.
struct RawTex {
    raw: *mut sys::SDL_Texture,
}

impl RawTex {
    fn create(
        renderer: *mut sys::SDL_Renderer,
        w: u32,
        h: u32,
        scale_mode: sys::SDL_ScaleMode,
    ) -> Option<Self> {
        let raw = unsafe {
            sys::SDL_CreateTexture(
                renderer,
                sys::SDL_PixelFormatEnum::SDL_PIXELFORMAT_XBGR8888 as u32,
                sys::SDL_TextureAccess::SDL_TEXTUREACCESS_STREAMING as i32,
                w as i32,
                h as i32,
            )
        };
        if raw.is_null() {
            return None;
        }
        let tex = Self { raw };
        tex.set_scale_mode(scale_mode);
        Some(tex)
    }

    fn set_scale_mode(&self, mode: sys::SDL_ScaleMode) {
        unsafe {
            sys::SDL_SetTextureScaleMode(self.raw, mode);
        }
    }

    fn update(&mut self, rgba: &[u8], w: u32) {
        unsafe {
            sys::SDL_UpdateTexture(
                self.raw,
                std::ptr::null(),
                rgba.as_ptr() as *const c_void,
                (w * 4) as i32,
            );
        }
    }

    fn draw_opaque(&self, renderer: *mut sys::SDL_Renderer, dst: &sys::SDL_Rect) {
        unsafe {
            sys::SDL_SetTextureBlendMode(self.raw, sys::SDL_BlendMode::SDL_BLENDMODE_NONE);
            sys::SDL_RenderCopy(renderer, self.raw, std::ptr::null(), dst);
        }
    }

    fn draw_blended(&self, renderer: *mut sys::SDL_Renderer, dst: &sys::SDL_Rect, alpha: u8) {
        unsafe {
            sys::SDL_SetTextureBlendMode(self.raw, sys::SDL_BlendMode::SDL_BLENDMODE_BLEND);
            sys::SDL_SetTextureAlphaMod(self.raw, alpha);
            sys::SDL_RenderCopy(renderer, self.raw, std::ptr::null(), dst);
        }
    }
}

impl Drop for RawTex {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                sys::SDL_DestroyTexture(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Double-buffered GPU texture pair for zero-copy temporal frame interpolation.
struct InterpScreen {
    curr: Option<RawTex>,
    prev: Option<RawTex>,
    size: (u32, u32),
    last_seq: u64,
    last_swap: Instant,
    est_dt: f32,
    has_prev: bool,
}

impl InterpScreen {
    fn new() -> Self {
        Self {
            curr: None,
            prev: None,
            size: (0, 0),
            last_seq: u64::MAX,
            last_swap: Instant::now(),
            est_dt: 1.0 / 60.0,
            has_prev: false,
        }
    }

    fn clear(&mut self) {
        self.curr = None;
        self.prev = None;
        self.size = (0, 0);
        self.last_seq = u64::MAX;
        self.has_prev = false;
    }

    fn set_scale_mode(&self, mode: sys::SDL_ScaleMode) {
        if let Some(t) = self.curr.as_ref() {
            t.set_scale_mode(mode);
        }
        if let Some(t) = self.prev.as_ref() {
            t.set_scale_mode(mode);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_if_dirty(
        &mut self,
        renderer: *mut sys::SDL_Renderer,
        rgba: &[u8],
        w: u32,
        h: u32,
        seq: u64,
        scale_mode: sys::SDL_ScaleMode,
        now: Instant,
    ) {
        if self.curr.is_none() || self.size != (w, h) {
            self.curr = RawTex::create(renderer, w, h, scale_mode);
            self.prev = RawTex::create(renderer, w, h, scale_mode);
            self.size = (w, h);
            self.last_seq = u64::MAX;
            self.has_prev = false;
        }
        if seq != self.last_seq && rgba.len() >= (w * h * 4) as usize {
            if self.last_seq != u64::MAX {
                let raw_dt = (now - self.last_swap).as_secs_f32();
                if raw_dt <= 0.1 {
                    let dt = raw_dt.clamp(0.008, 0.050);
                    self.est_dt = self.est_dt * 0.8 + dt * 0.2;
                }
                std::mem::swap(&mut self.prev, &mut self.curr);
                self.has_prev = self.prev.is_some();
            }
            if let Some(t) = self.curr.as_mut() {
                t.update(rgba, w);
            }
            self.last_seq = seq;
            self.last_swap = now;
        }
    }

    fn draw(&self, renderer: *mut sys::SDL_Renderer, dst: Rect, interpolate: bool, now: Instant) {
        let dst_raw = sys::SDL_Rect {
            x: dst.x(),
            y: dst.y(),
            w: dst.width() as i32,
            h: dst.height() as i32,
        };
        if interpolate && self.has_prev {
            let alpha = interpolation_alpha((now - self.last_swap).as_secs_f32(), self.est_dt);
            if alpha == 0 {
                if let Some(prev) = self.prev.as_ref() {
                    prev.draw_opaque(renderer, &dst_raw);
                }
            } else if alpha == 255 {
                if let Some(curr) = self.curr.as_ref() {
                    curr.draw_opaque(renderer, &dst_raw);
                }
            } else {
                if let Some(prev) = self.prev.as_ref() {
                    prev.draw_opaque(renderer, &dst_raw);
                }
                if let Some(curr) = self.curr.as_ref() {
                    curr.draw_blended(renderer, &dst_raw, alpha);
                }
            }
        } else if let Some(curr) = self.curr.as_ref() {
            curr.draw_opaque(renderer, &dst_raw);
        }
    }
}

pub const DUAL_SCREEN_WIDTH: u32 = TOP_SCREEN_WIDTH;
pub const DUAL_SCREEN_HEIGHT: u32 = TOP_SCREEN_HEIGHT + BOTTOM_SCREEN_HEIGHT;

/// Input state snapshot mapped to 3DS `hid:USER` bits & analog ranges.
#[derive(Debug, Clone, Copy, Default)]
pub struct WindowInput {
    pub running: bool,
    pub held: u32,
    /// Button bits that saw a KeyDown event during this poll (catches brief taps).
    pub pressed_latch: u32,
    pub circle_x: i16,
    pub circle_y: i16,
    pub touch_x: u16,
    pub touch_y: u16,
    pub touch_down: bool,
    pub touch_latch: bool,
}

/// Compute destination rects for the top (`400x240`) and optional bottom (`320x240`) screens
/// inside an output window of size `out_w x out_h`.
pub fn compute_screen_layout(layout: ScreenLayout, out_w: u32, out_h: u32) -> (Rect, Option<Rect>) {
    let ow = out_w.max(1) as f32;
    let oh = out_h.max(1) as f32;
    match layout {
        ScreenLayout::Stacked => {
            let s = (ow / DUAL_SCREEN_WIDTH as f32)
                .min(oh / DUAL_SCREEN_HEIGHT as f32)
                .max(0.25);
            let tw = (TOP_SCREEN_WIDTH as f32 * s).round().max(1.0) as u32;
            let th = (TOP_SCREEN_HEIGHT as f32 * s).round().max(1.0) as u32;
            let bw = (BOTTOM_SCREEN_WIDTH as f32 * s).round().max(1.0) as u32;
            let bh = (BOTTOM_SCREEN_HEIGHT as f32 * s).round().max(1.0) as u32;
            let ox = ((out_w as i32) - (tw as i32)) / 2;
            let oy = ((out_h as i32) - ((th + bh) as i32)) / 2;
            let bx = ox + ((tw as i32) - (bw as i32)) / 2;
            let by = oy + (th as i32);
            (Rect::new(ox, oy, tw, th), Some(Rect::new(bx, by, bw, bh)))
        }
        ScreenLayout::SideBySide => {
            let total_w = (TOP_SCREEN_WIDTH + BOTTOM_SCREEN_WIDTH) as f32;
            let s = (ow / total_w)
                .min(oh / TOP_SCREEN_HEIGHT as f32)
                .max(0.25);
            let tw = (TOP_SCREEN_WIDTH as f32 * s).round().max(1.0) as u32;
            let th = (TOP_SCREEN_HEIGHT as f32 * s).round().max(1.0) as u32;
            let bw = (BOTTOM_SCREEN_WIDTH as f32 * s).round().max(1.0) as u32;
            let bh = (BOTTOM_SCREEN_HEIGHT as f32 * s).round().max(1.0) as u32;
            let ox = ((out_w as i32) - ((tw + bw) as i32)) / 2;
            let oy = ((out_h as i32) - (th as i32)) / 2;
            (Rect::new(ox, oy, tw, th), Some(Rect::new(ox + tw as i32, oy, bw, bh)))
        }
        ScreenLayout::TopWithPip => {
            let s = (ow / TOP_SCREEN_WIDTH as f32)
                .min(oh / TOP_SCREEN_HEIGHT as f32)
                .max(0.25);
            let tw = (TOP_SCREEN_WIDTH as f32 * s).round().max(1.0) as u32;
            let th = (TOP_SCREEN_HEIGHT as f32 * s).round().max(1.0) as u32;
            let ox = ((out_w as i32) - (tw as i32)) / 2;
            let oy = ((out_h as i32) - (th as i32)) / 2;
            let pip_w = ((tw as f32) * 0.28).round().max(80.0) as u32;
            let pip_h = (pip_w * BOTTOM_SCREEN_HEIGHT) / BOTTOM_SCREEN_WIDTH;
            let pad = 8i32;
            let bx = (ox + tw as i32 - pip_w as i32 - pad).max(0);
            let by = (oy + th as i32 - pip_h as i32 - pad).max(0);
            (Rect::new(ox, oy, tw, th), Some(Rect::new(bx, by, pip_w, pip_h)))
        }
        ScreenLayout::TopOnly => {
            let s = (ow / TOP_SCREEN_WIDTH as f32)
                .min(oh / TOP_SCREEN_HEIGHT as f32)
                .max(0.25);
            let tw = (TOP_SCREEN_WIDTH as f32 * s).round().max(1.0) as u32;
            let th = (TOP_SCREEN_HEIGHT as f32 * s).round().max(1.0) as u32;
            let ox = ((out_w as i32) - (tw as i32)) / 2;
            let oy = ((out_h as i32) - (th as i32)) / 2;
            (Rect::new(ox, oy, tw, th), None)
        }
    }
}

/// Map raw SDL2 analog stick coordinates (`-32768..=32767`, Y-down) into 3DS Circle Pad (`-156..=156`, Y-up)
/// with a smooth radial deadzone.
pub fn apply_radial_deadzone(raw_x: i16, raw_y: i16, deadzone: f32) -> (i16, i16) {
    let x = raw_x as f32 / 32767.0;
    let y = -(raw_y as f32) / 32767.0;
    let mag = (x * x + y * y).sqrt();
    let dz = deadzone.clamp(0.0, 0.9);
    if mag <= dz {
        return (0, 0);
    }
    let scaled = ((mag - dz) / (1.0 - dz)).min(1.0);
    let nx = (x / mag) * scaled * 156.0;
    let ny = (y / mag) * scaled * 156.0;
    (nx.round().clamp(-156.0, 156.0) as i16, ny.round().clamp(-156.0, 156.0) as i16)
}

/// Return `true` when an SDL2 joystick/controller name belongs to a non-gamepad HID device
/// (e.g. analog/Hall-Effect keyboards such as `GMMK 3 HE` or `Wooting`, mice, headsets) that
/// falsely expose joystick axes pinned at extremes.
pub fn is_likely_non_gamepad(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "gmmk",
        "wooting",
        "keychron",
        "keyboard",
        "kbd",
        "keypad",
        "mouse",
        "trackpad",
        "touchpad",
        "headset",
        "consumer control",
        "system control",
        "power button",
        "webcam",
        "hall effect",
        " he ",
        " he(",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

/// Guards an analog stick axis against devices whose idle value is pinned at `±32768`.
#[derive(Debug, Clone, Copy, Default)]
pub struct StickAxisGuard {
    pinned_at_open: bool,
}

impl StickAxisGuard {
    pub fn from_initial(raw: i16) -> Self {
        Self {
            pinned_at_open: raw.unsigned_abs() >= 30_000,
        }
    }

    pub fn filter(&mut self, raw: i16) -> i16 {
        if self.pinned_at_open {
            if raw.unsigned_abs() < 16_000 {
                self.pinned_at_open = false;
            } else {
                return 0;
            }
        }
        raw
    }
}

/// Guards an analog trigger axis across both `0..32767` and `-32768..32767` conventions
/// and ignores triggers pinned high (`+32767`) on open.
#[derive(Debug, Clone, Copy, Default)]
pub struct TriggerAxisGuard {
    baseline: i16,
    pinned_high: bool,
}

impl TriggerAxisGuard {
    pub fn from_initial(raw: i16) -> Self {
        Self {
            baseline: raw,
            pinned_high: raw >= 30_000,
        }
    }

    pub fn is_pressed(&mut self, raw: i16) -> bool {
        if self.pinned_high {
            if raw < 16_000 {
                self.pinned_high = false;
                self.baseline = raw;
            } else {
                return false;
            }
        }
        if self.baseline < -20_000 {
            raw > 0
        } else {
            raw > 12_000
        }
    }
}

enum OpenPad {
    Mapped {
        gc: sdl2::controller::GameController,
        lx: StickAxisGuard,
        ly: StickAxisGuard,
        tl: TriggerAxisGuard,
        tr: TriggerAxisGuard,
    },
    RawJoy {
        joy: sdl2::joystick::Joystick,
        lx: StickAxisGuard,
        ly: StickAxisGuard,
    },
}

impl OpenPad {
    fn instance_id(&self) -> u32 {
        match self {
            OpenPad::Mapped { gc, .. } => gc.instance_id(),
            OpenPad::RawJoy { joy, .. } => joy.instance_id(),
        }
    }

    fn name(&self) -> String {
        match self {
            OpenPad::Mapped { gc, .. } => gc.name(),
            OpenPad::RawJoy { joy, .. } => joy.name(),
        }
    }
}

/// Window host displaying the shader preload progress bar before game launch,
/// presenting the live dual-screen 3DS output (default 2x integer scale: `800x960`),
/// hosting SDL2 audio output & GameController/USB-joystick hot-plugging, and rendering
/// the F1 Dear ImGui overlay.
pub struct DualScreenWindow {
    canvas: Canvas<Window>,
    #[allow(dead_code)]
    creator: TextureCreator<WindowContext>,
    top_screen: InterpScreen,
    bot_screen: InterpScreen,
    events: EventPump,
    gc_sub: Option<sdl2::GameControllerSubsystem>,
    joy_sub: Option<sdl2::JoystickSubsystem>,
    pads: Vec<OpenPad>,
    prev_ctrl_held: u32,
    pub audio: SdlAudioOut,
    scale: u32,
    overlay: ImguiSdlOverlay,
    pub settings: AppSettings,
    settings_path: PathBuf,
    settings_path_str: String,
    pub perf: PerfSnapshot,
    pub reload_textures_req: bool,
}

impl DualScreenWindow {
    pub fn new(title: &str, scale: u32) -> Result<Self> {
        let path = AppSettings::default_path();
        let mut settings = AppSettings::load_or_default(&path);
        if settings.graphics.window_scale == 0 {
            settings.graphics.window_scale = scale.max(1);
        }
        Self::new_with_settings(title, settings, path)
    }

    pub fn new_with_settings(
        title: &str,
        settings: AppSettings,
        settings_path: PathBuf,
    ) -> Result<Self> {
        let scale = settings.graphics.window_scale.clamp(1, 3);
        let sdl = sdl2::init().map_err(PicaError::Vulkan)?;
        let video = sdl.video().map_err(PicaError::Vulkan)?;
        let mut wb = video.window(title, DUAL_SCREEN_WIDTH * scale, DUAL_SCREEN_HEIGHT * scale);
        wb.position_centered().resizable();
        let window = wb
            .build()
            .map_err(|e| PicaError::Vulkan(e.to_string()))?;
        let mut builder = window.into_canvas().accelerated();
        if settings.graphics.vsync {
            builder = builder.present_vsync();
        }
        let mut canvas = builder
            .build()
            .map_err(|e| PicaError::Vulkan(e.to_string()))?;
        if settings.graphics.fullscreen {
            let _ = canvas.window_mut().set_fullscreen(FullscreenType::Desktop);
        }
        let creator = canvas.texture_creator();
        let events = sdl.event_pump().map_err(PicaError::Vulkan)?;
        let joy_sub = sdl.joystick().ok();
        let gc_sub = sdl.game_controller().ok();
        let audio = SdlAudioOut::open(&sdl);
        let overlay = ImguiSdlOverlay::new(&creator);
        let settings_path_str = settings_path.display().to_string();
        let mut perf = PerfSnapshot::default();
        perf.audio_active = audio.is_active();
        let mut win = Self {
            canvas,
            creator,
            top_screen: InterpScreen::new(),
            bot_screen: InterpScreen::new(),
            events,
            gc_sub,
            joy_sub,
            pads: Vec::new(),
            prev_ctrl_held: 0,
            audio,
            scale,
            overlay,
            settings,
            settings_path,
            settings_path_str,
            perf,
            reload_textures_req: false,
        };
        win.refresh_controllers();
        Ok(win)
    }

    /// Re-enumerate all attached SDL2 `GameController` and raw USB `Joystick` devices,
    /// filtering non-gamepad HID devices (e.g., Hall-Effect keyboards) in `Auto` mode.
    fn refresh_controllers(&mut self) {
        self.pads.clear();
        let mut detected = Vec::new();
        let selected = self.settings.controller.selected_device.as_deref();

        if let Some(ref joy) = self.joy_sub {
            joy.update();
            let count = joy.num_joysticks().unwrap_or(0);
            for i in 0..count {
                let raw_name = joy.name_for_index(i).unwrap_or_else(|_| format!("USB Device {i}"));
                let is_mapped = self
                    .gc_sub
                    .as_ref()
                    .map(|gc| gc.is_game_controller(i))
                    .unwrap_or(false);
                let filtered = is_likely_non_gamepad(&raw_name);
                detected.push(DetectedController {
                    name: raw_name.clone(),
                    is_mapped,
                    filtered_non_gamepad: filtered,
                });

                let should_open = match selected {
                    Some(want) => raw_name == want,
                    None => !filtered,
                };
                if !should_open {
                    let already_known = self
                        .perf
                        .detected_controllers
                        .iter()
                        .any(|d| d.name == raw_name && d.filtered_non_gamepad == filtered);
                    if filtered && selected.is_none() && !already_known {
                        eprintln!(
                            "[input] ignoring non-gamepad device '{raw_name}' (select in F1 > Controller to override)"
                        );
                    }
                    continue;
                }

                if is_mapped {
                    if let Some(ref gc_sub) = self.gc_sub {
                        if let Ok(gc) = gc_sub.open(i) {
                            let id = gc.instance_id();
                            if self.pads.iter().any(|p| p.instance_id() == id) {
                                continue;
                            }
                            gc_sub.update();
                            let pad_name = gc.name();
                            use sdl2::controller::Axis;
                            let lx = StickAxisGuard::from_initial(gc.axis(Axis::LeftX));
                            let ly = StickAxisGuard::from_initial(gc.axis(Axis::LeftY));
                            let tl = TriggerAxisGuard::from_initial(gc.axis(Axis::TriggerLeft));
                            let tr = TriggerAxisGuard::from_initial(gc.axis(Axis::TriggerRight));
                            eprintln!("[input] opened GameController '{pad_name}'");
                            self.pads.push(OpenPad::Mapped { gc, lx, ly, tl, tr });
                            continue;
                        }
                    }
                }
                if let Ok(j) = joy.open(i) {
                    let id = j.instance_id();
                    if self.pads.iter().any(|p| p.instance_id() == id) {
                        continue;
                    }
                    joy.update();
                    let jname = j.name();
                    let lx = StickAxisGuard::from_initial(j.axis(0).unwrap_or(0));
                    let ly = StickAxisGuard::from_initial(j.axis(1).unwrap_or(0));
                    eprintln!(
                        "[input] opened raw USB Joystick '{jname}' ({} axes, {} buttons, {} hats)",
                        j.num_axes(),
                        j.num_buttons(),
                        j.num_hats()
                    );
                    self.pads.push(OpenPad::RawJoy { joy: j, lx, ly });
                }
            }
        }

        self.perf.detected_controllers = detected;
        self.perf.controller_name = self.pads.first().map(OpenPad::name);
        self.prev_ctrl_held = 0;
    }

    pub fn set_current_fps(&mut self, fps: f32) {
        self.perf.host_fps = fps;
    }

    fn screen_layout(&self) -> (Rect, Option<Rect>) {
        let (out_w, out_h) = self.canvas.output_size().unwrap_or((
            DUAL_SCREEN_WIDTH * self.scale,
            DUAL_SCREEN_HEIGHT * self.scale,
        ));
        compute_screen_layout(self.settings.graphics.screen_layout, out_w, out_h)
    }

    fn present_scale_mode(&self) -> sys::SDL_ScaleMode {
        if self.settings.graphics.present_linear_filter {
            sys::SDL_ScaleMode::SDL_ScaleModeLinear
        } else {
            sys::SDL_ScaleMode::SDL_ScaleModeNearest
        }
    }

    fn apply_present_filter(&self) {
        let mode = self.present_scale_mode();
        self.top_screen.set_scale_mode(mode);
        self.bot_screen.set_scale_mode(mode);
    }

    fn apply_window_mode(&mut self) {
        let g = &self.settings.graphics;
        self.scale = g.window_scale.clamp(1, 3);
        let target_fs = if g.fullscreen {
            FullscreenType::Desktop
        } else {
            FullscreenType::Off
        };
        let _ = self.canvas.window_mut().set_fullscreen(target_fs);
        if !g.fullscreen {
            let _ = self.canvas.window_mut().set_size(
                DUAL_SCREEN_WIDTH * self.scale,
                DUAL_SCREEN_HEIGHT * self.scale,
            );
            self.canvas.window_mut().set_position(
                sdl2::video::WindowPos::Centered,
                sdl2::video::WindowPos::Centered,
            );
        }
    }

    fn apply_vsync(&mut self) {
        let vsync = i32::from(self.settings.graphics.vsync);
        unsafe {
            sys::SDL_RenderSetVSync(self.canvas.raw(), vsync);
        }
    }

    /// Render the pre-launch shader loading progress bar (`done` / `total`).
    pub fn draw_loading_bar(&mut self, done: usize, total: usize) {
        let (w, h) = self.canvas.output_size().unwrap_or((
            DUAL_SCREEN_WIDTH * self.scale,
            DUAL_SCREEN_HEIGHT * self.scale,
        ));
        self.canvas.set_draw_color(Color::RGB(18, 22, 30));
        self.canvas.clear();

        let bar_w = (w * 3) / 4;
        let bar_h = 24u32.min(h / 8);
        let bar_x = ((w - bar_w) / 2) as i32;
        let bar_y = ((h - bar_h) / 2) as i32;

        self.canvas.set_draw_color(Color::RGB(60, 72, 92));
        let _ = self.canvas.fill_rect(Rect::new(bar_x - 2, bar_y - 2, bar_w + 4, bar_h + 4));

        let frac = if total > 0 {
            (done as f32 / total as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let fill_w = (bar_w as f32 * frac) as u32;
        self.canvas.set_draw_color(Color::RGB(56, 166, 250));
        let _ = self.canvas.fill_rect(Rect::new(bar_x, bar_y, fill_w, bar_h));
        self.canvas.present();
    }

    /// Upload (only when `top_seq`/`bot_seq` advance) and present live dual-screen `RGBA8`
    /// framebuffers at their native internal resolution with optional GPU temporal interpolation
    /// plus the F1 Dear ImGui settings overlay.
    #[allow(clippy::too_many_arguments)]
    pub fn present_frames(
        &mut self,
        top_rgba: &[u8],
        top_w: u32,
        top_h: u32,
        top_seq: u64,
        bot_rgba: &[u8],
        bot_w: u32,
        bot_h: u32,
        bot_seq: u64,
    ) {
        let top_w = top_w.max(1);
        let top_h = top_h.max(1);
        let bot_w = bot_w.max(1);
        let bot_h = bot_h.max(1);
        let now = Instant::now();
        let mode = self.present_scale_mode();
        let renderer = self.canvas.raw();
        let (top_rect, bot_rect) = self.screen_layout();
        self.top_screen
            .update_if_dirty(renderer, top_rgba, top_w, top_h, top_seq, mode, now);
        if bot_rect.is_some() {
            self.bot_screen
                .update_if_dirty(renderer, bot_rgba, bot_w, bot_h, bot_seq, mode, now);
        }
        let target_fps = clamp_frame_rate_preset(self.settings.graphics.frame_rate);
        let interpolate = target_fps > 60 && self.settings.graphics.interpolation;

        self.canvas.set_draw_color(Color::RGB(0, 0, 0));
        self.canvas.clear();
        self.top_screen.draw(renderer, top_rect, interpolate, now);
        if let Some(br) = bot_rect {
            self.bot_screen.draw(renderer, br, interpolate, now);
        }

        let prev_selected_ctrl = self.settings.controller.selected_device.clone();
        self.perf.audio_queued_ms = self.audio.queued_bytes()
            * 1000
            / ((AUDIO_SAMPLE_RATE as u32) * (AUDIO_CHANNELS as u32) * 2).max(1);
        let changes = self.overlay.render(
            &mut self.canvas,
            &mut self.settings,
            &self.perf,
            &self.settings_path_str,
        );
        self.canvas.present();

        if self.settings.controller.selected_device != prev_selected_ctrl {
            self.refresh_controllers();
        }

        if changes.reload_textures {
            self.reload_textures_req = true;
        }
        if changes.scale_or_fullscreen_changed {
            self.apply_window_mode();
        }
        if changes.vsync_changed {
            self.apply_vsync();
        }
        if changes.present_filter_changed {
            self.apply_present_filter();
        }
        if changes.settings_dirty {
            self.settings.save(&self.settings_path);
        }
    }

    /// Present black initial dual-screen bounds (`400x240` top, centered `320x240` bottom).
    pub fn draw_dual_screen_bounds(&mut self) {
        self.canvas.set_draw_color(Color::RGB(0, 0, 0));
        self.canvas.clear();
        self.canvas.present();
    }

    /// Returns `false` if the user closed the window or pressed Escape.
    pub fn poll_events(&mut self) -> bool {
        self.poll_input().running
    }

    /// Poll SDL2 events, route F1 & overlay events to ImGui, and return the live 3DS input state.
    /// Captures brief key/mouse taps via `pressed_latch` / `touch_latch` so they are never lost.
    pub fn poll_input(&mut self) -> WindowInput {
        let mut running = true;
        let mut pressed_latch = 0u32;
        let mut touch_latch = false;
        let mut latch_tx = 0u16;
        let mut latch_ty = 0u16;
        let (_, bot_rect) = self.screen_layout();

        let pending_events: Vec<sdl2::event::Event> = self.events.poll_iter().collect();
        let mut settings_dirty = false;

        for ev in &pending_events {
            match *ev {
                sdl2::event::Event::ControllerDeviceAdded { .. }
                | sdl2::event::Event::ControllerDeviceRemoved { .. }
                | sdl2::event::Event::JoyDeviceAdded { .. }
                | sdl2::event::Event::JoyDeviceRemoved { .. } => {
                    self.refresh_controllers();
                    continue;
                }
                _ => {}
            }
            if let sdl2::event::Event::Quit { .. } = ev {
                running = false;
                continue;
            }
            if let sdl2::event::Event::KeyDown {
                scancode: Some(Scancode::F1),
                repeat: false,
                ..
            } = ev
            {
                self.overlay.toggle();
                continue;
            }

            let (consumed, rebound) = self.overlay.handle_event(ev, &mut self.settings);
            if rebound {
                settings_dirty = true;
            }
            if consumed {
                continue;
            }

            if let sdl2::event::Event::KeyDown {
                keycode: Some(sdl2::keyboard::Keycode::Escape),
                repeat: false,
                ..
            } = ev
            {
                if self.overlay.open {
                    self.overlay.open = false;
                    self.overlay.waiting_rebind = None;
                } else {
                    running = false;
                }
                continue;
            }

            if self.overlay.wants_capture_keyboard() {
                continue;
            }

            match *ev {
                sdl2::event::Event::KeyDown {
                    scancode: Some(sc),
                    repeat: false,
                    ..
                } => {
                    for action in BindAction::ALL {
                        if self.settings.keybinds.scancode(action) == Some(sc) {
                            pressed_latch |= action.button_bit();
                        }
                    }
                }
                sdl2::event::Event::MouseButtonDown {
                    mouse_btn: sdl2::mouse::MouseButton::Left,
                    x,
                    y,
                    ..
                } => {
                    if let Some(br) = bot_rect {
                        if br.contains_point((x, y)) {
                            touch_latch = true;
                            latch_tx = (((x - br.x()) as f32 * BOTTOM_SCREEN_WIDTH as f32 / br.width().max(1) as f32) as i32).clamp(0, 319) as u16;
                            latch_ty = (((y - br.y()) as f32 * BOTTOM_SCREEN_HEIGHT as f32 / br.height().max(1) as f32) as i32).clamp(0, 239) as u16;
                        }
                    }
                }
                _ => {}
            }
        }

        if settings_dirty {
            self.settings.save(&self.settings_path);
        }

        // Pause gameplay input while the ImGui settings overlay is open so rebinding never steers/confirms.
        if self.overlay.wants_capture_keyboard() {
            return WindowInput {
                running,
                ..Default::default()
            };
        }

        let kb = self.events.keyboard_state();
        let mut held = 0u32;
        let mut circle_x = 0i16;
        let mut circle_y = 0i16;
        for action in BindAction::ALL {
            if let Some(sc) = self.settings.keybinds.scancode(action) {
                if kb.is_scancode_pressed(sc) {
                    held |= action.button_bit();
                    match action {
                        BindAction::CpadRight => circle_x += 156,
                        BindAction::CpadLeft => circle_x -= 156,
                        BindAction::CpadUp => circle_y += 156,
                        BindAction::CpadDown => circle_y -= 156,
                        _ => {}
                    }
                }
            }
        }

        // Merge GameController / raw USB Joystick input with non-gamepad filtering,
        // pinned-axis guards, radial deadzone, and button edge-latching.
        let mut ctrl_held = 0u32;
        let mut ctrl_stick = (0i16, 0i16);
        if self.settings.controller.enabled {
            let nintendo = self.settings.controller.nintendo_face_layout;
            let dz = self.settings.controller.deadzone;
            for pad in &mut self.pads {
                match pad {
                    OpenPad::Mapped { gc, lx, ly, tl, tr } => {
                        use sdl2::controller::{Axis, Button};
                        let btn = |b: Button| gc.button(b);
                        if btn(Button::A) {
                            ctrl_held |= if nintendo { BindAction::B } else { BindAction::A }.button_bit();
                        }
                        if btn(Button::B) {
                            ctrl_held |= if nintendo { BindAction::A } else { BindAction::B }.button_bit();
                        }
                        if btn(Button::X) {
                            ctrl_held |= if nintendo { BindAction::Y } else { BindAction::X }.button_bit();
                        }
                        if btn(Button::Y) {
                            ctrl_held |= if nintendo { BindAction::X } else { BindAction::Y }.button_bit();
                        }
                        if btn(Button::LeftShoulder) || tl.is_pressed(gc.axis(Axis::TriggerLeft)) {
                            ctrl_held |= BindAction::L.button_bit();
                        }
                        if btn(Button::RightShoulder) || tr.is_pressed(gc.axis(Axis::TriggerRight)) {
                            ctrl_held |= BindAction::R.button_bit();
                        }
                        if btn(Button::Start) {
                            ctrl_held |= BindAction::Start.button_bit();
                        }
                        if btn(Button::Back) {
                            ctrl_held |= BindAction::Select.button_bit();
                        }
                        if btn(Button::DPadUp) {
                            ctrl_held |= BindAction::DpadUp.button_bit();
                        }
                        if btn(Button::DPadDown) {
                            ctrl_held |= BindAction::DpadDown.button_bit();
                        }
                        if btn(Button::DPadLeft) {
                            ctrl_held |= BindAction::DpadLeft.button_bit();
                        }
                        if btn(Button::DPadRight) {
                            ctrl_held |= BindAction::DpadRight.button_bit();
                        }
                        let rx = lx.filter(gc.axis(Axis::LeftX));
                        let ry = ly.filter(gc.axis(Axis::LeftY));
                        let (cx, cy) = apply_radial_deadzone(rx, ry, dz);
                        if cx != 0 || cy != 0 {
                            ctrl_stick = (cx, cy);
                            circle_x = cx;
                            circle_y = cy;
                        }
                    }
                    OpenPad::RawJoy { joy, lx, ly } => {
                        let btn = |idx: u32| joy.button(idx).unwrap_or(false);
                        // Generic USB HID / DirectInput gamepad button numbering.
                        if btn(0) {
                            ctrl_held |= if nintendo { BindAction::B } else { BindAction::A }.button_bit();
                        }
                        if btn(1) {
                            ctrl_held |= if nintendo { BindAction::A } else { BindAction::B }.button_bit();
                        }
                        if btn(2) {
                            ctrl_held |= if nintendo { BindAction::Y } else { BindAction::X }.button_bit();
                        }
                        if btn(3) {
                            ctrl_held |= if nintendo { BindAction::X } else { BindAction::Y }.button_bit();
                        }
                        if btn(4) || btn(6) {
                            ctrl_held |= BindAction::L.button_bit();
                        }
                        if btn(5) || btn(7) {
                            ctrl_held |= BindAction::R.button_bit();
                        }
                        if btn(8) {
                            ctrl_held |= BindAction::Select.button_bit();
                        }
                        if btn(9) {
                            ctrl_held |= BindAction::Start.button_bit();
                        }
                        if let Ok(hat) = joy.hat(0) {
                            use sdl2::joystick::HatState;
                            if matches!(hat, HatState::Up | HatState::LeftUp | HatState::RightUp) {
                                ctrl_held |= BindAction::DpadUp.button_bit();
                            }
                            if matches!(hat, HatState::Down | HatState::LeftDown | HatState::RightDown) {
                                ctrl_held |= BindAction::DpadDown.button_bit();
                            }
                            if matches!(hat, HatState::Left | HatState::LeftUp | HatState::LeftDown) {
                                ctrl_held |= BindAction::DpadLeft.button_bit();
                            }
                            if matches!(hat, HatState::Right | HatState::RightUp | HatState::RightDown) {
                                ctrl_held |= BindAction::DpadRight.button_bit();
                            }
                        }
                        let rx = lx.filter(joy.axis(0).unwrap_or(0));
                        let ry = ly.filter(joy.axis(1).unwrap_or(0));
                        let (cx, cy) = apply_radial_deadzone(rx, ry, dz);
                        if cx != 0 || cy != 0 {
                            ctrl_stick = (cx, cy);
                            circle_x = cx;
                            circle_y = cy;
                        }
                    }
                }
            }
        }
        pressed_latch |= ctrl_held & !self.prev_ctrl_held;
        self.prev_ctrl_held = ctrl_held;
        held |= ctrl_held;
        self.perf.ctrl_stick_xy = ctrl_stick;
        self.perf.ctrl_held_mask = ctrl_held;
        circle_x = circle_x.clamp(-156, 156);
        circle_y = circle_y.clamp(-156, 156);

        let mouse = self.events.mouse_state();
        let mx = mouse.x();
        let my = mouse.y();
        let (touch_down, touch_x, touch_y) = if let Some(br) = bot_rect {
            if mouse.left() && br.contains_point((mx, my)) {
                (
                    true,
                    (((mx - br.x()) as f32 * BOTTOM_SCREEN_WIDTH as f32 / br.width().max(1) as f32) as i32).clamp(0, 319) as u16,
                    (((my - br.y()) as f32 * BOTTOM_SCREEN_HEIGHT as f32 / br.height().max(1) as f32) as i32).clamp(0, 239) as u16,
                )
            } else if touch_latch {
                (false, latch_tx, latch_ty)
            } else {
                (false, 0, 0)
            }
        } else {
            (false, 0, 0)
        };

        WindowInput {
            running,
            held,
            pressed_latch,
            circle_x,
            circle_y,
            touch_x,
            touch_y,
            touch_down,
            touch_latch,
        }
    }
}

impl Drop for DualScreenWindow {
    fn drop(&mut self) {
        self.top_screen.clear();
        self.bot_screen.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_alpha_clamps_and_rounds() {
        assert_eq!(interpolation_alpha(-0.01, 1.0 / 60.0), 0);
        assert_eq!(interpolation_alpha(0.0, 1.0 / 60.0), 0);
        assert_eq!(interpolation_alpha(0.5 / 60.0, 1.0 / 60.0), 128);
        assert_eq!(interpolation_alpha(1.0 / 60.0, 1.0 / 60.0), 255);
        assert_eq!(interpolation_alpha(2.0 / 60.0, 1.0 / 60.0), 255);
    }

    #[test]
    fn screen_layouts_fit_within_window() {
        for layout in ScreenLayout::ALL {
            let (top, bot) = compute_screen_layout(layout, 1280, 720);
            assert!(top.x() >= 0 && top.y() >= 0);
            assert!(top.right() <= 1280 && top.bottom() <= 720);
            if layout == ScreenLayout::TopOnly {
                assert!(bot.is_none());
            } else {
                let b = bot.expect("bottom screen should be visible");
                assert!(b.x() >= 0 && b.y() >= 0);
                assert!(b.right() <= 1280 && b.bottom() <= 720);
            }
        }
    }

    #[test]
    fn radial_deadzone_zeroes_small_deflection_and_scales_full() {
        assert_eq!(apply_radial_deadzone(1000, -1000, 0.15), (0, 0));
        let (x, y) = apply_radial_deadzone(32767, 0, 0.15);
        assert_eq!((x, y), (156, 0));
        let (ux, uy) = apply_radial_deadzone(0, -32767, 0.15);
        assert_eq!((ux, uy), (0, 156));
    }

    #[test]
    fn non_gamepad_filter_catches_hall_effect_keyboards() {
        assert!(is_likely_non_gamepad("GMMK 3 HE (65%)"));
        assert!(is_likely_non_gamepad("Wooting 60HE Keyboard"));
        assert!(is_likely_non_gamepad("Logitech G Pro Mouse"));
        assert!(!is_likely_non_gamepad("Xbox Series X Controller"));
        assert!(!is_likely_non_gamepad("Generic USB Joystick"));
        assert!(!is_likely_non_gamepad("Sony DualSense Wireless Controller"));
        assert!(!is_likely_non_gamepad("8BitDo Pro 2"));
    }

    #[test]
    fn stick_and_trigger_guards_ignore_pinned_axes() {
        let mut sg = StickAxisGuard::from_initial(-32768);
        assert_eq!(sg.filter(-32768), 0);
        assert_eq!(sg.filter(32767), 0);
        assert_eq!(sg.filter(1000), 1000);
        assert_eq!(sg.filter(25000), 25000);

        let mut tg_pinned = TriggerAxisGuard::from_initial(32767);
        assert!(!tg_pinned.is_pressed(32767));
        assert!(!tg_pinned.is_pressed(0));
        assert!(tg_pinned.is_pressed(20000));

        let mut tg_full = TriggerAxisGuard::from_initial(-32768);
        assert!(!tg_full.is_pressed(-32768));
        assert!(!tg_full.is_pressed(-10000));
        assert!(tg_full.is_pressed(10000));
    }
}
