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

use crate::imgui_sdl::ImguiSdlOverlay;
use crate::settings::{clamp_frame_rate_preset, AppSettings, BindAction};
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

/// Window host displaying the shader preload progress bar before game launch,
/// presenting the live dual-screen 3DS output (default 2x integer scale: `800x960`),
/// and hosting the F1 Dear ImGui settings overlay.
pub struct DualScreenWindow {
    canvas: Canvas<Window>,
    #[allow(dead_code)]
    creator: TextureCreator<WindowContext>,
    top_screen: InterpScreen,
    bot_screen: InterpScreen,
    events: EventPump,
    scale: u32,
    overlay: ImguiSdlOverlay,
    pub settings: AppSettings,
    settings_path: PathBuf,
    settings_path_str: String,
    current_fps: f32,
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
        let overlay = ImguiSdlOverlay::new(&creator);
        let settings_path_str = settings_path.display().to_string();
        Ok(Self {
            canvas,
            creator,
            top_screen: InterpScreen::new(),
            bot_screen: InterpScreen::new(),
            events,
            scale,
            overlay,
            settings,
            settings_path,
            settings_path_str,
            current_fps: 60.0,
        })
    }

    pub fn set_current_fps(&mut self, fps: f32) {
        self.current_fps = fps;
    }

    fn screen_layout(&self) -> (Rect, Rect, i32, i32, f32) {
        let (out_w, out_h) = self.canvas.output_size().unwrap_or((
            DUAL_SCREEN_WIDTH * self.scale,
            DUAL_SCREEN_HEIGHT * self.scale,
        ));
        let scale_f = (out_w as f32 / DUAL_SCREEN_WIDTH as f32)
            .min(out_h as f32 / DUAL_SCREEN_HEIGHT as f32)
            .max(0.5);
        let top_w = (TOP_SCREEN_WIDTH as f32 * scale_f).round() as u32;
        let top_h = (TOP_SCREEN_HEIGHT as f32 * scale_f).round() as u32;
        let bot_w = (BOTTOM_SCREEN_WIDTH as f32 * scale_f).round() as u32;
        let bot_h = (BOTTOM_SCREEN_HEIGHT as f32 * scale_f).round() as u32;
        let total_h = top_h + bot_h;
        let ox = ((out_w as i32) - (top_w as i32)) / 2;
        let oy = ((out_h as i32) - (total_h as i32)) / 2;
        let bot_x = ox + ((top_w as i32) - (bot_w as i32)) / 2;
        let bot_y = oy + (top_h as i32);
        let top_rect = Rect::new(ox, oy, top_w, top_h);
        let bot_rect = Rect::new(bot_x, bot_y, bot_w, bot_h);
        (top_rect, bot_rect, bot_x, bot_y, scale_f)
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
        let (top_rect, bot_rect, _, _, _) = self.screen_layout();
        self.top_screen
            .update_if_dirty(renderer, top_rgba, top_w, top_h, top_seq, mode, now);
        self.bot_screen
            .update_if_dirty(renderer, bot_rgba, bot_w, bot_h, bot_seq, mode, now);
        let target_fps = clamp_frame_rate_preset(self.settings.graphics.frame_rate);
        let interpolate = target_fps > 60 && self.settings.graphics.interpolation;

        self.canvas.set_draw_color(Color::RGB(0, 0, 0));
        self.canvas.clear();
        self.top_screen.draw(renderer, top_rect, interpolate, now);
        self.bot_screen.draw(renderer, bot_rect, interpolate, now);

        let changes = self.overlay.render(
            &mut self.canvas,
            &mut self.settings,
            self.current_fps,
            &self.settings_path_str,
        );
        self.canvas.present();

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
        let (_, bot_rect, bottom_x, bottom_y, scale_f) = self.screen_layout();

        let pending_events: Vec<sdl2::event::Event> = self.events.poll_iter().collect();
        let mut settings_dirty = false;

        for ev in &pending_events {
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
                    if bot_rect.contains_point((x, y)) {
                        touch_latch = true;
                        latch_tx = (((x - bottom_x) as f32 / scale_f) as i32).clamp(0, 319) as u16;
                        latch_ty = (((y - bottom_y) as f32 / scale_f) as i32).clamp(0, 239) as u16;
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

        let mouse = self.events.mouse_state();
        let mx = mouse.x();
        let my = mouse.y();
        let in_bottom = bot_rect.contains_point((mx, my));
        let touch_down = mouse.left() && in_bottom;
        let (touch_x, touch_y) = if touch_down {
            (
                (((mx - bottom_x) as f32 / scale_f) as i32).clamp(0, 319) as u16,
                (((my - bottom_y) as f32 / scale_f) as i32).clamp(0, 239) as u16,
            )
        } else if touch_latch {
            (latch_tx, latch_ty)
        } else {
            (0, 0)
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
}
