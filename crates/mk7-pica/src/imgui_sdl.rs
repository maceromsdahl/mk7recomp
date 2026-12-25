//! Minimal Dear ImGui (`imgui 0.12`) renderer & input bridge on top of `sdl2::render::Canvas`
//! using `SDL_RenderGeometryRaw` (zero OpenGL/Vulkan swapchain rewrite required).

use std::ffi::c_int;
use std::time::Instant;

use imgui::{
    Condition, Context, DrawIdx, DrawVert, FontSource, Key, MouseButton, TextureId,
};
use sdl2::event::Event;
use sdl2::keyboard::Scancode;
use sdl2::pixels::PixelFormatEnum;
use sdl2::render::{BlendMode, Canvas, Texture, TextureCreator};
use sdl2::sys;
use sdl2::video::{Window, WindowContext};

use crate::settings::{
    clamp_frame_rate_preset, frame_rate_label, AppSettings, BindAction, GraphicsSettings, Keybinds,
    FRAME_RATE_PRESETS,
};

/// Changes made by the user inside the F1 ImGui settings overlay on a given frame.
#[derive(Debug, Default, Clone, Copy)]
pub struct UiChanges {
    pub settings_dirty: bool,
    pub scale_or_fullscreen_changed: bool,
    pub vsync_changed: bool,
    pub present_filter_changed: bool,
}

pub struct ImguiSdlOverlay {
    ctx: Context,
    font_tex: Option<Texture<'static>>,
    last_frame: Instant,
    pub open: bool,
    pub waiting_rebind: Option<BindAction>,
}

impl ImguiSdlOverlay {
    pub fn new(creator: &TextureCreator<WindowContext>) -> Self {
        let mut ctx = Context::create();
        ctx.set_ini_filename(None);
        ctx.set_log_filename(None);
        // Clean high-contrast dark style.
        let style = ctx.style_mut();
        style.window_rounding = 6.0;
        style.frame_rounding = 4.0;
        style.grab_rounding = 4.0;
        style.tab_rounding = 4.0;
        style.window_padding = [12.0, 10.0];
        style.frame_padding = [8.0, 5.0];
        style.item_spacing = [8.0, 7.0];

        ctx.fonts().add_font(&[FontSource::DefaultFontData {
            config: Some(imgui::FontConfig {
                size_pixels: 15.0,
                ..Default::default()
            }),
        }]);
        let atlas = ctx.fonts().build_rgba32_texture();
        let font_tex = creator
            .create_texture_static(
                PixelFormatEnum::ABGR8888,
                atlas.width,
                atlas.height,
            )
            .ok()
            .map(|mut t| {
                t.set_blend_mode(BlendMode::Blend);
                let _ = t.update(None, atlas.data, (atlas.width * 4) as usize);
                // SAFETY: `creator` lives inside `DualScreenWindow` and `font_tex` is dropped before `creator`.
                unsafe { std::mem::transmute::<Texture<'_>, Texture<'static>>(t) }
            });
        ctx.fonts().tex_id = TextureId::new(1);

        Self {
            ctx,
            font_tex,
            last_frame: Instant::now(),
            open: false,
            waiting_rebind: None,
        }
    }

    pub fn toggle(&mut self) {
        self.open = !self.open;
        if !self.open {
            self.waiting_rebind = None;
        }
    }

    /// Feed an SDL2 event into Dear ImGui. Returns `true` if the event was consumed by
    /// the keybind capture prompt so the caller does not also treat it as gameplay input.
    pub fn handle_event(&mut self, ev: &Event, settings: &mut AppSettings) -> (bool, bool) {
        // If waiting for a rebind keypress, capture the next key down (Esc cancels).
        if let Some(action) = self.waiting_rebind {
            if let Event::KeyDown {
                scancode: Some(sc),
                repeat: false,
                ..
            } = *ev
            {
                if sc == Scancode::Escape || sc == Scancode::F1 {
                    self.waiting_rebind = None;
                    return (true, false);
                }
                settings.keybinds.set_scancode(action, sc);
                self.waiting_rebind = None;
                return (true, true);
            }
        }

        let io = self.ctx.io_mut();
        match *ev {
            Event::MouseMotion { x, y, .. } => {
                io.add_mouse_pos_event([x as f32, y as f32]);
            }
            Event::MouseButtonDown { mouse_btn, .. } => {
                if let Some(b) = map_mouse_button(mouse_btn) {
                    io.add_mouse_button_event(b, true);
                }
            }
            Event::MouseButtonUp { mouse_btn, .. } => {
                if let Some(b) = map_mouse_button(mouse_btn) {
                    io.add_mouse_button_event(b, false);
                }
            }
            Event::MouseWheel { x, y, .. } => {
                io.add_mouse_wheel_event([x as f32, y as f32]);
            }
            Event::KeyDown {
                scancode: Some(sc),
                repeat: false,
                ..
            } => {
                if let Some(k) = map_imgui_key(sc) {
                    io.add_key_event(k, true);
                }
            }
            Event::KeyUp {
                scancode: Some(sc),
                ..
            } => {
                if let Some(k) = map_imgui_key(sc) {
                    io.add_key_event(k, false);
                }
            }
            Event::TextInput { ref text, .. } => {
                for ch in text.chars() {
                    io.add_input_character(ch);
                }
            }
            _ => {}
        }
        (false, false)
    }

    pub fn wants_capture_keyboard(&self) -> bool {
        self.open || self.waiting_rebind.is_some()
    }

    /// Build and draw the ImGui overlay (settings window and/or FPS badge) on top of `canvas`.
    pub fn render(
        &mut self,
        canvas: &mut Canvas<Window>,
        settings: &mut AppSettings,
        current_fps: f32,
        settings_path_str: &str,
    ) -> UiChanges {
        let mut changes = UiChanges::default();
        if !self.open && !settings.graphics.show_fps {
            self.last_frame = Instant::now();
            return changes;
        }

        let (out_w, out_h) = canvas.output_size().unwrap_or((800, 960));
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().max(1.0 / 240.0);
        self.last_frame = now;
        let io = self.ctx.io_mut();
        io.display_size = [out_w as f32, out_h as f32];
        io.display_framebuffer_scale = [1.0, 1.0];
        io.update_delta_time(std::time::Duration::from_secs_f32(dt));

        let ui = self.ctx.frame();

        if settings.graphics.show_fps {
            ui.window("##fps_badge")
                .position([8.0, 8.0], Condition::Always)
                .no_decoration()
                .always_auto_resize(true)
                .movable(false)
                .focus_on_appearing(false)
                .bg_alpha(0.68)
                .build(|| {
                    ui.text(format!("{current_fps:4.1} FPS  |  F1: Settings"));
                });
        }

        if self.open {
            let win_w = (out_w as f32 - 32.0).clamp(320.0, 560.0);
            let win_h = (out_h as f32 - 32.0).clamp(300.0, 560.0);
            let mut keep_open = self.open;
            let waiting = &mut self.waiting_rebind;

            ui.window("mk7recomp Settings  [F1]")
                .opened(&mut keep_open)
                .size([win_w, win_h], Condition::FirstUseEver)
                .position(
                    [(out_w as f32 - win_w) * 0.5, (out_h as f32 - win_h) * 0.5],
                    Condition::FirstUseEver,
                )
                .collapsible(false)
                .build(|| {
                    if let Some(_tabs) = ui.tab_bar("##settings_tabs") {
                        if let Some(_t) = ui.tab_item("Keybinds") {
                            ui.text_disabled("Click any key button, then press a new key (Esc cancels).");
                            ui.separator();
                            if let Some(_child) = ui
                                .child_window("##binds_scroll")
                                .size([0.0, -48.0])
                                .begin()
                            {
                                ui.columns(2, "##binds_cols", true);
                                for action in BindAction::ALL {
                                    ui.align_text_to_frame_padding();
                                    ui.text(action.label());
                                    ui.next_column();
                                    let is_waiting = *waiting == Some(action);
                                    let label = if is_waiting {
                                        format!("Press key...##bind_{:?}", action)
                                    } else {
                                        format!(
                                            "{}##bind_{:?}",
                                            settings.keybinds.get_name(action),
                                            action
                                        )
                                    };
                                    if ui.button_with_size(label, [-1.0, 0.0]) {
                                        *waiting = if is_waiting { None } else { Some(action) };
                                    }
                                    ui.next_column();
                                }
                                ui.columns(1, "", false);
                            }
                            ui.separator();
                            if ui.button("Reset Keybinds") {
                                settings.keybinds = Keybinds::default();
                                *waiting = None;
                                changes.settings_dirty = true;
                            }
                        }

                        if let Some(_t) = ui.tab_item("Graphics") {
                            let g = &mut settings.graphics;
                            ui.text_disabled("Changes apply immediately and are saved automatically.");
                            ui.separator();

                            let res_labels = [
                                "1x (400x240 / 320x240)",
                                "2x (800x480 / 640x480)",
                                "3x (1200x720 / 960x720)",
                                "4x (1600x960 / 1280x960)",
                            ];
                            let mut idx = g.render_scale.clamp(1, 4).saturating_sub(1) as usize;
                            if ui.combo("Internal Resolution", &mut idx, &res_labels, |s| (*s).into()) {
                                g.render_scale = (idx + 1) as u32;
                                changes.settings_dirty = true;
                            }

                            if ui.checkbox("Fullscreen (Desktop)", &mut g.fullscreen) {
                                changes.scale_or_fullscreen_changed = true;
                                changes.settings_dirty = true;
                            }
                            if ui.checkbox("VSync", &mut g.vsync) {
                                changes.vsync_changed = true;
                                changes.settings_dirty = true;
                            }
                            if ui.checkbox("Smooth Presentation Scaling (Linear)", &mut g.present_linear_filter) {
                                changes.present_filter_changed = true;
                                changes.settings_dirty = true;
                            }
                            if ui.checkbox("3D Texture Linear Filtering (PICA200)", &mut g.tex3d_linear_filter) {
                                changes.settings_dirty = true;
                            }
                            if ui.checkbox("Skip Right-Eye 3D Pass (Faster)", &mut g.skip_right_eye_pass) {
                                changes.settings_dirty = true;
                            }
                            let fps_labels: Vec<&'static str> = FRAME_RATE_PRESETS
                                .iter()
                                .copied()
                                .map(frame_rate_label)
                                .collect();
                            let current_fps_preset = clamp_frame_rate_preset(g.frame_rate);
                            let mut fps_idx = FRAME_RATE_PRESETS
                                .iter()
                                .position(|&p| p == current_fps_preset)
                                .unwrap_or(0);
                            if ui.combo("Frame Rate", &mut fps_idx, &fps_labels, |s| (*s).into()) {
                                g.frame_rate = FRAME_RATE_PRESETS[fps_idx];
                                g.limit_60fps = g.frame_rate <= 60;
                                changes.settings_dirty = true;
                            }
                            {
                                let _dis = ui.begin_disabled(g.frame_rate <= 60);
                                if ui.checkbox("Frame Interpolation", &mut g.interpolation) {
                                    changes.settings_dirty = true;
                                }
                            }
                            if g.frame_rate > 60 && g.vsync {
                                ui.text_colored(
                                    [1.0, 0.85, 0.30, 1.0],
                                    "Note: VSync may cap FPS to your monitor refresh rate.",
                                );
                            }
                            if ui.checkbox("Show FPS Overlay", &mut g.show_fps) {
                                changes.settings_dirty = true;
                            }

                            ui.separator();
                            if ui.button("Reset Graphics") {
                                let keep_win = g.window_scale;
                                *g = GraphicsSettings::default();
                                g.window_scale = keep_win;
                                changes.scale_or_fullscreen_changed = true;
                                changes.vsync_changed = true;
                                changes.present_filter_changed = true;
                                changes.settings_dirty = true;
                            }
                        }
                    }

                    ui.separator();
                    ui.text_disabled(format!("{current_fps:4.1} FPS  |  Config: {settings_path_str}"));
                });

            if !keep_open {
                self.open = false;
                self.waiting_rebind = None;
            }
        }

        let draw_data = self.ctx.render();
        if let Some(tex) = self.font_tex.as_ref() {
            render_draw_data(canvas, tex, draw_data);
        }
        changes
    }
}

fn render_draw_data(
    canvas: &mut Canvas<Window>,
    tex: &Texture<'static>,
    draw_data: &imgui::DrawData,
) {
    let renderer = canvas.raw();
    let tex_raw = tex.raw();
        let [disp_x, disp_y] = draw_data.display_pos;
        let [fb_sx, fb_sy] = draw_data.framebuffer_scale;
        let fb_w = draw_data.display_size[0] * fb_sx;
        let fb_h = draw_data.display_size[1] * fb_sy;
        if fb_w <= 0.0 || fb_h <= 0.0 {
            return;
        }

        let vtx_stride = std::mem::size_of::<DrawVert>() as c_int;
        let idx_size = std::mem::size_of::<DrawIdx>() as c_int;

        unsafe {
            sys::SDL_SetRenderDrawBlendMode(renderer, sys::SDL_BlendMode::SDL_BLENDMODE_BLEND);
            for list in draw_data.draw_lists() {
                let vtx = list.vtx_buffer();
                let idx = list.idx_buffer();
                if vtx.is_empty() || idx.is_empty() {
                    continue;
                }
                let base_ptr = vtx.as_ptr() as *const u8;
                // imgui::DrawVert layout: pos [f32; 2] @ 0, uv [f32; 2] @ 8, col [u8; 4] @ 16.
                let xy_ptr = base_ptr as *const f32;
                let uv_ptr = base_ptr.add(8) as *const f32;
                let col_ptr = base_ptr.add(16) as *const sys::SDL_Color;

                for cmd in list.commands() {
                    if let imgui::DrawCmd::Elements { count, cmd_params } = cmd {
                        let [cx1, cy1, cx2, cy2] = cmd_params.clip_rect;
                        let r_x = ((cx1 - disp_x) * fb_sx).max(0.0);
                        let r_y = ((cy1 - disp_y) * fb_sy).max(0.0);
                        let r_x2 = ((cx2 - disp_x) * fb_sx).min(fb_w);
                        let r_y2 = ((cy2 - disp_y) * fb_sy).min(fb_h);
                        if r_x2 <= r_x || r_y2 <= r_y {
                            continue;
                        }
                        let clip = sys::SDL_Rect {
                            x: r_x as c_int,
                            y: r_y as c_int,
                            w: (r_x2 - r_x) as c_int,
                            h: (r_y2 - r_y) as c_int,
                        };
                        sys::SDL_RenderSetClipRect(renderer, &clip);
                        let idx_ptr = idx.as_ptr().add(cmd_params.idx_offset) as *const std::ffi::c_void;
                        sys::SDL_RenderGeometryRaw(
                            renderer,
                            tex_raw,
                            xy_ptr,
                            vtx_stride,
                            col_ptr,
                            vtx_stride,
                            uv_ptr,
                            vtx_stride,
                            vtx.len() as c_int,
                            idx_ptr,
                            count as c_int,
                            idx_size,
                        );
                    }
                }
            }
            sys::SDL_RenderSetClipRect(renderer, std::ptr::null());
        }
}

fn map_mouse_button(btn: sdl2::mouse::MouseButton) -> Option<MouseButton> {
    match btn {
        sdl2::mouse::MouseButton::Left => Some(MouseButton::Left),
        sdl2::mouse::MouseButton::Right => Some(MouseButton::Right),
        sdl2::mouse::MouseButton::Middle => Some(MouseButton::Middle),
        sdl2::mouse::MouseButton::X1 => Some(MouseButton::Extra1),
        sdl2::mouse::MouseButton::X2 => Some(MouseButton::Extra2),
        _ => None,
    }
}

fn map_imgui_key(sc: Scancode) -> Option<Key> {
    Some(match sc {
        Scancode::Tab => Key::Tab,
        Scancode::Left => Key::LeftArrow,
        Scancode::Right => Key::RightArrow,
        Scancode::Up => Key::UpArrow,
        Scancode::Down => Key::DownArrow,
        Scancode::Backspace => Key::Backspace,
        Scancode::Space => Key::Space,
        Scancode::Return => Key::Enter,
        Scancode::Escape => Key::Escape,
        _ => return None,
    })
}
