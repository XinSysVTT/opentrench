//! Unified native (Windows/Linux) + Browser (WASM + WebGL2 + Pointer Lock + WebAudio) app runner.
//! Supports interactive in-engine Main Menu, Pause/Loadout Menu, edge-triggered jumping,
//! and strict class-change rules (no random mid-combat class swapping!).

use std::collections::HashSet;
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use glam::Vec3;
use winit::application::ApplicationHandler;
#[cfg(not(target_arch = "wasm32"))]
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop, EventLoopProxy};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::audio::{AudioEngine, AudioEvent, SoundCmd};
use crate::render::renderer::{Renderer, UiAction};
use crate::sim::weapons::{ToolSlot, BLOCK_PALETTE};
use crate::sim::world::{GameMode, GameWorld, InputState, PlayerTeamChoice, ScreenState};
use crate::vxl::mapgen::MapKind;

pub enum AppEvent {
    GpuReady {
        surface: wgpu::Surface<'static>,
        cfg: wgpu::SurfaceConfiguration,
        renderer: Renderer,
    },
}

pub struct SpadesApp {
    proxy: EventLoopProxy<AppEvent>,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    surface_cfg: Option<wgpu::SurfaceConfiguration>,
    renderer: Option<Renderer>,
    world: GameWorld,
    audio: AudioEngine,
    keys: HashSet<KeyCode>,
    jump_pressed: bool,
    lmb_held: bool,
    lmb_pressed: bool,
    lmb_released: bool,
    rmb_held: bool,
    rmb_pressed: bool,
    rmb_released: bool,
    detonate_pressed: bool,
    drop_supply_pressed: bool,
    ping_pressed: bool,
    barricade_pressed: bool,
    cursor_pos: (f32, f32),
    mouse_grabbed: bool,
    last_frame: Instant,
}

impl SpadesApp {
    pub fn new(proxy: EventLoopProxy<AppEvent>) -> Self {
        Self {
            proxy,
            window: None,
            surface: None,
            surface_cfg: None,
            renderer: None,
            world: GameWorld::new(MapKind::WakistanRidge, 19440606, GameMode::FrontlineSectors),
            audio: AudioEngine::new(),
            keys: HashSet::new(),
            jump_pressed: false,
            lmb_held: false,
            lmb_pressed: false,
            lmb_released: false,
            rmb_held: false,
            rmb_pressed: false,
            rmb_released: false,
            detonate_pressed: false,
            drop_supply_pressed: false,
            ping_pressed: false,
            barricade_pressed: false,
            cursor_pos: (0.0, 0.0),
            mouse_grabbed: false,
            last_frame: Instant::now(),
        }
    }

    fn grab_mouse(&mut self, grab: bool) {
        self.mouse_grabbed = grab;
        if let Some(ref w) = self.window {
            let _ = w
                .set_cursor_grab(if grab { CursorGrabMode::Locked } else { CursorGrabMode::None })
                .or_else(|_| {
                    w.set_cursor_grab(if grab { CursorGrabMode::Confined } else { CursorGrabMode::None })
                });
            w.set_cursor_visible(!grab);
        }
    }

    fn clear_held_inputs(&mut self) {
        self.keys.clear();
        self.jump_pressed = false;
        self.lmb_held = false;
        self.lmb_pressed = false;
        self.lmb_released = false;
        self.rmb_held = false;
        self.rmb_pressed = false;
        self.rmb_released = false;
        self.detonate_pressed = false;
        self.drop_supply_pressed = false;
        self.ping_pressed = false;
        self.barricade_pressed = false;
        self.world.scoreboard_open = false;
    }

    #[cfg(target_arch = "wasm32")]
    fn is_pointer_locked(&self) -> bool {
        let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
            return false;
        };
        let Some(locked) = doc.pointer_lock_element() else {
            return false;
        };
        locked.id() == "opentrench-canvas"
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn is_pointer_locked(&self) -> bool {
        self.mouse_grabbed
    }

    fn handle_ui_action(&mut self, action: UiAction, event_loop: &ActiveEventLoop) {
        match action {
            UiAction::Deploy => {
                self.audio.unlock();
                self.clear_held_inputs();
                self.world.deploy_from_main_menu();
                if let Some(ref mut r) = self.renderer { r.buttons.clear(); }
                self.grab_mouse(true);
            }
            UiAction::PlayAgain => {
                self.audio.unlock();
                self.clear_held_inputs();
                self.world.play_again();
                if let Some(ref mut r) = self.renderer { r.buttons.clear(); }
                self.grab_mouse(true);
            }
            UiAction::Resume => {
                self.audio.unlock();
                self.clear_held_inputs();
                self.world.screen = ScreenState::Playing;
                if let Some(ref mut r) = self.renderer { r.buttons.clear(); }
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
                self.grab_mouse(true);
            }
            UiAction::Redeploy => {
                self.audio.unlock();
                self.clear_held_inputs();
                self.world.redeploy_player();
                if let Some(ref mut r) = self.renderer { r.buttons.clear(); }
                self.grab_mouse(true);
            }
            UiAction::ReturnMainMenu => {
                self.clear_held_inputs();
                self.world.screen = ScreenState::MainMenu;
                self.world.map_overlay_open = false;
                if let Some(ref mut r) = self.renderer { r.buttons.clear(); }
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
                self.grab_mouse(false);
            }
            UiAction::Quit => {
                event_loop.exit();
            }
            UiAction::StepMap(delta) => {
                let mk = if delta >= 0 { self.world.map_kind.next() } else { self.world.map_kind.prev() };
                self.handle_ui_action(UiAction::SelectMap(mk), event_loop);
            }
            UiAction::SaveVxl => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let bytes = crate::vxl::vxl_io::save_vxl(&self.world.map);
                    match std::fs::write("custom_map.vxl", bytes) {
                        Ok(_) => self.world.show_toast("SAVED custom_map.vxl!", 2.8),
                        Err(_) => self.world.show_toast("FAILED TO SAVE VXL", 2.8),
                    }
                    self.audio.play(SoundCmd::new(AudioEvent::UiClick));
                }
            }
            UiAction::LoadVxl => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    match std::fs::read("custom_map.vxl") {
                        Err(_) => self.world.show_toast("NO custom_map.vxl FOUND", 2.8),
                        Ok(bytes) => match crate::vxl::vxl_io::load_vxl(&bytes) {
                            Err(_) => self.world.show_toast("INVALID custom_map.vxl FORMAT", 2.8),
                            Ok(m) => {
                                self.world.load_custom_map(m);
                                self.world.screen = ScreenState::PauseMenu;
                                if let Some(ref mut r) = self.renderer { r.clear_chunks(); }
                                self.world.show_toast("LOADED custom_map.vxl!", 2.8);
                            }
                        },
                    }
                    self.audio.play(SoundCmd::new(AudioEvent::UiClick));
                }
            }
            UiAction::SelectMap(mk) => {
                let prev_screen = self.world.screen;
                let prev_diff = self.world.difficulty;
                let prev_weapon = self.world.pending_weapon;
                let prev_vol = self.world.sfx_volume;
                let prev_cfg = self.world.config;
                let prev_mode = self.world.mode;
                let next_seed = self.world.seed.wrapping_add(77);
                let mut w = GameWorld::new_with_config(mk, next_seed, prev_mode, prev_cfg);
                w.screen = prev_screen;
                w.difficulty = prev_diff;
                w.pending_weapon = prev_weapon;
                w.sfx_volume = prev_vol;
                if prev_screen == ScreenState::PauseMenu {
                    w.screen = ScreenState::PauseMenu;
                    w.show_toast(format!("LOADED {}", mk.name()), 2.4);
                }
                w.player_mut().weapon = prev_weapon;
                let st = prev_weapon.stats();
                w.player_mut().mag = st.mag_size;
                w.player_mut().reserve = st.reserve_max;
                self.world = w;
                if let Some(ref mut r) = self.renderer {
                    r.clear_chunks();
                }
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::SelectWeapon(wk) => {
                self.world.select_player_class(wk);
            }
            UiAction::SelectDifficulty(d) => {
                self.world.difficulty = d;
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::SelectBuildIntensity(b) => {
                self.world.config.ai_building = b;
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::ToggleAiTrenches => {
                let msg = self.world.config.toggle_ai_trenches_effective();
                self.world.show_toast(msg, 2.2);
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::ToggleAiHumanAim => {
                self.world.config.ai_human_aim = !self.world.config.ai_human_aim;
                let on = self.world.config.ai_human_aim;
                self.world.show_toast(if on { "AI FAIR AIM: ON" } else { "AI FAIR AIM: OFF (CLASSIC)" }, 2.0);
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::ToggleAiGrenades => {
                self.world.config.ai_grenades = !self.world.config.ai_grenades;
                let on = self.world.config.ai_grenades;
                self.world.show_toast(if on { "AI GRENADES: ON" } else { "AI GRENADES: OFF" }, 2.0);
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::ToggleAiFlanking => {
                self.world.config.ai_flanking = !self.world.config.ai_flanking;
                let on = self.world.config.ai_flanking;
                if !on && self.world.squad_order == crate::ai::bot::SquadOrder::Flank {
                    self.world.squad_order = crate::ai::bot::SquadOrder::Assault;
                }
                self.world.show_toast(if on { "AI FLANKING: ON" } else { "AI FLANKING: OFF" }, 2.0);
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::SelectMode(m) => {
                if self.world.mode != m {
                    self.world.mode = m;
                    let keep_screen = self.world.screen;
                    if keep_screen == ScreenState::MainMenu {
                        self.world.reset_objectives();
                        self.world.reset_match_stats();
                    } else {
                        self.world.play_again();
                        self.world.screen = keep_screen;
                    }
                }
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::StepBotCount(delta) => {
                let prev = self.world.config.bot_count;
                self.world.config.step_bot_count(delta);
                let bc = self.world.config.bot_count;
                if bc != prev {
                    self.world.rebuild_bots();
                    self.world.show_toast(
                        if bc == 0 { "BOTS: 0 (SOLO)".to_string() } else { format!("BOTS: {bc} ({}V{})", 1 + bc / 2, bc - bc / 2) },
                        2.0,
                    );
                }
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::CycleScoreLimit => {
                let lim = self.world.config.cycle_score_limit();
                self.world.score_limit = lim;
                if self.world.blue_score < lim && self.world.green_score < lim {
                    self.world.winner = None;
                }
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::RerollSeed => {
                let prev_screen = self.world.screen;
                let prev_diff = self.world.difficulty;
                let prev_weapon = self.world.pending_weapon;
                let prev_vol = self.world.sfx_volume;
                let prev_cfg = self.world.config;
                let prev_mode = self.world.mode;
                let mk = self.world.map_kind;
                let next_seed = self.world.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let mut w = GameWorld::new_with_config(mk, next_seed, prev_mode, prev_cfg);
                w.screen = prev_screen;
                w.difficulty = prev_diff;
                w.pending_weapon = prev_weapon;
                w.sfx_volume = prev_vol;
                self.world = w;
                if let Some(ref mut r) = self.renderer { r.clear_chunks(); }
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::CycleTeam => {
                let next = self.world.config.player_team.next();
                self.world.apply_player_team_choice(next);
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::CycleTimeOfDay => {
                self.world.config.time_of_day = self.world.config.time_of_day.next();
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::CycleWeather => {
                self.world.config.weather = self.world.config.weather.next();
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::ToggleUnlimitedBlocks => {
                self.world.config.unlimited_blocks = !self.world.config.unlimited_blocks;
                self.audio.play(SoundCmd::new(AudioEvent::UiClick));
            }
            UiAction::CycleVolume => {
                let next = if self.world.sfx_volume > 0.8 {
                    0.65
                } else if self.world.sfx_volume > 0.45 {
                    0.30
                } else if self.world.sfx_volume > 0.1 {
                    0.0
                } else {
                    1.0
                };
                self.world.sfx_volume = next;
                self.audio.set_volume(next);
                if next > 0.0 {
                    self.audio.play(SoundCmd::new(AudioEvent::UiClick));
                }
            }
        }
    }
}

impl ApplicationHandler<AppEvent> for SpadesApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        #[cfg(target_arch = "wasm32")]
        let window = {
            use wasm_bindgen::JsCast;
            use winit::platform::web::WindowAttributesExtWebSys;
            let web_win = web_sys::window().expect("browser window");
            let doc = web_win.document().expect("browser document");
            let canvas = doc
                .get_element_by_id("opentrench-canvas")
                .expect("canvas#opentrench-canvas")
                .dyn_into::<web_sys::HtmlCanvasElement>()
                .expect("HtmlCanvasElement");
            // Let CSS 100vw x 100vh own layout size; winit handles backing resolution
            let attrs = Window::default_attributes()
                .with_title("OpenTrench")
                .with_canvas(Some(canvas));
            Arc::new(event_loop.create_window(attrs).expect("create web window"))
        };

        #[cfg(not(target_arch = "wasm32"))]
        let window = {
            let attrs = Window::default_attributes()
                .with_title("OpenTrench — Destructible Voxel WWII Battlefield")
                .with_inner_size(LogicalSize::new(1280.0, 720.0));
            Arc::new(event_loop.create_window(attrs).expect("create window"))
        };

        self.window = Some(window.clone());
        let size = window.inner_size();

        #[cfg(target_arch = "wasm32")]
        {
            let proxy = self.proxy.clone();
            let win_clone = window.clone();
            let init_w = size.width.max(1);
            let init_h = size.height.max(1);
            wasm_bindgen_futures::spawn_local(async move {
                let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                    backends: wgpu::Backends::GL,
                    ..Default::default()
                });
                let surface = instance.create_surface(win_clone).expect("create webgl2 surface");
                let adapter = instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: Some(&surface),
                        force_fallback_adapter: false,
                    })
                    .await
                    .expect("No WebGL2 adapter available");
                let limits = adapter.limits();
                let max_tex = limits.max_texture_dimension_2d.max(512);
                let safe_w = init_w.min(max_tex);
                let safe_h = init_h.min(max_tex);
                let (device, queue) = adapter
                    .request_device(
                        &wgpu::DeviceDescriptor {
                            label: Some("opentrench_webgl2"),
                            required_features: wgpu::Features::empty(),
                            required_limits: limits,
                            memory_hints: wgpu::MemoryHints::default(),
                        },
                        None,
                    )
                    .await
                    .expect("request webgl2 device");
                let caps = surface.get_capabilities(&adapter);
                let format = caps
                    .formats
                    .iter()
                    .copied()
                    .find(|f| f.is_srgb())
                    .unwrap_or(caps.formats[0]);
                let cfg = wgpu::SurfaceConfiguration {
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    format,
                    width: safe_w,
                    height: safe_h,
                    present_mode: wgpu::PresentMode::AutoVsync,
                    alpha_mode: caps.alpha_modes[0],
                    view_formats: vec![],
                    desired_maximum_frame_latency: 2,
                };
                surface.configure(&device, &cfg);
                let renderer = Renderer::new(device, queue, format, cfg.width, cfg.height);
                let _ = proxy.send_event(AppEvent::GpuReady { surface, cfg, renderer });
            });
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
            let surface = instance.create_surface(window.clone()).expect("create surface");
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            }))
            .expect("adapter");
            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
                    .expect("device");
            let caps = surface.get_capabilities(&adapter);
            let format = caps
                .formats
                .iter()
                .copied()
                .find(|f| f.is_srgb())
                .unwrap_or(caps.formats[0]);
            let cfg = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                width: size.width.max(1),
                height: size.height.max(1),
                present_mode: wgpu::PresentMode::AutoVsync,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
            };
            surface.configure(&device, &cfg);
            let renderer = Renderer::new(device, queue, format, cfg.width, cfg.height);
            let _ = self.proxy.send_event(AppEvent::GpuReady { surface, cfg, renderer });
        }
    }

    fn user_event(&mut self, _el: &ActiveEventLoop, event: AppEvent) {
        match event {
            AppEvent::GpuReady { surface, cfg, renderer } => {
                self.renderer = Some(renderer);
                self.surface = Some(surface);
                self.surface_cfg = Some(cfg);
                self.last_frame = Instant::now();
                // Start unlocked so player can click Main Menu buttons cleanly!
                self.grab_mouse(false);
                if let Some(ref w) = self.window {
                    w.request_redraw();
                }
            }
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, ev: DeviceEvent) {
        if self.world.screen != ScreenState::Playing || !self.is_pointer_locked() {
            return;
        }
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = ev {
            if self.world.config.player_team == PlayerTeamChoice::Spectator {
                if self.world.spec_follow_id.is_none() {
                    let sens = 0.0026;
                    self.world.spec_yaw -= dx as f32 * sens;
                    self.world.spec_pitch = (self.world.spec_pitch - dy as f32 * sens).clamp(-1.45, 1.45);
                }
            } else {
                let p = self.world.player_mut();
                let sens = if p.ads && p.tool == ToolSlot::Weapon && p.weapon == crate::sim::weapons::WeaponKind::Sniper {
                    0.00085
                } else if p.ads {
                    0.0016
                } else {
                    0.0026
                };
                p.yaw -= dx as f32 * sens;
                p.pitch = (p.pitch - dy as f32 * sens).clamp(-1.45, 1.45);
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, ev: WindowEvent) {
        match ev {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(false) => {
                self.clear_held_inputs();
            }
            WindowEvent::Resized(sz) => {
                if sz.width == 0 || sz.height == 0 {
                    return;
                }
                if let (Some(ref mut cfg), Some(ref surf), Some(ref mut r)) =
                    (&mut self.surface_cfg, &self.surface, &mut self.renderer)
                {
                    let max_tex = r.device.limits().max_texture_dimension_2d.max(512);
                    cfg.width = sz.width.min(max_tex);
                    cfg.height = sz.height.min(max_tex);
                    surf.configure(&r.device, cfg);
                    r.resize(cfg.width, cfg.height);
                    r.buttons.clear();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                // Keep cursor coordinates in the exact pixel space of Renderer
                self.cursor_pos = (position.x as f32, position.y as f32);
                if let Some(ref mut r) = self.renderer {
                    r.cursor_pos = self.cursor_pos;
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let down = state == ElementState::Pressed;

                // Clickable Main Menu / Pause Menu interaction
                if self.world.screen != ScreenState::Playing {
                    if down && button == MouseButton::Left {
                        self.audio.unlock();
                        let (cx, cy) = self.cursor_pos;
                        let hit = self.renderer.as_ref().and_then(|r| r.hit_test_button(cx, cy));
                        if let Some(action) = hit {
                            self.handle_ui_action(action, event_loop);
                        }
                    }
                    return;
                }

                // Active gameplay: first click grabs/locks pointer
                if down && !self.is_pointer_locked() {
                    self.audio.unlock();
                    self.grab_mouse(true);
                    return;
                }
                match button {
                    MouseButton::Left => {
                        if down && !self.lmb_held {
                            self.lmb_pressed = true;
                        }
                        if !down && self.lmb_held {
                            self.lmb_released = true;
                        }
                        self.lmb_held = down;
                    }
                    MouseButton::Right => {
                        if down && !self.rmb_held {
                            self.rmb_pressed = true;
                        }
                        if !down && self.rmb_held {
                            self.rmb_released = true;
                        }
                        self.rmb_held = down;
                    }
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if self.world.screen != ScreenState::Playing {
                    return;
                }
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.05,
                };
                if dy.abs() > 0.1 {
                    let step: isize = if dy > 0.0 { -1 } else { 1 };
                    let next = (self.world.player().tool as isize + step).rem_euclid(6);
                    let slot = match next {
                        0 => ToolSlot::Spade,
                        1 => ToolSlot::Block,
                        2 => ToolSlot::Weapon,
                        3 => ToolSlot::Grenade,
                        4 => ToolSlot::Satchel,
                        _ => ToolSlot::Artillery,
                    };
                    self.world.select_player_tool(slot);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    let down = event.state == ElementState::Pressed;
                    if down && !event.repeat {
                        match code {
                            KeyCode::Enter if self.world.screen == ScreenState::MainMenu => {
                                self.handle_ui_action(UiAction::Deploy, event_loop);
                                return;
                            }
                            KeyCode::Escape => {
                                match self.world.screen {
                                    ScreenState::Playing => {
                                        self.clear_held_inputs();
                                        self.world.screen = ScreenState::PauseMenu;
                                        self.audio.play(SoundCmd::new(AudioEvent::UiClick));
                                        self.grab_mouse(false);
                                    }
                                    ScreenState::PauseMenu => {
                                        self.handle_ui_action(UiAction::Resume, event_loop);
                                    }
                                    ScreenState::MainMenu | ScreenState::Victory => {}
                                }
                                return;
                            }
                            KeyCode::Tab if self.world.screen == ScreenState::Playing => {
                                self.world.scoreboard_open = true;
                                return;
                            }
                            _ => {}
                        }
                    }

                    if !down && code == KeyCode::Tab {
                        self.world.scoreboard_open = false;
                        return;
                    }

                    if self.world.screen != ScreenState::Playing {
                        return;
                    }

                    if down {
                        if event.repeat {
                            return;
                        }
                        let first_press = !self.keys.contains(&code);
                        self.keys.insert(code);
                        if first_press {
                            match code {
                                KeyCode::Space => self.jump_pressed = true,
                                KeyCode::Digit1 => { self.world.select_player_tool(ToolSlot::Spade); }
                                KeyCode::Digit2 => { self.world.select_player_tool(ToolSlot::Block); }
                                KeyCode::Digit3 => { self.world.select_player_tool(ToolSlot::Weapon); }
                                KeyCode::Digit4 => { self.world.select_player_tool(ToolSlot::Grenade); }
                                KeyCode::Digit5 => { self.world.select_player_tool(ToolSlot::Satchel); }
                                KeyCode::Digit6 => { self.world.select_player_tool(ToolSlot::Artillery); }
                                KeyCode::KeyX => { self.world.quick_switch_tool(); }
                                KeyCode::KeyG => self.detonate_pressed = true,
                                KeyCode::KeyH => {
                                    if self.world.config.player_team != PlayerTeamChoice::Spectator {
                                        self.drop_supply_pressed = true;
                                    }
                                }
                                KeyCode::KeyZ => {
                                    if self.world.config.player_team != PlayerTeamChoice::Spectator {
                                        self.ping_pressed = true;
                                    }
                                }
                                KeyCode::KeyB => {
                                    if self.world.config.player_team != PlayerTeamChoice::Spectator {
                                        self.barricade_pressed = true;
                                    }
                                }
                                KeyCode::KeyQ => {
                                    let p = self.world.player_mut();
                                    p.palette_idx =
                                        (p.palette_idx + BLOCK_PALETTE.len() - 1) % BLOCK_PALETTE.len();
                                    p.block_color = BLOCK_PALETTE[p.palette_idx];
                                    self.audio.play(SoundCmd::new(AudioEvent::UiClick));
                                }
                                KeyCode::KeyE => {
                                    let p = self.world.player_mut();
                                    p.palette_idx = (p.palette_idx + 1) % BLOCK_PALETTE.len();
                                    p.block_color = BLOCK_PALETTE[p.palette_idx];
                                    self.audio.play(SoundCmd::new(AudioEvent::UiClick));
                                }
                                KeyCode::KeyF if self.world.config.player_team == PlayerTeamChoice::Spectator => {
                                    self.world.cycle_spectator_follow();
                                }
                                KeyCode::KeyF if self.world.player().tool == ToolSlot::Block => {
                                    self.world.use_block_eyedropper(0);
                                }
                                KeyCode::KeyV => {
                                    if self.world.config.player_team != PlayerTeamChoice::Spectator {
                                        self.world.cycle_squad_order();
                                    }
                                }
                                KeyCode::KeyM => {
                                    self.world.map_overlay_open = !self.world.map_overlay_open;
                                    self.audio.play(SoundCmd::new(AudioEvent::UiClick));
                                }
                                _ => {}
                            }
                        }
                    } else {
                        self.keys.remove(&code);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().min(0.05);
                self.last_frame = now;

                let inp = InputState {
                    forward: (self.keys.contains(&KeyCode::KeyW) as i32
                        - self.keys.contains(&KeyCode::KeyS) as i32) as f32,
                    right: (self.keys.contains(&KeyCode::KeyD) as i32
                        - self.keys.contains(&KeyCode::KeyA) as i32) as f32,
                    jump_just_pressed: self.jump_pressed,
                    jump_held: self.keys.contains(&KeyCode::Space),
                    sprint: self.keys.contains(&KeyCode::ShiftLeft),
                    crouch: self.keys.contains(&KeyCode::ControlLeft)
                        || self.keys.contains(&KeyCode::KeyC),
                    fire_held: self.lmb_held,
                    fire_just_pressed: self.lmb_pressed,
                    fire_just_released: self.lmb_released,
                    rmb_held: self.rmb_held,
                    rmb_just_pressed: self.rmb_pressed,
                    rmb_just_released: self.rmb_released,
                    detonate_pressed: self.detonate_pressed,
                    drop_supply_pressed: self.drop_supply_pressed,
                    ping_pressed: self.ping_pressed,
                    build_barricade_pressed: self.barricade_pressed,
                    reload: self.keys.contains(&KeyCode::KeyR),
                };
                self.jump_pressed = false;
                self.lmb_pressed = false;
                self.lmb_released = false;
                self.rmb_pressed = false;
                self.rmb_released = false;
                self.detonate_pressed = false;
                self.drop_supply_pressed = false;
                self.ping_pressed = false;
                self.barricade_pressed = false;

                self.world.step(&inp, dt);
                if self.world.winner.is_some() && self.world.screen == ScreenState::Playing {
                    self.clear_held_inputs();
                    self.world.screen = ScreenState::Victory;
                    self.grab_mouse(false);
                }
                for ev in self.world.audio_events.drain(..) {
                    self.audio.play(ev);
                }

                if let (Some(ref surf), Some(ref mut r)) = (&self.surface, &mut self.renderer) {
                    r.sync_world(&mut self.world, 20);
                    if let Ok(frame) = surf.get_current_texture() {
                        let view = frame
                            .texture
                            .create_view(&wgpu::TextureViewDescriptor::default());
                        let (eye, yaw, pitch, draw_vm) = if self.world.screen == ScreenState::MainMenu {
                            let (mp, my, mpitch) = Renderer::menu_camera(&self.world);
                            (mp, my, mpitch, false)
                        } else if self.world.config.player_team == PlayerTeamChoice::Spectator {
                            (self.world.spec_pos, self.world.spec_yaw, self.world.spec_pitch, false)
                        } else if !self.world.player().alive {
                            // Smooth death-cam orbiting killer (if alive) or NEAREST friendly bot
                            let focus = self.world.last_killer_id
                                .and_then(|kid| self.world.entities.get(kid))
                                .filter(|e| e.alive)
                                .or_else(|| {
                                    let ppos = self.world.player().body.pos;
                                    self.world.entities[1..].iter()
                                        .filter(|e| e.alive && e.team == self.world.player().team)
                                        .min_by(|a, b| a.body.pos.distance_squared(ppos).total_cmp(&b.body.pos.distance_squared(ppos)))
                                })
                                .map(|e| e.body.pos)
                                .unwrap_or(self.world.player().body.pos);
                            let ang = self.world.time * 0.65;
                            let cpos = focus + Vec3::new(ang.cos() * 8.0, 5.5, ang.sin() * 8.0);
                            let to_f = (focus + Vec3::Y * 1.4 - cpos).normalize_or_zero();
                            let cyaw = (-to_f.x).atan2(-to_f.z);
                            let cpitch = to_f.y.clamp(-0.95, 0.95).asin();
                            (cpos, cyaw, cpitch, false)
                        } else {
                            let p = self.world.player();
                            let ads_damp = if p.ads_blend > 0.4 { 0.30 } else { 1.0 };
                            let sh = self.world.screen_shake * self.world.screen_shake * ads_damp;
                            let syaw = p.yaw + (self.world.time * 47.0).sin() * 0.008 * sh;
                            let spitch = (p.pitch + (self.world.time * 53.0).cos() * 0.006 * sh).clamp(-1.45, 1.45);
                            (Vec3::new(p.body.pos.x, p.smooth_eye_y, p.body.pos.z), syaw, spitch, true)
                        };
                        r.render_frame(&view, &self.world, eye, yaw, pitch, draw_vm, true);
                        frame.present();
                    }
                }
                if let Some(ref w) = self.window {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn run_native() {
    let event_loop = EventLoop::<AppEvent>::with_user_event()
        .build()
        .expect("create event loop");
    let proxy = event_loop.create_proxy();
    let mut app = SpadesApp::new(proxy);
    event_loop.run_app(&mut app).expect("run app");
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn run_web() {
    use winit::platform::web::EventLoopExtWebSys;
    console_error_panic_hook::set_once();
    let event_loop = EventLoop::<AppEvent>::with_user_event()
        .build()
        .expect("create web event loop");
    let proxy = event_loop.create_proxy();
    let app = SpadesApp::new(proxy);
    event_loop.spawn_app(app);
}
