//! Custom wgpu 3D voxel renderer, interactive Main Menu & Pause/Loadout Menu,
//! compass, live 512x512 minimap, A1-H8 tactical map, HUD polish, and PNG capture.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use crate::ai::bot::{AiBuildIntensity, AiDifficulty};
use crate::render::font::glyph;
use crate::render::kv6;
use crate::sim::weapons::{ToolSlot, WeaponKind, BLOCK_PALETTE};
use crate::sim::world::{GameMode, GameWorld, PlayerTeamChoice, ScreenState, Team, WeatherKind};
use crate::vxl::mapgen::MapKind;
use crate::vxl::mesher::{mesh_chunk, VoxelVertex, SUN_DIR};
use crate::vxl::{CHUNKS_X, CHUNKS_Z, MAP_D, MAP_W};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiAction {
    Deploy,
    PlayAgain,
    Resume,
    Redeploy,
    ReturnMainMenu,
    Quit,
    SelectMap(MapKind),
    StepMap(i32),
    RerollSeed,
    SaveVxl,
    LoadVxl,
    SelectWeapon(WeaponKind),
    SelectDifficulty(AiDifficulty),
    SelectBuildIntensity(AiBuildIntensity),
    ToggleAiTrenches,
    ToggleAiHumanAim,
    ToggleAiGrenades,
    ToggleAiFlanking,
    SelectMode(GameMode),
    StepBotCount(i32),
    CycleScoreLimit,
    CycleTeam,
    CycleTimeOfDay,
    CycleWeather,
    ToggleUnlimitedBlocks,
    CycleVolume,
}

#[derive(Clone, Copy, Debug)]
pub struct UiButton {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub action: UiAction,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    fog_color: [f32; 4],
    time_sun: [f32; 4],
    ambient_tint: [f32; 4],
    flash_light: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct UiVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [f32; 4],
}

struct ChunkGpu {
    vbuf: wgpu::Buffer,
    count: u32,
}

pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub format: wgpu::TextureFormat,
    pub width: u32,
    pub height: u32,
    pub cursor_pos: (f32, f32),
    pub buttons: Vec<UiButton>,
    depth_view: wgpu::TextureView,
    world_pipe: wgpu::RenderPipeline,
    vm_pipe: wgpu::RenderPipeline,
    ui_color_pipe: wgpu::RenderPipeline,
    ui_tex_pipe: wgpu::RenderPipeline,
    cam_buf: wgpu::Buffer,
    cam_bind: wgpu::BindGroup,
    vm_cam_buf: wgpu::Buffer,
    vm_cam_bind: wgpu::BindGroup,
    minimap_tex: wgpu::Texture,
    minimap_bind: wgpu::BindGroup,
    minimap_force_upload: bool,
    chunks: Vec<Option<ChunkGpu>>,
    water_buf: wgpu::Buffer,
    water_count: u32,
    last_water_color: [f32; 4],
}

/// Computes a uniform UI scale so a `panel_w x panel_h` panel (and all proportional children)
/// fits cleanly inside `w x h` with at least `margin` px padding on every side, matching 1.0 at 1280x720.
pub fn panel_fit_scale(w: f32, h: f32, panel_w: f32, panel_h: f32, margin: f32) -> f32 {
    let base = (w / 1280.0).min(h / 720.0);
    let fit_w = (w - margin * 2.0).max(80.0) / panel_w.max(1.0);
    let fit_h = (h - margin * 2.0).max(80.0) / panel_h.max(1.0);
    base.min(fit_w).min(fit_h).clamp(0.28, 1.15)
}

impl Renderer {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, format: wgpu::TextureFormat, width: u32, height: u32) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("opentrench_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });

        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cam_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let ui_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ui_tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let cam_init = CameraUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            cam_pos: [0.0; 4],
            fog_color: [0.58, 0.74, 0.88, 0.0040],
            time_sun: [0.0, SUN_DIR[0], SUN_DIR[1], SUN_DIR[2]],
            ambient_tint: [1.0, 1.0, 1.0, 0.0],
            flash_light: [0.0; 4],
        };
        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cam_buf"),
            contents: bytemuck::bytes_of(&cam_init),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let cam_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cam_bind"),
            layout: &cam_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() }],
        });
        let vm_cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vm_cam_buf"),
            contents: bytemuck::bytes_of(&cam_init),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let vm_cam_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vm_cam_bind"),
            layout: &cam_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: vm_cam_buf.as_entire_binding() }],
        });

        let minimap_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("minimap_tex"),
            size: wgpu::Extent3d { width: MAP_W as u32, height: MAP_D as u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let minimap_view = minimap_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let minimap_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let minimap_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("minimap_bind"),
            layout: &ui_tex_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&minimap_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&minimap_samp) },
            ],
        });

        let world_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("world_pl"),
            bind_group_layouts: &[&cam_bgl],
            push_constant_ranges: &[],
        });
        let v_attr = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4];
        let v_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<VoxelVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &v_attr,
        };

        let make_3d_pipe = |label, vs, fs, cull| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&world_pl),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some(vs), buffers: &[v_layout.clone()], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: cull,
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };

        let world_pipe = make_3d_pipe("world_pipe", "vs_world", "fs_world", Some(wgpu::Face::Back));
        let vm_pipe = make_3d_pipe("vm_pipe", "vs_viewmodel", "fs_viewmodel", None);

        let ui_pl_col = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ui_pl_col"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });
        let ui_pl_tex = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ui_pl_tex"),
            bind_group_layouts: &[&ui_tex_bgl],
            push_constant_ranges: &[],
        });
        let ui_attr = wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Float32x4];
        let ui_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<UiVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &ui_attr,
        };
        let make_ui_pipe = |label, layout, fs| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_ui"), buffers: &[ui_layout.clone()], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        let ui_color_pipe = make_ui_pipe("ui_color", &ui_pl_col, "fs_ui_color");
        let ui_tex_pipe = make_ui_pipe("ui_tex", &ui_pl_tex, "fs_ui_tex");

        // Subdivided translucent river water plane updated dynamically per MapKind palette
        let wc = [0.12, 0.38, 0.66, 0.84];
        let water_verts = Self::build_water_verts(wc);
        let water_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("water_buf"),
            contents: bytemuck::cast_slice(&water_verts),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });

        let depth_view = Self::make_depth_view(&device, width, height);
        let mut chunks = Vec::with_capacity(CHUNKS_X * CHUNKS_Z);
        for _ in 0..(CHUNKS_X * CHUNKS_Z) {
            chunks.push(None);
        }

        Self {
            device, queue, format, width, height,
            cursor_pos: (0.0, 0.0),
            buttons: Vec::new(),
            depth_view,
            world_pipe, vm_pipe, ui_color_pipe, ui_tex_pipe,
            cam_buf, cam_bind, vm_cam_buf, vm_cam_bind,
            minimap_tex, minimap_bind, minimap_force_upload: true, chunks,
            water_buf, water_count: 6, last_water_color: wc,
        }
    }

    fn build_water_verts(wc: [f32; 4]) -> [VoxelVertex; 6] {
        let wy = 1.38f32;
        [
            VoxelVertex { pos: [0.0, wy, 0.0], normal: [0.0, 1.0, 0.0], color: wc },
            VoxelVertex { pos: [0.0, wy, MAP_D as f32], normal: [0.0, 1.0, 0.0], color: wc },
            VoxelVertex { pos: [MAP_W as f32, wy, MAP_D as f32], normal: [0.0, 1.0, 0.0], color: wc },
            VoxelVertex { pos: [0.0, wy, 0.0], normal: [0.0, 1.0, 0.0], color: wc },
            VoxelVertex { pos: [MAP_W as f32, wy, MAP_D as f32], normal: [0.0, 1.0, 0.0], color: wc },
            VoxelVertex { pos: [MAP_W as f32, wy, 0.0], normal: [0.0, 1.0, 0.0], color: wc },
        ]
    }

    fn make_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        tex.create_view(&wgpu::TextureViewDescriptor::default())
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 { return; }
        self.width = width;
        self.height = height;
        self.depth_view = Self::make_depth_view(&self.device, width, height);
    }

    pub fn clear_chunks(&mut self) {
        for slot in &mut self.chunks {
            *slot = None;
        }
        self.minimap_force_upload = true;
    }

    pub fn hit_test_button(&self, x: f32, y: f32) -> Option<UiAction> {
        for b in self.buttons.iter().rev() {
            if x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h {
                return Some(b.action);
            }
        }
        None
    }

    /// Orbiting live battlefield camera over the active map for the Main Menu.
    pub fn menu_camera(world: &GameWorld) -> (Vec3, f32, f32) {
        let angle = world.time * 0.14 + 2.35;
        let radius = 104.0;
        let target = world.meta.sector_positions[1];
        let pos = Vec3::new(target.x + angle.cos() * radius, target.y + 46.0, target.z + angle.sin() * radius);
        let to_t = (target - pos).normalize_or_zero();
        let yaw = (-to_t.x).atan2(-to_t.z);
        let pitch = to_t.y.clamp(-0.98, 0.98).asin();
        (pos, yaw, pitch)
    }

    pub fn sync_world(&mut self, world: &mut GameWorld, max_chunks_per_frame: usize) {
        let focus = if world.screen == ScreenState::MainMenu {
            world.meta.sector_positions[1]
        } else {
            world.listener_pos()
        };
        let px_chunk = (focus.x / 16.0).clamp(0.0, (CHUNKS_X - 1) as f32) as i32;
        let py_chunk = (focus.z / 16.0).clamp(0.0, (CHUNKS_Z - 1) as f32) as i32;
        let mut dirty: Vec<(i32, usize, usize)> = Vec::new();
        for cy in 0..CHUNKS_Z {
            for cx in 0..CHUNKS_X {
                if world.map.dirty_chunks[cx + cy * CHUNKS_X] {
                    let dx = cx as i32 - px_chunk;
                    let dy = cy as i32 - py_chunk;
                    dirty.push((dx * dx + dy * dy, cx, cy));
                }
            }
        }
        dirty.sort_unstable_by_key(|item| item.0);
        for (_, cx, cy) in dirty.into_iter().take(max_chunks_per_frame) {
            let idx = cx + cy * CHUNKS_X;
            world.map.dirty_chunks[idx] = false;
            let verts = mesh_chunk(&world.map, cx, cy);
            if verts.is_empty() {
                self.chunks[idx] = None;
            } else {
                let vbuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("chunk_vbuf"),
                    contents: bytemuck::cast_slice(&verts),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                self.chunks[idx] = Some(ChunkGpu { vbuf, count: verts.len() as u32 });
            }
        }

        let wc = if world.custom_map_loaded { [0.10, 0.38, 0.60, 0.86] } else { world.map_kind.water_color() };
        if wc != self.last_water_color {
            self.last_water_color = wc;
            let verts = Self::build_water_verts(wc);
            self.queue.write_buffer(&self.water_buf, 0, bytemuck::cast_slice(&verts));
        }

        if world.map.minimap_dirty || self.minimap_force_upload {
            world.map.minimap_dirty = false;
            self.minimap_force_upload = false;
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.minimap_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &world.map.minimap_rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(MAP_W as u32 * 4),
                    rows_per_image: Some(MAP_D as u32),
                },
                wgpu::Extent3d { width: MAP_W as u32, height: MAP_D as u32, depth_or_array_layers: 1 },
            );
        }
    }

    pub fn render_frame(
        &mut self,
        target_view: &wgpu::TextureView,
        world: &GameWorld,
        cam_pos: Vec3,
        cam_yaw: f32,
        cam_pitch: f32,
        draw_viewmodel: bool,
        draw_hud: bool,
    ) {
        let aspect = self.width.max(1) as f32 / self.height.max(1) as f32;
        let p = world.player();
        let fov_deg = if draw_viewmodel && p.tool == ToolSlot::Weapon {
            let base = 72.0 + if p.sprinting { 4.0 } else { 0.0 };
            let ads_fov = p.weapon.stats().ads_fov_deg;
            base + (ads_fov - base) * p.ads_blend.clamp(0.0, 1.0)
        } else {
            72.0
        };
        let proj = Mat4::perspective_rh(fov_deg.to_radians(), aspect, 0.2, 600.0);
        let dir = GameWorld::look_dir(cam_yaw, cam_pitch);
        let view = Mat4::look_to_rh(cam_pos, dir, Vec3::Y);
        let vp = proj * view;

        let tod = world.config.time_of_day;
        let fog = tod.fog_color_density();
        let sun = tod.sun_dir();
        let sky = tod.sky_clear();
        let amb = tod.ambient_tint();
        let u = CameraUniform {
            view_proj: vp.to_cols_array_2d(),
            cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 1.0],
            fog_color: fog,
            time_sun: [world.time, sun[0], sun[1], sun[2]],
            ambient_tint: amb,
            flash_light: [world.flash_pos.x, world.flash_pos.y, world.flash_pos.z, world.flash_intensity],
        };
        self.queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&u));

        let vm_proj = Mat4::perspective_rh(66.0f32.to_radians(), aspect, 0.04, 5.0);
        let vm_u = CameraUniform {
            view_proj: vm_proj.to_cols_array_2d(),
            cam_pos: [0.0; 4],
            fog_color: fog,
            time_sun: [world.time, sun[0], sun[1], sun[2]],
            ambient_tint: [1.0, 1.0, 1.0, 0.0],
            flash_light: [0.0; 4],
        };
        self.queue.write_buffer(&self.vm_cam_buf, 0, bytemuck::bytes_of(&vm_u));

        // Dynamic world geometry: celestial skybox, soldiers, Intel, tracers, debris, grenades, placement ghost
        let mut dyn_verts = Vec::with_capacity(8192);
        kv6::push_celestial_sky(&mut dyn_verts, cam_pos, tod, world.time);
        for c in &world.supply_crates {
            kv6::push_supply_crate(&mut dyn_verts, c.pos, c.team);
        }
        for e in &world.entities {
            if !e.alive || (e.is_player && draw_viewmodel) {
                continue;
            }
            if e.body.pos.distance(cam_pos) > 360.0 {
                continue;
            }
            let has_intel = world.intels.iter().any(|it| it.carrier_id == Some(e.id));
            kv6::push_soldier(&mut dyn_verts, e, has_intel);
        }
        if world.mode == GameMode::IntelCtf {
            let bob = (world.time * 2.5).sin() * 0.22;
            for it in &world.intels {
                if it.carrier_id.is_none() {
                    kv6::push_intel_briefcase(&mut dyn_verts, it.pos, it.team, bob);
                }
            }
        }
        for tr in &world.tracers {
            kv6::push_tracer(&mut dyn_verts, tr.from, tr.to, tr.color);
        }
        for d in &world.debris {
            kv6::push_box(&mut dyn_verts, d.pos, Vec3::splat(d.size * 0.5), d.color, Mat4::IDENTITY);
        }
        for g in &world.grenades {
            let gc = if g.is_smoke { [0.64, 0.68, 0.72] } else { [0.22, 0.34, 0.18] };
            kv6::push_box(&mut dyn_verts, g.pos, Vec3::splat(0.18), gc, Mat4::IDENTITY);
        }
        // Soft billowing volumetric smoke cloud clusters (7 expanding puffs per active SmokeCloud!)
        const SMOKE_OFFS: [Vec3; 7] = [
            Vec3::new(0.0, 1.5, 0.0),
            Vec3::new(1.9, 1.1, 0.7),
            Vec3::new(-1.8, 1.3, 0.9),
            Vec3::new(0.6, 1.2, -1.9),
            Vec3::new(-0.9, 1.8, -1.5),
            Vec3::new(1.1, 2.7, -0.6),
            Vec3::new(-1.1, 2.6, 0.8),
        ];
        for c in &world.smoke_clouds {
            let scale = c.effective_scale();
            if scale < 0.08 {
                continue;
            }
            for (pi, off) in SMOKE_OFFS.iter().enumerate() {
                let ph = world.time * 0.85 + c.anim_seed + pi as f32 * 0.9;
                let sway = Vec3::new(ph.sin() * 0.38, (ph * 1.1).cos() * 0.22, (ph * 0.7).cos() * 0.38);
                let sz = (1.60 + (pi % 3) as f32 * 0.36) * scale;
                let shade = 0.72 + (pi % 3) as f32 * 0.04;
                let col = [shade, shade + 0.02, (shade + 0.04).min(1.0)];
                kv6::push_box(&mut dyn_verts, c.pos + *off * scale + sway, Vec3::splat(sz), col, Mat4::IDENTITY);
            }
        }
        for s in &world.placed_satchels {
            kv6::push_satchel(&mut dyn_verts, s.pos, s.blink);
        }
        // Animated waving team flags at Command Tents + Sector flags in Frontline Sectors mode
        kv6::push_waving_flag(&mut dyn_verts, world.meta.blue_tent + Vec3::new(0.0, 0.0, -3.5), [0.22, 0.56, 0.96], world.time, 1.0);
        kv6::push_waving_flag(&mut dyn_verts, world.meta.green_tent + Vec3::new(0.0, 0.0, -3.5), [0.26, 0.78, 0.34], world.time, 1.0);
        if world.mode == GameMode::FrontlineSectors {
            for sec in &world.sectors {
                let sc = if sec.progress > 0.1 {
                    [0.22, 0.56, 0.96]
                } else if sec.progress < -0.1 {
                    [0.26, 0.78, 0.34]
                } else {
                    [0.92, 0.80, 0.32]
                };
                kv6::push_waving_flag(&mut dyn_verts, sec.pos, sc, world.time, 0.30 + 0.70 * sec.progress.abs());
            }
        } else if world.mode == GameMode::KingOfTheHill {
            let hill = &world.sectors[1];
            let hc = match hill.owner {
                Some(Team::Blue) => [0.22, 0.56, 0.96],
                Some(Team::Green) => [0.26, 0.78, 0.34],
                None => [0.96, 0.82, 0.30],
            };
            kv6::push_waving_flag(&mut dyn_verts, hill.pos, hc, world.time, 0.30 + 0.70 * hill.progress.abs());
        }
        // Active incoming artillery flares (visible until final shell lands!)
        for st in &world.artillery_strikes {
            if st.shells_left > 0 {
                kv6::push_artillery_flare(&mut dyn_verts, st.target, world.time);
            }
        }
        // Deterministic camera-local Rain & Snow weather particles (with 4m eye exclusion cylinder!)
        if world.config.weather != WeatherKind::Clear {
            let is_rain = world.config.weather == WeatherKind::Rain;
            let fall_spd = if is_rain { 26.0 } else { 4.2 };
            let col = if is_rain { [0.64, 0.72, 0.80] } else { [0.95, 0.97, 1.0] };
            let half = if is_rain { Vec3::new(0.014, 0.32, 0.014) } else { Vec3::splat(0.085) };
            for i in 0..140u32 {
                let h1 = ((i.wrapping_mul(2654435761)) & 0xFFFF) as f32 / 65535.0;
                let h2 = ((i.wrapping_mul(2246822519)) & 0xFFFF) as f32 / 65535.0;
                let h3 = ((i.wrapping_mul(3266489917)) & 0xFFFF) as f32 / 65535.0;
                let dx = (h1 - 0.5) * 42.0 + if is_rain { 0.0 } else { (world.time * 0.9 + h3 * 6.28).sin() * 1.4 };
                let dz = (h2 - 0.5) * 42.0;
                if dx * dx + dz * dz < 16.0 {
                    continue;
                }
                let dy = 14.0 - ((world.time * fall_spd + h3 * 22.0).rem_euclid(22.0));
                let pp = cam_pos + Vec3::new(dx, dy, dz);
                if pp.y >= world.map.surface_world_y(pp.x, pp.z) {
                    kv6::push_box(&mut dyn_verts, pp, half, col, Mat4::IDENTITY);
                }
            }
        }
        if draw_viewmodel && p.alive {
            match p.tool {
                ToolSlot::Block => {
                    if let Some(hit) = world.map.raycast(cam_pos, dir, 5.8) {
                        let pv = hit.prev_voxel;
                        let bc = [
                            (p.block_color[0] as f32 / 255.0 * 1.15).min(1.0),
                            (p.block_color[1] as f32 / 255.0 * 1.15).min(1.0),
                            (p.block_color[2] as f32 / 255.0 * 1.15).min(1.0),
                        ];
                        if let Some(start_v) = world.block_line_start {
                            for lv in GameWorld::compute_block_line(start_v, pv, 8) {
                                let lc = Vec3::new(lv.x as f32 + 0.5, (63 - lv.z) as f32 + 0.5, lv.y as f32 + 0.5);
                                kv6::push_box(&mut dyn_verts, lc, Vec3::splat(0.46), [0.98, 0.88, 0.36], Mat4::IDENTITY);
                            }
                        } else {
                            let center = Vec3::new(pv.x as f32 + 0.5, (63 - pv.z) as f32 + 0.5, pv.y as f32 + 0.5);
                            kv6::push_box(&mut dyn_verts, center, Vec3::splat(0.48), bc, Mat4::IDENTITY);
                        }
                    }
                }
                ToolSlot::Spade => {
                    if let Some(hit) = world.map.raycast(cam_pos, dir, 4.2) {
                        let hv = hit.voxel;
                        let center = Vec3::new(hv.x as f32 + 0.5, (63 - hv.z) as f32 + 0.5, hv.y as f32 + 0.5)
                            + hit.normal * 0.53;
                        let n = hit.normal.abs();
                        let half = Vec3::new(
                            if n.x > 0.5 { 0.03 } else { 0.20 },
                            if n.y > 0.5 { 0.03 } else { 0.20 },
                            if n.z > 0.5 { 0.03 } else { 0.20 },
                        );
                        kv6::push_box(&mut dyn_verts, center, half, [0.98, 0.88, 0.36], Mat4::IDENTITY);
                    }
                }
                _ => {}
            }
        }
        let dyn_buf = if !dyn_verts.is_empty() {
            Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dyn_buf"),
                contents: bytemuck::cast_slice(&dyn_verts),
                usage: wgpu::BufferUsages::VERTEX,
            }))
        } else {
            None
        };

        let mut vm_verts = Vec::new();
        if draw_viewmodel && p.alive && world.screen == ScreenState::Playing {
            kv6::push_viewmodel(&mut vm_verts, p);
        }
        let vm_buf = if !vm_verts.is_empty() {
            Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vm_buf"),
                contents: bytemuck::cast_slice(&vm_verts),
                usage: wgpu::BufferUsages::VERTEX,
            }))
        } else {
            None
        };

        // 2D UI quads (bg -> minimap texture -> fg) + interactive button hit-rects
        self.buttons.clear();
        let mut ui_bg_verts = Vec::new();
        let mut ui_fg_verts = Vec::new();
        let mut ui_tex_verts = Vec::new();
        let mut buttons = Vec::new();
        if draw_hud {
            match world.screen {
                ScreenState::MainMenu => self.build_main_menu(&mut ui_bg_verts, &mut ui_fg_verts, &mut buttons, world),
                ScreenState::PauseMenu => self.build_pause_menu(&mut ui_bg_verts, &mut ui_fg_verts, &mut buttons, world),
                ScreenState::Victory => self.build_victory_screen(&mut ui_bg_verts, &mut ui_fg_verts, &mut buttons, world),
                ScreenState::Playing => self.build_hud(&mut ui_bg_verts, &mut ui_fg_verts, &mut ui_tex_verts, world, vp, cam_pos, cam_yaw),
            }
        }
        self.buttons = buttons;

        let ui_bg_buf = if !ui_bg_verts.is_empty() {
            Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ui_bg_buf"),
                contents: bytemuck::cast_slice(&ui_bg_verts),
                usage: wgpu::BufferUsages::VERTEX,
            }))
        } else { None };
        let ui_fg_buf = if !ui_fg_verts.is_empty() {
            Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ui_fg_buf"),
                contents: bytemuck::cast_slice(&ui_fg_verts),
                usage: wgpu::BufferUsages::VERTEX,
            }))
        } else { None };
        let ui_tex_buf = if !ui_tex_verts.is_empty() {
            Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ui_tex_buf"),
                contents: bytemuck::cast_slice(&ui_tex_verts),
                usage: wgpu::BufferUsages::VERTEX,
            }))
        } else { None };

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });

        // Pass 1: 3D Voxel World + Water + Entities + Tracers
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: sky[0], g: sky[1], b: sky[2], a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_pipeline(&self.world_pipe);
            rp.set_bind_group(0, &self.cam_bind, &[]);
            for ch in self.chunks.iter().flatten() {
                rp.set_vertex_buffer(0, ch.vbuf.slice(..));
                rp.draw(0..ch.count, 0..1);
            }
            rp.set_vertex_buffer(0, self.water_buf.slice(..));
            rp.draw(0..self.water_count, 0..1);
            if let Some(ref db) = dyn_buf {
                rp.set_vertex_buffer(0, db.slice(..));
                rp.draw(0..dyn_verts.len() as u32, 0..1);
            }
        }

        // Pass 2: First-person viewmodel (depth-cleared)
        if let Some(ref vb) = vm_buf {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vm_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_pipeline(&self.vm_pipe);
            rp.set_bind_group(0, &self.vm_cam_bind, &[]);
            rp.set_vertex_buffer(0, vb.slice(..));
            rp.draw(0..vm_verts.len() as u32, 0..1);
        }

        // Pass 3: 2D UI
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            if let Some(ref bgb) = ui_bg_buf {
                rp.set_pipeline(&self.ui_color_pipe);
                rp.set_vertex_buffer(0, bgb.slice(..));
                rp.draw(0..ui_bg_verts.len() as u32, 0..1);
            }
            if let Some(ref tb) = ui_tex_buf {
                rp.set_pipeline(&self.ui_tex_pipe);
                rp.set_bind_group(0, &self.minimap_bind, &[]);
                rp.set_vertex_buffer(0, tb.slice(..));
                rp.draw(0..ui_tex_verts.len() as u32, 0..1);
            }
            if let Some(ref fgb) = ui_fg_buf {
                rp.set_pipeline(&self.ui_color_pipe);
                rp.set_vertex_buffer(0, fgb.slice(..));
                rp.draw(0..ui_fg_verts.len() as u32, 0..1);
            }
        }

        self.queue.submit(std::iter::once(enc.finish()));
    }

    #[allow(clippy::too_many_arguments)]
    fn push_button(
        &self,
        bg: &mut Vec<UiVertex>,
        fg: &mut Vec<UiVertex>,
        buttons: &mut Vec<UiButton>,
        x: f32, y: f32, w: f32, h: f32,
        label: &str,
        scale: f32,
        selected: bool,
        primary: bool,
        action: UiAction,
    ) {
        let (cx, cy) = self.cursor_pos;
        let hovered = cx >= x && cx <= x + w && cy >= y && cy <= y + h;
        let fill = if primary {
            if hovered { [0.95, 0.78, 0.34, 0.96] } else { [0.85, 0.67, 0.25, 0.95] }
        } else if selected {
            if hovered { [0.24, 0.34, 0.42, 0.94] } else { [0.18, 0.26, 0.33, 0.92] }
        } else if hovered {
            [0.20, 0.25, 0.28, 0.92]
        } else {
            [0.10, 0.13, 0.15, 0.86]
        };
        let border = if primary {
            [1.0, 0.92, 0.62, 1.0]
        } else if selected {
            [0.92, 0.76, 0.30, 1.0]
        } else if hovered {
            [0.72, 0.78, 0.82, 0.92]
        } else {
            [0.34, 0.42, 0.48, 0.78]
        };
        self.push_rect(bg, x - 2.0, y - 2.0, w + 4.0, h + 4.0, border);
        self.push_rect(bg, x, y, w, h, fill);

        let txt_col = if primary {
            [0.08, 0.09, 0.09, 1.0]
        } else if selected {
            [0.98, 0.93, 0.70, 1.0]
        } else {
            [0.90, 0.92, 0.90, 1.0]
        };
        let tw = label.len() as f32 * 6.0 * scale;
        let tx = x + (w - tw) * 0.5;
        let ty = y + (h - 7.0 * scale) * 0.5;
        self.push_text(fg, tx, ty, scale, label, txt_col);
        buttons.push(UiButton { x, y, w, h, action });
    }

    fn build_main_menu(
        &self,
        bg: &mut Vec<UiVertex>,
        fg: &mut Vec<UiVertex>,
        buttons: &mut Vec<UiButton>,
        world: &GameWorld,
    ) {
        let w = self.width as f32;
        let h = self.height as f32;
        let s = panel_fit_scale(w, h, 570.0, 694.0, 12.0);

        // Subtle atmospheric dark edge vignette so menu pops over the live orbiting battle
        self.push_rect(bg, 0.0, 0.0, w, h, [0.03, 0.05, 0.07, 0.42]);

        // Left Command Panel (identical at 1280x720, centered cleanly on narrow <1000px viewports!)
        let pw = 532.0 * s;
        let ph = 694.0 * s;
        let px = if w >= 1000.0 { 38.0 * s } else { (w - pw) * 0.5 };
        let py = (h - ph) * 0.5;
        self.push_rect(bg, px - 2.0, py - 2.0, pw + 4.0, ph + 4.0, [0.62, 0.54, 0.34, 0.85]);
        self.push_rect(bg, px, py, pw, ph, [0.05, 0.07, 0.09, 0.88]);

        // Title + Gold Rule
        self.push_text(fg, px + 24.0 * s, py + 16.0 * s, 3.9 * s, "OPENTRENCH", [0.96, 0.82, 0.40, 1.0]);
        self.push_rect(fg, px + 24.0 * s, py + 50.0 * s, pw - 48.0 * s, 3.0 * s, [0.85, 0.67, 0.25, 0.90]);
        self.push_text(fg, px + 24.0 * s, py + 58.0 * s, 1.35 * s, "CLASSIC 512X512X64 VOXEL WWII FPS", [0.76, 0.82, 0.88, 0.95]);

        // Primary DEPLOY Button
        self.push_button(
            bg, fg, buttons,
            px + 24.0 * s, py + 76.0 * s, pw - 48.0 * s, 42.0 * s,
            if world.config.player_team == PlayerTeamChoice::Spectator { "WATCH AI BATTLE" } else { "DEPLOY TO BATTLE" },
            2.05 * s, false, true, UiAction::Deploy,
        );

        let bw3 = (pw - 64.0 * s) / 3.0;

        // MAP + SEED Selector (clean < | 01/48 MAP NAME | > | REROLL stepper)
        let map_hdr = if world.custom_map_loaded {
            "MAP SELECTION  (CUSTOM FILE)".to_string()
        } else {
            format!("MAP SELECTION  (SEED {})", world.seed % 10000)
        };
        self.push_text(fg, px + 24.0 * s, py + 128.0 * s, 1.3 * s, &map_hdr, [0.78, 0.80, 0.72, 1.0]);
        self.push_button(bg, fg, buttons, px + 24.0 * s, py + 144.0 * s, 42.0 * s, 32.0 * s, "<", 1.7 * s, false, false, UiAction::StepMap(-1));
        self.push_rect(bg, px + 72.0 * s, py + 144.0 * s, pw - 266.0 * s, 32.0 * s, [0.11, 0.15, 0.18, 0.90]);
        let mn = world.map_selector_label();
        let box_w = pw - 266.0 * s;
        let mscale = (1.35 * s).min(((box_w - 12.0 * s).max(40.0)) / (mn.len().max(1) as f32 * 6.0));
        let mnw = mn.len() as f32 * 6.0 * mscale;
        self.push_text(fg, px + 72.0 * s + (box_w - mnw) * 0.5, py + 144.0 * s + (32.0 * s - 7.0 * mscale) * 0.5, mscale, &mn, [0.96, 0.90, 0.66, 1.0]);
        self.push_button(bg, fg, buttons, px + pw - 188.0 * s, py + 144.0 * s, 42.0 * s, 32.0 * s, ">", 1.7 * s, false, false, UiAction::StepMap(1));
        self.push_button(bg, fg, buttons, px + pw - 138.0 * s, py + 144.0 * s, 114.0 * s, 32.0 * s, "REROLL", 1.35 * s, false, false, UiAction::RerollSeed);

        // GAME MODE & SCORE LIMIT (4 compact buttons: CTF | SECTORS | KOTH | TO N)
        let bw4 = (pw - 72.0 * s) / 4.0;
        self.push_text(fg, px + 24.0 * s, py + 186.0 * s, 1.3 * s, "GAME MODE & SCORE", [0.78, 0.80, 0.72, 1.0]);
        self.push_button(bg, fg, buttons, px + 24.0 * s, py + 202.0 * s, bw4, 32.0 * s, "CTF", 1.25 * s, world.mode == GameMode::IntelCtf, false, UiAction::SelectMode(GameMode::IntelCtf));
        self.push_button(bg, fg, buttons, px + 24.0 * s + (bw4 + 8.0 * s), py + 202.0 * s, bw4, 32.0 * s, "SECTORS", 1.15 * s, world.mode == GameMode::FrontlineSectors, false, UiAction::SelectMode(GameMode::FrontlineSectors));
        self.push_button(bg, fg, buttons, px + 24.0 * s + (bw4 + 8.0 * s) * 2.0, py + 202.0 * s, bw4, 32.0 * s, "KOTH", 1.25 * s, world.mode == GameMode::KingOfTheHill, false, UiAction::SelectMode(GameMode::KingOfTheHill));
        self.push_button(bg, fg, buttons, px + 24.0 * s + (bw4 + 8.0 * s) * 3.0, py + 202.0 * s, bw4, 32.0 * s, &format!("TO {}", world.config.score_limit), 1.2 * s, false, false, UiAction::CycleScoreLimit);

        // TEAM, SKY, WEATHER & SANDBOX BLOCKS (4 compact buttons!)
        self.push_text(fg, px + 24.0 * s, py + 244.0 * s, 1.3 * s, "TEAM, SKY, WEATHER & SANDBOX", [0.78, 0.80, 0.72, 1.0]);
        self.push_button(bg, fg, buttons, px + 24.0 * s, py + 260.0 * s, bw4, 32.0 * s, &format!("TEAM:{}", world.config.player_team.name()), 1.15 * s, false, false, UiAction::CycleTeam);
        self.push_button(bg, fg, buttons, px + 24.0 * s + (bw4 + 8.0 * s), py + 260.0 * s, bw4, 32.0 * s, &format!("SKY:{}", world.config.time_of_day.name()), 1.15 * s, false, false, UiAction::CycleTimeOfDay);
        self.push_button(bg, fg, buttons, px + 24.0 * s + (bw4 + 8.0 * s) * 2.0, py + 260.0 * s, bw4, 32.0 * s, &format!("WX:{}", world.config.weather.name()), 1.15 * s, world.config.weather != WeatherKind::Clear, false, UiAction::CycleWeather);
        self.push_button(bg, fg, buttons, px + 24.0 * s + (bw4 + 8.0 * s) * 3.0, py + 260.0 * s, bw4, 32.0 * s, if world.config.unlimited_blocks { "INF:ON" } else { "INF:OFF" }, 1.2 * s, world.config.unlimited_blocks, false, UiAction::ToggleUnlimitedBlocks);

        // CLASS Selector (5 compact buttons: RIFLE | SMG | SHOTGUN | SNIPER | LMG) + Live Stat Bars
        let bw5 = (pw - 48.0 * s - 32.0 * s) / 5.0;
        self.push_text(fg, px + 24.0 * s, py + 302.0 * s, 1.3 * s, "LOADOUT CLASS", [0.78, 0.80, 0.72, 1.0]);
        for (i, (wk, lbl)) in [
            (WeaponKind::Rifle, "RIFLE"),
            (WeaponKind::Smg, "SMG"),
            (WeaponKind::Shotgun, "SHOTGUN"),
            (WeaponKind::Sniper, "SNIPER"),
            (WeaponKind::Lmg, "LMG"),
        ].iter().enumerate() {
            self.push_button(
                bg, fg, buttons,
                px + 24.0 * s + i as f32 * (bw5 + 8.0 * s), py + 318.0 * s, bw5, 32.0 * s,
                lbl, 1.05 * s, world.pending_weapon == *wk, false, UiAction::SelectWeapon(*wk),
            );
        }
        let st = world.pending_weapon.stats();
        let dmg_f = (st.damage_torso * st.pellets as f32 / 140.0).clamp(0.1, 1.0);
        let rof_f = ((1.0 / st.fire_interval) / 10.0).clamp(0.1, 1.0);
        let mag_f = (st.mag_size as f32 / 40.0).clamp(0.1, 1.0);
        self.push_stat_bar(fg, px + 24.0 * s, py + 358.0 * s, pw - 48.0 * s, s, "DMG", dmg_f, [0.92, 0.42, 0.28, 1.0]);
        self.push_stat_bar(fg, px + 24.0 * s, py + 372.0 * s, pw - 48.0 * s, s, "ROF", rof_f, [0.94, 0.78, 0.28, 1.0]);
        self.push_stat_bar(fg, px + 24.0 * s, py + 386.0 * s, pw - 48.0 * s, s, "MAG", mag_f, [0.38, 0.78, 0.96, 1.0]);

        // BOT COUNT STEPPER (- | N BOTS | +)
        let bc = world.config.bot_count;
        let bot_lbl = if bc == 0 {
            "0 BOTS (SOLO)".to_string()
        } else if world.config.player_team == PlayerTeamChoice::Spectator {
            format!("{} BOTS ({}V{})", bc, bc / 2, bc - bc / 2)
        } else {
            format!("{} BOTS ({}V{})", bc, 1 + bc / 2, bc - bc / 2)
        };
        self.push_text(fg, px + 24.0 * s, py + 408.0 * s, 1.3 * s, "BOT COUNT", [0.78, 0.80, 0.72, 1.0]);
        self.push_button(bg, fg, buttons, px + 24.0 * s, py + 424.0 * s, 48.0 * s, 32.0 * s, "-", 1.9 * s, false, false, UiAction::StepBotCount(-1));
        self.push_rect(bg, px + 78.0 * s, py + 424.0 * s, pw - 156.0 * s, 32.0 * s, [0.11, 0.15, 0.18, 0.90]);
        let blw = bot_lbl.len() as f32 * 6.0 * 1.45 * s;
        self.push_text(fg, px + 78.0 * s + (pw - 156.0 * s - blw) * 0.5, py + 435.0 * s, 1.45 * s, &bot_lbl, [0.96, 0.90, 0.66, 1.0]);
        self.push_button(bg, fg, buttons, px + pw - 72.0 * s, py + 424.0 * s, 48.0 * s, 32.0 * s, "+", 1.9 * s, false, false, UiAction::StepBotCount(1));

        // AI DIFFICULTY Selector
        self.push_text(fg, px + 24.0 * s, py + 466.0 * s, 1.3 * s, "AI SKILL", [0.78, 0.80, 0.72, 1.0]);
        for (i, d) in [AiDifficulty::Recruit, AiDifficulty::Veteran, AiDifficulty::Elite].iter().enumerate() {
            self.push_button(
                bg, fg, buttons,
                px + 24.0 * s + i as f32 * (bw3 + 8.0 * s), py + 482.0 * s, bw3, 32.0 * s,
                d.name(), 1.4 * s, world.difficulty == *d, false, UiAction::SelectDifficulty(*d),
            );
        }

        // AI BUILDING Selector
        self.push_text(fg, px + 24.0 * s, py + 524.0 * s, 1.3 * s, "AI BUILDING", [0.78, 0.80, 0.72, 1.0]);
        for (i, b) in [AiBuildIntensity::Off, AiBuildIntensity::Normal, AiBuildIntensity::Heavy].iter().enumerate() {
            self.push_button(
                bg, fg, buttons,
                px + 24.0 * s + i as f32 * (bw3 + 8.0 * s), py + 540.0 * s, bw3, 32.0 * s,
                b.name(), 1.4 * s, world.config.ai_building == *b, false, UiAction::SelectBuildIntensity(*b),
            );
        }

        // AI FEATURE TOGGLES (TRENCH | FAIR AIM | NADE | FLANK)
        self.push_text(fg, px + 24.0 * s, py + 580.0 * s, 1.3 * s, "AI FEATURES", [0.78, 0.80, 0.72, 1.0]);
        let trench_eff = world.config.ai_trenches && world.config.ai_building != AiBuildIntensity::Off;
        self.push_button(bg, fg, buttons, px + 24.0 * s, py + 596.0 * s, bw4, 32.0 * s, if trench_eff { "TRENCH:ON" } else { "TRENCH:OFF" }, 1.12 * s, trench_eff, false, UiAction::ToggleAiTrenches);
        self.push_button(bg, fg, buttons, px + 24.0 * s + (bw4 + 8.0 * s), py + 596.0 * s, bw4, 32.0 * s, if world.config.ai_human_aim { "FAIR:ON" } else { "FAIR:OFF" }, 1.12 * s, world.config.ai_human_aim, false, UiAction::ToggleAiHumanAim);
        self.push_button(bg, fg, buttons, px + 24.0 * s + (bw4 + 8.0 * s) * 2.0, py + 596.0 * s, bw4, 32.0 * s, if world.config.ai_grenades { "NADE:ON" } else { "NADE:OFF" }, 1.12 * s, world.config.ai_grenades, false, UiAction::ToggleAiGrenades);
        self.push_button(bg, fg, buttons, px + 24.0 * s + (bw4 + 8.0 * s) * 3.0, py + 596.0 * s, bw4, 32.0 * s, if world.config.ai_flanking { "FLANK:ON" } else { "FLANK:OFF" }, 1.12 * s, world.config.ai_flanking, false, UiAction::ToggleAiFlanking);

        // Bottom Row: SFX Volume | Quit (full width SFX on WASM)
        let vol_pct = (world.sfx_volume * 100.0).round() as i32;
        let vol_lbl = if vol_pct <= 0 { "SFX: MUTED".to_string() } else { format!("SFX: {}%", vol_pct) };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let bw2 = (pw - 56.0 * s) / 2.0;
            self.push_button(bg, fg, buttons, px + 24.0 * s, py + 642.0 * s, bw2, 34.0 * s, &vol_lbl, 1.5 * s, false, false, UiAction::CycleVolume);
            self.push_button(bg, fg, buttons, px + 32.0 * s + bw2, py + 642.0 * s, bw2, 34.0 * s, "QUIT", 1.5 * s, false, false, UiAction::Quit);
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.push_button(bg, fg, buttons, px + 24.0 * s, py + 642.0 * s, pw - 48.0 * s, 34.0 * s, &vol_lbl, 1.5 * s, false, false, UiAction::CycleVolume);
        }

        // Right Field-Manual Controls Card (only if wide enough in physical pixels!)
        if w >= 1000.0 {
            let rw = 374.0 * s;
            let rh = 318.0 * s;
            let rx = w - 418.0 * s;
            let ry = h - (rh + 46.0 * s);
            self.push_rect(bg, rx - 2.0, ry - 2.0, rw + 4.0, rh + 4.0, [0.42, 0.50, 0.56, 0.75]);
            self.push_rect(bg, rx, ry, rw, rh, [0.05, 0.07, 0.09, 0.80]);
            self.push_text(fg, rx + 20.0 * s, ry + 18.0 * s, 1.85 * s, "FIELD MANUAL", [0.94, 0.80, 0.36, 1.0]);
            let lines = [
                "WASD / SHIFT   MOVE & SPRINT",
                "SPACE / C      JUMP & CROUCH",
                "1 SPADE        LMB DIG | RMB 3-HIGH",
                "2 BLOCK/B      PLACE,DRAG & BARRICADE",
                "3 WEAPON       RMB ADS | R RELOAD",
                "4 GRENADE      LMB FRAG | RMB SMOKE",
                "5 TNT / G      PLANT & DETONATE",
                "6 ART / H      BARRAGE & SUPPLY",
                "X/V/Z/M/TAB    QSW,ORD,PNG,MAP,SCR",
                "ESC            LOADOUT & PAUSE",
            ];
            for (i, line) in lines.iter().enumerate() {
                self.push_text(fg, rx + 20.0 * s, ry + (54.0 + i as f32 * 24.0) * s, 1.45 * s, line, [0.88, 0.90, 0.88, 0.96]);
            }
            self.push_text(fg, rx + 20.0 * s, ry + 292.0 * s, 1.3 * s, "CHANGE CLASS AT TENT OR PAUSE MENU", [0.64, 0.82, 0.96, 0.95]);
        }
    }

    fn build_pause_menu(
        &self,
        bg: &mut Vec<UiVertex>,
        fg: &mut Vec<UiVertex>,
        buttons: &mut Vec<UiButton>,
        world: &GameWorld,
    ) {
        let w = self.width as f32;
        let h = self.height as f32;
        let s = panel_fit_scale(w, h, 540.0, 640.0, 12.0);
        self.push_rect(bg, 0.0, 0.0, w, h, [0.03, 0.05, 0.06, 0.68]);

        let pw = 540.0 * s;
        let ph = 640.0 * s;
        let px = (w - pw) * 0.5;
        let py = (h - ph) * 0.5;
        self.push_rect(bg, px - 2.0, py - 2.0, pw + 4.0, ph + 4.0, [0.76, 0.64, 0.34, 0.92]);
        self.push_rect(bg, px, py, pw, ph, [0.06, 0.08, 0.10, 0.94]);

        self.push_text(fg, px + 26.0 * s, py + 18.0 * s, 2.3 * s, "PAUSED - TACTICAL MENU", [0.96, 0.84, 0.40, 1.0]);
        self.push_rect(fg, px + 26.0 * s, py + 46.0 * s, pw - 52.0 * s, 2.0 * s, [0.80, 0.66, 0.28, 0.8]);

        self.push_button(bg, fg, buttons, px + 26.0 * s, py + 58.0 * s, pw - 52.0 * s, 40.0 * s, "RESUME BATTLE", 1.9 * s, false, true, UiAction::Resume);

        let bw3 = (pw - 68.0 * s) / 3.0;
        let at_tent = world.player_at_tent();
        let class_note = if at_tent {
            "AT COMMAND TENT: INSTANT SWAP"
        } else {
            "QUEUED FOR NEXT SPAWN OR REDEPLOY"
        };
        let bw5_cls = (pw - 52.0 * s - 32.0 * s) / 5.0;
        self.push_text(fg, px + 26.0 * s, py + 110.0 * s, 1.4 * s, class_note, if at_tent { [0.46, 0.92, 0.56, 1.0] } else { [0.96, 0.78, 0.38, 1.0] });
        for (i, (wk, lbl)) in [
            (WeaponKind::Rifle, "RIFLE"),
            (WeaponKind::Smg, "SMG"),
            (WeaponKind::Shotgun, "SHOTGUN"),
            (WeaponKind::Sniper, "SNIPER"),
            (WeaponKind::Lmg, "LMG"),
        ].iter().enumerate() {
            self.push_button(
                bg, fg, buttons,
                px + 26.0 * s + i as f32 * (bw5_cls + 8.0 * s), py + 128.0 * s, bw5_cls, 34.0 * s,
                lbl, 1.10 * s, world.pending_weapon == *wk, false, UiAction::SelectWeapon(*wk),
            );
        }

        self.push_button(bg, fg, buttons, px + 26.0 * s, py + 172.0 * s, pw - 52.0 * s, 34.0 * s, "REDEPLOY AT BASE WITH CLASS", 1.5 * s, false, false, UiAction::Redeploy);

        // Bot count stepper
        let bc = world.config.bot_count;
        let bot_lbl = if bc == 0 {
            "0 BOTS (SOLO)".to_string()
        } else {
            format!("{} BOTS ({}V{})", bc, 1 + bc / 2, bc - bc / 2)
        };
        self.push_text(fg, px + 26.0 * s, py + 220.0 * s, 1.4 * s, "BOT COUNT", [0.78, 0.80, 0.72, 1.0]);
        self.push_button(bg, fg, buttons, px + 26.0 * s, py + 238.0 * s, 48.0 * s, 34.0 * s, "-", 2.0 * s, false, false, UiAction::StepBotCount(-1));
        self.push_rect(bg, px + 80.0 * s, py + 238.0 * s, pw - 160.0 * s, 34.0 * s, [0.11, 0.15, 0.18, 0.90]);
        let blw = bot_lbl.len() as f32 * 6.0 * 1.5 * s;
        self.push_text(fg, px + 80.0 * s + (pw - 160.0 * s - blw) * 0.5, py + 250.0 * s, 1.5 * s, &bot_lbl, [0.96, 0.90, 0.66, 1.0]);
        self.push_button(bg, fg, buttons, px + pw - 74.0 * s, py + 238.0 * s, 48.0 * s, 34.0 * s, "+", 2.0 * s, false, false, UiAction::StepBotCount(1));

        self.push_text(fg, px + 26.0 * s, py + 284.0 * s, 1.4 * s, "AI SKILL", [0.78, 0.80, 0.72, 1.0]);
        for (i, d) in [AiDifficulty::Recruit, AiDifficulty::Veteran, AiDifficulty::Elite].iter().enumerate() {
            self.push_button(
                bg, fg, buttons,
                px + 26.0 * s + i as f32 * (bw3 + 8.0 * s), py + 302.0 * s, bw3, 34.0 * s,
                d.name(), 1.5 * s, world.difficulty == *d, false, UiAction::SelectDifficulty(*d),
            );
        }

        self.push_text(fg, px + 26.0 * s, py + 348.0 * s, 1.4 * s, "AI BUILDING", [0.78, 0.80, 0.72, 1.0]);
        for (i, b) in [AiBuildIntensity::Off, AiBuildIntensity::Normal, AiBuildIntensity::Heavy].iter().enumerate() {
            self.push_button(
                bg, fg, buttons,
                px + 26.0 * s + i as f32 * (bw3 + 8.0 * s), py + 366.0 * s, bw3, 34.0 * s,
                b.name(), 1.5 * s, world.config.ai_building == *b, false, UiAction::SelectBuildIntensity(*b),
            );
        }

        let bw4_m = (pw - 76.0 * s) / 4.0;
        self.push_text(fg, px + 26.0 * s, py + 410.0 * s, 1.4 * s, "AI FEATURES", [0.78, 0.80, 0.72, 1.0]);
        let trench_eff = world.config.ai_trenches && world.config.ai_building != AiBuildIntensity::Off;
        self.push_button(bg, fg, buttons, px + 26.0 * s, py + 428.0 * s, bw4_m, 32.0 * s, if trench_eff { "TRENCH:ON" } else { "TRENCH:OFF" }, 1.15 * s, trench_eff, false, UiAction::ToggleAiTrenches);
        self.push_button(bg, fg, buttons, px + 26.0 * s + (bw4_m + 8.0 * s), py + 428.0 * s, bw4_m, 32.0 * s, if world.config.ai_human_aim { "FAIR:ON" } else { "FAIR:OFF" }, 1.15 * s, world.config.ai_human_aim, false, UiAction::ToggleAiHumanAim);
        self.push_button(bg, fg, buttons, px + 26.0 * s + (bw4_m + 8.0 * s) * 2.0, py + 428.0 * s, bw4_m, 32.0 * s, if world.config.ai_grenades { "NADE:ON" } else { "NADE:OFF" }, 1.15 * s, world.config.ai_grenades, false, UiAction::ToggleAiGrenades);
        self.push_button(bg, fg, buttons, px + 26.0 * s + (bw4_m + 8.0 * s) * 3.0, py + 428.0 * s, bw4_m, 32.0 * s, if world.config.ai_flanking { "FLANK:ON" } else { "FLANK:OFF" }, 1.15 * s, world.config.ai_flanking, false, UiAction::ToggleAiFlanking);

        self.push_text(fg, px + 26.0 * s, py + 468.0 * s, 1.4 * s, "MODE & SWITCH MAP", [0.78, 0.80, 0.72, 1.0]);
        self.push_button(bg, fg, buttons, px + 26.0 * s, py + 486.0 * s, bw4_m, 34.0 * s, "CTF", 1.3 * s, world.mode == GameMode::IntelCtf, false, UiAction::SelectMode(GameMode::IntelCtf));
        self.push_button(bg, fg, buttons, px + 26.0 * s + (bw4_m + 8.0 * s), py + 486.0 * s, bw4_m, 34.0 * s, "SECTORS", 1.2 * s, world.mode == GameMode::FrontlineSectors, false, UiAction::SelectMode(GameMode::FrontlineSectors));
        self.push_button(bg, fg, buttons, px + 26.0 * s + (bw4_m + 8.0 * s) * 2.0, py + 486.0 * s, bw4_m, 34.0 * s, "KOTH", 1.3 * s, world.mode == GameMode::KingOfTheHill, false, UiAction::SelectMode(GameMode::KingOfTheHill));
        self.push_button(bg, fg, buttons, px + 26.0 * s + (bw4_m + 8.0 * s) * 3.0, py + 486.0 * s, bw4_m, 34.0 * s, &format!("TO {}", world.config.score_limit), 1.25 * s, false, false, UiAction::CycleScoreLimit);

        self.push_button(bg, fg, buttons, px + 26.0 * s, py + 530.0 * s, 44.0 * s, 34.0 * s, "<", 1.8 * s, false, false, UiAction::StepMap(-1));
        self.push_rect(bg, px + 76.0 * s, py + 530.0 * s, pw - 152.0 * s, 34.0 * s, [0.11, 0.15, 0.18, 0.90]);
        let mn = world.map_selector_label();
        let box_w = pw - 152.0 * s;
        let mscale = (1.42 * s).min(((box_w - 12.0 * s).max(40.0)) / (mn.len().max(1) as f32 * 6.0));
        let mnw = mn.len() as f32 * 6.0 * mscale;
        self.push_text(fg, px + 76.0 * s + (box_w - mnw) * 0.5, py + 530.0 * s + (34.0 * s - 7.0 * mscale) * 0.5, mscale, &mn, [0.96, 0.90, 0.66, 1.0]);
        self.push_button(bg, fg, buttons, px + pw - 70.0 * s, py + 530.0 * s, 44.0 * s, 34.0 * s, ">", 1.8 * s, false, false, UiAction::StepMap(1));

        let vol_pct = (world.sfx_volume * 100.0).round() as i32;
        let vol_lbl = if vol_pct <= 0 { "SFX: MUTED".to_string() } else { format!("SFX: {}%", vol_pct) };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let bw4 = (pw - 76.0 * s) / 4.0;
            self.push_button(bg, fg, buttons, px + 26.0 * s, py + 580.0 * s, bw4, 36.0 * s, "SAVE VXL", 1.25 * s, false, false, UiAction::SaveVxl);
            self.push_button(bg, fg, buttons, px + 26.0 * s + (bw4 + 8.0 * s), py + 580.0 * s, bw4, 36.0 * s, "LOAD VXL", 1.25 * s, false, false, UiAction::LoadVxl);
            self.push_button(bg, fg, buttons, px + 26.0 * s + (bw4 + 8.0 * s) * 2.0, py + 580.0 * s, bw4, 36.0 * s, &vol_lbl, 1.25 * s, false, false, UiAction::CycleVolume);
            self.push_button(bg, fg, buttons, px + 26.0 * s + (bw4 + 8.0 * s) * 3.0, py + 580.0 * s, bw4, 36.0 * s, "MENU", 1.35 * s, false, false, UiAction::ReturnMainMenu);
        }
        #[cfg(target_arch = "wasm32")]
        {
            let bw2 = (pw - 60.0 * s) / 2.0;
            self.push_button(bg, fg, buttons, px + 26.0 * s, py + 580.0 * s, bw2, 36.0 * s, &vol_lbl, 1.55 * s, false, false, UiAction::CycleVolume);
            self.push_button(bg, fg, buttons, px + 34.0 * s + bw2, py + 580.0 * s, bw2, 36.0 * s, "MAIN MENU", 1.55 * s, false, false, UiAction::ReturnMainMenu);
        }
        // Show Save/Load/Class toasts right on the Pause Menu too!
        if world.toast_timer > 0.0 && !world.toast_text.is_empty() {
            let tw = world.toast_text.len() as f32 * 9.0 * s;
            let ty = (py - 34.0 * s).max(6.0);
            self.push_rect(bg, w * 0.5 - tw * 0.5 - 10.0 * s, ty, tw + 20.0 * s, 24.0 * s, [0.06, 0.08, 0.09, 0.90]);
            self.push_text(fg, w * 0.5 - tw * 0.5, ty + 6.0 * s, 1.5 * s, &world.toast_text, [0.98, 0.86, 0.42, 1.0]);
        }
    }

    fn build_victory_screen(
        &self,
        bg: &mut Vec<UiVertex>,
        fg: &mut Vec<UiVertex>,
        buttons: &mut Vec<UiButton>,
        world: &GameWorld,
    ) {
        let w = self.width as f32;
        let h = self.height as f32;
        let s = panel_fit_scale(w, h, 600.0, 462.0, 12.0);
        self.push_rect(bg, 0.0, 0.0, w, h, [0.03, 0.04, 0.06, 0.78]);

        let pw = 600.0 * s;
        let ph = 462.0 * s;
        let px = (w - pw) * 0.5;
        let py = (h - ph) * 0.5;
        let win_team = world.winner.unwrap_or(Team::Blue);
        let accent = if win_team == Team::Blue { [0.36, 0.74, 1.0, 1.0] } else { [0.38, 0.92, 0.46, 1.0] };
        self.push_rect(bg, px - 3.0, py - 3.0, pw + 6.0, ph + 6.0, accent);
        self.push_rect(bg, px, py, pw, ph, [0.05, 0.07, 0.09, 0.95]);

        let title = format!("{} TEAM VICTORY!", win_team.name());
        let tw = title.len() as f32 * 6.0 * 3.0 * s;
        self.push_text(fg, px + (pw - tw) * 0.5, py + 22.0 * s, 3.0 * s, &title, accent);
        let sub = format!("{}  |  {}", world.display_map_name().to_uppercase(), world.mode.name());
        let sub_s = (1.38 * s).min(((pw - 48.0 * s).max(60.0)) / (sub.len().max(1) as f32 * 6.0));
        let sub_w = sub.len() as f32 * 6.0 * sub_s;
        self.push_text(fg, px + (pw - sub_w) * 0.5, py + 58.0 * s, sub_s, &sub, [0.76, 0.84, 0.90, 0.96]);
        let secs_total = world.match_time.max(0.0) as u32;
        let sc = format!(
            "FINAL SCORE: BLUE {} - GREEN {}  |  TIME {:02}:{:02}",
            world.blue_score, world.green_score, secs_total / 60, secs_total % 60
        );
        let sc_s = (1.58 * s).min(((pw - 48.0 * s).max(60.0)) / (sc.len().max(1) as f32 * 6.0));
        let scw = sc.len() as f32 * 6.0 * sc_s;
        self.push_text(fg, px + (pw - scw) * 0.5, py + 82.0 * s, sc_s, &sc, [0.95, 0.92, 0.78, 1.0]);

        let eligible: Vec<_> = world.entities.iter()
            .filter(|e| !(e.is_player && world.config.player_team == PlayerTeamChoice::Spectator))
            .collect();
        let trunc = |name: &str, max_ch: usize| -> String {
            name.chars().take(max_ch).collect()
        };
        let mut ranked = eligible.clone();
        ranked.sort_by_key(|e| std::cmp::Reverse((e.caps * 100 + e.kills * 10 + e.assists * 5, e.blocks_built)));

        self.push_rect(bg, px + 32.0 * s, py + 114.0 * s, pw - 64.0 * s, 108.0 * s, [0.10, 0.13, 0.16, 0.88]);
        if ranked.is_empty() {
            self.push_text(fg, px + 48.0 * s, py + 158.0 * s, 1.55 * s, "NO ELIGIBLE PARTICIPANTS", [0.76, 0.82, 0.86, 0.95]);
        } else {
            let mvp = ranked[0];
            let streak_opt = eligible.iter().copied().filter(|e| e.best_streak > 0).max_by_key(|e| (e.best_streak, e.kills));
            let arch_opt = eligible.iter().copied().filter(|e| e.blocks_built > 0).max_by_key(|e| (e.blocks_built, e.kills));
            let hs_part = if mvp.headshots > 0 { format!(" / {}HS", mvp.headshots) } else { String::new() };
            let mvp_lbl = format!("MATCH MVP:   {} ({}K / {}A / {}C{})", trunc(&mvp.name, 11), mvp.kills, mvp.assists, mvp.caps, hs_part);
            let mvp_scale = (1.50 * s).min(((pw - 96.0 * s).max(80.0)) / (mvp_lbl.chars().count().max(1) as f32 * 6.0));
            self.push_text(fg, px + 48.0 * s, py + 128.0 * s, mvp_scale, &mvp_lbl, [0.98, 0.84, 0.36, 1.0]);
            let streak_lbl = match streak_opt {
                Some(sc_e) => format!("TOP STREAK:  {} ({} STREAK)", trunc(&sc_e.name, 11), sc_e.best_streak),
                None => "TOP STREAK:  NONE".to_string(),
            };
            self.push_text(fg, px + 48.0 * s, py + 158.0 * s, 1.50 * s, &streak_lbl, [1.0, 0.62, 0.34, 1.0]);
            let arch_lbl = match arch_opt {
                Some(ae) => format!("ARCHITECT:   {} ({} BLOCKS)", trunc(&ae.name, 11), ae.blocks_built),
                None => "ARCHITECT:   NONE".to_string(),
            };
            self.push_text(fg, px + 48.0 * s, py + 188.0 * s, 1.50 * s, &arch_lbl, [0.68, 0.88, 1.0, 1.0]);
        }

        // Top 3 Match Leaderboard (matched header/row scale for crisp column alignment!)
        self.push_rect(bg, px + 32.0 * s, py + 234.0 * s, pw - 64.0 * s, 122.0 * s, [0.08, 0.10, 0.13, 0.90]);
        self.push_text(fg, px + 48.0 * s, py + 244.0 * s, 1.40 * s, "RNK TEAM NAME         K/ A/ D  CAP BLD", [0.76, 0.82, 0.86, 0.95]);
        self.push_rect(fg, px + 48.0 * s, py + 260.0 * s, pw - 96.0 * s, 1.5 * s, [0.46, 0.52, 0.56, 0.72]);
        for (ri, e) in ranked.iter().take(3).enumerate() {
            let tag = if e.team == Team::Blue { "B" } else { "G" };
            let tc = if e.team == Team::Blue { [0.56, 0.82, 1.0, 1.0] } else { [0.54, 0.94, 0.60, 1.0] };
            let row = format!("#{}  [{}]  {:<11} {:>2}/{:>2}/{:>2} {:>2} {:>3}", ri + 1, tag, trunc(&e.name, 11), e.kills, e.assists, e.deaths, e.caps, e.blocks_built);
            self.push_text(fg, px + 48.0 * s, py + (272.0 + ri as f32 * 26.0) * s, 1.40 * s, &row, tc);
        }

        let bw2 = (pw - 76.0 * s) * 0.5;
        self.push_button(bg, fg, buttons, px + 32.0 * s, py + 378.0 * s, bw2, 50.0 * s, "PLAY AGAIN", 1.9 * s, false, true, UiAction::PlayAgain);
        self.push_button(bg, fg, buttons, px + 44.0 * s + bw2, py + 378.0 * s, bw2, 50.0 * s, "MAIN MENU", 1.9 * s, false, false, UiAction::ReturnMainMenu);
    }

    fn build_scoreboard(&self, bg: &mut Vec<UiVertex>, fg: &mut Vec<UiVertex>, world: &GameWorld) {
        let w = self.width as f32;
        let h = self.height as f32;
        let s = panel_fit_scale(w, h, 860.0, 488.0, 14.0);
        self.push_rect(bg, 0.0, 0.0, w, h, [0.02, 0.03, 0.05, 0.68]);

        let pw = 860.0 * s;
        let ph = 488.0 * s;
        let px = (w - pw) * 0.5;
        let py = (h - ph) * 0.5;
        self.push_rect(bg, px - 2.0, py - 2.0, pw + 4.0, ph + 4.0, [0.78, 0.68, 0.36, 0.90]);
        self.push_rect(bg, px, py, pw, ph, [0.05, 0.07, 0.09, 0.92]);

        let secs_total = world.match_time.max(0.0) as u32;
        let hdr = format!(
            "SCOREBOARD  |  {}  |  BLUE {} - {} GREEN  |  {:02}:{:02}",
            world.display_map_name(), world.blue_score, world.green_score, secs_total / 60, secs_total % 60
        );
        let hdr_s = (1.55 * s).min(((pw - 32.0 * s).max(60.0)) / (hdr.len().max(1) as f32 * 6.0));
        let hw = hdr.len() as f32 * 6.0 * hdr_s;
        self.push_text(fg, px + (pw - hw) * 0.5, py + 18.0 * s, hdr_s, &hdr, [0.96, 0.84, 0.40, 1.0]);

        let col_w = (pw - 52.0 * s) * 0.5;
        let row_s = (1.45 * s).min(((col_w - 12.0 * s).max(40.0)) / (28.0 * 6.0));
        for (ti, team) in [Team::Blue, Team::Green].iter().enumerate() {
            let cx = px + 18.0 * s + ti as f32 * (col_w + 16.0 * s);
            let tc = if *team == Team::Blue { [0.38, 0.74, 1.0, 1.0] } else { [0.40, 0.90, 0.48, 1.0] };
            self.push_text(fg, cx + 6.0 * s, py + 56.0 * s, row_s, &format!("{:<11} {:>2} {:>2} {:>2} {:>3} {:>3}", team.name(), "K", "A", "D", "CAP", "BLD"), tc);
            self.push_rect(fg, cx, py + 74.0 * s, col_w, 2.0 * s, tc);
            let mut list: Vec<_> = world.entities.iter().filter(|e| e.team == *team && !(e.is_player && world.config.player_team == PlayerTeamChoice::Spectator)).collect();
            list.sort_by_key(|e| std::cmp::Reverse((e.caps * 100 + e.kills * 10 + e.assists * 5, e.blocks_built)));
            let mut shown: Vec<_> = list.iter().copied().take(14).collect();
            if let Some(pl) = list.iter().copied().find(|e| e.is_player) {
                if !shown.iter().any(|e| e.is_player) {
                    shown.pop();
                    shown.push(pl);
                }
            }
            for (ri, e) in shown.iter().enumerate() {
                let ry = py + (84.0 + ri as f32 * 24.0) * s;
                if e.is_player {
                    self.push_rect(bg, cx, ry - 3.0 * s, col_w, 20.0 * s, [0.32, 0.28, 0.12, 0.72]);
                }
                let sname: String = e.name.chars().take(11).collect();
                let line = format!("{:<11} {:>2} {:>2} {:>2} {:>3} {:>3}", sname, e.kills, e.assists, e.deaths, e.caps, e.blocks_built);
                let lc = if e.is_player { [1.0, 0.92, 0.42, 1.0] } else { [0.90, 0.92, 0.90, 0.96] };
                self.push_text(fg, cx + 6.0 * s, ry, row_s, &line, lc);
            }
            // Per-team column-aligned totals across ALL eligible roster members (accurate even with 63 bots!)
            let (tk, ta, td, tcap, tbld) = list.iter().fold((0u32, 0u32, 0u32, 0u32, 0u32), |acc, e| {
                (acc.0 + e.kills, acc.1 + e.assists, acc.2 + e.deaths, acc.3 + e.caps, acc.4 + e.blocks_built)
            });
            self.push_rect(bg, cx, py + 424.0 * s, col_w, 1.5 * s, [0.42, 0.48, 0.52, 0.65]);
            let tot_line = format!("{:<11} {:>2} {:>2} {:>2} {:>3} {:>3}", "TOTAL", tk, ta, td, tcap, tbld);
            let tot_s = row_s.min(((col_w - 12.0 * s).max(40.0)) / (tot_line.chars().count().max(1) as f32 * 6.0));
            self.push_text(fg, cx + 6.0 * s, py + 432.0 * s, tot_s, &tot_line, tc);
        }
        let blue_hs: u32 = world.entities.iter().filter(|e| e.team == Team::Blue && !(e.is_player && world.config.player_team == PlayerTeamChoice::Spectator)).map(|e| e.headshots).sum();
        let green_hs: u32 = world.entities.iter().filter(|e| e.team == Team::Green && !(e.is_player && world.config.player_team == PlayerTeamChoice::Spectator)).map(|e| e.headshots).sum();
        let mode_str = world.mode.name().to_uppercase();
        let foot = if world.config.player_team == PlayerTeamChoice::Spectator {
            format!("MODE: {mode_str}  |  HEADSHOTS: B {blue_hs} - G {green_hs}  |  SPECTATING")
        } else {
            format!("MODE: {mode_str}  |  HEADSHOTS: B {blue_hs} - G {green_hs}  |  YOU: {}HS", world.entities[0].headshots)
        };
        let foot_s = (1.35 * s).min(((pw - 32.0 * s).max(60.0)) / (foot.chars().count().max(1) as f32 * 6.0));
        let foot_w = foot.chars().count().max(1) as f32 * 6.0 * foot_s;
        self.push_text(fg, px + (pw - foot_w) * 0.5, py + 460.0 * s, foot_s, &foot, [0.92, 0.90, 0.78, 0.95]);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_stat_bar(&self, fg: &mut Vec<UiVertex>, x: f32, y: f32, w: f32, s: f32, label: &str, frac: f32, col: [f32; 4]) {
        self.push_text(fg, x, y + 2.0 * s, 1.4 * s, label, [0.80, 0.84, 0.86, 1.0]);
        let bx = x + 52.0 * s;
        let bw = w - 52.0 * s;
        self.push_rect(fg, bx, y + 2.0 * s, bw, 11.0 * s, [0.16, 0.20, 0.23, 0.90]);
        self.push_rect(fg, bx, y + 2.0 * s, bw * frac.clamp(0.0, 1.0), 11.0 * s, col);
    }

    fn project_to_screen(&self, vp: Mat4, world_pos: Vec3) -> Option<(f32, f32)> {
        let clip = vp * world_pos.extend(1.0);
        if clip.w <= 0.1 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.x < -0.88 || ndc.x > 0.88 || ndc.y < -0.90 || ndc.y > 0.90 {
            return None;
        }
        let sx = (ndc.x * 0.5 + 0.5) * self.width as f32;
        let sy = (0.5 - ndc.y * 0.5) * self.height as f32;
        Some((sx, sy))
    }

    fn build_hud(
        &self,
        bg: &mut Vec<UiVertex>,
        col: &mut Vec<UiVertex>,
        tex: &mut Vec<UiVertex>,
        world: &GameWorld,
        vp: Mat4,
        cam_pos: Vec3,
        cam_yaw: f32,
    ) {
        let w = self.width as f32;
        let h = self.height as f32;
        let p = world.player();
        let is_spec = world.config.player_team == PlayerTeamChoice::Spectator;

        // Camera-Inside-Smoke soft screen haze (compensates for backface-culled smoke boxes!)
        let mut smoke_veil = 0.0f32;
        for c in &world.smoke_clouds {
            let sc = c.effective_scale();
            if sc < 0.08 {
                continue;
            }
            let r = c.radius * sc;
            let dist = cam_pos.distance(c.pos + Vec3::Y * (1.5 * sc));
            if dist < r {
                let frac = (1.0 - dist / r.max(0.01)).clamp(0.0, 1.0);
                smoke_veil = smoke_veil.max(frac.sqrt() * 0.88 * sc);
            }
        }
        if smoke_veil > 0.02 {
            self.push_rect(bg, 0.0, 0.0, w, h, [0.76, 0.78, 0.80, smoke_veil.clamp(0.0, 0.88)]);
        }

        // WWII Optical Scope Overlay (opaque smooth circular aperture + fine mil-dot crosshair!)
        let sniper_scoped = world.player_sniper_scoped();
        if sniper_scoped {
            let cx = w * 0.5;
            let cy = h * 0.5;
            let r = (h * 0.40).min(w * 0.33);
            let dark = [0.02, 0.02, 0.03, 1.0];
            // Outer opaque black vignette bars framing the centered circular viewport
            self.push_rect(bg, 0.0, 0.0, w, (cy - r).max(0.0), dark);
            self.push_rect(bg, 0.0, cy + r, w, (h - (cy + r)).max(0.0), dark);
            self.push_rect(bg, 0.0, cy - r, (cx - r).max(0.0), r * 2.0, dark);
            self.push_rect(bg, cx + r, cy - r, (w - (cx + r)).max(0.0), r * 2.0, dark);
            // Smooth 14-step circular quadrant mask (x_edge = sqrt(r^2 - dy^2))
            let steps = 14;
            let band_h = r / steps as f32 + 0.6;
            for i in 0..steps {
                let dy_top = (i as f32 + 0.5) * (r / steps as f32);
                let x_edge = (r * r - dy_top * dy_top).max(0.0).sqrt();
                let corner_w = (r - x_edge).max(0.0);
                if corner_w > 0.5 {
                    let y0_t = cy - dy_top - band_h * 0.5;
                    let y0_b = cy + dy_top - band_h * 0.5;
                    self.push_rect(bg, cx - r, y0_t, corner_w, band_h, dark);
                    self.push_rect(bg, cx + r - corner_w, y0_t, corner_w, band_h, dark);
                    self.push_rect(bg, cx - r, y0_b, corner_w, band_h, dark);
                    self.push_rect(bg, cx + r - corner_w, y0_b, corner_w, band_h, dark);
                }
            }
            // Crisp fine optical crosshair + outer German-style thick posts + 3 rangefinder ticks
            let ink = [0.04, 0.04, 0.05, 0.96];
            self.push_rect(col, cx - r, cy - 0.5, r * 2.0, 1.0, ink);
            self.push_rect(col, cx - 0.5, cy - r, 1.0, r * 2.0, ink);
            self.push_rect(col, cx - r, cy - 2.0, r * 0.55, 4.0, ink);
            self.push_rect(col, cx + r * 0.45, cy - 2.0, r * 0.55, 4.0, ink);
            self.push_rect(col, cx - 2.0, cy + r * 0.45, 4.0, r * 0.55, ink);
            for t in 1..=3 {
                let ty = cy + (t as f32) * (r * 0.13);
                let tw = 8.0 - t as f32;
                self.push_rect(col, cx - tw, ty - 0.5, tw * 2.0, 1.0, ink);
            }
        }

        // Red damage edge vignette + pulsing low-HP heartbeat vignette (visible throughout 1..=30 HP!)
        let low_a = if p.alive && !is_spec && p.hp > 0.0 && p.hp <= 30.0 {
            let sev = (1.0 - p.hp / 30.0).clamp(0.0, 1.0);
            let pulse = 0.55 + 0.45 * ((world.time * 5.2).sin() * 0.5 + 0.5);
            (0.08 + sev * 0.22) * pulse
        } else {
            0.0
        };
        let vig_a = (world.damage_flash * 0.34).max(low_a);
        if vig_a > 0.01 {
            self.push_rect(bg, 0.0, 0.0, w, 28.0, [0.88, 0.08, 0.05, vig_a]);
            self.push_rect(bg, 0.0, h - 28.0, w, 28.0, [0.88, 0.08, 0.05, vig_a]);
            self.push_rect(bg, 0.0, 0.0, 28.0, h, [0.88, 0.08, 0.05, vig_a]);
            self.push_rect(bg, w - 28.0, 0.0, 28.0, h, [0.88, 0.08, 0.05, vig_a]);
        }

        // Live Scoreboard Overlay [TAB]
        if world.scoreboard_open {
            self.build_scoreboard(bg, col, world);
            return;
        }

        // Full Tactical Map Overlay [M]
        if world.map_overlay_open {
            self.push_rect(bg, 0.0, 0.0, w, h, [0.04, 0.05, 0.04, 0.72]);
            let ms = (h - 100.0).min(560.0);
            let mx = (w - ms) * 0.5;
            let my = (h - ms) * 0.5;
            self.push_rect(bg, mx - 4.0, my - 4.0, ms + 8.0, ms + 8.0, [0.76, 0.72, 0.54, 0.92]);
            self.push_tex_rect(tex, mx, my, ms, ms, 0.0, 0.0, 1.0, 1.0, [1.0, 1.0, 1.0, 1.0]);
            let cols = ["A", "B", "C", "D", "E", "F", "G", "H"];
            for i in 0..=8 {
                let off = i as f32 / 8.0 * ms;
                self.push_rect(col, mx + off, my, 1.0, ms, [1.0, 1.0, 1.0, 0.24]);
                self.push_rect(col, mx, my + off, ms, 1.0, [1.0, 1.0, 1.0, 0.24]);
                if i < 8 {
                    let cell = ms / 8.0;
                    self.push_text(col, mx + off + cell * 0.45, my + 6.0, 1.6, cols[i], [0.98, 0.95, 0.78, 0.92]);
                    self.push_text(col, mx + 6.0, my + off + cell * 0.42, 1.6, &format!("{}", i + 1), [0.98, 0.95, 0.78, 0.92]);
                }
            }
            // Unified 5-layer Z-order:
            // (1) Translucent smoke clouds & artillery blast fills (clipped)
            for sc in &world.smoke_clouds {
                let px = mx + (sc.pos.x / MAP_W as f32) * ms;
                let py = my + (sc.pos.z / MAP_D as f32) * ms;
                let r = (sc.radius * sc.effective_scale() / MAP_W as f32 * ms).max(5.0);
                let (x0, y0) = ((px - r).max(mx), (py - r).max(my));
                let (x1, y1) = ((px + r).min(mx + ms), (py + r).min(my + ms));
                if x1 > x0 && y1 > y0 {
                    self.push_rect(col, x0, y0, x1 - x0, y1 - y0, [0.86, 0.89, 0.92, 0.42 * sc.effective_scale().clamp(0.25, 1.0)]);
                }
            }
            for st in &world.artillery_strikes {
                let px = mx + (st.target.x / MAP_W as f32) * ms;
                let py = my + (st.target.z / MAP_D as f32) * ms;
                let pulse = 8.0 + ((world.time * 9.0).sin() * 0.5 + 0.5) * 4.0;
                let (x0, y0) = ((px - pulse).max(mx), (py - pulse).max(my));
                let (x1, y1) = ((px + pulse).min(mx + ms), (py + pulse).min(my + ms));
                if x1 > x0 && y1 > y0 {
                    self.push_rect(col, x0, y0, x1 - x0, y1 - y0, [1.0, 0.30, 0.12, 0.42]);
                }
            }
            // (2) Mode objective markers & capture progress bars
            if world.mode == GameMode::IntelCtf {
                for it in &world.intels {
                    let sx = mx + (it.pos.x / MAP_W as f32) * ms;
                    let sy = my + (it.pos.z / MAP_D as f32) * ms;
                    let (x0, y0) = ((sx - 5.0).max(mx), (sy - 5.0).max(my));
                    let (x1, y1) = ((sx + 5.0).min(mx + ms), (sy + 5.0).min(my + ms));
                    if x1 > x0 && y1 > y0 {
                        let c = if it.team == Team::Blue { [0.35, 0.85, 1.0, 1.0] } else { [0.35, 1.0, 0.45, 1.0] };
                        self.push_rect(col, x0, y0, x1 - x0, y1 - y0, c);
                    }
                }
            } else if world.mode == GameMode::FrontlineSectors {
                for sec in &world.sectors {
                    let sx = mx + (sec.pos.x / MAP_W as f32) * ms;
                    let sy = my + (sec.pos.z / MAP_D as f32) * ms;
                    let sc = match sec.owner {
                        Some(Team::Blue) => [0.24, 0.64, 1.0, 0.96],
                        Some(Team::Green) => [0.28, 0.86, 0.36, 0.96],
                        None => [0.92, 0.86, 0.44, 0.96],
                    };
                    self.push_rect(col, sx - 9.0, sy - 9.0, 18.0, 18.0, sc);
                    self.push_text(col, sx - 4.0, sy - 5.0, 1.4, &sec.label.to_string(), [0.06, 0.07, 0.08, 1.0]);
                    if sec.progress.abs() > 0.04 {
                        let bw = 22.0f32;
                        let bx = (sx - bw * 0.5).max(mx);
                        let by = (sy + 11.0).min(my + ms - 4.0);
                        let fw = (bw * sec.progress.abs().clamp(0.0, 1.0)).min(mx + ms - bx);
                        let fc = if sec.progress >= 0.0 { [0.28, 0.72, 1.0, 0.98] } else { [0.34, 0.92, 0.42, 0.98] };
                        self.push_rect(col, bx, by, bw.min(mx + ms - bx), 4.0, [0.06, 0.07, 0.08, 0.86]);
                        if fw > 0.0 {
                            self.push_rect(col, bx, by, fw, 4.0, fc);
                        }
                    }
                }
            } else if world.mode == GameMode::KingOfTheHill {
                let hill = &world.sectors[1];
                let sx = mx + (hill.pos.x / MAP_W as f32) * ms;
                let sy = my + (hill.pos.z / MAP_D as f32) * ms;
                let sc = match hill.owner {
                    Some(Team::Blue) => [0.24, 0.64, 1.0, 0.96],
                    Some(Team::Green) => [0.28, 0.86, 0.36, 0.96],
                    None => [0.96, 0.84, 0.36, 0.96],
                };
                self.push_rect(col, sx - 10.0, sy - 10.0, 20.0, 20.0, sc);
                self.push_text(col, sx - 4.0, sy - 5.0, 1.5, "H", [0.06, 0.07, 0.08, 1.0]);
                if hill.progress.abs() > 0.04 {
                    let bw = 22.0f32;
                    let bx = (sx - bw * 0.5).max(mx);
                    let by = (sy + 12.0).min(my + ms - 4.0);
                    let fw = (bw * hill.progress.abs().clamp(0.0, 1.0)).min(mx + ms - bx);
                    let fc = if hill.progress >= 0.0 { [0.28, 0.72, 1.0, 0.98] } else { [0.34, 0.92, 0.42, 0.98] };
                    self.push_rect(col, bx, by, bw.min(mx + ms - bx), 4.0, [0.06, 0.07, 0.08, 0.86]);
                    if fw > 0.0 {
                        self.push_rect(col, bx, by, fw, 4.0, fc);
                    }
                }
            }
            // (3) Non-player unit pips (always visible while contesting objectives!)
            for e in &world.entities {
                if !e.alive || e.is_player { continue; }
                let px = mx + (e.body.pos.x / MAP_W as f32) * ms;
                let py = my + (e.body.pos.z / MAP_D as f32) * ms;
                let c = if e.team == Team::Blue { [0.22, 0.62, 1.0, 1.0] } else { [1.0, 0.28, 0.22, 1.0] };
                self.push_rect(col, px - 2.5, py - 2.5, 5.0, 5.0, c);
            }
            // (4) Bright artillery center pips & squad ping pulse
            for st in &world.artillery_strikes {
                let px = mx + (st.target.x / MAP_W as f32) * ms;
                let py = my + (st.target.z / MAP_D as f32) * ms;
                if px >= mx + 3.0 && px <= mx + ms - 3.0 && py >= my + 3.0 && py <= my + ms - 3.0 {
                    self.push_rect(col, px - 3.0, py - 3.0, 6.0, 6.0, [1.0, 0.68, 0.16, 0.95]);
                }
            }
            if let Some(ref pg) = world.squad_ping {
                if is_spec || pg.team == p.team {
                    let px = mx + (pg.pos.x / MAP_W as f32) * ms;
                    let py = my + (pg.pos.z / MAP_D as f32) * ms;
                    let pulse = 6.5 + ((world.time * 8.0).sin() * 0.5 + 0.5) * 3.5;
                    let (x0, y0) = ((px - pulse).max(mx), (py - pulse).max(my));
                    let (x1, y1) = ((px + pulse).min(mx + ms), (py + pulse).min(my + ms));
                    if x1 > x0 && y1 > y0 {
                        let pc = if pg.is_enemy { [1.0, 0.28, 0.20, 0.68] } else { [0.36, 0.94, 1.0, 0.68] };
                        self.push_rect(col, x0, y0, x1 - x0, y1 - y0, pc);
                    }
                }
            }
            // Armed Satchel TNT pips on [M] Tactical Map (own satchels for player; all for Spectator)
            for s in &world.placed_satchels {
                if !is_spec && (!p.alive || s.owner_id != 0) { continue; }
                let px = mx + (s.pos.x / MAP_W as f32) * ms;
                let py = my + (s.pos.z / MAP_D as f32) * ms;
                let (x0, y0) = ((px - 2.5).max(mx), (py - 2.5).max(my));
                let (x1, y1) = ((px + 2.5).min(mx + ms), (py + 2.5).min(my + ms));
                if x1 > x0 && y1 > y0 {
                    let g = 0.44 + 0.28 * (world.time * 8.0).sin().abs();
                    self.push_rect(col, x0, y0, x1 - x0, y1 - y0, [1.0, g, 0.14, 0.96]);
                }
            }
            // Dedicated final pass for local player marker + directional facing pointer so objectives never hide it!
            if !is_spec && p.alive {
                let px = mx + (p.body.pos.x / MAP_W as f32) * ms;
                let py = my + (p.body.pos.z / MAP_D as f32) * ms;
                let fx = -p.yaw.sin();
                let fz = -p.yaw.cos();
                for (dist, psz) in [(7.0f32, 4.0f32), (12.0, 3.0), (17.0, 2.0)] {
                    let (ax, ay) = (px + fx * dist, py + fz * dist);
                    let (x0, y0) = ((ax - psz * 0.5).max(mx), (ay - psz * 0.5).max(my));
                    let (x1, y1) = ((ax + psz * 0.5).min(mx + ms), (ay + psz * 0.5).min(my + ms));
                    if x1 > x0 && y1 > y0 {
                        self.push_rect(col, x0, y0, x1 - x0, y1 - y0, [1.0, 0.98, 0.72, 0.98]);
                    }
                }
                let (x0, y0) = ((px - 4.0).max(mx), (py - 4.0).max(my));
                let (x1, y1) = ((px + 4.0).min(mx + ms), (py + 4.0).min(my + ms));
                if x1 > x0 && y1 > y0 {
                    self.push_rect(col, x0, y0, x1 - x0, y1 - y0, [1.0, 0.95, 0.25, 1.0]);
                }
            }
            self.push_text(col, mx, my - 26.0, 2.0, &format!("TACTICAL MAP  |  {}  |  PRESS M TO CLOSE", world.display_map_name()), [0.95, 0.92, 0.75, 1.0]);
            return;
        }

        // Fixed HUD metrics computed early so floating 3D badges never overlap minimap, compass or mode status!
        let mm_sz = if w >= 720.0 { 128.0f32 } else { 96.0f32 };
        let mm_x = w - mm_sz - 12.0;
        let mm_y = 12.0f32;
        let (comp_cx, cw) = if w >= 620.0 {
            (w * 0.5, 240.0f32)
        } else {
            let max_right = (mm_x - 10.0).max(130.0);
            let clamped = 240.0f32.min((max_right - 10.0).max(110.0));
            (max_right * 0.5, clamped)
        };
        let hud_exclusions: [(f32, f32, f32, f32); 2] = [
            // Top-right minimap + compact mode status beneath it
            (mm_x - 4.0, mm_y - 4.0, w, mm_y + mm_sz + 38.0),
            // Top-center score header + minimalist compass strip
            (comp_cx - cw * 0.5 - 6.0, 0.0, comp_cx + cw * 0.5 + 6.0, 62.0),
        ];

        // In-World Floating Objective/Artillery/Ping/Supply Beacons & Teammate Nameplates (unified anti-overlap!)
        let scope_r = (h * 0.40).min(w * 0.33);
        let mut placed_badges: Vec<(f32, f32, f32)> = Vec::new();
        let mut resolve_badge = |raw_sx: f32, raw_sy: f32, half_w: f32| -> Option<(f32, f32)> {
            let in_scope = |fx: f32, fy: f32| -> bool {
                if !sniper_scoped {
                    return true;
                }
                let cx = w * 0.5;
                let cy = h * 0.5;
                let r2 = (scope_r - 6.0) * (scope_r - 6.0);
                let lx = (fx - half_w - cx).abs().max((fx + half_w - cx).abs());
                let ly = (fy - 10.0 - cy).abs().max((fy + 4.0 - cy).abs());
                lx * lx + ly * ly <= r2
            };
            let hits_hud = |fx: f32, fy: f32| -> bool {
                let (bx0, by0, bx1, by1) = (fx - half_w - 4.0, fy - 13.0, fx + half_w + 4.0, fy + 6.0);
                hud_exclusions.iter().any(|&(ex0, ey0, ex1, ey1)| bx1 > ex0 && bx0 < ex1 && by1 > ey0 && by0 < ey1)
            };
            let sx = raw_sx.clamp(half_w + 8.0, (w - half_w - 8.0).max(half_w + 8.0));
            let mut sy = raw_sy;
            for attempt in 0..4 {
                let clash = placed_badges.iter().any(|&(px, py, pw)| (px - sx).abs() < (pw + half_w + 6.0) && (py - sy).abs() < 17.0);
                if !clash && sy >= 24.0 && sy <= h - 24.0 && in_scope(sx, sy) && !hits_hud(sx, sy) {
                    placed_badges.push((sx, sy, half_w));
                    return Some((sx, sy));
                }
                if attempt < 3 {
                    sy -= 18.0;
                }
            }
            // Downward fallback when crowded near the top screen edge or fixed top HUD!
            for extra in [18.0f32, 36.0f32, 54.0f32] {
                let dsy = raw_sy + extra;
                if dsy >= 24.0 && dsy <= h - 24.0 && in_scope(sx, dsy) && !hits_hud(sx, dsy) {
                    let clash = placed_badges.iter().any(|&(px, py, pw)| (px - sx).abs() < (pw + half_w + 6.0) && (py - dsy).abs() < 17.0);
                    if !clash {
                        placed_badges.push((sx, dsy, half_w));
                        return Some((sx, dsy));
                    }
                }
            }
            None
        };

        // 1. Live Frag Grenade / Incoming Artillery Blast-Warning Beacon (HIGHEST priority, deduplicated!)
        let active_bw = world.nearest_blast_warning();
        if let Some(bw) = active_bw {
            let pulse = 0.24 + 0.16 * (world.time * 12.0).sin().abs();
            let fg_col = if bw.urgent { [1.0, pulse, 0.16, 1.0] } else { [1.0, 0.68, 0.20, 1.0] };
            let lbl = if bw.is_artillery {
                format!("! ARTILLERY {:.0}M", bw.dist)
            } else {
                format!("! FRAG {:.0}M", bw.dist)
            };
            let mut placed_3d = false;
            let anchor = bw.pos + Vec3::Y * 1.4;
            let clip_w = (vp * glam::Vec4::new(anchor.x, anchor.y, anchor.z, 1.0)).w;
            if let Some((raw_sx, raw_sy)) = self.project_to_screen(vp, anchor) {
                let max_bw = (w - 16.0).max(20.0);
                let chars = lbl.chars().count().max(1) as f32;
                let b_scale = (1.25f32).min(((max_bw - 10.0).max(10.0)) / (chars * 6.0)).max(0.65);
                let tw = chars * 6.0 * b_scale;
                if let Some((sx, sy)) = resolve_badge(raw_sx, raw_sy, tw * 0.5 + 5.0) {
                    let rw = (tw + 10.0).min(max_bw);
                    self.push_rect(bg, sx - rw * 0.5, sy - 12.0, rw, 17.0, [0.24, 0.04, 0.04, 0.88]);
                    self.push_text(col, sx - tw * 0.5, sy - 9.0, b_scale, &lbl, fg_col);
                    placed_3d = true;
                }
            }
            if !placed_3d {
                let kind_lbl = if bw.is_artillery { "ARTILLERY" } else { "FRAG" };
                let dir_lbl = if clip_w < 0.0 { "BEHIND" } else { "NEARBY" };
                let off_lbl = format!("! {kind_lbl} {dir_lbl} {:.0}M", bw.dist);
                let max_bw = (w - 28.0).max(20.0);
                let inner_w = (max_bw - 12.0).max(10.0);
                let chars = off_lbl.chars().count().max(1) as f32;
                let b_scale = (1.25f32).min(inner_w / (chars * 6.0)).max(0.65);
                let b_max = (inner_w / (6.0 * b_scale)).floor().max(8.0) as usize;
                let disp: String = off_lbl.chars().take(b_max).collect();
                let tw = disp.chars().count().max(1) as f32 * 6.0 * b_scale;
                let narrow_toast_on = w < 740.0 && world.toast_timer > 0.0 && !world.toast_text.is_empty();
                let top_safe_y = if narrow_toast_on { 128.0 } else if w < 740.0 { 100.0 } else { 80.0 };
                let by = if h >= 420.0 { h * 0.5 + 56.0 } else { (h * 0.5 - 92.0).max(top_safe_y) };
                self.push_rect(bg, w * 0.5 - tw * 0.5 - 6.0, by - 3.0, tw + 12.0, 19.0, [0.24, 0.04, 0.04, 0.88]);
                self.push_text(col, w * 0.5 - tw * 0.5, by, b_scale, &disp, fg_col);
            }
        }
        // Secondary artillery beacons (skip active_bw duplicate; neutral label when dead / free-cam spectator!)
        let ref_ent: Option<(usize, Team)> = if is_spec {
            world.spec_follow_id
                .filter(|&fid| fid < world.entities.len() && world.entities[fid].alive)
                .map(|fid| (fid, world.entities[fid].team))
        } else if p.alive {
            Some((0, p.team))
        } else {
            None
        };
        for st in &world.artillery_strikes {
            if st.shells_left == 0 {
                continue;
            }
            if active_bw.is_some_and(|bw| bw.is_artillery && st.target.distance_squared(bw.pos) < 0.01) {
                continue;
            }
            let d = st.target.distance(cam_pos);
            if d < 34.0 {
                if let Some((raw_sx, raw_sy)) = self.project_to_screen(vp, st.target + Vec3::Y * 2.6) {
                    let (lbl, b_bg, b_fg) = match ref_ent {
                        Some((ref_id, ref_team)) if st.team == ref_team && st.owner_id != ref_id => (
                            format!("ALLY BARRAGE {:.0}M", d),
                            [0.08, 0.14, 0.24, 0.78],
                            [0.58, 0.84, 1.0, 0.96],
                        ),
                        Some(_) => (
                            format!("ARTILLERY! {:.0}M", d),
                            [0.42, 0.05, 0.04, 0.86],
                            [1.0, 0.76, 0.28, 1.0],
                        ),
                        None => (
                            format!("ARTILLERY {:.0}M", d),
                            [0.14, 0.12, 0.08, 0.80],
                            [1.0, 0.84, 0.42, 0.96],
                        ),
                    };
                    let tw = lbl.len() as f32 * 6.0 * 1.25;
                    if let Some((sx, sy)) = resolve_badge(raw_sx, raw_sy, tw * 0.5 + 5.0) {
                        self.push_rect(bg, sx - tw * 0.5 - 5.0, sy - 13.0, tw + 10.0, 17.0, b_bg);
                        self.push_text(col, sx - tw * 0.5, sy - 9.0, 1.25, &lbl, b_fg);
                    }
                }
            }
        }
        // 2. Objective beacons
        if world.mode == GameMode::IntelCtf {
            if !is_spec && p.alive && world.intels.iter().any(|it| it.carrier_id == Some(0)) {
                let home_target = world.carrier_return_target(p.team, p.body.pos);
                let d = home_target.distance(cam_pos);
                if d >= 4.0 {
                    if let Some((raw_sx, raw_sy)) = self.project_to_screen(vp, home_target + Vec3::Y * 3.5) {
                        let lbl = format!("RETURN BASE {:.0}M", d);
                        let tw = lbl.len() as f32 * 6.0 * 1.25;
                        if let Some((sx, sy)) = resolve_badge(raw_sx, raw_sy, tw * 0.5 + 5.0) {
                            self.push_rect(bg, sx - tw * 0.5 - 5.0, sy - 13.0, tw + 10.0, 17.0, [0.22, 0.16, 0.03, 0.86]);
                            self.push_text(col, sx - tw * 0.5, sy - 9.0, 1.25, &lbl, [1.0, 0.90, 0.30, 1.0]);
                        }
                    }
                }
            }
            for it in &world.intels {
                let d = it.pos.distance(cam_pos);
                if d < 8.0 { continue; }
                let show = is_spec || it.team != p.team || it.carrier_id.is_some() || it.is_dropped();
                if !show { continue; }
                if let Some((raw_sx, raw_sy)) = self.project_to_screen(vp, it.pos + Vec3::Y * 3.0) {
                    let lbl = if is_spec {
                        format!("{} INTEL {:.0}M", it.team.name(), d)
                    } else if it.team == p.team {
                        format!("RECOVER {:.0}M", d)
                    } else {
                        format!("INTEL {:.0}M", d)
                    };
                    let tw = lbl.len() as f32 * 6.0 * 1.15;
                    if let Some((sx, sy)) = resolve_badge(raw_sx, raw_sy, tw * 0.5 + 4.0) {
                        let bc = if is_spec {
                            if it.team == Team::Blue { [0.42, 0.78, 1.0, 0.96] } else { [0.44, 0.96, 0.52, 0.96] }
                        } else if it.team == p.team {
                            [1.0, 0.42, 0.30, 0.96]
                        } else {
                            [0.98, 0.84, 0.34, 0.96]
                        };
                        self.push_rect(bg, sx - tw * 0.5 - 4.0, sy - 12.0, tw + 8.0, 15.0, [0.05, 0.06, 0.08, 0.68]);
                        self.push_text(col, sx - tw * 0.5, sy - 9.0, 1.15, &lbl, bc);
                    }
                }
            }
        } else if world.mode == GameMode::KingOfTheHill {
            let hill = &world.sectors[1];
            let d = hill.pos.distance(cam_pos);
            if let Some((raw_sx, raw_sy)) = self.project_to_screen(vp, hill.pos + Vec3::Y * 5.0) {
                let lbl = format!("HILL {:.0}M", d);
                let tw = lbl.len() as f32 * 6.0 * 1.25;
                if let Some((sx, sy)) = resolve_badge(raw_sx, raw_sy, tw * 0.5 + 4.0) {
                    let hc = match hill.owner {
                        Some(Team::Blue) => [0.36, 0.74, 1.0, 0.96],
                        Some(Team::Green) => [0.38, 0.92, 0.46, 0.96],
                        None => [0.98, 0.86, 0.36, 0.96],
                    };
                    self.push_rect(bg, sx - tw * 0.5 - 4.0, sy - 12.0, tw + 8.0, 16.0, [0.05, 0.06, 0.08, 0.72]);
                    self.push_text(col, sx - tw * 0.5, sy - 9.0, 1.25, &lbl, hc);
                }
            }
        } else {
            for sec in &world.sectors {
                let d = sec.pos.distance(cam_pos);
                if let Some((raw_sx, raw_sy)) = self.project_to_screen(vp, sec.pos + Vec3::Y * 4.5) {
                    let lbl = format!("{} {:.0}M", sec.label, d);
                    let tw = lbl.len() as f32 * 6.0 * 1.25;
                    if let Some((sx, sy)) = resolve_badge(raw_sx, raw_sy, tw * 0.5 + 4.0) {
                        let sc = match sec.owner {
                            Some(Team::Blue) => [0.36, 0.74, 1.0, 0.95],
                            Some(Team::Green) => [0.38, 0.92, 0.46, 0.95],
                            None => [0.96, 0.88, 0.42, 0.95],
                        };
                        self.push_rect(bg, sx - tw * 0.5 - 4.0, sy - 12.0, tw + 8.0, 16.0, [0.05, 0.06, 0.08, 0.72]);
                        self.push_text(col, sx - tw * 0.5, sy - 9.0, 1.25, &lbl, sc);
                    }
                }
            }
        }
        // 3. Active Tactical Squad Ping [Z] 3D Beacon
        if let Some(ref pg) = world.squad_ping {
            if is_spec || pg.team == p.team {
                let d = pg.pos.distance(cam_pos);
                if let Some((raw_sx, raw_sy)) = self.project_to_screen(vp, pg.pos + Vec3::Y * 2.1) {
                    let lbl = if pg.is_enemy {
                        if let Some(te) = pg.target_id.and_then(|tid| world.entities.get(tid)).filter(|e| e.alive) {
                            format!("SPOTTED {} {:.0}M", te.name, d)
                        } else {
                            format!("ENEMY {:.0}M", d)
                        }
                    } else {
                        format!("PING {:.0}M", d)
                    };
                    let tw = lbl.len() as f32 * 6.0 * 1.15;
                    if let Some((sx, sy)) = resolve_badge(raw_sx, raw_sy, tw * 0.5 + 4.0) {
                        let pc = if pg.is_enemy { [1.0, 0.34, 0.24, 1.0] } else { [0.38, 0.94, 1.0, 1.0] };
                        self.push_rect(bg, sx - tw * 0.5 - 4.0, sy - 12.0, tw + 8.0, 15.0, [0.05, 0.06, 0.08, 0.78]);
                        self.push_text(col, sx - tw * 0.5, sy - 9.0, 1.15, &lbl, pc);
                    }
                }
            }
        }
        // 4. Friendly Supply Crate beacons (includes missing smoke grenades!)
        let need_sup = is_spec || p.hp < 95.0 || p.blocks < 30 || p.smokes < 2 || p.reserve < p.weapon.stats().reserve_max / 2;
        if need_sup {
            for c in &world.supply_crates {
                if !is_spec && c.team != p.team { continue; }
                let d = c.pos.distance(cam_pos);
                if d > 28.0 || d < 2.0 { continue; }
                if let Some((raw_sx, raw_sy)) = self.project_to_screen(vp, c.pos + Vec3::Y * 1.9) {
                    let lbl = if is_spec {
                        let tag = if c.team == Team::Blue { "B" } else { "G" };
                        format!("[{tag}] SUPPLY {:.0}M", d)
                    } else {
                        format!("SUPPLY {:.0}M", d)
                    };
                    let tw = lbl.len() as f32 * 6.0 * 1.1;
                    if let Some((sx, sy)) = resolve_badge(raw_sx, raw_sy, tw * 0.5 + 4.0) {
                        let fg_col = if is_spec {
                            if c.team == Team::Blue { [0.46, 0.80, 1.0, 1.0] } else { [0.58, 0.98, 0.62, 1.0] }
                        } else {
                            [0.58, 0.98, 0.62, 1.0]
                        };
                        self.push_rect(bg, sx - tw * 0.5 - 4.0, sy - 11.0, tw + 8.0, 14.0, [0.06, 0.16, 0.08, 0.76]);
                        self.push_text(col, sx - tw * 0.5, sy - 8.0, 1.1, &lbl, fg_col);
                    }
                }
            }
        }
        // 4B. Armed Satchel TNT 3D beacons (player's own armed charges within 64m; all within 42m for Spectator)
        for s in &world.placed_satchels {
            if !is_spec && (!p.alive || s.owner_id != 0) { continue; }
            let d = s.pos.distance(cam_pos);
            let max_d = if is_spec { 42.0 } else { 64.0 };
            if d > max_d || d < 1.0 { continue; }
            if let Some((raw_sx, raw_sy)) = self.project_to_screen(vp, s.pos + Vec3::Y * 1.1) {
                let lbl = if is_spec {
                    let tag = if s.team == Team::Blue { "B" } else { "G" };
                    format!("[{tag}] TNT {:.0}M", d)
                } else {
                    format!("TNT {:.0}M [G]", d)
                };
                let tw = lbl.chars().count() as f32 * 6.0 * 1.1;
                if let Some((sx, sy)) = resolve_badge(raw_sx, raw_sy, tw * 0.5 + 4.0) {
                    let g = 0.56 + 0.24 * (world.time * 8.0).sin().abs();
                    self.push_rect(bg, sx - tw * 0.5 - 4.0, sy - 11.0, tw + 8.0, 14.0, [0.24, 0.09, 0.03, 0.84]);
                    self.push_text(col, sx - tw * 0.5, sy - 8.0, 1.1, &lbl, [1.0, g, 0.18, 1.0]);
                }
            }
        }
        // 5. Teammate Nameplates (anti-overlapped against both badges and other nameplates!)
        let mut labels: Vec<(f32, f32, f32, usize)> = Vec::new();
        for (idx, e) in world.entities.iter().enumerate().skip(1) {
            if !e.alive || (!is_spec && e.team != p.team) {
                continue;
            }
            let d = e.body.pos.distance(cam_pos);
            if d > 26.0 || d < 1.5 {
                continue;
            }
            if let Some((sx, sy)) = self.project_to_screen(vp, e.body.pos + Vec3::Y * 2.85) {
                labels.push((d, sx, sy, idx));
            }
        }
        labels.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, raw_sx, raw_sy, idx) in labels {
            let e = &world.entities[idx];
            let lbl: String = e.name.chars().take(10).collect();
            let tw = lbl.len() as f32 * 6.0 * 1.05;
            if let Some((sx, sy)) = resolve_badge(raw_sx, raw_sy, tw * 0.5 + 4.0) {
                let tc = if e.team == Team::Blue { [0.58, 0.84, 1.0, 0.88] } else { [0.58, 0.96, 0.64, 0.88] };
                self.push_text(col, sx - tw * 0.5, sy - 10.0, 1.05, &lbl, tc);
                let hpw = 26.0;
                self.push_rect(bg, sx - hpw * 0.5, sy - 1.0, hpw, 3.0, [0.05, 0.06, 0.06, 0.72]);
                self.push_rect(col, sx - hpw * 0.5, sy - 1.0, hpw * (e.hp / 100.0).clamp(0.0, 1.0), 3.0, tc);
            }
        }

        // Authentic Ace of Spades 0.75 Classic HUD Layout
        // - Top-Right: crisp bordered zoomed minimap + live grid coordinate + compact mode status
        // - Top-Left: frameless shadowed killfeed (gold accent for player-involved events)
        // - Top-Center: frameless shadowed team score header + sleek minimalist compass strip
        self.push_rect(bg, mm_x - 1.5, mm_y - 1.5, mm_sz + 3.0, mm_sz + 3.0, [0.04, 0.05, 0.05, 0.92]);
        let (pb_x0, pb_x1, pb_y0, pb_y1) = world.meta.play_bounds;
        let pad = 20.0f32;
        let half = (((pb_x1 - pb_x0) as f32).max((pb_y1 - pb_y0) as f32) * 0.5 + pad).clamp(112.0, 256.0);
        let cx = ((pb_x0 + pb_x1) as f32 * 0.5).clamp(half, MAP_W as f32 - half);
        let cy = ((pb_y0 + pb_y1) as f32 * 0.5).clamp(half, MAP_D as f32 - half);
        let (u0, v0, u1, v1) = (
            ((cx - half) / MAP_W as f32).clamp(0.0, 1.0),
            ((cy - half) / MAP_D as f32).clamp(0.0, 1.0),
            ((cx + half) / MAP_W as f32).clamp(0.0, 1.0),
            ((cy + half) / MAP_D as f32).clamp(0.0, 1.0),
        );
        self.push_tex_rect(tex, mm_x, mm_y, mm_sz, mm_sz, u0, v0, u1, v1, [1.0, 1.0, 1.0, 1.0]);
        // Draw translucent smoke & artillery danger fills UNDERNEATH minimap sector/hill capture bars!
        for sc in &world.smoke_clouds {
            let nu = ((sc.pos.x / MAP_W as f32) - u0) / (u1 - u0);
            let nv = ((sc.pos.z / MAP_D as f32) - v0) / (v1 - v0);
            let sx = mm_x + nu * mm_sz;
            let sy = mm_y + nv * mm_sz;
            let r = (sc.radius * sc.effective_scale() / (MAP_W as f32 * (u1 - u0)) * mm_sz).max(3.5);
            let (x0, y0) = ((sx - r).max(mm_x), (sy - r).max(mm_y));
            let (x1, y1) = ((sx + r).min(mm_x + mm_sz), (sy + r).min(mm_y + mm_sz));
            if x1 > x0 && y1 > y0 {
                self.push_rect(col, x0, y0, x1 - x0, y1 - y0, [0.86, 0.89, 0.92, 0.42 * sc.effective_scale().clamp(0.25, 1.0)]);
            }
        }
        for st in &world.artillery_strikes {
            let nu = ((st.target.x / MAP_W as f32) - u0) / (u1 - u0);
            let nv = ((st.target.z / MAP_D as f32) - v0) / (v1 - v0);
            let sx = mm_x + nu * mm_sz;
            let sy = mm_y + nv * mm_sz;
            let pulse = 5.5 + ((world.time * 9.0).sin() * 0.5 + 0.5) * 3.0;
            let (x0, y0) = ((sx - pulse).max(mm_x), (sy - pulse).max(mm_y));
            let (x1, y1) = ((sx + pulse).min(mm_x + mm_sz), (sy + pulse).min(mm_y + mm_sz));
            if x1 > x0 && y1 > y0 {
                self.push_rect(col, x0, y0, x1 - x0, y1 - y0, [1.0, 0.30, 0.12, 0.42]);
            }
        }
        // (2) Mode objective markers & capture progress bars
        if world.mode == GameMode::IntelCtf {
            for it in &world.intels {
                let nu = ((it.pos.x / MAP_W as f32) - u0) / (u1 - u0);
                let nv = ((it.pos.z / MAP_D as f32) - v0) / (v1 - v0);
                if nu >= 0.0 && nu <= 1.0 && nv >= 0.0 && nv <= 1.0 {
                    let sx = mm_x + nu * mm_sz;
                    let sy = mm_y + nv * mm_sz;
                    let (x0, y0) = ((sx - 4.0).max(mm_x), (sy - 4.0).max(mm_y));
                    let (x1, y1) = ((sx + 4.0).min(mm_x + mm_sz), (sy + 4.0).min(mm_y + mm_sz));
                    if x1 > x0 && y1 > y0 {
                        let c = if it.team == Team::Blue { [0.35, 0.85, 1.0, 1.0] } else { [0.35, 1.0, 0.45, 1.0] };
                        self.push_rect(col, x0, y0, x1 - x0, y1 - y0, c);
                    }
                }
            }
        } else if world.mode == GameMode::FrontlineSectors {
            for sec in &world.sectors {
                let nu = ((sec.pos.x / MAP_W as f32) - u0) / (u1 - u0);
                let nv = ((sec.pos.z / MAP_D as f32) - v0) / (v1 - v0);
                if nu >= 0.0 && nu <= 1.0 && nv >= 0.0 && nv <= 1.0 {
                    let sc = match sec.owner {
                        Some(Team::Blue) => [0.24, 0.64, 1.0, 0.95],
                        Some(Team::Green) => [0.28, 0.86, 0.36, 0.95],
                        None => [0.92, 0.86, 0.44, 0.95],
                    };
                    let sx = mm_x + nu * mm_sz;
                    let sy = mm_y + nv * mm_sz;
                    self.push_rect(col, sx - 6.0, sy - 6.0, 12.0, 12.0, sc);
                    self.push_text(col, sx - 3.0, sy - 4.0, 1.1, &sec.label.to_string(), [0.06, 0.07, 0.08, 1.0]);
                    if sec.progress.abs() > 0.04 {
                        let bw = 14.0f32;
                        let bx = (sx - bw * 0.5).max(mm_x);
                        let by = (sy + 7.5).min(mm_y + mm_sz - 3.0);
                        let fw = (bw * sec.progress.abs().clamp(0.0, 1.0)).min(mm_x + mm_sz - bx);
                        let fc = if sec.progress >= 0.0 { [0.28, 0.72, 1.0, 0.98] } else { [0.34, 0.92, 0.42, 0.98] };
                        self.push_rect(col, bx, by, bw.min(mm_x + mm_sz - bx), 3.0, [0.06, 0.07, 0.08, 0.86]);
                        if fw > 0.0 {
                            self.push_rect(col, bx, by, fw, 3.0, fc);
                        }
                    }
                }
            }
        } else if world.mode == GameMode::KingOfTheHill {
            let hill = &world.sectors[1];
            let nu = ((hill.pos.x / MAP_W as f32) - u0) / (u1 - u0);
            let nv = ((hill.pos.z / MAP_D as f32) - v0) / (v1 - v0);
            if nu >= 0.0 && nu <= 1.0 && nv >= 0.0 && nv <= 1.0 {
                let sc = match hill.owner {
                    Some(Team::Blue) => [0.24, 0.64, 1.0, 0.65],
                    Some(Team::Green) => [0.28, 0.86, 0.36, 0.65],
                    None => [0.96, 0.84, 0.36, 0.65],
                };
                let sx = mm_x + nu * mm_sz;
                let sy = mm_y + nv * mm_sz;
                let (hx0, hy0) = ((sx - 8.0).max(mm_x), (sy - 8.0).max(mm_y));
                let (hx1, hy1) = ((sx + 8.0).min(mm_x + mm_sz), (sy + 8.0).min(mm_y + mm_sz));
                if hx1 > hx0 && hy1 > hy0 {
                    self.push_rect(col, hx0, hy0, hx1 - hx0, hy1 - hy0, sc);
                }
                if hill.progress.abs() > 0.04 {
                    let bw = 14.0f32;
                    let bx = (sx - bw * 0.5).max(mm_x);
                    let by = (sy + 9.0).min(mm_y + mm_sz - 3.0);
                    let fw = (bw * hill.progress.abs().clamp(0.0, 1.0)).min(mm_x + mm_sz - bx);
                    let fc = if hill.progress >= 0.0 { [0.28, 0.72, 1.0, 0.98] } else { [0.34, 0.92, 0.42, 0.98] };
                    self.push_rect(col, bx, by, bw.min(mm_x + mm_sz - bx), 3.0, [0.06, 0.07, 0.08, 0.86]);
                    if fw > 0.0 {
                        self.push_rect(col, bx, by, fw, 3.0, fc);
                    }
                }
            }
        }
        // (3) Non-player unit pips (always legible while contesting objectives!)
        for e in &world.entities {
            if !e.alive || e.is_player { continue; }
            let nu = ((e.body.pos.x / MAP_W as f32) - u0) / (u1 - u0);
            let nv = ((e.body.pos.z / MAP_D as f32) - v0) / (v1 - v0);
            if nu < 0.0 || nu > 1.0 || nv < 0.0 || nv > 1.0 { continue; }
            let c = if e.team == Team::Blue { [0.22, 0.62, 1.0, 1.0] } else { [1.0, 0.26, 0.20, 0.95] };
            let px = mm_x + nu * mm_sz;
            let py = mm_y + nv * mm_sz;
            let (ux0, uy0) = ((px - 2.0).max(mm_x), (py - 2.0).max(mm_y));
            let (ux1, uy1) = ((px + 2.0).min(mm_x + mm_sz), (py + 2.0).min(mm_y + mm_sz));
            if ux1 > ux0 && uy1 > uy0 {
                self.push_rect(col, ux0, uy0, ux1 - ux0, uy1 - uy0, c);
            }
        }
        // (4) Bright artillery center pips & squad ping pulse
        for st in &world.artillery_strikes {
            let nu = ((st.target.x / MAP_W as f32) - u0) / (u1 - u0);
            let nv = ((st.target.z / MAP_D as f32) - v0) / (v1 - v0);
            let sx = mm_x + nu * mm_sz;
            let sy = mm_y + nv * mm_sz;
            if sx >= mm_x + 2.0 && sx <= mm_x + mm_sz - 2.0 && sy >= mm_y + 2.0 && sy <= mm_y + mm_sz - 2.0 {
                self.push_rect(col, sx - 2.0, sy - 2.0, 4.0, 4.0, [1.0, 0.68, 0.16, 0.95]);
            }
        }
        if let Some(ref pg) = world.squad_ping {
            if is_spec || pg.team == p.team {
                let nu = ((pg.pos.x / MAP_W as f32) - u0) / (u1 - u0);
                let nv = ((pg.pos.z / MAP_D as f32) - v0) / (v1 - v0);
                let pulse = 5.0 + ((world.time * 8.0).sin() * 0.5 + 0.5) * 3.0;
                let sx = mm_x + nu * mm_sz;
                let sy = mm_y + nv * mm_sz;
                let (x0, y0) = ((sx - pulse).max(mm_x), (sy - pulse).max(mm_y));
                let (x1, y1) = ((sx + pulse).min(mm_x + mm_sz), (sy + pulse).min(mm_y + mm_sz));
                if x1 > x0 && y1 > y0 {
                    let pc = if pg.is_enemy { [1.0, 0.28, 0.20, 0.66] } else { [0.36, 0.94, 1.0, 0.66] };
                    self.push_rect(col, x0, y0, x1 - x0, y1 - y0, pc);
                }
            }
        }
        // Armed Satchel TNT pips on live minimap (own satchels for player; all for Spectator)
        for s in &world.placed_satchels {
            if !is_spec && (!p.alive || s.owner_id != 0) { continue; }
            let nu = ((s.pos.x / MAP_W as f32) - u0) / (u1 - u0);
            let nv = ((s.pos.z / MAP_D as f32) - v0) / (v1 - v0);
            if nu < 0.0 || nu > 1.0 || nv < 0.0 || nv > 1.0 { continue; }
            let sx = mm_x + nu * mm_sz;
            let sy = mm_y + nv * mm_sz;
            let (x0, y0) = ((sx - 2.0).max(mm_x), (sy - 2.0).max(mm_y));
            let (x1, y1) = ((sx + 2.0).min(mm_x + mm_sz), (sy + 2.0).min(mm_y + mm_sz));
            if x1 > x0 && y1 > y0 {
                let g = 0.44 + 0.28 * (world.time * 8.0).sin().abs();
                self.push_rect(col, x0, y0, x1 - x0, y1 - y0, [1.0, g, 0.14, 0.98]);
            }
        }
        // Dedicated final clipped pass for local player marker + directional facing pointer on minimap!
        if !is_spec && p.alive {
            let nu = ((p.body.pos.x / MAP_W as f32) - u0) / (u1 - u0);
            let nv = ((p.body.pos.z / MAP_D as f32) - v0) / (v1 - v0);
            if nu >= 0.0 && nu <= 1.0 && nv >= 0.0 && nv <= 1.0 {
                let px = mm_x + nu * mm_sz;
                let py = mm_y + nv * mm_sz;
                let fx = -p.yaw.sin();
                let fz = -p.yaw.cos();
                for (dist, psz) in [(5.0f32, 3.0f32), (9.0, 2.5), (13.0, 2.0)] {
                    let (ax, ay) = (px + fx * dist, py + fz * dist);
                    let (x0, y0) = ((ax - psz * 0.5).max(mm_x), (ay - psz * 0.5).max(mm_y));
                    let (x1, y1) = ((ax + psz * 0.5).min(mm_x + mm_sz), (ay + psz * 0.5).min(mm_y + mm_sz));
                    if x1 > x0 && y1 > y0 {
                        self.push_rect(col, x0, y0, x1 - x0, y1 - y0, [1.0, 0.98, 0.72, 0.98]);
                    }
                }
                let (x0, y0) = ((px - 3.0).max(mm_x), (py - 3.0).max(mm_y));
                let (x1, y1) = ((px + 3.0).min(mm_x + mm_sz), (py + 3.0).min(mm_y + mm_sz));
                if x1 > x0 && y1 > y0 {
                    self.push_rect(col, x0, y0, x1 - x0, y1 - y0, [1.0, 0.95, 0.20, 1.0]);
                }
            }
        }
        // Classic AoS 0.75 grid coordinate badge tucked into bottom-left corner of minimap (e.g. "D4")
        let grid_lbl = GameWorld::grid_coord(if is_spec { cam_pos } else { p.body.pos });
        let gw = grid_lbl.len() as f32 * 6.0 * 1.25 + 6.0;
        self.push_rect(col, mm_x + 2.0, mm_y + mm_sz - 14.0, gw, 12.0, [0.04, 0.05, 0.06, 0.72]);
        self.push_text_shadowed(col, mm_x + 5.0, mm_y + mm_sz - 12.5, 1.25, &grid_lbl, [0.98, 0.96, 0.80, 1.0]);

        // Top-Center Frameless AoS 0.75 Score Header + Minimalist Compass
        let secs_total = world.match_time.max(0.0) as u32;
        let timer_txt = format!("{:02}:{:02}", secs_total / 60, secs_total % 60);
        let b_txt = format!("BLUE {}", world.blue_score);
        let raw_mid = format!("  {}  {}  ", world.display_map_name(), timer_txt);
        let g_txt = format!("{} GREEN", world.green_score);
        let max_score_w = if w >= 620.0 {
            (w - (mm_sz + 24.0) * 2.0).max(160.0)
        } else {
            (mm_x - 20.0).max(120.0)
        };
        let min_chars = (b_txt.chars().count() + g_txt.chars().count() + 8) as f32;
        let total_chars = (b_txt.chars().count() + raw_mid.chars().count() + g_txt.chars().count()).max(1) as f32;
        let s_scale = 1.75f32.min(max_score_w / (total_chars * 6.0)).max(0.85f32.min(max_score_w / (min_chars * 6.0)));
        let mid_budget = (((max_score_w / (6.0 * s_scale)) - (b_txt.chars().count() + g_txt.chars().count()) as f32).floor().max(2.0)) as usize;
        let mid_txt: String = if raw_mid.chars().count() > mid_budget {
            let trimmed: String = world.display_map_name().chars().take(mid_budget.saturating_sub(8)).collect();
            format!(" {trimmed} {timer_txt} ")
        } else {
            raw_mid
        };
        let bw_s = b_txt.chars().count() as f32 * 6.0 * s_scale;
        let mw_s = mid_txt.chars().count() as f32 * 6.0 * s_scale;
        let gw_s = g_txt.chars().count() as f32 * 6.0 * s_scale;
        let tot_sw = bw_s + mw_s + gw_s;
        let score_x0 = if w >= 620.0 {
            w * 0.5 - tot_sw * 0.5
        } else {
            ((mm_x - 10.0) * 0.5 - tot_sw * 0.5).max(8.0)
        };
        self.push_text_shadowed(col, score_x0, 12.0, s_scale, &b_txt, [0.38, 0.76, 1.0, 1.0]);
        self.push_text_shadowed(col, score_x0 + bw_s, 12.0, s_scale, &mid_txt, [0.95, 0.94, 0.86, 0.94]);
        self.push_text_shadowed(col, score_x0 + bw_s + mw_s, 12.0, s_scale, &g_txt, [0.40, 0.94, 0.48, 1.0]);

        // Sleek frameless compass strip showing N/NE/E/SE/S/SW/W/NW + tactical objective/ping/danger rail
        self.push_rect(bg, comp_cx - cw * 0.5, 34.0, cw, 22.0, [0.04, 0.05, 0.06, 0.24]);
        let heading_deg = ((-cam_yaw).to_degrees()).rem_euclid(360.0);
        let dir_labels = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
        for (i, lbl) in dir_labels.iter().enumerate() {
            let deg = i as f32 * 45.0;
            let diff = GameWorld::compass_rel_deg(heading_deg, deg);
            if diff.abs() < 65.0 {
                let cx = comp_cx + (diff / 65.0) * (cw * 0.44);
                self.push_text_shadowed(col, cx - lbl.len() as f32 * 3.75, 36.0, 1.25, lbl, [0.94, 0.90, 0.74, 0.96]);
            }
        }
        // Subtle horizontal hairline + priority-sorted, collision-resolved tactical bearing markers
        self.push_rect(col, comp_cx - cw * 0.48, 45.5, cw * 0.96, 1.0, [0.92, 0.90, 0.82, 0.35]);
        let mut proj_markers: Vec<(u8, char, [f32; 4], f32, bool, bool)> = Vec::new();
        for m in world.compass_markers(cam_pos) {
            use crate::sim::world::CompassMarkerKind;
            let (prio, glyph, mc, edge_priority, is_danger) = match m.kind {
                CompassMarkerKind::Danger { .. } => {
                    let pulse = 0.28 + 0.42 * (world.time * 12.0).sin().abs();
                    (5u8, '!', [1.0, pulse, 0.16, 1.0], true, true)
                }
                CompassMarkerKind::ReturnBase => {
                    let pulse = 0.78 + 0.22 * (world.time * 8.0).sin().abs();
                    (4u8, 'R', [1.0, 0.90 * pulse, 0.28, 1.0], true, false)
                }
                CompassMarkerKind::Intel { team, is_friendly_alert } => {
                    let (pr, c) = if is_friendly_alert {
                        (3u8, [1.0, 0.36, 0.28, 1.0])
                    } else if world.config.player_team == PlayerTeamChoice::Spectator {
                        (1u8, if team == Team::Blue { [0.42, 0.78, 1.0, 1.0] } else { [0.44, 0.96, 0.52, 1.0] })
                    } else {
                        (1u8, [0.98, 0.84, 0.34, 1.0])
                    };
                    (pr, 'I', c, true, false)
                }
                CompassMarkerKind::SquadPing { is_enemy } => {
                    if is_enemy { (2u8, 'X', [1.0, 0.30, 0.24, 1.0], true, false) }
                    else { (2u8, 'P', [0.38, 0.94, 1.0, 1.0], true, false) }
                }
                CompassMarkerKind::Sector { label, owner } => {
                    let c = match owner {
                        Some(Team::Blue) => [0.38, 0.76, 1.0, 0.98],
                        Some(Team::Green) => [0.42, 0.94, 0.52, 0.98],
                        None => [0.96, 0.86, 0.38, 0.98],
                    };
                    (0u8, label, c, false, false)
                }
                CompassMarkerKind::Hill { owner } => {
                    let c = match owner {
                        Some(Team::Blue) => [0.38, 0.76, 1.0, 0.98],
                        Some(Team::Green) => [0.42, 0.94, 0.52, 0.98],
                        None => [0.98, 0.86, 0.36, 0.98],
                    };
                    (0u8, 'H', c, false, false)
                }
                CompassMarkerKind::SupplyCrate { urgent } => {
                    if urgent {
                        let pulse = 0.72 + 0.28 * (world.time * 9.0).sin().abs();
                        (2u8, '+', [0.24, 1.0 * pulse, 0.56, 1.0], true, false)
                    } else {
                        (1u8, '+', [0.32, 0.96, 0.62, 0.96], false, false)
                    }
                }
            };
            let diff = GameWorld::compass_rel_deg(heading_deg, m.bearing_deg);
            proj_markers.push((prio, glyph, mc, diff, edge_priority, is_danger));
        }
        // Highest priority wins slot allocation (drawn last so it sits cleanly on top)
        proj_markers.sort_by(|a, b| b.0.cmp(&a.0));
        let half_inner = cw * 0.43;
        let mut placed_mx: Vec<f32> = Vec::new();
        let mut edge_left: Option<(char, [f32; 4], bool)> = None;
        let mut edge_right: Option<(char, [f32; 4], bool)> = None;
        let mut draw_in: Vec<(char, [f32; 4], f32, bool)> = Vec::new();
        for &(_prio, glyph, mc, diff, edge_priority, is_danger) in &proj_markers {
            if diff.abs() <= 65.0 {
                let raw_mx = comp_cx + (diff / 65.0) * half_inner;
                let mut chosen = None;
                for off in [0.0f32, 9.0, -9.0, 18.0, -18.0] {
                    let cand = (raw_mx + off).clamp(comp_cx - half_inner, comp_cx + half_inner);
                    if placed_mx.iter().all(|&px| (px - cand).abs() >= 8.5) {
                        chosen = Some(cand);
                        break;
                    }
                }
                if let Some(mx) = chosen {
                    placed_mx.push(mx);
                    draw_in.push((glyph, mc, mx, is_danger));
                }
            } else if edge_priority {
                if diff < 0.0 && edge_left.is_none() {
                    edge_left = Some((glyph, mc, is_danger));
                } else if diff > 0.0 && edge_right.is_none() {
                    edge_right = Some((glyph, mc, is_danger));
                }
            }
        }
        for &(glyph, mc, mx, is_danger) in draw_in.iter().rev() {
            if is_danger {
                self.push_rect(col, mx - 4.5, 46.0, 9.0, 10.0, [0.22, 0.03, 0.03, 0.92]);
                let mut buf = [0u8; 4];
                self.push_text(col, mx - 2.6, 47.0, 1.1, glyph.encode_utf8(&mut buf), mc);
            } else {
                self.push_rect(col, mx - 1.0, 45.0, 2.0, 2.0, mc);
                let mut buf = [0u8; 4];
                self.push_text_shadowed(col, mx - 3.0, 47.5, 1.0, glyph.encode_utf8(&mut buf), mc);
            }
        }
        for (side_x, edge) in [(comp_cx - cw * 0.47, edge_left), (comp_cx + cw * 0.47, edge_right)] {
            if let Some((glyph, mc, is_danger)) = edge {
                let bg_c = if is_danger { [0.26, 0.03, 0.03, 0.94] } else { [0.08, 0.10, 0.12, 0.72] };
                self.push_rect(col, side_x - 4.5, 46.0, 9.0, 10.0, bg_c);
                let mut buf = [0u8; 4];
                self.push_text(col, side_x - 2.8, 47.2, 1.0, glyph.encode_utf8(&mut buf), mc);
            }
        }
        self.push_rect(col, comp_cx - 1.0, 32.0, 2.0, 5.0, [0.96, 0.80, 0.30, 1.0]);

        // Compact Mode Status directly beneath Top-Right Minimap
        let status_y = mm_y + mm_sz + 6.0;
        if world.mode == GameMode::IntelCtf {
            let (b_status, b_state) = world.intel_hud_status(0);
            let (g_status, g_state) = world.intel_hud_status(1);
            let state_col = |idx: usize, st: crate::sim::world::IntelHudState| -> [f32; 4] {
                use crate::sim::world::IntelHudState;
                match st {
                    IntelHudState::Safe => if idx == 0 { [0.46, 0.78, 1.0, 0.98] } else { [0.76, 0.92, 0.76, 0.96] },
                    IntelHudState::Dropped => [1.0, 0.80, 0.28, 1.0],
                    IntelHudState::CarriedByPlayer => [1.0, 0.90, 0.30, 1.0],
                    IntelHudState::CarriedByAlly => [0.48, 0.98, 0.56, 1.0],
                    IntelHudState::CarriedByEnemy => [1.0, 0.42, 0.32, 1.0],
                    IntelHudState::CarriedSpectator => if idx == 0 { [0.54, 0.88, 1.0, 1.0] } else { [0.52, 1.0, 0.60, 1.0] },
                }
            };
            let max_chars = b_status.chars().count().max(g_status.chars().count()).max(1) as f32;
            let max_bw = (mm_sz + 64.0).min((w - 24.0).max(80.0));
            let pill_scale = 1.25f32.min(((max_bw - 10.0).max(20.0)) / (max_chars * 6.0)).max(0.65);
            let max_disp = ((max_bw - 10.0).max(20.0) / (6.0 * pill_scale)).floor().max(8.0) as usize;
            let b_disp: String = b_status.chars().take(max_disp).collect();
            let g_disp: String = g_status.chars().take(max_disp).collect();
            let b_tw = b_disp.chars().count() as f32 * 6.0 * pill_scale;
            let g_tw = g_disp.chars().count() as f32 * 6.0 * pill_scale;
            let bw = (b_tw.max(g_tw) + 10.0).min(max_bw);
            self.push_rect(bg, w - 12.0 - bw, status_y, bw, 28.0, [0.03, 0.04, 0.05, 0.45]);
            self.push_text_shadowed(col, w - 17.0 - b_tw, status_y + 3.0, pill_scale, &b_disp, state_col(0, b_state));
            self.push_text_shadowed(col, w - 17.0 - g_tw, status_y + 16.0, pill_scale, &g_disp, state_col(1, g_state));
        } else if world.mode == GameMode::KingOfTheHill {
            let hill = &world.sectors[1];
            let (lbl, hc) = match hill.owner {
                Some(Team::Blue) => ("HILL: BLUE", [0.36, 0.74, 1.0, 1.0]),
                Some(Team::Green) => ("HILL: GREEN", [0.38, 0.92, 0.46, 1.0]),
                None => ("HILL: NEUTRAL", [0.96, 0.86, 0.38, 1.0]),
            };
            let lbl_w = lbl.chars().count() as f32 * 6.0 * 1.25;
            self.push_text_shadowed(col, mm_x + (mm_sz - lbl_w) * 0.5, status_y + 2.0, 1.25, lbl, hc);
            let frac = hill.progress.abs().clamp(0.0, 1.0);
            let bar_col = if hill.progress > 0.0 { [0.24, 0.64, 1.0, 0.96] } else { [0.28, 0.86, 0.36, 0.96] };
            self.push_rect(bg, mm_x, status_y + 15.0, mm_sz, 4.5, [0.06, 0.07, 0.08, 0.72]);
            self.push_rect(col, mm_x, status_y + 15.0, mm_sz * frac, 4.5, bar_col);
        } else {
            let gap = 5.0f32;
            let sq_w = (mm_sz - gap * 2.0) / 3.0;
            for (i, sec) in world.sectors.iter().enumerate() {
                let sx = mm_x + i as f32 * (sq_w + gap);
                let sc = match sec.owner {
                    Some(Team::Blue) => [0.22, 0.58, 0.95, 0.92],
                    Some(Team::Green) => [0.26, 0.78, 0.34, 0.92],
                    None => [0.34, 0.36, 0.34, 0.82],
                };
                self.push_rect(col, sx, status_y + 1.0, sq_w, 19.0, sc);
                let lbl = sec.label.to_string();
                let lw = lbl.len() as f32 * 6.0 * 1.45;
                self.push_text_shadowed(col, sx + (sq_w - lw) * 0.5, status_y + 5.0, 1.45, &lbl, [0.98, 0.98, 0.94, 1.0]);
            }
        }

        // Top-Left Frameless AoS 0.75 Kill Feed (gold bar for player-involved events; clears toast at all widths!)
        let narrow_toast_active = w < 860.0 && world.toast_timer > 0.0 && !world.toast_text.is_empty();
        let (kf_top, max_kf_w) = if w >= 860.0 {
            (14.0, (w * 0.5 - 230.0).max(160.0))
        } else {
            (if narrow_toast_active { 96.0 } else { 70.0 }, (mm_x - 24.0).max(140.0))
        };
        let kf_hs = (w / 760.0).min(1.0).max(0.45);
        let kf_bottom = h - 140.0 * kf_hs;
        for (i, kf) in world.kill_feed.iter().enumerate() {
            let ky = kf_top + i as f32 * 19.0;
            if ky + 15.0 > kf_bottom {
                break;
            }
            let c = if kf.is_player_involved {
                [1.0, 0.88, 0.38, 1.0]
            } else if kf.team == Team::Blue {
                [0.45, 0.80, 1.0, 1.0]
            } else {
                [0.48, 0.96, 0.54, 1.0]
            };
            let chars = kf.text.chars().count().max(1) as f32;
            let kscale = (max_kf_w / (chars * 6.0)).min(1.45).max(0.95);
            let max_chars = (max_kf_w / (6.0 * kscale)).floor().max(8.0) as usize;
            let disp: String = kf.text.chars().take(max_chars).collect();
            let tw = disp.chars().count().max(1) as f32 * 6.0 * kscale;
            if kf.is_player_involved {
                self.push_rect(bg, 10.0, ky - 2.0, tw + 10.0, 16.0, [0.08, 0.07, 0.02, 0.42]);
                self.push_rect(col, 10.0, ky - 2.0, 3.0, 16.0, [1.0, 0.84, 0.28, 1.0]);
            }
            self.push_text_shadowed(col, 16.0, ky, kscale, &disp, c);
        }

        // Crosshair (IFF-tinted & fades cleanly into scope at 0.72 for Sniper, 0.55 for iron sights!) & Hitmarker
        let xhair_target = world.crosshair_target();
        let ch_cutoff = if p.tool == ToolSlot::Weapon && p.weapon == WeaponKind::Sniper { 0.72 } else { 0.55 };
        if p.ads_blend < ch_cutoff && p.alive && !sniper_scoped {
            let cx = w * 0.5;
            let cy = h * 0.5;
            let alpha = (1.0 - p.ads_blend / ch_cutoff).clamp(0.0, 0.9);
            let ch = match xhair_target.as_ref() {
                Some(ct) if ct.is_ally => {
                    if ct.team == Team::Blue { [0.44, 0.82, 1.0, alpha] } else { [0.46, 0.96, 0.54, alpha] }
                }
                Some(_) => [1.0, 0.34, 0.26, alpha],
                None => [0.96, 0.96, 0.90, alpha],
            };
            // Crisp 1px dark outline so classic AoS 0.75 crosshair stays readable on snow, sky & desert
            let ol = [0.02, 0.02, 0.03, (alpha * 0.85).clamp(0.0, 0.92)];
            self.push_rect(col, cx - 11.0, cy - 2.0, 9.0, 4.0, ol);
            self.push_rect(col, cx + 2.0, cy - 2.0, 9.0, 4.0, ol);
            self.push_rect(col, cx - 2.0, cy - 11.0, 4.0, 9.0, ol);
            self.push_rect(col, cx - 2.0, cy + 2.0, 4.0, 9.0, ol);
            self.push_rect(col, cx - 10.0, cy - 1.0, 7.0, 2.0, ch);
            self.push_rect(col, cx + 3.0, cy - 1.0, 7.0, 2.0, ch);
            self.push_rect(col, cx - 1.0, cy - 10.0, 2.0, 7.0, ch);
            self.push_rect(col, cx - 1.0, cy + 3.0, 2.0, 7.0, ch);
        }
        if world.hitmarker_timer > 0.0 {
            let hc = if world.hitmarker_headshot { [1.0, 0.25, 0.20, 1.0] } else { [1.0, 1.0, 1.0, 1.0] };
            self.push_text(col, w * 0.5 - 6.0, h * 0.5 - 7.0, 2.0, "X", hc);
        }

        // Directional Red Damage Indicator Chevron around Crosshair (only while alive!)
        if p.alive && world.config.player_team != PlayerTeamChoice::Spectator {
            if let Some(dmg_yaw) = world.damage_dir_yaw {
                if world.damage_dir_timer > 0.01 {
                    let mut rel = (dmg_yaw - p.yaw) % std::f32::consts::TAU;
                    if rel > std::f32::consts::PI { rel -= std::f32::consts::TAU; }
                    if rel < -std::f32::consts::PI { rel += std::f32::consts::TAU; }
                    let ang = -rel - std::f32::consts::FRAC_PI_2;
                    let r = 46.0;
                    let ix = w * 0.5 + ang.cos() * r;
                    let iy = h * 0.5 + ang.sin() * r;
                    let a = (world.damage_dir_timer / 1.25).clamp(0.0, 1.0) * 0.92;
                    self.push_rect(col, ix - 7.0, iy - 7.0, 14.0, 14.0, [0.96, 0.16, 0.12, a]);
                }
            }
        }

        // Floating Kill Banner above crosshair (afterlife kills sit cleanly above death kill-card!)
        let kb_hs = (w / 760.0).min(1.0).max(0.45);
        let kb_h = 24.0 * kb_hs;
        let kb_y = if p.alive {
            h * 0.5 - 68.0
        } else {
            h * 0.5 - 56.0 * kb_hs - kb_h - 6.0 * kb_hs
        };
        let kb_visible = (p.alive || (world.kill_banner_afterlife && !is_spec))
            && world.kill_banner_timer > 0.0
            && !world.kill_banner_text.is_empty();
        if kb_visible {
            let kc = if world.kill_banner_headshot { [1.0, 0.36, 0.26, 1.0] } else { [0.98, 0.84, 0.34, 1.0] };
            let max_kw = (w - 36.0).max(60.0);
            let chars = world.kill_banner_text.chars().count().max(1) as f32;
            let kb_scale = 1.7f32.min(max_kw / (chars * 6.0)).max(0.75);
            let max_chars = (max_kw / (6.0 * kb_scale)).floor().max(8.0) as usize;
            let disp: String = world.kill_banner_text.chars().take(max_chars).collect();
            let kw = disp.chars().count().max(1) as f32 * 6.0 * kb_scale;
            self.push_rect(col, w * 0.5 - kw * 0.5 - 8.0, kb_y, kw + 16.0, kb_h, [0.04, 0.05, 0.05, 0.78]);
            self.push_text(col, w * 0.5 - kw * 0.5, kb_y + (kb_h - 7.0 * kb_scale) * 0.5, kb_scale, &disp, kc);
        }
        // Non-clobbering Stacked Assist Banner (always shows rapid kill+assist chains & post-death assists; yields to urgent blast warnings on compact viewports!)
        let suppress_assist_for_bw = w < 920.0 && h < 460.0 && active_bw.is_some() && kb_visible;
        if !is_spec && !suppress_assist_for_bw && world.assist_banner_timer > 0.0 && !world.assist_banner_text.is_empty() {
            let max_aw = (w - 36.0).max(60.0);
            let chars = world.assist_banner_text.chars().count().max(1) as f32;
            let ab_scale = 1.45f32.min(max_aw / (chars * 6.0)).max(0.7);
            let max_chars = (max_aw / (6.0 * ab_scale)).floor().max(8.0) as usize;
            let disp: String = world.assist_banner_text.chars().take(max_chars).collect();
            let aw = disp.chars().count().max(1) as f32 * 6.0 * ab_scale;
            let ab_h = 20.0 * kb_hs;
            let toast_floor = if world.toast_timer > 0.0 && !world.toast_text.is_empty() { 92.0 } else { 16.0 };
            let ab_y = if kb_visible {
                (kb_y - ab_h - 4.0 * kb_hs).max(toast_floor)
            } else {
                kb_y.max(toast_floor)
            };
            self.push_rect(bg, w * 0.5 - aw * 0.5 - 7.0, ab_y, aw + 14.0, ab_h, [0.04, 0.08, 0.06, 0.78]);
            self.push_text_shadowed(col, w * 0.5 - aw * 0.5, ab_y + (ab_h - 7.0 * ab_scale) * 0.5, ab_scale, &disp, [0.56, 0.96, 0.72, 1.0]);
        }

        // Toast Banner (Squad Order, Tent Resupply, Class Queued, Intel Alerts; constrained clear of top-right minimap!)
        if world.toast_timer > 0.0 && !world.toast_text.is_empty() {
            let max_tw = if w >= 860.0 {
                (w - (mm_sz + 32.0) * 2.0).max(120.0)
            } else {
                (mm_x - 32.0).max(60.0)
            };
            let toast_cx = if w >= 860.0 { w * 0.5 } else { (mm_x - 10.0) * 0.5 };
            let chars = world.toast_text.chars().count().max(1) as f32;
            let t_scale = (1.5f32).min(max_tw / (chars * 6.0)).max(0.65);
            let max_chars = (max_tw / (6.0 * t_scale)).floor().max(8.0) as usize;
            let disp: String = world.toast_text.chars().take(max_chars).collect();
            let tw = disp.chars().count().max(1) as f32 * 6.0 * t_scale;
            let toast_y = 64.0;
            self.push_rect(bg, toast_cx - tw * 0.5 - 10.0, toast_y, tw + 20.0, 24.0, [0.06, 0.08, 0.09, 0.80]);
            self.push_text(col, toast_cx - tw * 0.5, toast_y + 6.0, t_scale, &disp, [0.98, 0.86, 0.42, 1.0]);
        }

        // Actual occupied top edge of bottom HUD so compact objective / intel banners never collide with Block palette or TNT pill!
        let hud_hs = (w / 760.0).min(1.0).max(0.45);
        let bottom_hud_top = if is_spec {
            h - 90.0 * hud_hs
        } else if p.alive {
            let mut top = match p.tool {
                ToolSlot::Block => h - 130.0 * hud_hs,
                ToolSlot::Weapon => h - 110.0 * hud_hs,
                _ => h - 92.0 * hud_hs,
            };
            if world.player_armed_satchels() > 0 {
                top -= 22.0 * hud_hs;
            }
            top
        } else {
            h - 78.0 * hud_hs
        };

        // Live On-Point Objective Capture Progress Bar (Frontline Sectors / KOTH Hill)
        if let Some(oz) = world.active_objective_zone() {
            let name = if oz.is_hill { "THE HILL".to_string() } else { format!("SECTOR {}", oz.label) };
            let cap_thr = if oz.is_hill { 0.90f32 } else { 0.95f32 };
            let pct = (oz.progress.abs().clamp(0.0, 1.0) * 100.0).round() as u32;
            let (status_txt, accent) = if oz.contested {
                let pulse = 0.42 + 0.14 * (world.time * 8.0).sin().abs();
                (format!("CONTESTED  {name}  ({}V{})", oz.blue_in, oz.green_in), [1.0, pulse, 0.22, 1.0])
            } else if oz.blue_in > oz.green_in && oz.owner != Some(Team::Blue) {
                let verb = if oz.progress < 0.0 { "NEUTRALIZING" } else { "CAPTURING" };
                (format!("{verb}  {name}  {pct}%"), [0.48, 0.82, 1.0, 1.0])
            } else if oz.green_in > oz.blue_in && oz.owner != Some(Team::Green) {
                let verb = if oz.progress > 0.0 { "NEUTRALIZING" } else { "CAPTURING" };
                (format!("{verb}  {name}  {pct}%"), [0.46, 0.94, 0.52, 1.0])
            } else if oz.owner == Some(Team::Blue) && oz.progress >= cap_thr {
                (format!("SECURED  {name}  [BLUE]"), [0.42, 0.78, 1.0, 1.0])
            } else if oz.owner == Some(Team::Green) && oz.progress <= -cap_thr {
                (format!("SECURED  {name}  [GREEN]"), [0.42, 0.94, 0.48, 1.0])
            } else {
                (format!("{name}  {pct}%"), [0.92, 0.88, 0.72, 1.0])
            };
            let max_w = (w - 20.0).max(40.0);
            let min_w = 264.0f32.min(max_w);
            let oz_w = (status_txt.len() as f32 * 8.4 + 24.0).max(min_w).min(max_w);
            let oz_x = w * 0.5 - oz_w * 0.5;
            // On compact/narrow viewports (<920w or <440h), dock cleanly above actual bottom HUD bounds
            let oz_y = if w >= 920.0 && h >= 440.0 {
                96.0
            } else {
                (bottom_hud_top - 40.0).max(16.0)
            };
            self.push_rect(bg, oz_x, oz_y, oz_w, 32.0, [0.05, 0.06, 0.08, 0.82]);
            self.push_rect(col, oz_x, oz_y, oz_w, 1.5, accent);
            let txt_scale = (1.35f32).min(((oz_w - 16.0) / (status_txt.len().max(1) as f32 * 6.0)).max(0.5));
            let txt_w = status_txt.len() as f32 * 6.0 * txt_scale;
            self.push_text(col, w * 0.5 - txt_w * 0.5, oz_y + 5.0, txt_scale, &status_txt, accent);
            let track_x = oz_x + 12.0;
            let track_w = (oz_w - 24.0).max(16.0);
            let bar_col = if oz.progress >= 0.0 { [0.24, 0.64, 1.0, 0.96] } else { [0.28, 0.86, 0.36, 0.96] };
            self.push_rect(bg, track_x, oz_y + 21.0, track_w, 6.0, [0.16, 0.18, 0.20, 0.92]);
            self.push_rect(col, track_x, oz_y + 21.0, track_w * oz.progress.abs().clamp(0.0, 1.0), 6.0, bar_col);
        }

        // Carrying Enemy Intel Return-to-Base Banner (CTF)
        if world.mode == GameMode::IntelCtf && !is_spec && p.alive && world.intels.iter().any(|it| it.carrier_id == Some(0)) {
            let ret = world.carrier_return_target(p.team, p.body.pos);
            let dist = p.body.pos.distance(ret);
            let banner = format!("CARRYING INTEL - RETURN TO BASE ({:.0}M)", dist);
            let max_w = (w - 20.0).max(40.0);
            let inner_w = (max_w - 20.0).max(16.0);
            let chars = banner.chars().count().max(1) as f32;
            let b_scale = (1.35f32).min(inner_w / (chars * 6.0)).max(0.65);
            let b_max = (inner_w / (6.0 * b_scale)).floor().max(8.0) as usize;
            let disp: String = banner.chars().take(b_max).collect();
            let txt_w = disp.chars().count().max(1) as f32 * 6.0 * b_scale;
            let bw = (txt_w + 20.0).min(max_w);
            let hs_local = (w / 760.0).min(1.0).max(0.45);
            let bh = 26.0 * hs_local;
            let by = if w >= 920.0 && h >= 440.0 {
                96.0
            } else {
                (bottom_hud_top - bh - 10.0).max(16.0)
            };
            let pulse = 0.82 + 0.14 * (world.time * 7.0).sin().abs();
            let accent = [1.0, pulse, 0.26, 1.0];
            self.push_rect(bg, w * 0.5 - bw * 0.5, by, bw, bh, [0.16, 0.12, 0.03, 0.88]);
            self.push_rect(col, w * 0.5 - bw * 0.5, by, bw, 1.5, accent);
            self.push_text(col, w * 0.5 - txt_w * 0.5, by + (bh - 7.0 * b_scale) * 0.5, b_scale, &disp, accent);
        }

        // Reload Progress Bar / Grenade Cook Fuse Bar below crosshair
        if p.reload_timer > 0.0 && p.reload_total > 0.01 {
            let frac = 1.0 - (p.reload_timer / p.reload_total).clamp(0.0, 1.0);
            self.push_rect(col, w * 0.5 - 64.0, h * 0.5 + 32.0, 128.0, 8.0, [0.06, 0.07, 0.07, 0.78]);
            self.push_rect(col, w * 0.5 - 62.0, h * 0.5 + 34.0, 124.0 * frac, 4.0, [0.96, 0.82, 0.30, 1.0]);
        } else if p.cooking_grenade {
            let frac = (p.grenade_fuse / 3.0).clamp(0.0, 1.0);
            let fc = if frac < 0.35 { [1.0, 0.28, 0.20, 1.0] } else { [0.96, 0.72, 0.24, 1.0] };
            self.push_rect(col, w * 0.5 - 64.0, h * 0.5 + 32.0, 128.0, 8.0, [0.06, 0.07, 0.07, 0.78]);
            self.push_rect(col, w * 0.5 - 62.0, h * 0.5 + 34.0, 124.0 * frac, 4.0, fc);
        } else if !sniper_scoped && active_bw.is_none() {
            if let Some(prompt) = world.player_ammo_prompt() {
                use crate::sim::world::AmmoPromptKind;
                let (txt, bg_col, fg_col) = match prompt {
                    AmmoPromptKind::OutOfAmmo => {
                        let s = if w >= 520.0 { "OUT OF AMMO - VISIT TENT / CRATE" } else { "OUT OF AMMO" };
                        let p_r = 0.24 + 0.18 * (world.time * 10.0).sin().abs();
                        (s.to_string(), [0.24, 0.04, 0.04, 0.86], [1.0, p_r, 0.20, 1.0])
                    }
                    AmmoPromptKind::ReloadNeeded => {
                        let p_g = 0.78 + 0.16 * (world.time * 8.0).sin().abs();
                        ("[R] RELOAD".to_string(), [0.18, 0.13, 0.03, 0.84], [1.0, p_g, 0.24, 1.0])
                    }
                    AmmoPromptKind::LowAmmo(m, has_res) => {
                        let s = if has_res {
                            format!("LOW AMMO ({m})  [R]")
                        } else {
                            format!("LOW AMMO ({m}) - RESUPPLY")
                        };
                        (s, [0.06, 0.07, 0.08, 0.78], [0.98, 0.76, 0.28, 0.96])
                    }
                };
                let max_pw = (w - 28.0).max(40.0);
                let inner_pw = (max_pw - 14.0).max(16.0);
                let chars = txt.chars().count().max(1) as f32;
                let p_scale = (1.25f32).min(inner_pw / (chars * 6.0)).max(0.65);
                let p_max = (inner_pw / (6.0 * p_scale)).floor().max(8.0) as usize;
                let disp: String = txt.chars().take(p_max).collect();
                let tw = disp.chars().count().max(1) as f32 * 6.0 * p_scale;
                let rw = (tw + 14.0).min(max_pw);
                let py = h * 0.5 + 30.0;
                self.push_rect(bg, w * 0.5 - rw * 0.5, py, rw, 17.0, bg_col);
                self.push_text(col, w * 0.5 - tw * 0.5, py + (17.0 - 7.0 * p_scale) * 0.5, p_scale, &disp, fg_col);
            }
        }

        // Crosshair Target IFF Pill (ally callsign/HP, enemy callsign/range, [INTEL] tag)
        let busy_bar_active = (p.reload_timer > 0.0 && p.reload_total > 0.01) || p.cooking_grenade;
        if let Some(ref ct) = xhair_target {
            if !(active_bw.is_some() && busy_bar_active) {
            let iff_y = if busy_bar_active {
                h * 0.5 + 46.0
            } else if !sniper_scoped && active_bw.is_none() && world.player_ammo_prompt().is_some() {
                h * 0.5 + 58.0
            } else {
                h * 0.5 + 28.0
            };
            let intel_tag = if ct.carrying_intel { " [INTEL]" } else { "" };
            let (label, fg_col) = if ct.is_ally {
                let c = if ct.team == Team::Blue { [0.46, 0.82, 1.0, 0.98] } else { [0.46, 0.96, 0.54, 0.98] };
                (format!("{}  {:.0}HP{}", ct.name, ct.hp.ceil(), intel_tag), c)
            } else {
                (format!("{}  {:.0}M{}", ct.name, ct.dist.round(), intel_tag), [1.0, 0.36, 0.28, 0.98])
            };
            let max_iw = (w - 28.0).max(40.0);
            let inner_iw = (max_iw - 14.0).max(16.0);
            let chars = label.chars().count().max(1) as f32;
            let i_scale = (1.2f32).min(inner_iw / (chars * 6.0)).max(0.65);
            let i_max = (inner_iw / (6.0 * i_scale)).floor().max(8.0) as usize;
            let disp: String = label.chars().take(i_max).collect();
            let tw = disp.chars().count().max(1) as f32 * 6.0 * i_scale;
            let rw = (tw + 14.0).min(max_iw);
            self.push_rect(bg, w * 0.5 - rw * 0.5, iff_y, rw, 16.0, [0.04, 0.05, 0.06, 0.76]);
            self.push_text(col, w * 0.5 - tw * 0.5, iff_y + (16.0 - 7.0 * i_scale) * 0.5, i_scale, &disp, fg_col);
            }
        }
        // Live 3D Block-Line Cost Readout while dragging RMB line with Block tool (clears compact objective banner!)
        if let Some((line_cnt, affordable)) = world.player_block_line_preview() {
            let lc_y = if xhair_target.is_some() { h * 0.5 + 48.0 } else { h * 0.5 + 24.0 };
            let compact_oz_clash = (w < 920.0 || h < 440.0)
                && world.active_objective_zone().is_some()
                && lc_y + 12.0 > (bottom_hud_top - 40.0).max(16.0);
            if !compact_oz_clash {
                let lc_txt = format!("LINE: {line_cnt} BLK");
                let lc_scale = 1.25f32;
                let lc_w = lc_txt.len() as f32 * 6.0 * lc_scale;
                let lc_col = if affordable { [0.98, 0.92, 0.48, 1.0] } else { [1.0, 0.32, 0.24, 1.0] };
                self.push_text_shadowed(col, w * 0.5 - lc_w * 0.5, lc_y, lc_scale, &lc_txt, lc_col);
            }
        }

        // Bottom-Left Frameless AoS 0.75 Squad Radio / Chat Feed & Status Line
        let hs = (w / 760.0).min(1.0).max(0.45);
        let streak_info = if !is_spec && p.alive && p.kill_streak >= 2 {
            let (sl, s_bg, s_fg) = if p.kill_streak >= 10 {
                (format!("UNSTOPPABLE: {}", p.kill_streak), [0.28, 0.06, 0.04, 0.78], [1.0, 0.34, 0.22, 1.0])
            } else if p.kill_streak >= 5 {
                (format!("SPREE: {}", p.kill_streak), [0.24, 0.11, 0.03, 0.74], [1.0, 0.62, 0.20, 1.0])
            } else {
                (format!("STREAK: {}", p.kill_streak), [0.18, 0.14, 0.04, 0.70], [1.0, 0.84, 0.30, 1.0])
            };
            let sw = sl.len() as f32 * 6.0 * 1.25 * hs + 14.0 * hs;
            Some((sl, s_bg, s_fg, sw))
        } else {
            None
        };
        let radio_base = if is_spec { 92.0 } else { 46.0 };
        let max_radio_w = (w * 0.5 - 64.0 * hs).max(100.0);
        for (i, re) in world.radio_feed.iter().enumerate() {
            let ry = h - (radio_base + i as f32 * 18.0) * hs;
            let chars = re.text.chars().count().max(1) as f32;
            let r_scale = (1.3 * hs).min(max_radio_w / (chars * 6.0)).max(0.65);
            let r_max = (max_radio_w / (6.0 * r_scale)).floor().max(8.0) as usize;
            let disp: String = re.text.chars().take(r_max).collect();
            self.push_text_shadowed(col, 14.0 * hs, ry, r_scale, &disp, [0.76, 0.92, 1.0, 0.98]);
        }

        // Bottom-Left Status / Spectator Card — AND Iconic Bottom-Center AoS 0.75 Giant Health Number!
        if is_spec {
            if let Some(sf) = world.spectator_follow_hud() {
                let name = &world.entities[sf.entity_id].name;
                let team_accent = if sf.team == Team::Blue {
                    [0.30, 0.70, 1.0, 1.0]
                } else {
                    [0.34, 0.90, 0.44, 1.0]
                };
                let cx = 14.0 * hs;
                let avail_w = (w - cx * 2.0).max(20.0);
                let card_w = (368.0 * hs).min(avail_w);
                let card_h = 64.0 * hs;
                let cy = h - 78.0 * hs;
                self.push_rect(bg, cx, cy, card_w, card_h, [0.05, 0.06, 0.08, 0.82]);
                self.push_rect(col, cx, cy, 4.0 * hs, card_h, team_accent);
                let inner_w = (card_w - 20.0 * hs).max(12.0);

                // Row 1: [TEAM] CALLSIGN  |  WEAPON MAG/RESERVE
                let row1 = format!("[{}] {}  |  {} {}/{}", sf.team.name(), name, sf.weapon.short_name(), sf.mag, sf.reserve);
                let r1_chars = row1.chars().count().max(1) as f32;
                let r1_scale = (1.35 * hs).min(inner_w / (r1_chars * 6.0)).max(0.65);
                let r1_max = (inner_w / (6.0 * r1_scale)).floor().max(8.0) as usize;
                let r1_disp: String = row1.chars().take(r1_max).collect();
                self.push_text(col, cx + 10.0 * hs, cy + 8.0 * hs, r1_scale, &r1_disp, team_accent);

                // Row 2: HP + proportional health bar
                let hp_lbl = format!("HP {:3.0}", sf.hp.max(0.0));
                self.push_text(col, cx + 10.0 * hs, cy + 28.0 * hs, 1.25 * hs, &hp_lbl, [0.96, 0.94, 0.86, 1.0]);
                let bar_w = (card_w - 114.0 * hs).max(20.0);
                let bar_col = if sf.hp <= 30.0 { [0.94, 0.26, 0.20, 1.0] } else { [0.30, 0.86, 0.36, 1.0] };
                self.push_rect(bg, cx + 96.0 * hs, cy + 29.0 * hs, bar_w, 10.0 * hs, [0.16, 0.18, 0.20, 0.92]);
                self.push_rect(col, cx + 96.0 * hs, cy + 29.0 * hs, bar_w * (sf.hp.max(0.0) / 100.0).clamp(0.0, 1.0), 10.0 * hs, bar_col);

                // Row 3: K/A/D (+ streak if >=2) | F: NEXT
                let streak_part = if sf.kill_streak >= 2 { format!("  STK:{}", sf.kill_streak) } else { String::new() };
                let row3 = format!("K:{} A:{} D:{}{}  |  F: NEXT", sf.kills, sf.assists, sf.deaths, streak_part);
                let r3_chars = row3.chars().count().max(1) as f32;
                let r3_scale = (1.15 * hs).min(inner_w / (r3_chars * 6.0)).max(0.65);
                let r3_max = (inner_w / (6.0 * r3_scale)).floor().max(8.0) as usize;
                let r3_disp: String = row3.chars().take(r3_max).collect();
                self.push_text(col, cx + 10.0 * hs, cy + 46.0 * hs, r3_scale, &r3_disp, [0.84, 0.88, 0.92, 0.98]);
            } else {
                let cx = 14.0 * hs;
                let max_sw = (w - cx * 2.0).max(20.0);
                let inner_w = (max_sw - 20.0 * hs).max(12.0);
                let spec_lbl = if inner_w < 190.0 {
                    "FLY | F: FOLLOW"
                } else {
                    "SPECTATOR  |  WASD/SPACE/C: FLY  |  F: FOLLOW"
                };
                let s_chars = spec_lbl.chars().count().max(1) as f32;
                let s_scale = (1.35 * hs).min(inner_w / (s_chars * 6.0)).max(0.65);
                let s_max = (inner_w / (6.0 * s_scale)).floor().max(8.0) as usize;
                let s_disp: String = spec_lbl.chars().take(s_max).collect();
                let sw = (s_disp.chars().count().max(1) as f32 * 6.0 * s_scale + 20.0 * hs).min(max_sw);
                self.push_rect(col, cx, h - 54.0 * hs, sw, 40.0 * hs, [0.05, 0.06, 0.08, 0.78]);
                self.push_text(col, cx + 10.0 * hs, h - 38.0 * hs, s_scale, &s_disp, [0.76, 0.90, 1.0, 1.0]);
            }
        } else {
            // Compact frameless bottom-left squad order & K/A/D info line
            let sq_txt = format!("SQUAD: {} [V]  |  K:{} A:{} D:{}", world.squad_order.label(world.mode), p.kills, p.assists, p.deaths);
            self.push_text_shadowed(col, 14.0 * hs, h - 22.0 * hs, 1.2 * hs, &sq_txt, [0.72, 0.90, 1.0, 0.96]);

            // Iconic frameless Bottom-Center Ace of Spades 0.75 Health Number + crisp red medical cross (+)
            if p.alive {
                let hp_int = p.hp.max(0.0).ceil() as i32;
                let hp_txt = format!("{hp_int}");
                let hp_scale = 3.8 * hs;
                let hp_w = hp_txt.len() as f32 * 6.0 * hp_scale;
                let cross_sz = 14.0 * hs;
                let arm_t = 4.0 * hs;
                let gap = 10.0 * hs;
                let group_w = cross_sz + gap + hp_w;
                let gx = w * 0.5 - group_w * 0.5;
                let hp_y = h - 44.0 * hs;
                let cy_cross = hp_y + 3.5 * hp_scale;
                let cx_cross = gx + cross_sz * 0.5;
                let ol = [0.02, 0.02, 0.03, 0.88];
                self.push_rect(col, cx_cross - cross_sz * 0.5 - 1.0, cy_cross - arm_t * 0.5 - 1.0, cross_sz + 2.0, arm_t + 2.0, ol);
                self.push_rect(col, cx_cross - arm_t * 0.5 - 1.0, cy_cross - cross_sz * 0.5 - 1.0, arm_t + 2.0, cross_sz + 2.0, ol);
                self.push_rect(col, cx_cross - cross_sz * 0.5, cy_cross - arm_t * 0.5, cross_sz, arm_t, [0.96, 0.24, 0.20, 0.96]);
                self.push_rect(col, cx_cross - arm_t * 0.5, cy_cross - cross_sz * 0.5, arm_t, cross_sz, [0.96, 0.24, 0.20, 0.96]);
                let hp_col = if p.hp <= 30.0 {
                    [1.0, 0.22 + 0.14 * (world.time * 9.0).sin().abs(), 0.18, 1.0]
                } else {
                    [0.98, 0.97, 0.90, 1.0]
                };
                self.push_text_shadowed(col, gx + cross_sz + gap, hp_y, hp_scale, &hp_txt, hp_col);
            }
        }
        if let Some((sl, s_bg, s_fg, sw)) = streak_info {
            let sx = w * 0.5 - sw * 0.5;
            let sy = h - 72.0 * hs;
            self.push_rect(bg, sx, sy, sw, 19.0 * hs, s_bg);
            self.push_text_shadowed(col, sx + 7.0 * hs, sy + 4.5 * hs, 1.25 * hs, &sl, s_fg);
        }

        // Bottom-Right Authentic Ace of Spades 0.75 Counter + 16-Color Block Palette + Slim Frameless Tool Strip
        if !is_spec {
            let rx = w - 18.0 * hs;
            let blk_txt = if world.config.unlimited_blocks { "INF".to_string() } else { p.blocks.to_string() };
            let aos_yellow = [0.98, 0.92, 0.48, 1.0];
            let aos_red = [1.0, 0.30, 0.22, 1.0];
            let aos_amber = [1.0, 0.76, 0.24, 1.0];
            let (big_txt, sub_txt, big_col) = match p.tool {
                ToolSlot::Weapon => if p.reload_timer > 0.0 {
                    ("RELOAD".to_string(), p.weapon.name().to_uppercase(), aos_amber)
                } else {
                    (format!("{}/{}", p.mag, p.reserve), p.weapon.name().to_uppercase(), if p.mag == 0 { aos_red } else { aos_yellow })
                },
                ToolSlot::Block => (
                    blk_txt,
                    "BLOCKS  [Q/E COLOR | RMB LINE]".to_string(),
                    if !world.config.unlimited_blocks && p.blocks == 0 { aos_red } else { aos_yellow },
                ),
                ToolSlot::Spade => (blk_txt, "SPADE  [LMB DIG | RMB 3-HIGH]".to_string(), aos_yellow),
                ToolSlot::Grenade => (
                    format!("{} / {}", p.grenades, p.smokes),
                    "FRAG / SMOKE".to_string(),
                    if p.grenades == 0 && p.smokes == 0 { aos_red } else { aos_yellow },
                ),
                ToolSlot::Satchel => {
                    let armed = world.player_armed_satchels();
                    let s = if armed > 0 {
                        format!("SATCHEL TNT ({armed} ARMED)  [RMB/G DET]")
                    } else {
                        "SATCHEL TNT  [RMB/G DETONATE]".to_string()
                    };
                    (format!("{}", p.satchels), s, aos_yellow)
                }
                ToolSlot::Artillery => (
                    if world.player_artillery_cd <= 0.0 { "RDY".to_string() } else { format!("{:.0}S", world.player_artillery_cd.ceil()) },
                    "ARTILLERY RADIO".to_string(),
                    aos_yellow,
                ),
            };

            // Slim frameless 1-row tool strip right along bottom edge
            let slots = [
                (ToolSlot::Spade, "1 SPD"),
                (ToolSlot::Block, "2 BLK"),
                (ToolSlot::Weapon, "3 GUN"),
                (ToolSlot::Grenade, "4 GRN"),
                (ToolSlot::Satchel, "5 TNT"),
                (ToolSlot::Artillery, "6 ART"),
            ];
            let slot_scale = 1.15 * hs;
            let slot_w = 40.0 * hs;
            let slot_gap = 8.0 * hs;
            let strip_w = slots.len() as f32 * slot_w + (slots.len() as f32 - 1.0) * slot_gap;
            let strip_x0 = rx - strip_w;
            let strip_y = h - 18.0 * hs;
            for (idx, (slot, lbl)) in slots.iter().enumerate() {
                let sx = strip_x0 + idx as f32 * (slot_w + slot_gap);
                let active = p.tool == *slot;
                let sc = if active { [1.0, 0.92, 0.42, 1.0] } else { [0.84, 0.86, 0.82, 0.78] };
                self.push_text_shadowed(col, sx, strip_y, slot_scale, lbl, sc);
                if active {
                    self.push_rect(col, sx, strip_y + 9.5 * hs, lbl.len() as f32 * 6.0 * slot_scale, 2.0 * hs, [1.0, 0.92, 0.42, 0.96]);
                }
            }

            // Huge bold right-aligned AoS 0.75 pale-yellow primary counter
            let num_scale = 3.4 * hs;
            let big_w = big_txt.len() as f32 * 6.0 * num_scale;
            self.push_text_shadowed(col, rx - big_w, h - 52.0 * hs, num_scale, &big_txt, big_col);

            // Classic AoS 0.75 visual magazine bullet pips above the weapon counter!
            let (sub_y, weap_ability_y) = if p.alive && p.tool == ToolSlot::Weapon {
                let mag_max = p.weapon.stats().mag_size as usize;
                let mag_cur = (p.mag as usize).min(mag_max);
                let pip_base_y = h - 68.0 * hs;
                let low_thr = (mag_max / 5).max(2);
                let low_mag = mag_cur > 0 && mag_cur <= low_thr;
                let live_col = if low_mag { [1.0, 0.30, 0.22, 0.98] } else { [0.98, 0.86, 0.34, 0.96] };
                let spent_col = [0.16, 0.18, 0.20, 0.55];
                if mag_max <= 10 {
                    let (pw, ph, pg) = (5.0 * hs, 11.0 * hs, 3.0 * hs);
                    let row_w = mag_max as f32 * pw + (mag_max.saturating_sub(1)) as f32 * pg;
                    let x0 = rx - row_w;
                    self.push_rect(bg, x0 - 2.0 * hs, pip_base_y - 1.5 * hs, row_w + 4.0 * hs, ph + 3.0 * hs, [0.02, 0.02, 0.03, 0.62]);
                    for idx in 0..mag_max {
                        let c = if idx < mag_cur { live_col } else { spent_col };
                        self.push_rect(col, x0 + idx as f32 * (pw + pg), pip_base_y, pw, ph, c);
                    }
                    (h - 84.0 * hs, h - 102.0 * hs)
                } else if mag_max <= 30 {
                    let (pw, ph, pg) = (3.0 * hs, 9.0 * hs, 1.5 * hs);
                    let row_w = mag_max as f32 * pw + (mag_max.saturating_sub(1)) as f32 * pg;
                    let x0 = rx - row_w;
                    self.push_rect(bg, x0 - 2.0 * hs, pip_base_y - 1.5 * hs, row_w + 4.0 * hs, ph + 3.0 * hs, [0.02, 0.02, 0.03, 0.62]);
                    for idx in 0..mag_max {
                        let c = if idx < mag_cur { live_col } else { spent_col };
                        self.push_rect(col, x0 + idx as f32 * (pw + pg), pip_base_y, pw, ph, c);
                    }
                    (h - 84.0 * hs, h - 102.0 * hs)
                } else {
                    let (pw, ph, pg, rg) = (3.0 * hs, 5.5 * hs, 1.5 * hs, 2.0 * hs);
                    let cols = 20usize;
                    let rows = (mag_max + cols - 1) / cols;
                    let row_w = cols as f32 * pw + (cols - 1) as f32 * pg;
                    let tot_h = rows as f32 * ph + (rows.saturating_sub(1)) as f32 * rg;
                    let x0 = rx - row_w;
                    let y0 = pip_base_y - 2.0 * hs;
                    self.push_rect(bg, x0 - 2.0 * hs, y0 - 1.5 * hs, row_w + 4.0 * hs, tot_h + 3.0 * hs, [0.02, 0.02, 0.03, 0.62]);
                    for idx in 0..mag_max {
                        let r = idx / cols;
                        let cl = idx % cols;
                        let c = if idx < mag_cur { live_col } else { spent_col };
                        self.push_rect(col, x0 + cl as f32 * (pw + pg), y0 + r as f32 * (ph + rg), pw, ph, c);
                    }
                    (h - 88.0 * hs, h - 106.0 * hs)
                }
            } else {
                (h - 68.0 * hs, h - 86.0 * hs)
            };

            // Crisp right-aligned subtitle directly above counter / bullet pips
            let sub_scale = 1.15 * hs;
            let sub_w = sub_txt.chars().count() as f32 * 6.0 * sub_scale;
            self.push_text_shadowed(col, rx - sub_w, sub_y, sub_scale, &sub_txt, [0.92, 0.92, 0.84, 0.96]);

            // Iconic Ace of Spades 0.75 16-Color Block Palette Grid (8x2) when holding Block tool
            let ability_y = if p.tool == ToolSlot::Block {
                let pal_cell = 14.0 * hs;
                let pal_gap = 2.0 * hs;
                let pal_w = 8.0 * pal_cell + 7.0 * pal_gap;
                let pal_h = 2.0 * pal_cell + pal_gap;
                let pal_x = rx - pal_w;
                let pal_y = h - 108.0 * hs;
                self.push_rect(bg, pal_x - 2.0 * hs, pal_y - 2.0 * hs, pal_w + 4.0 * hs, pal_h + 4.0 * hs, [0.03, 0.03, 0.04, 0.78]);
                let mut selected_xy: Option<(f32, f32)> = None;
                for (i, rgb) in BLOCK_PALETTE.iter().enumerate() {
                    let gx = pal_x + (i % 8) as f32 * (pal_cell + pal_gap);
                    let gy = pal_y + (i / 8) as f32 * (pal_cell + pal_gap);
                    let sw_col = [rgb[0] as f32 / 255.0, rgb[1] as f32 / 255.0, rgb[2] as f32 / 255.0, 1.0];
                    self.push_rect(col, gx, gy, pal_cell, pal_cell, sw_col);
                    if *rgb == p.block_color {
                        selected_xy = Some((gx, gy));
                    }
                }
                // Render active selection border in a second pass so neighboring swatches never overwrite it!
                if let Some((gx, gy)) = selected_xy {
                    let b = (1.5 * hs).max(1.0);
                    self.push_rect(col, gx - b, gy - b, pal_cell + b * 2.0, b, [1.0, 1.0, 1.0, 1.0]);
                    self.push_rect(col, gx - b, gy + pal_cell, pal_cell + b * 2.0, b, [1.0, 1.0, 1.0, 1.0]);
                    self.push_rect(col, gx - b, gy, b, pal_cell, [1.0, 1.0, 1.0, 1.0]);
                    self.push_rect(col, gx + pal_cell, gy, b, pal_cell, [1.0, 1.0, 1.0, 1.0]);
                }
                // Active color preview swatch (shows eyedropped custom terrain colors cleanly!)
                let prev_sz = 26.0 * hs;
                let prev_x = pal_x - prev_sz - 6.0 * hs;
                let prev_y = pal_y + (pal_h - prev_sz) * 0.5;
                let bc = [p.block_color[0] as f32 / 255.0, p.block_color[1] as f32 / 255.0, p.block_color[2] as f32 / 255.0, 1.0];
                self.push_rect(col, prev_x - 1.5 * hs, prev_y - 1.5 * hs, prev_sz + 3.0 * hs, prev_sz + 3.0 * hs, [1.0, 1.0, 1.0, 0.96]);
                self.push_rect(col, prev_x, prev_y, prev_sz, prev_sz, bc);
                h - 126.0 * hs
            } else {
                weap_ability_y
            };

            // Compact frameless ability readiness line ([6] ART, [H] SUP, [B] BAR)
            if p.alive {
                let (art_lbl, art_col) = if world.player_artillery_cd <= 0.0 {
                    ("[6] ART:RDY".to_string(), [0.98, 0.78, 0.30, 1.0])
                } else {
                    (format!("[6] ART:{:.0}S", world.player_artillery_cd.ceil()), [0.74, 0.78, 0.80, 0.88])
                };
                let (sup_lbl, sup_col) = if world.player_supply_cd <= 0.0 {
                    ("[H] SUP:RDY".to_string(), [0.50, 0.96, 0.58, 1.0])
                } else {
                    (format!("[H] SUP:{:.0}S", world.player_supply_cd.ceil()), [0.74, 0.78, 0.80, 0.88])
                };
                let (bar_lbl, bar_col) = if !world.config.unlimited_blocks && p.blocks == 0 {
                    ("[B] BAR:0".to_string(), [0.92, 0.44, 0.36, 0.92])
                } else if world.player_barricade_cd <= 0.0 {
                    ("[B] BAR:RDY".to_string(), [0.68, 0.86, 0.98, 1.0])
                } else {
                    (format!("[B] BAR:{:.0}S", world.player_barricade_cd.ceil()), [0.74, 0.78, 0.80, 0.88])
                };
                let ab_scale = 1.1 * hs;
                let ab_gap = 10.0 * hs;
                let w_bar = bar_lbl.len() as f32 * 6.0 * ab_scale;
                let w_sup = sup_lbl.len() as f32 * 6.0 * ab_scale;
                let w_art = art_lbl.len() as f32 * 6.0 * ab_scale;
                self.push_text_shadowed(col, rx - w_bar, ability_y, ab_scale, &bar_lbl, bar_col);
                self.push_text_shadowed(col, rx - w_bar - ab_gap - w_sup, ability_y, ab_scale, &sup_lbl, sup_col);
                self.push_text_shadowed(col, rx - w_bar - ab_gap * 2.0 - w_sup - w_art, ability_y, ab_scale, &art_lbl, art_col);

                let armed_tnt = world.player_armed_satchels();
                if armed_tnt > 0 {
                    let tnt_lbl = if w >= 860.0 {
                        format!("[G] DETONATE x{armed_tnt}")
                    } else {
                        format!("[G] TNT x{armed_tnt}")
                    };
                    let tnt_w = (tnt_lbl.chars().count() as f32 * 6.0 * 1.15 + 14.0) * hs;
                    let tnt_x = rx - tnt_w;
                    let tnt_y = ability_y - 22.0 * hs;
                    let g = 0.56 + 0.24 * (world.time * 8.0).sin().abs();
                    self.push_rect(bg, tnt_x, tnt_y, tnt_w, 18.0 * hs, [0.24, 0.09, 0.03, 0.86]);
                    self.push_rect(col, tnt_x, tnt_y, tnt_w, 1.5 * hs, [1.0, g, 0.18, 1.0]);
                    self.push_text_shadowed(col, tnt_x + 7.0 * hs, tnt_y + 5.0 * hs, 1.15 * hs, &tnt_lbl, [1.0, g, 0.18, 1.0]);
                }
            }
        }

        if !p.alive && world.config.player_team != PlayerTeamChoice::Spectator {
            if let Some(klbl) = world.death_banner_text() {
                let max_kw = (w - 40.0).max(60.0);
                let chars = klbl.chars().count().max(1) as f32;
                let k_scale = (1.45 * hs).min(max_kw / (chars * 6.0)).max(0.65);
                let max_chars = (max_kw / (6.0 * k_scale)).floor().max(8.0) as usize;
                let disp: String = klbl.chars().take(max_chars).collect();
                let txt_w = disp.chars().count().max(1) as f32 * 6.0 * k_scale;
                let kw = (txt_w + 22.0 * hs).min((w - 16.0).max(80.0));
                self.push_rect(col, w * 0.5 - kw * 0.5, h * 0.5 - 56.0 * hs, kw, 26.0 * hs, [0.16, 0.04, 0.04, 0.86]);
                self.push_text(col, w * 0.5 - txt_w * 0.5, h * 0.5 - 48.0 * hs, k_scale, &disp, [1.0, 0.82, 0.42, 1.0]);
            }
            let msg = format!("RESPAWNING IN {:.1}S...", p.respawn_timer.max(0.0));
            self.push_rect(col, w * 0.5 - 165.0 * hs, h * 0.5 - 24.0 * hs, 330.0 * hs, 48.0 * hs, [0.08, 0.04, 0.04, 0.84]);
            self.push_text(col, w * 0.5 - 126.0 * hs, h * 0.5 - 7.0 * hs, 2.0 * hs, &msg, [1.0, 0.42, 0.30, 1.0]);
        }
    }

    fn ndc(&self, px: f32, py: f32) -> [f32; 2] {
        [(px / self.width as f32) * 2.0 - 1.0, 1.0 - (py / self.height as f32) * 2.0]
    }

    fn push_rect(&self, out: &mut Vec<UiVertex>, x: f32, y: f32, rw: f32, rh: f32, color: [f32; 4]) {
        let p0 = self.ndc(x, y);
        let p1 = self.ndc(x + rw, y);
        let p2 = self.ndc(x + rw, y + rh);
        let p3 = self.ndc(x, y + rh);
        out.push(UiVertex { pos: p0, uv: [0.0, 0.0], color });
        out.push(UiVertex { pos: p1, uv: [1.0, 0.0], color });
        out.push(UiVertex { pos: p2, uv: [1.0, 1.0], color });
        out.push(UiVertex { pos: p0, uv: [0.0, 0.0], color });
        out.push(UiVertex { pos: p2, uv: [1.0, 1.0], color });
        out.push(UiVertex { pos: p3, uv: [0.0, 1.0], color });
    }

    #[allow(clippy::too_many_arguments)]
    fn push_tex_rect(&self, out: &mut Vec<UiVertex>, x: f32, y: f32, rw: f32, rh: f32, u0: f32, v0: f32, u1: f32, v1: f32, color: [f32; 4]) {
        let p0 = self.ndc(x, y);
        let p1 = self.ndc(x + rw, y);
        let p2 = self.ndc(x + rw, y + rh);
        let p3 = self.ndc(x, y + rh);
        out.push(UiVertex { pos: p0, uv: [u0, v0], color });
        out.push(UiVertex { pos: p1, uv: [u1, v0], color });
        out.push(UiVertex { pos: p2, uv: [u1, v1], color });
        out.push(UiVertex { pos: p0, uv: [u0, v0], color });
        out.push(UiVertex { pos: p2, uv: [u1, v1], color });
        out.push(UiVertex { pos: p3, uv: [u0, v1], color });
    }

    fn push_text(&self, out: &mut Vec<UiVertex>, x: f32, y: f32, scale: f32, text: &str, color: [f32; 4]) {
        // Keep each lit bitmap cell at least 1px wide/tall so sub-1.0 narrow-screen scales never drop strokes.
        let dot = scale.max(1.0);
        let mut cx = x;
        for ch in text.chars() {
            let g = glyph(ch);
            for (ry, row) in g.iter().enumerate() {
                for rx in 0..5 {
                    if (row >> (4 - rx)) & 1 == 1 {
                        self.push_rect(out, cx + rx as f32 * scale, y + ry as f32 * scale, dot, dot, color);
                    }
                }
            }
            cx += 6.0 * scale;
        }
    }

    fn push_text_shadowed(&self, out: &mut Vec<UiVertex>, x: f32, y: f32, scale: f32, text: &str, color: [f32; 4]) {
        let off = (scale * 0.75).clamp(1.0, 2.5);
        self.push_text(out, x + off, y + off, scale, text, [0.02, 0.02, 0.03, (color[3] * 0.88).clamp(0.0, 0.92)]);
        self.push_text(out, x, y, scale, text, color);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_to_image(&mut self, world: &mut GameWorld, cam_pos: Vec3, cam_yaw: f32, cam_pitch: f32, draw_vm: bool, draw_hud: bool) -> Vec<u8> {
        self.sync_world(world, CHUNKS_X * CHUNKS_Z);

        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("capture_tex"),
            size: wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.render_frame(&view, world, cam_pos, cam_yaw, cam_pitch, draw_vm, draw_hud);

        let bytes_per_row = ((self.width * 4 + 255) / 256) * 256;
        let read_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read_buf"),
            size: (bytes_per_row * self.height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("copy") });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &read_buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes_per_row), rows_per_image: Some(self.height) },
            },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
        );
        self.queue.submit(std::iter::once(enc.finish()));

        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();

        let data = slice.get_mapped_range();
        let mut out = vec![0u8; (self.width * self.height * 4) as usize];
        let is_bgra = matches!(self.format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
        for y in 0..self.height as usize {
            let src = &data[y * bytes_per_row as usize..y * bytes_per_row as usize + self.width as usize * 4];
            let dst = &mut out[y * self.width as usize * 4..(y + 1) * self.width as usize * 4];
            if is_bgra {
                for px in 0..self.width as usize {
                    dst[px * 4] = src[px * 4 + 2];
                    dst[px * 4 + 1] = src[px * 4 + 1];
                    dst[px * 4 + 2] = src[px * 4];
                    dst[px * 4 + 3] = 255;
                }
            } else {
                dst.copy_from_slice(src);
            }
        }
        drop(data);
        read_buf.unmap();
        out
    }
}
