//! OpenTrench — Custom Rust voxel engine faithful to classic Ace of Spades 0.75 / BuildandShoot
//! with huge 368-400m non-linear 512x512x64 .vxl battlefields, structural bridge collapse, trenches, & smart AI.

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--capture-screenshots") {
        let out_dir = args.get(pos + 1).cloned().unwrap_or_else(|| "screenshots".into());
        run_headless_capture(&out_dir);
        return;
    }

    opentrench::app::run_native();
}

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn run_headless_capture(out_dir: &str) {
    use std::path::PathBuf;
    use glam::Vec3;
    use opentrench::render::renderer::Renderer;
    use opentrench::sim::weapons::{ToolSlot, WeaponKind, BLOCK_PALETTE};
    use opentrench::sim::world::{GameMode, GameWorld, InputState, ScreenState, TimeOfDay, WeatherKind};
    use opentrench::vxl::mapgen::MapKind;

    let dir = PathBuf::from(out_dir);
    std::fs::create_dir_all(&dir).expect("create screenshot dir");

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))
    .or_else(|| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            force_fallback_adapter: true,
            compatible_surface: None,
        }))
    })
    .expect("No wgpu adapter available for offscreen rendering");

    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
            .expect("request device");

    let info = adapter.get_info();
    println!("WGPU_ADAPTER: {} ({:?})", info.name, info.backend);

    let (w, h) = (1280u32, 720u32);
    let mut renderer = Renderer::new(device, queue, wgpu::TextureFormat::Rgba8UnormSrgb, w, h);
    let empty_inp = InputState::default();

    let save = |name: &str, rgba: Vec<u8>| {
        let p = dir.join(name);
        let img = image::RgbaImage::from_raw(w, h, rgba).expect("raw image");
        img.save(&p).expect("save png");
        println!("SAVED: {} ({}x{})", p.display(), w, h);
    };

    let clean_player = |world: &mut GameWorld| {
        world.damage_flash = 0.0;
        world.damage_dir_timer = 0.0;
        world.entities[0].hp = 100.0;
        world.entities[0].hit_flinch = 0.0;
        world.entities[0].alive = true;
    };

    let look_at = |from: Vec3, target: Vec3| -> (Vec3, f32, f32) {
        let d = (target - from).normalize_or_zero();
        (from, (-d.x).atan2(-d.z), d.y.clamp(-0.98, 0.98).asin())
    };

    // 0. Interactive in-engine Main Menu over live orbiting Wakistan Ridge battle
    let mut w_wak = GameWorld::new(MapKind::WakistanRidge, 19440606, GameMode::FrontlineSectors);
    for _ in 0..45 {
        w_wak.step(&empty_inp, 1.0 / 30.0);
    }
    w_wak.screen = ScreenState::MainMenu;
    let (mpos, myaw, mpitch) = Renderer::menu_camera(&w_wak);
    save("00_main_menu.png", renderer.render_to_image(&mut w_wak, mpos, myaw, mpitch, false, true));

    // 1. Wakistan Ridge — BattleBit / Battlefield Conquest (diagonal ridge, gorge bridge, radio mast & quarry!)
    w_wak.deploy_from_main_menu();
    w_wak.toast_timer = 0.0;
    for _ in 0..120 {
        w_wak.step(&empty_inp, 1.0 / 30.0);
    }
    clean_player(&mut w_wak);
    let (p, y, pt) = look_at(Vec3::new(152.0, 68.0, 368.0), Vec3::new(256.0, 14.0, 240.0));
    save("01_wakistan_ridge.png", renderer.render_to_image(&mut w_wak, p, y, pt, false, true));

    // 6. Full [M] 512x512 Tactical Grid Map showing huge 400x384m diagonal battlefield & triangle A/B/C!
    w_wak.map_overlay_open = true;
    save("06_tactical_map.png", renderer.render_to_image(&mut w_wak, p, y, pt, false, true));
    w_wak.map_overlay_open = false;

    // 16. Bolt-Action Sniper optical scope on Wakistan Ridge
    w_wak.entities[0].body.pos = Vec3::new(240.0, w_wak.map.surface_world_y(240.0, 270.0), 270.0);
    w_wak.entities[0].smooth_eye_y = w_wak.entities[0].body.eye_pos().y;
    w_wak.entities[0].yaw = -2.35;
    w_wak.entities[0].pitch = -0.04;
    w_wak.entities[0].tool = ToolSlot::Weapon;
    w_wak.entities[0].weapon = WeaponKind::Sniper;
    w_wak.entities[0].mag = 5;
    w_wak.entities[0].reserve = 25;
    w_wak.entities[0].ads = true;
    w_wak.entities[0].ads_blend = 1.0;
    let (se, sy, sp) = (w_wak.player().body.eye_pos(), w_wak.player().yaw, w_wak.player().pitch);
    save("16_sniper_scope.png", renderer.render_to_image(&mut w_wak, se, sy, sp, true, true));

    // 18. Pause Menu with live 01/10 WAKISTAN RIDGE badge & AI feature toggles
    w_wak.entities[0].ads = false;
    w_wak.entities[0].ads_blend = 0.0;
    w_wak.screen = ScreenState::PauseMenu;
    save("18_pause_menu.png", renderer.render_to_image(&mut w_wak, p, y, pt, false, true));

    // 19. TAB Scoreboard
    w_wak.screen = ScreenState::Playing;
    w_wak.scoreboard_open = true;
    save("19_scoreboard.png", renderer.render_to_image(&mut w_wak, p, y, pt, false, true));

    // 17. Victory Screen leaderboard
    w_wak.scoreboard_open = false;
    w_wak.winner = Some(opentrench::sim::world::Team::Blue);
    w_wak.blue_score = 5;
    w_wak.green_score = 3;
    w_wak.match_time = 264.0;
    w_wak.screen = ScreenState::Victory;
    save("17_victory_screen.png", renderer.render_to_image(&mut w_wak, p, y, pt, false, true));
    drop(w_wak);

    // 2-5 & 10. Expanded Normandy River showcase (trench spade, rifle ADS, bridge collapse, block fort, vista)
    let mut w_norm = GameWorld::new(MapKind::NormandyRiver, 19440606, GameMode::IntelCtf);
    w_norm.deploy_from_main_menu();
    w_norm.toast_timer = 0.0;
    for _ in 0..60 {
        w_norm.step(&empty_inp, 1.0 / 30.0);
    }
    clean_player(&mut w_norm);
    renderer.clear_chunks();

    // 2. Spade inside carved timber trench
    let tx = 204.5;
    let tz = 272.0;
    w_norm.entities[0].body.pos = Vec3::new(tx, w_norm.map.surface_world_y(tx, tz), tz);
    w_norm.entities[0].smooth_eye_y = w_norm.entities[0].body.eye_pos().y;
    w_norm.entities[0].yaw = -0.22;
    w_norm.entities[0].pitch = -0.10;
    w_norm.entities[0].tool = ToolSlot::Spade;
    w_norm.entities[0].ads = false;
    w_norm.entities[0].ads_blend = 0.0;
    let (eye, yaw, pitch) = (w_norm.player().body.eye_pos(), w_norm.player().yaw, w_norm.player().pitch);
    save("02_normandy_trench_spade.png", renderer.render_to_image(&mut w_norm, eye, yaw, pitch, true, true));

    // 3. Semi-Auto Rifle ADS iron sights across stone arch bridge
    w_norm.entities[0].body.pos = Vec3::new(232.5, w_norm.map.surface_world_y(232.5, 256.5), 256.5);
    w_norm.entities[0].smooth_eye_y = w_norm.entities[0].body.eye_pos().y;
    w_norm.entities[0].yaw = -std::f32::consts::FRAC_PI_2;
    w_norm.entities[0].pitch = -0.02;
    w_norm.entities[0].tool = ToolSlot::Weapon;
    w_norm.entities[0].weapon = WeaponKind::Rifle;
    w_norm.entities[0].ads = true;
    w_norm.entities[0].ads_blend = 1.0;
    let (eye, yaw, pitch) = (w_norm.player().body.eye_pos(), w_norm.player().yaw, w_norm.player().pitch);
    save("03_rifle_ads.png", renderer.render_to_image(&mut w_norm, eye, yaw, pitch, true, true));

    // 4. Blast stone bridge center pier -> structural collapse!
    w_norm.explode_at(Vec3::new(256.5, 6.5, 256.5), 5.5, Some(0));
    w_norm.explode_at(Vec3::new(256.5, 6.5, 253.5), 5.5, Some(0));
    for _ in 0..4 {
        w_norm.step(&empty_inp, 1.0 / 30.0);
    }
    w_norm.entities[0].ads = false;
    w_norm.entities[0].ads_blend = 0.0;
    let (p4, y4, pt4) = look_at(Vec3::new(234.0, 22.0, 224.0), Vec3::new(256.5, 7.0, 256.5));
    save("04_bridge_collapse.png", renderer.render_to_image(&mut w_norm, p4, y4, pt4, false, true));

    // 5. Block tool with sandbag fort
    w_norm.entities[0].body.pos = Vec3::new(228.5, w_norm.map.surface_world_y(228.5, 256.5), 256.5);
    w_norm.entities[0].smooth_eye_y = w_norm.entities[0].body.eye_pos().y;
    w_norm.entities[0].yaw = -std::f32::consts::FRAC_PI_2;
    w_norm.entities[0].pitch = -0.14;
    w_norm.entities[0].tool = ToolSlot::Block;
    w_norm.entities[0].block_color = BLOCK_PALETTE[0];
    let (eye, yaw, pitch) = (w_norm.player().body.eye_pos(), w_norm.player().yaw, w_norm.player().pitch);
    save("05_block_fort.png", renderer.render_to_image(&mut w_norm, eye, yaw, pitch, true, true));

    // 10. Expanded Normandy River panoramic vista
    let (p10, y10, pt10) = look_at(Vec3::new(152.0, 62.0, 152.0), Vec3::new(256.0, 8.0, 256.0));
    save("10_normandy_river.png", renderer.render_to_image(&mut w_norm, p10, y10, pt10, false, false));
    let collapsed = w_norm.collapsed_total;
    drop(w_norm);

    // 7. Mirage Bazaar — CS2 Tactical 3-Lane (Palace, Mid Sniper Nest, Underpass & colorful Bazaar!)
    let mut w_mir = GameWorld::new(MapKind::MirageBazaar, 20250101, GameMode::FrontlineSectors);
    w_mir.deploy_from_main_menu();
    w_mir.toast_timer = 0.0;
    for _ in 0..90 { w_mir.step(&empty_inp, 1.0 / 30.0); }
    clean_player(&mut w_mir);
    renderer.clear_chunks();
    let (p7, y7, pt7) = look_at(Vec3::new(150.0, 68.0, 358.0), Vec3::new(260.0, 10.0, 248.0));
    save("07_mirage_bazaar.png", renderer.render_to_image(&mut w_mir, p7, y7, pt7, false, true));
    drop(w_mir);

    // 8. Crash District — Call of Duty Urban at Sunset (Downed Heli Plaza, 3-story Hotel & Overpass!)
    let mut w_cr = GameWorld::new(MapKind::CrashDistrict, 20250202, GameMode::FrontlineSectors);
    w_cr.config.time_of_day = TimeOfDay::Sunset;
    w_cr.deploy_from_main_menu();
    w_cr.toast_timer = 0.0;
    for _ in 0..90 { w_cr.step(&empty_inp, 1.0 / 30.0); }
    clean_player(&mut w_cr);
    renderer.clear_chunks();
    let (p8, y8, pt8) = look_at(Vec3::new(186.0, 56.0, 344.0), Vec3::new(258.0, 11.0, 248.0));
    save("08_crash_district.png", renderer.render_to_image(&mut w_cr, p8, y8, pt8, false, true));
    drop(w_cr);

    // 9. Midtown Manhattan — Full-Scale NYC Grid, Central Park, Times Square & Multi-Station Subway!
    let mut w_ny = GameWorld::new(MapKind::MidtownManhattan, 19451115, GameMode::FrontlineSectors);
    w_ny.deploy_from_main_menu();
    w_ny.toast_timer = 0.0;
    for _ in 0..90 { w_ny.step(&empty_inp, 1.0 / 30.0); }
    clean_player(&mut w_ny);
    renderer.clear_chunks();
    let (p9, y9, pt9) = look_at(Vec3::new(164.0, 62.0, 356.0), Vec3::new(256.0, 14.0, 232.0));
    save("09_midtown_manhattan.png", renderer.render_to_image(&mut w_ny, p9, y9, pt9, false, true));
    drop(w_ny);

    // 11. Omaha Beach (Overcast + Rain)
    let mut w_om = GameWorld::new(MapKind::OmahaBeach, 19440607, GameMode::IntelCtf);
    w_om.config.time_of_day = TimeOfDay::Overcast;
    w_om.config.weather = WeatherKind::Rain;
    w_om.deploy_from_main_menu();
    w_om.toast_timer = 0.0;
    for _ in 0..90 { w_om.step(&empty_inp, 1.0 / 30.0); }
    clean_player(&mut w_om);
    renderer.clear_chunks();
    let (p11, y11, pt11) = look_at(Vec3::new(136.0, 44.0, 352.0), Vec3::new(256.0, 10.0, 240.0));
    save("11_omaha_beach.png", renderer.render_to_image(&mut w_om, p11, y11, pt11, false, true));
    drop(w_om);

    // 12. Stalingrad Ruins (Overcast + Snow)
    let mut w_st = GameWorld::new(MapKind::StalingradRuins, 19421119, GameMode::FrontlineSectors);
    w_st.config.time_of_day = TimeOfDay::Overcast;
    w_st.config.weather = WeatherKind::Snow;
    w_st.deploy_from_main_menu();
    w_st.toast_timer = 0.0;
    for _ in 0..90 { w_st.step(&empty_inp, 1.0 / 30.0); }
    clean_player(&mut w_st);
    renderer.clear_chunks();
    let (p12, y12, pt12) = look_at(Vec3::new(166.0, 56.0, 152.0), Vec3::new(256.0, 10.0, 256.0));
    save("12_stalingrad_ruins.png", renderer.render_to_image(&mut w_st, p12, y12, pt12, false, true));
    drop(w_st);

    // 13. Alpine Pass (Night + Snow + Artillery Flare)
    let mut w_ap = GameWorld::new(MapKind::AlpinePass, 19450115, GameMode::FrontlineSectors);
    w_ap.config.time_of_day = TimeOfDay::Night;
    w_ap.config.weather = WeatherKind::Snow;
    w_ap.deploy_from_main_menu();
    w_ap.toast_timer = 0.0;
    for _ in 0..90 { w_ap.step(&empty_inp, 1.0 / 30.0); }
    clean_player(&mut w_ap);
    let flare_pos = Vec3::new(256.5, w_ap.map.surface_world_y(256.5, 256.5), 256.5);
    w_ap.artillery_strikes.push(opentrench::sim::world::ArtilleryStrike {
        target: flare_pos,
        owner_id: 0,
        team: opentrench::sim::world::Team::Blue,
        warning_timer: 1.8,
        shells_left: 3,
        next_shell_cd: 0.0,
        whistle_played: false,
        smoke_acc: 0.0,
    });
    for _ in 0..10 { w_ap.step(&empty_inp, 1.0 / 30.0); }
    renderer.clear_chunks();
    let (p13, y13, pt13) = look_at(Vec3::new(166.0, 58.0, 344.0), Vec3::new(256.0, 10.0, 256.0));
    save("13_alpine_pass.png", renderer.render_to_image(&mut w_ap, p13, y13, pt13, false, true));
    drop(w_ap);

    // 14. Desert Canyon (KOTH Sunset + Supply Crate)
    let mut w_dc = GameWorld::new(MapKind::DesertCanyon, 19421023, GameMode::KingOfTheHill);
    w_dc.config.time_of_day = TimeOfDay::Sunset;
    w_dc.deploy_from_main_menu();
    w_dc.toast_timer = 0.0;
    for _ in 0..90 { w_dc.step(&empty_inp, 1.0 / 30.0); }
    clean_player(&mut w_dc);
    let crate_pos = Vec3::new(236.5, w_dc.map.surface_world_y(236.5, 254.5), 254.5);
    w_dc.supply_crates.push(opentrench::sim::world::SupplyCrate {
        pos: crate_pos,
        team: opentrench::sim::world::Team::Blue,
        uses_left: 4,
        life: 40.0,
        owner_is_player: true,
    });
    renderer.clear_chunks();
    let (p14, y14, pt14) = look_at(Vec3::new(148.0, 56.0, 348.0), Vec3::new(256.0, 8.0, 250.0));
    save("14_desert_canyon.png", renderer.render_to_image(&mut w_dc, p14, y14, pt14, false, true));
    drop(w_dc);

    // 15. London Tower (Expanded Thames Waterfront + Iconic Tower Bridge)
    let mut w_lt = GameWorld::new(MapKind::LondonTower, 19451028, GameMode::FrontlineSectors);
    w_lt.deploy_from_main_menu();
    w_lt.toast_timer = 0.0;
    for _ in 0..90 { w_lt.step(&empty_inp, 1.0 / 30.0); }
    clean_player(&mut w_lt);
    renderer.clear_chunks();
    let (p15, y15, pt15) = look_at(Vec3::new(186.0, 48.0, 336.0), Vec3::new(256.0, 14.0, 256.0));
    save("15_london_tower.png", renderer.render_to_image(&mut w_lt, p15, y15, pt15, false, true));
    drop(w_lt);

    println!("CAPTURE_DONE: collapsed_voxels={collapsed}");
}
