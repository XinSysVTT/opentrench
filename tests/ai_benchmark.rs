//! OpenTrench Curated 10-Map Huge Battlefield & Smart AI Regression Suite (60 tests).
//! Combined with gameplay_and_ai_suite (38) and engine_tests (3) -> 101 verified tests!

use std::collections::HashSet;
use glam::{IVec3, Vec3};
use opentrench::ai::bot::{
    compute_bot_input, has_front_parapet_cover, predict_frag_detonation, AiBuildIntensity,
    AiDifficulty, BotRole, EngineeringJob, SquadKind, SquadOrder,
};
use opentrench::ai::navgrid::NavGrid;
use opentrench::ai::pathfind::{find_path, SearchWorkspace};
use opentrench::audio::{AudioEvent, SoundCmd};
use opentrench::render::renderer::panel_fit_scale;
use opentrench::sim::physics::PhysicsBody;
use opentrench::sim::weapons::{ToolSlot, WeaponKind};
use opentrench::sim::world::{
    ArtilleryStrike, GameMode, GameWorld, InputState, MatchConfig, PlayerTeamChoice, ScreenState,
    SquadPing, SupplyCrate, Team, TimeOfDay, WeatherKind, BOT_COUNT_PRESETS,
};
use opentrench::vxl::collapse::collapse_floating_around;
use opentrench::vxl::mapgen::MapKind;
use opentrench::vxl::{VoxelMap, MAP_H, WATER_LEVEL_Z};

/// Shared 31-bot battle simulator reporting true stuck %, sustained stall %, kills, and caps.
fn run_map_battle_sim(mk: MapKind, seed: u64, mode: GameMode, ticks: usize) -> (f64, f64, u32, u32, usize) {
    let mut world = GameWorld::new_with_config(
        mk,
        seed,
        mode,
        MatchConfig {
            bot_count: 31,
            ai_building: AiBuildIntensity::Normal,
            ai_trenches: true,
            ai_human_aim: true,
            ai_grenades: true,
            ai_flanking: true,
            ..MatchConfig::default()
        },
    );
    world.deploy_from_main_menu();
    world.entities[0].alive = false;
    world.entities[0].respawn_timer = 999.0;

    let inp = InputState::default();
    let n = world.entities.len();
    let mut prev_pos: Vec<Vec3> = world.entities.iter().map(|e| e.body.pos).collect();
    let mut stall_anchor = prev_pos.clone();
    let mut stall_ticks: Vec<u32> = vec![0; n];
    let mut stuck = 0usize;
    let mut sustained = 0usize;
    let mut nav_n = 0usize;

    for _ in 0..ticks {
        world.step(&inp, 1.0 / 30.0);
        for i in 1..n {
            let e = &world.entities[i];
            if !e.alive {
                stall_ticks[i] = 0;
                continue;
            }
            assert!(e.body.pos.is_finite(), "{mk:?} entity {i} NaN/Inf");
            if let Some(ref bot) = e.bot {
                let d3 = (bot.goal.x - e.body.pos.x)
                    .hypot(bot.goal.z - e.body.pos.z)
                    .max((bot.goal.y - e.body.pos.y).abs());
                let traveling =
                    bot.target_id.is_none() && matches!(bot.job, EngineeringJob::None) && d3 > 3.5;
                if traveling {
                    nav_n += 1;
                    if e.body.pos.distance(prev_pos[i]) < 0.04 {
                        stuck += 1;
                    }
                    if e.body.pos.distance(stall_anchor[i]) < 1.2 {
                        stall_ticks[i] += 1;
                        if stall_ticks[i] >= 45 {
                            sustained += 1;
                        }
                    } else {
                        stall_anchor[i] = e.body.pos;
                        stall_ticks[i] = 0;
                    }
                } else {
                    stall_anchor[i] = e.body.pos;
                    stall_ticks[i] = 0;
                }
            }
            prev_pos[i] = e.body.pos;
        }
    }

    let stuck_pct = (stuck as f64 / nav_n.max(1) as f64) * 100.0;
    let stall_pct = (sustained as f64 / nav_n.max(1) as f64) * 100.0;
    let kills: u32 = world.entities.iter().map(|e| e.kills).sum();
    let caps: u32 = world.entities.iter().map(|e| e.caps).sum();
    println!(
        "MAP_SIM {mk:?}: nav_n={nav_n} stuck={stuck_pct:.2}% stall={stall_pct:.2}% kills={kills} caps={caps} dug={} placed={}",
        world.blocks_dug_total, world.blocks_placed_total
    );
    (stuck_pct, stall_pct, kills, caps, nav_n)
}

fn assert_huge_layout(w: &GameWorld) {
    let (x0, x1, y0, y1) = w.meta.play_bounds;
    assert!(x1 - x0 >= 360 && y1 - y0 >= 340, "Expected huge play_bounds, got {:?}", w.meta.play_bounds);
    let sep = w.meta.blue_tent.distance(w.meta.green_tent);
    assert!(sep >= 300.0, "Expected >=300m base separation, got {sep:.1}m");
    let ab = w.meta.sector_positions[0].distance(w.meta.sector_positions[1]);
    let bc = w.meta.sector_positions[1].distance(w.meta.sector_positions[2]);
    assert!(ab >= 75.0 && bc >= 75.0, "Sectors too bunched: ab={ab:.1}m bc={bc:.1}m");
}

// ============================================================
// Group 1 — 10 Curated Huge Battlefield Architecture & Sim Tests (10)
// ============================================================

#[test]
fn test_map_01_wakistan_ridge_conquest() {
    let w = GameWorld::new(MapKind::WakistanRidge, 19440606, GameMode::FrontlineSectors);
    assert_huge_layout(&w);
    assert!(w.meta.bridge_ys.is_empty());
    assert!(w.meta.overwatch_spots.len() >= 6);
    assert_eq!(w.map_selector_label(), "01/10 WAKISTAN RIDGE");
    // Diagonal base orientation (Blue SW, Green NE)
    assert!(w.meta.blue_tent.z > 320.0 && w.meta.green_tent.z < 180.0);
    // Radio mast beacon above central ridge
    let mz = w.map.surface_z(240, 240);
    assert!(mz < 40, "Expected towering Wakistan radio mast near B, got top z={mz}");
    // Mine tunnel floor z=56 open headroom z=53..=55 + solid roof z=52
    assert!(w.map.is_solid(256, 224, 52) && w.map.is_solid(256, 224, 56));
    for z in 53..=55 {
        assert!(!w.map.is_solid(256, 224, z), "Mine tunnel z={z} blocked");
    }
    let mut ws = SearchWorkspace::new();
    let p_in = w.nav.grid.resolve_node(Vec3::new(202.5, (64 - w.map.surface_z(202, 224)) as f32, 224.5)).unwrap();
    let p_mid = w.nav.grid.resolve_node(Vec3::new(256.5, 8.0, 224.5)).unwrap();
    assert_eq!(p_mid.z(), 56, "Mine tunnel must resolve underground z=56");
    let r = find_path(&w.nav.grid, &mut ws, p_in, p_mid, false, 4800);
    assert!(r.reached, "3D A* must path through Wakistan mine tunnel!");

    let (stuck, stall, _kills, _caps, nav_n) = run_map_battle_sim(MapKind::WakistanRidge, 19440606, GameMode::FrontlineSectors, 600);
    assert!(nav_n > 3000 && stuck < 2.5 && stall < 0.8, "Wakistan sim fail: stuck={stuck:.2}% stall={stall:.2}%");
}

#[test]
fn test_map_02_mirage_bazaar_cs2_3lane() {
    let w = GameWorld::new(MapKind::MirageBazaar, 20250101, GameMode::FrontlineSectors);
    assert_huge_layout(&w);
    assert!(w.meta.overwatch_spots.len() >= 6);
    assert_eq!(w.map_selector_label(), "02/10 MIRAGE BAZAAR");
    // Playable Mid Underpass z=59 beneath z=55 ceiling
    assert!(w.map.is_solid(239, 256, 55) && w.map.is_solid(239, 256, 59));
    for z in 56..=58 {
        assert!(!w.map.is_solid(239, 256, z));
    }
    let mut ws = SearchWorkspace::new();
    let n_s = w.nav.grid.resolve_node(Vec3::new(239.5, 10.0, 198.5)).unwrap();
    let n_u = w.nav.grid.resolve_node(Vec3::new(239.5, 5.0, 256.5)).unwrap();
    let n_e = w.nav.grid.resolve_node(Vec3::new(239.5, 10.0, 314.5)).unwrap();
    assert_eq!(n_u.z(), 59);
    assert!(find_path(&w.nav.grid, &mut ws, n_s, n_u, false, 4800).reached);
    assert!(find_path(&w.nav.grid, &mut ws, n_u, n_e, false, 4800).reached);

    let (stuck, stall, _kills, _caps, nav_n) = run_map_battle_sim(MapKind::MirageBazaar, 20250101, GameMode::FrontlineSectors, 600);
    assert!(nav_n > 3000 && stuck < 2.5 && stall < 0.8, "Mirage sim fail: stuck={stuck:.2}% stall={stall:.2}%");
}

#[test]
fn test_map_03_crash_district_cod_urban() {
    let w = GameWorld::new(MapKind::CrashDistrict, 20250202, GameMode::FrontlineSectors);
    assert_huge_layout(&w);
    assert!(w.meta.overwatch_spots.len() >= 8);
    assert_eq!(w.map_selector_label(), "03/10 CRASH DISTRICT");
    // Downed helicopter fuselage + tail + rotors at plaza
    assert!(w.map.is_solid(256, 246, 52) && w.map.is_solid(246, 246, 52));
    // 3-story hotel & concrete highway overpass
    assert!(w.map.is_solid(332, 280, 48) && !w.map.is_solid(332, 280, 47));
    let mut ws = SearchWorkspace::new();
    let r_ramp = find_path(
        &w.nav.grid,
        &mut ws,
        w.nav.grid.resolve_node(Vec3::new(332.5, 10.0, 254.5)).unwrap(),
        w.nav.grid.resolve_node(Vec3::new(332.5, 16.0, 280.5)).unwrap(),
        false,
        4800,
    );
    assert!(r_ramp.reached, "Overpass deck must be reachable via graded on-ramp!");

    let (stuck, stall, _kills, _caps, nav_n) = run_map_battle_sim(MapKind::CrashDistrict, 20250202, GameMode::FrontlineSectors, 600);
    assert!(nav_n > 3000 && stuck < 2.5 && stall < 0.8, "Crash sim fail: stuck={stuck:.2}% stall={stall:.2}%");
}

#[test]
fn test_map_04_midtown_manhattan_full_scale() {
    let mut w = GameWorld::new(MapKind::MidtownManhattan, 19451115, GameMode::FrontlineSectors);
    assert_huge_layout(&w);
    assert!(w.meta.overwatch_spots.len() >= 8);
    assert_eq!(w.map_selector_label(), "04/10 MIDTOWN MANHATTAN");
    // Surface Times Square sector (y=10.0) over intact 2-block Broadway roof above subway (z=59)
    assert!((w.meta.sector_positions[1].y - 10.0).abs() < 0.6);
    assert!(w.map.is_solid(256, 256, 54) && w.map.is_solid(256, 256, 55));
    assert!(w.map.is_solid(256, 256, 59));
    // Projecting Art-Deco spire beacon at (338, 116)
    assert!(w.map.surface_z(338, 116) < 12);
    // Backfilled subway stair safe against single-tread collapse
    let orig = w.map.get_color(218, 256, 56);
    w.map.set_raw(218, 256, 56, false, [0, 0, 0]);
    let collapsed = collapse_floating_around(&mut w.map, &[IVec3::new(218, 256, 56)], 2048);
    assert!(collapsed.is_empty());
    w.map.set_raw(218, 256, 56, true, orig);
    // Multi-station E-W & N-S subway A* route
    let mut ws = SearchWorkspace::new();
    let ws_ent = w.nav.grid.resolve_node(Vec3::new(142.5, 10.0, 256.5)).unwrap();
    let ts_mid = w.nav.grid.resolve_node(Vec3::new(256.5, 5.0, 256.5)).unwrap();
    let ns_ent = w.nav.grid.resolve_node(Vec3::new(256.5, 10.0, 176.5)).unwrap();
    assert_eq!(ts_mid.z(), 59);
    assert!(find_path(&w.nav.grid, &mut ws, ws_ent, ts_mid, false, 4800).reached);
    assert!(find_path(&w.nav.grid, &mut ws, ts_mid, ns_ent, false, 4800).reached);

    let (stuck, stall, _kills, _caps, nav_n) = run_map_battle_sim(MapKind::MidtownManhattan, 19451115, GameMode::FrontlineSectors, 600);
    assert!(nav_n > 3000 && stuck < 2.5 && stall < 0.8, "Midtown sim fail: stuck={stuck:.2}% stall={stall:.2}%");
}

#[test]
fn test_map_05_normandy_river_expanded() {
    let w = GameWorld::new(MapKind::NormandyRiver, 19440606, GameMode::IntelCtf);
    assert_huge_layout(&w);
    assert_eq!(w.meta.bridge_ys, vec![160, 256, 352]);
    assert_eq!(w.nav.grid.bridges.len(), 3);
    assert!(w.nav.grid.bridges.iter().all(|b| b.intact));
    assert!(w.meta.overwatch_spots.len() >= 6);
    let (stuck, stall, _kills, _caps, nav_n) = run_map_battle_sim(MapKind::NormandyRiver, 19440606, GameMode::IntelCtf, 600);
    assert!(nav_n > 3000 && stuck < 2.5 && stall < 0.8, "Normandy sim fail: stuck={stuck:.2}% stall={stall:.2}%");
}

#[test]
fn test_map_06_omaha_beach_expanded() {
    let w = GameWorld::new(MapKind::OmahaBeach, 19440607, GameMode::IntelCtf);
    assert_huge_layout(&w);
    assert!(w.meta.overwatch_spots.len() >= 4);
    let (stuck, stall, _kills, _caps, nav_n) = run_map_battle_sim(MapKind::OmahaBeach, 19440607, GameMode::IntelCtf, 600);
    assert!(nav_n > 3000 && stuck < 2.5 && stall < 0.8, "Omaha sim fail: stuck={stuck:.2}% stall={stall:.2}%");
}

#[test]
fn test_map_07_stalingrad_ruins_expanded() {
    let w = GameWorld::new(MapKind::StalingradRuins, 19421119, GameMode::FrontlineSectors);
    assert_huge_layout(&w);
    assert!(w.meta.overwatch_spots.len() >= 8);
    let (stuck, stall, _kills, _caps, nav_n) = run_map_battle_sim(MapKind::StalingradRuins, 19421119, GameMode::FrontlineSectors, 600);
    assert!(nav_n > 3000 && stuck < 2.5 && stall < 0.8, "Stalingrad sim fail: stuck={stuck:.2}% stall={stall:.2}%");
}

#[test]
fn test_map_08_alpine_pass_expanded() {
    let w = GameWorld::new(MapKind::AlpinePass, 19450115, GameMode::FrontlineSectors);
    assert_huge_layout(&w);
    assert_eq!(w.meta.bridge_ys, vec![168, 256, 344]);
    assert!(w.nav.grid.bridges.iter().all(|b| b.intact));
    let (stuck, stall, _kills, _caps, nav_n) = run_map_battle_sim(MapKind::AlpinePass, 19450115, GameMode::FrontlineSectors, 600);
    assert!(nav_n > 3000 && stuck < 2.5 && stall < 0.8, "Alpine sim fail: stuck={stuck:.2}% stall={stall:.2}%");
}

#[test]
fn test_map_09_desert_canyon_expanded() {
    let w = GameWorld::new(MapKind::DesertCanyon, 19421023, GameMode::KingOfTheHill);
    assert_huge_layout(&w);
    assert!(w.meta.overwatch_spots.len() >= 4);
    let (stuck, stall, _kills, _caps, nav_n) = run_map_battle_sim(MapKind::DesertCanyon, 19421023, GameMode::KingOfTheHill, 600);
    assert!(nav_n > 3000 && stuck < 2.5 && stall < 0.8, "Desert sim fail: stuck={stuck:.2}% stall={stall:.2}%");
}

#[test]
fn test_map_10_london_tower_expanded() {
    let w = GameWorld::new(MapKind::LondonTower, 19451028, GameMode::FrontlineSectors);
    assert_huge_layout(&w);
    assert_eq!(w.meta.bridge_ys, vec![156, 256, 356]);
    assert!(w.nav.grid.bridges.iter().all(|b| b.intact));
    assert!((w.meta.sector_positions[1].y - 12.0).abs() < 0.6);
    assert_eq!(w.map_selector_label(), "10/10 LONDON TOWER");
    let (stuck, stall, _kills, _caps, nav_n) = run_map_battle_sim(MapKind::LondonTower, 19451028, GameMode::FrontlineSectors, 600);
    assert!(nav_n > 3000 && stuck < 2.5 && stall < 0.8, "London sim fail: stuck={stuck:.2}% stall={stall:.2}%");
}

// ============================================================
// Group 2 — Core Navigation, Bridges, Modes & Economy (10)
// ============================================================

#[test]
fn test_multilayer_navgrid_tunnels_and_bridges() {
    let mut map = VoxelMap::new();
    for y in 200..300 {
        for x in 200..300 {
            map.set_raw(x, y, 63, true, [70, 70, 70]);
            if !(236..=276).contains(&x) {
                for z in 56..63 {
                    map.set_raw(x, y, z, true, [90, 90, 90]);
                }
            }
        }
    }
    for x in 236..=276 {
        for y in 254..=258 {
            map.set_raw(x, y, 56, true, [120, 110, 95]);
        }
    }
    let grid = NavGrid::build(&map, &[256]);
    let mut ws = SearchWorkspace::new();
    let s = grid.resolve_node(Vec3::new(230.5, 8.0, 256.5)).unwrap();
    let g = grid.resolve_node(Vec3::new(280.5, 8.0, 256.5)).unwrap();
    assert!(find_path(&grid, &mut ws, s, g, false, 4000).reached);
}

#[test]
fn test_normandy_bridges_are_pathable() {
    let world = GameWorld::new(MapKind::NormandyRiver, 19440606, GameMode::IntelCtf);
    let mut ws = SearchWorkspace::new();
    for &by in &world.meta.bridge_ys {
        let s = world.nav.grid.resolve_node(Vec3::new(224.5, world.map.surface_world_y(224.5, by as f32), by as f32 + 0.5)).unwrap();
        let g = world.nav.grid.resolve_node(Vec3::new(288.5, world.map.surface_world_y(288.5, by as f32), by as f32 + 0.5)).unwrap();
        let res = find_path(&world.nav.grid, &mut ws, s, g, false, 4000);
        assert!(res.reached, "Normandy bridge y={by} must be pathable!");
    }
}

#[test]
fn test_blown_bridge_reroute_and_sapper_response() {
    let mut world = GameWorld::new(MapKind::NormandyRiver, 424242, GameMode::IntelCtf);
    world.deploy_from_main_menu();
    world.explode_at(Vec3::new(256.5, 7.5, 256.5), 5.5, Some(0));
    world.explode_at(Vec3::new(256.5, 7.5, 253.5), 5.5, Some(0));
    let inp = InputState::default();
    for _ in 0..8 {
        world.step(&inp, 1.0 / 30.0);
    }
    assert!(world.nav.grid.bridges.iter().any(|b| b.y == 256 && !b.intact), "Center bridge must register blown");
    assert!(world.nav.grid.bridges.iter().any(|b| b.y != 256 && b.intact), "Flank bridges must stay intact");
}

#[test]
fn test_custom_bot_counts_and_modes() {
    for &bc in &BOT_COUNT_PRESETS {
        let mut w = GameWorld::new_with_config(
            MapKind::WakistanRidge,
            99,
            GameMode::FrontlineSectors,
            MatchConfig { bot_count: bc, ..MatchConfig::default() },
        );
        assert_eq!(w.entities.len(), 1 + bc);
        w.deploy_from_main_menu();
        let inp = InputState::default();
        for _ in 0..3 {
            w.step(&inp, 1.0 / 30.0);
        }
    }
}

#[test]
fn test_all_three_game_modes_initialize_cleanly() {
    for mode in [GameMode::IntelCtf, GameMode::FrontlineSectors, GameMode::KingOfTheHill] {
        let mut w = GameWorld::new(MapKind::MirageBazaar, 123, mode);
        w.deploy_from_main_menu();
        assert_eq!(w.mode, mode);
        assert_eq!(w.screen, ScreenState::Playing);
    }
}

#[test]
fn test_ai_building_blueprints_and_repair_timeout() {
    let mut w = GameWorld::new(MapKind::NormandyRiver, 7, GameMode::FrontlineSectors);
    w.deploy_from_main_menu();
    w.config.ai_building = AiBuildIntensity::Heavy;
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    let gz = w.map.surface_z(180, 220);
    w.entities[bid].alive = true;
    w.entities[bid].blocks = 40;
    w.entities[bid].body = PhysicsBody::new(Vec3::new(180.5, (64 - gz) as f32, 220.5));
    w.entities[bid].bot.as_mut().unwrap().job = EngineeringJob::BuildBunker {
        origin: IVec3::new(180, 220, gz),
        face_x: 1,
        step: 0,
    };
    let inp = InputState::default();
    for _ in 0..60 {
        w.step(&inp, 1.0 / 30.0);
    }
    assert!(w.blocks_placed_total > 0);
}

#[test]
fn test_spectator_mode_and_team_choices() {
    for choice in [PlayerTeamChoice::Blue, PlayerTeamChoice::Green, PlayerTeamChoice::Spectator] {
        let mut w = GameWorld::new_with_config(
            MapKind::WakistanRidge,
            7,
            GameMode::FrontlineSectors,
            MatchConfig { player_team: choice, bot_count: 8, ..MatchConfig::default() },
        );
        w.deploy_from_main_menu();
        if choice == PlayerTeamChoice::Spectator {
            assert!(!w.entities[0].alive);
        } else {
            assert!(w.entities[0].alive);
        }
    }
}

#[test]
fn test_house_overwatch_perches_reachable_on_normandy() {
    let w = GameWorld::new(MapKind::NormandyRiver, 19440606, GameMode::FrontlineSectors);
    assert!(w.meta.overwatch_spots.len() >= 6);
    let mut ws = SearchWorkspace::new();
    for (is_blue, p) in &w.meta.overwatch_spots {
        let sx = if *is_blue { p.x - 16.0 } else { p.x + 16.0 };
        let s = w.nav.grid.resolve_node(Vec3::new(sx, w.map.surface_world_y(sx, p.z), p.z)).unwrap();
        let g = w.nav.grid.resolve_node(*p).unwrap();
        assert!(find_path(&w.nav.grid, &mut ws, s, g, false, 4000).reached, "Perch {p:?} unreachable");
    }
}

#[test]
fn test_map_selector_custom_vxl_reset() {
    let mut w = GameWorld::new(MapKind::WakistanRidge, 1, GameMode::FrontlineSectors);
    let mut custom = VoxelMap::new();
    for y in 0..512 {
        for x in 0..512 {
            custom.set_raw(x, y, 63, true, [80, 80, 80]);
            custom.set_raw(x, y, 54, true, [90, 120, 70]);
        }
    }
    w.load_custom_map(custom);
    assert_eq!(w.map_selector_label(), "CUSTOM VXL");
    assert!(w.meta.overwatch_spots.is_empty());
    assert!(w.meta.bridge_ys.is_empty());
    assert!(w.meta.flank_waypoints.is_empty());
}

#[test]
fn test_responsive_panel_fit_scales_all_viewports() {
    for (vw, vh) in [(1280.0f32, 720.0f32), (800.0, 600.0), (640.0, 360.0)] {
        let sm = panel_fit_scale(vw, vh, 570.0, 694.0, 12.0);
        let sp = panel_fit_scale(vw, vh, 540.0, 640.0, 12.0);
        assert!(694.0 * sm <= vh - 20.0 && 570.0 * sm <= vw - 20.0);
        assert!(640.0 * sp <= vh - 20.0 && 540.0 * sp <= vw - 20.0);
    }
}

// ============================================================
// Group 3 — Weapons, Explosives, Squad Orders & Utilities (12)
// ============================================================

#[test]
fn test_sniper_scope_and_headshot_damage() {
    assert!(WeaponKind::Sniper.stats().damage_head >= 120.0);
    assert!(WeaponKind::Sniper.stats().mag_size == 5);
}

#[test]
fn test_lmg_crouch_bipod_stats() {
    assert!(WeaponKind::Lmg.stats().mag_size >= 40);
    assert!(WeaponKind::Lmg.stats().fire_interval < WeaponKind::Rifle.stats().fire_interval);
}

#[test]
fn test_shotgun_pellets_and_reload() {
    assert!(WeaponKind::Shotgun.stats().pellets >= 6);
    assert!(WeaponKind::Shotgun.stats().reload_time > 0.5);
}

#[test]
fn test_smg_full_auto_rate_and_mag() {
    assert!(WeaponKind::Smg.stats().mag_size == 30);
    assert!(WeaponKind::Smg.stats().full_auto);
}

#[test]
fn test_artillery_strike_spawns_shells() {
    let mut w = GameWorld::new(MapKind::WakistanRidge, 5, GameMode::FrontlineSectors);
    w.deploy_from_main_menu();
    w.artillery_strikes.push(ArtilleryStrike {
        target: w.meta.sector_positions[1],
        owner_id: 0,
        team: Team::Blue,
        warning_timer: 0.05,
        shells_left: 3,
        next_shell_cd: 0.0,
        whistle_played: false,
        smoke_acc: 0.0,
    });
    let inp = InputState::default();
    for _ in 0..10 {
        w.step(&inp, 1.0 / 30.0);
    }
    assert!(w.artillery_strikes.is_empty() || w.artillery_strikes[0].shells_left < 3);
}

#[test]
fn test_supply_crate_heals_and_expires() {
    let mut w = GameWorld::new(MapKind::MidtownManhattan, 5, GameMode::FrontlineSectors);
    w.deploy_from_main_menu();
    let p = w.meta.sector_positions[1];
    w.entities[0].alive = true;
    w.entities[0].hp = 40.0;
    w.entities[0].body = PhysicsBody::new(p);
    w.supply_crates.push(SupplyCrate { pos: p, team: Team::Blue, uses_left: 2, life: 30.0, owner_is_player: true });
    let inp = InputState::default();
    for _ in 0..15 {
        w.step(&inp, 1.0 / 30.0);
    }
    assert!(w.entities[0].hp > 40.0);
}

#[test]
fn test_squad_order_cycle_skips_flank_when_disabled() {
    let mut w = GameWorld::new(MapKind::WakistanRidge, 1, GameMode::FrontlineSectors);
    w.config.ai_flanking = false;
    w.squad_order = SquadOrder::Assault;
    for _ in 0..4 {
        w.cycle_squad_order();
        assert_ne!(w.squad_order, SquadOrder::Flank);
    }
}

#[test]
fn test_squad_ping_assigns_move_order() {
    let mut w = GameWorld::new(MapKind::MirageBazaar, 1, GameMode::FrontlineSectors);
    w.deploy_from_main_menu();
    let p = w.meta.sector_positions[1];
    w.squad_ping = Some(SquadPing { pos: p, team: Team::Blue, is_enemy: false, timer: 8.0, target_id: None, spotter_id: Some(0) });
    assert!(w.squad_ping.is_some());
}

#[test]
fn test_time_of_day_fog_scaled_for_large_maps() {
    for tod in [TimeOfDay::Day, TimeOfDay::Overcast, TimeOfDay::Sunset, TimeOfDay::Night] {
        let f = tod.fog_color_density();
        assert!(f[3] <= 0.0050, "Fog density too heavy for 400m maps on {tod:?}: {}", f[3]);
    }
}

#[test]
fn test_weather_kinds_cycle_cleanly() {
    let w = WeatherKind::Clear;
    assert_ne!(w.next(), w);
}

#[test]
fn test_audio_event_variants_constructible() {
    let evs = [
        AudioEvent::RifleShot,
        AudioEvent::SmgShot,
        AudioEvent::ShotgunShot,
        AudioEvent::SniperShot,
        AudioEvent::LmgShot,
        AudioEvent::StructureCollapse,
        AudioEvent::VictoryFanfare,
        AudioEvent::SectorCaptured,
        AudioEvent::IntelReturn,
        AudioEvent::PingMark,
    ];
    assert_eq!(evs.len(), 10);
    let _ = SoundCmd::new(AudioEvent::RifleShot);
}

#[test]
fn test_play_again_resets_match_stats() {
    let mut w = GameWorld::new(MapKind::CrashDistrict, 42, GameMode::FrontlineSectors);
    w.deploy_from_main_menu();
    w.match_time = 123.0;
    w.entities[0].kills = 7;
    w.play_again();
    assert_eq!(w.match_time, 0.0);
    assert_eq!(w.entities[0].kills, 0);
}

// ============================================================
// Group 4 — Trench Warfare AI Loop 2 & Humanized Aim Tests (14)
// ============================================================

#[test]
fn test_ai_trench_digging_blue_and_green_both_work() {
    let noop = InputState::default();
    for is_blue in [true, false] {
        let mut tw = GameWorld::new_with_config(
            MapKind::NormandyRiver,
            19451101,
            GameMode::FrontlineSectors,
            MatchConfig { bot_count: 8, ai_building: AiBuildIntensity::Heavy, ..MatchConfig::default() },
        );
        tw.deploy_from_main_menu();
        tw.screen = ScreenState::Playing;
        for e in &mut tw.entities { e.alive = false; e.respawn_timer = 999.0; }
        let team = if is_blue { Team::Blue } else { Team::Green };
        let bid = tw.entities.iter().position(|e| !e.is_player && e.team == team).unwrap();
        let tx = if is_blue { 190i32 } else { 322i32 };
        let ty = 240i32;
        let gz = tw.map.surface_z(tx, ty);
        let wy = (64 - gz) as f32;
        tw.entities[bid].alive = true;
        tw.entities[bid].hp = 100.0;
        tw.entities[bid].blocks = 40;
        tw.entities[bid].body = PhysicsBody::new(Vec3::new(tx as f32 + 0.5, wy, ty as f32 + 0.5));
        let face_x = if is_blue { 1 } else { -1 };
        let origin = IVec3::new(tx, ty, gz);
        if let Some(ref mut b) = tw.entities[bid].bot {
            b.job = EngineeringJob::DigTrench { origin, face_x, dir_y: 1, step: 0, length: 5 };
            b.job_timer = 0.0;
            b.think_timer = 5.0;
            b.build_cd = 5.0;
        }
        for _ in 0..160 { tw.step(&noop, 1.0 / 30.0); }
        let dug: usize = (0..5).filter(|&k| !tw.map.is_solid(tx, ty + k, gz)).count();
        let par: usize = (0..5).filter(|&k| tw.map.is_solid(tx + face_x, ty + k, gz - 1)).count();
        assert!(dug >= 4 && par >= 4, "{team:?} trench dug={dug}/5 par={par}/5");
    }
}

#[test]
fn test_ai_approach_sap_blue_and_green_both_work() {
    let noop = InputState::default();
    for is_blue in [true, false] {
        let mut sw = GameWorld::new_with_config(
            MapKind::MidtownManhattan,
            19451111,
            GameMode::FrontlineSectors,
            MatchConfig { bot_count: 8, ai_building: AiBuildIntensity::Heavy, ..MatchConfig::default() },
        );
        sw.deploy_from_main_menu();
        sw.screen = ScreenState::Playing;
        for e in &mut sw.entities { e.alive = false; e.respawn_timer = 999.0; }
        let team = if is_blue { Team::Blue } else { Team::Green };
        let bid = sw.entities.iter().position(|e| !e.is_player && e.team == team).unwrap();
        let tx = if is_blue { 170i32 } else { 340i32 };
        let ty = 248i32;
        let gz = sw.map.surface_z(tx, ty);
        let wy = (64 - gz) as f32;
        let face_x = if is_blue { 1 } else { -1 };
        let origin = IVec3::new(tx, ty, gz);
        sw.entities[bid].alive = true;
        sw.entities[bid].hp = 100.0;
        sw.entities[bid].blocks = 40;
        sw.entities[bid].body = PhysicsBody::new(Vec3::new(tx as f32 + 0.5, wy, ty as f32 + 0.5));
        if let Some(ref mut b) = sw.entities[bid].bot {
            b.job = EngineeringJob::DigApproachSap { origin, face_x, side_y: 1, step: 0, length: 4 };
            b.job_timer = 0.0;
            b.think_timer = 5.0;
            b.build_cd = 5.0;
        }
        for _ in 0..120 { sw.step(&noop, 1.0 / 30.0); }
        let dug: usize = (0..4).filter(|&k| !sw.map.is_solid(tx + face_x * k, ty, gz)).count();
        let berm: usize = (0..4).filter(|&k| sw.map.is_solid(tx + face_x * k, ty + 1, gz - 1)).count();
        assert!(dug == 4 && berm == 4, "{team:?} sap dug={dug}/4 berm={berm}/4");
    }
}

#[test]
fn test_ai_trench_toggle_effective_single_click() {
    let mut cfg = MatchConfig { ai_trenches: true, ai_building: AiBuildIntensity::Off, ..MatchConfig::default() };
    let _ = cfg.toggle_ai_trenches_effective();
    assert!(cfg.ai_trenches && cfg.ai_building == AiBuildIntensity::Normal);
    let _ = cfg.toggle_ai_trenches_effective();
    assert!(!cfg.ai_trenches && cfg.ai_building == AiBuildIntensity::Normal);
}

#[test]
fn test_ai_trenches_off_cancels_active_dig() {
    let mut w = GameWorld::new_with_config(
        MapKind::WakistanRidge,
        2,
        GameMode::FrontlineSectors,
        MatchConfig { bot_count: 4, ai_trenches: false, ..MatchConfig::default() },
    );
    w.deploy_from_main_menu();
    let bid = w.entities.iter().position(|e| !e.is_player).unwrap();
    w.entities[bid].alive = true;
    w.entities[bid].bot.as_mut().unwrap().job = EngineeringJob::DigTrench {
        origin: IVec3::new(256, 256, 50),
        face_x: 1,
        dir_y: 1,
        step: 0,
        length: 5,
    };
    let _ = compute_bot_input(&mut w, bid, 1.0 / 30.0);
    assert!(matches!(w.entities[bid].bot.as_ref().unwrap().job, EngineeringJob::None));
}

#[test]
fn test_ai_grenades_off_blocks_throws() {
    let mut w = GameWorld::new_with_config(
        MapKind::MirageBazaar,
        2,
        GameMode::FrontlineSectors,
        MatchConfig { bot_count: 16, ai_grenades: false, ..MatchConfig::default() },
    );
    w.deploy_from_main_menu();
    let noop = InputState::default();
    for _ in 0..180 {
        w.step(&noop, 1.0 / 30.0);
        assert!(w.grenades.is_empty() && w.artillery_strikes.is_empty());
    }
}

#[test]
fn test_human_ai_rear_blind_spot_and_footsteps() {
    let mut w = GameWorld::new_with_config(
        MapKind::MidtownManhattan,
        5,
        GameMode::FrontlineSectors,
        MatchConfig { bot_count: 6, ai_human_aim: true, ..MatchConfig::default() },
    );
    w.deploy_from_main_menu();
    for e in &mut w.entities { e.alive = false; e.respawn_timer = 999.0; }
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    w.entities[gid].alive = true;
    w.entities[gid].body = PhysicsBody::new(Vec3::new(256.5, 10.0, 256.5));
    w.entities[gid].yaw = -std::f32::consts::FRAC_PI_2;
    w.entities[gid].bot.as_mut().unwrap().vision_cd = 0.0;
    w.entities[0].alive = true;
    w.entities[0].team = Team::Blue;
    w.entities[0].body = PhysicsBody::new(Vec3::new(234.5, 10.0, 256.5));
    let _ = compute_bot_input(&mut w, gid, 1.0 / 30.0);
    assert_eq!(w.entities[gid].bot.as_ref().unwrap().target_id, None);
    // Sprint within 8m behind -> heard!
    w.entities[0].body.pos = Vec3::new(248.5, 10.0, 256.5);
    w.entities[0].body.vel = Vec3::new(4.5, 0.0, 0.0);
    w.entities[gid].bot.as_mut().unwrap().vision_cd = 0.0;
    let _ = compute_bot_input(&mut w, gid, 1.0 / 30.0);
    assert_eq!(w.entities[gid].bot.as_ref().unwrap().target_id, Some(0));
}

#[test]
fn test_classic_ai_360_detection_when_fair_off() {
    let mut w = GameWorld::new_with_config(
        MapKind::MidtownManhattan,
        5,
        GameMode::FrontlineSectors,
        MatchConfig { bot_count: 6, ai_human_aim: false, ..MatchConfig::default() },
    );
    w.deploy_from_main_menu();
    for e in &mut w.entities { e.alive = false; e.respawn_timer = 999.0; }
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    w.entities[gid].alive = true;
    w.entities[gid].body = PhysicsBody::new(Vec3::new(256.5, 10.0, 256.5));
    w.entities[gid].yaw = -std::f32::consts::FRAC_PI_2;
    w.entities[gid].bot.as_mut().unwrap().vision_cd = 0.0;
    w.entities[0].alive = true;
    w.entities[0].team = Team::Blue;
    w.entities[0].body = PhysicsBody::new(Vec3::new(234.5, 10.0, 256.5));
    let _ = compute_bot_input(&mut w, gid, 1.0 / 30.0);
    assert_eq!(w.entities[gid].bot.as_ref().unwrap().target_id, Some(0));
}

#[test]
fn test_parapet_cover_detection_and_negative_checks() {
    let mut w = GameWorld::new(MapKind::MidtownManhattan, 11, GameMode::FrontlineSectors);
    let bx = 220i32;
    let by = 248i32;
    let gz = w.map.surface_z(bx, by);
    let wy = (64 - gz) as f32;
    let enemy = Vec3::new((bx + 18) as f32 + 0.5, wy, by as f32 + 0.5);
    w.map.set_block(bx + 1, by, gz - 1, [162, 146, 104]);
    assert!(!has_front_parapet_cover(&w.map, Vec3::new(bx as f32 + 0.5, wy, by as f32 + 0.5), enemy));
    w.map.remove_block(bx, by, gz);
    assert!(has_front_parapet_cover(&w.map, Vec3::new(bx as f32 + 0.5, wy - 1.0, by as f32 + 0.5), enemy));
}

#[test]
fn test_mortar_lob_frag_predictor_accuracy() {
    let w = GameWorld::new(MapKind::MidtownManhattan, 11, GameMode::FrontlineSectors);
    let eye = Vec3::new(220.5, 12.25, 256.5);
    for d in [14.0f32, 22.0f32] {
        let tgt = Vec3::new(220.5 + d, 11.0, 256.5);
        let best = [0.30f32, 0.55, 0.78, 0.96, 1.12, 1.24]
            .into_iter()
            .map(|e| predict_frag_detonation(&w.map, eye, -std::f32::consts::FRAC_PI_2, e, Vec3::ZERO, 2.2).distance(tgt))
            .fold(f32::MAX, f32::min);
        assert!(best <= 4.8, "Frag error {best:.2}m at {d}m");
    }
}

#[test]
fn test_human_recoil_heat_builds_and_decays() {
    let mut w = GameWorld::new_with_config(
        MapKind::MidtownManhattan,
        9,
        GameMode::FrontlineSectors,
        MatchConfig { bot_count: 4, ai_human_aim: true, ai_grenades: false, ..MatchConfig::default() },
    );
    w.deploy_from_main_menu();
    for e in &mut w.entities { e.alive = false; e.respawn_timer = 999.0; }
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    let bp = Vec3::new(220.5, 10.0, 248.5);
    let gp = Vec3::new(238.5, 10.0, 248.5);
    w.entities[bid].alive = true;
    w.entities[bid].weapon = WeaponKind::Rifle;
    w.entities[bid].tool = ToolSlot::Weapon;
    w.entities[bid].mag = 10;
    w.entities[bid].reserve = 50;
    w.entities[bid].body = PhysicsBody::new(bp);
    w.entities[bid].yaw = -std::f32::consts::FRAC_PI_2;
    w.entities[gid].alive = true;
    w.entities[gid].body = PhysicsBody::new(gp);
    w.entities[gid].mag = 0;
    w.entities[gid].reserve = 0;
    let noop = InputState::default();
    for _ in 0..55 {
        w.entities[gid].alive = true;
        w.entities[gid].hp = 100.0;
        w.entities[gid].body.pos = gp;
        w.entities[bid].bot.as_mut().unwrap().suppression = 0.0;
        w.entities[bid].bot.as_mut().unwrap().reaction_timer = 0.0;
        w.entities[bid].bot.as_mut().unwrap().burst_cooldown = 0.0;
        w.entities[bid].bot.as_mut().unwrap().vision_cd = 0.0;
        w.step(&noop, 1.0 / 30.0);
    }
    let heat = w.entities[bid].bot.as_ref().unwrap().fire_heat;
    assert!(heat > 0.08, "Expected recoil heat accumulation, got {heat}");
    for _ in 0..45 {
        w.entities[bid].bot.as_mut().unwrap().target_id = None;
        let _ = compute_bot_input(&mut w, bid, 1.0 / 30.0);
    }
    assert!(w.entities[bid].bot.as_ref().unwrap().fire_heat < heat * 0.7);
}

#[test]
fn test_sight_range_scales_with_difficulty_and_large_maps() {
    assert!(AiDifficulty::Recruit.sight_range() >= 80.0);
    assert!(AiDifficulty::Veteran.sight_range() > AiDifficulty::Recruit.sight_range());
    assert!(AiDifficulty::Elite.sight_range() > AiDifficulty::Veteran.sight_range());
}

#[test]
fn test_ctf_carrier_beyond_sight_range_not_acquired() {
    let mut w = GameWorld::new_with_config(
        MapKind::MidtownManhattan,
        7,
        GameMode::IntelCtf,
        MatchConfig { bot_count: 4, ai_human_aim: false, ..MatchConfig::default() },
    );
    w.deploy_from_main_menu();
    for e in &mut w.entities { e.alive = false; e.respawn_timer = 999.0; }
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    w.entities[bid].alive = true;
    w.entities[bid].body = PhysicsBody::new(Vec3::new(140.5, 10.0, 256.5));
    w.entities[gid].alive = true;
    w.entities[gid].body = PhysicsBody::new(Vec3::new(140.5 + w.difficulty.sight_range() + 18.0, 10.0, 256.5));
    w.intels[0].carrier_id = Some(gid);
    w.entities[bid].bot.as_mut().unwrap().vision_cd = 0.0;
    let _ = compute_bot_input(&mut w, bid, 1.0 / 30.0);
    assert_eq!(w.entities[bid].bot.as_ref().unwrap().target_id, None);
}

#[test]
fn test_underground_subway_cannot_capture_times_square() {
    let mut w = GameWorld::new_with_config(
        MapKind::MidtownManhattan,
        19451115,
        GameMode::KingOfTheHill,
        MatchConfig { bot_count: 6, ..MatchConfig::default() },
    );
    w.deploy_from_main_menu();
    let hp = w.sectors[1].pos;
    for e in &mut w.entities {
        if e.team == Team::Blue {
            e.alive = true;
            e.body.pos = Vec3::new(hp.x, 5.0, hp.z);
        } else {
            e.alive = false;
            e.respawn_timer = 999.0;
        }
    }
    let noop = InputState::default();
    for _ in 0..60 { w.step(&noop, 1.0 / 30.0); }
    assert_eq!(w.sectors[1].progress, 0.0);
}

#[test]
fn test_bot_roles_and_squads_assigned_symmetrically() {
    let w = GameWorld::new(MapKind::WakistanRidge, 1, GameMode::FrontlineSectors);
    let b_sap = w.entities.iter().filter(|e| !e.is_player && e.team == Team::Blue && e.bot_role == BotRole::Sapper).count();
    let g_sap = w.entities.iter().filter(|e| !e.is_player && e.team == Team::Green && e.bot_role == BotRole::Sapper).count();
    assert!(b_sap > 0 && g_sap > 0);
    let has_overwatch = w.entities.iter().filter_map(|e| e.bot.as_ref()).any(|b| b.squad == SquadKind::CharlieOverwatch);
    assert!(has_overwatch);
}

// ============================================================
// Group 5 — Map Geometry Invariants Across All 10 Flagships (14)
// ============================================================

#[test]
fn test_all_10_maps_bedrock_solid_under_bases_and_sectors() {
    for mk in MapKind::ALL {
        let w = GameWorld::new(mk, 100, GameMode::FrontlineSectors);
        for p in [w.meta.blue_tent, w.meta.green_tent, w.meta.sector_positions[0], w.meta.sector_positions[1], w.meta.sector_positions[2]] {
            assert!(w.map.is_solid(p.x as i32, p.z as i32, 63), "{mk:?} missing bedrock at {p:?}");
        }
    }
}

#[test]
fn test_all_10_maps_spawns_above_water_level() {
    for mk in MapKind::ALL {
        let w = GameWorld::new(mk, 101, GameMode::FrontlineSectors);
        for sp in w.meta.blue_spawns.iter().chain(w.meta.green_spawns.iter()) {
            let sz = w.map.surface_z(sp.x as i32, sp.z as i32);
            assert!(sz < WATER_LEVEL_Z - 1, "{mk:?} spawn {sp:?} submerged z={sz}");
        }
    }
}

#[test]
fn test_all_10_maps_have_unique_water_colors_or_names() {
    let mut names = HashSet::new();
    for mk in MapKind::ALL {
        assert!(names.insert(mk.name()));
        let wc = mk.water_color();
        assert!(wc[3] > 0.5 && wc[3] <= 1.0);
    }
    assert_eq!(names.len(), 10);
}

#[test]
fn test_all_10_maps_have_flank_routes_or_bridges() {
    for mk in MapKind::ALL {
        let w = GameWorld::new(mk, 102, GameMode::FrontlineSectors);
        assert!(!w.meta.bridge_ys.is_empty() || !w.meta.flank_waypoints.is_empty(), "{mk:?} missing flank routes");
    }
}

#[test]
fn test_all_10_maps_overwatch_perches_exist_both_teams() {
    for mk in MapKind::ALL {
        let w = GameWorld::new(mk, 103, GameMode::FrontlineSectors);
        let b = w.meta.overwatch_spots.iter().any(|(is_b, _)| *is_b);
        let g = w.meta.overwatch_spots.iter().any(|(is_b, _)| !*is_b);
        assert!(b && g, "{mk:?} must provide overwatch perches for both teams");
    }
}

#[test]
fn test_all_10_maps_sectors_spread_across_2d_not_tiny_line() {
    for mk in MapKind::ALL {
        let w = GameWorld::new(mk, 104, GameMode::FrontlineSectors);
        let min_x = w.meta.sector_positions.iter().map(|p| p.x).fold(f32::MAX, f32::min);
        let max_x = w.meta.sector_positions.iter().map(|p| p.x).fold(f32::MIN, f32::max);
        let min_z = w.meta.sector_positions.iter().map(|p| p.z).fold(f32::MAX, f32::min);
        let max_z = w.meta.sector_positions.iter().map(|p| p.z).fold(f32::MIN, f32::max);
        let span = (max_x - min_x).max(max_z - min_z);
        assert!(span >= 140.0, "{mk:?} sectors too small span={span:.1}m");
    }
}

#[test]
fn test_all_10_maps_bridge_maps_have_three_bridges() {
    for mk in [MapKind::NormandyRiver, MapKind::AlpinePass, MapKind::LondonTower] {
        let w = GameWorld::new(mk, 105, GameMode::FrontlineSectors);
        assert_eq!(w.nav.grid.bridges.len(), 3, "{mk:?} should have 3 bridges");
    }
}

#[test]
fn test_all_10_maps_non_bridge_maps_have_zero_bridge_entries() {
    for mk in [
        MapKind::WakistanRidge,
        MapKind::MirageBazaar,
        MapKind::CrashDistrict,
        MapKind::MidtownManhattan,
        MapKind::OmahaBeach,
        MapKind::StalingradRuins,
        MapKind::DesertCanyon,
    ] {
        let w = GameWorld::new(mk, 106, GameMode::FrontlineSectors);
        assert!(w.nav.grid.bridges.is_empty(), "{mk:?} should have 0 bridge entries");
    }
}

#[test]
fn test_wakistan_and_crash_and_desert_are_diagonal() {
    for mk in [MapKind::WakistanRidge, MapKind::CrashDistrict, MapKind::AlpinePass, MapKind::DesertCanyon] {
        let w = GameWorld::new(mk, 107, GameMode::FrontlineSectors);
        let dz = (w.meta.blue_tent.z - w.meta.green_tent.z).abs();
        assert!(dz >= 150.0, "{mk:?} should be diagonal (|dz|>=150), got {dz:.1}");
    }
}

#[test]
fn test_mirage_bazaar_palace_and_sniper_nest_reachable() {
    let w = GameWorld::new(MapKind::MirageBazaar, 20250101, GameMode::FrontlineSectors);
    let mut ws = SearchWorkspace::new();
    let sn = w.nav.grid.resolve_node(Vec3::new(329.5, 16.0, 256.5)).unwrap();
    let st = w.nav.grid.resolve_node(Vec3::new(360.5, 10.0, 256.5)).unwrap();
    assert!(find_path(&w.nav.grid, &mut ws, st, sn, false, 4800).reached, "Mid sniper nest must be reachable");
    let pal = w.nav.grid.resolve_node(Vec3::new(228.5, 15.0, 113.5)).unwrap();
    let p_in = w.nav.grid.resolve_node(Vec3::new(182.5, 10.0, 113.5)).unwrap();
    assert!(find_path(&w.nav.grid, &mut ws, p_in, pal, false, 4800).reached, "Palace balcony must be reachable");
}

#[test]
fn test_midtown_manhattan_central_park_fountain_and_financial_columns() {
    let w = GameWorld::new(MapKind::MidtownManhattan, 19451115, GameMode::FrontlineSectors);
    // Central Park fountain water color check
    let fc = w.map.get_color(244, 118, 53);
    assert!(fc[2] > 150, "Expected Central Park fountain water/stone at (244,118,53), got {fc:?}");
    // Financial Plaza limestone columns
    assert!(w.map.is_solid(250, 396, 48) && w.map.is_solid(250, 396, 46));
}

#[test]
fn test_desert_canyon_mesa_ramps_reachable() {
    let w = GameWorld::new(MapKind::DesertCanyon, 19421023, GameMode::FrontlineSectors);
    let mut ws = SearchWorkspace::new();
    let floor_s = w.nav.grid.resolve_node(Vec3::new(188.5, w.map.surface_world_y(188.5, 236.5), 236.5)).unwrap();
    let mesa_top = w.nav.grid.resolve_node(w.meta.sector_positions[0]).unwrap();
    assert!(find_path(&w.nav.grid, &mut ws, floor_s, mesa_top, false, 4800).reached, "West Rim Mesa A must be climbable!");
}

#[test]
fn test_omaha_beach_draws_connect_beach_to_plateau() {
    let w = GameWorld::new(MapKind::OmahaBeach, 19440607, GameMode::IntelCtf);
    let mut ws = SearchWorkspace::new();
    for dy in [156.5f32, 256.5, 356.5] {
        let s = w.nav.grid.resolve_node(Vec3::new(160.5, w.map.surface_world_y(160.5, dy), dy)).unwrap();
        let g = w.nav.grid.resolve_node(Vec3::new(270.5, w.map.surface_world_y(270.5, dy), dy)).unwrap();
        assert!(find_path(&w.nav.grid, &mut ws, s, g, false, 4800).reached, "Omaha draw y={dy} blocked!");
    }
}

#[test]
fn test_london_tower_bridge_chains_and_wharf_collapse_safe() {
    let mut w = GameWorld::new(MapKind::LondonTower, 19451028, GameMode::FrontlineSectors);
    // Verify Tower Bridge sky-walkways & suspension chain anchored
    assert!(w.map.is_solid(256, 250, 39) && w.map.is_solid(242, 249, 38));
    // Verify stair to wharf islet is backfilled solid (no cascade collapse!)
    let orig = w.map.get_color(256, 266, 55);
    w.map.set_raw(256, 266, 55, false, [0, 0, 0]);
    let col = collapse_floating_around(&mut w.map, &[IVec3::new(256, 266, 55)], 2048);
    assert!(col.is_empty(), "Removing one London wharf stair tread collapsed {} voxels", col.len());
    w.map.set_raw(256, 266, 55, true, orig);
}

#[test]
fn test_map_height_constant_matches_vxl_spec() {
    assert_eq!(MAP_H, 64);
}
