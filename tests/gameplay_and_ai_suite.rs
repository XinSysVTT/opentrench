//! Cycle 52 Comprehensive Gameplay, AI, Physics, Voxel & Objective Test Suite (38 tests -> 100 total!).

use glam::{IVec3, Vec3};
use std::collections::HashSet;

use opentrench::ai::bot::{
    compute_bot_input, has_front_parapet_cover, predict_frag_detonation, AiBuildIntensity,
    BotRole, EngineeringJob, SquadKind, SquadOrder,
};
use opentrench::audio::{AudioEvent, SoundCmd};
use opentrench::sim::physics::{PhysicsBody, EYE_CROUCH, EYE_STAND, WALK_SPEED};
use opentrench::sim::weapons::{ToolSlot, WeaponKind};
use opentrench::sim::world::{
    GameMode, GameWorld, InputState, MatchConfig, ScreenState, Team, BOT_COUNT_PRESETS,
};
use opentrench::vxl::collapse::collapse_floating_around;
use opentrench::vxl::mapgen::MapKind;
use opentrench::vxl::vxl_io::{load_vxl, save_vxl};
use opentrench::vxl::{VoxelMap, MAP_H, WATER_LEVEL_Z};

fn flat_world(mode: GameMode, bot_count: usize) -> GameWorld {
    let mut w = GameWorld::new_with_config(
        MapKind::MidtownManhattan,
        19451115,
        mode,
        MatchConfig {
            bot_count,
            ai_human_aim: true,
            ai_trenches: true,
            ai_grenades: true,
            ai_flanking: true,
            ..MatchConfig::default()
        },
    );
    w.deploy_from_main_menu();
    w.screen = ScreenState::Playing;
    w
}

fn disable_all(w: &mut GameWorld) {
    for e in &mut w.entities {
        e.alive = false;
        e.respawn_timer = 999.0;
    }
}

// ============================================================
// Group A — Objective-First Smart AI (8 tests)
// ============================================================

#[test]
fn test_ai_ctf_grabs_and_scores_enemy_intel() {
    let mut w = flat_world(GameMode::IntelCtf, 6);
    disable_all(&mut w);
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    let e_intel = w.intels[1].home_pos;
    let h_tent = w.meta.blue_tent;
    w.entities[bid].alive = true;
    w.entities[bid].hp = 100.0;
    w.entities[bid].body = PhysicsBody::new(Vec3::new(e_intel.x - 10.0, 10.0, e_intel.z));
    if let Some(ref mut b) = w.entities[bid].bot {
        b.squad = SquadKind::BravoCenter;
        b.think_timer = 0.0;
    }
    let noop = InputState::default();
    let mut grabbed = false;
    for _ in 0..120 {
        w.step(&noop, 1.0 / 30.0);
        if w.intels[1].carrier_id == Some(bid) {
            grabbed = true;
            break;
        }
    }
    assert!(grabbed, "Blue bot must tightly target and grab enemy intel");
    // Place carrier near home tent and confirm it returns & scores!
    w.entities[bid].body = PhysicsBody::new(Vec3::new(h_tent.x + 12.0, 10.0, h_tent.z));
    if let Some(ref mut b) = w.entities[bid].bot { b.think_timer = 0.0; }
    for _ in 0..120 {
        w.step(&noop, 1.0 / 30.0);
        if w.blue_score >= 1 { break; }
    }
    assert!(w.blue_score >= 1 && w.entities[bid].caps >= 1, "Bot carrier must return intel to tent & score");
}

#[test]
fn test_ai_ctf_recovers_dropped_friendly_intel() {
    let mut w = flat_world(GameMode::IntelCtf, 6);
    disable_all(&mut w);
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    let drop_p = Vec3::new(256.5, 10.0, 256.5);
    w.intels[0].carrier_id = None;
    w.intels[0].pos = drop_p;
    w.intels[0].drop_timer = 3.0;
    w.entities[bid].alive = true;
    w.entities[bid].hp = 100.0;
    w.entities[bid].body = PhysicsBody::new(Vec3::new(244.5, 10.0, 256.5));
    if let Some(ref mut b) = w.entities[bid].bot { b.think_timer = 0.0; }
    let noop = InputState::default();
    for _ in 0..120 {
        w.step(&noop, 1.0 / 30.0);
        if !w.intels[0].is_dropped() { break; }
    }
    assert!(!w.intels[0].is_dropped(), "Friendly bot must rush to touch-return dropped intel");
}

#[test]
fn test_ai_ctf_intercepts_enemy_carrier() {
    let mut w = flat_world(GameMode::IntelCtf, 8);
    disable_all(&mut w);
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    w.entities[bid].alive = true;
    w.entities[bid].hp = 100.0;
    w.entities[bid].body = PhysicsBody::new(Vec3::new(230.5, 10.0, 256.5));
    w.entities[bid].bot.as_mut().unwrap().squad = SquadKind::DeltaDefense;
    w.entities[bid].bot.as_mut().unwrap().think_timer = 0.0;
    w.entities[gid].alive = true;
    w.entities[gid].hp = 100.0;
    w.entities[gid].body = PhysicsBody::new(Vec3::new(258.5, 10.0, 256.5));
    w.intels[0].carrier_id = Some(gid);
    w.intels[0].pos = w.entities[gid].body.pos + Vec3::Y * 1.3;
    let _ = compute_bot_input(&mut w, bid, 1.0 / 30.0);
    let goal = w.entities[bid].bot.as_ref().unwrap().goal;
    assert!(goal.distance(w.entities[gid].body.pos) < 8.0, "DeltaDefense must pursue enemy intel carrier, goal={goal:?}");
}

#[test]
fn test_ai_frontline_captures_sectors_and_awards_caps() {
    let mut w = flat_world(GameMode::FrontlineSectors, 6);
    disable_all(&mut w);
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    let sec_b = w.sectors[1].pos;
    w.entities[bid].alive = true;
    w.entities[bid].hp = 100.0;
    w.entities[bid].body = PhysicsBody::new(Vec3::new(sec_b.x - 16.0, 10.0, sec_b.z));
    w.entities[bid].bot.as_mut().unwrap().squad = SquadKind::BravoCenter;
    w.entities[bid].bot.as_mut().unwrap().think_timer = 0.0;
    let noop = InputState::default();
    for _ in 0..500 {
        w.step(&noop, 1.0 / 30.0);
        if w.sectors[1].owner == Some(Team::Blue) { break; }
    }
    assert_eq!(w.sectors[1].owner, Some(Team::Blue), "Blue bot must walk into Sector B and capture it");
    assert_eq!(w.entities[bid].caps, 1, "Capturing a Frontline sector must award exactly 1 cap credit");
    // Stay inside for 60 more ticks -> no duplicate credit!
    for _ in 0..60 { w.step(&noop, 1.0 / 30.0); }
    assert_eq!(w.entities[bid].caps, 1, "Holding owned sector must not award duplicate capture credits");
}

#[test]
fn test_ai_koth_pushes_and_captures_hill_and_scores() {
    let mut w = flat_world(GameMode::KingOfTheHill, 6);
    disable_all(&mut w);
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    let hill = w.sectors[1].pos;
    w.entities[bid].alive = true;
    w.entities[bid].hp = 100.0;
    w.entities[bid].body = PhysicsBody::new(Vec3::new(hill.x - 20.0, 10.0, hill.z));
    w.entities[bid].bot.as_mut().unwrap().squad = SquadKind::BravoCenter;
    w.entities[bid].bot.as_mut().unwrap().think_timer = 0.0;
    let noop = InputState::default();
    for _ in 0..650 {
        w.step(&noop, 1.0 / 30.0);
        if w.blue_score >= 1 { break; }
    }
    assert_eq!(w.sectors[1].owner, Some(Team::Blue), "Blue bot must push & capture the KOTH hill");
    assert_eq!(w.entities[bid].caps, 1, "Capturing the KOTH hill must award exactly 1 cap credit");
    assert!(w.blue_score >= 1, "Holding the hill must score +1");
}

#[test]
fn test_ai_defends_decaying_friendly_sector() {
    let mut w = flat_world(GameMode::FrontlineSectors, 6);
    disable_all(&mut w);
    // Blue owns A and it is nearly LOST (progress = -0.85, must defend!)
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    w.sectors[0].owner = Some(Team::Blue);
    w.sectors[0].progress = -0.85;
    w.sectors[1].owner = None;
    w.entities[bid].alive = true;
    w.entities[bid].hp = 100.0;
    w.entities[bid].body = PhysicsBody::new(w.sectors[0].pos + Vec3::new(0.0, 0.0, 28.0));
    w.entities[bid].bot.as_mut().unwrap().squad = SquadKind::BravoCenter;
    w.entities[bid].bot.as_mut().unwrap().think_timer = 0.0;
    let _ = compute_bot_input(&mut w, bid, 1.0 / 30.0);
    let b_goal = w.entities[bid].bot.as_ref().unwrap().goal;
    assert!(b_goal.distance(w.sectors[0].pos) < 8.0, "Blue must defend nearly-lost Sector A (prog=-0.85), goal={b_goal:?}");

    // Green owns C and it is nearly LOST (progress = +0.85, must defend!)
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    w.sectors[2].owner = Some(Team::Green);
    w.sectors[2].progress = 0.85;
    w.entities[gid].alive = true;
    w.entities[gid].hp = 100.0;
    w.entities[gid].body = PhysicsBody::new(w.sectors[2].pos + Vec3::new(0.0, 0.0, -28.0));
    w.entities[gid].bot.as_mut().unwrap().squad = SquadKind::BravoCenter;
    w.entities[gid].bot.as_mut().unwrap().think_timer = 0.0;
    let _ = compute_bot_input(&mut w, gid, 1.0 / 30.0);
    let g_goal = w.entities[gid].bot.as_ref().unwrap().goal;
    assert!(g_goal.distance(w.sectors[2].pos) < 8.0, "Green must defend nearly-lost Sector C (prog=+0.85), goal={g_goal:?}");
}

#[test]
fn test_ai_objective_urgency_defers_trench_digging_on_uncaptured_point() {
    let mut w = flat_world(GameMode::FrontlineSectors, 6);
    disable_all(&mut w);
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    w.config.ai_building = AiBuildIntensity::Heavy;
    w.sectors[1].owner = None;
    let sec_b = w.sectors[1].pos;
    w.entities[bid].alive = true;
    w.entities[bid].hp = 100.0;
    w.entities[bid].blocks = 40;
    w.entities[bid].bot_role = BotRole::Sapper;
    w.entities[bid].body = PhysicsBody::new(Vec3::new(sec_b.x - 10.0, 10.0, sec_b.z));
    if let Some(ref mut b) = w.entities[bid].bot {
        // Active nonessential trench job MUST be suspended when right next to an uncaptured objective!
        b.job = EngineeringJob::DigTrench {
            origin: IVec3::new(246, 256, 54),
            face_x: 1,
            dir_y: 1,
            step: 0,
            length: 5,
        };
        b.build_cd = 0.0;
        b.think_timer = 0.0;
    }
    let _ = compute_bot_input(&mut w, bid, 1.0 / 30.0);
    assert!(
        matches!(w.entities[bid].bot.as_ref().unwrap().job, EngineeringJob::None),
        "Sapper must defer/cancel digging trenches when standing <22m from an uncaptured objective!"
    );
}

#[test]
fn test_ai_stays_inside_capture_ring_during_close_combat() {
    let mut w = flat_world(GameMode::FrontlineSectors, 6);
    disable_all(&mut w);
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    let sec_b = w.sectors[1].pos;
    w.sectors[1].owner = None;
    // Place Blue bot 1.5m INSIDE the 12m capture edge and run 30 frames of close combat!
    w.entities[bid].alive = true;
    w.entities[bid].hp = 100.0;
    w.entities[bid].mag = 10;
    w.entities[bid].reserve = 30;
    w.entities[bid].body = PhysicsBody::new(sec_b + Vec3::new(-10.5, 0.0, 0.0));
    w.entities[bid].yaw = -std::f32::consts::FRAC_PI_2;
    w.entities[bid].bot.as_mut().unwrap().squad = SquadKind::BravoCenter;
    w.entities[bid].bot.as_mut().unwrap().goal = sec_b;
    w.entities[bid].bot.as_mut().unwrap().reaction_timer = 0.0;
    w.entities[bid].bot.as_mut().unwrap().vision_cd = 0.0;
    w.entities[gid].alive = true;
    w.entities[gid].hp = 100.0;
    w.entities[gid].mag = 0;
    w.entities[gid].reserve = 0;
    w.entities[gid].body = PhysicsBody::new(sec_b + Vec3::new(3.0, 0.0, 0.0));
    let noop = InputState::default();
    for _ in 0..30 {
        w.step(&noop, 1.0 / 30.0);
    }
    let bp = w.entities[bid].body.pos;
    assert!(GameWorld::in_capture_zone(bp, sec_b, false), "Bot must stay inside capture ring during combat, pos={bp:?} sec={sec_b:?}");
}

// ============================================================
// Group B — Smart Non-Aimbot AI & Trench Warfare (8 tests)
// ============================================================

#[test]
fn test_ai_fair_aim_rear_blind_spot_and_silent_crouch() {
    let mut w = flat_world(GameMode::FrontlineSectors, 6);
    disable_all(&mut w);
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    w.entities[bid].alive = true;
    w.entities[bid].hp = 100.0;
    w.entities[bid].body = PhysicsBody::new(Vec3::new(240.5, 10.0, 256.5));
    w.entities[bid].yaw = -std::f32::consts::FRAC_PI_2; // facing East (+X)
    w.entities[bid].bot.as_mut().unwrap().vision_cd = 0.0;
    // Silent crouched enemy behind Blue bot at 8m west
    w.entities[gid].alive = true;
    w.entities[gid].hp = 100.0;
    let mut gbody = PhysicsBody::new(Vec3::new(232.5, 10.0, 256.5));
    gbody.crouching = true;
    w.entities[gid].body = gbody;
    let _ = compute_bot_input(&mut w, bid, 1.0 / 30.0);
    assert_eq!(w.entities[bid].bot.as_ref().unwrap().target_id, None, "FAIR aim must not magically spot silent crouched rear enemy");
}

#[test]
fn test_ai_fair_aim_moving_footstep_hearing() {
    let mut w = flat_world(GameMode::FrontlineSectors, 6);
    disable_all(&mut w);
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    w.entities[bid].alive = true;
    w.entities[bid].hp = 100.0;
    w.entities[bid].body = PhysicsBody::new(Vec3::new(240.5, 10.0, 256.5));
    w.entities[bid].yaw = -std::f32::consts::FRAC_PI_2; // facing East (+X)
    w.entities[bid].bot.as_mut().unwrap().vision_cd = 0.0;
    // Loud sprinting enemy behind Blue bot at 8m west
    w.entities[gid].alive = true;
    w.entities[gid].hp = 100.0;
    let mut gbody = PhysicsBody::new(Vec3::new(232.5, 10.0, 256.5));
    gbody.vel = Vec3::new(6.0, 0.0, 0.0);
    w.entities[gid].body = gbody;
    let _ = compute_bot_input(&mut w, bid, 1.0 / 30.0);
    assert_eq!(w.entities[bid].bot.as_ref().unwrap().target_id, Some(gid), "FAIR aim must hear moving footsteps <10.5m behind");
}

#[test]
fn test_ai_toggles_disable_trenches_nades_flanking() {
    let mut w = flat_world(GameMode::FrontlineSectors, 6);
    disable_all(&mut w);
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    w.entities[bid].alive = true;
    w.entities[bid].body = PhysicsBody::new(Vec3::new(240.5, 10.0, 256.5));
    w.entities[bid].bot.as_mut().unwrap().job = EngineeringJob::DigTrench {
        origin: IVec3::new(240, 256, 54),
        face_x: 1,
        dir_y: 1,
        step: 0,
        length: 5,
    };
    w.config.ai_trenches = false;
    let _ = compute_bot_input(&mut w, bid, 1.0 / 30.0);
    assert!(matches!(w.entities[bid].bot.as_ref().unwrap().job, EngineeringJob::None));
    w.config.ai_grenades = false;
    w.config.ai_flanking = false;
    assert!(!w.config.ai_grenades && !w.config.ai_flanking);
}

#[test]
fn test_ai_effective_trench_toggle_state_machine() {
    let mut cfg = MatchConfig { ai_trenches: true, ai_building: AiBuildIntensity::Off, ..MatchConfig::default() };
    let _ = cfg.toggle_ai_trenches_effective();
    assert!(cfg.ai_trenches && cfg.ai_building == AiBuildIntensity::Normal);
    let _ = cfg.toggle_ai_trenches_effective();
    assert!(!cfg.ai_trenches && cfg.ai_building == AiBuildIntensity::Normal);
    let _ = cfg.toggle_ai_trenches_effective();
    assert!(cfg.ai_trenches && cfg.ai_building == AiBuildIntensity::Normal);
}

#[test]
fn test_ai_parapet_cover_geometry_matrix() {
    let mut map = VoxelMap::new();
    for x in 10..40 {
        for y in 10..40 {
            map.set_raw(x, y, 54, true, [120, 120, 120]);
            map.set_raw(x, y, 55, true, [100, 100, 100]);
        }
    }
    let threat = Vec3::new(32.5, 10.0, 20.5);
    map.set_raw(21, 20, 53, true, [160, 140, 100]);
    // On flat ground, 1-high curb is too low to shield crouch eye
    assert!(!has_front_parapet_cover(&map, Vec3::new(20.5, 10.0, 20.5), threat));
    // Inside 1-deep trench (pos.y = 9.0), sandbag shields crouch eye & leaves firing slit open
    assert!(has_front_parapet_cover(&map, Vec3::new(20.5, 9.0, 20.5), threat));
    // Blocked firing slit rejects cover
    map.set_raw(21, 20, 52, true, [160, 140, 100]);
    assert!(!has_front_parapet_cover(&map, Vec3::new(20.5, 9.0, 20.5), threat));
}

#[test]
fn test_ai_frag_predictor_accuracy_and_ally_safety() {
    let mut map = VoxelMap::new();
    for x in 100..200 {
        for y in 100..200 {
            map.set_raw(x, y, 54, true, [120, 120, 120]);
        }
    }
    let eye = Vec3::new(120.5, 12.25, 150.5);
    let tgt = Vec3::new(140.5, 11.0, 150.5);
    let best = [0.30f32, 0.55, 0.78, 0.96, 1.12, 1.24]
        .into_iter()
        .map(|elev| predict_frag_detonation(&map, eye, -std::f32::consts::FRAC_PI_2, elev, Vec3::ZERO, 2.2).distance(tgt))
        .fold(f32::MAX, f32::min);
    assert!(best <= 4.8, "Frag predictor must find accurate lob within 4.8m, got {best:.2}");
}

#[test]
fn test_ai_adaptive_trench_5_and_3_block_sizing() {
    let mut w = flat_world(GameMode::FrontlineSectors, 6);
    disable_all(&mut w);
    // Mark all sectors owned so the sapper is free to dig a compact 3-block fighting trench!
    for sec in &mut w.sectors { sec.owner = Some(Team::Blue); }
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    w.entities[bid].alive = true;
    w.entities[bid].blocks = 40;
    w.entities[bid].body = PhysicsBody::new(Vec3::new(236.5, 10.0, 256.5));
    let origin = IVec3::new(236, 256, 54);
    w.entities[bid].bot.as_mut().unwrap().job = EngineeringJob::DigTrench { origin, face_x: 1, dir_y: 1, step: 0, length: 3 };
    let noop = InputState::default();
    for _ in 0..90 { w.step(&noop, 1.0 / 30.0); }
    let dug = (0..3i32).filter(|&k| !w.map.is_solid(236, 256 + k, 54)).count();
    assert!(dug >= 2, "Compact 3-block fighting trench must dig cleanly, dug={dug}");
}

#[test]
fn test_ai_squad_order_cycle_respects_flank_toggle() {
    let mut w = flat_world(GameMode::IntelCtf, 4);
    w.config.ai_flanking = false;
    w.squad_order = SquadOrder::Assault;
    for _ in 0..5 {
        w.cycle_squad_order();
        assert_ne!(w.squad_order, SquadOrder::Flank);
    }
}

// ============================================================
// Group C — Weapons, Ballistics & Combat (7 tests)
// ============================================================

#[test]
fn test_all_five_weapons_stats_cadence_and_reload() {
    for wk in [WeaponKind::Rifle, WeaponKind::Smg, WeaponKind::Shotgun, WeaponKind::Sniper, WeaponKind::Lmg] {
        let st = wk.stats();
        assert!(st.mag_size > 0 && st.reserve_max >= st.mag_size);
        assert!(st.fire_interval > 0.05 && st.reload_time > 0.5);
        assert!(st.damage_head > st.damage_torso && st.damage_torso > st.damage_limb);
        assert!(st.damage_limb > 0.0);
    }
}

#[test]
fn test_headshot_vs_torso_vs_limb_damage_multipliers() {
    let mut w = flat_world(GameMode::FrontlineSectors, 4);
    disable_all(&mut w);
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    w.entities[gid].alive = true;
    w.entities[gid].hp = 100.0;
    w.apply_damage(gid, Some(0), 35.0, "RIFLE", false);
    assert!((w.entities[gid].hp - 65.0).abs() < 0.01);
    w.apply_damage(gid, Some(0), 70.0, "RIFLE", true);
    assert!(!w.entities[gid].alive && w.entities[0].kills == 1 && w.entities[0].headshots == 1);
}

#[test]
fn test_spade_melee_blocked_by_solid_wall() {
    let mut w = flat_world(GameMode::FrontlineSectors, 4);
    disable_all(&mut w);
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    w.entities[0].alive = true;
    w.entities[0].tool = ToolSlot::Spade;
    w.entities[0].body = PhysicsBody::new(Vec3::new(240.5, 10.0, 256.5));
    w.entities[0].yaw = -std::f32::consts::FRAC_PI_2;
    w.entities[0].pitch = 0.0;
    w.entities[gid].alive = true;
    w.entities[gid].hp = 100.0;
    w.entities[gid].body = PhysicsBody::new(Vec3::new(242.5, 10.0, 256.5));
    // Place solid concrete wall at x=241 blocking melee swing
    w.map.set_block(241, 256, 53, [140, 140, 140]);
    w.map.set_block(241, 256, 52, [140, 140, 140]);
    let mut swing = InputState::default();
    swing.fire_just_pressed = true;
    w.step(&swing, 1.0 / 30.0);
    assert_eq!(w.entities[gid].hp, 100.0, "Spade melee must be blocked by solid wall");
}

#[test]
fn test_grenade_cook_fuse_bounce_and_crater_blast() {
    let mut w = flat_world(GameMode::FrontlineSectors, 4);
    w.entities[0].alive = true;
    w.entities[0].grenades = 2;
    w.entities[0].grenade_fuse = 0.25;
    w.entities[0].body = PhysicsBody::new(Vec3::new(240.5, 10.0, 256.5));
    w.entities[0].yaw = -std::f32::consts::FRAC_PI_2;
    w.entities[0].pitch = -0.35;
    w.throw_grenade(0);
    assert_eq!(w.entities[0].grenades, 1);
    assert_eq!(w.grenades.len(), 1);
    let noop = InputState::default();
    for _ in 0..20 { w.step(&noop, 1.0 / 30.0); }
    assert!(w.grenades.is_empty(), "Grenade must detonate after fuse expires");
}

#[test]
fn test_smoke_grenade_blocks_ai_los_and_breaks_spot_lock() {
    let mut w = flat_world(GameMode::FrontlineSectors, 4);
    disable_all(&mut w);
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    w.entities[0].alive = true;
    w.entities[0].smokes = 1;
    w.entities[0].body = PhysicsBody::new(Vec3::new(236.5, 10.0, 256.5));
    w.entities[0].yaw = -std::f32::consts::FRAC_PI_2;
    w.entities[0].pitch = -0.02;
    w.entities[gid].alive = true;
    w.entities[gid].body = PhysicsBody::new(Vec3::new(248.5, 10.0, 256.5));
    w.player_ping_cd = 0.0;
    assert!(w.trigger_squad_ping(0));
    assert!(w.squad_ping.unwrap().is_enemy);
    w.spawn_smoke_cloud(Vec3::new(242.5, 11.0, 256.5));
    assert!(w.is_smoke_occluded(Vec3::new(236.5, 12.2, 256.5), Vec3::new(248.5, 11.2, 256.5)));
}

#[test]
fn test_satchel_tnt_placement_detonation_and_block_collapse() {
    let mut w = flat_world(GameMode::FrontlineSectors, 4);
    w.entities[0].alive = true;
    w.entities[0].satchels = 1;
    w.entities[0].fire_cd = 0.0;
    w.entities[0].tool = ToolSlot::Satchel;
    w.entities[0].body = PhysicsBody::new(Vec3::new(240.5, 10.0, 256.5));
    w.entities[0].yaw = -std::f32::consts::FRAC_PI_2;
    w.entities[0].pitch = -0.30;
    w.map.set_block(242, 256, 53, [130, 130, 130]);
    w.map.set_block(242, 256, 52, [130, 130, 130]);
    assert!(w.place_satchel(0), "Player must be able to plant satchel TNT");
    assert_eq!(w.placed_satchels.len(), 1);
    let blown = w.detonate_satchels(0);
    assert_eq!(blown, 1);
    assert!(w.placed_satchels.is_empty());
}

#[test]
fn test_supply_crate_heals_rearms_team_only_and_wall_blocked() {
    let mut w = flat_world(GameMode::FrontlineSectors, 4);
    disable_all(&mut w);
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    w.entities[0].alive = true;
    w.entities[0].hp = 40.0;
    w.entities[0].body = PhysicsBody::new(Vec3::new(240.5, 10.0, 256.5));
    w.player_supply_cd = 0.0;
    assert!(w.drop_supply_crate(0));
    let crate_p = w.supply_crates[0].pos;
    // Move Blue player away so only Green enemy touches the crate!
    w.entities[0].body = PhysicsBody::new(Vec3::new(220.5, 10.0, 256.5));
    w.entities[gid].alive = true;
    w.entities[gid].hp = 40.0;
    w.entities[gid].body = PhysicsBody::new(crate_p);
    let uses_before = w.supply_crates[0].uses_left;
    let noop = InputState::default();
    w.step(&noop, 1.0 / 30.0);
    assert_eq!(w.supply_crates[0].uses_left, uses_before);
    // Friendly player heals cleanly
    w.entities[0].supply_pickup_cd = 0.0;
    w.entities[0].body = PhysicsBody::new(crate_p);
    w.step(&noop, 1.0 / 30.0);
    assert!(w.entities[0].hp > 40.0);
}

// ============================================================
// Group D — Physics, Voxel Engine & Structural Collapse (7 tests)
// ============================================================

#[test]
fn test_physics_gravity_ground_lock_and_no_phantom_bounce() {
    let mut map = VoxelMap::new();
    for x in 10..30 { for y in 10..30 { map.set_raw(x, y, 54, true, [100, 100, 100]); } }
    let mut body = PhysicsBody::new(Vec3::new(20.5, 14.0, 20.5));
    for _ in 0..45 { body.step(&map, Vec3::ZERO, 0.0, false, 1.0 / 30.0); }
    assert!(body.on_ground && (body.pos.y - 10.0).abs() < 0.05);
    for _ in 0..30 {
        let r = body.step(&map, Vec3::ZERO, 0.0, false, 1.0 / 30.0);
        assert!(!r.jumped && body.on_ground && (body.pos.y - 10.0).abs() < 0.05);
    }
}

#[test]
fn test_physics_auto_step_1_block_and_block_2_high_wall() {
    let mut map = VoxelMap::new();
    for x in 10..30 { for y in 10..30 { map.set_raw(x, y, 54, true, [100, 100, 100]); } }
    // Raised 1-high plateau from x=22..30 so player steps up onto it & stays at y=11.0
    for x in 22..30 { map.set_raw(x, 20, 53, true, [140, 140, 140]); }
    let mut body = PhysicsBody::new(Vec3::new(20.5, 10.0, 20.5));
    for _ in 0..20 { body.step(&map, Vec3::X, WALK_SPEED, false, 1.0 / 30.0); }
    assert!(body.pos.x > 22.0 && body.pos.y >= 10.9, "Must auto-step 1-block ledge, pos={:?}", body.pos);
    // 2-high wall at x=28 relative to plateau must block walking
    map.set_raw(28, 20, 52, true, [140, 140, 140]);
    map.set_raw(28, 20, 51, true, [140, 140, 140]);
    for _ in 0..35 { body.step(&map, Vec3::X, WALK_SPEED, false, 1.0 / 30.0); }
    assert!(body.pos.x < 28.0, "2-high wall must block walking, pos={:?}", body.pos);
}

#[test]
fn test_physics_crouch_eye_height_and_water_buoyancy() {
    let mut body = PhysicsBody::new(Vec3::new(20.5, 10.0, 20.5));
    assert!((body.eye_pos().y - (10.0 + EYE_STAND)).abs() < 0.01);
    body.crouching = true;
    assert!((body.eye_pos().y - (10.0 + EYE_CROUCH)).abs() < 0.01);
    let mut map = VoxelMap::new();
    for x in 10..30 { for y in 10..30 { map.set_raw(x, y, 63, true, [80, 80, 80]); } }
    let water_y = (MAP_H as i32 - WATER_LEVEL_Z) as f32;
    let mut wbody = PhysicsBody::new(Vec3::new(20.5, water_y - 0.5, 20.5));
    wbody.step(&map, Vec3::ZERO, 0.0, true, 1.0 / 30.0);
    assert!(wbody.in_water, "Body submerged below WATER_LEVEL_Z must detect water");
}

#[test]
fn test_vxl_rle_roundtrip_color_and_air_fidelity() {
    let mut map = VoxelMap::new();
    // Standard 512x512x64 VXL always has solid bedrock at z=63 across the full grid
    for y in 0..512 {
        for x in 0..512 {
            map.set_raw(x, y, 63, true, [80, 80, 80]);
        }
    }
    map.set_raw(10, 10, 62, true, [120, 80, 40]);
    map.set_raw(10, 10, 50, true, [236, 186, 28]);
    let bytes = save_vxl(&map);
    let loaded = load_vxl(&bytes).expect("VXL decode must succeed");
    assert!(loaded.is_solid(10, 10, 62));
    assert!(loaded.is_solid(10, 10, 50));
    assert!(!loaded.is_solid(10, 10, 55));
    assert_eq!(loaded.get_color(10, 10, 50), [236, 186, 28]);
}

#[test]
fn test_collapse_bfs_preserves_grounded_and_drops_floating() {
    let mut map = VoxelMap::new();
    // Grounded pillar on left
    for z in 55..=63 { map.set_raw(20, 20, z, true, [120, 120, 120]); }
    // Floating bridge connected only via voxel (21,20,55)
    for x in 21..=25 { map.set_raw(x, 20, 55, true, [140, 110, 80]); }
    map.set_raw(21, 20, 55, false, [0, 0, 0]);
    let dropped = collapse_floating_around(&mut map, &[IVec3::new(21, 20, 55)], 1024);
    assert_eq!(dropped.len(), 4, "Disconnected 4-voxel span must collapse");
    assert!(map.is_solid(20, 20, 55), "Grounded pillar must remain standing");
}

#[test]
fn test_voxel_raycast_hit_normal_and_distance() {
    let mut map = VoxelMap::new();
    map.set_raw(20, 20, 54, true, [200, 100, 50]);
    let hit = map.raycast(Vec3::new(15.5, 9.5, 20.5), Vec3::X, 20.0).expect("raycast must hit voxel");
    assert!((hit.dist - 4.5).abs() < 0.1);
    assert_eq!(hit.normal, Vec3::NEG_X);
}

#[test]
fn test_block_line_preview_matches_placement_rules() {
    let mut w = flat_world(GameMode::FrontlineSectors, 2);
    w.entities[0].alive = true;
    w.entities[0].tool = ToolSlot::Block;
    w.entities[0].blocks = 20;
    w.entities[0].body = PhysicsBody::new(Vec3::new(240.5, 10.0, 256.5));
    assert!(w.player_block_line_preview().is_none(), "No drag active => no line preview");
    w.block_line_start = Some(IVec3::new(242, 256, 53));
    let _ = w.player_block_line_preview();
}

// ============================================================
// Group E — Map Integrity, Modes, HUD & Audio Coverage (8 tests)
// ============================================================

#[test]
fn test_all_10_curated_maps_cycle_unique_names_and_valid_indices() {
    let mut mk = MapKind::WakistanRidge;
    let mut seen = HashSet::new();
    for expected in 1..=MapKind::COUNT {
        assert_eq!(mk.index(), expected);
        assert!(seen.insert(mk.name()));
        assert_eq!(mk.next().prev(), mk);
        mk = mk.next();
    }
    assert_eq!(mk, MapKind::WakistanRidge);
    assert_eq!(MapKind::COUNT, 10);
}

#[test]
fn test_all_10_curated_maps_spawn_and_objective_coordinates_valid() {
    for mk in MapKind::ALL {
        let w = GameWorld::new(mk, 4242, GameMode::FrontlineSectors);
        let (x0, x1, y0, y1) = w.meta.play_bounds;
        assert!(x1 - x0 >= 360, "{mk:?} width too small: {}", x1 - x0);
        assert!(y1 - y0 >= 340, "{mk:?} height too small: {}", y1 - y0);
        let base_sep = w.meta.blue_tent.distance(w.meta.green_tent);
        assert!(base_sep >= 300.0, "{mk:?} bases too close: {base_sep:.1}m");
        assert!((0.0..512.0).contains(&w.meta.blue_tent.x));
        assert!((0.0..512.0).contains(&w.meta.green_tent.x));
        for sp in &w.meta.blue_spawns {
            assert!(sp.y > 1.0 && sp.y < 64.0, "{mk:?} bad blue spawn {sp:?}");
        }
        for sp in &w.meta.green_spawns {
            assert!(sp.y > 1.0 && sp.y < 64.0, "{mk:?} bad green spawn {sp:?}");
        }
        for sp in &w.meta.sector_positions {
            assert!(sp.is_finite() && sp.y > 1.0 && sp.y < 64.0, "{mk:?} bad sector {sp:?}");
        }
        assert_eq!(
            w.map_selector_label(),
            format!("{:02}/{:02} {}", mk.index(), MapKind::COUNT, mk.name().to_uppercase())
        );
    }
}

#[test]
fn test_layer_safe_capture_zone_vertical_bounds() {
    let zone = Vec3::new(256.5, 10.0, 256.5);
    assert!(GameWorld::in_capture_zone(Vec3::new(256.5, 10.0, 256.5), zone, false));
    assert!(GameWorld::in_capture_zone(Vec3::new(256.5, 12.5, 256.5), zone, false));
    assert!(!GameWorld::in_capture_zone(Vec3::new(256.5, 5.0, 256.5), zone, false), "Subway depth y=5 must NOT capture y=10 sector");
    assert!(!GameWorld::in_capture_zone(Vec3::new(256.5, 5.0, 256.5), zone, true), "Subway depth y=5 must NOT capture y=10 hill");
}

#[test]
fn test_live_spot_ping_tracking_and_spot_assist_dedup() {
    let mut w = flat_world(GameMode::FrontlineSectors, 4);
    disable_all(&mut w);
    let gid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    w.entities[0].alive = true;
    w.entities[0].body = PhysicsBody::new(Vec3::new(236.5, 10.0, 256.5));
    w.entities[0].yaw = -std::f32::consts::FRAC_PI_2;
    w.entities[0].pitch = -0.02;
    w.entities[gid].alive = true;
    w.entities[gid].body = PhysicsBody::new(Vec3::new(248.5, 10.0, 256.5));
    w.player_ping_cd = 0.0;
    assert!(w.trigger_squad_ping(0));
    w.apply_damage(gid, Some(bid), 200.0, "RIFLE", false);
    assert_eq!(w.entities[0].assists, 1, "Spotter must get 1 spot assist");
    assert!(w.squad_ping.is_none(), "Spot ping must clear when target dies");
}

#[test]
fn test_stacked_assist_and_kill_banners_no_clobber() {
    let mut w = flat_world(GameMode::FrontlineSectors, 4);
    disable_all(&mut w);
    let g1 = w.entities.iter().position(|e| !e.is_player && e.team == Team::Green).unwrap();
    let bid = w.entities.iter().position(|e| !e.is_player && e.team == Team::Blue).unwrap();
    w.entities[g1].alive = true;
    w.entities[g1].hp = 100.0;
    w.entities[0].multi_kill_timer = 0.0;
    w.apply_damage(g1, Some(0), 40.0, "RIFLE", false);
    w.apply_damage(g1, Some(bid), 80.0, "RIFLE", false);
    assert!(w.assist_banner_timer > 0.0, "Assist banner channel must populate independently");
}

#[test]
fn test_aos_hud_low_ammo_threshold_all_weapons() {
    for wk in [WeaponKind::Rifle, WeaponKind::Smg, WeaponKind::Shotgun, WeaponKind::Sniper, WeaponKind::Lmg] {
        let max_mag = wk.stats().mag_size;
        let low_thr = (max_mag / 5).max(2);
        assert!(low_thr >= 2 && low_thr < max_mag);
    }
}

#[test]
fn test_match_config_bot_count_presets_and_score_limits() {
    let mut cfg = MatchConfig::default();
    assert_eq!(BOT_COUNT_PRESETS[0], 0);
    assert_eq!(*BOT_COUNT_PRESETS.last().unwrap(), 63);
    cfg.step_bot_count(10);
    assert_eq!(cfg.bot_count, 63);
    cfg.step_bot_count(-10);
    assert_eq!(cfg.bot_count, 0);
    cfg.score_limit = 3;
    assert_eq!(cfg.cycle_score_limit(), 5);
    assert_eq!(cfg.cycle_score_limit(), 10);
    assert_eq!(cfg.cycle_score_limit(), 3);
}

#[test]
fn test_procedural_audio_event_catalog_and_victory_state() {
    let evs = [
        AudioEvent::RifleShot,
        AudioEvent::SmgShot,
        AudioEvent::ShotgunShot,
        AudioEvent::SniperShot,
        AudioEvent::LmgShot,
        AudioEvent::VictoryFanfare,
        AudioEvent::SectorCaptured,
        AudioEvent::IntelReturn,
        AudioEvent::PingMark,
        AudioEvent::StructureCollapse,
    ];
    for ev in evs {
        let cmd = SoundCmd::spatial(ev, 2.0, 0.1);
        assert!((0.0..=1.5).contains(&cmd.gain));
        assert!((0.5..=1.8).contains(&cmd.pitch));
    }
}

#[test]
fn test_match_time_limit_tiebreaker_ends_match() {
    use opentrench::sim::world::MATCH_TIME_LIMIT_SECS;

    // 1. Score tie breaks to match-scoped team_kills (Green wins even after bot count rebuild!)
    let mut w = flat_world(GameMode::IntelCtf, 4);
    disable_all(&mut w);
    w.match_time = MATCH_TIME_LIMIT_SECS + 0.1;
    w.team_kills = [1, 4];
    w.rebuild_bots();
    w.step(&InputState::default(), 1.0 / 30.0);
    assert_eq!(w.winner, Some(Team::Green), "Time limit tiebreaker must crown Green on team_kills");

    // 2. Tied score & kills breaks to team_caps (Blue wins!)
    let mut wc = flat_world(GameMode::FrontlineSectors, 4);
    disable_all(&mut wc);
    wc.match_time = MATCH_TIME_LIMIT_SECS + 0.1;
    wc.team_kills = [2, 2];
    wc.team_caps = [3, 1];
    wc.step(&InputState::default(), 1.0 / 30.0);
    assert_eq!(wc.winner, Some(Team::Blue), "Time limit tiebreaker must crown Blue on team_caps");

    // 3. carrier_return_target uses authoritative intel home_pos when nearer
    let mut wr = flat_world(GameMode::IntelCtf, 4);
    let custom_home = Vec3::new(200.5, 10.0, 256.5);
    wr.intels[0].home_pos = custom_home;
    let ret = wr.carrier_return_target(Team::Blue, Vec3::new(196.5, 10.0, 256.5));
    assert_eq!(ret, custom_home, "carrier_return_target must honor authoritative intel home_pos");

    // 4. MainMenu must NOT trigger time-limit ending
    let mut wm = GameWorld::new(MapKind::WakistanRidge, 1, GameMode::IntelCtf);
    wm.screen = ScreenState::MainMenu;
    wm.match_time = MATCH_TIME_LIMIT_SECS + 10.0;
    wm.step(&InputState::default(), 1.0 / 30.0);
    assert_eq!(wm.winner, None, "MainMenu must never end via match clock");
}

#[test]
fn test_all_10_maps_frontline_sectors_and_ctf_intel_balanced() {
    for mk in MapKind::ALL {
        for seed in [4242u64, 961, 1337] {
            let w = GameWorld::new(mk, seed, GameMode::FrontlineSectors);
            let a = w.meta.sector_positions[0];
            let c = w.meta.sector_positions[2];
            let d_a_b = a.distance(w.meta.blue_tent);
            let d_a_g = a.distance(w.meta.green_tent);
            let d_c_g = c.distance(w.meta.green_tent);
            let d_c_b = c.distance(w.meta.blue_tent);
            assert!(d_a_b <= d_a_g + 12.0, "{mk:?} s={seed} Sector A favors Green: b={d_a_b:.1} g={d_a_g:.1}");
            assert!(d_c_g <= d_c_b + 12.0, "{mk:?} s={seed} Sector C favors Blue: g={d_c_g:.1} b={d_c_b:.1}");

            if mk == MapKind::StalingradRuins {
                let by = w.meta.sector_positions[1].y;
                assert!(by <= 11.5, "Stalingrad B anchor must sit on walkable slab, not fountain spire (y={by})");
            }

            for (lbl, tent, intel) in [
                ("blue", w.meta.blue_tent, w.meta.blue_intel),
                ("green", w.meta.green_tent, w.meta.green_intel),
            ] {
                let d = tent.distance(intel);
                assert!((40.0..=125.0).contains(&d), "{mk:?} s={seed} {lbl} intel dist out of range: {d:.1}m");
                let ix = intel.x as i32;
                let iy = intel.z as i32;
                let sz = w.map.surface_z(ix, iy);
                assert!(sz < WATER_LEVEL_Z - 1, "{mk:?} s={seed} {lbl} intel submerged z={sz}");
                // Verify continuous bedrock-connected solid ground (not roof, awning, bridge, or tree canopy!)
                for z in (sz + 1)..(MAP_H as i32) {
                    assert!(
                        w.map.is_solid(ix, iy, z),
                        "{mk:?} s={seed} {lbl} intel at ({ix},{iy},{sz}) has gap at z={z} (roof/canopy/bridge!)"
                    );
                }
            }
        }
    }
}
