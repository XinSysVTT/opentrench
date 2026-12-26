use glam::{IVec3, Vec3};
use opentrench::ai::bot::AiDifficulty;
use opentrench::sim::weapons::{ToolSlot, WeaponKind};
use opentrench::sim::world::{GameMode, GameWorld, InputState, ScreenState};
use opentrench::vxl::collapse::collapse_floating_around;
use opentrench::vxl::mapgen::MapKind;
use opentrench::vxl::vxl_io::{load_vxl, save_vxl};
use opentrench::vxl::{VoxelMap, MAP_H};

#[test]
fn test_vxl_roundtrip_512() {
    let mut map = VoxelMap::new();
    for y in 0..512 {
        for x in 0..512 {
            map.set_raw(x, y, 63, true, [90, 90, 90]);
            map.set_raw(x, y, 62, true, [74, 108, 52]);
        }
    }
    map.set_raw(100, 100, 50, true, [180, 60, 40]);
    map.set_raw(100, 100, 51, true, [180, 60, 40]);

    let bytes = save_vxl(&map);
    assert!(bytes.len() > 100_000, "VXL output unexpectedly small: {}", bytes.len());
    let loaded = load_vxl(&bytes).expect("load_vxl failed");
    assert!(loaded.is_solid(100, 100, 50));
    assert!(loaded.is_solid(100, 100, 62));
    assert!(!loaded.is_solid(100, 100, 55));
    assert_eq!(loaded.get_color(100, 100, 50), [180, 60, 40]);
}

#[test]
fn test_bfs_bridge_collapse() {
    let mut map = VoxelMap::new();
    for y in 20..40 {
        for x in 20..40 {
            map.set_raw(x, y, 63, true, [80, 80, 80]);
        }
    }
    for x in 25..=32 {
        map.set_raw(x, 25, 56, true, [120, 110, 95]);
    }
    for z in 57..63 {
        map.set_raw(25, 25, z, true, [120, 110, 95]);
    }
    let _ = map.remove_block(25, 25, 62);
    let collapsed = collapse_floating_around(&mut map, &[IVec3::new(25, 25, 62)], 500);
    assert!(collapsed.len() >= 10, "Expected >=10 collapsed voxels, got {}", collapsed.len());
    assert!(!map.is_solid(30, 25, 56), "Bridge deck remained floating!");
}

#[test]
fn test_spade_block_grenade_and_32_bot_soak() {
    let mut world = GameWorld::new(MapKind::NormandyRiver, 424242, GameMode::IntelCtf);
    assert_eq!(world.entities.len(), 32);
    assert_eq!(world.screen, ScreenState::MainMenu, "Should start on Main Menu");

    // Verify Command Tent anchor sits on courtyard floor, not on the roof
    let floor_check_y = world.map.surface_world_y(world.meta.blue_tent.x + 5.0, world.meta.blue_tent.z);
    assert!(
        (world.meta.blue_tent.y - floor_check_y).abs() < 2.5,
        "Blue tent anchor sits too high (tent.y={} vs courtyard.y={floor_check_y})",
        world.meta.blue_tent.y,
    );

    // Deploy into battle
    world.deploy_from_main_menu();
    assert_eq!(world.screen, ScreenState::Playing);

    // Test grounded physics stability: standing still at Blue base for 120 ticks must NEVER jump!
    let px = world.meta.blue_tent.x;
    let pz = world.meta.blue_tent.z;
    let gy = world.meta.blue_tent.y;
    world.entities[0].body.pos = Vec3::new(px, gy, pz);
    world.entities[0].body.vel = Vec3::ZERO;
    let inp = InputState::default();
    let y_start = world.entities[0].body.pos.y;
    for tick in 0..120 {
        world.step(&inp, 1.0 / 30.0);
        if world.entities[0].alive {
            assert!(
                (world.entities[0].body.pos.y - y_start).abs() < 0.005,
                "Player bounced/jumped at tick {tick}! y={} vs y_start={}",
                world.entities[0].body.pos.y,
                y_start
            );
        }
    }

    // Test class lock rule: cannot hot-swap away from Command Tent; applies on redeploy
    world.entities[0].body.pos = Vec3::new(236.5, world.map.surface_world_y(236.5, 256.5), 256.5);
    world.entities[0].weapon = WeaponKind::Rifle;
    world.select_player_class(WeaponKind::Smg);
    assert_eq!(world.player().weapon, WeaponKind::Rifle, "Must not hot-swap class away from tent!");
    assert_eq!(world.pending_weapon, WeaponKind::Smg);
    world.redeploy_player();
    assert_eq!(world.player().weapon, WeaponKind::Smg, "Queued class must apply on redeploy!");

    // Test Spade 3-high trench dig
    let px = 236.5;
    let pz = 256.5;
    world.entities[0].body.pos = Vec3::new(px, world.map.surface_world_y(px, pz), pz);
    world.entities[0].tool = ToolSlot::Spade;
    world.entities[0].pitch = -1.2;
    let before_blocks = world.entities[0].blocks;
    world.use_spade(0, true);
    assert!(world.blocks_dug_total >= 1);
    assert!(world.entities[0].blocks >= before_blocks);

    // Test Block placement
    world.entities[0].tool = ToolSlot::Block;
    world.entities[0].pitch = -0.85;
    world.use_block_place(0);
    assert!(world.blocks_placed_total >= 1);

    // Test Grenade crater + bridge collapse
    world.explode_at(Vec3::new(256.5, (MAP_H as i32 - 56) as f32, 256.5), 4.5, Some(0));
    assert!(world.map.minimap_dirty);

    // Test all 3 weapons + all 3 AI difficulties
    world.entities[0].tool = ToolSlot::Weapon;
    for wk in [WeaponKind::Rifle, WeaponKind::Smg, WeaponKind::Shotgun] {
        world.entities[0].weapon = wk;
        world.entities[0].mag = wk.stats().mag_size;
        world.fire_weapon(0, -std::f32::consts::FRAC_PI_2, -0.02, true);
    }

    for diff in [AiDifficulty::Recruit, AiDifficulty::Veteran, AiDifficulty::Elite] {
        world.difficulty = diff;
        for _ in 0..60 {
            world.step(&inp, 1.0 / 30.0);
        }
    }
    for e in &world.entities {
        assert!(e.body.pos.is_finite(), "Entity {} position became NaN/Inf", e.id);
    }
}
