//! Curated 10-Map Huge Battlefield Generator (512x512x64 .vxl worlds).
//! Unlocks ~368-400m x 352-384m non-linear playable arenas inspired by
//! BattleBit/Battlefield Conquest, CS2 Tactical 3-Lane, Call of Duty Urban,
//! Full-Scale Midtown NYC, and expanded classic Ace of Spades battlefields.

use glam::{Vec2, Vec3};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use super::{VoxelMap, MAP_D, MAP_H, MAP_W, WATER_LEVEL_Z};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MapKind {
    WakistanRidge,
    MirageBazaar,
    CrashDistrict,
    MidtownManhattan,
    NormandyRiver,
    OmahaBeach,
    StalingradRuins,
    AlpinePass,
    DesertCanyon,
    LondonTower,
}

impl MapKind {
    pub const COUNT: usize = 10;

    pub const ALL: [MapKind; Self::COUNT] = [
        MapKind::WakistanRidge,
        MapKind::MirageBazaar,
        MapKind::CrashDistrict,
        MapKind::MidtownManhattan,
        MapKind::NormandyRiver,
        MapKind::OmahaBeach,
        MapKind::StalingradRuins,
        MapKind::AlpinePass,
        MapKind::DesertCanyon,
        MapKind::LondonTower,
    ];

    pub fn index(self) -> usize {
        match self {
            MapKind::WakistanRidge => 1,
            MapKind::MirageBazaar => 2,
            MapKind::CrashDistrict => 3,
            MapKind::MidtownManhattan => 4,
            MapKind::NormandyRiver => 5,
            MapKind::OmahaBeach => 6,
            MapKind::StalingradRuins => 7,
            MapKind::AlpinePass => 8,
            MapKind::DesertCanyon => 9,
            MapKind::LondonTower => 10,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            MapKind::WakistanRidge => "Wakistan Ridge",
            MapKind::MirageBazaar => "Mirage Bazaar",
            MapKind::CrashDistrict => "Crash District",
            MapKind::MidtownManhattan => "Midtown Manhattan",
            MapKind::NormandyRiver => "Normandy River",
            MapKind::OmahaBeach => "Omaha Beach",
            MapKind::StalingradRuins => "Stalingrad Ruins",
            MapKind::AlpinePass => "Alpine Pass",
            MapKind::DesertCanyon => "Desert Canyon",
            MapKind::LondonTower => "London Tower",
        }
    }

    pub fn water_color(self) -> [f32; 4] {
        match self {
            MapKind::WakistanRidge => [0.09, 0.36, 0.56, 0.86],
            MapKind::MirageBazaar => [0.10, 0.46, 0.52, 0.84],
            MapKind::CrashDistrict => [0.12, 0.34, 0.44, 0.86],
            MapKind::MidtownManhattan => [0.10, 0.24, 0.34, 0.88],
            MapKind::NormandyRiver => [0.12, 0.38, 0.66, 0.84],
            MapKind::OmahaBeach => [0.08, 0.28, 0.50, 0.88],
            MapKind::StalingradRuins => [0.16, 0.34, 0.50, 0.88],
            MapKind::AlpinePass => [0.14, 0.36, 0.54, 0.88],
            MapKind::DesertCanyon => [0.08, 0.50, 0.54, 0.84],
            MapKind::LondonTower => [0.06, 0.34, 0.44, 0.88],
        }
    }

    pub fn minimap_water_rgb(self) -> [u8; 3] {
        match self {
            MapKind::WakistanRidge => [34, 102, 152],
            MapKind::MirageBazaar => [40, 126, 136],
            MapKind::CrashDistrict => [42, 92, 118],
            MapKind::MidtownManhattan => [42, 74, 98],
            MapKind::NormandyRiver => [48, 106, 168],
            MapKind::OmahaBeach => [36, 78, 132],
            MapKind::StalingradRuins => [62, 98, 134],
            MapKind::AlpinePass => [52, 104, 146],
            MapKind::DesertCanyon => [34, 134, 142],
            MapKind::LondonTower => [26, 94, 118],
        }
    }

    pub fn next(self) -> Self {
        let i = self.index() % Self::COUNT;
        Self::ALL[i]
    }

    pub fn prev(self) -> Self {
        let i = (self.index() + Self::COUNT - 2) % Self::COUNT;
        Self::ALL[i]
    }
}

pub struct MapMeta {
    pub blue_tent: Vec3,
    pub green_tent: Vec3,
    pub blue_intel: Vec3,
    pub green_intel: Vec3,
    pub blue_spawns: Vec<Vec3>,
    pub green_spawns: Vec<Vec3>,
    pub sector_positions: [Vec3; 3],
    pub bridge_ys: Vec<i32>,
    /// 2nd/3rd-floor window & tower balcony positions: (is_blue_side, feet_pos)
    pub overwatch_spots: Vec<(bool, Vec3)>,
    /// Playable bounds (min_x, max_x, min_y, max_y) inside 512x512 world
    pub play_bounds: (i32, i32, i32, i32),
    /// Authored non-linear flank/connector waypoints for non-bridge maps
    pub flank_waypoints: Vec<Vec3>,
}

struct MapLayout {
    blue_base: (i32, i32),
    green_base: (i32, i32),
    sectors: [(i32, i32, Option<f32>); 3],
    play_bounds: (i32, i32, i32, i32),
    bridge_ys: Vec<i32>,
    flank_waypoints: Vec<(i32, i32, Option<f32>)>,
}

fn layout_for(kind: MapKind) -> MapLayout {
    match kind {
        MapKind::WakistanRidge => MapLayout {
            blue_base: (86, 396),
            green_base: (426, 116),
            sectors: [(316, 356, None), (256, 256, None), (204, 156, None)],
            play_bounds: (56, 456, 64, 448),
            bridge_ys: Vec::new(),
            flank_waypoints: vec![
                (180, 224, None),
                (204, 156, None),
                (316, 356, None),
                (336, 288, None),
            ],
        },
        MapKind::MirageBazaar => MapLayout {
            blue_base: (96, 256),
            green_base: (416, 256),
            sectors: [(240, 378, None), (256, 256, Some(10.0)), (272, 134, None)],
            play_bounds: (72, 440, 80, 432),
            bridge_ys: Vec::new(),
            flank_waypoints: vec![
                (220, 134, None),
                (239, 200, Some(10.0)),
                (239, 312, Some(10.0)),
                (240, 378, None),
            ],
        },
        MapKind::CrashDistrict => MapLayout {
            blue_base: (92, 368),
            green_base: (420, 144),
            sectors: [
                (184, 204, None),
                (256, 256, Some(10.0)),
                (332, 308, None),
            ],
            play_bounds: (64, 448, 72, 440),
            bridge_ys: Vec::new(),
            flank_waypoints: vec![
                (184, 204, None),
                (176, 316, Some(10.0)),
                (336, 196, None),
                (332, 308, None),
            ],
        },
        MapKind::MidtownManhattan => MapLayout {
            blue_base: (84, 256),
            green_base: (428, 256),
            sectors: [
                (244, 138, Some(10.0)),
                (256, 256, Some(10.0)),
                (268, 374, Some(10.0)),
            ],
            play_bounds: (56, 456, 64, 448),
            bridge_ys: Vec::new(),
            flank_waypoints: vec![
                (244, 138, Some(10.0)),
                (186, 248, Some(10.0)),
                (326, 264, Some(10.0)),
                (268, 374, Some(10.0)),
            ],
        },
        MapKind::NormandyRiver => MapLayout {
            blue_base: (88, 256),
            green_base: (424, 256),
            sectors: [(204, 160, None), (256, 256, None), (308, 352, None)],
            play_bounds: (60, 452, 68, 444),
            bridge_ys: vec![160, 256, 352],
            flank_waypoints: vec![(204, 160, None), (308, 352, None)],
        },
        MapKind::OmahaBeach => MapLayout {
            blue_base: (92, 256),
            green_base: (420, 256),
            sectors: [(236, 156, None), (268, 256, None), (276, 356, None)],
            play_bounds: (64, 448, 72, 440),
            bridge_ys: Vec::new(),
            flank_waypoints: vec![
                (212, 156, None),
                (212, 356, None),
                (330, 172, None),
                (330, 340, None),
            ],
        },
        MapKind::StalingradRuins => MapLayout {
            blue_base: (92, 256),
            green_base: (420, 256),
            sectors: [(240, 148, None), (256, 256, Some(10.0)), (276, 364, None)],
            play_bounds: (64, 448, 72, 440),
            bridge_ys: Vec::new(),
            flank_waypoints: vec![
                (200, 148, None),
                (312, 148, None),
                (200, 364, None),
                (312, 364, None),
            ],
        },
        MapKind::AlpinePass => MapLayout {
            blue_base: (96, 160),
            green_base: (416, 352),
            sectors: [(256, 168, None), (256, 256, None), (256, 344, None)],
            play_bounds: (60, 452, 68, 444),
            bridge_ys: vec![168, 256, 344],
            flank_waypoints: vec![(180, 168, None), (332, 344, None)],
        },
        MapKind::DesertCanyon => MapLayout {
            blue_base: (92, 360),
            green_base: (420, 152),
            sectors: [(188, 196, None), (256, 256, None), (328, 320, None)],
            play_bounds: (60, 452, 68, 444),
            bridge_ys: Vec::new(),
            flank_waypoints: vec![
                (188, 196, None),
                (328, 320, None),
                (172, 272, None),
                (340, 240, None),
            ],
        },
        MapKind::LondonTower => MapLayout {
            blue_base: (92, 256),
            green_base: (420, 256),
            sectors: [(228, 156, None), (256, 256, Some(12.0)), (284, 356, None)],
            play_bounds: (64, 448, 72, 440),
            bridge_ys: vec![156, 256, 356],
            flank_waypoints: vec![(228, 156, None), (284, 356, None)],
        },
    }
}

pub fn generate_map(kind: MapKind, seed: u64) -> (VoxelMap, MapMeta) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut map = VoxelMap::new();
    let mut overwatch_spots = Vec::new();
    let layout = layout_for(kind);

    match kind {
        MapKind::WakistanRidge => build_wakistan_ridge(&mut map, &mut rng, &layout, &mut overwatch_spots),
        MapKind::MirageBazaar => build_mirage_bazaar(&mut map, &mut rng, &layout, &mut overwatch_spots),
        MapKind::CrashDistrict => build_crash_district(&mut map, &mut rng, &layout, &mut overwatch_spots),
        MapKind::MidtownManhattan => build_midtown_manhattan(&mut map, &mut rng, &layout, &mut overwatch_spots),
        MapKind::NormandyRiver => build_normandy_river(&mut map, &mut rng, &layout, &mut overwatch_spots),
        MapKind::OmahaBeach => build_omaha_beach(&mut map, &mut rng, &layout, &mut overwatch_spots),
        MapKind::StalingradRuins => build_stalingrad_ruins(&mut map, &mut rng, &layout, &mut overwatch_spots),
        MapKind::AlpinePass => build_alpine_pass(&mut map, &mut rng, &layout, &mut overwatch_spots),
        MapKind::DesertCanyon => build_desert_canyon(&mut map, &mut rng, &layout, &mut overwatch_spots),
        MapKind::LondonTower => build_london_tower(&mut map, &mut rng, &layout, &mut overwatch_spots),
    }

    // Build minimap & mark all chunks dirty
    map.water_minimap_rgb = kind.minimap_water_rgb();
    map.mark_all_dirty();
    map.rebuild_minimap_full();

    // Dynamic tent, intel & dry-ground spawn positions derived strictly from layout bases
    let (bx, by) = layout.blue_base;
    let (gx, gy) = layout.green_base;
    let b_dir = Vec2::new((256 - bx) as f32, (256 - by) as f32).normalize_or_zero();
    let g_dir = Vec2::new((256 - gx) as f32, (256 - gy) as f32).normalize_or_zero();
    let b_dir = if b_dir.length_squared() < 0.01 { Vec2::X } else { b_dir };
    let g_dir = if g_dir.length_squared() < 0.01 { -Vec2::X } else { g_dir };

    let b_floor_x = (bx as f32 + b_dir.x * 5.0).round();
    let b_floor_y = (by as f32 + b_dir.y * 5.0).round();
    let g_floor_x = (gx as f32 + g_dir.x * 5.0).round();
    let g_floor_y = (gy as f32 + g_dir.y * 5.0).round();

    let blue_tent = Vec3::new(bx as f32 + 0.5, map.surface_world_y(b_floor_x, b_floor_y), by as f32 + 0.5);
    let green_tent = Vec3::new(gx as f32 + 0.5, map.surface_world_y(g_floor_x, g_floor_y), gy as f32 + 0.5);

    let place_forward_intel = |map: &VoxelMap, base: (i32, i32), dir: Vec2| -> Vec3 {
        let perp = Vec2::new(-dir.y, dir.x);
        let is_valid_intel = |ix: i32, iy: i32, rad: i32, max_z: i32| -> Option<Vec3> {
            if !(20..492).contains(&ix) || !(20..492).contains(&iy) {
                return None;
            }
            if ((ix - 256) as f32).hypot((iy - 256) as f32) < 26.0 {
                return None;
            }
            let gz = map.surface_z(ix, iy);
            if gz >= max_z || gz < 44 {
                return None;
            }
            for dy in -rad..=rad {
                for dx in -rad..=rad {
                    let nx = ix + dx;
                    let ny = iy + dy;
                    let nz = map.surface_z(nx, ny);
                    if nz < 44 || nz >= max_z || (nz - gz).abs() > 1 {
                        return None;
                    }
                    // Require continuous bedrock-connected solid column (rejects roofs, awnings, bridges & thick canopies!)
                    for z in (nz + 1)..(MAP_H as i32) {
                        if !map.is_solid(nx, ny, z) {
                            return None;
                        }
                    }
                }
            }
            Some(Vec3::new(ix as f32 + 0.5, (MAP_H as i32 - gz) as f32, iy as f32 + 0.5))
        };
        // Tier 1: primary 5x5 high-dry solid bedrock patch
        for dist in [100.0f32, 92.0, 108.0, 84.0, 74.0, 62.0] {
            for lat in [0.0f32, 10.0, -10.0, 18.0, -18.0] {
                let ix = (base.0 as f32 + dir.x * dist + perp.x * lat).round() as i32;
                let iy = (base.1 as f32 + dir.y * dist + perp.y * lat).round() as i32;
                if let Some(pos) = is_valid_intel(ix, iy, 2, WATER_LEVEL_Z - 2) {
                    return pos;
                }
            }
        }
        // Tier 2: broad 5x5 dry solid bedrock scan
        for dist in (48..=120).step_by(4) {
            for lat in (-44i32..=44).step_by(4) {
                let ix = (base.0 as f32 + dir.x * dist as f32 + perp.x * lat as f32).round() as i32;
                let iy = (base.1 as f32 + dir.y * dist as f32 + perp.y * lat as f32).round() as i32;
                if let Some(pos) = is_valid_intel(ix, iy, 2, WATER_LEVEL_Z - 1) {
                    return pos;
                }
            }
        }
        // Tier 3: walkable 3x3 solid bedrock scan (still rejects canopies/roofs/bridges/tunnels!)
        for dist in (44..=120).step_by(4) {
            for lat in (-52i32..=52).step_by(4) {
                let ix = (base.0 as f32 + dir.x * dist as f32 + perp.x * lat as f32).round() as i32;
                let iy = (base.1 as f32 + dir.y * dist as f32 + perp.y * lat as f32).round() as i32;
                if let Some(pos) = is_valid_intel(ix, iy, 1, WATER_LEVEL_Z - 1) {
                    return pos;
                }
            }
        }
        // Last-resort guaranteed dry solid fort courtyard floor (never an unchecked forward spot!)
        let fx = (base.0 as f32 + dir.x * 5.0).round().clamp(16.0, 496.0);
        let fy = (base.1 as f32 + dir.y * 5.0).round().clamp(16.0, 496.0);
        Vec3::new(fx + 0.5, map.surface_world_y(fx, fy), fy + 0.5)
    };
    let blue_intel = place_forward_intel(&map, layout.blue_base, b_dir);
    let green_intel = place_forward_intel(&map, layout.green_base, g_dir);

    let build_spawns = |map: &VoxelMap, base_x: i32, base_y: i32, dir: Vec2| -> Vec<Vec3> {
        let mut spawns = Vec::with_capacity(15);
        let mut used: Vec<(i32, i32)> = Vec::with_capacity(15);
        let mut slot = 0i32;
        for dy in [-18i32, -9, 0, 9, 18] {
            for dx in [-16i32, 0, 16] {
                let mut sx = if dx == 0 && dy == 0 {
                    (base_x as f32 + dir.x * 5.0).round() as i32
                } else {
                    base_x + dx
                };
                let mut sy = if dx == 0 && dy == 0 {
                    (base_y as f32 + dir.y * 5.0).round() as i32
                } else {
                    base_y + dy
                };
                sx = sx.clamp(16, 496);
                sy = sy.clamp(16, 496);
                // Keep every spawn strictly on dry ground (pull toward fort courtyard if water!)
                let mut tries = 0;
                while map.surface_z(sx, sy) >= WATER_LEVEL_Z - 1 && tries < 8 {
                    sx = ((sx + base_x) / 2).clamp(16, 496);
                    sy = ((sy + base_y) / 2).clamp(16, 496);
                    tries += 1;
                }
                if map.surface_z(sx, sy) >= WATER_LEVEL_Z - 1 {
                    sx = (base_x as f32 + dir.x * 5.0).round().clamp(16.0, 496.0) as i32;
                    sy = (base_y as f32 + dir.y * 5.0).round().clamp(16.0, 496.0) as i32;
                }
                // Deduplicate any pulled-in coordinates across open dry courtyard offsets
                let mut jitter_step = 0i32;
                while used.contains(&(sx, sy)) && jitter_step < 12 {
                    let ang = (slot + jitter_step) as f32 * 0.95;
                    let r = 3.0 + (jitter_step / 4) as f32 * 2.5;
                    let cx = (sx as f32 + ang.cos() * r).round().clamp(16.0, 496.0) as i32;
                    let cy = (sy as f32 + ang.sin() * r).round().clamp(16.0, 496.0) as i32;
                    if map.surface_z(cx, cy) < WATER_LEVEL_Z - 1 {
                        sx = cx;
                        sy = cy;
                    }
                    jitter_step += 1;
                }
                used.push((sx, sy));
                slot += 1;
                let sy_w = map.surface_world_y(sx as f32, sy as f32);
                spawns.push(Vec3::new(sx as f32 + 0.5, sy_w, sy as f32 + 0.5));
            }
        }
        spawns
    };

    let blue_spawns = build_spawns(&map, bx, by, b_dir);
    let green_spawns = build_spawns(&map, gx, gy, g_dir);

    let sector_positions = layout.sectors.map(|(sx, sy, near_y)| {
        let wy = match near_y {
            Some(ny) => map.ground_world_y_near(sx as f32, sy as f32, ny),
            None => map.surface_world_y(sx as f32, sy as f32),
        };
        Vec3::new(sx as f32 + 0.5, wy, sy as f32 + 0.5)
    });

    let flank_waypoints = layout
        .flank_waypoints
        .into_iter()
        .map(|(wx, wy, near_y)| {
            let yw = match near_y {
                Some(ny) => map.ground_world_y_near(wx as f32, wy as f32, ny),
                None => map.surface_world_y(wx as f32, wy as f32),
            };
            Vec3::new(wx as f32 + 0.5, yw, wy as f32 + 0.5)
        })
        .collect();

    (
        map,
        MapMeta {
            blue_tent,
            green_tent,
            blue_intel,
            green_intel,
            blue_spawns,
            green_spawns,
            sector_positions,
            bridge_ys: layout.bridge_ys,
            overwatch_spots,
            play_bounds: layout.play_bounds,
            flank_waypoints,
        },
    )
}

// ============================================================
// Shared Voxel Geometry Helpers
// ============================================================

#[inline]
fn jitter(rgb: [u8; 3], x: i32, y: i32, z: i32) -> [u8; 3] {
    let h = ((x.wrapping_mul(73856093)) ^ (y.wrapping_mul(19349663)) ^ (z.wrapping_mul(83492791))) & 0x7fff;
    let d = ((h % 15) as i32) - 7;
    [
        (rgb[0] as i32 + d).clamp(0, 255) as u8,
        (rgb[1] as i32 + d).clamp(0, 255) as u8,
        (rgb[2] as i32 + d).clamp(0, 255) as u8,
    ]
}

fn fill_box(map: &mut VoxelMap, x0: i32, y0: i32, z0: i32, x1: i32, y1: i32, z1: i32, is_solid: bool, rgb: [u8; 3]) {
    let (ax, bx) = (x0.min(x1).max(0), x0.max(x1).min(MAP_W as i32 - 1));
    let (ay, by) = (y0.min(y1).max(0), y0.max(y1).min(MAP_D as i32 - 1));
    let (az, bz) = (z0.min(z1).max(0), z0.max(z1).min(MAP_H as i32 - 1));
    for z in az..=bz {
        for y in ay..=by {
            for x in ax..=bx {
                map.set_raw(x, y, z, is_solid, jitter(rgb, x, y, z));
            }
        }
    }
}

fn paint_road_segment(map: &mut VoxelMap, x0: i32, y0: i32, x1: i32, y1: i32, half_w: i32, rgb: [u8; 3]) {
    let dx = (x1 - x0) as f32;
    let dy = (y1 - y0) as f32;
    let steps = dx.abs().max(dy.abs()).max(1.0) as i32;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let cx = (x0 as f32 + dx * t).round() as i32;
        let cy = (y0 as f32 + dy * t).round() as i32;
        for oy in -half_w..=half_w {
            for ox in -half_w..=half_w {
                if ox * ox + oy * oy <= half_w * half_w + 1 {
                    let px = (cx + ox).clamp(1, MAP_W as i32 - 2);
                    let py = (cy + oy).clamp(1, MAP_D as i32 - 2);
                    let z = map.surface_z(px, py);
                    if z < WATER_LEVEL_Z - 1 {
                        map.set_raw(px, py, z, true, jitter(rgb, px, py, z));
                    }
                }
            }
        }
    }
}

fn build_graded_ramp_x(map: &mut VoxelMap, x0: i32, x1: i32, y0: i32, y1: i32, z0: i32, z1: i32, surf: [u8; 3], fill: [u8; 3]) {
    let steps = (x1 - x0).abs().max(1);
    let dir = if x1 >= x0 { 1 } else { -1 };
    for i in 0..=steps {
        let x = x0 + i * dir;
        let z = (z0 + ((z1 - z0) * i) / steps).clamp(6, 62);
        fill_box(map, x, y0, (z - 4).max(1), x, y1, z - 1, false, [0, 0, 0]);
        fill_box(map, x, y0, z, x, y1, z, true, surf);
        fill_box(map, x, y0, z + 1, x, y1, MAP_H as i32 - 1, true, fill);
    }
}

fn build_graded_ramp_y(map: &mut VoxelMap, y0: i32, y1: i32, x0: i32, x1: i32, z0: i32, z1: i32, surf: [u8; 3], fill: [u8; 3]) {
    let steps = (y1 - y0).abs().max(1);
    let dir = if y1 >= y0 { 1 } else { -1 };
    for i in 0..=steps {
        let y = y0 + i * dir;
        let z = (z0 + ((z1 - z0) * i) / steps).clamp(6, 62);
        fill_box(map, x0, y, (z - 4).max(1), x1, y, z - 1, false, [0, 0, 0]);
        fill_box(map, x0, y, z, x1, y, z, true, surf);
        fill_box(map, x0, y, z + 1, x1, y, MAP_H as i32 - 1, true, fill);
    }
}

fn build_enterable_house(
    map: &mut VoxelMap,
    cx: i32,
    cy: i32,
    w: i32,
    d: i32,
    stories: i32,
    wall_rgb: [u8; 3],
    roof_rgb: [u8; 3],
) {
    let hw = w / 2;
    let hd = d / 2;
    let gz = map.surface_z(cx, cy).min(WATER_LEVEL_Z - 3);
    let floor_h = 5;
    let total_h = stories * floor_h;
    let top_z = (gz - total_h).max(4);
    let wood = [110, 80, 50];
    let stone = [108, 104, 98];

    // Foundation slab
    fill_box(map, cx - hw, cy - hd, gz, cx + hw, cy + hd, (gz + 5).min(MAP_H as i32 - 1), true, stone);
    // Clear interior volume
    fill_box(map, cx - hw + 1, cy - hd + 1, top_z, cx + hw - 1, cy + hd - 1, gz - 1, false, [0, 0, 0]);

    for s in 0..stories {
        let fz = gz - s * floor_h;
        let cz = fz - floor_h;
        if s > 0 {
            fill_box(map, cx - hw, cy - hd, fz, cx + hw, cy + hd, fz, true, wood);
        }
        fill_box(map, cx - hw, cy - hd, cz, cx + hw, cy - hd, fz - 1, true, wall_rgb);
        fill_box(map, cx - hw, cy + hd, cz, cx + hw, cy + hd, fz - 1, true, wall_rgb);
        fill_box(map, cx - hw, cy - hd, cz, cx - hw, cy + hd, fz - 1, true, wall_rgb);
        fill_box(map, cx + hw, cy - hd, cz, cx + hw, cy + hd, fz - 1, true, wall_rgb);

        // Shootable window embrasures
        let wz = fz - 3;
        for ox in [-hw / 2, hw / 2] {
            fill_box(map, cx + ox, cy - hd, wz - 1, cx + ox + 1, cy - hd, wz + 1, false, [0, 0, 0]);
            fill_box(map, cx + ox, cy + hd, wz - 1, cx + ox + 1, cy + hd, wz + 1, false, [0, 0, 0]);
        }
        fill_box(map, cx - hw, cy - 1, wz - 1, cx - hw, cy + 1, wz + 1, false, [0, 0, 0]);
        fill_box(map, cx + hw, cy - 1, wz - 1, cx + hw, cy + 1, wz + 1, false, [0, 0, 0]);
    }

    // Wide open ground doorways + smooth outer approach grading
    fill_box(map, cx - 1, cy + hd, gz - 3, cx + 1, cy + hd, gz - 1, false, [0, 0, 0]);
    fill_box(map, cx - 1, cy - hd, gz - 3, cx + 1, cy - hd, gz - 1, false, [0, 0, 0]);
    fill_box(map, cx - hw, cy - 1, gz - 3, cx - hw, cy + 1, gz - 1, false, [0, 0, 0]);
    fill_box(map, cx + hw, cy - 1, gz - 3, cx + hw, cy + 1, gz - 1, false, [0, 0, 0]);
    for step in 1..=3 {
        let og_s = map.surface_z(cx, cy + hd + 4).min(WATER_LEVEL_Z - 1);
        let z_s = gz + ((og_s - gz) * step) / 4;
        fill_box(map, cx - 1, cy + hd + step, z_s - 4, cx + 1, cy + hd + step, z_s - 1, false, [0, 0, 0]);
        fill_box(map, cx - 1, cy + hd + step, z_s, cx + 1, cy + hd + step, (z_s + 2).min(MAP_H as i32 - 1), true, stone);

        let og_n = map.surface_z(cx, cy - hd - 4).min(WATER_LEVEL_Z - 1);
        let z_n = gz + ((og_n - gz) * step) / 4;
        fill_box(map, cx - 1, cy - hd - step, z_n - 4, cx + 1, cy - hd - step, z_n - 1, false, [0, 0, 0]);
        fill_box(map, cx - 1, cy - hd - step, z_n, cx + 1, cy - hd - step, (z_n + 2).min(MAP_H as i32 - 1), true, stone);

        let og_w = map.surface_z(cx - hw - 4, cy).min(WATER_LEVEL_Z - 1);
        let z_w = gz + ((og_w - gz) * step) / 4;
        fill_box(map, cx - hw - step, cy - 1, z_w - 4, cx - hw - step, cy + 1, z_w - 1, false, [0, 0, 0]);
        fill_box(map, cx - hw - step, cy - 1, z_w, cx - hw - step, cy + 1, (z_w + 2).min(MAP_H as i32 - 1), true, stone);

        let og_e = map.surface_z(cx + hw + 4, cy).min(WATER_LEVEL_Z - 1);
        let z_e = gz + ((og_e - gz) * step) / 4;
        fill_box(map, cx + hw + step, cy - 1, z_e - 4, cx + hw + step, cy + 1, z_e - 1, false, [0, 0, 0]);
        fill_box(map, cx + hw + step, cy - 1, z_e, cx + hw + step, cy + 1, (z_e + 2).min(MAP_H as i32 - 1), true, stone);
    }

    // Backfilled 1:1 interior staircases (6-neighbor collapse safe!)
    if stories >= 2 {
        for i in 0..floor_h {
            let sx = cx - hw + 2 + i;
            let sy = cy - hd + 2;
            fill_box(map, sx, sy, gz - 1 - i, sx, sy + 1, gz - 1, true, wood);
            if i < floor_h - 1 {
                fill_box(map, sx, sy, gz - floor_h - 3, sx, sy + 1, gz - floor_h, false, [0, 0, 0]);
            }
        }
    }
    if stories >= 3 {
        let f2 = gz - floor_h;
        for i in 0..floor_h {
            let sx = cx + hw - 2 - i;
            let sy = cy + hd - 3;
            fill_box(map, sx, sy, f2 - 1 - i, sx, sy + 1, gz - 1, true, wood);
            if i < floor_h - 1 {
                fill_box(map, sx, sy, f2 - floor_h - 3, sx, sy + 1, f2 - floor_h, false, [0, 0, 0]);
            }
        }
    }

    // Bombed-out roof slab with crenellated parapet
    fill_box(map, cx - hw, cy - hd, top_z - 1, cx + hw, cy + hd, top_z - 1, true, roof_rgb);
    if stories >= 3 {
        fill_box(map, cx - hw, cy - hd, top_z - 2, cx + hw, cy - hd, top_z - 2, true, wall_rgb);
        fill_box(map, cx - hw, cy + hd, top_z - 2, cx + hw, cy + hd, top_z - 2, true, wall_rgb);
        fill_box(map, cx - hw, cy - hd, top_z - 2, cx - hw, cy + hd, top_z - 2, true, wall_rgb);
        fill_box(map, cx + hw, cy - hd, top_z - 2, cx + hw, cy + hd, top_z - 2, true, wall_rgb);
    } else {
        fill_box(map, cx + 1, cy + 1, top_z - 1, cx + hw - 1, cy + hd - 1, top_z - 1, false, [0, 0, 0]);
    }
}

fn build_pillbox(map: &mut VoxelMap, cx: i32, cy: i32, face_east: bool) {
    let gz = map.surface_z(cx, cy).min(WATER_LEVEL_Z - 3);
    let concrete = [108, 110, 106];
    let sandbag = [156, 140, 100];
    fill_box(map, cx - 4, cy - 4, gz - 5, cx + 4, cy + 4, gz + 3, true, concrete);
    fill_box(map, cx - 3, cy - 3, gz - 4, cx + 3, cy + 3, gz - 1, false, [0, 0, 0]);
    let front_x = if face_east { cx + 4 } else { cx - 4 };
    let rear_x = if face_east { cx - 4 } else { cx + 4 };
    fill_box(map, front_x, cy - 2, gz - 3, front_x, cy + 2, gz - 2, false, [0, 0, 0]);
    fill_box(map, rear_x, cy - 1, gz - 3, rear_x, cy + 1, gz - 1, false, [0, 0, 0]);
    fill_box(map, front_x, cy - 4, gz - 1, front_x, cy - 4, gz - 1, true, sandbag);
    fill_box(map, front_x, cy + 4, gz - 1, front_x, cy + 4, gz - 1, true, sandbag);
}

fn build_team_fort(map: &mut VoxelMap, cx: i32, cy: i32, team_rgb: [u8; 3]) {
    let gz = map.surface_z(cx, cy).min(WATER_LEVEL_Z - 3);
    let sandbag = [152, 138, 100];
    let wood = [108, 80, 50];
    let floor_c = [98, 94, 86];
    fill_box(map, cx - 10, cy - 10, gz, cx + 10, cy + 10, (gz + 8).min(MAP_H as i32 - 1), true, floor_c);
    fill_box(map, cx - 10, cy - 10, gz - 8, cx + 10, cy + 10, gz - 1, false, [0, 0, 0]);
    fill_box(map, cx - 10, cy - 10, gz - 2, cx + 10, cy - 10, gz - 1, true, sandbag);
    fill_box(map, cx - 10, cy + 10, gz - 2, cx + 10, cy + 10, gz - 1, true, sandbag);
    fill_box(map, cx - 10, cy - 10, gz - 2, cx - 10, cy + 10, gz - 1, true, sandbag);
    fill_box(map, cx + 10, cy - 10, gz - 2, cx + 10, cy + 10, gz - 1, true, sandbag);
    fill_box(map, cx - 10, cy - 2, gz - 2, cx - 10, cy + 2, gz - 1, false, [0, 0, 0]);
    fill_box(map, cx + 10, cy - 2, gz - 2, cx + 10, cy + 2, gz - 1, false, [0, 0, 0]);
    fill_box(map, cx - 2, cy - 10, gz - 2, cx + 2, cy - 10, gz - 1, false, [0, 0, 0]);
    fill_box(map, cx - 2, cy + 10, gz - 2, cx + 2, cy + 10, gz - 1, false, [0, 0, 0]);

    for step in 1..=6 {
        let og_w = map.surface_z(cx - 17, cy).min(WATER_LEVEL_Z - 1);
        let zw = gz + ((og_w - gz) * step) / 6;
        fill_box(map, cx - 10 - step, cy - 2, zw - 5, cx - 10 - step, cy + 2, zw - 1, false, [0, 0, 0]);
        fill_box(map, cx - 10 - step, cy - 2, zw, cx - 10 - step, cy + 2, (zw + 3).min(MAP_H as i32 - 1), true, floor_c);

        let og_e = map.surface_z(cx + 17, cy).min(WATER_LEVEL_Z - 1);
        let ze = gz + ((og_e - gz) * step) / 6;
        fill_box(map, cx + 10 + step, cy - 2, ze - 5, cx + 10 + step, cy + 2, ze - 1, false, [0, 0, 0]);
        fill_box(map, cx + 10 + step, cy - 2, ze, cx + 10 + step, cy + 2, (ze + 3).min(MAP_H as i32 - 1), true, floor_c);

        let og_n = map.surface_z(cx, cy - 17).min(WATER_LEVEL_Z - 1);
        let zn = gz + ((og_n - gz) * step) / 6;
        fill_box(map, cx - 2, cy - 10 - step, zn - 5, cx + 2, cy - 10 - step, zn - 1, false, [0, 0, 0]);
        fill_box(map, cx - 2, cy - 10 - step, zn, cx + 2, cy - 10 - step, (zn + 3).min(MAP_H as i32 - 1), true, floor_c);

        let og_s = map.surface_z(cx, cy + 17).min(WATER_LEVEL_Z - 1);
        let zs = gz + ((og_s - gz) * step) / 6;
        fill_box(map, cx - 2, cy + 10 + step, zs - 5, cx + 2, cy + 10 + step, zs - 1, false, [0, 0, 0]);
        fill_box(map, cx - 2, cy + 10 + step, zs, cx + 2, cy + 10 + step, (zs + 3).min(MAP_H as i32 - 1), true, floor_c);
    }

    for px in [cx - 3, cx + 3] {
        for py in [cy - 3, cy + 3] {
            fill_box(map, px, py, gz - 4, px, py, gz - 1, true, wood);
        }
    }
    fill_box(map, cx - 3, cy - 3, gz - 5, cx + 3, cy + 3, gz - 5, true, team_rgb);
    fill_box(map, cx - 2, cy - 2, gz - 6, cx + 2, cy + 2, gz - 6, true, team_rgb);
}

fn build_stone_arch_bridge(map: &mut VoxelMap, cy: i32, x0: i32, x1: i32, deck_z: i32) {
    let stone = [118, 114, 106];
    let rail = [134, 128, 118];
    let cobble = [96, 92, 86];
    let span = (x1 - x0).max(1);
    for x in x0..=x1 {
        let t = ((x - x0) as f32 / span as f32) * 2.0 - 1.0;
        let arch = (1.0 - t * t) * 2.4;
        let z = (deck_z as f32 - arch).round() as i32;
        fill_box(map, x, cy - 4, z - 6, x, cy + 4, z - 1, false, [0, 0, 0]);
        fill_box(map, x, cy - 4, z, x, cy + 4, z, true, cobble);
        fill_box(map, x, cy - 4, z + 1, x, cy + 4, z + 1, true, stone);
        if x % 3 != 0 {
            fill_box(map, x, cy - 4, z - 1, x, cy - 4, z - 1, true, rail);
            fill_box(map, x, cy + 4, z - 1, x, cy + 4, z - 1, true, rail);
        }
        if x == x0 + span / 4 || x == (x0 + x1) / 2 || x == x1 - span / 4 {
            fill_box(map, x - 1, cy - 4, z + 1, x + 1, cy - 3, MAP_H as i32 - 1, true, stone);
            fill_box(map, x - 1, cy + 3, z + 1, x + 1, cy + 4, MAP_H as i32 - 1, true, stone);
        }
    }
    for (dir_x, edge_x) in [(-1i32, x0), (1i32, x1)] {
        let mut prev_z = deck_z;
        let bank_guess = map.surface_z(edge_x + dir_x * 8, cy).min(WATER_LEVEL_Z - 1);
        let steps = (bank_guess - deck_z).abs().max(6);
        for step in 1..=steps {
            let rx = edge_x + dir_x * step;
            let local_bank = map.surface_z(rx, cy).min(WATER_LEVEL_Z - 1);
            let fill_z = if step == steps {
                (prev_z + (local_bank - prev_z).clamp(-1, 1)).min(WATER_LEVEL_Z - 1)
            } else {
                let target_z = deck_z + ((bank_guess - deck_z) * step) / steps;
                (prev_z + (target_z - prev_z).clamp(-1, 1)).min(WATER_LEVEL_Z - 1)
            };
            prev_z = fill_z;
            fill_box(map, rx, cy - 4, fill_z - 6, rx, cy + 4, fill_z - 1, false, [0, 0, 0]);
            fill_box(map, rx, cy - 4, fill_z, rx, cy + 4, (fill_z + 4).min(MAP_H as i32 - 1), true, cobble);
        }
    }
}

fn build_timber_bridge(map: &mut VoxelMap, cy: i32, x0: i32, x1: i32, deck_z: i32) {
    let wood = [112, 82, 52];
    let post = [84, 58, 36];
    for x in x0..=x1 {
        fill_box(map, x, cy - 3, deck_z - 4, x, cy + 3, deck_z - 1, false, [0, 0, 0]);
        fill_box(map, x, cy - 3, deck_z, x, cy + 3, deck_z, true, wood);
        if x % 6 == 0 {
            fill_box(map, x, cy - 3, deck_z - 1, x, cy - 3, MAP_H as i32 - 1, true, post);
            fill_box(map, x, cy + 3, deck_z - 1, x, cy + 3, MAP_H as i32 - 1, true, post);
        } else if x % 3 == 0 {
            fill_box(map, x, cy - 3, deck_z - 1, x, cy - 3, deck_z - 1, true, post);
            fill_box(map, x, cy + 3, deck_z - 1, x, cy + 3, deck_z - 1, true, post);
        }
    }
    for (dir_x, edge_x) in [(-1i32, x0), (1i32, x1)] {
        let mut prev_z = deck_z;
        let bank_guess = map.surface_z(edge_x + dir_x * 7, cy).min(WATER_LEVEL_Z - 1);
        let steps = (bank_guess - deck_z).abs().max(5);
        for step in 1..=steps {
            let rx = edge_x + dir_x * step;
            let local_bank = map.surface_z(rx, cy).min(WATER_LEVEL_Z - 1);
            let fill_z = if step == steps {
                (prev_z + (local_bank - prev_z).clamp(-1, 1)).min(WATER_LEVEL_Z - 1)
            } else {
                let target_z = deck_z + ((bank_guess - deck_z) * step) / steps;
                (prev_z + (target_z - prev_z).clamp(-1, 1)).min(WATER_LEVEL_Z - 1)
            };
            prev_z = fill_z;
            fill_box(map, rx, cy - 3, fill_z - 4, rx, cy + 3, fill_z - 1, false, [0, 0, 0]);
            fill_box(map, rx, cy - 3, fill_z, rx, cy + 3, (fill_z + 3).min(MAP_H as i32 - 1), true, wood);
        }
    }
}

fn build_trench_north_south(map: &mut VoxelMap, base_x: i32, y0: i32, y1: i32, road_ys: &[i32]) {
    let timber = [92, 68, 44];
    let sandbag = [156, 140, 100];
    let river_side = if base_x < 256 { 1 } else { -1 };
    let rear = -river_side;
    for y in y0..=y1 {
        let zig = ((y as f32 * 0.14).sin() * 2.4).round() as i32;
        let cx = base_x + zig;
        let gz = map.surface_z(cx, y);
        if gz >= WATER_LEVEL_Z - 2 {
            continue;
        }
        if road_ys.iter().any(|&ry| (y - ry).abs() <= 4) {
            fill_box(map, cx - 3, y, gz - 4, cx + 3, y, gz - 1, false, [0, 0, 0]);
            fill_box(map, cx - 3, y, gz, cx + 3, y, (gz + 2).min(MAP_H as i32 - 1), true, timber);
            continue;
        }
        let floor_z = (gz + 2).min(WATER_LEVEL_Z - 2);
        fill_box(map, cx - 2, y, gz - 3, cx + 2, y, floor_z - 1, false, [0, 0, 0]);
        fill_box(map, cx - 2, y, floor_z, cx + 2, y, floor_z, true, timber);
        fill_box(map, cx - 3, y, gz, cx - 3, y, floor_z, true, timber);
        fill_box(map, cx + 3, y, gz, cx + 3, y, floor_z, true, timber);
        if (y % 9) > 2 {
            fill_box(map, cx - 3, y, gz - 1, cx - 3, y, gz - 1, true, sandbag);
            fill_box(map, cx + 3, y, gz - 1, cx + 3, y, gz - 1, true, sandbag);
        }
        if (y - y0) % 16 < 3 || y <= y0 + 2 || y >= y1 - 2 {
            let outer_gz = map.surface_z(cx + rear * 6, y).min(WATER_LEVEL_Z - 1);
            for step in 1..=4 {
                let ex = cx + rear * (1 + step);
                let ez = floor_z + ((outer_gz - floor_z) * step) / 4;
                fill_box(map, ex, y, ez - 4, ex, y, ez - 1, false, [0, 0, 0]);
                fill_box(map, ex, y, ez, ex, y, ez + 1, true, timber);
            }
        }
        if (y - y0) % 24 < 3 {
            let outer_gz = map.surface_z(cx + river_side * 6, y).min(WATER_LEVEL_Z - 1);
            for step in 1..=4 {
                let ex = cx + river_side * (1 + step);
                let ez = floor_z + ((outer_gz - floor_z) * step) / 4;
                fill_box(map, ex, y, ez - 4, ex, y, ez - 1, false, [0, 0, 0]);
                fill_box(map, ex, y, ez, ex, y, ez + 1, true, timber);
            }
        }
    }
}

fn near_any_clear(tx: i32, ty: i32, clear: &[(i32, i32, i32)]) -> bool {
    clear.iter().any(|&(cx, cy, r)| (tx - cx).abs() <= r && (ty - cy).abs() <= r)
}

fn scatter_trees_clear(
    map: &mut VoxelMap,
    rng: &mut StdRng,
    bounds: (i32, i32, i32, i32),
    count: usize,
    clear: &[(i32, i32, i32)],
    pine: bool,
    snow_cap: bool,
) {
    let trunk = [86, 62, 38];
    let leaf = if pine { [36, 72, 42] } else { [48, 86, 40] };
    let leaf_top = if snow_cap { [226, 232, 238] } else { [58, 98, 46] };
    for _ in 0..count {
        let tx = rng.gen_range(bounds.0..bounds.1);
        let ty = rng.gen_range(bounds.2..bounds.3);
        if near_any_clear(tx, ty, clear) {
            continue;
        }
        let gz = map.surface_z(tx, ty);
        if gz >= WATER_LEVEL_Z - 2 || gz < 12 {
            continue;
        }
        let th = rng.gen_range(5..9);
        fill_box(map, tx, ty, gz - th, tx, ty, gz - 1, true, trunk);
        if pine {
            fill_box(map, tx - 2, ty - 2, gz - th + 1, tx + 2, ty + 2, gz - th + 2, true, leaf);
            fill_box(map, tx - 1, ty - 1, gz - th - 1, tx + 1, ty + 1, gz - th, true, leaf);
            map.set_raw(tx, ty, gz - th - 2, true, leaf_top);
        } else {
            fill_box(map, tx - 2, ty - 2, gz - th - 2, tx + 2, ty + 2, gz - th, true, leaf);
            fill_box(map, tx - 1, ty - 1, gz - th - 3, tx + 1, ty + 1, gz - th - 3, true, leaf_top);
        }
    }
}

fn scatter_craters_clear(
    map: &mut VoxelMap,
    rng: &mut StdRng,
    bounds: (i32, i32, i32, i32),
    count: usize,
    clear: &[(i32, i32, i32)],
) {
    for _ in 0..count {
        let cx = rng.gen_range(bounds.0..bounds.1);
        let cy = rng.gen_range(bounds.2..bounds.3);
        if near_any_clear(cx, cy, clear) {
            continue;
        }
        let gz = map.surface_z(cx, cy);
        if gz >= WATER_LEVEL_Z - 2 {
            continue;
        }
        let r = rng.gen_range(1.4f32..1.9f32);
        let _ = map.carve_sphere(glam::IVec3::new(cx, cy, gz), r);
    }
}

fn build_palm_tree(map: &mut VoxelMap, tx: i32, ty: i32, h: i32) {
    let gz = map.surface_z(tx, ty);
    if gz >= WATER_LEVEL_Z - 2 || gz < 12 {
        return;
    }
    let trunk = [126, 94, 62];
    let frond = [62, 114, 48];
    fill_box(map, tx, ty, gz - h, tx, ty, gz - 1, true, trunk);
    fill_box(map, tx - 3, ty, gz - h - 1, tx + 3, ty, gz - h - 1, true, frond);
    fill_box(map, tx, ty - 3, gz - h - 1, tx, ty + 3, gz - h - 1, true, frond);
    fill_box(map, tx - 1, ty - 1, gz - h - 2, tx + 1, ty + 1, gz - h - 2, true, frond);
}

fn build_nyc_taxi(map: &mut VoxelMap, cx: i32, cy: i32, gz: i32) {
    let taxi_yellow = [236, 186, 28];
    let wheel_black = [34, 36, 40];
    let glass_blue = [124, 164, 194];
    let headlight = [246, 236, 168];
    let taillight = [204, 42, 36];
    let checker_w = [236, 236, 232];
    let checker_b = [36, 36, 40];
    let beacon = [248, 242, 204];

    fill_box(map, cx - 2, cy - 1, gz - 1, cx + 2, cy + 1, gz - 1, true, taxi_yellow);
    for wx in [cx - 1, cx + 1] {
        map.set_raw(wx, cy - 1, gz - 1, true, wheel_black);
        map.set_raw(wx, cy + 1, gz - 1, true, wheel_black);
    }
    map.set_raw(cx, cy - 1, gz - 1, true, checker_w);
    map.set_raw(cx, cy + 1, gz - 1, true, checker_b);
    map.set_raw(cx + 2, cy - 1, gz - 1, true, headlight);
    map.set_raw(cx + 2, cy + 1, gz - 1, true, headlight);
    map.set_raw(cx - 2, cy - 1, gz - 1, true, taillight);
    map.set_raw(cx - 2, cy + 1, gz - 1, true, taillight);
    fill_box(map, cx - 1, cy - 1, gz - 2, cx + 1, cy + 1, gz - 2, true, taxi_yellow);
    for wy in [cy - 1, cy, cy + 1] {
        map.set_raw(cx - 1, wy, gz - 2, true, glass_blue);
        map.set_raw(cx + 1, wy, gz - 2, true, glass_blue);
    }
    map.set_raw(cx, cy, gz - 3, true, beacon);
}

#[allow(clippy::too_many_arguments)]
fn build_art_deco_tower(
    map: &mut VoxelMap,
    cx: i32,
    cy: i32,
    hw: i32,
    hd: i32,
    gz: i32,
    top_z: i32,
    wall: [u8; 3],
    trim: [u8; 3],
    has_spire: bool,
    has_water_tower: bool,
    marquee: Option<[u8; 3]>,
    face_dir_y: i32,
) {
    let win_lit = [236, 208, 126];
    let win_dark = [54, 68, 84];
    let spire_steel = [188, 196, 206];
    let cedar_wood = [126, 92, 60];
    let stilt_dark = [62, 64, 68];

    fill_box(map, cx - hw, cy - hd, top_z, cx + hw, cy + hd, gz - 1, true, wall);
    let mid_z = (top_z + gz) / 2;
    fill_box(map, cx - hw, cy - hd, mid_z, cx + hw, cy + hd, mid_z, true, trim);
    fill_box(map, cx - hw, cy - hd, top_z, cx + hw, cy + hd, top_z, true, trim);

    let upper_top = (top_z - 6).max(12);
    let uhw = (hw - 2).max(2);
    let uhd = (hd - 2).max(2);
    fill_box(map, cx - uhw, cy - uhd, upper_top, cx + uhw, cy + uhd, top_z - 1, true, wall);
    fill_box(map, cx - uhw, cy - uhd, upper_top, cx + uhw, cy + uhd, upper_top, true, trim);

    let fy = cy + face_dir_y * hd;
    for z in (top_z + 2..gz - 4).step_by(3) {
        for x in (cx - hw + 1..=cx + hw - 1).step_by(2) {
            let lit = ((x * 7 + z * 13 + cx) & 3) != 0;
            map.set_raw(x, fy, z, true, if lit { win_lit } else { win_dark });
            map.set_raw(x, fy, z + 1, true, if lit { win_lit } else { win_dark });
        }
    }
    for z in (top_z + 3..gz - 5).step_by(3) {
        for y in (cy - hd + 1..=cy + hd - 1).step_by(2) {
            let lit = ((y * 5 + z * 11 + cy) & 3) == 0;
            map.set_raw(cx - hw, y, z, true, if lit { win_lit } else { win_dark });
            map.set_raw(cx + hw, y, z, true, if lit { win_lit } else { win_dark });
        }
    }

    if let Some(mcol) = marquee {
        let my = fy + face_dir_y;
        fill_box(map, cx - (hw - 1).max(2), my, 38, cx + (hw - 1).max(2), my, 46, true, [242, 232, 184]);
        fill_box(map, cx - (hw - 2).max(1), my, 39, cx + (hw - 2).max(1), my, 45, true, mcol);
        for bx in (cx - (hw - 2).max(1)..=cx + (hw - 2).max(1)).step_by(2) {
            map.set_raw(bx, my, 42, true, [250, 246, 224]);
        }
    }

    if has_spire {
        let crown_z = (upper_top - 4).max(10);
        fill_box(map, cx - 2, cy - 2, crown_z, cx + 2, cy + 2, upper_top - 1, true, spire_steel);
        fill_box(map, cx - 1, cy - 1, crown_z - 2, cx + 1, cy + 1, crown_z - 1, true, spire_steel);
        fill_box(map, cx, cy, crown_z - 6, cx, cy, crown_z - 3, true, spire_steel);
        map.set_raw(cx, cy, crown_z - 7, true, [246, 66, 56]);
    } else if has_water_tower {
        let wt_x = cx - 2;
        let bz = upper_top - 1;
        for (sx, sy) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
            fill_box(map, wt_x + sx, cy + sy, bz - 1, wt_x + sx, cy + sy, bz, true, stilt_dark);
        }
        fill_box(map, wt_x - 1, cy - 1, bz - 4, wt_x + 1, cy + 1, bz - 2, true, cedar_wood);
        map.set_raw(wt_x, cy, bz - 5, true, stilt_dark);
    }
}

// ============================================================
// Tactical Cover, Props, Vehicles & Building Placement Helpers
// ============================================================

fn is_dry_spot(map: &VoxelMap, cx: i32, cy: i32, r: i32) -> bool {
    for (ox, oy) in [(0, 0), (-r, -r), (r, -r), (-r, r), (r, r)] {
        let px = cx + ox;
        let py = cy + oy;
        if !(16..496).contains(&px) || !(16..496).contains(&py) {
            return false;
        }
        let gz = map.surface_z(px, py);
        if gz >= WATER_LEVEL_Z - 1 || gz <= 10 {
            return false;
        }
    }
    true
}

fn footprint_max_gz(map: &VoxelMap, cx: i32, cy: i32, rx: i32, ry: i32) -> Option<i32> {
    let mut max_gz = 0i32;
    for dy in -ry..=ry {
        for dx in -rx..=rx {
            let px = cx + dx;
            let py = cy + dy;
            if !(12..500).contains(&px) || !(12..500).contains(&py) {
                return None;
            }
            let gz = map.surface_z(px, py);
            if gz >= WATER_LEVEL_Z - 1 || gz <= 8 {
                return None;
            }
            max_gz = max_gz.max(gz);
        }
    }
    Some(max_gz)
}

#[allow(clippy::too_many_arguments)]
fn build_ruined_wall_l(
    map: &mut VoxelMap,
    cx: i32,
    cy: i32,
    len_x: i32,
    len_y: i32,
    h: i32,
    orient: u8,
    rgb: [u8; 3],
    clear: &[(i32, i32, i32)],
) {
    let dx_dir = if orient & 1 == 0 { 1 } else { -1 };
    let dy_dir = if orient & 2 == 0 { 1 } else { -1 };
    let x_end = cx + dx_dir * len_x;
    let y_end = cy + dy_dir * len_y;
    let mut base_gz = 0i32;
    for s in 0..=len_x {
        let px = cx + dx_dir * s;
        if !(12..500).contains(&px) || !(12..500).contains(&cy) || near_any_clear(px, cy, clear) {
            return;
        }
        let gz = map.surface_z(px, cy);
        if gz >= WATER_LEVEL_Z - 1 || gz <= 8 {
            return;
        }
        base_gz = base_gz.max(gz);
    }
    for s in 0..=len_y {
        let py = cy + dy_dir * s;
        if !(12..500).contains(&cx) || !(12..500).contains(&py) || near_any_clear(cx, py, clear) {
            return;
        }
        let gz = map.surface_z(cx, py);
        if gz >= WATER_LEVEL_Z - 1 || gz <= 8 {
            return;
        }
        base_gz = base_gz.max(gz);
    }
    let foot_z = (base_gz + 2).min(MAP_H as i32 - 1);
    let top_z = (base_gz - h).max(6);
    fill_box(map, cx, cy, top_z, x_end, cy, foot_z, true, rgb);
    fill_box(map, cx, cy, top_z, cx, y_end, foot_z, true, rgb);
    // Ruined stepped ends / peep notches for tactical sightline break + realism
    map.set_raw(x_end, cy, top_z, false, [0, 0, 0]);
    map.set_raw(cx, y_end, top_z, false, [0, 0, 0]);
    if h >= 3 && len_x >= 4 {
        map.set_raw(cx + dx_dir * (len_x / 2), cy, top_z, false, [0, 0, 0]);
    }
}

fn build_crate_cluster(map: &mut VoxelMap, cx: i32, cy: i32, rgb: [u8; 3], accent: [u8; 3]) {
    let Some(base_gz) = footprint_max_gz(map, cx, cy, 3, 2) else {
        return;
    };
    let gz = map.surface_z(cx, cy).min(WATER_LEVEL_Z - 3);
    let foot_z = (base_gz + 2).min(MAP_H as i32 - 1);
    fill_box(map, cx - 2, cy - 1, gz - 2, cx, cy + 1, foot_z, true, rgb);
    fill_box(map, cx + 1, cy - 1, gz - 1, cx + 2, cy + 1, foot_z, true, accent);
    fill_box(map, cx - 1, cy, gz - 3, cx, cy, gz - 3, true, accent);
}

fn build_boulder_cluster(map: &mut VoxelMap, cx: i32, cy: i32, r: i32, rock_rgb: [u8; 3], cap_rgb: Option<[u8; 3]>) {
    let Some(base_gz) = footprint_max_gz(map, cx, cy, r, r) else {
        return;
    };
    let gz = map.surface_z(cx, cy).min(WATER_LEVEL_Z - 3);
    let foot_z = (base_gz + 3).min(MAP_H as i32 - 1);
    let h = (r + 1).clamp(2, 5);
    for dy in -r..=r {
        for dx in -r..=r {
            let d2 = dx * dx + dy * dy;
            if d2 <= r * r + 1 {
                let falloff = ((d2 as f32).sqrt() / (r.max(1) as f32 + 0.5)).clamp(0.0, 1.0);
                let col_h = ((1.0 - falloff * 0.65) * h as f32).round().max(1.0) as i32;
                let top_z = (gz - col_h).max(6);
                for z in top_z..=foot_z {
                    let c = if z == top_z {
                        cap_rgb.unwrap_or(rock_rgb)
                    } else {
                        rock_rgb
                    };
                    map.set_raw(cx + dx, cy + dy, z, true, jitter(c, cx + dx, cy + dy, z));
                }
            }
        }
    }
}

fn build_vehicle_cover(map: &mut VoxelMap, cx: i32, cy: i32, variant: u8) {
    let (rx, ry) = match variant {
        1 | 4 => (2, 4),
        _ => (4, 2),
    };
    let Some(base_gz) = footprint_max_gz(map, cx, cy, rx, ry) else {
        return;
    };
    let gz = map.surface_z(cx, cy).min(WATER_LEVEL_Z - 3);
    let foot_z = (base_gz + 1).min(MAP_H as i32 - 1);
    let wheel = [30, 32, 36];
    let glass = [110, 152, 184];
    let headlight = [246, 236, 168];
    match variant {
        // Olive military cargo truck (X-axis)
        0 => {
            let olive = [74, 88, 56];
            let canvas = [116, 110, 82];
            fill_box(map, cx - 3, cy - 1, gz - 1, cx + 3, cy + 1, foot_z, true, olive);
            fill_box(map, cx - 3, cy - 1, gz - 3, cx + 1, cy + 1, gz - 2, true, canvas);
            fill_box(map, cx + 2, cy - 1, gz - 2, cx + 2, cy + 1, gz - 2, true, glass);
            for wx in [cx - 2, cx + 2] {
                map.set_raw(wx, cy - 1, gz - 1, true, wheel);
                map.set_raw(wx, cy + 1, gz - 1, true, wheel);
            }
            map.set_raw(cx + 3, cy - 1, gz - 1, true, headlight);
            map.set_raw(cx + 3, cy + 1, gz - 1, true, headlight);
        }
        // Olive military cargo truck (Y-axis)
        1 => {
            let olive = [74, 88, 56];
            let canvas = [116, 110, 82];
            fill_box(map, cx - 1, cy - 3, gz - 1, cx + 1, cy + 3, foot_z, true, olive);
            fill_box(map, cx - 1, cy - 3, gz - 3, cx + 1, cy + 1, gz - 2, true, canvas);
            fill_box(map, cx - 1, cy + 2, gz - 2, cx + 1, cy + 2, gz - 2, true, glass);
            for wy in [cy - 2, cy + 2] {
                map.set_raw(cx - 1, wy, gz - 1, true, wheel);
                map.set_raw(cx + 1, wy, gz - 1, true, wheel);
            }
        }
        // Burned civilian sedan wreck
        2 => {
            let hull = [72, 68, 66];
            fill_box(map, cx - 2, cy - 1, gz - 1, cx + 2, cy + 1, foot_z, true, hull);
            fill_box(map, cx - 1, cy - 1, gz - 2, cx + 1, cy + 1, gz - 2, true, [54, 52, 50]);
            for wx in [cx - 1, cx + 1] {
                map.set_raw(wx, cy - 1, gz - 1, true, wheel);
                map.set_raw(wx, cy + 1, gz - 1, true, wheel);
            }
        }
        // Iconic London Red Double-Decker Bus (X-axis)
        3 => {
            let bus_red = [196, 36, 34];
            let cream_band = [232, 224, 198];
            fill_box(map, cx - 4, cy - 1, gz - 4, cx + 4, cy + 1, foot_z, true, bus_red);
            fill_box(map, cx - 4, cy - 1, gz - 2, cx + 4, cy + 1, gz - 2, true, cream_band);
            for wx in [cx - 3, cx - 1, cx + 1, cx + 3] {
                map.set_raw(wx, cy - 1, gz - 3, true, glass);
                map.set_raw(wx, cy + 1, gz - 3, true, glass);
            }
            for wx in [cx - 3, cx + 3] {
                map.set_raw(wx, cy - 1, gz - 1, true, wheel);
                map.set_raw(wx, cy + 1, gz - 1, true, wheel);
            }
            map.set_raw(cx + 4, cy - 1, gz - 1, true, headlight);
            map.set_raw(cx + 4, cy + 1, gz - 1, true, headlight);
        }
        // Iconic London Red Double-Decker Bus (Y-axis)
        4 => {
            let bus_red = [196, 36, 34];
            let cream_band = [232, 224, 198];
            fill_box(map, cx - 1, cy - 4, gz - 4, cx + 1, cy + 4, foot_z, true, bus_red);
            fill_box(map, cx - 1, cy - 4, gz - 2, cx + 1, cy + 4, gz - 2, true, cream_band);
            for wy in [cy - 3, cy - 1, cy + 1, cy + 3] {
                map.set_raw(cx - 1, wy, gz - 3, true, glass);
                map.set_raw(cx + 1, wy, gz - 3, true, glass);
            }
            for wy in [cy - 3, cy + 3] {
                map.set_raw(cx - 1, wy, gz - 1, true, wheel);
                map.set_raw(cx + 1, wy, gz - 1, true, wheel);
            }
            map.set_raw(cx - 1, cy + 4, gz - 1, true, headlight);
            map.set_raw(cx + 1, cy + 4, gz - 1, true, headlight);
        }
        // Burned Stalingrad streetcar/tram shell
        _ => {
            let rust = [108, 66, 54];
            let soot = [54, 54, 58];
            fill_box(map, cx - 4, cy - 1, gz - 3, cx + 4, cy + 1, foot_z, true, rust);
            fill_box(map, cx - 3, cy, gz - 2, cx + 3, cy, gz - 1, false, [0, 0, 0]);
            fill_box(map, cx - 4, cy - 1, gz - 3, cx + 4, cy + 1, gz - 3, true, soot);
        }
    }
}

fn build_hedgerow_segment(
    map: &mut VoxelMap,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    foliage: [u8; 3],
    dirt: [u8; 3],
    clear: &[(i32, i32, i32)],
) {
    let dx = (x1 - x0) as f32;
    let dy = (y1 - y0) as f32;
    let steps = dx.abs().max(dy.abs()).max(1.0) as i32;
    for i in 0..=steps {
        // Leave wide 4-block infantry gaps every 16 blocks so bots flank cleanly!
        if (i % 16) >= 12 {
            continue;
        }
        let t = i as f32 / steps as f32;
        let cx = (x0 as f32 + dx * t).round() as i32;
        let cy = (y0 as f32 + dy * t).round() as i32;
        if near_any_clear(cx, cy, clear) {
            continue;
        }
        let gz = map.surface_z(cx, cy);
        if gz >= WATER_LEVEL_Z - 1 || gz <= 10 {
            continue;
        }
        fill_box(map, cx, cy, gz - 1, cx, cy, gz + 1, true, dirt);
        let h = if (i % 3) == 0 { 3 } else { 2 };
        fill_box(map, cx, cy, (gz - h).max(6), cx, cy, gz - 2, true, foliage);
        map.set_raw(cx, cy, gz - 1, true, jitter(dirt, cx, cy, gz - 1));
    }
}

fn build_market_stall(map: &mut VoxelMap, cx: i32, cy: i32, canopy: [u8; 3], post: [u8; 3], crate_rgb: [u8; 3]) {
    let Some(base_gz) = footprint_max_gz(map, cx, cy, 3, 2) else {
        return;
    };
    let gz = map.surface_z(cx, cy).min(WATER_LEVEL_Z - 3);
    let foot_z = (base_gz + 1).min(MAP_H as i32 - 1);
    fill_box(map, cx - 3, cy - 2, gz - 4, cx + 3, cy + 2, gz - 4, true, canopy);
    for (px, py) in [(-3, -2), (3, -2), (-3, 2), (3, 2)] {
        fill_box(map, cx + px, cy + py, gz - 3, cx + px, cy + py, foot_z, true, post);
    }
    fill_box(map, cx - 2, cy - 1, gz - 1, cx + 2, cy + 1, foot_z, true, crate_rgb);
}

fn build_sandbag_line(map: &mut VoxelMap, x0: i32, y0: i32, x1: i32, y1: i32, sandbag: [u8; 3], clear: &[(i32, i32, i32)]) {
    let dx = (x1 - x0) as f32;
    let dy = (y1 - y0) as f32;
    let steps = dx.abs().max(dy.abs()).max(1.0) as i32;
    for i in 0..=steps {
        if (i % 10) >= 8 {
            continue;
        }
        let t = i as f32 / steps as f32;
        let cx = (x0 as f32 + dx * t).round() as i32;
        let cy = (y0 as f32 + dy * t).round() as i32;
        if near_any_clear(cx, cy, clear) {
            continue;
        }
        let gz = map.surface_z(cx, cy);
        if gz >= WATER_LEVEL_Z - 1 || gz <= 10 {
            continue;
        }
        fill_box(map, cx, cy, gz - 1, cx, cy, gz + 1, true, sandbag);
    }
}

fn build_field_bunker(map: &mut VoxelMap, cx: i32, cy: i32, face_dx: i32, face_dy: i32, clear: &[(i32, i32, i32)]) -> bool {
    if near_any_clear(cx, cy, clear) {
        return false;
    }
    let Some(base_gz) = footprint_max_gz(map, cx, cy, 3, 3) else {
        return false;
    };
    let gz = map.surface_z(cx, cy).min(WATER_LEVEL_Z - 3);
    let foot_z = (base_gz + 3).min(MAP_H as i32 - 1);
    let concrete = [110, 112, 108];
    let sandbag = [156, 140, 100];
    fill_box(map, cx - 3, cy - 3, gz - 4, cx + 3, cy + 3, foot_z, true, concrete);
    fill_box(map, cx - 2, cy - 2, gz - 3, cx + 2, cy + 2, gz - 1, false, [0, 0, 0]);
    if face_dx != 0 {
        let fx = cx + face_dx * 3;
        let rx = cx - face_dx * 3;
        fill_box(map, fx, cy - 1, gz - 2, fx, cy + 1, gz - 2, false, [0, 0, 0]);
        fill_box(map, rx, cy - 1, gz - 3, rx, cy + 1, gz - 1, false, [0, 0, 0]);
        fill_box(map, fx, cy - 3, gz - 1, fx, cy - 3, gz - 1, true, sandbag);
        fill_box(map, fx, cy + 3, gz - 1, fx, cy + 3, gz - 1, true, sandbag);
    } else {
        let fy = cy + face_dy * 3;
        let ry = cy - face_dy * 3;
        fill_box(map, cx - 1, fy, gz - 2, cx + 1, fy, gz - 2, false, [0, 0, 0]);
        fill_box(map, cx - 1, ry, gz - 3, cx + 1, ry, gz - 1, false, [0, 0, 0]);
        fill_box(map, cx - 3, fy, gz - 1, cx - 3, fy, gz - 1, true, sandbag);
        fill_box(map, cx + 3, fy, gz - 1, cx + 3, fy, gz - 1, true, sandbag);
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn place_house_safe(
    map: &mut VoxelMap,
    overwatch: &mut Vec<(bool, Vec3)>,
    is_blue: bool,
    cx: i32,
    cy: i32,
    w: i32,
    d: i32,
    stories: i32,
    wall_rgb: [u8; 3],
    roof_rgb: [u8; 3],
    clear: &[(i32, i32, i32)],
) -> Option<(i32, i32, i32)> {
    let hw = w / 2;
    let hd = d / 2;
    let rad = w.max(d) / 2 + 1;
    // Check center, foundation corners, and outer doorway aprons against protected zones
    for (ox, oy) in [
        (0, 0), (-hw, -hd), (hw, -hd), (-hw, hd), (hw, hd),
        (-(hw + 3), 0), (hw + 3, 0), (0, -(hd + 3)), (0, hd + 3),
    ] {
        if near_any_clear(cx + ox, cy + oy, clear) {
            return None;
        }
    }
    if !is_dry_spot(map, cx, cy, rad) {
        return None;
    }
    let hgz = map.surface_z(cx, cy).min(WATER_LEVEL_Z - 3);
    build_enterable_house(map, cx, cy, w, d, stories, wall_rgb, roof_rgb);
    let ox = cx + if is_blue { w / 2 - 1 } else { -(w / 2 - 1) };
    let perch_y2 = (MAP_H as i32 - (hgz - 5)) as f32;
    overwatch.push((is_blue, Vec3::new(ox as f32 + 0.5, perch_y2, cy as f32 + 0.5)));
    if stories >= 3 {
        let perch_y3 = (MAP_H as i32 - (hgz - 10)) as f32;
        overwatch.push((is_blue, Vec3::new(ox as f32 + 0.5, perch_y3, cy as f32 + 0.5)));
    }
    Some((cx, cy, w.max(d) / 2 + 5))
}

// ============================================================
// Cycle 56 — Large-Scale Architectural & Biome Builders
// ============================================================

fn footprint_clear(cx: i32, cy: i32, hw: i32, hd: i32, clear: &[(i32, i32, i32)]) -> bool {
    !clear.iter().any(|&(x, y, r)| (cx - x).abs() <= hw + r && (cy - y).abs() <= hd + r)
}

/// 26x22m walled tactical compound with an enterable 2F main house, 3 wide archways, and courtyard cover.
#[allow(clippy::too_many_arguments)]
fn build_compound(
    map: &mut VoxelMap,
    overwatch: &mut Vec<(bool, Vec3)>,
    is_blue: bool,
    cx: i32,
    cy: i32,
    wall_rgb: [u8; 3],
    roof_rgb: [u8; 3],
    court_rgb: [u8; 3],
    clear: &[(i32, i32, i32)],
) -> Option<(i32, i32, i32)> {
    let hw = 13i32;
    let hd = 11i32;
    if !footprint_clear(cx, cy, hw, hd, clear) {
        return None;
    }
    let Some(base_gz) = footprint_max_gz(map, cx, cy, hw, hd) else {
        return None;
    };
    let gz = map.surface_z(cx, cy).min(base_gz).min(WATER_LEVEL_Z - 2);
    let foot_z = (base_gz + 2).min(MAP_H as i32 - 1);
    let wall_top = (gz - 3).max(8);
    let lintel_z = (gz - 4).max(7);

    // Paved courtyard slab grounded cleanly into slopes
    fill_box(map, cx - hw, cy - hd, gz, cx + hw, cy + hd, foot_z, true, court_rgb);
    fill_box(map, cx - hw + 1, cy - hd + 1, gz - 6, cx + hw - 1, cy + hd - 1, gz - 1, false, [0, 0, 0]);

    // Solid crenellated masonry perimeter walls
    fill_box(map, cx - hw, cy - hd, wall_top, cx + hw, cy - hd, gz - 1, true, wall_rgb);
    fill_box(map, cx - hw, cy + hd, wall_top, cx + hw, cy + hd, gz - 1, true, wall_rgb);
    fill_box(map, cx - hw, cy - hd, wall_top, cx - hw, cy + hd, gz - 1, true, wall_rgb);
    fill_box(map, cx + hw, cy - hd, wall_top, cx + hw, cy + hd, gz - 1, true, wall_rgb);
    for x in (cx - hw..=cx + hw).step_by(3) {
        map.set_raw(x, cy - hd, lintel_z, true, roof_rgb);
        map.set_raw(x, cy + hd, lintel_z, true, roof_rgb);
    }
    for y in (cy - hd..=cy + hd).step_by(3) {
        map.set_raw(cx - hw, y, lintel_z, true, roof_rgb);
        map.set_raw(cx + hw, y, lintel_z, true, roof_rgb);
    }

    // 3 wide 4-block open archways (N, S, and front-facing E/W) with solid headers & smooth approaches
    fill_box(map, cx - 2, cy - hd, gz - 3, cx + 1, cy - hd, gz - 1, false, [0, 0, 0]);
    fill_box(map, cx - 3, cy - hd, lintel_z, cx + 2, cy - hd, lintel_z, true, wall_rgb);
    fill_box(map, cx - 2, cy + hd, gz - 3, cx + 1, cy + hd, gz - 1, false, [0, 0, 0]);
    fill_box(map, cx - 3, cy + hd, lintel_z, cx + 2, cy + hd, lintel_z, true, wall_rgb);
    let front_x = if is_blue { cx + hw } else { cx - hw };
    let front_dir = if is_blue { 1 } else { -1 };
    fill_box(map, front_x, cy - 2, gz - 3, front_x, cy + 1, gz - 1, false, [0, 0, 0]);
    fill_box(map, front_x, cy - 3, lintel_z, front_x, cy + 2, lintel_z, true, wall_rgb);

    // Rear 4-block opening too so nobody gets trapped in the compound!
    let rear_x = if is_blue { cx - hw } else { cx + hw };
    fill_box(map, rear_x, cy - 2, gz - 3, rear_x, cy + 1, gz - 1, false, [0, 0, 0]);
    fill_box(map, rear_x, cy - 3, lintel_z, rear_x, cy + 2, lintel_z, true, wall_rgb);

    for step in 1..=3i32 {
        for (gx, gy, dx, dy) in [
            (cx, cy - hd, 0, -1),
            (cx, cy + hd, 0, 1),
            (front_x, cy, front_dir, 0),
            (rear_x, cy, -front_dir, 0),
        ] {
            let og = map.surface_z(gx + dx * 4, gy + dy * 4).min(WATER_LEVEL_Z - 1);
            let sz = gz + ((og - gz) * step) / 4;
            let px = gx + dx * step;
            let py = gy + dy * step;
            if dx == 0 {
                fill_box(map, cx - 2, py, sz - 4, cx + 1, py, sz - 1, false, [0, 0, 0]);
                fill_box(map, cx - 2, py, sz, cx + 1, py, (sz + 2).min(MAP_H as i32 - 1), true, court_rgb);
            } else {
                fill_box(map, px, cy - 2, sz - 4, px, cy + 1, sz - 1, false, [0, 0, 0]);
                fill_box(map, px, cy - 2, sz, px, cy + 1, (sz + 2).min(MAP_H as i32 - 1), true, court_rgb);
            }
        }
    }

    // Enterable 2F main house offset 3 blocks so its grading stays inside the perimeter wall & preserves all 4 gate lintels!
    let hx = if is_blue { cx - 3 } else { cx + 3 };
    let hgz = map.surface_z(hx, cy).min(WATER_LEVEL_Z - 3);
    build_enterable_house(map, hx, cy, 12, 12, 2, wall_rgb, roof_rgb);
    let ox = hx + if is_blue { 5 } else { -5 };
    overwatch.push((is_blue, Vec3::new(ox as f32 + 0.5, (MAP_H as i32 - (hgz - 5)) as f32, cy as f32 + 0.5)));

    // Tactical interior crate cover on the courtyard side (offset clear of all gate lanes!)
    let crate_x = if is_blue { cx + 7 } else { cx - 7 };
    fill_box(map, crate_x - 1, cy + 5, gz - 2, crate_x + 1, cy + 6, gz - 1, true, [132, 96, 56]);
    fill_box(map, crate_x - 1, cy - 6, gz - 1, crate_x + 1, cy - 5, gz - 1, true, [156, 140, 100]);

    Some((cx, cy, 16))
}

/// Large enterable industrial hall / barn / dock warehouse with truck doors, skylight roof & 2F catwalk.
#[allow(clippy::too_many_arguments)]
fn build_warehouse(
    map: &mut VoxelMap,
    overwatch: &mut Vec<(bool, Vec3)>,
    is_blue: bool,
    cx: i32,
    cy: i32,
    w: i32,
    d: i32,
    wall_rgb: [u8; 3],
    roof_rgb: [u8; 3],
    clear: &[(i32, i32, i32)],
) -> Option<(i32, i32, i32)> {
    let hw = w / 2;
    let hd = d / 2;
    if !footprint_clear(cx, cy, hw, hd, clear) {
        return None;
    }
    let Some(base_gz) = footprint_max_gz(map, cx, cy, hw, hd) else {
        return None;
    };
    let gz = map.surface_z(cx, cy).min(base_gz).min(WATER_LEVEL_Z - 2);
    let foot_z = (base_gz + 3).min(MAP_H as i32 - 1);
    let top_z = (gz - 8).max(8);
    let wood = [110, 80, 50];
    let stone = [104, 100, 96];

    // Foundation slab & clear interior volume
    fill_box(map, cx - hw, cy - hd, gz, cx + hw, cy + hd, foot_z, true, stone);
    fill_box(map, cx - hw + 1, cy - hd + 1, top_z, cx + hw - 1, cy + hd - 1, gz - 1, false, [0, 0, 0]);

    // Outer walls
    fill_box(map, cx - hw, cy - hd, top_z, cx + hw, cy - hd, gz - 1, true, wall_rgb);
    fill_box(map, cx - hw, cy + hd, top_z, cx + hw, cy + hd, gz - 1, true, wall_rgb);
    fill_box(map, cx - hw, cy - hd, top_z, cx - hw, cy + hd, gz - 1, true, wall_rgb);
    fill_box(map, cx + hw, cy - hd, top_z, cx + hw, cy + hd, gz - 1, true, wall_rgb);

    // Wide 6-block truck doors on both ends & 4-block side doors + smooth 3-step outer grading
    fill_box(map, cx - hw, cy - 3, gz - 4, cx - hw, cy + 2, gz - 1, false, [0, 0, 0]);
    fill_box(map, cx + hw, cy - 3, gz - 4, cx + hw, cy + 2, gz - 1, false, [0, 0, 0]);
    fill_box(map, cx - 2, cy - hd, gz - 4, cx + 1, cy - hd, gz - 1, false, [0, 0, 0]);
    fill_box(map, cx - 2, cy + hd, gz - 4, cx + 1, cy + hd, gz - 1, false, [0, 0, 0]);
    for step in 1..=3i32 {
        let og_w = map.surface_z(cx - hw - 4, cy).min(WATER_LEVEL_Z - 1);
        let zw = gz + ((og_w - gz) * step) / 4;
        fill_box(map, cx - hw - step, cy - 3, zw - 4, cx - hw - step, cy + 2, zw - 1, false, [0, 0, 0]);
        fill_box(map, cx - hw - step, cy - 3, zw, cx - hw - step, cy + 2, (zw + 2).min(MAP_H as i32 - 1), true, stone);

        let og_e = map.surface_z(cx + hw + 4, cy).min(WATER_LEVEL_Z - 1);
        let ze = gz + ((og_e - gz) * step) / 4;
        fill_box(map, cx + hw + step, cy - 3, ze - 4, cx + hw + step, cy + 2, ze - 1, false, [0, 0, 0]);
        fill_box(map, cx + hw + step, cy - 3, ze, cx + hw + step, cy + 2, (ze + 2).min(MAP_H as i32 - 1), true, stone);

        let og_n = map.surface_z(cx, cy - hd - 4).min(WATER_LEVEL_Z - 1);
        let zn = gz + ((og_n - gz) * step) / 4;
        fill_box(map, cx - 2, cy - hd - step, zn - 4, cx + 1, cy - hd - step, zn - 1, false, [0, 0, 0]);
        fill_box(map, cx - 2, cy - hd - step, zn, cx + 1, cy - hd - step, (zn + 2).min(MAP_H as i32 - 1), true, stone);

        let og_s = map.surface_z(cx, cy + hd + 4).min(WATER_LEVEL_Z - 1);
        let zs = gz + ((og_s - gz) * step) / 4;
        fill_box(map, cx - 2, cy + hd + step, zs - 4, cx + 1, cy + hd + step, zs - 1, false, [0, 0, 0]);
        fill_box(map, cx - 2, cy + hd + step, zs, cx + 1, cy + hd + step, (zs + 2).min(MAP_H as i32 - 1), true, stone);
    }

    // Elevated 2F wooden catwalk along north interior wall with backfilled 1:1 stairs & shooting windows
    let cat_z = gz - 5;
    fill_box(map, cx - hw + 1, cy - hd + 1, cat_z, cx + hw - 1, cy - hd + 3, cat_z, true, wood);
    for wx in (cx - hw + 3..=cx + hw - 3).step_by(5) {
        fill_box(map, wx, cy - hd, cat_z - 2, wx + 2, cy - hd, cat_z - 1, false, [0, 0, 0]);
    }
    for i in 0..5i32 {
        let sx = cx - hw + 2 + i;
        fill_box(map, sx, cy - hd + 4, gz - 1 - i, sx, cy - hd + 5, gz - 1, true, wood);
    }
    let ox = cx + if is_blue { -(hw - 6) } else { hw - 6 };
    overwatch.push((is_blue, Vec3::new(ox as f32 + 0.5, (MAP_H as i32 - cat_z) as f32, (cy - hd + 2) as f32 + 0.5)));

    // Cargo crate aisles tucked cleanly off the central lane
    for ox_c in [-hw / 2, hw / 2] {
        fill_box(map, cx + ox_c - 2, cy + hd - 4, gz - 2, cx + ox_c + 2, cy + hd - 2, gz - 1, true, [128, 92, 54]);
    }

    // Skylight industrial roof with solid transverse beams every 4 blocks (6-neighbor safe!)
    let rz = (top_z - 1).max(6);
    fill_box(map, cx - hw, cy - hd, rz, cx + hw, cy + hd, rz, true, roof_rgb);
    for x in (cx - hw + 2..=cx + hw - 2).step_by(4) {
        fill_box(map, x, cy - 2, rz, (x + 1).min(cx + hw - 2), cy + 2, rz, false, [0, 0, 0]);
    }
    fill_box(map, cx - hw, cy - hd, rz - 1, cx + hw, cy - hd, rz - 1, true, wall_rgb);
    fill_box(map, cx - hw, cy + hd, rz - 1, cx + hw, cy + hd, rz - 1, true, wall_rgb);

    Some((cx, cy, hw.max(hd) + 4))
}

/// 3 contiguous connected townhouses/brownstones with interior breach doorways between units!
#[allow(clippy::too_many_arguments)]
fn build_rowhouse_strip(
    map: &mut VoxelMap,
    overwatch: &mut Vec<(bool, Vec3)>,
    is_blue: bool,
    cx: i32,
    cy: i32,
    horizontal: bool,
    wall_a: [u8; 3],
    wall_b: [u8; 3],
    roof_a: [u8; 3],
    roof_b: [u8; 3],
    clear: &mut Vec<(i32, i32, i32)>,
) -> bool {
    let (hw, hd) = if horizontal { (17, 6) } else { (6, 17) };
    if !footprint_clear(cx, cy, hw, hd, clear) {
        return false;
    }
    let Some(base_gz) = footprint_max_gz(map, cx, cy, hw, hd) else {
        return false;
    };
    let gz = map.surface_z(cx, cy).min(base_gz).min(WATER_LEVEL_Z - 2);
    let foot_z = (base_gz + 2).min(MAP_H as i32 - 1);
    let wood = [110, 80, 50];
    let stone = [108, 104, 98];
    let awning_a = [178, 52, 46];
    let awning_b = [44, 118, 86];

    // Unit offsets along strip axis: flanking units 2-story, center unit 3-story
    let units: [(i32, i32, i32, [u8; 3], [u8; 3]); 3] = [
        (-11, 12, 2, wall_a, roof_a),
        (0, 12, 3, wall_b, roof_b),
        (11, 12, 2, wall_a, roof_a),
    ];

    // Shared continuous foundation slab
    fill_box(map, cx - hw, cy - hd, gz, cx + hw, cy + hd, foot_z, true, stone);

    for (idx, (off, span, stories, wcol, rcol)) in units.into_iter().enumerate() {
        let ux = if horizontal { cx + off } else { cx };
        let uy = if horizontal { cy } else { cy + off };
        let (uhw, uhd) = if horizontal { (span / 2, 6) } else { (6, span / 2) };
        let total_h = stories * 5;
        let top_z = (gz - total_h).max(6);

        fill_box(map, ux - uhw + 1, uy - uhd + 1, top_z, ux + uhw - 1, uy + uhd - 1, gz - 1, false, [0, 0, 0]);
        for s in 0..stories {
            let fz = gz - s * 5;
            let cz = fz - 5;
            if s > 0 {
                fill_box(map, ux - uhw, uy - uhd, fz, ux + uhw, uy + uhd, fz, true, wood);
            }
            fill_box(map, ux - uhw, uy - uhd, cz, ux + uhw, uy - uhd, fz - 1, true, wcol);
            fill_box(map, ux - uhw, uy + uhd, cz, ux + uhw, uy + uhd, fz - 1, true, wcol);
            fill_box(map, ux - uhw, uy - uhd, cz, ux - uhw, uy + uhd, fz - 1, true, wcol);
            fill_box(map, ux + uhw, uy - uhd, cz, ux + uhw, uy + uhd, fz - 1, true, wcol);
            let wz = fz - 3;
            if horizontal {
                fill_box(map, ux - 1, uy - uhd, wz - 1, ux + 1, uy - uhd, wz + 1, false, [0, 0, 0]);
                fill_box(map, ux - 1, uy + uhd, wz - 1, ux + 1, uy + uhd, wz + 1, false, [0, 0, 0]);
            } else {
                fill_box(map, ux - uhw, uy - 1, wz - 1, ux - uhw, uy + 1, wz + 1, false, [0, 0, 0]);
                fill_box(map, ux + uhw, uy - 1, wz - 1, ux + uhw, uy + 1, wz + 1, false, [0, 0, 0]);
            }
        }
        // Roof with parapet
        fill_box(map, ux - uhw, uy - uhd, top_z - 1, ux + uhw, uy + uhd, top_z - 1, true, rcol);
        fill_box(map, ux - uhw, uy - uhd, top_z - 2, ux + uhw, uy - uhd, top_z - 2, true, wcol);
        fill_box(map, ux - uhw, uy + uhd, top_z - 2, ux + uhw, uy + uhd, top_z - 2, true, wcol);

        // Ground-floor wide street doors on both long sides + face-connected awning
        let aw = if idx % 2 == 0 { awning_a } else { awning_b };
        if horizontal {
            fill_box(map, ux - 1, uy - uhd, gz - 3, ux + 1, uy - uhd, gz - 1, false, [0, 0, 0]);
            fill_box(map, ux - 1, uy + uhd, gz - 3, ux + 1, uy + uhd, gz - 1, false, [0, 0, 0]);
            fill_box(map, ux - 3, uy - uhd - 1, gz - 4, ux + 3, uy - uhd - 1, gz - 4, true, aw);
            fill_box(map, ux - 3, uy + uhd + 1, gz - 4, ux + 3, uy + uhd + 1, gz - 4, true, aw);
        } else {
            fill_box(map, ux - uhw, uy - 1, gz - 3, ux - uhw, uy + 1, gz - 1, false, [0, 0, 0]);
            fill_box(map, ux + uhw, uy - 1, gz - 3, ux + uhw, uy + 1, gz - 1, false, [0, 0, 0]);
            fill_box(map, ux - uhw - 1, uy - 3, gz - 4, ux - uhw - 1, uy + 3, gz - 4, true, aw);
            fill_box(map, ux + uhw + 1, uy - 3, gz - 4, ux + uhw + 1, uy + 3, gz - 4, true, aw);
        }
    }

    // Punch wide 3-block interior breach doorways connecting all 3 units door-to-door!
    for sep in [-6i32, 5i32] {
        if horizontal {
            fill_box(map, cx + sep - 1, cy - 1, gz - 3, cx + sep + 2, cy + 1, gz - 1, false, [0, 0, 0]);
        } else {
            fill_box(map, cx - 1, cy + sep - 1, gz - 3, cx + 1, cy + sep + 2, gz - 1, false, [0, 0, 0]);
        }
    }

    // Backfilled 1:1 interior staircase in center unit reaching 2F perch!
    for i in 0..5i32 {
        if horizontal {
            let sx = cx - 4 + i;
            fill_box(map, sx, cy - 4, gz - 1 - i, sx, cy - 3, gz - 1, true, wood);
            if i < 4 {
                fill_box(map, sx, cy - 4, gz - 8, sx, cy - 3, gz - 5, false, [0, 0, 0]);
            }
        } else {
            let sy = cy - 4 + i;
            fill_box(map, cx - 4, sy, gz - 1 - i, cx - 3, sy, gz - 1, true, wood);
            if i < 4 {
                fill_box(map, cx - 4, sy, gz - 8, cx - 3, sy, gz - 5, false, [0, 0, 0]);
            }
        }
    }
    let ox = if horizontal { cx } else { cx + if is_blue { 4 } else { -4 } };
    let oy = if horizontal { cy + if is_blue { 4 } else { -4 } } else { cy };
    overwatch.push((is_blue, Vec3::new(ox as f32 + 0.5, (MAP_H as i32 - (gz - 5)) as f32, oy as f32 + 0.5)));

    // Push 3 compact sub-circles along strip axis so narrow side streets remain open!
    if horizontal {
        clear.push((cx - 11, cy, 9));
        clear.push((cx, cy, 9));
        clear.push((cx + 11, cy, 9));
    } else {
        clear.push((cx, cy - 11, 9));
        clear.push((cx, cy, 9));
        clear.push((cx, cy + 11, 9));
    }
    true
}

/// Bombed-out multi-room masonry ruin block with jagged grounded walls, 4-way breaches & partial 2F corner slab.
#[allow(clippy::too_many_arguments)]
fn build_ruined_block(
    map: &mut VoxelMap,
    cx: i32,
    cy: i32,
    w: i32,
    d: i32,
    wall_rgb: [u8; 3],
    rubble_rgb: [u8; 3],
    clear: &[(i32, i32, i32)],
) -> Option<(i32, i32, i32)> {
    let hw = w / 2;
    let hd = d / 2;
    if !footprint_clear(cx, cy, hw, hd, clear) {
        return None;
    }
    let Some(base_gz) = footprint_max_gz(map, cx, cy, hw, hd) else {
        return None;
    };
    let gz = map.surface_z(cx, cy).min(base_gz).min(WATER_LEVEL_Z - 2);
    let foot_z = (base_gz + 2).min(MAP_H as i32 - 1);

    fill_box(map, cx - hw, cy - hd, gz, cx + hw, cy + hd, foot_z, true, rubble_rgb);
    fill_box(map, cx - hw + 1, cy - hd + 1, gz - 8, cx + hw - 1, cy + hd - 1, gz - 1, false, [0, 0, 0]);

    // Jagged perimeter walls (strictly grounded from top_z down to foot_z!)
    for x in (cx - hw)..=(cx + hw) {
        if (x - cx).abs() <= 1 {
            continue; // Wide blown-out N/S breaches
        }
        let h_n = 3 + ((x.wrapping_mul(17) ^ cy).unsigned_abs() % 5) as i32;
        let h_s = 3 + ((x.wrapping_mul(23) ^ (cy + 7)).unsigned_abs() % 5) as i32;
        fill_box(map, x, cy - hd, (gz - h_n).max(8), x, cy - hd, foot_z, true, wall_rgb);
        fill_box(map, x, cy + hd, (gz - h_s).max(8), x, cy + hd, foot_z, true, wall_rgb);
    }
    for y in (cy - hd)..=(cy + hd) {
        if (y - cy).abs() <= 1 {
            continue; // Wide blown-out E/W breaches
        }
        let h_w = 3 + ((y.wrapping_mul(19) ^ cx).unsigned_abs() % 5) as i32;
        let h_e = 3 + ((y.wrapping_mul(29) ^ (cx + 11)).unsigned_abs() % 5) as i32;
        fill_box(map, cx - hw, y, (gz - h_w).max(8), cx - hw, y, foot_z, true, wall_rgb);
        fill_box(map, cx + hw, y, (gz - h_e).max(8), cx + hw, y, foot_z, true, wall_rgb);
    }

    // Interior cross-walls dividing into 4 connected CQB rooms with 3-block doorways
    for x in (cx - hw + 1)..=(cx + hw - 1) {
        if (x - cx).abs() >= 3 && (x - cx).abs() <= hw - 4 {
            fill_box(map, x, cy, gz - 3, x, cy, foot_z, true, wall_rgb);
        }
    }
    for y in (cy - hd + 1)..=(cy + hd - 1) {
        if (y - cy).abs() >= 3 && (y - cy).abs() <= hd - 3 {
            fill_box(map, cx, y, gz - 3, cx, y, foot_z, true, wall_rgb);
        }
    }

    // Anchored partial bombed corner 2F slab on NW corner (supported along both solid corner walls!)
    fill_box(map, cx - hw, cy - hd, gz - 5, cx - hw + 4, cy - hd + 4, gz - 5, true, rubble_rgb);
    fill_box(map, cx - hw, cy - hd, gz - 4, cx - hw, cy - hd + 4, gz - 1, true, wall_rgb);
    fill_box(map, cx - hw, cy - hd, gz - 4, cx - hw + 4, cy - hd, gz - 1, true, wall_rgb);

    // Interior rubble mounds for crouch cover
    fill_box(map, cx + 3, cy + 3, gz - 2, cx + 5, cy + 4, gz - 1, true, rubble_rgb);
    fill_box(map, cx - 5, cy + 3, gz - 1, cx - 3, cy + 4, gz - 1, true, rubble_rgb);

    Some((cx, cy, hw.max(hd) + 3))
}

/// Solid city-block facade (height >= 12 -> top_z <= 42, rejected by place_forward_intel!) carving tight urban streets.
#[allow(clippy::too_many_arguments)]
fn build_urban_block_facade(
    map: &mut VoxelMap,
    cx: i32,
    cy: i32,
    hw: i32,
    hd: i32,
    height: i32,
    wall_rgb: [u8; 3],
    trim_rgb: [u8; 3],
    awning_rgb: [u8; 3],
    clear: &[(i32, i32, i32)],
) -> bool {
    if !footprint_clear(cx, cy, hw + 1, hd + 1, clear) {
        return false;
    }
    let Some(base_gz) = footprint_max_gz(map, cx, cy, hw, hd) else {
        return false;
    };
    let gz = map.surface_z(cx, cy).min(base_gz).min(WATER_LEVEL_Z - 2);
    let foot_z = (base_gz + 2).min(MAP_H as i32 - 1);
    let h = height.max(12);
    let top_z = (gz - h).clamp(12, 43);
    let win_lit = [228, 200, 122];
    let win_dark = [54, 66, 80];

    fill_box(map, cx - hw, cy - hd, top_z, cx + hw, cy + hd, foot_z, true, wall_rgb);
    fill_box(map, cx - hw, cy - hd, top_z, cx + hw, cy + hd, top_z, true, trim_rgb);
    let mid_z = (top_z + gz) / 2;
    fill_box(map, cx - hw, cy - hd, mid_z, cx + hw, cy + hd, mid_z, true, trim_rgb);

    // Alternating lit/dark facade windows
    for z in (top_z + 2..gz - 5).step_by(3) {
        for x in (cx - hw + 1..=cx + hw - 1).step_by(2) {
            let lit = ((x * 7 + z * 11 + cx) & 3) == 0;
            let wc = if lit { win_lit } else { win_dark };
            map.set_raw(x, cy - hd, z, true, wc);
            map.set_raw(x, cy + hd, z, true, wc);
            map.set_raw(x, cy - hd, z + 1, true, wc);
            map.set_raw(x, cy + hd, z + 1, true, wc);
        }
        for y in (cy - hd + 1..=cy + hd - 1).step_by(2) {
            let lit = ((y * 5 + z * 13 + cy) & 3) == 0;
            let wc = if lit { win_lit } else { win_dark };
            map.set_raw(cx - hw, y, z, true, wc);
            map.set_raw(cx + hw, y, z, true, wc);
            map.set_raw(cx - hw, y, z + 1, true, wc);
            map.set_raw(cx + hw, y, z + 1, true, wc);
        }
    }

    // Face-connected ground-floor awning strip & rooftop parapet + HVAC detail
    fill_box(map, cx - hw + 1, cy - hd - 1, gz - 4, cx + hw - 1, cy - hd - 1, gz - 4, true, awning_rgb);
    fill_box(map, cx - hw + 1, cy + hd + 1, gz - 4, cx + hw - 1, cy + hd + 1, gz - 4, true, awning_rgb);
    fill_box(map, cx - hw, cy - hd, top_z - 1, cx + hw, cy - hd, top_z - 1, true, trim_rgb);
    fill_box(map, cx - hw, cy + hd, top_z - 1, cx + hw, cy + hd, top_z - 1, true, trim_rgb);
    fill_box(map, cx - hw, cy - hd, top_z - 1, cx - hw, cy + hd, top_z - 1, true, trim_rgb);
    fill_box(map, cx + hw, cy - hd, top_z - 1, cx + hw, cy + hd, top_z - 1, true, trim_rgb);
    fill_box(map, cx - 2, cy - 1, top_z - 2, cx + 1, cy + 1, top_z - 1, true, [96, 100, 106]);

    true
}

/// Grounded stone/brick colonnade arcade with 4-wide, 3-high walk-through bays (snapshots ground heights before building!).
#[allow(clippy::too_many_arguments)]
fn build_colonnade_arch(
    map: &mut VoxelMap,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    wall_rgb: [u8; 3],
    trim_rgb: [u8; 3],
    clear: &[(i32, i32, i32)],
) {
    let dx = (x1 - x0) as f32;
    let dy = (y1 - y0) as f32;
    let steps = dx.abs().max(dy.abs()).max(1.0) as i32;
    // Snapshot all centerline coordinates and ORIGINAL terrain heights BEFORE placing any pillars!
    let samples: Vec<Option<(i32, i32, i32)>> = (0..=steps)
        .map(|i| {
            let t = i as f32 / steps as f32;
            let px = (x0 as f32 + dx * t).round() as i32;
            let py = (y0 as f32 + dy * t).round() as i32;
            if !(14..498).contains(&px) || !(14..498).contains(&py) || near_any_clear(px, py, clear) {
                return None;
            }
            let gz = map.surface_z(px, py);
            if gz >= WATER_LEVEL_Z - 1 || gz <= 10 {
                return None;
            }
            Some((px, py, gz))
        })
        .collect();
    let mut i = 0usize;
    while i < samples.len().saturating_sub(1) {
        let next = (i + 6).min(samples.len() - 1);
        let (Some((px0, py0, gz0)), Some((px1, py1, gz1))) = (samples[i], samples[next]) else {
            i = next;
            continue;
        };
        if samples[i..=next].iter().all(|s| s.is_some()) {
            let lintel_gz = gz0.min(gz1);
            fill_box(map, px0, py0, lintel_gz - 5, px0, py0, (gz0 + 2).min(MAP_H as i32 - 1), true, wall_rgb);
            fill_box(map, px1, py1, lintel_gz - 5, px1, py1, (gz1 + 2).min(MAP_H as i32 - 1), true, wall_rgb);
            for s in samples[i..=next].iter().flatten() {
                fill_box(map, s.0, s.1, lintel_gz - 5, s.0, s.1, lintel_gz - 4, true, trim_rgb);
            }
        }
        i = next;
    }
}

/// Thick multi-tree forest grove with varied heights and low undergrowth bushes/rocks.
#[allow(clippy::too_many_arguments)]
fn build_forest_grove(
    map: &mut VoxelMap,
    rng: &mut StdRng,
    cx: i32,
    cy: i32,
    radius: i32,
    count: usize,
    pine: bool,
    snow_cap: bool,
    clear: &[(i32, i32, i32)],
) {
    let trunk = [86, 62, 38];
    let leaf = if pine { [34, 68, 40] } else { [46, 84, 38] };
    let leaf_top = if snow_cap { [226, 232, 238] } else { [58, 98, 46] };
    for _ in 0..count {
        let ox = rng.gen_range(-radius..=radius);
        let oy = rng.gen_range(-radius..=radius);
        if ox * ox + oy * oy > radius * radius {
            continue;
        }
        let tx = cx + ox;
        let ty = cy + oy;
        if !(16..496).contains(&tx) || !(16..496).contains(&ty) || !footprint_clear(tx, ty, 2, 2, clear) {
            continue;
        }
        let gz = map.surface_z(tx, ty);
        if gz >= WATER_LEVEL_Z - 1 || gz < 14 {
            continue;
        }
        // Reject stacking a new trunk on an earlier tree canopy!
        if !map.is_solid(tx, ty, (gz + 1).min(63)) || !map.is_solid(tx, ty, (gz + 4).min(63)) {
            continue;
        }
        let th = rng.gen_range(5..11);
        fill_box(map, tx, ty, gz - th, tx, ty, gz + 1, true, trunk);
        if pine {
            fill_box(map, tx - 2, ty - 2, gz - th + 2, tx + 2, ty + 2, gz - th + 3, true, leaf);
            fill_box(map, tx - 1, ty - 1, gz - th, tx + 1, ty + 1, gz - th + 1, true, leaf);
            map.set_raw(tx, ty, gz - th - 1, true, leaf_top);
        } else {
            fill_box(map, tx - 2, ty - 2, gz - th - 2, tx + 2, ty + 2, gz - th, true, leaf);
            fill_box(map, tx - 1, ty - 1, gz - th - 3, tx + 1, ty + 1, gz - th - 3, true, leaf_top);
        }
    }
    // Undergrowth bushes/rocks clustered around base of the grove for real silhouette cover
    for _ in 0..(count / 2).max(3) {
        let bx = cx + rng.gen_range(-radius..=radius);
        let by = cy + rng.gen_range(-radius..=radius);
        if !(16..496).contains(&bx) || !(16..496).contains(&by) || !footprint_clear(bx, by, 1, 1, clear) {
            continue;
        }
        let gz = map.surface_z(bx, by);
        if gz >= WATER_LEVEL_Z - 1 || gz < 14 {
            continue;
        }
        if !map.is_solid(bx, by, (gz + 4).min(63)) {
            continue;
        }
        fill_box(map, bx - 1, by - 1, gz - 1, bx + 1, by + 1, gz + 1, true, if snow_cap { leaf_top } else { leaf });
    }
}

/// Natural jagged stepped rock spine/ridge (accumulates max height ONCE per cell with clean 4-block saddle gaps!).
#[allow(clippy::too_many_arguments)]
fn build_rock_ridge(
    map: &mut VoxelMap,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    half_w: i32,
    max_h: i32,
    rock_rgb: [u8; 3],
    cap_rgb: Option<[u8; 3]>,
    clear: &[(i32, i32, i32)],
) {
    use std::collections::HashMap;
    let dx = (x1 - x0) as f32;
    let dy = (y1 - y0) as f32;
    let len = dx.hypot(dy).max(1.0);
    let ux = dx / len;
    let uy = dy / len;
    let steps = dx.abs().max(dy.abs()).max(1.0) as i32;
    let mut cells: HashMap<(i32, i32), (i32, i32)> = HashMap::new();
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let cx = (x0 as f32 + dx * t).round() as i32;
        let cy = (y0 as f32 + dy * t).round() as i32;
        for oy in -half_w..=half_w {
            for ox in -half_w..=half_w {
                let d2 = ox * ox + oy * oy;
                if d2 > half_w * half_w + 1 {
                    continue;
                }
                let px = cx + ox;
                let py = cy + oy;
                if !(14..498).contains(&px) || !(14..498).contains(&py) || near_any_clear(px, py, clear) {
                    continue;
                }
                // Apply 4-block walkable saddle gap against the destination cell's projected position along the ridge!
                let proj = (((px - x0) as f32 * ux + (py - y0) as f32 * uy).round() as i32).max(0);
                if (proj % 18) >= 14 {
                    continue;
                }
                let orig_gz = map.surface_z(px, py);
                if orig_gz >= WATER_LEVEL_Z - 1 || orig_gz <= 12 {
                    continue;
                }
                let edge_falloff = 1.0 - ((d2 as f32).sqrt() / (half_w.max(1) as f32 + 0.6));
                let noise = (((px.wrapping_mul(13) ^ py.wrapping_mul(31)) & 3) as f32) * 0.35;
                let h = ((edge_falloff * max_h as f32) + noise).round().clamp(1.0, max_h as f32) as i32;
                cells
                    .entry((px, py))
                    .and_modify(|e| {
                        if h > e.1 {
                            e.1 = h;
                        }
                    })
                    .or_insert((orig_gz, h));
            }
        }
    }
    for ((px, py), (orig_gz, h)) in cells {
        let top_z = (orig_gz - h).max(8);
        fill_box(map, px, py, top_z, px, py, (orig_gz + 2).min(MAP_H as i32 - 1), true, rock_rgb);
        if let Some(cc) = cap_rgb {
            map.set_raw(px, py, top_z, true, jitter(cc, px, py, top_z));
        }
    }
}

// ============================================================
// Cycle 57 — Multi-Elevation Tiers & Tight Inner-Core Builders
// ============================================================

/// Raises or lowers a terrace plateau rectangle to `target_z` with retaining walls, parapets & 6-wide 1:1 ramps.
#[allow(clippy::too_many_arguments)]
fn build_terrace_platform(
    map: &mut VoxelMap,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    target_z: i32,
    top_rgb: [u8; 3],
    wall_rgb: [u8; 3],
    ramps: &[(i32, i32, i32, i32)],
    clear: &[(i32, i32, i32)],
) {
    let tz = target_z.clamp(44, WATER_LEVEL_Z - 3);
    let (ax, bx) = (x0.min(x1).max(16), x0.max(x1).min(495));
    let (ay, by) = (y0.min(y1).max(16), y0.max(y1).min(495));

    // Snapshot perimeter ground heights before modifying terrain so ramps grade accurately!
    let ramp_info: Vec<(i32, i32, i32, i32, i32)> = ramps
        .iter()
        .map(|&(rx, ry, dx, dy)| {
            let probe_x = (rx + dx * 6).clamp(16, 495);
            let probe_y = (ry + dy * 6).clamp(16, 495);
            let og = map.surface_z(probe_x, probe_y).clamp(44, WATER_LEVEL_Z - 2);
            (rx, ry, dx, dy, og)
        })
        .collect();

    for y in ay..=by {
        for x in ax..=bx {
            if near_any_clear(x, y, clear) {
                continue;
            }
            let is_edge = x == ax || x == bx || y == ay || y == by;
            let clear_top = (tz - 8).max(8);
            fill_box(map, x, y, clear_top, x, y, tz - 1, false, [0, 0, 0]);
            map.set_raw(x, y, tz, true, jitter(top_rgb, x, y, tz));
            fill_box(map, x, y, tz + 1, x, y, MAP_H as i32 - 1, true, wall_rgb);
            // Low crenellated perimeter parapet leaving wide openings around every ramp
            if is_edge && ((x + y) % 5 != 0) {
                let near_ramp = ramp_info.iter().any(|&(rx, ry, _, _, _)| (x - rx).abs() <= 5 && (y - ry).abs() <= 5);
                if !near_ramp {
                    let og = map.surface_z(x + if x == ax { -1 } else if x == bx { 1 } else { 0 }, y + if y == ay { -1 } else if y == by { 1 } else { 0 });
                    if tz < og {
                        map.set_raw(x, y, tz - 1, true, jitter(wall_rgb, x, y, tz - 1));
                    }
                }
            }
        }
    }

    // Backfilled 6-wide 1:1 graded ramps connecting the terrace smoothly (skip any ramp overlapping clear!)
    for (rx, ry, dx, dy, og) in ramp_info {
        let len = (og - tz).abs().clamp(4, 10);
        if dx != 0 {
            let ex = (rx + dx * len).clamp(16, 495);
            let y_a = (ry - 2).max(16);
            let y_b = (ry + 3).min(495);
            let (ra, rb) = (rx.min(ex), rx.max(ex));
            let blocked = (y_a..=y_b).any(|py| (ra..=rb).any(|px| near_any_clear(px, py, clear)));
            if blocked {
                continue;
            }
            if dx > 0 {
                build_graded_ramp_x(map, rx, ex, y_a, y_b, tz, og, top_rgb, wall_rgb);
            } else {
                build_graded_ramp_x(map, ex, rx, y_a, y_b, og, tz, top_rgb, wall_rgb);
            }
        } else if dy != 0 {
            let ey = (ry + dy * len).clamp(16, 495);
            let x_a = (rx - 2).max(16);
            let x_b = (rx + 3).min(495);
            let (ra, rb) = (ry.min(ey), ry.max(ey));
            let blocked = (x_a..=x_b).any(|px| (ra..=rb).any(|py| near_any_clear(px, py, clear)));
            if blocked {
                continue;
            }
            if dy > 0 {
                build_graded_ramp_y(map, ry, ey, x_a, x_b, tz, og, top_rgb, wall_rgb);
            } else {
                build_graded_ramp_y(map, ey, ry, x_a, x_b, og, tz, top_rgb, wall_rgb);
            }
        }
    }
}

/// Walkable elevated overpass / El-train / brick viaduct with 2x2 grounded piers & 4-wide backfilled stairs.
#[allow(clippy::too_many_arguments)]
fn build_elevated_viaduct(
    map: &mut VoxelMap,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    half_w: i32,
    deck_z: i32,
    deck_rgb: [u8; 3],
    pier_rgb: [u8; 3],
    rail_rgb: [u8; 3],
    stair_pos: &[(i32, i32, i32, i32)],
    clear: &[(i32, i32, i32)],
) {
    let horizontal = (x1 - x0).abs() >= (y1 - y0).abs();
    let (ax, bx) = (x0.min(x1).max(16), x0.max(x1).min(495));
    let (ay, by) = (y0.min(y1).max(16), y0.max(y1).min(495));
    let dz = deck_z.clamp(45, 52);

    // Snapshot ground height at each stair bottom BEFORE building deck/piers!
    let stairs: Vec<(i32, i32, i32, i32, i32)> = stair_pos
        .iter()
        .map(|&(sx, sy, dx, dy)| {
            let og = map.surface_z((sx + dx * 6).clamp(16, 495), (sy + dy * 6).clamp(16, 495)).clamp(46, WATER_LEVEL_Z - 2);
            (sx, sy, dx, dy, og)
        })
        .collect();

    if horizontal {
        let cy = (ay + by) / 2;
        for x in ax..=bx {
            if near_any_clear(x, cy, clear) {
                continue;
            }
            fill_box(map, x, cy - half_w, dz - 4, x, cy + half_w, dz - 1, false, [0, 0, 0]);
            fill_box(map, x, cy - half_w, dz, x, cy + half_w, dz + 1, true, deck_rgb);
            let near_st = stairs.iter().any(|&(sx, sy, _, _, _)| (x - sx).abs() <= 2 && (cy - sy).abs() <= half_w + 2);
            if !near_st && x % 4 != 0 {
                map.set_raw(x, cy - half_w, dz - 1, true, rail_rgb);
                map.set_raw(x, cy + half_w, dz - 1, true, rail_rgb);
            }
            if (x - ax) % 10 == 0 || x == bx {
                fill_box(map, x, cy - half_w, dz + 2, (x + 1).min(bx), cy - half_w + 1, MAP_H as i32 - 1, true, pier_rgb);
                fill_box(map, x, cy + half_w - 1, dz + 2, (x + 1).min(bx), cy + half_w, MAP_H as i32 - 1, true, pier_rgb);
            }
        }
    } else {
        let cx = (ax + bx) / 2;
        for y in ay..=by {
            if near_any_clear(cx, y, clear) {
                continue;
            }
            fill_box(map, cx - half_w, y, dz - 4, cx + half_w, y, dz - 1, false, [0, 0, 0]);
            fill_box(map, cx - half_w, y, dz, cx + half_w, y, dz + 1, true, deck_rgb);
            let near_st = stairs.iter().any(|&(sx, sy, _, _, _)| (y - sy).abs() <= 2 && (cx - sx).abs() <= half_w + 2);
            if !near_st && y % 4 != 0 {
                map.set_raw(cx - half_w, y, dz - 1, true, rail_rgb);
                map.set_raw(cx + half_w, y, dz - 1, true, rail_rgb);
            }
            if (y - ay) % 10 == 0 || y == by {
                fill_box(map, cx - half_w, y, dz + 2, cx - half_w + 1, (y + 1).min(by), MAP_H as i32 - 1, true, pier_rgb);
                fill_box(map, cx + half_w - 1, y, dz + 2, cx + half_w, (y + 1).min(by), MAP_H as i32 - 1, true, pier_rgb);
            }
        }
    }

    // Backfilled 4-wide 1:1 staircases connecting ground cleanly up to the viaduct deck (skip detached stairs in clear!)
    for (sx, sy, dx, dy, og) in stairs {
        if near_any_clear(sx, sy, clear) {
            continue;
        }
        let len = (og - dz).abs().clamp(4, 10);
        if dx != 0 {
            let ex = (sx + dx * len).clamp(16, 495);
            if dx > 0 {
                build_graded_ramp_x(map, sx, ex, sy - 1, sy + 2, dz, og, deck_rgb, pier_rgb);
            } else {
                build_graded_ramp_x(map, ex, sx, sy - 1, sy + 2, og, dz, deck_rgb, pier_rgb);
            }
        } else if dy != 0 {
            let ey = (sy + dy * len).clamp(16, 495);
            if dy > 0 {
                build_graded_ramp_y(map, sy, ey, sx - 1, sx + 2, dz, og, deck_rgb, pier_rgb);
            } else {
                build_graded_ramp_y(map, ey, sy, sx - 1, sx + 2, og, dz, deck_rgb, pier_rgb);
            }
        }
    }
}

/// Compact enterable CQB building (10-14m) packed tightly inside inner combat cores (9-12m alleys!).
#[allow(clippy::too_many_arguments)]
fn build_tight_cqb_block(
    map: &mut VoxelMap,
    overwatch: &mut Vec<(bool, Vec3)>,
    is_blue: bool,
    cx: i32,
    cy: i32,
    w: i32,
    d: i32,
    stories: i32,
    wall_rgb: [u8; 3],
    roof_rgb: [u8; 3],
    clear: &[(i32, i32, i32)],
) -> Option<(i32, i32, i32)> {
    let hw = w / 2;
    let hd = d / 2;
    if !footprint_clear(cx, cy, hw, hd, clear) {
        return None;
    }
    if footprint_max_gz(map, cx, cy, hw, hd).is_none() {
        return None;
    }
    let hgz = map.surface_z(cx, cy).min(WATER_LEVEL_Z - 3);
    build_enterable_house(map, cx, cy, w, d, stories, wall_rgb, roof_rgb);
    let ox = cx + if is_blue { hw - 1 } else { -(hw - 1) };
    overwatch.push((is_blue, Vec3::new(ox as f32 + 0.5, (MAP_H as i32 - (hgz - 5)) as f32, cy as f32 + 0.5)));
    if stories >= 3 {
        overwatch.push((is_blue, Vec3::new(ox as f32 + 0.5, (MAP_H as i32 - (hgz - 10)) as f32, cy as f32 + 0.5)));
    }
    Some((cx, cy, hw.max(hd) + 2))
}

/// Recessed sunken lane / dry canal / anti-tank trench with grounded retaining walls & periodic 1:1 exit ramps.
#[allow(clippy::too_many_arguments)]
fn build_sunken_corridor(
    map: &mut VoxelMap,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    half_w: i32,
    depth: i32,
    floor_rgb: [u8; 3],
    wall_rgb: [u8; 3],
    clear: &[(i32, i32, i32)],
) {
    let horizontal = (x1 - x0).abs() >= (y1 - y0).abs();
    let (ax, bx) = (x0.min(x1).max(16), x0.max(x1).min(495));
    let (ay, by) = (y0.min(y1).max(16), y0.max(y1).min(495));
    if horizontal {
        let cy = (ay + by) / 2;
        for x in ax..=bx {
            if near_any_clear(x, cy, clear) {
                continue;
            }
            let og = map.surface_z(x, cy);
            if og >= WATER_LEVEL_Z - 2 || og <= 12 {
                continue;
            }
            let fz = (og + depth).min(WATER_LEVEL_Z - 2);
            let is_end = x <= ax + 3 || x >= bx - 3;
            let is_exit = is_end || ((x - ax) % 22 < 4);
            let cur_fz = if is_end {
                let d_end = (x - ax).min(bx - x);
                og + ((fz - og) * d_end) / 4
            } else {
                fz
            };
            fill_box(map, x, cy - half_w, og - 3, x, cy + half_w, cur_fz - 1, false, [0, 0, 0]);
            fill_box(map, x, cy - half_w, cur_fz, x, cy + half_w, (cur_fz + 2).min(MAP_H as i32 - 1), true, floor_rgb);
            if !is_exit {
                fill_box(map, x, cy - half_w - 1, og - 1, x, cy - half_w - 1, cur_fz, true, wall_rgb);
                fill_box(map, x, cy + half_w + 1, og - 1, x, cy + half_w + 1, cur_fz, true, wall_rgb);
            } else {
                for step in 1..=3i32 {
                    let sz = cur_fz + ((og - cur_fz) * step) / 4;
                    fill_box(map, x, cy - half_w - step, sz - 3, x, cy - half_w - step, sz - 1, false, [0, 0, 0]);
                    fill_box(map, x, cy - half_w - step, sz, x, cy - half_w - step, (sz + 2).min(MAP_H as i32 - 1), true, floor_rgb);
                    fill_box(map, x, cy + half_w + step, sz - 3, x, cy + half_w + step, sz - 1, false, [0, 0, 0]);
                    fill_box(map, x, cy + half_w + step, sz, x, cy + half_w + step, (sz + 2).min(MAP_H as i32 - 1), true, floor_rgb);
                }
            }
        }
    } else {
        let cx = (ax + bx) / 2;
        for y in ay..=by {
            if near_any_clear(cx, y, clear) {
                continue;
            }
            let og = map.surface_z(cx, y);
            if og >= WATER_LEVEL_Z - 2 || og <= 12 {
                continue;
            }
            let fz = (og + depth).min(WATER_LEVEL_Z - 2);
            let is_end = y <= ay + 3 || y >= by - 3;
            let is_exit = is_end || ((y - ay) % 22 < 4);
            let cur_fz = if is_end {
                let d_end = (y - ay).min(by - y);
                og + ((fz - og) * d_end) / 4
            } else {
                fz
            };
            fill_box(map, cx - half_w, y, og - 3, cx + half_w, y, cur_fz - 1, false, [0, 0, 0]);
            fill_box(map, cx - half_w, y, cur_fz, cx + half_w, y, (cur_fz + 2).min(MAP_H as i32 - 1), true, floor_rgb);
            if !is_exit {
                fill_box(map, cx - half_w - 1, y, og - 1, cx - half_w - 1, y, cur_fz, true, wall_rgb);
                fill_box(map, cx + half_w + 1, y, og - 1, cx + half_w + 1, y, cur_fz, true, wall_rgb);
            } else {
                for step in 1..=3i32 {
                    let sz = cur_fz + ((og - cur_fz) * step) / 4;
                    fill_box(map, cx - half_w - step, y, sz - 3, cx - half_w - step, y, sz - 1, false, [0, 0, 0]);
                    fill_box(map, cx - half_w - step, y, sz, cx - half_w - step, y, (sz + 2).min(MAP_H as i32 - 1), true, floor_rgb);
                    fill_box(map, cx + half_w + step, y, sz - 3, cx + half_w + step, y, sz - 1, false, [0, 0, 0]);
                    fill_box(map, cx + half_w + step, y, sz, cx + half_w + step, y, (sz + 2).min(MAP_H as i32 - 1), true, floor_rgb);
                }
            }
        }
    }
}

/// 3-wide overhead pedestrian skybridge spanning between 2F buildings/terraces with grounded end pillars.
#[allow(clippy::too_many_arguments)]
fn build_skybridge(
    map: &mut VoxelMap,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    deck_z: i32,
    deck_rgb: [u8; 3],
    rail_rgb: [u8; 3],
) {
    let dz = deck_z.clamp(45, 52);
    if (x1 - x0).abs() >= (y1 - y0).abs() {
        let (ax, bx) = (x0.min(x1), x0.max(x1));
        let cy = (y0 + y1) / 2;
        fill_box(map, ax, cy - 1, dz - 3, bx, cy + 1, dz - 1, false, [0, 0, 0]);
        fill_box(map, ax, cy - 1, dz, bx, cy + 1, dz + 1, true, deck_rgb);
        fill_box(map, ax, cy - 1, dz - 1, bx, cy - 1, dz - 1, true, rail_rgb);
        fill_box(map, ax, cy + 1, dz - 1, bx, cy + 1, dz - 1, true, rail_rgb);
        fill_box(map, ax, cy - 1, dz + 2, ax, cy + 1, MAP_H as i32 - 1, true, deck_rgb);
        fill_box(map, bx, cy - 1, dz + 2, bx, cy + 1, MAP_H as i32 - 1, true, deck_rgb);
    } else {
        let (ay, by) = (y0.min(y1), y0.max(y1));
        let cx = (x0 + x1) / 2;
        fill_box(map, cx - 1, ay, dz - 3, cx + 1, by, dz - 1, false, [0, 0, 0]);
        fill_box(map, cx - 1, ay, dz, cx + 1, by, dz + 1, true, deck_rgb);
        fill_box(map, cx - 1, ay, dz - 1, cx - 1, by, dz - 1, true, rail_rgb);
        fill_box(map, cx + 1, ay, dz - 1, cx + 1, by, dz - 1, true, rail_rgb);
        fill_box(map, cx - 1, ay, dz + 2, cx + 1, ay, MAP_H as i32 - 1, true, deck_rgb);
        fill_box(map, cx - 1, by, dz + 2, cx + 1, by, MAP_H as i32 - 1, true, deck_rgb);
    }
}

// ============================================================
// 1/10 — Wakistan Ridge (BattleBit / Battlefield Conquest, 400x384m DIAGONAL)
// ============================================================

fn build_wakistan_ridge(map: &mut VoxelMap, rng: &mut StdRng, layout: &MapLayout, overwatch: &mut Vec<(bool, Vec3)>) {
    let seed = rng.gen_range(0..1000) as f32;
    let grass = [74, 108, 52];
    let highland_grass = [88, 114, 58];
    let rock = [112, 108, 100];
    let dirt = [116, 92, 62];
    let sand = [148, 134, 96];
    let timber = [106, 76, 46];
    let steel_dark = [76, 82, 90];
    let beacon_red = [244, 56, 48];
    let lamp_amber = [248, 212, 110];

    for y in 0..MAP_D as i32 {
        for x in 0..MAP_W as i32 {
            let fx = x as f32;
            let fy = y as f32;
            // Central Highland Ridge plateau peaking softly near (256, 256)
            let d_mid = ((fx - 256.0) / 115.0).hypot((fy - 256.0) / 96.0);
            let ridge = (1.0 - (d_mid / 1.15).clamp(0.0, 1.0)).powf(1.35) * 10.5;
            // Rolling hills across the massive 400x384m valley
            let hills = (fx * 0.016 + seed * 0.01).sin() * 2.4
                + (fy * 0.018 - seed * 0.01).cos() * 2.2
                + ((fx - fy) * 0.011).sin() * 1.6;
            // Dramatic diagonal gorge river running along x + y = 360 in the NW quadrant
            let gorge_d = (fx + fy - 360.0).abs();
            let in_nw = fx < 260.0 && fy < 260.0;
            let in_quarry = fx < 168.0 && fy > 300.0;

            let mut elev = (5.0 + ridge + hills).clamp(3.0, 18.0);
            let mut is_river = false;
            if in_nw && gorge_d < 11.0 {
                elev = 0.0;
                is_river = true;
            } else if in_nw && gorge_d < 22.0 {
                let blend = ((gorge_d - 11.0) / 11.0).clamp(0.0, 1.0);
                elev = 2.0 + (elev - 2.0) * blend;
            }
            if in_quarry {
                // Stepped terraced stone quarry near SW Blue base
                elev = ((elev * 0.65) as i32 as f32).clamp(3.0, 8.0);
            }

            // Guarantee broad flat plateau around B (256, 256) at elev=13 (z=50)
            let db = (fx - 256.0).hypot(fy - 256.0);
            if db < 20.0 {
                elev = 13.0;
            } else if db < 36.0 {
                let t = (db - 20.0) / 16.0;
                elev = 13.0 * (1.0 - t) + elev * t;
            }

            let e = elev.round().clamp(0.0, 19.0) as i32;
            let top_z = (MAP_H as i32 - 1) - e;
            for z in top_z..MAP_H as i32 {
                let rgb = if is_river && z == MAP_H as i32 - 1 {
                    [62, 74, 62]
                } else if z == top_z {
                    if in_nw && gorge_d < 18.0 {
                        sand
                    } else if in_quarry {
                        rock
                    } else if e >= 12 {
                        highland_grass
                    } else {
                        grass
                    }
                } else if z < top_z + 3 {
                    if in_quarry { rock } else { dirt }
                } else {
                    rock
                };
                map.set_raw(x, y, z, true, jitter(rgb, x, y, z));
            }
        }
    }

    // North Gorge Stone Arch Bridge spanning the NW river chasm across A (204, 156)
    // Solidly grounded abutments + 1:1 graded approaches so bots storm A effortlessly!
    let bz = 53i32;
    for s in -20i32..=20 {
        let bx = 204 + s;
        for w in -10i32..=10 {
            let by = 156 + w;
            let is_curb = w.abs() == 10;
            fill_box(map, bx, by, bz - 5, bx, by, bz - 1, false, [0, 0, 0]);
            fill_box(map, bx, by, bz, bx, by, bz, true, if is_curb { rock } else { [126, 120, 110] });
            if s.abs() % 8 == 0 || s.abs() >= 15 || is_curb {
                fill_box(map, bx, by, bz + 1, bx, by, MAP_H as i32 - 1, true, rock);
            } else {
                fill_box(map, bx, by, bz + 1, bx, by, bz + 1, true, rock);
            }
            if is_curb && s % 3 != 0 {
                map.set_raw(bx, by, bz - 1, true, [142, 136, 124]);
            }
        }
    }
    build_graded_ramp_x(map, 174, 184, 148, 164, map.surface_z(174, 156).min(56), bz, dirt, rock);
    build_graded_ramp_x(map, 224, 234, 148, 164, bz, map.surface_z(234, 156).min(56), dirt, rock);

    // Secondary NW Timber Gorge Footbridge near (152, 208)
    for s in -16i32..=16 {
        let bx = 152 + s;
        for w in -5i32..=5 {
            let by = 208 + w;
            fill_box(map, bx, by, 54 - 4, bx, by, 53, false, [0, 0, 0]);
            fill_box(map, bx, by, 54, bx, by, 54, true, timber);
            if s.abs() % 6 == 0 || s.abs() >= 13 {
                fill_box(map, bx, by, 55, bx, by, MAP_H as i32 - 1, true, timber);
            }
        }
    }
    build_graded_ramp_x(map, 128, 136, 204, 212, map.surface_z(128, 208).min(56), 54, timber, rock);
    build_graded_ramp_x(map, 168, 176, 204, 212, 54, map.surface_z(176, 208).min(56), timber, rock);

    // Under-Ridge Illuminated Flanking Mine Tunnel (x=212..=300, y=222..=226, floor z=56)
    for x in 212..=300 {
        for y in 221..=227 {
            if y == 221 || y == 227 {
                fill_box(map, x, y, 52, x, y, 56, true, timber);
            } else {
                fill_box(map, x, y, 53, x, y, 55, false, [0, 0, 0]);
                map.set_raw(x, y, 56, true, jitter([98, 86, 68], x, y, 56));
                // Thick solid rock/timber ceiling
                map.set_raw(x, y, 52, true, timber);
                map.set_raw(x, y, 51, true, rock);
                if x % 8 == 0 && y == 224 {
                    map.set_raw(x, y, 52, true, lamp_amber);
                }
            }
        }
    }
    // Wide backfilled 1:1 mine portal ramps descending smoothly from ridge flanks
    build_graded_ramp_x(map, 204, 212, 222, 226, map.surface_z(204, 224).min(58), 56, dirt, rock);
    build_graded_ramp_x(map, 300, 308, 222, 226, 56, map.surface_z(308, 224).min(58), dirt, rock);

    // Central Highland Ridge Fortified Ring & Radio Communications Mast beside B (256, 256)
    let bz_mid = map.surface_z(256, 256);
    for (ox, oy) in [(-12, -12), (12, -12), (-12, 12), (12, 12)] {
        fill_box(map, 256 + ox - 2, 256 + oy - 2, bz_mid - 1, 256 + ox + 2, 256 + oy + 2, bz_mid - 1, true, [156, 140, 100]);
    }
    // Towering Radio Mast (offset at (240, 240) so B capture ring stays wide open!)
    let mz = map.surface_z(240, 240);
    for (lx, ly) in [(-2, -2), (2, -2), (-2, 2), (2, 2)] {
        fill_box(map, 240 + lx, 240 + ly, mz - 12, 240 + lx, 240 + ly, mz, true, steel_dark);
    }
    for hz in [mz - 4, mz - 8, mz - 12] {
        fill_box(map, 238, 238, hz, 242, 242, hz, true, steel_dark);
    }
    fill_box(map, 239, 239, mz - 22, 241, 241, mz - 13, true, steel_dark);
    fill_box(map, 240, 240, mz - 30, 240, 240, mz - 23, true, [196, 62, 54]);
    map.set_raw(240, 240, (mz - 31).max(3), true, beacon_red);

    // South Logging Mill & Sawmill Yard at C (316, 356)
    let cz_c = map.surface_z(316, 356);
    fill_box(map, 300, 340, cz_c, 332, 372, (cz_c + 6).min(62), true, dirt);
    fill_box(map, 300, 340, cz_c - 6, 332, 372, cz_c - 1, false, [0, 0, 0]);
    // Stacked timber log cover piles flanking C
    for (lx, ly) in [(306, 348), (326, 364)] {
        fill_box(map, lx - 3, ly - 1, cz_c - 1, lx + 3, ly + 1, cz_c - 1, true, timber);
        fill_box(map, lx - 2, ly, cz_c - 2, lx + 2, ly, cz_c - 2, true, [92, 66, 40]);
    }

    // Enterable outpost buildings & sawmill -> 12 symmetric overwatch perches!
    let mut clear: Vec<(i32, i32, i32)> = vec![
        (86, 396, 24),
        (426, 116, 24),
        (204, 156, 24),
        (256, 256, 26),
        (316, 356, 24),
        (152, 208, 18),
        (212, 224, 14),
        (256, 224, 16),
        (300, 224, 14),
        (240, 240, 12),
    ];
    let houses: [(bool, i32, i32, [u8; 3], [u8; 3]); 12] = [
        (true, 146, 326, [132, 126, 114], [94, 68, 48]),
        (true, 184, 276, [138, 130, 118], [92, 66, 44]),
        (true, 278, 344, [122, 88, 56], [78, 54, 34]),
        (true, 118, 348, [128, 122, 108], [88, 64, 46]),
        (true, 212, 336, [136, 118, 92], [82, 58, 38]),
        (true, 260, 384, [122, 88, 56], [78, 54, 34]),
        (false, 366, 184, [132, 126, 114], [94, 68, 48]),
        (false, 324, 234, [138, 130, 118], [92, 66, 44]),
        (false, 240, 178, [144, 136, 122], [86, 92, 74]),
        (false, 396, 168, [128, 122, 108], [88, 64, 46]),
        (false, 300, 148, [136, 118, 92], [82, 58, 38]),
        (false, 286, 112, [124, 118, 106], [84, 62, 42]),
    ];
    for (is_blue, hx, hy, wall, roof) in houses {
        if let Some(cz) = place_house_safe(map, overwatch, is_blue, hx, hy, 14, 12, 2, wall, roof, &clear) {
            clear.push(cz);
        }
    }

    // Convoy dirt roads linking diagonal bases through A, B, and C
    paint_road_segment(map, 86, 396, 180, 224, 3, dirt);
    paint_road_segment(map, 180, 224, 204, 156, 3, dirt);
    paint_road_segment(map, 204, 156, 426, 116, 3, dirt);
    paint_road_segment(map, 86, 396, 256, 256, 3, dirt);
    paint_road_segment(map, 256, 256, 426, 116, 3, dirt);
    paint_road_segment(map, 86, 396, 316, 356, 3, dirt);
    paint_road_segment(map, 316, 356, 426, 116, 3, dirt);

    // 4 concrete ridge bunkers overlooking flanking lanes
    for (bx, by, fdx) in [(220, 290, 1), (294, 268, -1), (164, 306, 1), (350, 206, -1)] {
        if build_field_bunker(map, bx, by, fdx, 0, &clear) {
            clear.push((bx, by, 7));
        }
    }
    // 16 natural boulder clusters across slopes, quarry & gorge flanks
    for (bx, by, br) in [
        (108, 272, 3), (156, 368, 3), (196, 386, 2), (232, 312, 3), (274, 296, 3),
        (292, 304, 2), (176, 186, 3), (258, 186, 3), (336, 168, 3), (396, 256, 3),
        (378, 316, 3), (344, 326, 2), (278, 194, 2), (112, 244, 3), (400, 232, 3), (242, 344, 2),
    ] {
        if !near_any_clear(bx, by, &clear) {
            build_boulder_cluster(map, bx, by, br, rock, None);
        }
    }
    // 10 military crate yards & supply dumps
    let crate_c = [118, 86, 52];
    let crate_a = [76, 92, 58];
    for (cx, cy) in [
        (128, 392), (172, 340), (238, 362), (288, 378), (344, 296),
        (372, 134), (318, 184), (264, 152), (196, 246), (222, 270),
    ] {
        if !near_any_clear(cx, cy, &clear) {
            build_crate_cluster(map, cx, cy, crate_c, crate_a);
        }
    }
    // 6 military convoy trucks & 4 sandbag roadblocks
    for (vx, vy, var) in [
        (158, 292, 0), (204, 308, 1), (348, 222, 0), (298, 192, 1), (266, 132, 0), (386, 344, 1),
    ] {
        if !near_any_clear(vx, vy, &clear) {
            build_vehicle_cover(map, vx, vy, var);
        }
    }
    let sb = [156, 140, 100];
    build_sandbag_line(map, 228, 274, 240, 282, sb, &clear);
    build_sandbag_line(map, 272, 234, 284, 242, sb, &clear);
    build_sandbag_line(map, 286, 326, 302, 326, sb, &clear);
    build_sandbag_line(map, 224, 188, 240, 188, sb, &clear);
    // Concentric ridge defensive sandbag lines flanking mid-slopes
    build_sandbag_line(map, 188, 294, 228, 294, sb, &clear);
    build_sandbag_line(map, 282, 210, 322, 210, sb, &clear);

    // Protect mine tunnel interior strip before large compounds, warehouses, ridges & groves!
    clear.push((256, 224, 16));
    clear.push((220, 224, 16));
    clear.push((292, 224, 16));

    // Cycle 56: 4 Walled Highland Outpost Compounds & 2 Large Timber/Sawmill Warehouses (24x16)
    for (is_blue, cx, cy) in [
        (true, 142, 266),
        (true, 204, 368),
        (false, 368, 252),
        (false, 308, 130),
    ] {
        if let Some(cz) = build_compound(map, overwatch, is_blue, cx, cy, [136, 130, 118], [92, 66, 44], dirt, &clear) {
            clear.push(cz);
        }
    }
    for (is_blue, wx, wy) in [(true, 126, 314), (false, 356, 338)] {
        if let Some(cz) = build_warehouse(map, overwatch, is_blue, wx, wy, 24, 16, [122, 88, 56], [76, 54, 36], &clear) {
            clear.push(cz);
        }
    }

    // 8 Rugged highland rock crags / ridges breaking long open sightlines (with 4-block saddle gaps!)
    for (x0, y0, x1, y1, hw, mh) in [
        (140, 240, 180, 244, 2, 4), (168, 344, 200, 344, 2, 4), (242, 318, 282, 322, 2, 4),
        (294, 284, 332, 280, 2, 4), (316, 186, 360, 186, 2, 4), (232, 140, 268, 134, 2, 4),
        (100, 210, 130, 250, 3, 5), (382, 280, 412, 330, 3, 5),
    ] {
        build_rock_ridge(map, x0, y0, x1, y1, hw, mh, rock, Some(highland_grass), &clear);
    }

    // Fortified diagonal team bases
    build_team_fort(map, layout.blue_base.0, layout.blue_base.1, [52, 102, 168]);
    build_team_fort(map, layout.green_base.0, layout.green_base.1, [58, 134, 68]);

    // Cycle 57: 3 Stepped Highland Terraces, Sunken Contour Trenches & 14 Tight Clustered Village Cabins!
    // Keep east-side exit corridor open from existing NE house (366,184) out past terrace edge (x=386)
    clear.push((380, 184, 12));
    build_terrace_platform(map, 108, 304, 162, 356, 54, rock, rock, &[(162, 330, 1, 0), (135, 304, 0, -1)], &clear);
    build_terrace_platform(map, 200, 290, 272, 338, 51, highland_grass, rock, &[(236, 290, 0, -1), (236, 338, 0, 1)], &clear);
    build_terrace_platform(map, 334, 148, 386, 200, 48, highland_grass, rock, &[(334, 174, -1, 0), (360, 200, 0, 1)], &clear);
    // Sunken contour flank trenches wrapping the central ridge slopes
    build_sunken_corridor(map, 166, 272, 224, 272, 2, 2, dirt, timber, &clear);
    build_sunken_corridor(map, 288, 240, 346, 240, 2, 2, dirt, timber, &clear);
    // 14 Tight Highland CQB Village Cabins packed into 3 tight 10-12m clusters!
    for (is_blue, tx, ty, w, d) in [
        (true, 164, 316, 10, 10), (true, 184, 316, 12, 10), (true, 164, 338, 12, 10),
        (true, 204, 254, 12, 10), (true, 224, 298, 10, 10), (true, 244, 318, 12, 10),
        (true, 266, 298, 10, 10),
        (false, 312, 184, 12, 10), (false, 334, 184, 10, 10), (false, 306, 204, 10, 10),
        (false, 286, 210, 10, 10), (false, 276, 162, 12, 10), (false, 352, 172, 10, 10),
        (false, 346, 286, 12, 10),
    ] {
        if let Some(cz) = build_tight_cqb_block(map, overwatch, is_blue, tx, ty, w, d, 2, [132, 122, 108], [86, 62, 42], &clear) {
            clear.push(cz);
        }
    }
    // 8 Extra Rugged Inner-Slope Rock Crags breaking open grassy sightlines!
    for (x0, y0, x1, y1, hw, mh) in [
        (158, 252, 198, 252, 2, 4), (218, 266, 246, 266, 2, 4), (272, 282, 302, 282, 2, 4),
        (296, 252, 340, 252, 2, 4), (206, 352, 246, 352, 2, 4), (266, 146, 304, 146, 2, 4),
        (134, 288, 162, 288, 2, 4), (350, 224, 382, 224, 2, 4),
    ] {
        build_rock_ridge(map, x0, y0, x1, y1, hw, mh, rock, Some(highland_grass), &clear);
    }

    // Protect full mine tunnel interior & timber footbridge ramps from trees/craters
    clear.push((256, 224, 52));
    clear.push((172, 208, 12));
    scatter_craters_clear(map, rng, (130, 380, 120, 390), 28, &clear);
    // 22 Dense Highland Pine Forest Groves (10-14 pines + undergrowth bushes each!)
    for (gx, gy, r, cnt) in [
        (100, 140, 18, 14), (132, 110, 16, 12), (264, 96, 18, 14), (344, 102, 18, 14),
        (406, 196, 16, 12), (416, 268, 18, 14), (388, 376, 20, 14), (326, 404, 18, 12),
        (220, 412, 18, 14), (144, 416, 16, 12), (88, 316, 16, 12), (236, 288, 12, 10),
        (286, 266, 12, 10), (176, 194, 14, 12),
        // Inner mid-slope groves closing open sightlines
        (164, 228, 12, 10), (206, 208, 12, 10), (304, 312, 14, 12), (344, 304, 12, 10),
        (256, 174, 12, 10), (256, 338, 12, 10), (196, 378, 12, 10), (326, 124, 12, 10),
    ] {
        build_forest_grove(map, rng, gx, gy, r, cnt, true, false, &clear);
    }
    scatter_trees_clear(map, rng, (64, 448, 72, 440), 220, &clear, true, false);
}

// ============================================================
// 2/10 — Mirage Bazaar (CS2 Tactical 3-Lane, 368x352m)
// ============================================================

fn build_mirage_bazaar(map: &mut VoxelMap, rng: &mut StdRng, layout: &MapLayout, overwatch: &mut Vec<(bool, Vec3)>) {
    let gz = 54i32; // world y = 10.0 flush sandstone plaza level
    let sand_floor = [196, 174, 136];
    let sand_tile = [182, 158, 122];
    let wall_ochre = [208, 176, 128];
    let wall_trim = [166, 128, 86];
    let wall_dark = [146, 114, 78];
    let wood_crate = [142, 104, 62];
    let marble_cool = [212, 208, 198];
    let lamp_amber = [248, 214, 112];
    let canopies: [[u8; 3]; 4] = [
        [194, 52, 48],
        [224, 174, 44],
        [46, 112, 186],
        [46, 152, 128],
    ];

    // Base sandstone floor across full 512x512 map
    for y in 0..MAP_D as i32 {
        for x in 0..MAP_W as i32 {
            let checker = ((x / 4 + y / 4) & 1) == 0;
            let rgb = if checker { sand_floor } else { sand_tile };
            for z in gz..MAP_H as i32 {
                map.set_raw(x, y, z, true, jitter(if z == gz { rgb } else { wall_dark }, x, y, z));
            }
        }
    }

    // Perimeter sandstone walls framing the 368x352m CS2 arena
    fill_box(map, 68, 76, 44, 444, 80, gz - 1, true, wall_ochre);
    fill_box(map, 68, 432, 44, 444, 436, gz - 1, true, wall_ochre);
    fill_box(map, 68, 76, 44, 72, 436, gz - 1, true, wall_ochre);
    fill_box(map, 440, 76, 44, 444, 436, gz - 1, true, wall_ochre);

    // Tall CS2 Tactical Lane Dividers (separating A-North, Mid, B-South with crisp Connectors!)
    // North Divider (y=194..=200) separating A from Mid, leaving Palace/Connector/CT gaps!
    fill_box(map, 140, 194, 45, 224, 200, gz - 1, true, wall_ochre);
    fill_box(map, 266, 194, 45, 366, 200, gz - 1, true, wall_ochre);
    // Mid-North Connector doorway gap (x=225..=265 -> wide 41m connector corridor!)
    // South Divider (y=312..=318) separating Mid from B-Apartments, leaving Short/Market gaps!
    fill_box(map, 140, 312, 45, 224, 318, gz - 1, true, wall_ochre);
    fill_box(map, 266, 312, 45, 366, 318, gz - 1, true, wall_ochre);

    // Decorative sandstone parapets along divider tops
    for x in (142..=222).step_by(6) {
        fill_box(map, x, 194, 44, x + 2, 200, 44, true, wall_trim);
        fill_box(map, x, 312, 44, x + 2, 318, 44, true, wall_trim);
    }

    // ---- A-SITE (272, 134): Raised Bombsite Terrace + Triple Boxes + Palace Balcony + CT Stairs ----
    fill_box(map, 248, 114, 52, 296, 154, gz - 1, true, marble_cool);
    build_graded_ramp_x(map, 244, 248, 126, 142, gz, 52, marble_cool, wall_dark);
    build_graded_ramp_x(map, 296, 300, 126, 142, 52, gz, marble_cool, wall_dark);
    build_graded_ramp_y(map, 154, 158, 264, 280, 52, gz, marble_cool, wall_dark);
    // Iconic Mirage "Triple Box" wooden bombsite cover (offset cleanly from exact flag center)
    fill_box(map, 282, 120, 49, 287, 125, 51, true, wood_crate);
    fill_box(map, 260, 143, 50, 264, 147, 51, true, wood_crate);
    // Ornate West Palace Balcony walkway (reachable via backfilled 1:1 stairs!)
    fill_box(map, 196, 108, 49, 232, 118, 53, true, wall_ochre);
    fill_box(map, 196, 118, 48, 232, 118, 48, true, wall_trim);
    build_graded_ramp_x(map, 188, 196, 109, 117, gz, 49, wall_trim, wall_dark);
    overwatch.push((true, Vec3::new(228.5, (MAP_H as i32 - 49) as f32, 113.5)));
    // East CT Stairs balcony overlooking A-site
    fill_box(map, 316, 108, 49, 344, 118, 53, true, wall_ochre);
    build_graded_ramp_x(map, 344, 352, 109, 117, 49, gz, wall_trim, wall_dark);
    overwatch.push((false, Vec3::new(320.5, (MAP_H as i32 - 49) as f32, 113.5)));

    // ---- MID COURTYARD (256, 256): Top-Mid Cover + Mid Underpass Connector + Sniper Nest ----
    // Playable illuminated N-S Mid Underpass running beneath Mid (x=236..=242, y=200..=312, floor z=59)
    for y in 200..=312 {
        for x in 235..=243 {
            if x == 235 || x == 243 {
                fill_box(map, x, y, 56, x, y, 59, true, wall_dark);
            } else {
                fill_box(map, x, y, 56, x, y, 58, false, [0, 0, 0]);
                map.set_raw(x, y, 59, true, jitter([140, 128, 110], x, y, 59));
                if (207..=305).contains(&y) {
                    map.set_raw(x, y, 55, true, wall_dark);
                    if y % 12 == 0 && x == 239 {
                        map.set_raw(x, y, 55, true, lamp_amber);
                    }
                }
            }
        }
    }
    // Clear open sky mouths above ramp entries BEFORE carving graded ramps so z=54/55 treads stay intact!
    fill_box(map, 236, 200, gz, 242, 206, 55, false, [0, 0, 0]);
    fill_box(map, 236, 306, gz, 242, 312, 55, false, [0, 0, 0]);
    build_graded_ramp_y(map, 200, 206, 236, 242, gz, 59, sand_tile, wall_dark);
    build_graded_ramp_y(map, 306, 312, 236, 242, 59, gz, sand_tile, wall_dark);

    // Mid lane stone cover boxes (clear of flag center (256,256))
    fill_box(map, 266, 240, 52, 270, 244, 53, true, wood_crate);
    fill_box(map, 266, 268, 52, 270, 272, 53, true, wood_crate);

    // Elevated East Mid Sniper Nest Window overlooking all of Mid!
    fill_box(map, 326, 246, 48, 344, 266, 53, true, wall_ochre);
    fill_box(map, 327, 247, 45, 343, 265, 47, false, [0, 0, 0]);
    fill_box(map, 326, 253, 45, 326, 259, 46, false, [0, 0, 0]); // Sniper window facing West!
    build_graded_ramp_x(map, 344, 356, 252, 260, 48, gz, wall_trim, wall_dark);
    overwatch.push((false, Vec3::new(329.5, (MAP_H as i32 - 48) as f32, 256.5)));

    // ---- B-SITE & COVERED BAZAAR MARKET (240, 378) ----
    // Colorful striped Bazaar market stalls flanking C
    for (i, (mx, my)) in [(210, 362), (210, 394), (272, 362), (272, 394), (240, 408)].into_iter().enumerate() {
        let c = canopies[i % canopies.len()];
        fill_box(map, mx - 5, my - 3, 50, mx + 5, my + 3, 50, true, c);
        for (px, py) in [(-5, -3), (5, -3), (-5, 3), (5, 3)] {
            fill_box(map, mx + px, my + py, 51, mx + px, my + py, gz - 1, true, wall_dark);
        }
        fill_box(map, mx - 3, my - 1, gz - 1, mx + 3, my + 1, gz - 1, true, wood_crate);
    }

    // 12 Enterable Sandstone Apartments / Bazaar Houses (keep Mid y=256±10 & underpass portals clear!)
    let mut clear: Vec<(i32, i32, i32)> = vec![
        (96, 256, 24),
        (416, 256, 24),
        (272, 134, 22),
        (256, 256, 20),
        (240, 378, 22),
        (239, 202, 12),
        (239, 310, 12),
        (336, 256, 14),
        (228, 113, 14),
        (320, 113, 14),
        (239, 256, 12),
        (196, 113, 16),
    ];

    // Cycle 57: 3 Elevation Tiers — Sunken Mid Courtyards (z=56), Raised Corner Terraces (z=51) & Elevated Catwalk Viaducts (z=50)!
    build_terrace_platform(map, 186, 214, 226, 298, 56, sand_tile, wall_dark, &[(186, 234, -1, 0), (186, 278, -1, 0), (206, 214, 0, -1), (206, 298, 0, 1)], &clear);
    build_terrace_platform(map, 266, 216, 314, 298, 56, sand_tile, wall_dark, &[(314, 234, 1, 0), (314, 278, 1, 0), (290, 216, 0, -1), (290, 298, 0, 1)], &clear);
    build_terrace_platform(map, 136, 122, 196, 182, 51, marble_cool, wall_ochre, &[(196, 152, 1, 0), (166, 182, 0, 1)], &clear);
    build_terrace_platform(map, 316, 330, 376, 390, 51, marble_cool, wall_ochre, &[(316, 360, -1, 0), (346, 330, 0, -1)], &clear);
    // Raised CS2 Catwalk Viaducts overlooking Mid (clear of underpass x=232..246 & sniper nest!)
    build_elevated_viaduct(
        map, 148, 206, 224, 206, 2, 50, marble_cool, wall_dark, wall_trim,
        &[(148, 206, -1, 0), (188, 206, 0, 1)], &clear,
    );
    build_elevated_viaduct(
        map, 268, 206, 356, 206, 2, 50, marble_cool, wall_dark, wall_trim,
        &[(356, 206, 1, 0), (312, 206, 0, 1)], &clear,
    );
    // 16 Tight Inner-Core Medina CQB Blocks (9-12m tight 90° sandstone alleys!)
    for (is_blue, tx, ty, w, d) in [
        (true, 160, 226, 12, 10), (true, 160, 286, 12, 10), (true, 198, 232, 10, 10),
        (true, 198, 278, 10, 10), (true, 152, 142, 12, 10), (true, 178, 142, 10, 10),
        (true, 156, 356, 12, 10), (true, 194, 344, 10, 10),
        (false, 284, 234, 10, 10), (false, 284, 278, 10, 10), (false, 316, 226, 12, 10),
        (false, 316, 286, 12, 10), (false, 342, 346, 12, 10), (false, 360, 368, 10, 10),
        (false, 316, 158, 12, 10), (false, 354, 172, 10, 10),
    ] {
        if let Some(cz) = build_tight_cqb_block(map, overwatch, is_blue, tx, ty, w, d, 2, wall_ochre, wall_trim, &clear) {
            clear.push(cz);
        }
    }
    // 6 Tight Inner Solid Sandstone Facades cutting cross-map sightlines into 15-35m corners!
    for (fx, fy, hw, hd, h, aw) in [
        (170, 256, 7, 7, 12, canopies[0]), (316, 256, 7, 7, 12, canopies[2]),
        (216, 168, 8, 6, 13, canopies[1]), (296, 168, 8, 6, 13, canopies[3]),
        (216, 344, 8, 6, 13, canopies[2]), (296, 344, 8, 6, 13, canopies[0]),
    ] {
        if build_urban_block_facade(map, fx, fy, hw, hd, h, wall_ochre, wall_trim, aw, &clear) {
            clear.push((fx, fy, hw.max(hd) + 2));
        }
    }
    for (is_blue, hx, hy) in [
        (true, 174, 244),
        (true, 176, 378),
        (true, 134, 162),
        (true, 184, 160),
        (true, 134, 348),
        (true, 206, 286),
        (false, 336, 152),
        (false, 336, 378),
        (false, 378, 162),
        (false, 378, 242),
        (false, 378, 348),
        (false, 304, 286),
    ] {
        if let Some(cz) = place_house_safe(map, overwatch, is_blue, hx, hy, 14, 12, 2, wall_ochre, wall_trim, &clear) {
            clear.push(cz);
        }
    }

    // Offset Mid Courtyard Sandstone Fountain / Well grounded solidly on finished sunken terrace!
    let fgz = map.surface_z(274, 224);
    fill_box(map, 270, 220, fgz - 1, 278, 228, fgz, true, marble_cool);
    fill_box(map, 272, 222, fgz - 1, 276, 226, fgz - 1, true, [52, 148, 168]);
    fill_box(map, 274, 224, fgz - 3, 274, 224, fgz, true, marble_cool);
    clear.push((274, 224, 7));

    // 8 extra colorful striped bazaar market stalls across lanes & side plazas
    for (i, (mx, my)) in [
        (164, 294), (196, 222), (218, 140), (308, 142),
        (308, 224), (350, 296), (160, 326), (344, 326),
    ].into_iter().enumerate() {
        if !near_any_clear(mx, my, &clear) {
            build_market_stall(map, mx, my, canopies[(i + 1) % canopies.len()], wall_dark, wood_crate);
        }
    }

    // 10 L-shaped sandstone courtyard walls framing sightlines
    for (wx, wy, lx, ly, orient) in [
        (152, 212, 8, 6, 0), (156, 300, 8, 6, 2), (218, 232, 6, 7, 1), (218, 280, 6, 7, 3),
        (292, 232, 7, 6, 0), (292, 280, 7, 6, 2), (356, 214, 8, 6, 1), (356, 298, 8, 6, 3),
        (252, 174, 8, 5, 0), (260, 342, 8, 5, 2),
    ] {
        if !near_any_clear(wx, wy, &clear) {
            build_ruined_wall_l(map, wx, wy, lx, ly, 3, orient, wall_ochre, &clear);
        }
    }

    // 16 wooden crate cover stacks across A-main, Mid, Catwalk, B-apps & base courtyards
    for (cx, cy) in [
        (140, 236), (140, 276), (186, 216), (192, 342), (222, 178), (226, 342),
        (264, 176), (290, 176), (288, 342), (318, 216), (318, 342), (362, 192),
        (362, 324), (374, 272), (160, 128), (326, 396),
    ] {
        if !near_any_clear(cx, cy, &clear) {
            build_crate_cluster(map, cx, cy, wood_crate, wall_trim);
        }
    }

    // Cycle 56: CS2 Tight Sandstone Bazaar — 4 Compounds, 2 Rowhouse Strips, 10 Block Facades & 6 Colonnade Archways!
    for (is_blue, cx, cy) in [(true, 116, 198), (true, 116, 314), (false, 388, 198), (false, 388, 314)] {
        if let Some(cz) = build_compound(map, overwatch, is_blue, cx, cy, wall_ochre, wall_trim, sand_tile, &clear) {
            clear.push(cz);
        }
    }
    let _ = build_rowhouse_strip(map, overwatch, true, 164, 412, true, wall_ochre, marble_cool, wall_trim, wall_dark, &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, false, 348, 98, true, wall_ochre, marble_cool, wall_trim, wall_dark, &mut clear);

    // 10 Solid Sandstone Bazaar Block Facades (height 12-15 -> top_z <= 42, intel-safe!) carving tight CS2 lanes
    for (fx, fy, hw, hd, h, aw) in [
        (106, 132, 14, 10, 13, canopies[0]), (106, 380, 14, 10, 13, canopies[1]),
        (404, 132, 14, 10, 13, canopies[2]), (404, 380, 14, 10, 13, canopies[3]),
        (164, 114, 12, 8, 12, canopies[0]), (348, 398, 12, 8, 12, canopies[2]),
        (216, 414, 10, 8, 12, canopies[1]), (296, 414, 10, 8, 12, canopies[3]),
        (248, 96, 12, 7, 13, canopies[0]), (284, 96, 12, 7, 13, canopies[2]),
    ] {
        if build_urban_block_facade(map, fx, fy, hw, hd, h, wall_ochre, wall_trim, aw, &clear) {
            clear.push((fx, fy, hw.max(hd) + 2));
        }
    }
    // 6 Grounded Stone Colonnade Archways shading Mid connectors, Market & A-Ramp approaches
    for (x0, y0, x1, y1) in [
        (170, 214, 212, 214), (170, 298, 212, 298),
        (298, 214, 342, 214), (298, 298, 342, 298),
        (194, 348, 224, 348), (288, 348, 318, 348),
    ] {
        build_colonnade_arch(map, x0, y0, x1, y1, wall_ochre, wall_trim, &clear);
    }
    // 6 extra colorful bazaar stalls for bustling tight market plazas
    for (i, (mx, my)) in [
        (146, 266), (192, 266), (296, 246), (344, 274), (214, 166), (308, 366),
    ].into_iter().enumerate() {
        if !near_any_clear(mx, my, &clear) {
            build_market_stall(map, mx, my, canopies[i % canopies.len()], wall_dark, wood_crate);
        }
    }

    // Oasis decorative palms in courtyard corners & side alleys
    for (px, py) in [
        (132, 114), (132, 398), (380, 114), (380, 398),
        (202, 102), (310, 102), (188, 412), (314, 412),
    ] {
        if !near_any_clear(px, py, &clear) {
            build_palm_tree(map, px, py, rng.gen_range(6..9));
        }
    }

    build_team_fort(map, layout.blue_base.0, layout.blue_base.1, [52, 102, 168]);
    build_team_fort(map, layout.green_base.0, layout.green_base.1, [58, 134, 68]);
}

// ============================================================
// 3/10 — Crash District (COD Urban: Crash / Crossfire, 384x368m DIAGONAL)
// ============================================================

fn build_crash_district(map: &mut VoxelMap, rng: &mut StdRng, layout: &MapLayout, overwatch: &mut Vec<(bool, Vec3)>) {
    let gz = 54i32; // world y = 10.0
    let asphalt = [62, 62, 66];
    let dusty_road = [148, 132, 106];
    let sidewalk = [166, 158, 142];
    let concrete = [132, 130, 124];
    let wall_tan = [184, 160, 126];
    let wall_terra = [172, 116, 86];
    let wall_blue = [86, 122, 164];
    let roof_dark = [86, 84, 80];
    let olive = [74, 86, 56];
    let scorch = [44, 42, 40];
    let rotor_dark = [36, 38, 42];
    let barrier_gray = [156, 156, 150];

    for y in 0..MAP_D as i32 {
        for x in 0..MAP_W as i32 {
            let on_main = (y as f32 - (256.0 - (x - 256) as f32 * 0.68)).abs() < 12.0;
            let on_grid = (176..=188).contains(&y) || (324..=336).contains(&y)
                || (178..=190).contains(&x) || (322..=334).contains(&x);
            let rgb = if on_main || on_grid {
                asphalt
            } else if (x / 16 + y / 16) % 2 == 0 {
                dusty_road
            } else {
                sidewalk
            };
            for z in gz..MAP_H as i32 {
                map.set_raw(x, y, z, true, jitter(if z == gz { rgb } else { concrete }, x, y, z));
            }
        }
    }

    // ---- B-CENTER (256, 256): Downed Blackhawk-Style Helicopter Crash Plaza ----
    // Scorched crash apron (clear walkable ring surrounding the wreckage!)
    for dy in -14i32..=14 {
        for dx in -14i32..=14 {
            if dx * dx + dy * dy <= 196 {
                let c = if dx * dx + dy * dy < 64 { scorch } else { dusty_road };
                map.set_raw(256 + dx, 256 + dy, gz, true, jitter(c, 256 + dx, 256 + dy, gz));
            }
        }
    }
    // Olive-drab helicopter fuselage (offset north of exact flag center so bots capture seamlessly!)
    let hx = 256i32;
    let hy = 246i32;
    fill_box(map, hx - 6, hy - 2, gz - 2, hx + 5, hy + 2, gz - 1, true, olive);
    fill_box(map, hx - 4, hy - 1, gz - 3, hx + 3, hy + 1, gz - 3, true, olive);
    // Tinted cockpit nose
    fill_box(map, hx + 4, hy - 1, gz - 2, hx + 6, hy + 1, gz - 2, true, [64, 92, 118]);
    // Tail boom & angled fin
    fill_box(map, hx - 14, hy, gz - 2, hx - 7, hy, gz - 1, true, olive);
    fill_box(map, hx - 15, hy, gz - 4, hx - 14, hy, gz - 1, true, olive);
    // Broken main rotor blades resting atop fuselage
    fill_box(map, hx - 1, hy - 9, gz - 4, hx, hy + 9, gz - 4, true, rotor_dark);
    fill_box(map, hx - 8, hy, gz - 4, hx + 7, hy + 1, gz - 4, true, rotor_dark);
    // Subtle smoke plume voxels
    map.set_raw(hx - 2, hy, gz - 5, true, [82, 82, 82]);
    // Ring of tactical Jersey barriers around plaza
    for (bx, by) in [(242, 266), (270, 266), (242, 238), (270, 238)] {
        fill_box(map, bx - 3, by, gz - 1, bx + 3, by, gz - 1, true, barrier_gray);
    }

    // ---- A-WEST (184, 204): Iconic 3-Story Blue-Trim Hotel & Courtyard ----
    let hgz = map.surface_z(164, 198);
    build_enterable_house(map, 164, 198, 16, 14, 3, wall_blue, roof_dark);
    overwatch.push((true, Vec3::new(171.5, (MAP_H as i32 - (hgz - 5)) as f32, 198.5)));
    overwatch.push((true, Vec3::new(171.5, (MAP_H as i32 - (hgz - 10)) as f32, 198.5)));

    // ---- C-EAST (332, 308): Elevated Concrete Highway Overpass crossing Alley Market ----
    let deck_z = 48i32;
    fill_box(map, 326, 266, deck_z, 338, 294, deck_z, true, concrete);
    fill_box(map, 326, 266, deck_z - 1, 326, 294, deck_z - 1, true, barrier_gray);
    fill_box(map, 338, 266, deck_z - 1, 338, 294, deck_z - 1, true, barrier_gray);
    // Solid support pillars anchored to z=63 (6-neighbor safe!)
    for py in [268i32, 280, 292] {
        fill_box(map, 326, py, deck_z + 1, 328, py + 1, MAP_H as i32 - 1, true, concrete);
        fill_box(map, 336, py, deck_z + 1, 338, py + 1, MAP_H as i32 - 1, true, concrete);
    }
    build_graded_ramp_y(map, 258, 266, 327, 337, gz, deck_z, asphalt, concrete);
    build_graded_ramp_y(map, 294, 302, 327, 337, deck_z, gz, asphalt, concrete);
    overwatch.push((false, Vec3::new(332.5, (MAP_H as i32 - deck_z) as f32, 280.5)));

    // Dense interconnected 2F/3F urban corner buildings forming true COD alley loops (16 total!)
    let mut clear: Vec<(i32, i32, i32)> = vec![
        (92, 368, 24),
        (420, 144, 24),
        (184, 204, 20),
        (256, 256, 22),
        (332, 308, 20),
        (332, 280, 18),
        (164, 198, 14),
    ];

    // Cycle 57: 3-Tier Hillside Casbah — High NW Terrace (z=50), Raised NE Overlook (z=51), Lower SE Market Basin (z=57)!
    build_terrace_platform(map, 108, 108, 224, 222, 50, sidewalk, concrete, &[(224, 174, 1, 0), (128, 222, 0, 1)], &clear);
    build_terrace_platform(map, 286, 114, 396, 210, 51, dusty_road, concrete, &[(286, 162, -1, 0), (340, 210, 0, 1)], &clear);
    build_terrace_platform(map, 284, 318, 396, 404, 57, dusty_road, concrete, &[(284, 388, -1, 0), (378, 318, 0, -1)], &clear);

    // 18 Tight Inner-Core 2F/3F CQB Blocks (9-12m tight dog-leg alleys!) + 3 Overhead Skybridges!
    for (is_blue, tx, ty, w, d, st) in [
        (true, 134, 192, 12, 10, 2), (true, 156, 228, 12, 10, 2), (true, 182, 246, 10, 10, 2),
        (true, 186, 274, 12, 10, 2), (true, 162, 314, 10, 10, 2), (true, 210, 276, 10, 10, 2),
        (true, 210, 196, 10, 10, 3), (true, 174, 150, 12, 10, 2), (true, 206, 138, 12, 10, 2),
        (false, 284, 222, 12, 10, 2), (false, 308, 222, 10, 10, 2), (false, 294, 146, 12, 10, 2),
        (false, 326, 166, 12, 10, 2), (false, 356, 172, 12, 10, 3), (false, 304, 328, 12, 10, 2),
        (false, 344, 346, 12, 10, 2), (false, 316, 366, 12, 10, 2), (false, 368, 244, 12, 10, 2),
    ] {
        let wc = if (tx + ty) % 3 == 0 { wall_terra } else if (tx + ty) % 3 == 1 { wall_tan } else { wall_blue };
        if let Some(cz) = build_tight_cqb_block(map, overwatch, is_blue, tx, ty, w, d, st, wc, roof_dark, &clear) {
            clear.push(cz);
        }
    }
    // 6 Compact Inner Solid Corner Facades sealing open diagonal sightlines into tight corners
    for (fx, fy, hw, hd, h, wc, ac) in [
        (228, 198, 7, 7, 13, wall_tan, [182, 54, 48]),
        (268, 202, 7, 7, 12, wall_terra, [46, 122, 162]),
        (228, 312, 7, 7, 13, wall_blue, [218, 168, 48]),
        (274, 308, 7, 7, 12, wall_tan, [182, 54, 48]),
        (196, 296, 7, 6, 13, wall_terra, [46, 122, 162]),
        (312, 200, 7, 6, 13, wall_blue, [218, 168, 48]),
    ] {
        if build_urban_block_facade(map, fx, fy, hw, hd, h, wc, concrete, ac, &clear) {
            clear.push((fx, fy, hw.max(hd) + 2));
        }
    }
    // 3 Overhead Pedestrian Skybridges spanning open alley gaps between exterior building walls!
    build_skybridge(map, 182, 253, 182, 267, 49, concrete, barrier_gray);
    build_skybridge(map, 291, 222, 302, 222, 49, concrete, barrier_gray);
    build_skybridge(map, 333, 168, 349, 168, 46, concrete, barrier_gray);
    let buildings: [(bool, i32, i32, i32, [u8; 3]); 15] = [
        (true, 152, 296, 2, wall_tan),
        (true, 206, 332, 2, wall_terra),
        (true, 212, 162, 2, wall_tan),
        (true, 118, 256, 2, wall_terra),
        (true, 134, 156, 2, wall_tan),
        (true, 174, 386, 2, wall_blue),
        (true, 234, 294, 2, wall_tan),
        (false, 298, 174, 2, wall_tan),
        (false, 358, 208, 2, wall_terra),
        (false, 366, 324, 2, wall_blue),
        (false, 284, 356, 2, wall_terra),
        (false, 252, 178, 2, wall_blue),
        (false, 314, 134, 2, wall_terra),
        (false, 394, 234, 2, wall_tan),
        (false, 396, 300, 3, wall_blue),
    ];
    for (is_blue, bx, by, stories, wall) in buildings {
        if let Some(cz) = place_house_safe(map, overwatch, is_blue, bx, by, 14, 12, stories, wall, roof_dark, &clear) {
            clear.push(cz);
        }
    }

    // 10 L-shaped urban brick/stucco courtyard walls
    for (wx, wy, lx, ly, orient, col) in [
        (146, 240, 8, 6, 0, wall_tan), (176, 318, 7, 7, 2, wall_terra), (222, 216, 7, 6, 0, concrete),
        (290, 216, 7, 6, 1, wall_tan), (294, 292, 7, 6, 3, wall_terra), (344, 176, 8, 6, 1, wall_tan),
        (348, 364, 8, 6, 3, wall_terra), (172, 142, 7, 6, 0, wall_tan), (262, 328, 8, 5, 2, concrete),
        (316, 238, 6, 6, 1, concrete),
    ] {
        if !near_any_clear(wx, wy, &clear) {
            build_ruined_wall_l(map, wx, wy, lx, ly, 3, orient, col, &clear);
        }
    }

    // Street sedans, military technical trucks & corner market awnings
    for (tx, ty) in [(208, 256), (304, 240), (144, 352), (398, 166)] {
        build_nyc_taxi(map, tx, ty, gz);
    }
    for (vx, vy, var) in [
        (184, 268, 0), (222, 184, 1), (288, 198, 0), (358, 268, 1),
        (140, 206, 2), (242, 344, 0), (342, 366, 2), (286, 384, 0),
    ] {
        if !near_any_clear(vx, vy, &clear) {
            build_vehicle_cover(map, vx, vy, var);
        }
    }
    let canopies: [[u8; 3]; 3] = [[182, 54, 48], [218, 168, 48], [46, 122, 162]];
    for (i, (mx, my)) in [(236, 242), (272, 272), (192, 174), (324, 342)].into_iter().enumerate() {
        if !near_any_clear(mx, my, &clear) {
            build_market_stall(map, mx, my, canopies[i % canopies.len()], roof_dark, [136, 98, 58]);
        }
    }
    // 14 Jersey barrier & crate cover clusters
    for (cx, cy) in [
        (164, 340), (196, 286), (222, 314), (246, 206), (272, 204), (312, 206),
        (348, 240), (378, 266), (262, 374), (156, 268), (194, 238), (308, 268),
        (274, 148), (344, 142),
    ] {
        if !near_any_clear(cx, cy, &clear) {
            build_crate_cluster(map, cx, cy, barrier_gray, [126, 96, 62]);
        }
    }

    // Cycle 56: Dense COD Urban City Blocks — 4 Rowhouse Strips, 4 Compounds, 2 Ruin Blocks, 1 Garage & 8 Corner Facades!
    let _ = build_rowhouse_strip(map, overwatch, true, 128, 224, false, wall_tan, wall_terra, roof_dark, [126, 122, 114], &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, false, 384, 288, false, wall_terra, wall_blue, roof_dark, concrete, &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, true, 256, 122, true, wall_tan, wall_blue, roof_dark, concrete, &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, false, 256, 396, true, wall_terra, wall_tan, roof_dark, concrete, &mut clear);

    for (is_blue, cx, cy) in [(true, 138, 336), (true, 198, 130), (false, 314, 382), (false, 374, 174)] {
        if let Some(cz) = build_compound(map, overwatch, is_blue, cx, cy, wall_tan, roof_dark, dusty_road, &clear) {
            clear.push(cz);
        }
    }
    for (rx, ry) in [(216, 240), (294, 270)] {
        if let Some(cz) = build_ruined_block(map, rx, ry, 20, 16, wall_terra, concrete, &clear) {
            clear.push(cz);
        }
    }
    if let Some(cz) = build_warehouse(map, overwatch, false, 374, 366, 24, 16, concrete, roof_dark, &clear) {
        clear.push(cz);
    }
    // 8 Solid Urban Corner Block Facades carving tight 14-20m COD alleys (height 12-16 -> top_z <= 42)
    for (fx, fy, hw, hd, h, wc, ac) in [
        (96, 114, 14, 12, 15, wall_tan, [182, 54, 48]),
        (140, 108, 14, 10, 13, wall_terra, [46, 122, 162]),
        (96, 178, 12, 12, 14, wall_blue, [218, 168, 48]),
        (96, 290, 12, 12, 13, wall_tan, [182, 54, 48]),
        (416, 224, 12, 12, 14, wall_terra, [218, 168, 48]),
        (416, 344, 12, 12, 15, wall_blue, [46, 122, 162]),
        (412, 404, 14, 12, 16, wall_tan, [182, 54, 48]),
        (372, 106, 14, 10, 14, wall_terra, [46, 122, 162]),
    ] {
        if build_urban_block_facade(map, fx, fy, hw, hd, h, wc, concrete, ac, &clear) {
            clear.push((fx, fy, hw.max(hd) + 2));
        }
    }
    // 6 extra street vehicles blocking long avenue sightlines
    for (vx, vy, var) in [
        (168, 256, 2), (240, 210, 0), (272, 304, 0), (344, 240, 2), (218, 366, 1), (294, 146, 1),
    ] {
        if !near_any_clear(vx, vy, &clear) {
            build_vehicle_cover(map, vx, vy, var);
        }
    }

    // Street palms for Middle-Eastern Crash visual identity
    for (px, py) in [(132, 224), (240, 148), (274, 376), (392, 272), (168, 164), (346, 378)] {
        if !near_any_clear(px, py, &clear) {
            build_palm_tree(map, px, py, rng.gen_range(6..9));
        }
    }

    build_team_fort(map, layout.blue_base.0, layout.blue_base.1, [52, 102, 168]);
    build_team_fort(map, layout.green_base.0, layout.green_base.1, [58, 134, 68]);
}

// ============================================================
// 4/10 — Midtown Manhattan (Full-Scale NYC + Multi-Station Subway, 400x384m)
// ============================================================

fn build_midtown_manhattan(map: &mut VoxelMap, rng: &mut StdRng, layout: &MapLayout, overwatch: &mut Vec<(bool, Vec3)>) {
    let gz = 54i32; // world y = 10.0
    let asphalt = [56, 58, 64];
    let asphalt_side = [60, 62, 68];
    let yellow_line = [232, 188, 38];
    let crosswalk_white = [228, 228, 224];
    let sidewalk = [154, 152, 146];
    let curb = [130, 128, 124];
    let concrete_sub = [92, 90, 86];
    let tile_cream = [202, 198, 184];
    let subway_green = [42, 126, 76];
    let rail_iron = [38, 86, 56];
    let subway_lamp = [244, 236, 196];
    let globe_white = [244, 244, 234];
    let globe_green = [46, 168, 82];
    let platform_stone = [126, 124, 118];
    let track_bed = [72, 70, 68];
    let rail_steel = [116, 120, 128];
    let hydrant_red = [196, 42, 38];
    let pole_dark = [44, 46, 52];
    let sig_red = [224, 44, 38];
    let sig_amber = [238, 178, 34];
    let sig_green = [46, 196, 86];
    let park_grass = [74, 122, 58];
    let limestone = [194, 188, 172];
    let sandbag = [162, 146, 104];

    // 1. Expanded Multi-Block Manhattan Grid (3 E-W avenues + 5 N-S cross-streets!)
    for y in 0..MAP_D as i32 {
        for x in 0..MAP_W as i32 {
            let on_broadway = (242..=270).contains(&y);
            let on_north_ave = (158..=170).contains(&y);
            let on_south_ave = (342..=354).contains(&y);
            let on_cross = (156..=166).contains(&x)
                || (202..=212).contains(&x)
                || (250..=262).contains(&x)
                || (300..=310).contains(&x)
                || (346..=356).contains(&x);
            let in_intersection = on_cross && (on_broadway || on_north_ave || on_south_ave);
            let in_central_park = (198..=290).contains(&x) && (88..=154).contains(&y);

            let top_rgb = if on_broadway {
                let is_crosswalk = ((246..=248).contains(&x) || (264..=266).contains(&x) || (214..=215).contains(&x) || (297..=298).contains(&x))
                    && (y % 2 == 1)
                    && (244..=268).contains(&y);
                let is_double_yellow = (y == 255 || y == 257) && !in_intersection;
                if is_crosswalk {
                    crosswalk_white
                } else if is_double_yellow {
                    yellow_line
                } else {
                    asphalt
                }
            } else if in_central_park {
                let on_path = (x - 244).abs() < 4 || (y - 138).abs() < 4;
                if on_path { limestone } else { park_grass }
            } else if on_cross && (80..=432).contains(&y) {
                let is_crosswalk = ((240..=241).contains(&y) || (271..=272).contains(&y)) && (x % 2 == 0);
                if is_crosswalk { crosswalk_white } else { asphalt_side }
            } else if on_north_ave || on_south_ave {
                let is_dash = (y == 164 || y == 348) && ((x % 6) < 3) && !on_cross;
                if is_dash { crosswalk_white } else { asphalt_side }
            } else if y == 241 || y == 271 || y == 157 || y == 171 || y == 341 || y == 355 {
                curb
            } else {
                sidewalk
            };

            for z in gz..MAP_H as i32 {
                map.set_raw(x, y, z, true, jitter(if z == gz { top_rgb } else { concrete_sub }, x, y, z));
            }
        }
    }

    // 2. Central Park Edge (Sector A: 244, 138) — Low Stone Balustrade, Gazebo, Trees & Fountain!
    for (fx, fy) in [(244, 118)] {
        fill_box(map, fx - 5, fy - 5, gz - 1, fx + 5, fy + 5, gz - 1, true, limestone);
        fill_box(map, fx - 3, fy - 3, gz - 1, fx + 3, fy + 3, gz - 1, true, [52, 136, 178]);
        fill_box(map, fx - 1, fy - 1, gz - 3, fx + 1, fy + 1, gz - 1, true, limestone);
    }
    // Park stone walls along South edge leaving wide entrances at x=244±8 and flanking walks
    fill_box(map, 200, 154, gz - 1, 228, 154, gz - 1, true, limestone);
    fill_box(map, 260, 154, gz - 1, 288, 154, gz - 1, true, limestone);
    // Park Limestone Gazebo (224, 108)
    fill_box(map, 220, 104, gz - 5, 228, 112, gz - 5, true, limestone);
    for (px, py) in [(220, 104), (228, 104), (220, 112), (228, 112)] {
        fill_box(map, px, py, gz - 4, px, py, gz - 1, true, limestone);
    }
    for (tx, ty) in [
        (214, 108), (228, 126), (264, 108), (276, 126), (218, 146), (274, 146),
        (206, 98), (226, 94), (254, 96), (278, 98), (282, 116), (206, 124),
        (206, 140), (220, 128), (268, 128), (282, 138), (234, 102), (266, 122),
    ] {
        fill_box(map, tx, ty, gz - 4, tx, ty, gz - 1, true, [96, 68, 42]);
        fill_box(map, tx - 2, ty - 2, gz - 6, tx + 2, ty + 2, gz - 4, true, [52, 102, 46]);
    }

    // 3. South Financial Plaza (Sector C: 268, 374) — Greek-Revival Limestone Columns!
    for cx in [250i32, 258, 278, 286] {
        fill_box(map, cx, 396, gz - 7, cx + 1, 397, gz - 1, true, limestone);
    }
    fill_box(map, 248, 395, gz - 8, 289, 398, gz - 8, true, limestone);

    // 4. Expanded Multi-Station Underground NYC Subway Network (floor z=59, roof z=54..=55, 3m headroom!)
    // Main E-W Broadway Express Line (x=146..=366, y=252..=260) -> 220m underground route!
    for x in 146..=366 {
        for y in 252..=260 {
            if y == 252 || y == 260 {
                for z in 56..=59 {
                    let c = if z == 57 { subway_green } else { tile_cream };
                    map.set_raw(x, y, z, true, jitter(c, x, y, z));
                }
            } else {
                for z in 56..=58 {
                    map.set_raw(x, y, z, false, [0, 0, 0]);
                }
                let fc = if y == 255 || y == 257 { rail_steel } else if y == 256 { track_bed } else { platform_stone };
                map.set_raw(x, y, 59, true, jitter(fc, x, y, 59));
            }
        }
        // Solid roof over covered express spans (leaves 4 open stair wells!)
        let in_stair = (146..=151).contains(&x) || (216..=221).contains(&x) || (291..=296).contains(&x) || (361..=366).contains(&x);
        if !in_stair {
            for y in 252..=260 {
                map.set_raw(x, y, 55, true, concrete_sub);
                if x % 12 == 0 && (255..=257).contains(&y) {
                    map.set_raw(x, y, 55, true, subway_lamp);
                }
            }
        }
    }
    // 5th Ave N-S Cross-Tunnel connecting Central Park South -> Times Square -> Financial District!
    for y in 186..=326 {
        for x in 252..=260 {
            if x == 252 || x == 260 {
                if !(252..=260).contains(&y) {
                    for z in 56..=59 {
                        let c = if z == 57 { subway_green } else { tile_cream };
                        map.set_raw(x, y, z, true, jitter(c, x, y, z));
                    }
                }
            } else {
                for z in 56..=58 {
                    map.set_raw(x, y, z, false, [0, 0, 0]);
                }
                let fc = if x == 255 || x == 257 { rail_steel } else if x == 256 { track_bed } else { platform_stone };
                map.set_raw(x, y, 59, true, jitter(fc, x, y, 59));
            }
        }
        if (186..=326).contains(&y) && !(252..=260).contains(&y) {
            for x in 252..=260 {
                map.set_raw(x, y, 55, true, concrete_sub);
                if y % 12 == 0 && (255..=257).contains(&x) {
                    map.set_raw(x, y, 55, true, subway_lamp);
                }
            }
        }
    }
    // Open the 4-way Times Square Underground Junction intersection cleanly!
    fill_box(map, 253, 253, 56, 259, 259, 58, false, [0, 0, 0]);
    fill_box(map, 253, 253, 59, 259, 259, 59, true, platform_stone);

    // 4 Backfilled 5-Wide 1:1 Broadway Staircases + 2 N-S 5th Ave Staircases (6-neighbor collapse safe!)
    for (sx, dir) in [(146i32, 1i32), (216, 1), (296, -1), (366, -1)] {
        for k in 0..=5i32 {
            let x = sx + dir * k;
            let fz = gz + k;
            for y in 254..=258 {
                for z in 48..fz {
                    map.set_raw(x, y, z, false, [0, 0, 0]);
                }
                for z in fz..=59 {
                    map.set_raw(x, y, z, true, if z == fz { platform_stone } else { concrete_sub });
                }
            }
            for z in fz..=59 {
                map.set_raw(x, 253, z, true, concrete_sub);
                map.set_raw(x, 259, z, true, concrete_sub);
            }
            map.set_raw(x, 253, gz - 1, true, rail_iron);
            map.set_raw(x, 259, gz - 1, true, rail_iron);
        }
        let gx = sx - dir;
        for gy in [253i32, 259] {
            map.set_raw(gx, gy, gz - 1, true, rail_iron);
            map.set_raw(gx, gy, gz - 2, true, globe_green);
            map.set_raw(gx, gy, gz - 3, true, globe_white);
        }
    }
    for (sy, dir) in [(180i32, 1i32), (332, -1)] {
        for k in 0..=5i32 {
            let y = sy + dir * k;
            let fz = gz + k;
            for x in 254..=258 {
                for z in 48..fz {
                    map.set_raw(x, y, z, false, [0, 0, 0]);
                }
                for z in fz..=59 {
                    map.set_raw(x, y, z, true, if z == fz { platform_stone } else { concrete_sub });
                }
            }
            for z in fz..=59 {
                map.set_raw(253, y, z, true, concrete_sub);
                map.set_raw(259, y, z, true, concrete_sub);
            }
            map.set_raw(253, y, gz - 1, true, rail_iron);
            map.set_raw(259, y, gz - 1, true, rail_iron);
        }
    }

    // 5. Yellow Checker Taxicabs, Delivery Trucks, Newsstands, Traffic Lights, Hydrants & Street Barricades
    for (tx, ty) in [
        (178, 246), (178, 266), (232, 246), (232, 266),
        (280, 246), (280, 266), (334, 246), (334, 266),
        (228, 162), (284, 162), (228, 346), (284, 346),
        // Extra cabs along side avenues & outer cross streets (clear of subway wells & forts!)
        (124, 246), (124, 266), (388, 246), (388, 266),
        (161, 206), (161, 308), (351, 206), (351, 308),
    ] {
        build_nyc_taxi(map, tx, ty, gz);
    }
    // 6 delivery/military trucks creating crisp street-crossing cover
    for (vx, vy, var) in [
        (182, 164, 0), (330, 164, 0), (182, 348, 0), (330, 348, 0),
        (207, 210, 1), (305, 302, 1),
    ] {
        build_vehicle_cover(map, vx, vy, var);
    }
    // Sidewalk newsstands (stalls) & crate barricades
    for (i, (nx, ny)) in [(144, 238), (192, 274), (318, 238), (366, 274)].into_iter().enumerate() {
        let nc = if i % 2 == 0 { [44, 128, 86] } else { [186, 52, 46] };
        build_market_stall(map, nx, ny, nc, pole_dark, [142, 108, 66]);
    }
    for (cx, cy) in [
        (152, 246), (152, 266), (242, 224), (268, 218), (242, 288), (272, 288),
        (360, 246), (360, 266), (206, 174), (306, 174), (206, 336), (306, 336),
    ] {
        build_crate_cluster(map, cx, cy, [138, 104, 62], sandbag);
    }
    for (px, py, arm_dy) in [(248, 241, 1i32), (248, 271, -1), (264, 241, 1), (264, 271, -1)] {
        fill_box(map, px, py, 48, px, py, gz - 1, true, pole_dark);
        fill_box(map, px, py + arm_dy, 48, px, py + arm_dy * 2, 48, true, pole_dark);
        let sy = py + arm_dy * 2;
        map.set_raw(px, sy, 49, true, sig_red);
        map.set_raw(px, sy, 50, true, sig_amber);
        map.set_raw(px, sy, 51, true, sig_green);
    }
    for (hx, hy) in [(196, 241), (196, 271), (316, 241), (316, 271), (242, 171), (270, 341)] {
        map.set_raw(hx, hy, gz - 1, true, hydrant_red);
    }
    for rx in [238i32, 274] {
        fill_box(map, rx, 248, gz - 1, rx, 250, gz - 1, true, sandbag);
        fill_box(map, rx, 262, gz - 1, rx, 264, gz - 1, true, sandbag);
    }

    // 6. 16 Enterable 2-Story Brownstones, Tenements & Art-Deco Storefronts (16 exact overwatch spots)
    let mut clear: Vec<(i32, i32, i32)> = vec![
        (84, 256, 24),
        (428, 256, 24),
        (244, 138, 18),
        (256, 256, 18),
        (268, 374, 18),
        // Protect all 6 subway stairwell entrances!
        (149, 256, 8), (218, 256, 8), (294, 256, 8), (363, 256, 8),
        (256, 184, 8), (256, 328, 8),
    ];
    let buildings: [(bool, i32, i32, [u8; 3], [u8; 3]); 16] = [
        (true, 134, 224, [142, 92, 68], [72, 74, 82]),
        (true, 134, 288, [148, 72, 58], [66, 68, 74]),
        (true, 134, 190, [136, 86, 62], [68, 72, 78]),
        (true, 134, 322, [152, 78, 60], [64, 68, 74]),
        (true, 182, 224, [138, 86, 64], [70, 72, 80]),
        (true, 182, 190, [174, 166, 150], [74, 122, 102]),
        (true, 182, 294, [146, 84, 64], [68, 72, 78]),
        (true, 232, 294, [152, 76, 60], [68, 70, 76]),
        (false, 282, 224, [182, 176, 160], [70, 126, 106]),
        (false, 326, 294, [138, 88, 66], [72, 74, 82]),
        (false, 326, 224, [148, 86, 64], [70, 72, 80]),
        (false, 326, 190, [180, 172, 156], [70, 120, 102]),
        (false, 376, 224, [146, 86, 62], [68, 70, 76]),
        (false, 376, 288, [176, 170, 154], [72, 118, 98]),
        (false, 376, 190, [140, 88, 66], [70, 72, 80]),
        (false, 376, 322, [148, 74, 58], [66, 68, 74]),
    ];
    for (is_blue, hx, hy, wall, roof) in buildings {
        if let Some(cz) = place_house_safe(map, overwatch, is_blue, hx, hy, 14, 12, 2, wall, roof, &clear) {
            clear.push(cz);
        }
    }

    // Cycle 56: Wall-to-Wall NYC Urban Canyon — 4 Brownstone Rowhouse Strips + 14 Mid-Block Art-Deco Facades!
    let _ = build_rowhouse_strip(map, overwatch, true, 122, 142, true, [146, 86, 62], [174, 166, 150], [68, 70, 78], [72, 118, 98], &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, true, 122, 370, true, [152, 78, 60], [138, 86, 64], [64, 68, 74], [70, 72, 80], &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, false, 390, 142, true, [176, 170, 154], [142, 92, 68], [70, 126, 106], [68, 72, 78], &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, false, 390, 370, true, [140, 88, 66], [180, 172, 156], [66, 68, 74], [74, 122, 102], &mut clear);

    for (fx, fy, hw, hd, h, wc, tc, ac) in [
        // Outer W/E blocks framing Broadway approaches into true NYC canyons
        (106, 200, 12, 14, 18, [132, 134, 142], [176, 174, 166], [188, 54, 48]),
        (106, 312, 12, 14, 16, [156, 148, 136], [192, 188, 178], [46, 128, 88]),
        (406, 200, 12, 14, 17, [148, 88, 68], [182, 174, 160], [52, 118, 178]),
        (406, 312, 12, 14, 19, [122, 126, 134], [168, 168, 162], [218, 168, 48]),
        // Mid-block department stores & Art-Deco offices filling interior sidewalk slabs
        (182, 140, 12, 8, 15, [168, 162, 148], [202, 198, 188], [188, 54, 48]),
        (328, 140, 12, 8, 16, [136, 92, 72], [176, 168, 154], [46, 128, 88]),
        (184, 368, 12, 8, 15, [124, 128, 136], [166, 166, 160], [52, 118, 178]),
        (328, 368, 12, 8, 16, [172, 164, 148], [204, 198, 186], [218, 168, 48]),
        (232, 198, 10, 12, 18, [140, 94, 72], [178, 172, 160], [188, 54, 48]),
        (282, 196, 10, 10, 16, [126, 130, 138], [172, 172, 164], [46, 128, 88]),
        (232, 320, 10, 10, 16, [158, 152, 140], [194, 190, 180], [52, 118, 178]),
        (282, 318, 10, 10, 17, [146, 86, 66], [184, 178, 166], [218, 168, 48]),
        (182, 324, 10, 9, 14, [134, 136, 144], [176, 174, 168], [188, 54, 48]),
        (326, 324, 10, 9, 14, [164, 156, 142], [198, 192, 182], [46, 128, 88]),
    ] {
        if build_urban_block_facade(map, fx, fy, hw, hd, h, wc, tc, ac, &clear) {
            clear.push((fx, fy, hw.max(hd) + 2));
        }
    }

    // Extra dense Central Park tree groves (keeping Sector A (244,138,18), fountain & gazebo clear!)
    clear.push((244, 118, 8));
    clear.push((224, 108, 7));
    // Cycle 57: Raised Central Park Corner Knolls (z=50) + North/South Elevated Steel "El" Viaducts (deck_z=48)!
    build_terrace_platform(map, 200, 90, 226, 114, 50, park_grass, limestone, &[(213, 114, 0, 1), (226, 102, 1, 0)], &clear);
    build_terrace_platform(map, 262, 90, 288, 114, 50, park_grass, limestone, &[(275, 114, 0, 1), (262, 102, -1, 0)], &clear);
    build_elevated_viaduct(
        map, 112, 164, 400, 164, 3, 48, [74, 78, 86], pole_dark, [156, 162, 170],
        &[(158, 164, 0, 1), (206, 164, 0, 1), (256, 164, 0, 1), (304, 164, 0, 1), (350, 164, 0, 1), (112, 164, -1, 0)],
        &clear,
    );
    build_elevated_viaduct(
        map, 112, 348, 400, 348, 3, 48, [74, 78, 86], pole_dark, [156, 162, 170],
        &[(158, 348, 0, -1), (206, 348, 0, -1), (256, 348, 0, -1), (304, 348, 0, -1), (350, 348, 0, -1), (400, 348, 1, 0)],
        &clear,
    );
    // 14 Tight Corner Brownstones / Delis squeezing open sidewalk slabs into tight NYC alleys!
    for (idx, (is_blue, tx, ty, w, d, st)) in [
        (true, 128, 206, 10, 10, 2), (true, 128, 306, 10, 10, 2), (true, 146, 204, 10, 10, 3),
        (true, 146, 308, 10, 10, 3), (true, 182, 206, 10, 10, 2), (true, 182, 306, 10, 10, 2),
        (true, 232, 224, 10, 10, 2),
        (false, 282, 288, 10, 10, 2), (false, 326, 206, 10, 10, 2), (false, 326, 306, 10, 10, 2),
        (false, 366, 204, 10, 10, 3), (false, 366, 308, 10, 10, 3), (false, 384, 206, 10, 10, 2),
        (false, 384, 306, 10, 10, 2),
    ].into_iter().enumerate() {
        let wc = if idx % 2 == 0 { [146, 84, 62] } else { [172, 164, 148] };
        if let Some(cz) = build_tight_cqb_block(map, overwatch, is_blue, tx, ty, w, d, st, wc, [66, 70, 76], &clear) {
            clear.push(cz);
        }
    }
    // 12 Compact Mid-Block Facades filling remaining flat gray concrete aprons
    for (fx, fy, hw, hd, h, wc, tc, ac) in [
        (178, 182, 8, 7, 15, [138, 140, 148], [176, 174, 168], [188, 54, 48]),
        (178, 330, 8, 7, 16, [152, 86, 66], [186, 178, 164], [46, 128, 88]),
        (332, 182, 8, 7, 15, [168, 162, 148], [202, 198, 188], [52, 118, 178]),
        (332, 330, 8, 7, 16, [126, 130, 138], [172, 172, 164], [218, 168, 48]),
        (134, 208, 8, 7, 14, [144, 92, 68], [180, 172, 160], [188, 54, 48]),
        (134, 304, 8, 7, 14, [164, 158, 144], [198, 194, 184], [46, 128, 88]),
        (376, 208, 8, 7, 14, [132, 136, 144], [174, 174, 168], [52, 118, 178]),
        (376, 304, 8, 7, 14, [148, 82, 62], [182, 174, 162], [218, 168, 48]),
        (224, 224, 8, 7, 15, [156, 150, 138], [194, 190, 180], [188, 54, 48]),
        (288, 224, 8, 7, 15, [134, 138, 146], [174, 172, 166], [46, 128, 88]),
        (224, 286, 8, 7, 15, [148, 88, 68], [184, 176, 164], [52, 118, 178]),
        (288, 286, 8, 7, 15, [172, 166, 152], [206, 202, 192], [218, 168, 48]),
    ] {
        if build_urban_block_facade(map, fx, fy, hw, hd, h, wc, tc, ac, &clear) {
            clear.push((fx, fy, hw.max(hd) + 2));
        }
    }
    build_forest_grove(map, rng, 214, 116, 16, 14, false, false, &clear);
    build_forest_grove(map, rng, 274, 116, 16, 14, false, false, &clear);

    // Extra taxis & delivery trucks on street level clear of elevated El-train decks!
    for (tx, ty) in [
        (114, 174), (114, 338), (398, 174), (398, 338),
        (161, 136), (161, 376), (351, 136), (351, 376),
    ] {
        build_nyc_taxi(map, tx, ty, gz);
    }
    for (vx, vy, var) in [(136, 174, 0), (376, 174, 0), (136, 338, 0), (376, 338, 0)] {
        build_vehicle_cover(map, vx, vy, var);
    }

    // 7. Towering Art-Deco Manhattan Perimeter Skyline (8 core + 6 extra mid-block offices!)
    for (cx, cy, hw, hd, top_z, wall, trim, spire, wt, marq, fdir) in [
        (132, 116, 12, 9, 20, [122, 124, 130], [164, 162, 154], false, true, Some([228, 58, 52]), 1),
        (174, 116, 12, 9, 18, [144, 84, 66], [178, 170, 154], false, false, Some([52, 184, 232]), 1),
        (338, 116, 13, 10, 16, [178, 174, 162], [208, 204, 194], true, false, Some([246, 206, 62]), 1),
        (382, 116, 12, 9, 22, [78, 84, 94], [146, 150, 156], false, true, Some([222, 74, 176]), 1),
        (132, 396, 12, 9, 22, [168, 158, 142], [198, 192, 180], false, false, Some([52, 184, 232]), -1),
        (174, 396, 12, 9, 18, [78, 84, 94], [146, 150, 156], false, true, Some([228, 58, 52]), -1),
        (338, 396, 13, 10, 16, [178, 174, 162], [208, 204, 194], true, false, Some([246, 206, 62]), -1),
        (382, 396, 12, 9, 20, [122, 124, 130], [164, 162, 154], false, true, Some([46, 196, 112]), -1),
        // 6 extra outer Art-Deco offices framing outer avenues
        (96, 116, 11, 9, 24, [156, 150, 138], [192, 186, 174], false, true, Some([232, 184, 48]), 1),
        (96, 396, 11, 9, 22, [126, 128, 136], [172, 172, 166], false, false, Some([52, 184, 232]), -1),
        (416, 116, 11, 9, 24, [138, 86, 68], [176, 168, 154], false, true, Some([228, 58, 52]), 1),
        (416, 396, 11, 9, 22, [168, 162, 148], [202, 198, 188], false, false, Some([46, 196, 112]), -1),
        (228, 412, 11, 8, 20, [118, 122, 130], [164, 164, 160], false, true, Some([222, 74, 176]), -1),
        (306, 412, 11, 8, 18, [176, 170, 158], [206, 202, 190], true, false, Some([246, 206, 62]), -1),
    ] {
        build_art_deco_tower(map, cx, cy, hw, hd, gz, top_z, wall, trim, spire, wt, marq, fdir);
    }

    let _ = rng;
    build_team_fort(map, layout.blue_base.0, layout.blue_base.1, [52, 102, 168]);
    build_team_fort(map, layout.green_base.0, layout.green_base.1, [58, 134, 68]);
}

// ============================================================
// 5/10 — Normandy River (Expanded Classic AoS, 392x376m)
// ============================================================

fn build_normandy_river(map: &mut VoxelMap, rng: &mut StdRng, layout: &MapLayout, overwatch: &mut Vec<(bool, Vec3)>) {
    let seed_off = rng.gen_range(0..1000) as f32;
    for y in 0..MAP_D as i32 {
        let fy = y as f32;
        let river_center = 256.0 + (fy * 0.018 + seed_off * 0.01).sin() * 12.0;
        for x in 0..MAP_W as i32 {
            let fx = x as f32;
            let dist_river = (fx - river_center).abs();
            let hills = (fx * 0.022 + seed_off).sin() * 2.4
                + (fy * 0.024 - seed_off * 0.4).cos() * 2.2
                + ((fx + fy) * 0.012).sin() * 1.5;
            let bank_blend = ((dist_river - 16.0) / 16.0).clamp(0.0, 1.0);
            let bank_rise = ((dist_river - 18.0).max(0.0) / 48.0).clamp(0.0, 1.0) * 9.0;
            let elev = if dist_river < 14.0 {
                0
            } else if dist_river < 18.0 {
                1
            } else {
                let target = (2.0 + bank_rise + hills).clamp(1.0, 17.0);
                (1.0 + (target - 1.0) * bank_blend).round().clamp(1.0, 17.0) as i32
            };
            let top_z = (MAP_H as i32 - 1) - elev;
            for z in top_z..MAP_H as i32 {
                let rgb = if z == MAP_H as i32 - 1 && dist_river < 14.0 {
                    [78, 86, 68]
                } else if z == top_z {
                    if dist_river < 19.0 {
                        [148, 134, 96]
                    } else if elev > 11 {
                        [82, 108, 54]
                    } else {
                        [74, 108, 52]
                    }
                } else if z < top_z + 3 {
                    [102, 78, 54]
                } else {
                    [96, 94, 88]
                };
                map.set_raw(x, y, z, true, jitter(rgb, x, y, z));
            }
        }
    }

    // 3 Wide-Spread Destructible Voxel Bridges (y=160, 256, 352)
    build_stone_arch_bridge(map, 256, 232, 280, 56);
    build_timber_bridge(map, 160, 234, 278, 57);
    build_timber_bridge(map, 352, 234, 278, 57);

    // Extended zig-zag timber trenches flanking both banks
    build_trench_north_south(map, 204, 118, 394, &[160, 256, 352]);
    build_trench_north_south(map, 308, 118, 394, &[160, 256, 352]);

    // 12 Enterable 2-story Normandy farmhouses & barns
    let mut clear: Vec<(i32, i32, i32)> = vec![
        (88, 256, 24), (424, 256, 24), (256, 256, 30), (256, 160, 26), (256, 352, 26),
        (228, 160, 14), (284, 160, 14), (228, 256, 14), (284, 256, 14), (228, 352, 14), (284, 352, 14),
        (204, 160, 18), (308, 352, 18),
    ];
    for (is_blue, hx, hy, wall, roof) in [
        (true, 178, 198, [156, 146, 126], [122, 64, 48]),
        (true, 178, 314, [136, 78, 62], [108, 58, 44]),
        (true, 146, 256, [154, 144, 122], [120, 62, 46]),
        (true, 134, 174, [148, 136, 114], [116, 60, 44]),
        (true, 134, 338, [134, 82, 62], [104, 56, 42]),
        (true, 168, 128, [152, 142, 122], [118, 64, 46]),
        (false, 334, 198, [154, 144, 122], [120, 62, 46]),
        (false, 334, 314, [134, 76, 60], [106, 56, 42]),
        (false, 366, 256, [156, 146, 126], [122, 64, 48]),
        (false, 378, 174, [148, 136, 114], [116, 60, 44]),
        (false, 378, 338, [134, 82, 62], [104, 56, 42]),
        (false, 344, 384, [152, 142, 122], [118, 64, 46]),
    ] {
        if let Some(cz) = place_house_safe(map, overwatch, is_blue, hx, hy, 14, 12, 2, wall, roof, &clear) {
            clear.push(cz);
        }
    }

    build_pillbox(map, 228, 240, true);
    build_pillbox(map, 228, 272, true);
    build_pillbox(map, 284, 240, false);
    build_pillbox(map, 284, 272, false);

    build_team_fort(map, layout.blue_base.0, layout.blue_base.1, [52, 102, 168]);
    build_team_fort(map, layout.green_base.0, layout.green_base.1, [58, 134, 68]);

    let cobble = [104, 98, 88];
    paint_road_segment(map, 88, 256, 232, 256, 3, cobble);
    paint_road_segment(map, 280, 256, 424, 256, 3, cobble);
    paint_road_segment(map, 190, 160, 190, 352, 2, cobble);
    paint_road_segment(map, 322, 160, 322, 352, 2, cobble);

    // Cycle 56: Protect ±16m Normandy overwatch approach points before placing compounds/barns/ruins/groves!
    let existing_ow: Vec<(bool, Vec3)> = overwatch.clone();
    for (is_b, p) in existing_ow {
        let sx = p.x.round() as i32 + if is_b { -16 } else { 16 };
        let sy = p.z.round() as i32;
        clear.push((sx, sy, 6));
    }

    // 4 Walled Normandy Farmstead Compounds, 2 Large Barns (24x16) & 2 Bombed Stone Ruin Blocks!
    let stone_wall = [128, 122, 110];
    for (is_blue, cx, cy) in [(true, 116, 124), (true, 116, 388), (false, 396, 124), (false, 396, 388)] {
        if let Some(cz) = build_compound(map, overwatch, is_blue, cx, cy, [154, 144, 122], [118, 62, 46], cobble, &clear) {
            clear.push(cz);
        }
    }
    for (is_blue, wx, wy) in [(true, 158, 102), (false, 354, 412)] {
        if let Some(cz) = build_warehouse(map, overwatch, is_blue, wx, wy, 24, 16, [132, 86, 58], [98, 56, 40], &clear) {
            clear.push(cz);
        }
    }
    for (rx, ry) in [(216, 206), (296, 306)] {
        if let Some(cz) = build_ruined_block(map, rx, ry, 20, 16, stone_wall, cobble, &clear) {
            clear.push(cz);
        }
    }

    // Bocage hedgerow fields with wide 4-block infantry gaps every 16 blocks!
    let hedge_leaf = [44, 78, 36];
    let hedge_dirt = [98, 76, 52];
    for (x0, y0, x1, y1) in [
        (114, 146, 174, 146), (114, 222, 162, 222), (114, 290, 162, 290), (114, 368, 174, 368),
        (338, 146, 398, 146), (350, 222, 398, 222), (350, 290, 398, 290), (338, 368, 398, 368),
        (158, 186, 158, 224), (158, 288, 158, 326), (354, 186, 354, 224), (354, 288, 354, 326),
        // Outer flank hedgerow enclosures
        (96, 180, 128, 180), (96, 332, 128, 332), (384, 180, 416, 180), (384, 332, 416, 332),
    ] {
        build_hedgerow_segment(map, x0, y0, x1, y1, hedge_leaf, hedge_dirt, &clear);
    }

    // 8 L-shaped field stone walls, 10 crate/truck cover points & 4 sandbag emplacements
    for (wx, wy, lx, ly, orient) in [
        (194, 226, 6, 6, 0), (194, 286, 6, 6, 2), (318, 226, 6, 6, 1), (318, 286, 6, 6, 3),
        (164, 382, 7, 5, 0), (348, 130, 7, 5, 1), (218, 186, 6, 5, 0), (294, 326, 6, 5, 3),
    ] {
        if !near_any_clear(wx, wy, &clear) {
            build_ruined_wall_l(map, wx, wy, lx, ly, 2, orient, stone_wall, &clear);
        }
    }
    for (vx, vy, var) in [(164, 240, 0), (164, 272, 1), (348, 240, 0), (348, 272, 1)] {
        if !near_any_clear(vx, vy, &clear) {
            build_vehicle_cover(map, vx, vy, var);
        }
    }
    for (cx, cy) in [
        (132, 238), (132, 274), (212, 232), (212, 280), (300, 232), (300, 280),
        (380, 238), (380, 274), (214, 324), (298, 188),
    ] {
        if !near_any_clear(cx, cy, &clear) {
            build_crate_cluster(map, cx, cy, [120, 88, 54], [78, 94, 58]);
        }
    }
    let sb = [156, 140, 100];
    build_sandbag_line(map, 224, 178, 224, 196, sb, &clear);
    build_sandbag_line(map, 224, 316, 224, 334, sb, &clear);
    build_sandbag_line(map, 288, 178, 288, 196, sb, &clear);
    build_sandbag_line(map, 288, 316, 288, 334, sb, &clear);

    // Cycle 57: 2 Raised Village Plateau Terraces (z=50), 4 Sunken Bocage Lanes (depth=2) & 12 Tight Stone Cottages!
    build_terrace_platform(map, 124, 174, 172, 228, 50, cobble, stone_wall, &[(172, 182, 1, 0), (148, 228, 0, 1)], &clear);
    build_terrace_platform(map, 340, 284, 388, 338, 50, cobble, stone_wall, &[(340, 328, -1, 0), (364, 284, 0, -1)], &clear);
    for (x0, y0, x1, y1) in [
        (124, 238, 186, 238), (124, 274, 186, 274), (326, 238, 388, 238), (326, 274, 388, 274),
    ] {
        build_sunken_corridor(map, x0, y0, x1, y1, 2, 2, hedge_dirt, stone_wall, &clear);
    }
    for (is_blue, tx, ty, w, d) in [
        (true, 134, 198, 12, 10), (true, 158, 198, 10, 10), (true, 154, 222, 12, 10),
        (true, 156, 286, 12, 10), (true, 196, 236, 10, 10), (true, 196, 276, 10, 10),
        (false, 316, 236, 10, 10), (false, 316, 276, 10, 10), (false, 356, 226, 12, 10),
        (false, 356, 286, 12, 10), (false, 378, 314, 12, 10), (false, 354, 314, 10, 10),
    ] {
        // Keep ±16m approach outside every overwatch perch clear for test_house_overwatch_perches_reachable_on_normandy!
        let hw = w / 2;
        let ox = tx + if is_blue { hw - 1 } else { -(hw - 1) };
        let appr_x = ox + if is_blue { -16 } else { 16 };
        if !near_any_clear(appr_x, ty, &clear) {
            if let Some(cz) = build_tight_cqb_block(map, overwatch, is_blue, tx, ty, w, d, 2, [152, 142, 124], [116, 60, 44], &clear) {
                clear.push(cz);
                clear.push((appr_x, ty, 6));
            }
        }
    }
    // 4 Extra Stone Village Ruin Shells breaking open bank fields
    for (rx, ry) in [(216, 306), (296, 206), (176, 352), (336, 160)] {
        if let Some(cz) = build_ruined_block(map, rx, ry, 16, 14, stone_wall, cobble, &clear) {
            clear.push(cz);
        }
    }

    scatter_craters_clear(map, rng, (130, 382, 100, 412), 44, &clear);
    // 22 Dense Normandy Woodland Copses + background scattered broadleaf trees!
    for (gx, gy, r, cnt) in [
        (100, 160, 16, 12), (100, 352, 16, 12), (196, 114, 16, 12), (212, 396, 18, 14),
        (146, 398, 16, 12), (168, 226, 12, 9), (168, 286, 12, 9),
        (412, 160, 16, 12), (412, 352, 16, 12), (316, 114, 16, 12), (300, 396, 18, 14),
        (366, 114, 16, 12), (344, 226, 12, 9), (344, 286, 12, 9),
        (146, 256, 10, 8), (186, 178, 10, 8), (186, 334, 10, 8), (222, 142, 10, 8),
        (366, 256, 10, 8), (326, 178, 10, 8), (326, 334, 10, 8), (290, 370, 10, 8),
    ] {
        build_forest_grove(map, rng, gx, gy, r, cnt, false, false, &clear);
    }
    scatter_trees_clear(map, rng, (72, 440, 80, 432), 180, &clear, false, false);
}

// ============================================================
// 6/10 — Omaha Beach (Expanded D-Day Amphibious Bluffs, 384x368m)
// ============================================================

fn build_omaha_beach(map: &mut VoxelMap, rng: &mut StdRng, layout: &MapLayout, overwatch: &mut Vec<(bool, Vec3)>) {
    let sand = [184, 166, 122];
    let wet_sand = [138, 122, 92];
    let grass = [76, 108, 52];
    let rock = [110, 106, 98];
    let steel = [70, 72, 74];
    let wood = [112, 82, 52];

    for y in 0..MAP_D as i32 {
        let fy = y as f32;
        for x in 0..MAP_W as i32 {
            let fx = x as f32;
            let wave = (fy * 0.025).sin() * 6.0;
            let sx = fx + wave;
            let elev = if sx < 78.0 {
                0
            } else if sx < 186.0 {
                // Wide dry D-Day landing beach (elev 2..=6) rising gently toward the seawall
                (2.5 + (sx - 78.0) / 32.0).round().clamp(2.0, 6.0) as i32
            } else if sx < 246.0 {
                // 3 wide graded bluff assault draws at y=156, y=256, y=356!
                let draw_d = (fy - 156.0).abs().min((fy - 256.0).abs()).min((fy - 356.0).abs());
                let t = ((sx - 186.0) / 60.0).clamp(0.0, 1.0);
                let bluff = 6.0 + t * 9.0;
                if draw_d < 20.0 {
                    (6.0 + t * 8.0).round() as i32
                } else {
                    bluff.round() as i32
                }
            } else {
                // Inland Normandy bocage plateau
                let h = (fx * 0.02).sin() * 1.8 + (fy * 0.022).cos() * 1.8;
                (14.5 + h).round().clamp(12.0, 17.0) as i32
            };
            let top_z = (MAP_H as i32 - 1) - elev;
            for z in top_z..MAP_H as i32 {
                let rgb = if z == top_z {
                    if sx < 98.0 { wet_sand } else if sx < 194.0 { sand } else { grass }
                } else if z < top_z + 3 {
                    if sx < 194.0 { sand } else { [102, 78, 54] }
                } else {
                    rock
                };
                map.set_raw(x, y, z, true, jitter(rgb, x, y, z));
            }
        }
    }

    // Clifftop Atlantic Wall pillboxes & trenches
    for py in [132i32, 182, 232, 280, 332, 380] {
        build_pillbox(map, 260, py, false);
    }
    build_trench_north_south(map, 294, 120, 392, &[156, 256, 356]);

    // 10 Enterable inland Normandy cottages & beach guardhouses
    let mut clear: Vec<(i32, i32, i32)> = vec![
        (92, 256, 24),
        (420, 256, 24),
        (layout.sectors[0].0, layout.sectors[0].1, 20),
        (layout.sectors[1].0, layout.sectors[1].1, 22),
        (layout.sectors[2].0, layout.sectors[2].1, 20),
    ];
    for (is_blue, hx, hy) in [
        (true, 160, 204),
        (true, 160, 308),
        (true, 146, 132),
        (true, 146, 380),
        (false, 338, 178),
        (false, 338, 334),
        (false, 336, 256),
        (false, 358, 124),
        (false, 358, 388),
        (false, 378, 220),
    ] {
        if let Some(cz) = place_house_safe(map, overwatch, is_blue, hx, hy, 14, 12, 2, [152, 142, 124], [118, 62, 46], &clear) {
            clear.push(cz);
        }
    }

    build_team_fort(map, layout.blue_base.0, layout.blue_base.1, [52, 102, 168]);
    build_team_fort(map, layout.green_base.0, layout.green_base.1, [58, 134, 68]);

    // Scatter shell craters BEFORE isolated props/stakes so craters never sever voxel columns!
    scatter_craters_clear(map, rng, (130, 360, 100, 412), 52, &clear);

    // Higgins Landing Craft hulks along shoreline (8 craft across the D-Day beachhead!)
    for hy in [118i32, 156, 184, 212, 300, 328, 356, 394] {
        let hz = map.surface_z(112, hy).min(WATER_LEVEL_Z - 1);
        fill_box(map, 104, hy - 3, hz - 2, 120, hy + 3, (hz + 2).min(63), true, [94, 98, 92]);
        fill_box(map, 106, hy - 2, hz - 2, 118, hy + 2, hz - 1, false, [0, 0, 0]);
        fill_box(map, 121, hy - 2, hz - 1, 123, hy + 2, hz - 1, true, wood);
    }

    // Extra bluffs Atlantic Wall casemate bunkers (4 more overlooking draws & beach!)
    for (bx, by) in [(258, 108), (262, 206), (262, 306), (258, 404)] {
        if build_field_bunker(map, bx, by, -1, 0, &clear) {
            clear.push((bx, by, 6));
        }
    }

    // Denser Czech Hedgehog steel obstacles & grounded timber stakes across the tidal flats
    for hy in (102i32..=408).step_by(18) {
        for hx in [134i32, 154, 174, 192] {
            if (hy - 156).abs() < 11 || (hy - 256).abs() < 11 || (hy - 356).abs() < 11 {
                continue;
            }
            if near_any_clear(hx, hy, &clear) {
                continue;
            }
            let hz = map.surface_z(hx, hy);
            if hz >= WATER_LEVEL_Z - 2 {
                continue;
            }
            fill_box(map, hx, hy, hz - 2, hx, hy, hz, true, steel);
            fill_box(map, hx - 1, hy, hz - 1, hx + 1, hy, hz - 1, true, steel);
            if (hx + hy) % 3 == 0 && !near_any_clear(hx + 3, hy, &clear) {
                let sgz = map.surface_z(hx + 3, hy);
                if sgz < WATER_LEVEL_Z - 2 && sgz > 8 {
                    fill_box(map, hx + 3, hy, sgz - 2, hx + 3, hy, (sgz + 1).min(63), true, wood);
                }
            }
        }
    }

    // Beach sandbag firing pits & seawall cover along assault draws
    let sb = [156, 140, 100];
    for (x0, y0, x1, y1) in [
        (168, 148, 168, 166), (168, 246, 168, 268), (168, 346, 168, 366),
        (210, 184, 210, 218), (210, 294, 210, 328), (232, 222, 232, 240),
    ] {
        build_sandbag_line(map, x0, y0, x1, y1, sb, &clear);
    }
    // Inland bocage hedgerows, military trucks & supply crate dumps
    let hedge_leaf = [44, 78, 36];
    let hedge_dirt = [98, 76, 52];
    for (x0, y0, x1, y1) in [
        (312, 144, 374, 144), (312, 210, 360, 210), (312, 302, 360, 302), (312, 368, 374, 368),
    ] {
        build_hedgerow_segment(map, x0, y0, x1, y1, hedge_leaf, hedge_dirt, &clear);
    }
    for (vx, vy, var) in [(132, 240, 0), (132, 272, 1), (364, 256, 0), (364, 294, 1)] {
        if !near_any_clear(vx, vy, &clear) {
            build_vehicle_cover(map, vx, vy, var);
        }
    }
    for (cx, cy) in [
        (144, 178), (144, 332), (186, 232), (186, 280),
        (318, 192), (318, 320), (376, 170), (376, 342),
    ] {
        if !near_any_clear(cx, cy, &clear) {
            build_crate_cluster(map, cx, cy, [120, 88, 54], [82, 92, 58]);
        }
    }

    // Cycle 56: Concrete dragon's teeth pyramids along beach obstacles
    for hy in (110i32..=400).step_by(30) {
        if (hy - 156).abs() < 12 || (hy - 256).abs() < 12 || (hy - 356).abs() < 12 {
            continue;
        }
        let hx = 198i32;
        if near_any_clear(hx, hy, &clear) {
            continue;
        }
        let hz = map.surface_z(hx, hy);
        if hz < WATER_LEVEL_Z - 1 && hz > 10 {
            fill_box(map, hx - 1, hy - 1, hz - 1, hx + 1, hy + 1, (hz + 2).min(63), true, [132, 130, 124]);
            map.set_raw(hx, hy, hz - 2, true, [146, 144, 136]);
        }
    }

    // Cycle 57: Multi-Tier Coastal Assault — Graded Seawall Shelf (z=55), Mid-Bluff Ledge (z=51) & High Manor Knoll (z=45)!
    // Wide 6-block graded ramps every ~32m prevent AI beach traps while protecting all 3 assault draws!
    let mut draw_clear = clear.clone();
    for dy in [156, 256, 356] {
        draw_clear.push((188, dy, 16));
        draw_clear.push((216, dy, 14));
        draw_clear.push((236, dy, 14));
        draw_clear.push((260, dy, 12));
    }
    build_terrace_platform(
        map, 184, 108, 198, 404, 56, rock, rock,
        &[
            (184, 124, -1, 0), (184, 184, -1, 0), (184, 224, -1, 0), (184, 288, -1, 0), (184, 328, -1, 0), (184, 388, -1, 0),
            (198, 124, 1, 0), (198, 184, 1, 0), (198, 224, 1, 0), (198, 288, 1, 0), (198, 328, 1, 0), (198, 388, 1, 0),
        ],
        &draw_clear,
    );
    build_terrace_platform(
        map, 224, 108, 240, 404, 51, grass, rock,
        &[
            (224, 124, -1, 0), (224, 184, -1, 0), (224, 220, -1, 0), (224, 292, -1, 0), (224, 328, -1, 0), (224, 388, -1, 0),
            (240, 124, 1, 0), (240, 206, 1, 0), (240, 306, 1, 0), (240, 388, 1, 0),
        ],
        &draw_clear,
    );
    // High inland manor knoll (z=45)
    build_terrace_platform(map, 344, 228, 392, 284, 45, grass, rock, &[(368, 228, 0, -1), (368, 284, 0, 1)], &clear);
    // 14 Tight Clifftop Normandy Village Cottages (9-12m tight stone lanes!)
    for (is_blue, tx, ty, w, d) in [
        (false, 308, 152, 12, 10), (false, 308, 186, 10, 10), (false, 308, 220, 12, 10),
        (false, 308, 292, 12, 10), (false, 308, 326, 10, 10), (false, 308, 360, 12, 10),
        (false, 334, 152, 10, 10), (false, 334, 212, 10, 10), (false, 334, 300, 10, 10),
        (false, 334, 360, 10, 10), (false, 364, 154, 12, 10), (false, 364, 358, 12, 10),
        (false, 386, 244, 10, 10), (false, 386, 268, 10, 10),
    ] {
        if let Some(cz) = build_tight_cqb_block(map, overwatch, is_blue, tx, ty, w, d, 2, [148, 138, 120], [116, 62, 46], &clear) {
            clear.push(cz);
        }
    }

    // Inland Normandy Village behind the bluff: 2 Rowhouse Strips, 3 Compounds, 1 Large Stone Barn & 12 Woodland Groves!
    let _ = build_rowhouse_strip(map, overwatch, false, 396, 158, false, [152, 142, 124], [136, 86, 66], [118, 62, 46], [86, 74, 62], &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, false, 396, 354, false, [136, 86, 66], [152, 142, 124], [86, 74, 62], [118, 62, 46], &mut clear);
    for (is_blue, cx, cy) in [(false, 378, 314), (false, 372, 256)] {
        if let Some(cz) = build_compound(map, overwatch, is_blue, cx, cy, [150, 140, 122], [114, 60, 44], rock, &clear) {
            clear.push(cz);
        }
    }
    if let Some(cz) = build_warehouse(map, overwatch, false, 326, 108, 24, 16, [138, 130, 114], [96, 56, 40], &clear) {
        clear.push(cz);
    }
    for (gx, gy, r, cnt) in [
        (308, 112, 16, 12), (398, 132, 18, 14), (412, 196, 16, 12), (412, 316, 16, 12),
        (398, 384, 18, 14), (308, 400, 16, 12), (326, 214, 14, 10), (326, 298, 14, 10),
        (356, 166, 14, 10), (356, 346, 14, 10), (288, 164, 12, 9), (288, 348, 12, 9),
    ] {
        build_forest_grove(map, rng, gx, gy, r, cnt, false, false, &clear);
    }
    scatter_trees_clear(map, rng, (280, 440, 80, 432), 180, &clear, false, false);
}

// ============================================================
// 7/10 — Stalingrad Ruins (Expanded Industrial Urban Ruins, 384x368m)
// ============================================================

fn build_stalingrad_ruins(map: &mut VoxelMap, rng: &mut StdRng, layout: &MapLayout, overwatch: &mut Vec<(bool, Vec3)>) {
    let gz = 54i32;
    let snow = [212, 218, 224];
    let rubble = [122, 114, 106];
    let ash = [84, 82, 80];
    let brick = [138, 68, 56];
    let factory_gray = [104, 104, 108];
    let concrete = [128, 126, 120];
    let steel_dark = [62, 64, 68];

    for y in 0..MAP_D as i32 {
        for x in 0..MAP_W as i32 {
            let road = (y - 256).abs() < 12 || (x - 256).abs() < 10 || (y - 148).abs() < 9 || (y - 364).abs() < 9;
            let patch = ((x as f32 * 0.03).sin() + (y as f32 * 0.035).cos()) > 0.25;
            let rgb = if road { ash } else if patch { snow } else { rubble };
            for z in gz..MAP_H as i32 {
                map.set_raw(x, y, z, true, jitter(if z == gz { rgb } else { concrete }, x, y, z));
            }
        }
    }

    // Central Pavlov's Fountain Square at B (256, 256) — spire offset so center stays walkable at y=11!
    fill_box(map, 240, 240, gz, 272, 272, gz, true, concrete);
    fill_box(map, 249, 249, gz - 1, 263, 263, gz - 1, true, concrete);
    fill_box(map, 251, 251, gz - 1, 261, 261, gz - 1, true, [186, 198, 210]);
    fill_box(map, 255, 250, gz - 4, 257, 252, gz - 1, true, concrete);

    // North Grain Elevator Landmark beside A (240, 148)
    fill_box(map, 206, 104, 42, 224, 122, gz - 1, true, factory_gray);
    fill_box(map, 208, 106, 42, 222, 120, gz - 1, false, [0, 0, 0]);
    fill_box(map, 214, 122, gz - 3, 217, 122, gz - 1, false, [0, 0, 0]);

    // South Red-Brick Tractor Foundry shell beside C (276, 364)
    fill_box(map, 294, 384, 45, 326, 408, gz - 1, true, brick);
    fill_box(map, 296, 386, 45, 324, 406, gz - 1, false, [0, 0, 0]);
    fill_box(map, 308, 384, gz - 3, 312, 384, gz - 1, false, [0, 0, 0]);
    fill_box(map, 294, 395, gz - 3, 294, 398, gz - 1, false, [0, 0, 0]);

    // 16 Enterable bombed-out apartment & industrial ruin blocks
    let mut clear: Vec<(i32, i32, i32)> = vec![
        (92, 256, 24), (420, 256, 24), (240, 148, 22), (256, 256, 24), (276, 364, 22),
        (215, 113, 14), (310, 396, 18),
    ];
    let buildings: [(bool, i32, i32, [u8; 3]); 16] = [
        (true, 166, 206, brick),
        (true, 166, 306, concrete),
        (true, 212, 202, factory_gray),
        (true, 212, 310, brick),
        (true, 134, 178, factory_gray),
        (true, 134, 334, brick),
        (true, 176, 114, concrete),
        (true, 176, 394, factory_gray),
        (false, 300, 202, concrete),
        (false, 300, 310, factory_gray),
        (false, 346, 206, brick),
        (false, 346, 306, concrete),
        (false, 378, 178, brick),
        (false, 378, 334, factory_gray),
        (false, 336, 114, concrete),
        (false, 342, 394, brick),
    ];
    for (is_blue, bx, by, wall) in buildings {
        if let Some(cz) = place_house_safe(map, overwatch, is_blue, bx, by, 14, 12, 2, wall, ash, &clear) {
            clear.push(cz);
        }
    }

    // 16 L-shaped brick/concrete ruin walls carving tight Stalingrad fighting pockets
    for (wx, wy, lx, ly, orient, col) in [
        (148, 232, 8, 6, 0, brick), (148, 280, 8, 6, 2, concrete), (192, 178, 7, 6, 0, factory_gray),
        (192, 334, 7, 6, 2, brick), (232, 188, 7, 6, 0, concrete), (232, 326, 7, 6, 2, factory_gray),
        (280, 188, 7, 6, 1, brick), (280, 326, 7, 6, 3, concrete), (322, 178, 7, 6, 1, concrete),
        (322, 334, 7, 6, 3, brick), (366, 232, 8, 6, 1, factory_gray), (366, 280, 8, 6, 3, brick),
        (210, 142, 6, 6, 0, brick), (304, 142, 6, 6, 1, concrete), (210, 372, 6, 6, 2, factory_gray),
        (304, 372, 6, 6, 3, brick),
    ] {
        if !near_any_clear(wx, wy, &clear) {
            build_ruined_wall_l(map, wx, wy, lx, ly, 3, orient, col, &clear);
        }
    }

    // 12 rubble/crate piles & 6 burned trucks/streetcars across snow boulevards
    for (cx, cy) in [
        (188, 224), (188, 288), (230, 228), (230, 284), (282, 228), (282, 284),
        (324, 224), (324, 288), (160, 154), (352, 154), (160, 358), (352, 358),
    ] {
        if !near_any_clear(cx, cy, &clear) {
            build_crate_cluster(map, cx, cy, rubble, concrete);
        }
    }
    for (vx, vy, var) in [
        (158, 256, 5), (206, 256, 5), (306, 256, 5), (354, 256, 5),
        (256, 198, 2), (256, 314, 2),
    ] {
        if !near_any_clear(vx, vy, &clear) {
            build_vehicle_cover(map, vx, vy, var);
        }
    }

    // Steel tank traps along broad snow boulevards
    for (tx, ty) in [
        (188, 252), (232, 260), (280, 252), (324, 260),
        (174, 264), (218, 248), (294, 264), (338, 248),
        (248, 178), (264, 178), (248, 334), (264, 334),
    ] {
        fill_box(map, tx, ty, gz - 2, tx + 1, ty + 1, gz - 1, true, steel_dark);
    }

    // Cycle 57: Multi-Tier Stalingrad — 4 Raised Rubble Terraces (z=50), Sunken AT Trenches, 16 Tight Ruins & 2 Steel Skybridges!
    build_terrace_platform(map, 136, 166, 218, 230, 50, rubble, concrete, &[(218, 178, 1, 0), (176, 230, 0, 1)], &clear);
    build_terrace_platform(map, 136, 282, 218, 346, 50, rubble, concrete, &[(218, 334, 1, 0), (176, 282, 0, -1)], &clear);
    build_terrace_platform(map, 294, 166, 376, 230, 50, rubble, concrete, &[(294, 178, -1, 0), (336, 230, 0, 1)], &clear);
    build_terrace_platform(map, 294, 282, 376, 346, 50, rubble, concrete, &[(294, 334, -1, 0), (336, 282, 0, -1)], &clear);
    // Sunken anti-tank trenches flanking central boulevard (clear of terrace ramps at y=178 & y=334)
    build_sunken_corridor(map, 226, 192, 226, 236, 2, 2, ash, brick, &clear);
    build_sunken_corridor(map, 226, 276, 226, 320, 2, 2, ash, brick, &clear);
    build_sunken_corridor(map, 286, 192, 286, 236, 2, 2, ash, brick, &clear);
    build_sunken_corridor(map, 286, 276, 286, 320, 2, 2, ash, brick, &clear);
    // 16 Tight Inner-Core Ruined Brick/Concrete Shells eliminating flat white snow expanses!
    for (idx, (is_blue, tx, ty, w, d)) in [
        (true, 152, 182, 12, 10), (true, 188, 182, 12, 10), (true, 152, 222, 10, 10),
        (true, 188, 222, 10, 10), (true, 152, 290, 10, 10), (true, 188, 290, 10, 10),
        (true, 152, 330, 12, 10), (true, 188, 330, 12, 10),
        (false, 324, 182, 12, 10), (false, 360, 182, 12, 10), (false, 324, 222, 10, 10),
        (false, 360, 222, 10, 10), (false, 324, 290, 10, 10), (false, 360, 290, 10, 10),
        (false, 324, 330, 12, 10), (false, 360, 330, 12, 10),
    ].into_iter().enumerate() {
        let wc = if idx % 2 == 0 { brick } else { concrete };
        if let Some(cz) = build_tight_cqb_block(map, overwatch, is_blue, tx, ty, w, d, 2, wc, ash, &clear) {
            clear.push(cz);
        }
    }
    // 6 Compact Multi-Room Ruin Shells + 2 Elevated Factory Catwalk Skybridges between exterior walls
    for (rx, ry, wc) in [
        (206, 240, brick), (206, 272, concrete), (306, 240, concrete),
        (306, 272, brick), (240, 198, factory_gray), (272, 314, factory_gray),
    ] {
        if let Some(cz) = build_ruined_block(map, rx, ry, 16, 14, wc, rubble, &clear) {
            clear.push(cz);
        }
    }
    build_skybridge(map, 159, 182, 181, 182, 45, steel_dark, rubble);
    build_skybridge(map, 331, 330, 353, 330, 45, steel_dark, rubble);

    // Cycle 56: Eastern Front Urban Density — 2 Factory Halls, 4 Ruin Blocks, 4 Apartment Strips & 6 Corner Facades!
    for (is_blue, wx, wy) in [(true, 206, 398), (false, 296, 114)] {
        if let Some(cz) = build_warehouse(map, overwatch, is_blue, wx, wy, 28, 18, factory_gray, ash, &clear) {
            clear.push(cz);
        }
    }
    for (rx, ry, wc) in [
        (140, 218, brick), (140, 294, concrete), (372, 218, concrete), (372, 294, brick),
    ] {
        if let Some(cz) = build_ruined_block(map, rx, ry, 20, 16, wc, rubble, &clear) {
            clear.push(cz);
        }
    }
    let _ = build_rowhouse_strip(map, overwatch, true, 134, 128, true, brick, concrete, ash, factory_gray, &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, true, 134, 384, true, concrete, brick, factory_gray, ash, &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, false, 378, 128, true, brick, factory_gray, ash, concrete, &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, false, 378, 384, true, factory_gray, brick, concrete, ash, &mut clear);

    for (fx, fy, hw, hd, h, wc) in [
        (100, 146, 12, 12, 15, brick), (100, 366, 12, 12, 14, concrete),
        (412, 146, 12, 12, 15, factory_gray), (412, 366, 12, 12, 14, brick),
        (256, 102, 16, 10, 16, concrete), (256, 412, 16, 10, 15, brick),
    ] {
        if build_urban_block_facade(map, fx, fy, hw, hd, h, wc, ash, rubble, &clear) {
            clear.push((fx, fy, hw.max(hd) + 2));
        }
    }
    // Snow-covered rubble ridges breaking boulevard sightlines (with 4-block walkable gaps!)
    for (x0, y0, x1, y1) in [
        (156, 174, 210, 174), (302, 174, 356, 174), (156, 338, 210, 338), (302, 338, 356, 338),
    ] {
        build_rock_ridge(map, x0, y0, x1, y1, 2, 3, rubble, Some(snow), &clear);
    }
    // 4 extra burned streetcars/trucks along secondary roads
    for (vx, vy, var) in [(194, 148, 5), (318, 148, 5), (194, 364, 5), (318, 364, 5)] {
        if !near_any_clear(vx, vy, &clear) {
            build_vehicle_cover(map, vx, vy, var);
        }
    }

    build_team_fort(map, layout.blue_base.0, layout.blue_base.1, [52, 102, 168]);
    build_team_fort(map, layout.green_base.0, layout.green_base.1, [58, 134, 68]);
    scatter_craters_clear(map, rng, (130, 382, 100, 412), 48, &clear);
}

// ============================================================
// 8/10 — Alpine Pass (Expanded Diagonal Mountain Viaduct Gorge, 392x376m)
// ============================================================

fn build_alpine_pass(map: &mut VoxelMap, rng: &mut StdRng, layout: &MapLayout, overwatch: &mut Vec<(bool, Vec3)>) {
    let snow = [226, 232, 238];
    let rock = [108, 112, 118];
    let ice = [132, 184, 212];
    let alpine_wood = [110, 78, 50];
    let slate = [64, 70, 78];

    for y in 0..MAP_D as i32 {
        let fy = y as f32;
        for x in 0..MAP_W as i32 {
            let fx = x as f32;
            let dist_gorge = (fx - 256.0).abs();
            let peaks = (fx * 0.022).sin().abs() * 5.0 + (fy * 0.024).cos().abs() * 5.0;
            let border = (y - 68).min(444 - y).min(x - 60).min(452 - x);
            let wall_rise = if border < 18 { (18 - border) as f32 * 0.45 } else { 0.0 };
            let elev = if dist_gorge < 14.0 {
                0
            } else if dist_gorge < 20.0 {
                2
            } else {
                let bank = ((dist_gorge - 20.0) / 38.0).clamp(0.0, 1.0) * 8.0;
                (4.0 + bank + peaks * 0.55 + wall_rise).round().clamp(3.0, 19.0) as i32
            };
            let top_z = (MAP_H as i32 - 1) - elev;
            for z in top_z..MAP_H as i32 {
                let rgb = if z == MAP_H as i32 - 1 && dist_gorge < 14.0 {
                    ice
                } else if z == top_z {
                    if dist_gorge < 22.0 { rock } else { snow }
                } else {
                    rock
                };
                map.set_raw(x, y, z, true, jitter(rgb, x, y, z));
            }
        }
    }

    // 3 Grand Stone Mountain Viaduct Bridges (y=168, 256, 344)
    build_stone_arch_bridge(map, 168, 232, 280, 55);
    build_stone_arch_bridge(map, 256, 230, 282, 54);
    build_stone_arch_bridge(map, 344, 232, 280, 55);

    // 12 Enterable Alpine Timber Ski Lodges & Guard Huts
    let mut clear: Vec<(i32, i32, i32)> = vec![
        (96, 160, 24), (416, 352, 24), (256, 168, 28), (256, 256, 28), (256, 344, 28),
        (224, 168, 14), (288, 168, 14), (224, 256, 14), (288, 256, 14), (224, 344, 14), (288, 344, 14),
    ];
    for (is_blue, hx, hy) in [
        (true, 174, 160),
        (true, 174, 248),
        (true, 186, 336),
        (true, 140, 206),
        (true, 140, 304),
        (true, 208, 120),
        (false, 338, 176),
        (false, 338, 264),
        (false, 326, 352),
        (false, 372, 208),
        (false, 372, 304),
        (false, 304, 392),
    ] {
        if let Some(cz) = place_house_safe(map, overwatch, is_blue, hx, hy, 14, 12, 2, alpine_wood, slate, &clear) {
            clear.push(cz);
        }
    }

    // 8 concrete bunkers overlooking viaduct approaches (4 extra!)
    for (bx, by, fdx) in [
        (220, 198, 1), (220, 286, 1), (292, 224, -1), (292, 314, -1),
        (218, 140, 1), (218, 368, 1), (294, 142, -1), (294, 370, -1),
    ] {
        if build_field_bunker(map, bx, by, fdx, 0, &clear) {
            clear.push((bx, by, 7));
        }
    }

    // Cycle 56: 4 Alpine Garrison Compounds, 2 Mountain Supply Warehouses & 10 Snow-Capped Rock Crags!
    for (is_blue, cx, cy) in [(true, 134, 124), (true, 134, 356), (false, 378, 160), (false, 378, 392)] {
        if let Some(cz) = build_compound(map, overwatch, is_blue, cx, cy, alpine_wood, slate, rock, &clear) {
            clear.push(cz);
        }
    }
    for (is_blue, wx, wy) in [(true, 122, 256), (false, 390, 256)] {
        if let Some(cz) = build_warehouse(map, overwatch, is_blue, wx, wy, 24, 16, alpine_wood, slate, &clear) {
            clear.push(cz);
        }
    }
    for (x0, y0, x1, y1, hw, mh) in [
        (164, 124, 200, 150, 2, 5), (144, 218, 196, 218, 2, 4), (144, 294, 196, 294, 2, 4),
        (158, 388, 208, 376, 3, 5), (312, 132, 362, 132, 3, 5), (316, 218, 368, 218, 2, 4),
        (316, 294, 368, 294, 2, 4), (312, 382, 362, 366, 2, 5), (104, 196, 108, 242, 3, 5),
        (406, 270, 412, 318, 3, 5),
    ] {
        build_rock_ridge(map, x0, y0, x1, y1, hw, mh, rock, Some(snow), &clear);
    }

    // 16 snow-capped boulder clusters across ridge flanks
    for (bx, by, br) in [
        (124, 132, 3), (156, 132, 2), (196, 196, 3), (206, 226, 2), (168, 278, 3),
        (196, 296, 2), (152, 356, 3), (212, 368, 3), (300, 144, 3), (356, 144, 3),
        (314, 206, 2), (344, 222, 3), (306, 284, 3), (356, 290, 2), (356, 384, 3),
        (388, 240, 3),
    ] {
        if !near_any_clear(bx, by, &clear) {
            build_boulder_cluster(map, bx, by, br, rock, Some(snow));
        }
    }

    // Timber avalanche barriers/crates & 4 military mountain trucks
    for (cx, cy) in [
        (158, 182), (162, 224), (194, 186), (196, 268), (194, 316),
        (316, 188), (320, 242), (316, 322), (354, 232), (354, 336),
    ] {
        if !near_any_clear(cx, cy, &clear) {
            build_crate_cluster(map, cx, cy, alpine_wood, slate);
        }
    }
    for (vx, vy, var) in [(136, 168, 0), (196, 248, 1), (316, 264, 1), (376, 344, 0)] {
        if !near_any_clear(vx, vy, &clear) {
            build_vehicle_cover(map, vx, vy, var);
        }
    }

    build_team_fort(map, layout.blue_base.0, layout.blue_base.1, [52, 102, 168]);
    build_team_fort(map, layout.green_base.0, layout.green_base.1, [58, 134, 68]);

    // Cycle 57: 4 Raised Mountain Bastion Terraces (z=49), High Ridge Outposts (z=45), Snow Galleries & 12 Tight Alpine Chalets!
    build_terrace_platform(map, 184, 182, 224, 222, 49, rock, rock, &[(184, 202, -1, 0), (204, 222, 0, 1)], &clear);
    build_terrace_platform(map, 184, 290, 224, 330, 49, rock, rock, &[(184, 310, -1, 0), (204, 290, 0, -1)], &clear);
    build_terrace_platform(map, 288, 182, 328, 222, 49, rock, rock, &[(328, 202, 1, 0), (308, 222, 0, 1)], &clear);
    build_terrace_platform(map, 288, 290, 328, 330, 49, rock, rock, &[(328, 310, 1, 0), (308, 290, 0, -1)], &clear);
    build_terrace_platform(map, 128, 202, 166, 238, 45, snow, rock, &[(166, 220, 1, 0), (146, 238, 0, 1)], &clear);
    build_terrace_platform(map, 346, 274, 384, 310, 45, snow, rock, &[(346, 292, -1, 0), (366, 274, 0, -1)], &clear);
    // 2 Covered Timber Snow-Galleries along cliffside approaches (clear of terrace ramps!)
    build_colonnade_arch(map, 168, 174, 168, 208, alpine_wood, slate, &clear);
    build_colonnade_arch(map, 344, 302, 344, 336, alpine_wood, slate, &clear);
    // 12 Tight Alpine Village Chalets clustered on both banks
    for (is_blue, tx, ty, w, d) in [
        (true, 152, 178, 10, 10), (true, 152, 274, 10, 10), (true, 174, 274, 12, 10),
        (true, 198, 236, 10, 10), (true, 198, 276, 10, 10), (true, 174, 368, 12, 10),
        (false, 314, 236, 10, 10), (false, 314, 276, 10, 10), (false, 338, 238, 12, 10),
        (false, 360, 238, 10, 10), (false, 360, 334, 10, 10), (false, 338, 144, 12, 10),
    ] {
        if let Some(cz) = build_tight_cqb_block(map, overwatch, is_blue, tx, ty, w, d, 2, alpine_wood, slate, &clear) {
            clear.push(cz);
        }
    }
    // 10 Extra Inner Snow-Capped Crag Ridges slicing open white slopes into tight defiles
    for (x0, y0, x1, y1, hw, mh) in [
        (158, 148, 194, 148, 2, 4), (158, 256, 194, 256, 2, 4), (158, 324, 194, 324, 2, 4),
        (318, 188, 354, 188, 2, 4), (318, 256, 354, 256, 2, 4), (318, 364, 354, 364, 2, 4),
        (196, 140, 224, 140, 2, 4), (288, 372, 316, 372, 2, 4), (178, 396, 218, 396, 2, 5),
        (294, 116, 334, 116, 2, 5),
    ] {
        build_rock_ridge(map, x0, y0, x1, y1, hw, mh, rock, Some(snow), &clear);
    }

    // 24 Dense Snow-Pine Forest Groves + background trees
    for (gx, gy, r, cnt) in [
        (96, 104, 18, 14), (156, 98, 18, 14), (206, 98, 16, 12), (96, 222, 16, 12),
        (96, 298, 18, 14), (104, 396, 20, 14), (176, 408, 18, 14), (208, 202, 14, 10),
        (308, 102, 18, 14), (366, 104, 20, 14), (412, 124, 18, 12), (412, 208, 16, 12),
        (412, 296, 16, 12), (344, 326, 14, 10), (356, 410, 18, 14), (308, 306, 14, 10),
        (134, 174, 12, 10), (174, 218, 12, 10), (174, 304, 12, 10), (208, 360, 12, 10),
        (378, 214, 12, 10), (338, 206, 12, 10), (338, 302, 12, 10), (304, 152, 12, 10),
    ] {
        build_forest_grove(map, rng, gx, gy, r, cnt, true, true, &clear);
    }
    scatter_trees_clear(map, rng, (72, 440, 80, 432), 240, &clear, true, true);
}

// ============================================================
// 9/10 — Desert Canyon (Expanded Diagonal Red-Rock Mesas, 392x376m)
// ============================================================

fn build_desert_canyon(map: &mut VoxelMap, rng: &mut StdRng, layout: &MapLayout, overwatch: &mut Vec<(bool, Vec3)>) {
    let sand = [208, 174, 118];
    let red_rock = [166, 92, 62];
    let terracotta = [188, 122, 78];
    let adobe = [196, 166, 126];
    let adobe_roof = [148, 104, 68];

    for y in 0..MAP_D as i32 {
        let fy = y as f32;
        for x in 0..MAP_W as i32 {
            let fx = x as f32;
            let dunes = (fx * 0.018).sin() * 1.8 + (fy * 0.020).cos() * 1.8;
            let mut elev = (4.5 + dunes).round().clamp(3.0, 7.0) as i32;

            // Turquoise palm oasis water basin beside B (256, 256)
            let d_oasis = (fx - 256.0).hypot(fy - 236.0);
            let is_oasis = d_oasis < 10.0;
            if is_oasis {
                elev = 0;
            } else if d_oasis < 15.0 {
                elev = 2;
            }

            // 4 large climbable canyon mesas framing the diagonal corridor
            for (mx, my, mr, mh) in [
                (188.0, 196.0, 26.0, 11.0),
                (328.0, 320.0, 26.0, 11.0),
                (156.0, 304.0, 22.0, 9.0),
                (356.0, 208.0, 22.0, 9.0),
            ] {
                let dm = (fx - mx).hypot(fy - my);
                if dm < mr {
                    elev = mh as i32;
                } else if dm < mr + 14.0 {
                    let t = (dm - mr) / 14.0;
                    elev = (mh * (1.0 - t) + elev as f32 * t).round() as i32;
                }
            }

            let top_z = (MAP_H as i32 - 1) - elev;
            for z in top_z..MAP_H as i32 {
                let rgb = if is_oasis && z == MAP_H as i32 - 1 {
                    [118, 128, 92]
                } else if z == top_z {
                    if elev >= 9 { terracotta } else { sand }
                } else if z % 3 == 0 {
                    red_rock
                } else {
                    terracotta
                };
                map.set_raw(x, y, z, true, jitter(rgb, x, y, z));
            }
        }
    }

    // Wide 1:1 graded ramps climbing directly onto West Rim Mesa (A: 188,196) & East Mesa (C: 328,320)
    build_graded_ramp_y(map, 220, 232, 184, 192, 52, map.surface_z(188, 232).min(58), terracotta, red_rock);
    build_graded_ramp_x(map, 212, 224, 192, 200, 52, map.surface_z(224, 196).min(58), terracotta, red_rock);
    build_graded_ramp_y(map, 284, 296, 324, 332, map.surface_z(328, 284).min(58), 52, terracotta, red_rock);
    build_graded_ramp_x(map, 292, 304, 316, 324, map.surface_z(292, 320).min(58), 52, terracotta, red_rock);

    // 10 Enterable Adobe Desert Outposts & Mesa Huts
    let mut clear: Vec<(i32, i32, i32)> = vec![
        (92, 360, 24), (420, 152, 24), (188, 196, 22), (256, 256, 22), (328, 320, 22),
        (256, 236, 16),
    ];
    for (is_blue, hx, hy) in [
        (true, 152, 356),
        (true, 168, 232),
        (true, 124, 296),
        (true, 212, 356),
        (true, 224, 146),
        (false, 360, 156),
        (false, 344, 280),
        (false, 388, 216),
        (false, 300, 156),
        (false, 288, 366),
    ] {
        if let Some(cz) = place_house_safe(map, overwatch, is_blue, hx, hy, 14, 12, 2, adobe, adobe_roof, &clear) {
            clear.push(cz);
        }
    }

    // 18 red sandstone canyon boulder outcrops
    for (bx, by, br) in [
        (140, 256, 3), (184, 276, 3), (206, 306, 3), (228, 284, 2), (242, 336, 3),
        (274, 310, 3), (294, 274, 2), (314, 244, 3), (336, 216, 3), (376, 256, 3),
        (220, 206, 2), (254, 184, 3), (284, 194, 3), (156, 164, 3), (366, 348, 3),
        (118, 214, 2), (394, 298, 2), (256, 386, 3),
    ] {
        if !near_any_clear(bx, by, &clear) {
            build_boulder_cluster(map, bx, by, br, red_rock, Some(terracotta));
        }
    }
    // 10 L-shaped adobe courtyard walls
    for (wx, wy, lx, ly, orient) in [
        (164, 324, 7, 6, 0), (196, 252, 6, 6, 0), (226, 324, 7, 6, 2), (266, 286, 6, 6, 3),
        (286, 216, 7, 6, 1), (318, 266, 6, 6, 1), (348, 188, 7, 6, 1), (246, 152, 7, 5, 0),
        (264, 360, 7, 5, 2), (362, 304, 6, 6, 3),
    ] {
        if !near_any_clear(wx, wy, &clear) {
            build_ruined_wall_l(map, wx, wy, lx, ly, 3, orient, adobe, &clear);
        }
    }
    // 8 crate/barrel supply dumps & 6 desert convoy trucks
    for (cx, cy) in [
        (140, 384), (176, 308), (212, 256), (300, 256),
        (334, 202), (376, 184), (206, 174), (312, 344),
    ] {
        if !near_any_clear(cx, cy, &clear) {
            build_crate_cluster(map, cx, cy, [138, 102, 58], adobe_roof);
        }
    }
    for (vx, vy, var) in [
        (178, 346, 0), (234, 302, 1), (278, 210, 1), (338, 166, 0),
        (206, 214, 0), (308, 298, 0),
    ] {
        if !near_any_clear(vx, vy, &clear) {
            build_vehicle_cover(map, vx, vy, var);
        }
    }

    // Cycle 57: Deep Slot-Canyon Mazes, Sunken Dry Wadi, Elevated Canyon Catwalk Bridges & 14 Adobe Casbah Houses!
    build_sunken_corridor(map, 148, 328, 228, 328, 2, 2, sand, red_rock, &clear);
    build_sunken_corridor(map, 284, 184, 364, 184, 2, 2, sand, red_rock, &clear);
    build_sunken_corridor(map, 256, 278, 256, 366, 2, 2, sand, red_rock, &clear);
    build_sunken_corridor(map, 256, 142, 256, 212, 2, 2, sand, red_rock, &clear);
    // 2 Elevated Timber Canyon Catwalk Bridges overlooking valley (outside Sector B r=22!)
    build_elevated_viaduct(
        map, 196, 266, 232, 266, 2, 51, adobe_roof, red_rock, adobe,
        &[(196, 266, -1, 0), (214, 266, 0, 1)], &clear,
    );
    build_elevated_viaduct(
        map, 280, 246, 316, 246, 2, 51, adobe_roof, red_rock, adobe,
        &[(316, 246, 1, 0), (298, 246, 0, -1)], &clear,
    );
    // 14 Tight Adobe Casbah Houses packed into winding 10-14m mudbrick alleys!
    for (is_blue, tx, ty, w, d) in [
        (true, 186, 294, 12, 10), (true, 210, 294, 10, 10), (true, 234, 326, 10, 10),
        (true, 174, 342, 12, 10), (true, 208, 356, 10, 10), (true, 160, 254, 10, 10),
        (true, 206, 234, 10, 10),
        (false, 306, 218, 12, 10), (false, 330, 218, 10, 10), (false, 278, 186, 10, 10),
        (false, 338, 170, 12, 10), (false, 304, 156, 10, 10), (false, 352, 258, 10, 10),
        (false, 306, 278, 10, 10),
    ] {
        if let Some(cz) = build_tight_cqb_block(map, overwatch, is_blue, tx, ty, w, d, 2, adobe, adobe_roof, &clear) {
            clear.push(cz);
        }
    }
    // 14 Extra Red-Rock Slot-Canyon Spines slicing the flat desert floor into twisting canyons!
    for (x0, y0, x1, y1, hw, mh) in [
        (164, 272, 200, 272, 2, 6), (222, 308, 246, 308, 2, 6), (266, 204, 292, 204, 2, 6),
        (312, 240, 348, 240, 2, 6), (186, 378, 224, 378, 2, 6), (288, 134, 326, 134, 2, 6),
        (232, 162, 248, 162, 2, 6), (264, 162, 280, 162, 2, 6),
        (240, 350, 248, 350, 2, 6), (264, 350, 280, 350, 2, 6), (138, 214, 138, 252, 2, 6),
        (374, 260, 374, 298, 2, 6), (192, 158, 220, 158, 2, 5), (292, 354, 320, 354, 2, 5),
        (166, 392, 198, 392, 2, 5), (314, 120, 346, 120, 2, 5),
    ] {
        build_rock_ridge(map, x0, y0, x1, y1, hw, mh, red_rock, Some(terracotta), &clear);
    }

    // Cycle 56: 12 Red-Rock Canyon Spines carving corridors, 4 Adobe Compounds, 2 Bazaar Strips & 1 Desert Hangar!
    for (x0, y0, x1, y1, hw, mh) in [
        (126, 260, 178, 260, 3, 6), (170, 294, 224, 286, 2, 5), (206, 326, 246, 326, 2, 5),
        (266, 186, 306, 186, 2, 5), (290, 226, 344, 218, 2, 5), (334, 252, 386, 252, 3, 6),
        (148, 152, 208, 148, 3, 6), (304, 364, 364, 360, 3, 6), (222, 228, 232, 276, 2, 5),
        (280, 236, 290, 284, 2, 5), (104, 168, 110, 216, 3, 6), (402, 296, 408, 344, 3, 6),
    ] {
        build_rock_ridge(map, x0, y0, x1, y1, hw, mh, red_rock, Some(terracotta), &clear);
    }
    for (is_blue, cx, cy) in [(true, 126, 232), (true, 240, 392), (false, 386, 280), (false, 272, 120)] {
        if let Some(cz) = build_compound(map, overwatch, is_blue, cx, cy, adobe, adobe_roof, sand, &clear) {
            clear.push(cz);
        }
    }
    let _ = build_rowhouse_strip(map, overwatch, true, 196, 404, true, adobe, terracotta, adobe_roof, red_rock, &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, false, 316, 108, true, terracotta, adobe, red_rock, adobe_roof, &mut clear);
    if let Some(cz) = build_warehouse(map, overwatch, false, 380, 384, 24, 16, adobe, adobe_roof, &clear) {
        clear.push(cz);
    }
    // Expanded Palm Oasis market tents around B
    for (i, (mx, my)) in [(238, 218), (274, 218)].into_iter().enumerate() {
        let cc = if i == 0 { [186, 62, 48] } else { [46, 146, 128] };
        if !near_any_clear(mx, my, &clear) {
            build_market_stall(map, mx, my, cc, adobe_roof, [138, 102, 58]);
        }
    }

    // Expanded palm oasis ring around B & hoodoo spires in outskirts
    for (px, py) in [
        (242, 234), (270, 234), (244, 220), (268, 220), (118, 332), (392, 180),
        (232, 238), (280, 238), (250, 210), (264, 210), (186, 376), (326, 136),
        (144, 286), (368, 230), (228, 224), (284, 224), (240, 204), (272, 204),
        (216, 250), (296, 260), (168, 396), (344, 116), (112, 310), (400, 202),
    ] {
        if !near_any_clear(px, py, &clear) {
            build_palm_tree(map, px, py, rng.gen_range(6..9));
        }
    }
    for (sx, sy) in [
        (112, 144), (400, 364), (124, 212), (388, 304),
        (112, 392), (400, 120), (196, 130), (316, 384),
        (148, 120), (364, 392), (244, 104), (268, 408),
    ] {
        if !near_any_clear(sx, sy, &clear) {
            let sz = map.surface_z(sx, sy);
            fill_box(map, sx - 2, sy - 2, sz - 10, sx + 2, sy + 2, sz, true, red_rock);
            fill_box(map, sx - 3, sy - 3, sz - 12, sx + 3, sy + 3, sz - 10, true, terracotta);
        }
    }

    build_team_fort(map, layout.blue_base.0, layout.blue_base.1, [52, 102, 168]);
    build_team_fort(map, layout.green_base.0, layout.green_base.1, [58, 134, 68]);
}

// ============================================================
// 10/10 — London Tower (Expanded Historic Thames Waterfront, 384x368m)
// ============================================================

fn build_london_tower(map: &mut VoxelMap, rng: &mut StdRng, layout: &MapLayout, overwatch: &mut Vec<(bool, Vec3)>) {
    let thames_bed = [18, 40, 48];
    let portland_stone = [208, 200, 184];
    let granite_quay = [126, 130, 134];
    let granite_dark = [78, 82, 88];
    let cobble_road = [148, 146, 140];
    let tower_blue = [46, 124, 198];
    let london_red = [196, 36, 34];
    let georgian_brick = [166, 78, 58];
    let slate_roof = [52, 58, 66];
    let thames_gold = [248, 204, 62];
    let plane_green = [56, 118, 60];
    let bark_brown = [96, 68, 44];
    let gaslamp_glow = [255, 224, 110];
    let steam_white = [238, 240, 244];

    // Expanded Grand River Thames (x=234..=278, z=63!) across full 384x368m waterfront
    for y in 0..MAP_D as i32 {
        for x in 0..MAP_W as i32 {
            let dx = (x - 256).abs();
            let valley_z = if dx <= 22 {
                63
            } else if dx <= 31 {
                54 + (31 - dx).clamp(0, 9)
            } else {
                54
            };
            let dist_y = (y - 76).min(436 - y);
            let dist_x = (x - 66).min(446 - x);
            let dist_edge = dist_y.min(dist_x);
            let top_z = if dist_edge >= 0 {
                valley_z
            } else {
                valley_z.max((54 - dist_edge / 2).min(63))
            };
            for z in top_z..MAP_H as i32 {
                let rgb = if top_z >= 63 {
                    thames_bed
                } else if z == top_z {
                    if dx <= 31 && top_z > 54 {
                        granite_quay
                    } else if dx <= 44 {
                        cobble_road
                    } else {
                        granite_quay
                    }
                } else {
                    granite_dark
                };
                map.set_raw(x, y, z, true, jitter(rgb, x, y, z));
            }
        }
    }

    // Center Landmark: Iconic London Tower Bridge (x=216..=296, y=249..=263, deck z=52)
    let deck_z = 52i32;
    fill_box(map, 213, 249, 53, 215, 263, 54, true, cobble_road);
    fill_box(map, 297, 249, 53, 299, 263, 54, true, cobble_road);
    fill_box(map, 216, 249, deck_z + 1, 233, 263, 63, true, granite_dark);
    fill_box(map, 279, 249, deck_z + 1, 296, 263, 63, true, granite_dark);
    for (px0, px1) in [(242i32, 248i32), (264i32, 270i32)] {
        fill_box(map, px0, 249, deck_z + 1, px1, 263, 63, true, granite_dark);
    }
    fill_box(map, 216, 249, deck_z, 296, 263, deck_z, true, cobble_road);
    fill_box(map, 216, 252, 45, 296, 260, 51, false, [0, 0, 0]);
    for x in 216i32..=296 {
        map.set_raw(x, 249, deck_z, true, tower_blue);
        map.set_raw(x, 263, deck_z, true, tower_blue);
    }

    // Twin Victorian Gothic Bascule Towers
    for tx0 in [243i32, 265i32] {
        let tx1 = tx0 + 4;
        fill_box(map, tx0, 249, 34, tx1, 251, 51, true, portland_stone);
        fill_box(map, tx0, 261, 34, tx1, 263, 51, true, portland_stone);
        fill_box(map, tx0, 249, 43, tx1, 263, 44, true, portland_stone);
        fill_box(map, tx0, 250, 35, tx1, 262, 42, true, portland_stone);
        fill_box(map, tx0, 249, 44, tx1, 263, 44, true, granite_dark);
        fill_box(map, tx0, 249, 38, tx1, 263, 38, true, granite_dark);
        fill_box(map, tx0, 251, 34, tx1, 261, 34, true, slate_roof);
        fill_box(map, tx0 + 1, 252, 33, tx1 - 1, 260, 33, true, slate_roof);
        fill_box(map, tx0 + 1, 254, 32, tx1 - 1, 258, 32, true, slate_roof);
        let mid_x = tx0 + 2;
        map.set_raw(mid_x, 256, 31, true, thames_gold);
        map.set_raw(mid_x, 256, 30, true, thames_gold);
        for (cx, cy) in [(tx0, 249), (tx1, 249), (tx0, 263), (tx1, 263)] {
            map.set_raw(cx, cy, 33, true, thames_gold);
        }
        map.set_raw(mid_x, 249, 43, true, tower_blue);
        map.set_raw(mid_x, 263, 43, true, tower_blue);
    }

    for wy in [250i32, 261i32] {
        fill_box(map, 248, wy, 39, 264, wy + 1, 40, true, tower_blue);
        fill_box(map, 248, wy, 38, 264, wy + 1, 38, true, portland_stone);
    }
    map.set_raw(256, 250, 37, true, thames_gold);
    map.set_raw(256, 262, 37, true, thames_gold);

    // Sweeping Sky-Blue Suspension Chains (strictly 6-neighbor face-connected!)
    for side_y in [249i32, 263i32] {
        let mut prev_z = 38i32;
        for i in 0..=22i32 {
            let x = 242 - i;
            let z = 38 + (i * 13) / 22;
            for zz in prev_z.min(z)..=prev_z.max(z) {
                map.set_raw(x, side_y, zz, true, tower_blue);
            }
            prev_z = z;
            if i % 4 == 0 && z + 1 < deck_z {
                fill_box(map, x, side_y, z + 1, x, side_y, deck_z - 1, true, tower_blue);
            }
        }
        let mut prev_z = 38i32;
        for i in 0..=22i32 {
            let x = 270 + i;
            let z = 38 + (i * 13) / 22;
            for zz in prev_z.min(z)..=prev_z.max(z) {
                map.set_raw(x, side_y, zz, true, tower_blue);
            }
            prev_z = z;
            if i % 4 == 0 && z + 1 < deck_z {
                fill_box(map, x, side_y, z + 1, x, side_y, deck_z - 1, true, tower_blue);
            }
        }
    }

    // Center-South Wharf & Georgian-Brick Customs Gatehouse Islet
    fill_box(map, 250, 269, 59, 262, 281, 63, true, granite_dark);
    fill_box(map, 250, 269, 58, 262, 281, 58, true, granite_quay);
    for i in 0..6i32 {
        let sy = 264 + i;
        let sz = 53 + i;
        fill_box(map, 255, sy, sz, 257, sy, 63, true, granite_quay);
        fill_box(map, 255, sy, sz - 3, 257, sy, sz - 1, false, [0, 0, 0]);
    }
    fill_box(map, 253, 272, 54, 259, 278, 57, true, georgian_brick);
    fill_box(map, 254, 273, 54, 258, 277, 57, false, [0, 0, 0]);
    for (dx, dy) in [(256i32, 272i32), (256, 278), (253, 275), (259, 275)] {
        fill_box(map, dx, dy, 54, dx, dy, 57, false, [0, 0, 0]);
    }
    fill_box(map, 253, 272, 53, 259, 278, 53, true, portland_stone);
    fill_box(map, 254, 273, 51, 258, 277, 52, true, slate_roof);
    fill_box(map, 255, 274, 50, 257, 276, 50, true, portland_stone);
    map.set_raw(256, 275, 49, true, thames_gold);
    map.set_raw(256, 275, 48, true, thames_gold);

    // Moored Victorian Thames Steam Tugboat
    fill_box(map, 240, 275, 60, 243, 281, 63, true, granite_dark);
    fill_box(map, 241, 274, 59, 242, 274, 61, true, granite_dark);
    fill_box(map, 241, 282, 59, 242, 282, 61, true, granite_dark);
    fill_box(map, 241, 276, 58, 242, 279, 59, true, portland_stone);
    fill_box(map, 241, 277, 55, 242, 277, 57, true, london_red);
    fill_box(map, 241, 277, 54, 242, 277, 54, true, slate_roof);
    map.set_raw(241, 277, 53, true, steam_white);

    // Wide-Spread Flank Bridges at y=156 & y=356 (flush with quay z=54!)
    fill_box(map, 224, 153, 54, 288, 159, 54, true, granite_quay);
    for x in 224i32..=288 {
        map.set_raw(x, 153, 54, true, tower_blue);
        map.set_raw(x, 159, 54, true, tower_blue);
    }
    for px in [238i32, 255, 272] {
        fill_box(map, px, 153, 55, px + 2, 159, 63, true, granite_dark);
    }
    fill_box(map, 224, 353, 54, 288, 359, 54, true, portland_stone);
    for px in [238i32, 255, 272] {
        fill_box(map, px, 353, 55, px + 2, 359, 63, true, granite_dark);
    }

    // 14 Enterable Georgian Red-Brick Townhouses & Dock Warehouses
    let mut clear: Vec<(i32, i32, i32)> = vec![
        (92, 256, 24), (420, 256, 24), (228, 156, 20), (256, 256, 24), (284, 356, 20),
    ];
    for (cx, cy, is_blue) in [
        (178i32, 206i32, true),
        (178i32, 306i32, true),
        (140i32, 206i32, true),
        (140i32, 306i32, true),
        (178i32, 128i32, true),
        (178i32, 384i32, true),
        (118i32, 184i32, true),
        (334i32, 206i32, false),
        (334i32, 306i32, false),
        (372i32, 306i32, false),
        (372i32, 206i32, false),
        (334i32, 128i32, false),
        (334i32, 384i32, false),
        (394i32, 328i32, false),
    ] {
        let wall = if (cx + cy) % 4 == 0 { portland_stone } else { georgian_brick };
        if let Some(cz) = place_house_safe(map, overwatch, is_blue, cx, cy, 14, 12, 2, wall, slate_roof, &clear) {
            clear.push(cz);
        }
    }

    // Iconic Red Double-Decker London Buses framing embankment sightlines (10 buses, clear of x=196/316 viaducts!)
    for (bx, by, var) in [
        (164, 244, 3), (214, 268, 3), (298, 244, 3), (348, 268, 3),
        (214, 172, 4), (298, 334, 4), (144, 268, 3), (368, 244, 3),
        (214, 334, 4), (298, 172, 4),
    ] {
        if !near_any_clear(bx, by, &clear) {
            build_vehicle_cover(map, bx, by, var);
            clear.push((bx, by, 6));
        }
    }

    // Cycle 57: Multi-Tier Georgian Waterfront — Raised Upper High Streets (z=50), 2 Brick Railway Viaducts (deck_z=48) & 16 Tight Townhouses!
    // Protect Tower Bridge, flank bridges, Thames, bases & sectors!
    clear.push((256, 256, 26));
    clear.push((228, 156, 18));
    clear.push((284, 356, 18));
    build_terrace_platform(map, 118, 174, 184, 234, 50, cobble_road, granite_dark, &[(184, 186, 1, 0), (150, 234, 0, 1)], &clear);
    build_terrace_platform(map, 118, 278, 184, 338, 50, cobble_road, granite_dark, &[(184, 326, 1, 0), (150, 278, 0, -1)], &clear);
    build_terrace_platform(map, 328, 174, 394, 234, 50, cobble_road, granite_dark, &[(328, 186, -1, 0), (362, 234, 0, 1)], &clear);
    build_terrace_platform(map, 328, 278, 394, 338, 50, cobble_road, granite_dark, &[(328, 326, -1, 0), (362, 278, 0, -1)], &clear);
    // 2 Elevated Victorian Brick Railway Viaducts (N-S along x=196 & x=316, clear of Tower Bridge approaches!)
    build_elevated_viaduct(
        map, 196, 118, 196, 240, 2, 48, cobble_road, georgian_brick, portland_stone,
        &[(196, 174, -1, 0), (196, 232, -1, 0)], &clear,
    );
    build_elevated_viaduct(
        map, 196, 274, 196, 396, 2, 48, cobble_road, georgian_brick, portland_stone,
        &[(196, 282, -1, 0), (196, 344, -1, 0)], &clear,
    );
    build_elevated_viaduct(
        map, 316, 118, 316, 240, 2, 48, cobble_road, georgian_brick, portland_stone,
        &[(316, 174, 1, 0), (316, 232, 1, 0)], &clear,
    );
    build_elevated_viaduct(
        map, 316, 274, 316, 396, 2, 48, cobble_road, georgian_brick, portland_stone,
        &[(316, 282, 1, 0), (316, 344, 1, 0)], &clear,
    );
    // 16 Tight Georgian Brick / Portland Stone Townhouses filling bare concrete embankments!
    for (is_blue, tx, ty, w, d) in [
        (true, 158, 182, 12, 10), (true, 158, 224, 10, 10), (true, 126, 224, 10, 10),
        (true, 126, 288, 10, 10), (true, 158, 288, 10, 10), (true, 158, 330, 12, 10),
        (true, 176, 152, 10, 10), (true, 176, 360, 10, 10),
        (false, 354, 182, 12, 10), (false, 354, 224, 10, 10), (false, 386, 224, 10, 10),
        (false, 386, 288, 10, 10), (false, 354, 288, 10, 10), (false, 354, 330, 12, 10),
        (false, 336, 152, 10, 10), (false, 336, 360, 10, 10),
    ] {
        let wc = if (tx + ty) % 3 == 0 { portland_stone } else { georgian_brick };
        if let Some(cz) = build_tight_cqb_block(map, overwatch, is_blue, tx, ty, w, d, 2, wc, slate_roof, &clear) {
            clear.push(cz);
        }
    }
    // 6 Inner Dockside Block Facades carving tight 10-14m Victorian streets
    for (fx, fy, hw, hd, h, wc, tc, ac) in [
        (216, 198, 7, 8, 13, georgian_brick, portland_stone, london_red),
        (216, 314, 7, 8, 13, portland_stone, slate_roof, tower_blue),
        (296, 198, 7, 8, 13, portland_stone, granite_dark, tower_blue),
        (296, 314, 7, 8, 13, georgian_brick, portland_stone, london_red),
        (140, 256, 8, 7, 13, georgian_brick, portland_stone, london_red),
        (372, 256, 8, 7, 13, portland_stone, granite_dark, tower_blue),
    ] {
        if build_urban_block_facade(map, fx, fy, hw, hd, h, wc, tc, ac, &clear) {
            clear.push((fx, fy, hw.max(hd) + 2));
        }
    }

    // Cycle 56: Victorian Docklands — 4 Terrace Rowhouse Strips, 2 Brick Warehouses, 4 Compounds, 8 Block Facades & Colonnades!
    let _ = build_rowhouse_strip(map, overwatch, true, 134, 152, true, georgian_brick, portland_stone, slate_roof, granite_dark, &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, true, 134, 360, true, portland_stone, georgian_brick, granite_dark, slate_roof, &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, false, 378, 152, true, georgian_brick, portland_stone, slate_roof, granite_dark, &mut clear);
    let _ = build_rowhouse_strip(map, overwatch, false, 378, 360, true, portland_stone, georgian_brick, granite_dark, slate_roof, &mut clear);

    for (is_blue, wx, wy) in [(true, 188, 104), (false, 324, 408)] {
        if let Some(cz) = build_warehouse(map, overwatch, is_blue, wx, wy, 26, 16, georgian_brick, slate_roof, &clear) {
            clear.push(cz);
        }
    }
    for (is_blue, cx, cy) in [(true, 106, 306), (false, 406, 206)] {
        if let Some(cz) = build_compound(map, overwatch, is_blue, cx, cy, georgian_brick, slate_roof, cobble_road, &clear) {
            clear.push(cz);
        }
    }
    for (fx, fy, hw, hd, h, wc, tc, ac) in [
        (100, 118, 13, 12, 15, georgian_brick, portland_stone, london_red),
        (100, 394, 13, 12, 14, portland_stone, slate_roof, tower_blue),
        (412, 118, 13, 12, 15, portland_stone, slate_roof, london_red),
        (412, 394, 13, 12, 14, georgian_brick, portland_stone, tower_blue),
        (176, 412, 14, 10, 14, georgian_brick, portland_stone, london_red),
        (336, 100, 14, 10, 14, portland_stone, granite_dark, tower_blue),
        (206, 198, 10, 9, 13, georgian_brick, portland_stone, london_red),
        (306, 314, 10, 9, 13, portland_stone, granite_dark, tower_blue),
    ] {
        if build_urban_block_facade(map, fx, fy, hw, hd, h, wc, tc, ac, &clear) {
            clear.push((fx, fy, hw.max(hd) + 2));
        }
    }
    // Brick dockside colonnade arcades lining quay walks
    build_colonnade_arch(map, 160, 228, 206, 228, georgian_brick, portland_stone, &clear);
    build_colonnade_arch(map, 306, 284, 352, 284, georgian_brick, portland_stone, &clear);
    // 2 Riverfront plane-tree parks
    build_forest_grove(map, rng, 158, 286, 12, 10, false, false, &clear);
    build_forest_grove(map, rng, 354, 226, 12, 10, false, false, &clear);

    // Dock cargo crates, 10 L-shaped Georgian brick walls & sandbag checkpoints
    for (cx, cy) in [
        (132, 240), (132, 272), (212, 224), (212, 288), (300, 224), (300, 288),
        (380, 240), (380, 272), (206, 134), (306, 378),
    ] {
        if !near_any_clear(cx, cy, &clear) {
            build_crate_cluster(map, cx, cy, [132, 94, 58], granite_quay);
        }
    }
    for (wx, wy, lx, ly, orient) in [
        (158, 226, 7, 6, 0), (158, 286, 7, 6, 2), (206, 196, 6, 6, 0), (206, 316, 6, 6, 2),
        (306, 196, 6, 6, 1), (306, 316, 6, 6, 3), (354, 226, 7, 6, 1), (354, 286, 7, 6, 3),
        (154, 156, 6, 6, 0), (358, 356, 6, 6, 3),
    ] {
        if !near_any_clear(wx, wy, &clear) {
            build_ruined_wall_l(map, wx, wy, lx, ly, 3, orient, georgian_brick, &clear);
        }
    }
    let sb = [156, 140, 100];
    build_sandbag_line(map, 222, 180, 222, 198, sb, &clear);
    build_sandbag_line(map, 222, 314, 222, 332, sb, &clear);
    build_sandbag_line(map, 290, 180, 290, 198, sb, &clear);
    build_sandbag_line(map, 290, 314, 290, 332, sb, &clear);

    build_team_fort(map, layout.blue_base.0, layout.blue_base.1, [52, 102, 168]);
    build_team_fort(map, layout.green_base.0, layout.green_base.1, [58, 134, 68]);

    // Alternating Plane Trees, Victorian Gaslamps & Red Telephone Boxes
    for (ix, tx) in [124i32, 160, 198, 314, 352, 388].into_iter().enumerate() {
        for (iy, ty) in [116i32, 182, 240, 272, 328, 396].into_iter().enumerate() {
            if (ty - 256).abs() < 16 || (ty - 156).abs() < 12 || (ty - 356).abs() < 12 {
                continue;
            }
            if near_any_clear(tx, ty, &clear) {
                continue;
            }
            let gz = map.surface_z(tx, ty);
            if gz >= WATER_LEVEL_Z - 2 {
                continue;
            }
            match (ix + iy) % 3 {
                0 => {
                    fill_box(map, tx, ty, gz - 3, tx, ty, gz - 1, true, bark_brown);
                    fill_box(map, tx - 2, ty - 2, gz - 4, tx + 2, ty + 2, gz - 4, true, plane_green);
                    fill_box(map, tx - 1, ty - 1, gz - 5, tx + 1, ty + 1, gz - 5, true, plane_green);
                }
                1 => {
                    fill_box(map, tx, ty, gz - 3, tx, ty, gz - 1, true, granite_dark);
                    map.set_raw(tx, ty, gz - 4, true, gaslamp_glow);
                    map.set_raw(tx, ty, gz - 5, true, slate_roof);
                }
                _ => {
                    fill_box(map, tx, ty, gz - 3, tx, ty, gz - 1, true, london_red);
                    map.set_raw(tx, ty, gz - 4, true, thames_gold);
                }
            }
        }
    }
}
