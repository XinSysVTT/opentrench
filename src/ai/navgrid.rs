//! 64-bit multilayer column-bitmask NavGrid for 512x512x64 destructible voxel worlds.
//! Exploits exact 64-voxel map height so every (x, y) column packs into a single u64,
//! supporting bridges + under-bridge riverbeds, 2-story houses, tunnels, and crouch passages.

use glam::Vec3;
use crate::vxl::{VoxelMap, CHUNKS_X, CHUNKS_Z, MAP_D, MAP_H, MAP_W};

pub const COL_COUNT: usize = MAP_W * MAP_D;
pub const CHUNK_COUNT: usize = CHUNKS_X * CHUNKS_Z;
pub const DANGER_DIM: usize = 128; // 4x4 coarse cells across 512x512

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct NavNode(pub u32);

impl NavNode {
    #[inline(always)]
    pub fn new(x: u32, y: u32, z: u32) -> Self {
        Self((x & 511) | ((y & 511) << 9) | ((z & 63) << 18))
    }

    #[inline(always)]
    pub fn x(self) -> u32 {
        self.0 & 511
    }

    #[inline(always)]
    pub fn y(self) -> u32 {
        (self.0 >> 9) & 511
    }

    #[inline(always)]
    pub fn z(self) -> u32 {
        (self.0 >> 18) & 63
    }

    #[inline(always)]
    pub fn col_idx(self) -> usize {
        (self.x() as usize) | ((self.y() as usize) << 9)
    }

    #[inline(always)]
    pub fn chunk_idx(self) -> usize {
        ((self.x() as usize) >> 4) | (((self.y() as usize) >> 4) << 5)
    }

    #[inline(always)]
    pub fn feet(self) -> Vec3 {
        Vec3::new(self.x() as f32 + 0.5, (MAP_H as u32 - self.z()) as f32, self.y() as f32 + 0.5)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BridgeStatus {
    pub y: i32,
    pub intact: bool,
    pub broken_x_west: Option<i32>,
    pub broken_x_east: Option<i32>,
    pub deck_z: i32,
}

#[inline(always)]
fn standing_mask(s: u64) -> u64 {
    // Support voxel z is standable iff z is solid AND z-1, z-2, z-3 are all empty!
    s & !((s << 1) | (s << 2) | (s << 3)) & !0b111u64
}

#[inline(always)]
fn crouching_mask(s: u64) -> u64 {
    // Support voxel z is crouchable iff z is solid AND z-1, z-2 are empty!
    s & !((s << 1) | (s << 2)) & !0b11u64
}

#[derive(Clone, Debug)]
struct BridgeSpan {
    x0: i32,
    x1: i32,
    fallback_z: i32,
    col_z: [i32; 64],
}

pub struct NavGrid {
    pub solid: Box<[u64]>,
    pub stand: Box<[u64]>,
    pub crouch: Box<[u64]>,
    pub chunk_rev: Box<[u32]>,
    pub danger: Box<[u16]>,
    pub bridges: Vec<BridgeStatus>,
    bridge_ys: Vec<i32>,
    bridge_spans: Vec<BridgeSpan>,
}

impl NavGrid {
    pub fn build(map: &VoxelMap, bridge_ys: &[i32]) -> Self {
        let mut solid = vec![0u64; COL_COUNT].into_boxed_slice();
        // Sequential Z-major build keeps memory writes cache-friendly in native & WASM
        for z in 0..MAP_H {
            let bit = 1u64 << z;
            let base = z * COL_COUNT;
            for col in 0..COL_COUNT {
                if map.is_solid_fast(base + col) {
                    solid[col] |= bit;
                }
            }
        }
        let mut stand = vec![0u64; COL_COUNT].into_boxed_slice();
        let mut crouch = vec![0u64; COL_COUNT].into_boxed_slice();
        for col in 0..COL_COUNT {
            let s = solid[col];
            stand[col] = standing_mask(s);
            crouch[col] = crouching_mask(s);
        }

        let mut grid = Self {
            solid,
            stand,
            crouch,
            chunk_rev: vec![1u32; CHUNK_COUNT].into_boxed_slice(),
            danger: vec![0u16; DANGER_DIM * DANGER_DIM].into_boxed_slice(),
            bridges: Vec::new(),
            bridge_ys: bridge_ys.to_vec(),
            bridge_spans: Vec::new(),
        };
        grid.init_bridge_spans();
        grid.refresh_bridges();
        grid
    }

    fn init_bridge_spans(&mut self) {
        self.bridge_spans.clear();
        let deck_band = 0b11111111u64 << 52;
        let water_bit = 1u64 << 61;
        for &by in &self.bridge_ys {
            let (mut x0, mut x1, default_z) = if by == 256 { (234, 278, 57) } else { (236, 276, 58) };
            let is_span_col = |x: i32| -> bool {
                let s = self.solid[x as usize | ((by as usize) << 9)];
                if (s & water_bit) == 0 {
                    return true;
                }
                let st = self.stand[x as usize | ((by as usize) << 9)] & deck_band;
                if st != 0 {
                    let dz = 63 - st.leading_zeros() as i32;
                    // Elevated bridge deck separated by air underneath (e.g. SubmarinePen gantry x=231 over sloped quay z=60)
                    if dz + 1 < 63 && (s & (1u64 << (dz + 1))) == 0 {
                        return true;
                    }
                }
                let has_side_water = [-8i32, 8].iter().any(|&dy| {
                    let sy = (by + dy).clamp(0, MAP_D as i32 - 1) as usize;
                    (self.solid[x as usize | (sy << 9)] & water_bit) == 0
                });
                has_side_water && (self.crouch[x as usize | ((by as usize) << 9)] & deck_band) != 0
            };
            while x0 > 212 && (x1 - x0 + 1) < 64 && is_span_col(x0 - 1) {
                x0 -= 1;
            }
            while x1 < 300 && (x1 - x0 + 1) < 64 && is_span_col(x1 + 1) {
                x1 += 1;
            }
            let len = (x1 - x0 + 1) as usize;
            debug_assert!(len <= 64);
            let mut fallback_z = default_z;
            for x in [238i32, 240, 256, 272, 274] {
                if x < x0 || x > x1 { continue; }
                let st = self.stand[x as usize | ((by as usize) << 9)] & deck_band;
                if st != 0 {
                    fallback_z = 63 - st.leading_zeros() as i32;
                    break;
                }
            }
            let mut col_z = [fallback_z; 64];
            for i in 0..len {
                let x = (x0 + i as i32) as usize;
                let mut found = false;
                for dy in [0, -1, 1] {
                    let y = (by + dy).clamp(0, MAP_D as i32 - 1) as usize;
                    let st = self.stand[x | (y << 9)] & deck_band;
                    if st != 0 {
                        col_z[i] = 63 - st.leading_zeros() as i32;
                        found = true;
                        break;
                    }
                }
                if !found {
                    let s = self.solid[x | ((by as usize) << 9)] & deck_band;
                    if s != 0 {
                        col_z[i] = s.trailing_zeros() as i32;
                    }
                }
            }
            self.bridge_spans.push(BridgeSpan { x0, x1, fallback_z, col_z });
        }
    }

    /// Incrementally updates only unique columns mutated since last tick (independent of renderer dirty flags).
    pub fn sync(&mut self, map: &mut VoxelMap) {
        let mut dirty = map.drain_nav_dirty_cols();
        if dirty.is_empty() {
            return;
        }
        dirty.sort_unstable();
        dirty.dedup();
        let mut touched_bridge = false;
        for packed in dirty {
            let x = (packed & 511) as usize;
            let y = ((packed >> 9) & 511) as usize;
            let col = x | (y << 9);
            let mut s = 0u64;
            for z in 0..MAP_H {
                if map.is_solid_fast(col + z * COL_COUNT) {
                    s |= 1u64 << z;
                }
            }
            self.solid[col] = s;
            self.stand[col] = standing_mask(s);
            self.crouch[col] = crouching_mask(s);
            let ci = (x >> 4) | ((y >> 4) << 5);
            self.chunk_rev[ci] = self.chunk_rev[ci].wrapping_add(1);
            if !touched_bridge && (224..=288).contains(&x) {
                if self.bridge_ys.iter().any(|&by| (y as i32 - by).abs() <= 5) {
                    touched_bridge = true;
                }
            }
        }
        if touched_bridge {
            self.refresh_bridges();
        }
    }

    pub fn refresh_bridges(&mut self) {
        self.bridges.clear();
        // walk_band permits stepping onto 1-block sandbags (z=50..=59) while staying above water.
        let walk_band = 0b11_1111_1111u64 << 50;
        for (idx, &by) in self.bridge_ys.iter().enumerate() {
            let span = &self.bridge_spans[idx];
            let (x0, x1) = (span.x0, span.x1);
            let len = (x1 - x0 + 1) as usize;
            debug_assert!(len <= 64);
            let mut walk = [[0u64; 3]; 64];
            for i in 0..len {
                let x = (x0 + i as i32) as usize;
                for l in 0..3 {
                    let y = (by + l as i32 - 1).clamp(0, MAP_D as i32 - 1) as usize;
                    walk[i][l] = self.crouch[x | (y << 9)] & walk_band;
                }
            }
            // Zero-alloc per-lane bidirectional |dz| <= 1 reachability pass (prevents jumping dy=-1 -> dy=+1 in one X step!)
            let relax_lanes = |r: &mut [u64; 3], w: &[u64; 3]| {
                for _ in 0..2 {
                    let r0 = r[0];
                    let r1 = r[1];
                    let r2 = r[2];
                    r[0] |= (r1 | (r1 << 1) | (r1 >> 1)) & w[0];
                    r[1] |= ((r0 | r2) | ((r0 | r2) << 1) | ((r0 | r2) >> 1)) & w[1];
                    r[2] |= (r1 | (r1 << 1) | (r1 >> 1)) & w[2];
                }
            };
            let mut west_reach = [[0u64; 3]; 64];
            west_reach[0] = walk[0];
            relax_lanes(&mut west_reach[0], &walk[0]);
            for i in 1..len {
                for l in 0..3 {
                    let prev = west_reach[i - 1][l];
                    west_reach[i][l] = (prev | (prev << 1) | (prev >> 1)) & walk[i][l];
                }
                relax_lanes(&mut west_reach[i], &walk[i]);
            }
            let any_mask = |row: &[u64; 3]| row[0] | row[1] | row[2];
            let intact = any_mask(&west_reach[len - 1]) != 0;
            let (broken_x_west, broken_x_east) = if intact {
                (None, None)
            } else {
                let w_last = (0..len).rposition(|i| any_mask(&west_reach[i]) != 0);
                let bw = w_last.map_or(x0, |i| (x0 + i as i32 + 1).min(x1));
                let mut east_reach = [[0u64; 3]; 64];
                east_reach[len - 1] = walk[len - 1];
                relax_lanes(&mut east_reach[len - 1], &walk[len - 1]);
                for i in (0..len - 1).rev() {
                    for l in 0..3 {
                        let next = east_reach[i + 1][l];
                        east_reach[i][l] = (next | (next << 1) | (next >> 1)) & walk[i][l];
                    }
                    relax_lanes(&mut east_reach[i], &walk[i]);
                }
                let e_first = (0..len).position(|i| any_mask(&east_reach[i]) != 0);
                let be = e_first.map_or(x1, |i| (x0 + i as i32 - 1).max(x0));
                (Some(bw.min(be)), Some(bw.max(be)))
            };
            // Look up exact undamaged original deck Z at the breach column (handles curved arches, dams & barricades!)
            let deck_z = if let Some(gw) = broken_x_west {
                span.col_z[(gw - x0).clamp(0, len as i32 - 1) as usize]
            } else if let Some(ge) = broken_x_east {
                span.col_z[(ge - x0).clamp(0, len as i32 - 1) as usize]
            } else {
                span.col_z[(len / 2).min(len - 1)].min(span.fallback_z)
            };
            self.bridges.push(BridgeStatus {
                y: by,
                intact,
                broken_x_west,
                broken_x_east,
                deck_z,
            });
        }
    }

    #[inline(always)]
    pub fn is_standable(&self, n: NavNode) -> bool {
        (self.stand[n.col_idx()] & (1u64 << n.z())) != 0
    }

    #[inline(always)]
    pub fn is_crouchable(&self, n: NavNode) -> bool {
        (self.crouch[n.col_idx()] & (1u64 << n.z())) != 0
    }

    #[inline(always)]
    pub fn is_water(&self, n: NavNode) -> bool {
        // Exact match with physics.rs: feet at z=63 (world_y=1.0) are submerged in water
        n.z() >= 63
    }

    /// Resolves the walkable layer closest to the entity's actual feet Y (never snaps indoor bots to roofs!).
    pub fn resolve_node(&self, feet: Vec3) -> Option<NavNode> {
        let bx = (feet.x.floor() as i32).clamp(2, MAP_W as i32 - 3);
        let by = (feet.z.floor() as i32).clamp(2, MAP_D as i32 - 3);
        let target_z = (MAP_H as f32 - feet.y).round().clamp(3.0, 63.0) as i32;

        let mut best: Option<(i32, NavNode)> = None;
        for (ox, oy) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
            let x = (bx + ox).clamp(2, MAP_W as i32 - 3) as usize;
            let y = (by + oy).clamp(2, MAP_D as i32 - 3) as usize;
            let col = x | (y << 9);
            let mut mask = self.crouch[col];
            let stand_m = self.stand[col];
            while mask != 0 {
                let z = mask.trailing_zeros() as i32;
                mask &= mask - 1;
                let dz = (z - target_z).abs();
                let stand_bonus = if (stand_m & (1u64 << z)) != 0 { 0 } else { 2 };
                let score = dz * 10 + (ox.abs() + oy.abs()) * 3 + stand_bonus;
                match best {
                    None => best = Some((score, NavNode::new(x as u32, y as u32, z as u32))),
                    Some((bs, _)) if score < bs => {
                        best = Some((score, NavNode::new(x as u32, y as u32, z as u32)));
                    }
                    _ => {}
                }
            }
            if ox == 0 && oy == 0 {
                if let Some((bs, _)) = best {
                    if bs <= 10 {
                        return best.map(|(_, n)| n);
                    }
                }
            }
        }
        best.map(|(_, n)| n)
    }

    #[inline]
    pub fn danger_at(&self, x: usize, y: usize) -> u16 {
        let dx = (x >> 2).min(DANGER_DIM - 1);
        let dy = (y >> 2).min(DANGER_DIM - 1);
        self.danger[dx + dy * DANGER_DIM]
    }

    pub fn record_death(&mut self, pos: Vec3) {
        let dx = ((pos.x.max(0.0) as usize) >> 2).min(DANGER_DIM - 1);
        let dy = ((pos.z.max(0.0) as usize) >> 2).min(DANGER_DIM - 1);
        let idx = dx + dy * DANGER_DIM;
        self.danger[idx] = self.danger[idx].saturating_add(45).min(240);
    }

    pub fn decay_danger(&mut self) {
        for v in self.danger.iter_mut() {
            *v = v.saturating_sub(6);
        }
    }

    /// Finds a nearby walkable dry voxel node shielded from `threat_pos` by solid terrain/cover.
    pub fn find_nearby_cover(&self, from: NavNode, threat_pos: Vec3, map: &VoxelMap) -> Option<NavNode> {
        let fx = from.x() as i32;
        let fy = from.y() as i32;
        let fz = from.z() as i32;
        let mut best: Option<(i32, NavNode)> = None;

        for oy in -6..=6i32 {
            for ox in -6..=6i32 {
                let d2 = ox * ox + oy * oy;
                if d2 < 2 || d2 > 36 {
                    continue;
                }
                let nx = (fx + ox).clamp(2, MAP_W as i32 - 3);
                let ny = (fy + oy).clamp(2, MAP_D as i32 - 3);
                let col = (nx as usize) | ((ny as usize) << 9);
                let mask = self.crouch[col];
                // Prefer support within ±2 vertical blocks of current elevation
                for dz in [-1, 0, 1, 2, -2] {
                    let nz = fz + dz;
                    if !(3..=62).contains(&nz) {
                        continue;
                    }
                    if (mask & (1u64 << nz)) == 0 {
                        continue;
                    }
                    let node = NavNode::new(nx as u32, ny as u32, nz as u32);
                    let eye = node.feet() + Vec3::Y * 1.45;
                    let to_t = threat_pos - eye;
                    let dist = to_t.length();
                    if dist < 2.0 {
                        continue;
                    }
                    if map.raycast(eye, to_t / dist, dist - 0.5).is_some() {
                        let score = d2 + dz.abs() * 4;
                        match best {
                            None => best = Some((score, node)),
                            Some((bs, _)) if score < bs => best = Some((score, node)),
                            _ => {}
                        }
                        break;
                    }
                }
            }
        }
        best.map(|(_, n)| n)
    }
}
