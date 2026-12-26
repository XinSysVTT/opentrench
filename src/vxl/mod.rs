pub mod collapse;
pub mod mapgen;
pub mod mesher;
pub mod vxl_io;

use glam::{IVec3, Vec3};

/// Classic Ace of Spades 0.75 / Voxlap map dimensions.
/// AoS coords: x in 0..512 (east), y in 0..512 (south), z in 0..64 (down; z=0 sky, z=63 water/bedrock).
/// Render coords (Y-up): world_x = x, world_y = 63 - z, world_z = y.
pub const MAP_W: usize = 512;
pub const MAP_D: usize = 512;
pub const MAP_H: usize = 64;
pub const CHUNK_SIZE: usize = 16;
pub const CHUNKS_X: usize = MAP_W / CHUNK_SIZE; // 32
pub const CHUNKS_Z: usize = MAP_D / CHUNK_SIZE; // 32
pub const WATER_LEVEL_Z: i32 = 62;

pub struct VoxelHit {
    pub voxel: IVec3,      // AoS (x, y, z)
    pub prev_voxel: IVec3, // Adjacent empty voxel on hit face
    pub normal: Vec3,      // Render-space normal
    pub dist: f32,
}

pub struct VoxelMap {
    /// Flattened [x + y * MAP_W + z * MAP_W * MAP_D]
    solid: Vec<u8>,
    /// RGB color per voxel, same indexing
    color: Vec<[u8; 3]>,
    /// Progressive damage (0..3) so rifle shots darken and break on 3rd hit
    damage: Vec<u8>,
    /// Dirty flags per 16x16 chunk [cx + cy * CHUNKS_X]
    pub dirty_chunks: Vec<bool>,
    /// 512x512 RGBA minimap cache updated incrementally per dirty chunk
    pub minimap_rgba: Vec<u8>,
    pub minimap_dirty: bool,
    /// Map-specific water color used in minimap pixels
    pub water_minimap_rgb: [u8; 3],
    /// Independent dirty column queue for 64-bit multilayer NavGrid: packed x | (y << 9)
    pub nav_dirty_cols: Vec<u32>,
}

impl VoxelMap {
    pub fn new() -> Self {
        let count = MAP_W * MAP_D * MAP_H;
        Self {
            solid: vec![0u8; count],
            color: vec![[112, 92, 68]; count],
            damage: vec![0u8; count],
            dirty_chunks: vec![true; CHUNKS_X * CHUNKS_Z],
            minimap_rgba: vec![0u8; MAP_W * MAP_D * 4],
            minimap_dirty: true,
            water_minimap_rgb: [48, 106, 168],
            nav_dirty_cols: Vec::new(),
        }
    }

    #[inline]
    pub fn drain_nav_dirty_cols(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.nav_dirty_cols)
    }

    #[inline(always)]
    pub fn idx(x: usize, y: usize, z: usize) -> usize {
        x + y * MAP_W + z * (MAP_W * MAP_D)
    }

    #[inline(always)]
    pub fn in_bounds(x: i32, y: i32, z: i32) -> bool {
        x >= 0 && x < MAP_W as i32 && y >= 0 && y < MAP_D as i32 && z >= 0 && z < MAP_H as i32
    }

    #[inline(always)]
    pub fn is_solid(&self, x: i32, y: i32, z: i32) -> bool {
        if x < 0 || x >= MAP_W as i32 || y < 0 || y >= MAP_D as i32 || z < 0 {
            return false;
        }
        if z >= MAP_H as i32 {
            return true; // Solid floor below bedrock
        }
        self.solid[Self::idx(x as usize, y as usize, z as usize)] != 0
    }

    #[inline(always)]
    pub fn get_color(&self, x: i32, y: i32, z: i32) -> [u8; 3] {
        if !Self::in_bounds(x, y, z) {
            return [100, 100, 100];
        }
        let i = Self::idx(x as usize, y as usize, z as usize);
        let c = self.color[i];
        let dmg = self.damage[i];
        if dmg == 0 {
            c
        } else {
            let f = 1.0 - (dmg as f32) * 0.22;
            [
                (c[0] as f32 * f) as u8,
                (c[1] as f32 * f) as u8,
                (c[2] as f32 * f) as u8,
            ]
        }
    }

    #[inline(always)]
    pub fn set_raw(&mut self, x: i32, y: i32, z: i32, is_solid: bool, rgb: [u8; 3]) {
        if !Self::in_bounds(x, y, z) {
            return;
        }
        let i = Self::idx(x as usize, y as usize, z as usize);
        self.solid[i] = if is_solid { 1 } else { 0 };
        if is_solid {
            self.color[i] = rgb;
            self.damage[i] = 0;
        } else {
            self.damage[i] = 0;
        }
    }

    pub fn mark_dirty_with_neighbors(&mut self, x: i32, y: i32) {
        if x < 0 || x >= MAP_W as i32 || y < 0 || y >= MAP_D as i32 {
            return;
        }
        let cx = (x as usize) / CHUNK_SIZE;
        let cy = (y as usize) / CHUNK_SIZE;
        self.dirty_chunks[cx + cy * CHUNKS_X] = true;
        if (x as usize) % CHUNK_SIZE == 0 && cx > 0 {
            self.dirty_chunks[(cx - 1) + cy * CHUNKS_X] = true;
        }
        if (x as usize) % CHUNK_SIZE == CHUNK_SIZE - 1 && cx + 1 < CHUNKS_X {
            self.dirty_chunks[(cx + 1) + cy * CHUNKS_X] = true;
        }
        if (y as usize) % CHUNK_SIZE == 0 && cy > 0 {
            self.dirty_chunks[cx + (cy - 1) * CHUNKS_X] = true;
        }
        if (y as usize) % CHUNK_SIZE == CHUNK_SIZE - 1 && cy + 1 < CHUNKS_Z {
            self.dirty_chunks[cx + (cy + 1) * CHUNKS_X] = true;
        }
        self.minimap_dirty = true;
    }

    pub fn mark_all_dirty(&mut self) {
        self.dirty_chunks.fill(true);
        self.minimap_dirty = true;
    }

    pub fn set_block(&mut self, x: i32, y: i32, z: i32, rgb: [u8; 3]) -> bool {
        if !Self::in_bounds(x, y, z) || z <= 1 || z >= MAP_H as i32 - 1 {
            return false;
        }
        let i = Self::idx(x as usize, y as usize, z as usize);
        if self.solid[i] != 0 {
            return false;
        }
        self.solid[i] = 1;
        self.color[i] = rgb;
        self.damage[i] = 0;
        self.mark_dirty_with_neighbors(x, y);
        self.update_minimap_pixel(x as usize, y as usize);
        self.nav_dirty_cols.push((x as u32) | ((y as u32) << 9));
        true
    }

    pub fn remove_block(&mut self, x: i32, y: i32, z: i32) -> Option<[u8; 3]> {
        if !Self::in_bounds(x, y, z) || z >= MAP_H as i32 - 1 {
            return None;
        }
        let i = Self::idx(x as usize, y as usize, z as usize);
        if self.solid[i] == 0 {
            return None;
        }
        let c = self.color[i];
        self.solid[i] = 0;
        self.damage[i] = 0;
        self.mark_dirty_with_neighbors(x, y);
        self.update_minimap_pixel(x as usize, y as usize);
        self.nav_dirty_cols.push((x as u32) | ((y as u32) << 9));
        Some(c)
    }

    /// Damages a block by `amount` (default block HP = 3, matching AoS 0.75 rifle shots).
    /// Returns true if the block was destroyed.
    pub fn damage_block(&mut self, x: i32, y: i32, z: i32, amount: u8) -> Option<[u8; 3]> {
        if !Self::in_bounds(x, y, z) || z >= MAP_H as i32 - 1 {
            return None;
        }
        let i = Self::idx(x as usize, y as usize, z as usize);
        if self.solid[i] == 0 {
            return None;
        }
        let next = self.damage[i].saturating_add(amount);
        if next >= 3 {
            self.remove_block(x, y, z)
        } else {
            self.damage[i] = next;
            self.mark_dirty_with_neighbors(x, y);
            None
        }
    }

    /// Removes all solid voxels inside a sphere (grenade blast), keeping bedrock z=63 intact.
    pub fn carve_sphere(&mut self, center_aos: IVec3, radius: f32) -> Vec<(IVec3, [u8; 3])> {
        let mut removed = Vec::new();
        let r = radius.ceil() as i32;
        let r2 = radius * radius;
        for dz in -r..=r {
            let z = center_aos.z + dz;
            if z < 0 || z >= MAP_H as i32 - 1 {
                continue;
            }
            for dy in -r..=r {
                let y = center_aos.y + dy;
                if y < 0 || y >= MAP_D as i32 {
                    continue;
                }
                for dx in -r..=r {
                    let x = center_aos.x + dx;
                    if x < 0 || x >= MAP_W as i32 {
                        continue;
                    }
                    let d2 = (dx * dx + dy * dy + dz * dz) as f32;
                    if d2 <= r2 {
                        if let Some(c) = self.remove_block(x, y, z) {
                            removed.push((IVec3::new(x, y, z), c));
                        }
                    } else if d2 <= (radius + 0.9) * (radius + 0.9) {
                        let i = Self::idx(x as usize, y as usize, z as usize);
                        if self.solid[i] != 0 {
                            let c = self.color[i];
                            self.color[i] = [
                                (c[0] as f32 * 0.58) as u8,
                                (c[1] as f32 * 0.55) as u8,
                                (c[2] as f32 * 0.52) as u8,
                            ];
                            self.mark_dirty_with_neighbors(x, y);
                        }
                    }
                }
            }
        }
        removed
    }

    /// Returns topmost solid voxel Z (0 = sky, 63 = bottom) at (x, y).
    #[inline]
    pub fn surface_z(&self, x: i32, y: i32) -> i32 {
        let cx = x.clamp(0, MAP_W as i32 - 1) as usize;
        let cy = y.clamp(0, MAP_D as i32 - 1) as usize;
        for z in 0..MAP_H {
            if self.solid[Self::idx(cx, cy, z)] != 0 {
                return z as i32;
            }
        }
        MAP_H as i32 - 1
    }

    /// Returns standing surface world Y (`63 - z + 1`) above the topmost solid block at (wx, wz).
    #[inline]
    pub fn surface_world_y(&self, wx: f32, wz: f32) -> f32 {
        let z = self.surface_z(wx.floor() as i32, wz.floor() as i32);
        (MAP_H as i32 - z) as f32
    }

    /// Returns the standable floor world Y (`solid(z)` with 3 open air blocks above) closest to `hint_y`.
    /// Prevents objectives beneath roofs/canopies (e.g. Train Station concourse) from snapping to the roof!
    #[inline]
    pub fn ground_world_y_near(&self, wx: f32, wz: f32, hint_y: f32) -> f32 {
        let cx = (wx.floor() as i32).clamp(0, MAP_W as i32 - 1) as usize;
        let cy = (wz.floor() as i32).clamp(0, MAP_D as i32 - 1) as usize;
        let mut best_y: Option<f32> = None;
        let mut best_diff = f32::MAX;
        for z in 3..MAP_H {
            if self.solid[Self::idx(cx, cy, z)] != 0
                && self.solid[Self::idx(cx, cy, z - 1)] == 0
                && self.solid[Self::idx(cx, cy, z - 2)] == 0
                && self.solid[Self::idx(cx, cy, z - 3)] == 0
            {
                let wy = (MAP_H as i32 - z as i32) as f32;
                let diff = (wy - hint_y).abs();
                if diff < best_diff {
                    best_diff = diff;
                    best_y = Some(wy);
                }
            }
        }
        best_y.unwrap_or_else(|| self.surface_world_y(wx, wz))
    }

    #[inline]
    pub fn render_to_aos(pos: Vec3) -> IVec3 {
        IVec3::new(
            pos.x.floor() as i32,
            pos.z.floor() as i32,
            (MAP_H as i32 - 1) - pos.y.floor() as i32,
        )
    }

    #[inline]
    pub fn aos_to_render_center(v: IVec3) -> Vec3 {
        Vec3::new(
            v.x as f32 + 0.5,
            (MAP_H as i32 - 1 - v.z) as f32 + 0.5,
            v.y as f32 + 0.5,
        )
    }

    /// Fast Amanatides & Woo 3D DDA voxel raycast in render space (Y-up).
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<VoxelHit> {
        let d = dir.normalize_or_zero();
        if d.length_squared() < 0.01 {
            return None;
        }
        let mut vx = origin.x.floor() as i32;
        let mut vy = origin.y.floor() as i32; // render Y
        let mut vz = origin.z.floor() as i32; // render Z (= AoS y)

        let step_x = if d.x >= 0.0 { 1 } else { -1 };
        let step_y = if d.y >= 0.0 { 1 } else { -1 };
        let step_z = if d.z >= 0.0 { 1 } else { -1 };

        let t_delta_x = if d.x.abs() > 1e-6 { (1.0 / d.x).abs() } else { f32::MAX };
        let t_delta_y = if d.y.abs() > 1e-6 { (1.0 / d.y).abs() } else { f32::MAX };
        let t_delta_z = if d.z.abs() > 1e-6 { (1.0 / d.z).abs() } else { f32::MAX };

        let mut t_max_x = if d.x >= 0.0 {
            ((vx + 1) as f32 - origin.x) * t_delta_x
        } else {
            (origin.x - vx as f32) * t_delta_x
        };
        let mut t_max_y = if d.y >= 0.0 {
            ((vy + 1) as f32 - origin.y) * t_delta_y
        } else {
            (origin.y - vy as f32) * t_delta_y
        };
        let mut t_max_z = if d.z >= 0.0 {
            ((vz + 1) as f32 - origin.z) * t_delta_z
        } else {
            (origin.z - vz as f32) * t_delta_z
        };

        let mut dist = 0.0;
        let mut last_normal = Vec3::Y;
        let mut prev = IVec3::new(vx, vz, (MAP_H as i32 - 1) - vy);

        for _ in 0..512 {
            let aos_z = (MAP_H as i32 - 1) - vy;
            if dist > max_dist {
                return None;
            }
            if Self::in_bounds(vx, vz, aos_z) && self.is_solid(vx, vz, aos_z) {
                return Some(VoxelHit {
                    voxel: IVec3::new(vx, vz, aos_z),
                    prev_voxel: prev,
                    normal: last_normal,
                    dist,
                });
            }
            prev = IVec3::new(vx, vz, aos_z);
            if t_max_x < t_max_y {
                if t_max_x < t_max_z {
                    dist = t_max_x;
                    t_max_x += t_delta_x;
                    vx += step_x;
                    last_normal = Vec3::new(-step_x as f32, 0.0, 0.0);
                } else {
                    dist = t_max_z;
                    t_max_z += t_delta_z;
                    vz += step_z;
                    last_normal = Vec3::new(0.0, 0.0, -step_z as f32);
                }
            } else if t_max_y < t_max_z {
                dist = t_max_y;
                t_max_y += t_delta_y;
                vy += step_y;
                last_normal = Vec3::new(0.0, -step_y as f32, 0.0);
            } else {
                dist = t_max_z;
                t_max_z += t_delta_z;
                vz += step_z;
                last_normal = Vec3::new(0.0, 0.0, -step_z as f32);
            }
        }
        None
    }

    pub fn update_minimap_pixel(&mut self, x: usize, y: usize) {
        let mut top_z = MAP_H - 1;
        let mut rgb = self.water_minimap_rgb;
        for z in 0..MAP_H {
            let i = Self::idx(x, y, z);
            if self.solid[i] != 0 {
                top_z = z;
                rgb = self.color[i];
                break;
            }
        }
        if top_z > WATER_LEVEL_Z as usize {
            rgb = self.water_minimap_rgb;
        } else {
            let shade = (1.16 - (top_z as f32) * 0.0085).clamp(0.66, 1.18);
            rgb = [
                (rgb[0] as f32 * shade).clamp(0.0, 255.0) as u8,
                (rgb[1] as f32 * shade).clamp(0.0, 255.0) as u8,
                (rgb[2] as f32 * shade).clamp(0.0, 255.0) as u8,
            ];
        }
        let pi = (x + y * MAP_W) * 4;
        self.minimap_rgba[pi] = rgb[0];
        self.minimap_rgba[pi + 1] = rgb[1];
        self.minimap_rgba[pi + 2] = rgb[2];
        self.minimap_rgba[pi + 3] = 255;
    }

    pub fn rebuild_minimap_full(&mut self) {
        for y in 0..MAP_D {
            for x in 0..MAP_W {
                self.update_minimap_pixel(x, y);
            }
        }
        self.minimap_dirty = false;
    }

    /// Raw solid slice used by tests & VXL IO
    pub fn is_solid_fast(&self, i: usize) -> bool {
        self.solid[i] != 0
    }

    pub fn raw_color(&self, i: usize) -> [u8; 3] {
        self.color[i]
    }
}
