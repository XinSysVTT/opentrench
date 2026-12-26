//! Fast face-culled chunk mesher with per-vertex Ambient Occlusion and baked voxel sun shadows.

use bytemuck::{Pod, Zeroable};
use super::{VoxelMap, CHUNK_SIZE, MAP_D, MAP_H, MAP_W};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct VoxelVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4], // RGB (0..1) + alpha=1
}

/// Sun direction pointing TOWARD the sun in render space (Y-up).
pub const SUN_DIR: [f32; 3] = [0.46, 0.78, 0.42];

pub fn mesh_chunk(map: &VoxelMap, cx: usize, cy: usize) -> Vec<VoxelVertex> {
    let mut verts = Vec::with_capacity(4096);
    let x0 = cx * CHUNK_SIZE;
    let y0 = cy * CHUNK_SIZE;

    for z in 0..MAP_H {
        let wy = (MAP_H - 1 - z) as f32;
        for dy in 0..CHUNK_SIZE {
            let y = y0 + dy;
            if y >= MAP_D {
                continue;
            }
            let wz = y as f32;
            for dx in 0..CHUNK_SIZE {
                let x = x0 + dx;
                if x >= MAP_W {
                    continue;
                }
                let ix = x as i32;
                let iy = y as i32;
                let iz = z as i32;
                if !map.is_solid(ix, iy, iz) {
                    continue;
                }

                let c_u8 = map.get_color(ix, iy, iz);
                let base = [
                    c_u8[0] as f32 / 255.0,
                    c_u8[1] as f32 / 255.0,
                    c_u8[2] as f32 / 255.0,
                ];
                let wx = x as f32;

                // Top (+Y in render = iz - 1 in AoS)
                if iz == 0 || !map.is_solid(ix, iy, iz - 1) {
                    let sh = sun_shadow(map, ix, iy, iz - 1);
                    let f = 1.05 * sh;
                    let ao0 = ao(map, ix, iy, iz - 1, -1, -1, 0);
                    let ao1 = ao(map, ix, iy, iz - 1, 1, -1, 0);
                    let ao2 = ao(map, ix, iy, iz - 1, 1, 1, 0);
                    let ao3 = ao(map, ix, iy, iz - 1, -1, 1, 0);
                    emit_quad(&mut verts,
                        [wx, wy + 1.0, wz], [wx, wy + 1.0, wz + 1.0],
                        [wx + 1.0, wy + 1.0, wz + 1.0], [wx + 1.0, wy + 1.0, wz],
                        [0.0, 1.0, 0.0], base, f, [ao0, ao3, ao2, ao1],
                    );
                }
                // Bottom (-Y in render = iz + 1 in AoS)
                if iz + 1 < MAP_H as i32 && !map.is_solid(ix, iy, iz + 1) {
                    emit_quad(&mut verts,
                        [wx, wy, wz], [wx + 1.0, wy, wz],
                        [wx + 1.0, wy, wz + 1.0], [wx, wy, wz + 1.0],
                        [0.0, -1.0, 0.0], base, 0.52, [1.0, 1.0, 1.0, 1.0],
                    );
                }
                // North (-Z in render = iy - 1 in AoS)
                if !map.is_solid(ix, iy - 1, iz) {
                    let sh = sun_shadow(map, ix, iy - 1, iz);
                    let f = 0.76 * (0.65 + 0.35 * sh);
                    let ao0 = ao(map, ix, iy - 1, iz, 1, 0, 1);
                    let ao1 = ao(map, ix, iy - 1, iz, -1, 0, 1);
                    let ao2 = ao(map, ix, iy - 1, iz, -1, 0, -1);
                    let ao3 = ao(map, ix, iy - 1, iz, 1, 0, -1);
                    emit_quad(&mut verts,
                        [wx + 1.0, wy, wz], [wx, wy, wz],
                        [wx, wy + 1.0, wz], [wx + 1.0, wy + 1.0, wz],
                        [0.0, 0.0, -1.0], base, f, [ao0, ao1, ao2, ao3],
                    );
                }
                // South (+Z in render = iy + 1 in AoS)
                if !map.is_solid(ix, iy + 1, iz) {
                    let sh = sun_shadow(map, ix, iy + 1, iz);
                    let f = 0.86 * (0.62 + 0.38 * sh);
                    let ao0 = ao(map, ix, iy + 1, iz, -1, 0, 1);
                    let ao1 = ao(map, ix, iy + 1, iz, 1, 0, 1);
                    let ao2 = ao(map, ix, iy + 1, iz, 1, 0, -1);
                    let ao3 = ao(map, ix, iy + 1, iz, -1, 0, -1);
                    emit_quad(&mut verts,
                        [wx, wy, wz + 1.0], [wx + 1.0, wy, wz + 1.0],
                        [wx + 1.0, wy + 1.0, wz + 1.0], [wx, wy + 1.0, wz + 1.0],
                        [0.0, 0.0, 1.0], base, f, [ao0, ao1, ao2, ao3],
                    );
                }
                // West (-X)
                if !map.is_solid(ix - 1, iy, iz) {
                    let f = 0.68;
                    let ao0 = ao(map, ix - 1, iy, iz, 0, -1, 1);
                    let ao1 = ao(map, ix - 1, iy, iz, 0, 1, 1);
                    let ao2 = ao(map, ix - 1, iy, iz, 0, 1, -1);
                    let ao3 = ao(map, ix - 1, iy, iz, 0, -1, -1);
                    emit_quad(&mut verts,
                        [wx, wy, wz], [wx, wy, wz + 1.0],
                        [wx, wy + 1.0, wz + 1.0], [wx, wy + 1.0, wz],
                        [-1.0, 0.0, 0.0], base, f, [ao0, ao1, ao2, ao3],
                    );
                }
                // East (+X)
                if !map.is_solid(ix + 1, iy, iz) {
                    let sh = sun_shadow(map, ix + 1, iy, iz);
                    let f = 0.94 * (0.62 + 0.38 * sh);
                    let ao0 = ao(map, ix + 1, iy, iz, 0, 1, 1);
                    let ao1 = ao(map, ix + 1, iy, iz, 0, -1, 1);
                    let ao2 = ao(map, ix + 1, iy, iz, 0, -1, -1);
                    let ao3 = ao(map, ix + 1, iy, iz, 0, 1, -1);
                    emit_quad(&mut verts,
                        [wx + 1.0, wy, wz + 1.0], [wx + 1.0, wy, wz],
                        [wx + 1.0, wy + 1.0, wz], [wx + 1.0, wy + 1.0, wz + 1.0],
                        [1.0, 0.0, 0.0], base, f, [ao0, ao1, ao2, ao3],
                    );
                }
            }
        }
    }
    verts
}

#[inline]
fn ao(map: &VoxelMap, x: i32, y: i32, z: i32, sx: i32, sy: i32, sz: i32) -> f32 {
    let mut occ = 0.0f32;
    if sx != 0 && map.is_solid(x + sx, y, z) {
        occ += 1.0;
    }
    if sy != 0 && map.is_solid(x, y + sy, z) {
        occ += 1.0;
    }
    if sz != 0 && map.is_solid(x, y, z + sz) {
        occ += 1.0;
    }
    if map.is_solid(x + sx, y + sy, z + sz) {
        occ += 0.65;
    }
    (1.0 - occ * 0.20).clamp(0.36, 1.0)
}

#[inline]
fn sun_shadow(map: &VoxelMap, x: i32, y: i32, z: i32) -> f32 {
    // Fast 14-step baked shadow march toward sun direction
    let mut px = x as f32 + 0.5;
    let mut py = y as f32 + 0.5;
    let mut pz = z as f32 + 0.5;
    for _ in 0..14 {
        px += SUN_DIR[0] * 1.15;
        py += SUN_DIR[2] * 1.15;
        pz -= SUN_DIR[1] * 1.15;
        let iz = pz.floor() as i32;
        if iz < 0 {
            return 1.0;
        }
        if map.is_solid(px.floor() as i32, py.floor() as i32, iz) {
            return 0.58;
        }
    }
    1.0
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_quad(
    verts: &mut Vec<VoxelVertex>,
    p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3],
    n: [f32; 3], base: [f32; 3], face_mul: f32, aos: [f32; 4],
) {
    let mk = |p: [f32; 3], a: f32| -> VoxelVertex {
        let m = face_mul * a;
        VoxelVertex {
            pos: p,
            normal: n,
            color: [(base[0] * m).min(1.0), (base[1] * m).min(1.0), (base[2] * m).min(1.0), 1.0],
        }
    };
    let v0 = mk(p0, aos[0]);
    let v1 = mk(p1, aos[1]);
    let v2 = mk(p2, aos[2]);
    let v3 = mk(p3, aos[3]);
    verts.push(v0); verts.push(v1); verts.push(v2);
    verts.push(v0); verts.push(v2); verts.push(v3);
}
