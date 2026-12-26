//! Ken Silverman Voxlap / Ace of Spades 0.75 `.vxl` RLE column encoder & decoder.
//! Compatible with BuildandShoot / OpenSpades / Iceball 512x512x64 maps.

use super::{VoxelMap, MAP_D, MAP_H, MAP_W};

pub fn save_vxl(map: &VoxelMap) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    for y in 0..MAP_D as i32 {
        for x in 0..MAP_W as i32 {
            let mut z: i32 = 0;
            while z < MAP_H as i32 {
                let air_start = z;
                while z < MAP_H as i32 && !map.is_solid(x, y, z) {
                    z += 1;
                }
                let top_start = z;
                while z < MAP_H as i32 && map.is_solid(x, y, z) && is_surface(map, x, y, z) {
                    z += 1;
                }
                let top_end = z; // exclusive
                let mut solid_end = z;
                while solid_end < MAP_H as i32 && map.is_solid(x, y, solid_end) {
                    solid_end += 1;
                }
                // Count trailing surface voxels attached to the bottom of this run
                let mut bot_start = solid_end;
                while bot_start > top_end && is_surface(map, x, y, bot_start - 1) {
                    bot_start -= 1;
                }

                let top_len = (top_end - top_start) as u8;
                let bot_len = (solid_end - bot_start) as u8;
                let is_last = solid_end >= MAP_H as i32;

                let span_len = if is_last { 0u8 } else { 1 + top_len + bot_len };
                out.push(span_len);
                out.push(top_start as u8);
                out.push((top_end - 1).max(top_start) as u8);
                out.push(air_start as u8);

                for cz in top_start..top_end {
                    let c = map.get_color(x, y, cz);
                    out.push(c[2]); // B
                    out.push(c[1]); // G
                    out.push(c[0]); // R
                    out.push(128);  // shading
                }
                for cz in bot_start..solid_end {
                    let c = map.get_color(x, y, cz);
                    out.push(c[2]);
                    out.push(c[1]);
                    out.push(c[0]);
                    out.push(128);
                }

                if is_last {
                    break;
                }
                z = solid_end;
            }
        }
    }
    out
}

pub fn load_vxl(data: &[u8]) -> Result<VoxelMap, String> {
    let mut map = VoxelMap::new();
    let mut pos: usize = 0;

    for y in 0..MAP_D as i32 {
        for x in 0..MAP_W as i32 {
            // Start all solid, then carve air spans
            for z in 0..MAP_H as i32 {
                map.set_raw(x, y, z, true, [104, 88, 66]);
            }
            loop {
                if pos + 4 > data.len() {
                    return Err(format!("Truncated VXL header at ({x}, {y})"));
                }
                let num_4byte = data[pos] as usize;
                let color_start = data[pos + 1] as i32;
                let color_end = data[pos + 2] as i32;
                let air_start = data[pos + 3] as i32;
                pos += 4;

                for z in air_start..color_start {
                    map.set_raw(x, y, z, false, [0, 0, 0]);
                }

                let mut color_idx = 0usize;
                for z in color_start..=color_end {
                    if pos + (color_idx + 1) * 4 > data.len() {
                        return Err(format!("Truncated VXL top colors at ({x}, {y}, {z})"));
                    }
                    let b = data[pos + color_idx * 4];
                    let g = data[pos + color_idx * 4 + 1];
                    let r = data[pos + color_idx * 4 + 2];
                    map.set_raw(x, y, z, true, [r, g, b]);
                    color_idx += 1;
                }

                if num_4byte == 0 {
                    // Last span: remainder of column is solid below color_end
                    let count = (color_end - color_start + 1).max(0) as usize;
                    pos += count * 4;
                    break;
                }

                let len_top = (color_end - color_start + 1).max(0) as usize;
                let len_bot = num_4byte.saturating_sub(1 + len_top);
                let next_air_start = if pos + num_4byte * 4 - 4 + 3 < data.len() {
                    data[pos + (num_4byte - 1) * 4 + 3] as i32
                } else {
                    MAP_H as i32
                };
                let bot_end = next_air_start - 1;
                let bot_start = bot_end + 1 - len_bot as i32;
                for i in 0..len_bot {
                    let off = pos + (len_top + i) * 4;
                    if off + 3 >= data.len() {
                        return Err("Truncated VXL bottom colors".into());
                    }
                    let b = data[off];
                    let g = data[off + 1];
                    let r = data[off + 2];
                    map.set_raw(x, y, bot_start + i as i32, true, [r, g, b]);
                }
                pos += (num_4byte - 1) * 4;
            }
        }
    }

    map.mark_all_dirty();
    map.rebuild_minimap_full();
    Ok(map)
}

#[inline]
fn is_surface(map: &VoxelMap, x: i32, y: i32, z: i32) -> bool {
    !map.is_solid(x - 1, y, z)
        || !map.is_solid(x + 1, y, z)
        || !map.is_solid(x, y - 1, z)
        || !map.is_solid(x, y + 1, z)
        || !map.is_solid(x, y, z - 1)
        || !map.is_solid(x, y, z + 1)
}
