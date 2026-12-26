//! Authentic BuildandShoot / Ace of Spades BFS structural collapse flood-fill.
//! Blow out the piers of a bridge or base of a tower and floating spans drop instantly!

use std::collections::{HashSet, VecDeque};
use glam::IVec3;
use super::{VoxelMap, MAP_H};

const NEIGHBORS: [IVec3; 6] = [
    IVec3::new(1, 0, 0),
    IVec3::new(-1, 0, 0),
    IVec3::new(0, 1, 0),
    IVec3::new(0, -1, 0),
    IVec3::new(0, 0, 1),
    IVec3::new(0, 0, -1),
];

/// Checks neighbors of removed voxels; any disconnected component not reaching bedrock (z >= 62)
/// is removed from `map` and returned for spawning falling debris cubes.
pub fn collapse_floating_around(map: &mut VoxelMap, removed_coords: &[IVec3], max_bfs_nodes: usize) -> Vec<(IVec3, [u8; 3])> {
    let mut seeds = HashSet::new();
    for &p in removed_coords {
        for &n in &NEIGHBORS {
            let np = p + n;
            if VoxelMap::in_bounds(np.x, np.y, np.z) && np.z < MAP_H as i32 - 1 && map.is_solid(np.x, np.y, np.z) {
                seeds.insert(np);
            }
        }
    }

    let mut global_grounded = HashSet::new();
    let mut collapsed = Vec::new();

    for seed in seeds {
        if global_grounded.contains(&seed) || !map.is_solid(seed.x, seed.y, seed.z) {
            continue;
        }
        let mut queue = VecDeque::new();
        let mut visited = HashSet::new();
        let mut component = Vec::new();
        queue.push_back(seed);
        visited.insert(seed);
        let mut grounded = false;

        while let Some(cur) = queue.pop_front() {
            if cur.z >= MAP_H as i32 - 2 || global_grounded.contains(&cur) {
                grounded = true;
                break;
            }
            component.push(cur);
            if component.len() >= max_bfs_nodes {
                grounded = true; // Huge continent, assume anchored
                break;
            }
            for &n in &NEIGHBORS {
                let np = cur + n;
                if VoxelMap::in_bounds(np.x, np.y, np.z) && map.is_solid(np.x, np.y, np.z) && visited.insert(np) {
                    queue.push_back(np);
                }
            }
        }

        if grounded {
            for v in component {
                global_grounded.insert(v);
            }
        } else {
            // Detached floating structure — drop it!
            for v in component {
                if let Some(c) = map.remove_block(v.x, v.y, v.z) {
                    collapsed.push((v, c));
                }
            }
        }
    }
    collapsed
}
