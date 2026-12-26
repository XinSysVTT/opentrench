//! Zero-alloc reusable 3D multilayer A* pathfinder + budgeted NavigationService.
//! Uses 64-bit column masks from NavGrid so bots route seamlessly through tunnels,
//! multi-story houses, intact bridges, trenches, and crouch-only pillbox openings.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use glam::Vec3;
use crate::ai::navgrid::{NavGrid, NavNode};
use crate::vxl::{VoxelMap, MAP_D, MAP_W};

const MAX_RECORDS: usize = 16384;
const LOOKUP_SIZE: usize = 32768; // power of 2
const LOOKUP_MASK: usize = LOOKUP_SIZE - 1;
const FRAME_EXPANSION_BUDGET: u32 = 9600;

const DIRS: [(i32, i32, u32); 8] = [
    (1, 0, 100),
    (-1, 0, 100),
    (0, 1, 100),
    (0, -1, 100),
    (1, 1, 141),
    (1, -1, 141),
    (-1, 1, 141),
    (-1, -1, 141),
];

#[derive(Clone, Copy)]
struct SearchRecord {
    node: NavNode,
    g: u32,
    parent: u16,
}

#[derive(Clone, Copy, Default)]
struct LookupSlot {
    key: u32,
    record: u16,
    gen: u16,
}

pub struct SearchWorkspace {
    records: Vec<SearchRecord>,
    lookup: Box<[LookupSlot]>,
    open: BinaryHeap<Reverse<(u32, u32, u32, u16)>>, // (f, h, g, record_idx) — ties favor smaller h; stale entries skipped via g check!
    gen: u16,
}

impl SearchWorkspace {
    pub fn new() -> Self {
        Self {
            records: Vec::with_capacity(MAX_RECORDS),
            lookup: vec![LookupSlot::default(); LOOKUP_SIZE].into_boxed_slice(),
            open: BinaryHeap::with_capacity(4096),
            gen: 0,
        }
    }

    fn reset(&mut self) {
        self.records.clear();
        self.open.clear();
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.lookup.fill(LookupSlot::default());
            self.gen = 1;
        }
    }

    #[inline(always)]
    fn hash_key(k: u32) -> usize {
        let mut h = k;
        h ^= h >> 16;
        h = h.wrapping_mul(0x7feb_352d);
        h ^= h >> 15;
        h = h.wrapping_mul(0x846c_a68b);
        h ^= h >> 16;
        (h as usize) & LOOKUP_MASK
    }

    fn find_or_insert(&mut self, node: NavNode, g: u32, parent: u16) -> Option<(u16, bool)> {
        let key = node.0;
        let mut slot = Self::hash_key(key);
        for _ in 0..32 {
            let s = self.lookup[slot];
            if s.gen != self.gen {
                if self.records.len() >= MAX_RECORDS {
                    return None;
                }
                let idx = self.records.len() as u16;
                self.records.push(SearchRecord { node, g, parent });
                self.lookup[slot] = LookupSlot { key, record: idx, gen: self.gen };
                return Some((idx, true));
            }
            if s.key == key {
                let rec = &mut self.records[s.record as usize];
                if g < rec.g {
                    rec.g = g;
                    rec.parent = parent;
                    return Some((s.record, true));
                }
                return Some((s.record, false));
            }
            slot = (slot + 1) & LOOKUP_MASK;
        }
        None
    }
}

pub struct PathResult {
    pub nodes: Vec<NavNode>,
    pub chunk_revs: Vec<(usize, u32)>,
    pub reached: bool,
    pub expansions: u32,
}

#[inline(always)]
fn heuristic(a: NavNode, b: NavNode) -> u32 {
    let dx = a.x().abs_diff(b.x());
    let dy = a.y().abs_diff(b.y());
    let dz = a.z().abs_diff(b.z());
    let diag = dx.min(dy);
    let straight = dx.max(dy) - diag;
    diag * 141 + straight * 100 + dz * 24
}

pub fn find_path(
    grid: &NavGrid,
    ws: &mut SearchWorkspace,
    start: NavNode,
    goal: NavNode,
    avoid_danger: bool,
    max_expansions: u32,
) -> PathResult {
    if start == goal {
        return PathResult {
            nodes: vec![goal],
            chunk_revs: vec![(goal.chunk_idx(), grid.chunk_rev[goal.chunk_idx()])],
            reached: true,
            expansions: 0,
        };
    }

    ws.reset();
    let h0 = heuristic(start, goal);
    let Some((start_idx, _)) = ws.find_or_insert(start, 0, u16::MAX) else {
        return PathResult { nodes: Vec::new(), chunk_revs: Vec::new(), reached: false, expansions: 0 };
    };
    ws.open.push(Reverse((h0, h0, 0, start_idx)));

    let mut best_idx = start_idx;
    let mut best_h = h0;
    let mut expansions = 0u32;
    let mut reached_idx: Option<u16> = None;

    while let Some(Reverse((_f, _h, popped_g, rec_idx))) = ws.open.pop() {
        let cur = ws.records[rec_idx as usize];
        // Skip obsolete duplicate heap entries so they never burn shared A* expansion budget!
        if popped_g != cur.g {
            continue;
        }
        // Re-check goal (allow landing within 1 block horizontally & vertically of target)
        if cur.node.x().abs_diff(goal.x()) <= 1
            && cur.node.y().abs_diff(goal.y()) <= 1
            && cur.node.z().abs_diff(goal.z()) <= 1
        {
            reached_idx = Some(rec_idx);
            break;
        }
        expansions += 1;
        if expansions >= max_expansions {
            break;
        }

        let cx = cur.node.x() as i32;
        let cy = cur.node.y() as i32;
        let cz = cur.node.z() as i32;
        let src_col = cur.node.col_idx();
        let src_solid = grid.solid[src_col];
        let src_stand = (grid.stand[src_col] & (1u64 << cz)) != 0;

        for (dx, dy, base_cost) in DIRS {
            let nx = cx + dx;
            let ny = cy + dy;
            if nx < 2 || nx > MAP_W as i32 - 3 || ny < 2 || ny > MAP_D as i32 - 3 {
                continue;
            }
            let ncol = (nx as usize) | ((ny as usize) << 9);
            let n_crouch = grid.crouch[ncol];
            let n_stand = grid.stand[ncol];
            let n_solid = grid.solid[ncol];

            // Prevent diagonal corner clipping through solid walls!
            if dx != 0 && dy != 0 {
                let side_a = grid.solid[(cx + dx) as usize | ((cy as usize) << 9)];
                let side_b = grid.solid[(cx as usize) | (((cy + dy) as usize) << 9)];
                let pass_bit = if cz >= 2 { (1u64 << (cz - 1)) | (1u64 << (cz - 2)) } else { 0 };
                if (side_a & pass_bit) != 0 || (side_b & pass_bit) != 0 {
                    continue;
                }
            }

            // Candidate support Z: climb 1, level, or drop up to 4 blocks
            let z_min = (cz - 1).max(3);
            let z_max = (cz + 4).min(63);
            for nz in z_min..=z_max {
                let bit = 1u64 << nz;
                if (n_crouch & bit) == 0 {
                    continue;
                }
                let dz = nz - cz;
                let dst_stand = (n_stand & bit) != 0;

                // Validate headroom during auto step-up (both crouch & stand!) and drop
                if dz == -1 {
                    let need_top = if src_stand { cz.saturating_sub(4) } else { cz.saturating_sub(3) };
                    if cz >= 3 && (src_solid & (1u64 << need_top)) != 0 {
                        continue; // Ceiling blocks 1-block step-up
                    }
                    if src_stand && cz >= 3 && (src_solid & (1u64 << (cz - 3))) != 0 {
                        continue;
                    }
                } else if dz > 0 {
                    // Ensure destination column is clear across body height down to landing
                    let mut blocked = false;
                    let top_clear = (cz - 2).max(1);
                    for clear_z in top_clear..nz {
                        if (n_solid & (1u64 << clear_z)) != 0 {
                            blocked = true;
                            break;
                        }
                    }
                    if blocked {
                        continue;
                    }
                }

                let mut step_cost = base_cost;
                if !dst_stand {
                    step_cost = (step_cost * 24) / 10 + 40; // Crouch-only passage
                }
                step_cost += match dz {
                    -1 => 35,
                    0 => 0,
                    1 => 8,
                    2 => 45,
                    3 => 110,
                    _ => 220,
                };
                if nz >= 63 {
                    step_cost += 220; // Strongly prefer intact bridges over river water!
                }
                if avoid_danger {
                    step_cost += (grid.danger_at(nx as usize, ny as usize) as u32) * 8;
                }

                let nnode = NavNode::new(nx as u32, ny as u32, nz as u32);
                let ng = cur.g.saturating_add(step_cost);
                if let Some((nidx, updated)) = ws.find_or_insert(nnode, ng, rec_idx) {
                    if updated {
                        let nh = heuristic(nnode, goal);
                        if nh < best_h {
                            best_h = nh;
                            best_idx = nidx;
                        }
                        let nf = ng.saturating_add((nh * 125) / 100);
                        ws.open.push(Reverse((nf, nh, ng, nidx)));
                    }
                }
            }
        }
    }

    let end_idx = reached_idx.unwrap_or(best_idx);
    let mut nodes = Vec::new();
    let mut cur = end_idx;
    while cur != u16::MAX {
        let rec = ws.records[cur as usize];
        nodes.push(rec.node);
        cur = rec.parent;
    }
    nodes.reverse();

    // Collect unique chunk revisions along the route (plus orthogonal corner chunks on diagonals!)
    let mut chunk_revs: Vec<(usize, u32)> = Vec::new();
    let mut push_ci = |ci: usize| {
        if !chunk_revs.iter().any(|&(c, _)| c == ci) {
            chunk_revs.push((ci, grid.chunk_rev[ci]));
        }
    };
    for win in nodes.windows(2) {
        let a = win[0];
        let b = win[1];
        push_ci(a.chunk_idx());
        push_ci(b.chunk_idx());
        if a.x() != b.x() && a.y() != b.y() {
            let ca = ((b.x() as usize) >> 4) | (((a.y() as usize) >> 4) << 5);
            let cb = ((a.x() as usize) >> 4) | (((b.y() as usize) >> 4) << 5);
            push_ci(ca);
            push_ci(cb);
        }
    }
    if nodes.len() == 1 {
        push_ci(nodes[0].chunk_idx());
    }

    PathResult {
        nodes,
        chunk_revs,
        reached: reached_idx.is_some(),
        expansions,
    }
}

pub struct NavigationService {
    pub grid: NavGrid,
    pub ws: SearchWorkspace,
    pub expansions_this_frame: u32,
    pub frame_budget: u32,
    pub danger_decay_timer: f32,
}

impl NavigationService {
    pub fn new(map: &VoxelMap, bridge_ys: &[i32]) -> Self {
        Self {
            grid: NavGrid::build(map, bridge_ys),
            ws: SearchWorkspace::new(),
            expansions_this_frame: 0,
            frame_budget: FRAME_EXPANSION_BUDGET,
            danger_decay_timer: 1.0,
        }
    }

    pub fn set_frame_budget(&mut self, bot_count: usize) {
        self.frame_budget = if bot_count <= 31 {
            FRAME_EXPANSION_BUDGET
        } else if bot_count <= 47 {
            11500
        } else {
            13500
        };
    }

    pub fn begin_frame(&mut self, map: &mut VoxelMap, dt: f32) {
        self.grid.sync(map);
        self.expansions_this_frame = 0;
        self.danger_decay_timer -= dt;
        if self.danger_decay_timer <= 0.0 {
            self.danger_decay_timer = 1.0;
            self.grid.decay_danger();
        }
    }

    pub fn can_search(&self) -> bool {
        self.expansions_this_frame < self.frame_budget
    }

    pub fn request_path(
        &mut self,
        start_feet: Vec3,
        goal_feet: Vec3,
        avoid_danger: bool,
    ) -> Option<PathResult> {
        let remaining = self.frame_budget.saturating_sub(self.expansions_this_frame);
        if remaining < 64 {
            return None;
        }
        let s = self.grid.resolve_node(start_feet)?;
        let g = self.grid.resolve_node(goal_feet)?;
        let budget = remaining.min(4800);
        let res = find_path(&self.grid, &mut self.ws, s, g, avoid_danger, budget);
        self.expansions_this_frame += res.expansions.max(1);
        if res.nodes.is_empty() {
            None
        } else {
            Some(res)
        }
    }

    pub fn route_valid(&self, chunk_revs: &[(usize, u32)]) -> bool {
        chunk_revs.iter().all(|&(ci, rev)| self.grid.chunk_rev[ci] == rev)
    }
}

/// Returns closest intact bridge Y coordinate (or closest bridge if all are blown for repair).
pub fn pick_best_bridge_y(grid: &NavGrid, from: Vec3) -> f32 {
    if grid.bridges.is_empty() {
        return 256.0;
    }
    let mut best_intact: Option<(f32, f32)> = None;
    let mut best_any: (f32, f32) = (f32::MAX, grid.bridges[0].y as f32);
    for b in &grid.bridges {
        let dist = (from.z - b.y as f32).abs();
        if dist < best_any.0 {
            best_any = (dist, b.y as f32);
        }
        if b.intact {
            match best_intact {
                None => best_intact = Some((dist, b.y as f32)),
                Some((bd, _)) if dist < bd => best_intact = Some((dist, b.y as f32)),
                _ => {}
            }
        }
    }
    best_intact.map(|(_, y)| y).unwrap_or(best_any.1)
}

/// Short-range steering fallback (used only while awaiting an A* slice or right next to a waypoint).
pub fn steer_toward_point(map: &VoxelMap, from: Vec3, target: Vec3, yaw: f32) -> (f32, f32, bool) {
    let to_t = Vec3::new(target.x - from.x, 0.0, target.z - from.z);
    if to_t.length_squared() < 0.04 {
        return (0.0, 0.0, false);
    }
    let dir = to_t.normalize();
    let ahead = from + dir * 1.2;
    let wall = map.surface_world_y(ahead.x, ahead.z) - from.y;
    let need_jump = wall > 0.65 && wall <= 1.25;

    let fwd = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
    let right = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
    (dir.dot(fwd), dir.dot(right), need_jump)
}
