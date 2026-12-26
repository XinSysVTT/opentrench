//! Intelligent human-like voxel AI for OpenTrench (supports 0–63 customizable bots).
//! Features:
//!   - Shared 64-bit NavGrid + budgeted 3D A* routes (tunnels, bridges, houses, crouch slits).
//!   - Distinct personalities (Aggressive, Tactical, Builder, Cautious) & human aim sway/flinch.
//!   - Real physics-safe voxel blueprints: 3-wide bridge repair decks, 5x2 crenellated bunkers,
//!     walkable sniper watchtowers, and 2x2 dug foxholes with dirt parapets.
//!   - Grenade dodging, suppression & cover-seeking, suppressing fire on last-seen cover,
//!     emergency low-HP shields, Frontline Sectors objectives, and throttled squad radio callouts.
//!   - 3-stage voxel unstuck: (1) replan + sidestep/jump, (2) Spade chest/knee dig or Block step-up, (3) alternate flank.

use glam::{IVec3, Vec3};
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use crate::ai::navgrid::NavNode;
use crate::ai::pathfind::{pick_best_bridge_y, steer_toward_point};
use crate::sim::physics::{EYE_CROUCH, EYE_STAND};
use crate::sim::weapons::{ToolSlot, WeaponKind};
use crate::sim::world::{GameMode, GameWorld, InputState, PlayerTeamChoice, ScreenState, Team};
use crate::vxl::MAP_H;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiDifficulty {
    Recruit,
    Veteran,
    Elite,
}

impl AiDifficulty {
    pub fn name(self) -> &'static str {
        match self {
            AiDifficulty::Recruit => "RECRUIT",
            AiDifficulty::Veteran => "VETERAN",
            AiDifficulty::Elite => "ELITE",
        }
    }

    pub fn next(self) -> Self {
        match self {
            AiDifficulty::Recruit => AiDifficulty::Veteran,
            AiDifficulty::Veteran => AiDifficulty::Elite,
            AiDifficulty::Elite => AiDifficulty::Recruit,
        }
    }

    pub fn aim_turn_rate(self) -> f32 {
        match self {
            AiDifficulty::Recruit => 4.8,
            AiDifficulty::Veteran => 8.4,
            AiDifficulty::Elite => 12.5,
        }
    }

    pub fn reaction_delay(self) -> f32 {
        match self {
            AiDifficulty::Recruit => 0.36,
            AiDifficulty::Veteran => 0.19,
            AiDifficulty::Elite => 0.09,
        }
    }

    pub fn spread_mul(self) -> f32 {
        match self {
            AiDifficulty::Recruit => 1.85,
            AiDifficulty::Veteran => 1.00,
            AiDifficulty::Elite => 0.60,
        }
    }

    pub fn max_fire_err(self) -> f32 {
        match self {
            AiDifficulty::Recruit => 0.14,
            AiDifficulty::Veteran => 0.055,
            AiDifficulty::Elite => 0.028,
        }
    }

    pub fn sight_range(self) -> f32 {
        match self {
            AiDifficulty::Recruit => 84.0,
            AiDifficulty::Veteran => 108.0,
            AiDifficulty::Elite => 126.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiBuildIntensity {
    Off,
    Normal,
    Heavy,
}

impl AiBuildIntensity {
    pub fn name(self) -> &'static str {
        match self {
            AiBuildIntensity::Off => "OFF",
            AiBuildIntensity::Normal => "NORMAL",
            AiBuildIntensity::Heavy => "HEAVY",
        }
    }

    pub fn next(self) -> Self {
        match self {
            AiBuildIntensity::Off => AiBuildIntensity::Normal,
            AiBuildIntensity::Normal => AiBuildIntensity::Heavy,
            AiBuildIntensity::Heavy => AiBuildIntensity::Off,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BotRole {
    Sapper,
    Rifleman,
    Breacher,
    Defender,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BotPersonality {
    Aggressive,
    Tactical,
    Builder,
    Cautious,
}

impl BotPersonality {
    pub fn retreat_hp(self) -> f32 {
        match self {
            BotPersonality::Aggressive => 28.0,
            BotPersonality::Tactical => 42.0,
            BotPersonality::Builder => 48.0,
            BotPersonality::Cautious => 58.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SquadKind {
    AlphaFlank,
    BravoCenter,
    CharlieOverwatch,
    DeltaDefense,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SquadOrder {
    Assault,
    Flank,
    Defend,
    Follow,
}

impl SquadOrder {
    pub fn name(self) -> &'static str {
        self.label(GameMode::IntelCtf)
    }

    pub fn label(self, mode: GameMode) -> &'static str {
        match (self, mode) {
            (SquadOrder::Assault, GameMode::IntelCtf) => "ASSAULT INTEL",
            (SquadOrder::Assault, GameMode::FrontlineSectors) => "CAPTURE SECTORS",
            (SquadOrder::Assault, GameMode::KingOfTheHill) => "CAPTURE HILL",
            (SquadOrder::Flank, _) => "FLANK ROUTE",
            (SquadOrder::Defend, GameMode::IntelCtf) => "DEFEND BASE",
            (SquadOrder::Defend, GameMode::FrontlineSectors) => "DEFEND SECTORS",
            (SquadOrder::Defend, GameMode::KingOfTheHill) => "DEFEND HILL",
            (SquadOrder::Follow, _) => "FOLLOW & FORTIFY",
        }
    }
    pub fn next(self) -> Self {
        match self {
            SquadOrder::Assault => SquadOrder::Flank,
            SquadOrder::Flank => SquadOrder::Defend,
            SquadOrder::Defend => SquadOrder::Follow,
            SquadOrder::Follow => SquadOrder::Assault,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EngineeringJob {
    None,
    RepairBridge { y: i32, dir_x: i32, deck_z: i32, attempts: u8 },
    BuildBunker { origin: IVec3, face_x: i32, step: u8 },
    BuildSniperTower { origin: IVec3, face_x: i32, step: u8 },
    DigFoxhole { origin: IVec3, face_x: i32, step: u8 },
    DigTrench { origin: IVec3, face_x: i32, dir_y: i32, step: u8, length: u8 },
    DigApproachSap { origin: IVec3, face_x: i32, side_y: i32, step: u8, length: u8 },
    PatchFort { origin: IVec3, step: u8 },
    DigTunnel { origin: IVec3, dir_x: i32, step: u8, max_steps: u8 },
}

pub struct BotState {
    pub think_timer: f32,
    pub build_cd: f32,
    pub strafe_dir: f32,
    pub strafe_timer: f32,
    pub target_id: Option<usize>,
    pub last_seen_pos: Option<Vec3>,
    pub memory_timer: f32,
    pub alert_pos: Option<Vec3>,
    pub alert_timer: f32,
    pub reaction_timer: f32,
    pub burst_timer: f32,
    pub burst_cooldown: f32,
    pub squad: SquadKind,
    pub personality: BotPersonality,
    pub job: EngineeringJob,
    pub job_timer: f32,
    pub goal: Vec3,
    // Human-like combat psychology & movement variation
    pub suppression: f32,
    pub suppress_timer: f32,
    pub suppress_target: Option<Vec3>,
    pub scan_phase: f32,
    pub scan_offset: f32,
    pub courage: f32,
    pub crouch_peek_timer: f32,
    pub crouch_peeking: bool,
    pub flinch_aim_err: Vec3,
    pub acquire_bloom: f32,
    pub fire_heat: f32,
    pub parapet_threat_pos: Option<Vec3>,
    pub parapet_hold_timer: f32,
    // Persistent multilayer A* route
    pub path: Vec<NavNode>,
    pub path_cursor: usize,
    pub path_chunk_revs: Vec<(usize, u32)>,
    pub replan_cd: f32,
    pub path_goal: Vec3,
    // 3-stage voxel unstuck state
    pub stuck_anchor: Vec3,
    pub stuck_timer: f32,
    pub unstuck_stage: u8,
    pub unstuck_dir: f32,
    pub unstuck_timer: f32,
    // Cover-seeking during combat/reload
    pub cover_goal: Option<NavNode>,
    pub cover_timer: f32,
    pub tnt_retreat_pos: Option<Vec3>,
    pub tnt_retreat_timer: f32,
    pub vision_cd: f32,
    pub overwatch_rank: u8,
    pub flank_wp_reached: bool,
    pub rng: StdRng,
}

impl BotState {
    pub fn new(seed: u64, squad: SquadKind, role: BotRole) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let personality = match role {
            BotRole::Sapper => if rng.gen_bool(0.68) { BotPersonality::Builder } else { BotPersonality::Tactical },
            BotRole::Breacher => if rng.gen_bool(0.65) { BotPersonality::Aggressive } else { BotPersonality::Tactical },
            BotRole::Defender => if rng.gen_bool(0.55) { BotPersonality::Cautious } else { BotPersonality::Builder },
            BotRole::Rifleman => match rng.gen_range(0..4) {
                0 => BotPersonality::Aggressive,
                1 => BotPersonality::Tactical,
                2 => BotPersonality::Builder,
                _ => BotPersonality::Cautious,
            },
        };
        let scan_phase = rng.gen_range(0.0..std::f32::consts::TAU);
        let courage = rng.gen_range(0.35..0.95);
        Self {
            think_timer: rng.gen_range(0.08..0.28),
            build_cd: rng.gen_range(2.2..5.5),
            strafe_dir: if rng.gen_bool(0.5) { 1.0 } else { -1.0 },
            strafe_timer: rng.gen_range(0.8..1.8),
            target_id: None,
            last_seen_pos: None,
            memory_timer: 0.0,
            alert_pos: None,
            alert_timer: 0.0,
            reaction_timer: 0.0,
            burst_timer: 0.0,
            burst_cooldown: 0.0,
            squad,
            personality,
            job: EngineeringJob::None,
            job_timer: 0.0,
            goal: Vec3::new(256.5, 6.0, 256.5),
            suppression: 0.0,
            suppress_timer: 0.0,
            suppress_target: None,
            scan_phase,
            scan_offset: 0.0,
            courage,
            crouch_peek_timer: rng.gen_range(0.9..2.2),
            crouch_peeking: false,
            flinch_aim_err: Vec3::ZERO,
            acquire_bloom: 0.0,
            fire_heat: 0.0,
            parapet_threat_pos: None,
            parapet_hold_timer: 0.0,
            path: Vec::new(),
            path_cursor: 0,
            path_chunk_revs: Vec::new(),
            replan_cd: 0.0,
            path_goal: Vec3::ZERO,
            stuck_anchor: Vec3::ZERO,
            stuck_timer: 0.0,
            unstuck_stage: 0,
            unstuck_dir: 1.0,
            unstuck_timer: 0.0,
            cover_goal: None,
            cover_timer: 0.0,
            tnt_retreat_pos: None,
            tnt_retreat_timer: 0.0,
            vision_cd: ((seed % 3) as f32) * 0.025,
            overwatch_rank: 0,
            flank_wp_reached: false,
            rng,
        }
    }

    pub fn reset_on_respawn(&mut self, spawn_pos: Vec3) {
        self.target_id = None;
        self.last_seen_pos = None;
        self.memory_timer = 0.0;
        self.alert_pos = None;
        self.alert_timer = 0.0;
        self.reaction_timer = 0.0;
        self.burst_timer = 0.0;
        self.burst_cooldown = 0.0;
        self.job = EngineeringJob::None;
        self.job_timer = 0.0;
        self.suppression = 0.0;
        self.suppress_timer = 0.0;
        self.suppress_target = None;
        self.flinch_aim_err = Vec3::ZERO;
        self.acquire_bloom = 0.0;
        self.fire_heat = 0.0;
        self.parapet_threat_pos = None;
        self.parapet_hold_timer = 0.0;
        self.crouch_peeking = false;
        self.path.clear();
        self.path_cursor = 0;
        self.path_chunk_revs.clear();
        self.replan_cd = 0.0;
        self.stuck_anchor = spawn_pos;
        self.stuck_timer = 0.0;
        self.unstuck_stage = 0;
        self.unstuck_timer = 0.0;
        self.cover_goal = None;
        self.cover_timer = 0.0;
        self.tnt_retreat_pos = None;
        self.tnt_retreat_timer = 0.0;
        self.flank_wp_reached = false;
    }
}

/// Dynamically picks the lowest-ID alive Sapper (or Builder) on `team` who is not carrying intel.
fn is_team_bridge_repairer(world: &GameWorld, id: usize, team: Team) -> bool {
    let mut best: Option<usize> = None;
    for e in &world.entities[1..] {
        if !e.alive || e.team != team || e.blocks < 6 {
            continue;
        }
        if world.intels.iter().any(|it| it.carrier_id == Some(e.id)) {
            continue;
        }
        if e.bot_role == BotRole::Sapper {
            best = Some(e.id);
            break;
        }
    }
    if best.is_none() {
        for e in &world.entities[1..] {
            if !e.alive || e.team != team || e.blocks < 6 {
                continue;
            }
            if world.intels.iter().any(|it| it.carrier_id == Some(e.id)) {
                continue;
            }
            if let Some(ref b) = e.bot {
                if b.personality == BotPersonality::Builder {
                    best = Some(e.id);
                    break;
                }
            }
        }
    }
    best == Some(id)
}

fn would_hit_ally(world: &GameWorld, shooter_id: usize, team: Team, eye: Vec3, dir: Vec3, dist: f32) -> bool {
    for other in &world.entities {
        if !other.alive || other.id == shooter_id || other.team != team {
            continue;
        }
        let to_o = (other.body.pos + Vec3::Y * 1.2) - eye;
        let proj = to_o.dot(dir);
        if proj > 0.5 && proj < dist - 0.6 {
            let perp2 = (to_o - dir * proj).length_squared();
            if perp2 < 0.72 * 0.72 {
                return true;
            }
        }
    }
    false
}

/// Returns true when a soldier has genuine parapet cover directly along the threat line:
/// crouching eye (`+1.42m`) is shielded within `1.65m`, while standing eye (`+2.25m`) has a clear firing slit.
/// Works accurately inside AI-dug 1-deep trenches with 1-high parapets and rejects curbs, slopes, 3-high walls,
/// and diagonal non-occluding blocks.
pub fn has_front_parapet_cover(map: &crate::vxl::VoxelMap, pos: Vec3, threat_pos: Vec3) -> bool {
    let dx = threat_pos.x - pos.x;
    let dz = threat_pos.z - pos.z;
    let hdist = dx.hypot(dz);
    if hdist < 1.5 {
        return false;
    }
    let dir_h = Vec3::new(dx / hdist, 0.0, dz / hdist);
    let crouch_eye = pos + Vec3::Y * EYE_CROUCH;
    let stand_eye = pos + Vec3::Y * EYE_STAND;
    if map.raycast(crouch_eye, dir_h, 1.65).is_none() {
        return false;
    }
    if map.raycast(stand_eye, dir_h, 2.8).is_some() {
        return false;
    }
    let threat_aim = threat_pos + Vec3::Y * 1.1;
    let to_t = threat_aim - stand_eye;
    let t_len = to_t.length();
    if t_len > 0.25 {
        if map.raycast(stand_eye, to_t / t_len, t_len.min(2.0)).is_some() {
            return false;
        }
    }
    true
}

/// Predicts final grenade detonation position using the exact physics of `GameWorld::tick_grenades`.
pub fn predict_frag_detonation(
    map: &crate::vxl::VoxelMap,
    eye: Vec3,
    yaw: f32,
    pitch: f32,
    body_vel: Vec3,
    fuse: f32,
) -> Vec3 {
    let dir = GameWorld::look_dir(yaw, pitch);
    let mut gp = eye + dir * 0.65;
    let mut gv = dir * 21.0 + Vec3::Y * 5.8 + body_vel * 0.25;
    let mut rem = fuse.max(0.05);
    let step_dt = 1.0 / 30.0;
    while rem > 0.0 {
        let dt = rem.min(step_dt);
        rem -= dt;
        gv.y -= 26.0 * dt;
        let next = gp + gv * dt;
        let seg = next - gp;
        let d = seg.length();
        if d > 0.001 {
            if let Some(hit) = map.raycast(gp, seg / d, d) {
                let refl = gv - 2.0 * gv.dot(hit.normal) * hit.normal;
                gv = refl * 0.44;
                gp += hit.normal * 0.16;
            } else {
                gp = next;
            }
        }
    }
    gp
}

fn engineering_job_timeout(job: EngineeringJob) -> f32 {
    match job {
        EngineeringJob::RepairBridge { .. } => 14.0,
        EngineeringJob::DigTrench { .. } => 12.0,
        EngineeringJob::DigApproachSap { .. } => 11.0,
        _ => 9.0,
    }
}

pub fn target_threat_score(
    d2: f32,
    other: &crate::sim::world::Entity,
    is_enemy_carrier: bool,
    my_weapon: WeaponKind,
    on_objective: bool,
    is_prev_target: bool,
    is_spotted: bool,
) -> f32 {
    let mut mul = 1.0f32;
    if is_enemy_carrier {
        mul *= 0.45;
    }
    if other.cooking_grenade || other.tool == ToolSlot::Satchel {
        mul *= 0.62;
    }
    if is_spotted {
        mul *= 0.65;
    }
    if other.hp <= 35.0 {
        mul *= 0.72;
    }
    if matches!(other.weapon, WeaponKind::Sniper | WeaponKind::Lmg)
        && matches!(my_weapon, WeaponKind::Sniper | WeaponKind::Rifle | WeaponKind::Lmg)
    {
        mul *= 0.78;
    }
    if on_objective {
        mul *= 0.80;
    }
    if is_prev_target {
        mul *= 0.90;
    }
    d2 * mul.max(0.28)
}

fn find_nearest_eligible_crate(crates: &[crate::sim::world::SupplyCrate], team: Team, pos: Vec3, home_tent: Vec3) -> Option<Vec3> {
    let tent_d2 = pos.distance_squared(home_tent);
    crates.iter()
        .filter(|c| c.team == team && c.uses_left > 0)
        .map(|c| (c.pos.distance_squared(pos), c.pos))
        .filter(|(d2, _)| *d2 < 30.0 * 30.0 && *d2 < tent_d2)
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, cp)| cp)
}

fn follow_path(world: &mut GameWorld, id: usize, goal: Vec3, avoid_danger: bool, dt: f32) -> (f32, f32, bool, bool) {
    let pos = world.entities[id].body.pos;
    let yaw = world.entities[id].yaw;

    let (need_replan, mut cursor, next_node_opt) = {
        let bot = world.entities[id].bot.as_mut().unwrap();
        bot.replan_cd = (bot.replan_cd - dt).max(0.0);
        let invalid = !bot.path.is_empty() && !world.nav.route_valid(&bot.path_chunk_revs);
        let goal_moved = bot.path_goal.distance(goal) > 6.5;
        let done = bot.path_cursor >= bot.path.len();
        let need = invalid || ((bot.path.is_empty() || goal_moved || done) && bot.replan_cd <= 0.0);
        let next = bot.path.get(bot.path_cursor).copied();
        (need, bot.path_cursor, next)
    };

    if need_replan && world.nav.can_search() {
        if let Some(res) = world.nav.request_path(pos, goal, avoid_danger) {
            let bot = world.entities[id].bot.as_mut().unwrap();
            bot.path = res.nodes;
            bot.path_chunk_revs = res.chunk_revs;
            bot.path_cursor = if bot.path.len() > 1 { 1 } else { 0 };
            bot.path_goal = goal;
            bot.replan_cd = if res.reached { 0.85 } else { 0.45 };
            cursor = bot.path_cursor;
        } else {
            world.entities[id].bot.as_mut().unwrap().replan_cd = 0.25;
        }
    }

    let mut target_node = next_node_opt;
    {
        let bot = world.entities[id].bot.as_mut().unwrap();
        while cursor < bot.path.len() {
            let wp = bot.path[cursor].feet();
            let hd = (wp.x - pos.x).hypot(wp.z - pos.z);
            let vd = (wp.y - pos.y).abs();
            if hd < 0.78 && vd < 1.6 {
                cursor += 1;
                bot.path_cursor = cursor;
            } else {
                target_node = Some(bot.path[cursor]);
                break;
            }
        }
    }

    if let Some(node) = target_node {
        let wp = node.feet();
        let crouch = !world.nav.grid.is_standable(node) && world.nav.grid.is_crouchable(node);
        let (fwd, right, mut jump) = steer_toward_point(&world.map, pos, wp, yaw);
        if wp.y - pos.y > 0.65 && wp.y - pos.y <= 1.25 {
            jump = true;
        }
        (fwd, right, jump, crouch)
    } else {
        let (fwd, right, jump) = steer_toward_point(&world.map, pos, goal, yaw);
        (fwd, right, jump, false)
    }
}

/// Computes voxel blueprint block coordinate for each engineering job step.
fn execute_engineering_job(world: &mut GameWorld, id: usize, job: EngineeringJob, team: Team, pos: Vec3) -> (bool, Option<EngineeringJob>) {
    let sandbag_col = [162, 146, 104];
    let timber_col = [116, 84, 52];
    let dirt_col = [104, 80, 54];
    let build_mode = world.config.ai_building;
    if build_mode == AiBuildIntensity::Off {
        return (false, Some(EngineeringJob::None));
    }
    if !world.config.ai_trenches
        && matches!(
            job,
            EngineeringJob::DigTrench { .. }
                | EngineeringJob::DigApproachSap { .. }
                | EngineeringJob::DigFoxhole { .. }
                | EngineeringJob::DigTunnel { .. }
        )
    {
        return (false, Some(EngineeringJob::None));
    }
    // Wait cleanly while tool cooldown is active so blueprints NEVER skip blocks or abort early!
    if world.entities[id].fire_cd > 0.0 {
        return (true, None);
    }

    match job {
        EngineeringJob::None => (false, None),
        EngineeringJob::RepairBridge { y, dir_x, deck_z, attempts } => {
            let Some(bb) = world.nav.grid.bridges.iter().find(|b| b.y == y).copied() else {
                return (false, Some(EngineeringJob::None));
            };
            if bb.intact || attempts >= 18 {
                world.entities[id].bot.as_mut().unwrap().build_cd = 12.0;
                return (false, Some(EngineeringJob::None));
            }
            let gap_x = if dir_x > 0 { bb.broken_x_west } else { bb.broken_x_east };
            let Some(gx) = gap_x else {
                return (false, Some(EngineeringJob::None));
            };
            let deck_y = (MAP_H as i32 - deck_z) as f32;
            let stand_x = gx - dir_x;
            // Cancel if repairer fell down into water below bridge deck
            if pos.y < deck_y - 2.8 {
                world.entities[id].bot.as_mut().unwrap().build_cd = 8.0;
                return (false, Some(EngineeringJob::None));
            }
            if (pos.x - (stand_x as f32 + 0.5)).hypot(pos.z - (y as f32 + 0.5)) < 4.5 && (pos.y - deck_y).abs() < 2.6 {
                let mut all_deck_solid = true;
                for dy in [0, -1, 1] {
                    let v = IVec3::new(gx, y + dy, deck_z);
                    if !world.map.is_solid(v.x, v.y, v.z) {
                        all_deck_solid = false;
                        if world.bot_place_block_at(id, v, timber_col) {
                            return (true, Some(EngineeringJob::RepairBridge { y, dir_x, deck_z, attempts: attempts + 1 }));
                        }
                    }
                }
                // Breach raised obstruction ONLY when all 3 center deck lanes are genuinely solid at deck_z!
                if all_deck_solid {
                    for dy in [0, -1, 1] {
                        for dz in [-2, -1] {
                            let v = IVec3::new(gx, y + dy, deck_z + dz);
                            if world.map.is_solid(v.x, v.y, v.z) && world.bot_dig_voxel_at(id, v) {
                                return (true, Some(EngineeringJob::RepairBridge { y, dir_x, deck_z, attempts: attempts + 1 }));
                            }
                        }
                    }
                }
                // Transient failure (cooldown/LOS/range): don't burn attempts; inactivity watchdog cancels if truly stuck.
                return (false, None);
            }
            (false, None)
        }
        EngineeringJob::BuildBunker { origin, face_x, step } => {
            // 5-wide x 2-high crenellated sandbag bunker with firing slits (8 blocks total)
            let offsets: [(i32, i32, i32); 8] = [
                (face_x * 2, -2, -1), (face_x * 2, -1, -1), (face_x * 2, 0, -1), (face_x * 2, 1, -1), (face_x * 2, 2, -1),
                (face_x * 2, -2, -2), (face_x * 2, 0, -2), (face_x * 2, 2, -2),
            ];
            if (step as usize) >= offsets.len() {
                return (false, Some(EngineeringJob::None));
            }
            let (dx, dy, dz) = offsets[step as usize];
            let v = origin + IVec3::new(dx, dy, dz);
            if world.map.is_solid(v.x, v.y, v.z) || world.bot_place_block_at(id, v, sandbag_col) {
                let next_step = step + 1;
                let done = (next_step as usize) >= offsets.len();
                let next = if done {
                    EngineeringJob::None
                } else {
                    EngineeringJob::BuildBunker { origin, face_x, step: next_step }
                };
                return (true, Some(next));
            }
            // Skip permanently obstructed block cleanly
            let next_step = step + 1;
            let next = if (next_step as usize) >= offsets.len() {
                EngineeringJob::None
            } else {
                EngineeringJob::BuildBunker { origin, face_x, step: next_step }
            };
            let _ = team;
            (false, Some(next))
        }
        EngineeringJob::BuildSniperTower { origin, face_x, step } => {
            // Walkable 3-step voxel stairway + complete 2x2 platform + 2-wide front parapet (11 blocks!)
            let parts: [(i32, i32, i32, [u8; 3]); 11] = [
                (-face_x, 0, -1, timber_col),
                (0, 0, -1, timber_col),
                (0, 0, -2, timber_col),
                (face_x, 0, -1, timber_col),
                (face_x, 1, -1, timber_col),
                (face_x, 0, -2, timber_col),
                (face_x, 1, -2, timber_col),
                (face_x * 2, 0, -2, timber_col),
                (face_x * 2, 1, -2, timber_col),
                (face_x * 2, 0, -3, sandbag_col),
                (face_x * 2, 1, -3, sandbag_col),
            ];
            if (step as usize) >= parts.len() {
                return (false, Some(EngineeringJob::None));
            }
            let (dx, dy, dz, col) = parts[step as usize];
            let v = origin + IVec3::new(dx, dy, dz);
            if world.map.is_solid(v.x, v.y, v.z) || world.bot_place_block_at(id, v, col) {
                let next_step = step + 1;
                let next = if (next_step as usize) >= parts.len() {
                    EngineeringJob::None
                } else {
                    EngineeringJob::BuildSniperTower { origin, face_x, step: next_step }
                };
                return (true, Some(next));
            }
            let next_step = step + 1;
            let next = if (next_step as usize) >= parts.len() {
                EngineeringJob::None
            } else {
                EngineeringJob::BuildSniperTower { origin, face_x, step: next_step }
            };
            (false, Some(next))
        }
        EngineeringJob::DigFoxhole { origin, face_x, step } => {
            // 2x2 x 1-deep fighting pit + 2-wide dirt parapet lip on enemy-facing rim
            match step {
                0..=3 => {
                    let (dx, dy) = match step {
                        0 => (0, 0),
                        1 => (0, 1),
                        2 => (face_x, 0),
                        _ => (face_x, 1),
                    };
                    let v = origin + IVec3::new(dx, dy, 0);
                    if !world.map.is_solid(v.x, v.y, v.z) || world.bot_dig_voxel_at(id, v) {
                        return (true, Some(EngineeringJob::DigFoxhole { origin, face_x, step: step + 1 }));
                    }
                    (false, Some(EngineeringJob::DigFoxhole { origin, face_x, step: step + 1 }))
                }
                4..=5 => {
                    let dy = (step - 4) as i32;
                    let v = origin + IVec3::new(face_x * 2, dy, -1);
                    if world.map.is_solid(v.x, v.y, v.z) || world.bot_place_block_at(id, v, dirt_col) {
                        let next = if step == 5 {
                            EngineeringJob::None
                        } else {
                            EngineeringJob::DigFoxhole { origin, face_x, step: step + 1 }
                        };
                        return (true, Some(next));
                    }
                    let next = if step == 5 {
                        EngineeringJob::None
                    } else {
                        EngineeringJob::DigFoxhole { origin, face_x, step: step + 1 }
                    };
                    (false, Some(next))
                }
                _ => (false, Some(EngineeringJob::None)),
            }
        }
        EngineeringJob::DigTrench { origin, face_x, dir_y, step, length } => {
            // 5-block lateral fighting ditch (1-deep auto-step-safe) + enemy-facing parapet & alternating firing slits!
            let total_steps = length.saturating_mul(3);
            if step >= total_steps || origin.z >= 60 || origin.z <= 20 {
                return (false, Some(EngineeringJob::None));
            }
            let k = (step / 3) as i32;
            let sub = step % 3;
            let tx = origin.x;
            let ty = origin.y + dir_y * k;
            let tz = origin.z;
            let cell_pos = Vec3::new(tx as f32 + 0.5, pos.y, ty as f32 + 0.5);
            let next_job = if step + 1 >= total_steps {
                EngineeringJob::None
            } else {
                EngineeringJob::DigTrench { origin, face_x, dir_y, step: step + 1, length }
            };
            // Walk along the trench line before acting on cells outside reach
            if (cell_pos.x - pos.x).hypot(cell_pos.z - pos.z) > 3.9 {
                return (false, None);
            }
            match sub {
                0 => {
                    // Sub-step 0: dig 1-deep floor ditch (and clear any obstructive block directly above floor)
                    let top_clear = IVec3::new(tx, ty, tz - 1);
                    if world.map.is_solid(top_clear.x, top_clear.y, top_clear.z) {
                        if world.bot_dig_voxel_at(id, top_clear) {
                            return (true, None);
                        }
                        return (false, None);
                    }
                    let floor_v = IVec3::new(tx, ty, tz);
                    if !world.map.is_solid(floor_v.x, floor_v.y, floor_v.z) || world.bot_dig_voxel_at(id, floor_v) {
                        (true, Some(next_job))
                    } else {
                        (false, None)
                    }
                }
                1 => {
                    // Sub-step 1: enemy-facing earthen/sandbag parapet wall
                    let pv = IVec3::new(tx + face_x, ty, tz - 1);
                    let col = if k % 2 == 0 { sandbag_col } else { dirt_col };
                    if world.map.is_solid(pv.x, pv.y, pv.z) || world.bot_place_block_at(id, pv, col) {
                        (true, Some(next_job))
                    } else if world.entities[id].blocks == 0 {
                        (false, Some(EngineeringJob::None))
                    } else {
                        (false, None)
                    }
                }
                _ => {
                    // Sub-step 2: alternating firing-slit merlon (leaves k odd open as chest-high firing slits!)
                    if k % 2 == 0 && world.entities[id].blocks >= 6 {
                        let mv = IVec3::new(tx + face_x, ty, tz - 2);
                        if world.map.is_solid(mv.x, mv.y, mv.z) || world.bot_place_block_at(id, mv, sandbag_col) {
                            return (true, Some(next_job));
                        }
                        return (false, None);
                    }
                    (true, Some(next_job))
                }
            }
        }
        EngineeringJob::DigApproachSap { origin, face_x, side_y, step, length } => {
            // Forward 4-block communication sap with 1-high protective side berm!
            let total_steps = length.saturating_mul(2);
            if step >= total_steps || origin.z >= 60 || origin.z <= 20 {
                return (false, Some(EngineeringJob::None));
            }
            let k = (step / 2) as i32;
            let sub = step % 2;
            let tx = origin.x + face_x * k;
            let ty = origin.y;
            let tz = origin.z;
            let cell_pos = Vec3::new(tx as f32 + 0.5, pos.y, ty as f32 + 0.5);
            if (cell_pos.x - pos.x).hypot(cell_pos.z - pos.z) > 3.9 {
                return (false, None);
            }
            let next_job = if step + 1 >= total_steps {
                EngineeringJob::None
            } else {
                EngineeringJob::DigApproachSap { origin, face_x, side_y, step: step + 1, length }
            };
            if sub == 0 {
                let (pb_x0, pb_x1, pb_y0, pb_y1) = world.meta.play_bounds;
                let min_x = (pb_x0 + 14).max(24);
                let max_x = (pb_x1 - 14).min(488);
                let min_y = (pb_y0 + 14).max(24);
                let max_y = (pb_y1 - 14).min(488);
                if tx <= min_x || tx >= max_x || ty <= min_y || ty >= max_y {
                    return (false, Some(EngineeringJob::None));
                }
                let near_bridge = !world.nav.grid.bridges.is_empty()
                    && world.nav.grid.bridges.iter().any(|b| (ty - b.y).abs() <= 6 && tx > 224 && tx < 288);
                if near_bridge || !world.map.is_solid(tx, ty, tz + 1) {
                    return (false, Some(EngineeringJob::None));
                }
                let top_clear = IVec3::new(tx, ty, tz - 1);
                if world.map.is_solid(top_clear.x, top_clear.y, top_clear.z) {
                    if world.bot_dig_voxel_at(id, top_clear) {
                        return (true, None);
                    }
                    return (false, None);
                }
                let floor_v = IVec3::new(tx, ty, tz);
                if !world.map.is_solid(floor_v.x, floor_v.y, floor_v.z) || world.bot_dig_voxel_at(id, floor_v) {
                    (true, Some(next_job))
                } else {
                    (false, None)
                }
            } else {
                let by = ty + side_y;
                let (pb_x0, pb_x1, pb_y0, pb_y1) = world.meta.play_bounds;
                let min_x = (pb_x0 + 14).max(24);
                let max_x = (pb_x1 - 14).min(488);
                let min_y = (pb_y0 + 14).max(24);
                let max_y = (pb_y1 - 14).min(488);
                if tx <= min_x || tx >= max_x || by <= min_y || by >= max_y {
                    return (false, Some(EngineeringJob::None));
                }
                let near_bridge = !world.nav.grid.bridges.is_empty()
                    && world.nav.grid.bridges.iter().any(|b| (by - b.y).abs() <= 6 && tx > 224 && tx < 288);
                if near_bridge || !world.map.is_solid(tx, by, tz) {
                    return (false, Some(EngineeringJob::None));
                }
                let pv = IVec3::new(tx, by, tz - 1);
                let col = if k % 2 == 0 { sandbag_col } else { dirt_col };
                if world.map.is_solid(pv.x, pv.y, pv.z) || world.bot_place_block_at(id, pv, col) {
                    (true, Some(next_job))
                } else if world.entities[id].blocks == 0 {
                    (false, Some(EngineeringJob::None))
                } else {
                    (false, None)
                }
            }
        }
        EngineeringJob::PatchFort { origin, step } => {
            // Reinforce low chest-high cover blocks around friendly Intel (never sealing cardinal gates!)
            let offsets: [(i32, i32, i32); 4] = [
                (2, -2, -1), (2, 2, -1), (-2, -2, -1), (-2, 2, -1),
            ];
            if (step as usize) >= offsets.len() {
                return (false, Some(EngineeringJob::None));
            }
            let (dx, dy, dz) = offsets[step as usize];
            let v = origin + IVec3::new(dx, dy, dz);
            let fort_col = [132, 126, 114];
            let next = if step + 1 >= offsets.len() as u8 {
                EngineeringJob::None
            } else {
                EngineeringJob::PatchFort { origin, step: step + 1 }
            };
            if world.map.is_solid(v.x, v.y, v.z) || world.bot_place_block_at(id, v, fort_col) {
                (true, Some(next))
            } else {
                (false, Some(next))
            }
        }
        EngineeringJob::DigTunnel { origin, dir_x, step, max_steps } => {
            if step >= max_steps {
                return (false, Some(EngineeringJob::None));
            }
            let tx = origin.x + dir_x * (step as i32 + 1);
            let ty = origin.y;
            let floor_z = origin.z.clamp(12, 61);
            let mut any_solid = false;
            for dz in [1, 2, 3] {
                let v = IVec3::new(tx, ty, floor_z - dz);
                if world.map.is_solid(v.x, v.y, v.z) {
                    any_solid = true;
                    if world.bot_dig_voxel_at(id, v) {
                        return (true, None);
                    }
                }
            }
            // Only advance tunnel shaft step once all 3 vertical voxels are clear (or bail if unreachable!)
            let next = if !any_solid && step + 1 < max_steps {
                EngineeringJob::DigTunnel { origin, dir_x, step: step + 1, max_steps }
            } else {
                EngineeringJob::None
            };
            (false, Some(next))
        }
    }
}

pub fn compute_bot_input(world: &mut GameWorld, id: usize, dt: f32) -> InputState {
    let mut inp = InputState::default();
    let diff = world.difficulty;
    let build_mode = world.config.ai_building;
    let allow_trenches = world.config.ai_trenches;
    let human_aim = world.config.ai_human_aim;
    let allow_nades = world.config.ai_grenades;
    let allow_flank = world.config.ai_flanking;
    let game_mode = world.mode;
    let sim_time = world.time;
    if !allow_trenches {
        let bot = world.entities[id].bot.as_mut().unwrap();
        if matches!(
            bot.job,
            EngineeringJob::DigTrench { .. }
                | EngineeringJob::DigApproachSap { .. }
                | EngineeringJob::DigFoxhole { .. }
                | EngineeringJob::DigTunnel { .. }
        ) {
            bot.job = EngineeringJob::None;
            bot.job_timer = 0.0;
        }
    }

    let (
        pos, team, role, hp, blocks, mag, reserve, grenades, weapon, reloading,
        home_tent, enemy_tent, enemy_intel_pos, has_enemy_intel, friendly_carrier_pos,
        friendly_intel_urgent, enemy_carrier_id,
        player_pos, sq_order, yaw_cur, hit_flinch, player_team, player_choice,
    ) = {
        let e = &world.entities[id];
        let h_tent = if e.team == Team::Blue { world.meta.blue_tent } else { world.meta.green_tent };
        let e_tent = if e.team == Team::Blue { world.meta.green_tent } else { world.meta.blue_tent };
        let e_idx = if e.team == Team::Blue { 1 } else { 0 };
        let ei = &world.intels[e_idx];
        let carrier_pos = if game_mode == GameMode::IntelCtf {
            ei.carrier_id.and_then(|cid| {
                if cid != id && cid < world.entities.len() && world.entities[cid].alive {
                    let cp = world.entities[cid].body.pos;
                    if cp.distance(e.body.pos) < 72.0 { Some(cp) } else { None }
                } else {
                    None
                }
            })
        } else {
            None
        };
        let (fi_urgent, enemy_cid) = if game_mode == GameMode::IntelCtf {
            let f_idx = if e.team == Team::Blue { 0 } else { 1 };
            let fi = &world.intels[f_idx];
            let is_overwatch = e.bot.as_ref().is_some_and(|b| b.squad == SquadKind::CharlieOverwatch);
            let is_defense = e.bot.as_ref().is_some_and(|b| b.squad == SquadKind::DeltaDefense);
            let e_cid = fi.carrier_id.filter(|&cid| cid < world.entities.len() && world.entities[cid].alive);
            let urg = if fi.is_dropped() {
                let max_d = if is_overwatch { 24.0 } else { 48.0 };
                if fi.pos.distance(e.body.pos) < max_d {
                    Some((fi.pos, false))
                } else {
                    None
                }
            } else if let Some(cid) = e_cid {
                let cp = world.entities[cid].body.pos;
                let max_d = if is_overwatch { 24.0 } else if is_defense { f32::INFINITY } else { 52.0 };
                if cp.distance(e.body.pos) < max_d {
                    Some((cp, true))
                } else {
                    None
                }
            } else {
                None
            };
            (urg, e_cid)
        } else {
            (None, None)
        };
        (
            e.body.pos, e.team, e.bot_role, e.hp, e.blocks, e.mag, e.reserve, e.grenades, e.weapon, e.reload_timer > 0.0,
            h_tent, e_tent, ei.pos, game_mode == GameMode::IntelCtf && ei.carrier_id == Some(id), carrier_pos, fi_urgent, enemy_cid,
            world.entities[0].body.pos, world.squad_order, e.yaw, e.hit_flinch,
            world.entities[0].team, world.config.player_team,
        )
    };
    let out_of_ammo = mag == 0 && reserve == 0;
    let listens_to_player = player_choice != PlayerTeamChoice::Spectator && team == player_team;
    let home_intel_pos = if team == Team::Blue { world.meta.blue_intel } else { world.meta.green_intel };

    // ---------- 1. GRENADE & ARTILLERY DODGE REFLEX (sprint away from live incoming blasts!) ----------
    let mut danger_blast: Option<(Vec3, &'static str)> = None;
    let mut danger_d2 = 8.5f32 * 8.5f32;
    for g in &world.grenades {
        // Smoke canisters are harmless visual cover — never run away from them!
        if g.is_smoke {
            continue;
        }
        // Don't dodge own freshly thrown 2.2s grenade!
        if g.owner_id == id && g.fuse > 1.35 {
            continue;
        }
        let d2 = g.pos.distance_squared(pos);
        if d2 < danger_d2 {
            danger_d2 = d2;
            danger_blast = Some((g.pos, "GRENADE! GET BACK!"));
        }
    }
    if danger_blast.is_none() {
        for s in &world.artillery_strikes {
            // Friendly-fire-safe barrages don't force teammates to abandon pushes!
            if s.team == team && s.owner_id != id {
                continue;
            }
            let dx = pos.x - s.target.x;
            let dz = pos.z - s.target.z;
            if dx * dx + dz * dz < 14.0 * 14.0 {
                danger_blast = Some((s.target, "INCOMING ARTILLERY! SCATTER!"));
                break;
            }
        }
    }
    if let Some((gp, alert_msg)) = danger_blast {
        {
            let bot = world.entities[id].bot.as_mut().unwrap();
            bot.suppression = (bot.suppression - dt * 0.22).max(0.0);
            bot.fire_heat = (bot.fire_heat - dt * 0.32).max(0.0);
            bot.parapet_hold_timer = (bot.parapet_hold_timer - dt).max(0.0);
            if bot.parapet_hold_timer <= 0.0 {
                bot.parapet_threat_pos = None;
            }
            bot.reaction_timer = (bot.reaction_timer - dt).max(0.0);
            bot.memory_timer = (bot.memory_timer - dt).max(0.0);
            bot.alert_timer = (bot.alert_timer - dt).max(0.0);
            bot.build_cd = (bot.build_cd - dt).max(0.0);
            bot.vision_cd = (bot.vision_cd - dt).max(0.0);
            if !matches!(bot.job, EngineeringJob::None) {
                bot.job_timer += dt;
                let max_job_dur = engineering_job_timeout(bot.job);
                if bot.job_timer > max_job_dur {
                    bot.job = EngineeringJob::None;
                    bot.job_timer = 0.0;
                    bot.build_cd = 10.0;
                }
            }
        }
        world.push_radio_from(id, alert_msg);
        let raw_away = Vec3::new(pos.x - gp.x, 0.0, pos.z - gp.z);
        let away = if raw_away.length_squared() < 0.01 { Vec3::X } else { raw_away.normalize() };
        let dodge_goal = pos + away * 12.0;
        let (fwd, right, jump) = steer_toward_point(&world.map, pos, dodge_goal, yaw_cur);
        inp.forward = fwd;
        inp.right = right;
        inp.jump_just_pressed = jump;
        inp.sprint = true;
        return inp;
    }

    // Update timers, bridge-repair assignment, blueprints, & 4-squad tactical goals
    let broken_bridge = world.nav.grid.bridges.iter().find(|b| !b.intact).copied();
    let is_repairer = broken_bridge.is_some() && !has_enemy_intel && is_team_bridge_repairer(world, id, team);
    let carrier_return_pos = world.carrier_return_target(team, pos);
    let team_ord = id.saturating_sub(1) / 2;
    let flank_bridge_y = {
        let flank_count = world.nav.grid.bridges.iter().filter(|b| b.intact && (b.y - 256).abs() > 10).count();
        if flank_count > 0 {
            world.nav.grid.bridges.iter()
                .filter(|b| b.intact && (b.y - 256).abs() > 10)
                .nth(team_ord % flank_count)
                .map(|b| b.y as f32)
                .unwrap_or_else(|| pick_best_bridge_y(&world.nav.grid, pos))
        } else {
            pick_best_bridge_y(&world.nav.grid, pos)
        }
    };
    let sectors_snap = [
        (world.sectors[0].pos, world.sectors[0].owner, world.sectors[0].progress),
        (world.sectors[1].pos, world.sectors[1].owner, world.sectors[1].progress),
        (world.sectors[2].pos, world.sectors[2].owner, world.sectors[2].progress),
    ];
    let enemy_intel_idx = if team == Team::Blue { 1 } else { 0 };
    let enemy_intel_carrier_is_none = world.intels[enemy_intel_idx].carrier_id.is_none();
    let near_urgent_objective = match game_mode {
        GameMode::FrontlineSectors => sectors_snap.iter().any(|(p, own, _)| {
            *own != Some(team) && (p.x - pos.x).hypot(p.z - pos.z) < 22.0 && (p.y - pos.y).abs() < 3.8
        }),
        GameMode::KingOfTheHill => {
            sectors_snap[1].1 != Some(team)
                && (sectors_snap[1].0.x - pos.x).hypot(sectors_snap[1].0.z - pos.z) < 24.0
                && (sectors_snap[1].0.y - pos.y).abs() < 3.8
        }
        GameMode::IntelCtf => {
            (enemy_intel_carrier_is_none && (enemy_intel_pos.x - pos.x).hypot(enemy_intel_pos.z - pos.z) < 24.0 && (enemy_intel_pos.y - pos.y).abs() < 4.5)
                || friendly_intel_urgent.is_some_and(|(fp, _)| (fp.x - pos.x).hypot(fp.z - pos.z) < 24.0 && (fp.y - pos.y).abs() < 4.5)
        }
    };
    let has_bridges = !world.nav.grid.bridges.is_empty();

    // Buddy rally: find nearest living teammate slightly ahead pushing toward enemy (respects ai_flanking!)
    let buddy_pos = if allow_flank && id % 3 == 0 && !has_enemy_intel {
        let mut best_bp: Option<(f32, Vec3)> = None;
        for o in &world.entities[1..] {
            if o.alive && o.id != id && o.team == team {
                let d = o.body.pos.distance(pos);
                let ahead = if team == Team::Blue { o.body.pos.x > pos.x + 2.0 } else { o.body.pos.x < pos.x - 2.0 };
                if d > 5.0 && d < 22.0 && ahead {
                    match best_bp {
                        None => best_bp = Some((d, o.body.pos)),
                        Some((bd, _)) if d < bd => best_bp = Some((d, o.body.pos)),
                        _ => {}
                    }
                }
            }
        }
        best_bp.map(|(_, p)| p)
    } else {
        None
    };

    let mut radio_msg: Option<String> = None;
    let (
        prev_tid, mut goal, squad, personality, job, strafe_dir, alert_pos,
        suppression, scan_phase, scan_offset, crouch_peeking, flinch_err,
        suppress_target, suppress_timer, last_seen_pos, memory_timer, unstuck_active,
        parapet_threat_pos, parapet_hold_timer,
    ) = {
        let bot = world.entities[id].bot.as_mut().unwrap();
        bot.think_timer -= dt;
        bot.build_cd = (bot.build_cd - dt).max(0.0);
        bot.strafe_timer -= dt;
        bot.memory_timer = (bot.memory_timer - dt).max(0.0);
        bot.alert_timer = (bot.alert_timer - dt).max(0.0);
        bot.reaction_timer = (bot.reaction_timer - dt).max(0.0);
        bot.burst_cooldown = (bot.burst_cooldown - dt).max(0.0);
        bot.cover_timer = (bot.cover_timer - dt).max(0.0);
        bot.unstuck_timer = (bot.unstuck_timer - dt).max(0.0);
        bot.suppress_timer = (bot.suppress_timer - dt).max(0.0);
        bot.vision_cd = (bot.vision_cd - dt).max(0.0);
        if matches!(bot.job, EngineeringJob::None) {
            bot.job_timer = 0.0;
        } else {
            bot.job_timer += dt;
            let max_job_dur = engineering_job_timeout(bot.job);
            if bot.job_timer > max_job_dur {
                bot.job = EngineeringJob::None;
                bot.job_timer = 0.0;
                bot.build_cd = 10.0;
            }
        }
        bot.suppression = (bot.suppression - dt * 0.22).max(0.0);
        bot.acquire_bloom = (bot.acquire_bloom - dt * 1.15).max(0.0);
        bot.fire_heat = (bot.fire_heat - dt * 0.32).max(0.0);
        bot.parapet_hold_timer = (bot.parapet_hold_timer - dt).max(0.0);
        if bot.parapet_hold_timer <= 0.0 {
            bot.parapet_threat_pos = None;
        }
        bot.flinch_aim_err *= (1.0 - dt * 5.0).max(0.0);
        bot.crouch_peek_timer -= dt;
        if bot.crouch_peek_timer <= 0.0 {
            bot.crouch_peeking = !bot.crouch_peeking;
            bot.crouch_peek_timer = if bot.crouch_peeking { bot.rng.gen_range(0.55..1.1) } else { bot.rng.gen_range(1.1..2.3) };
        }
        if bot.memory_timer <= 0.0 { bot.last_seen_pos = None; }
        if bot.alert_timer <= 0.0 { bot.alert_pos = None; }
        if bot.cover_timer <= 0.0 { bot.cover_goal = None; }
        if bot.suppress_timer <= 0.0 { bot.suppress_target = None; }
        if bot.strafe_timer <= 0.0 {
            bot.strafe_dir = if bot.rng.gen_bool(0.5) { 1.0 } else { -1.0 };
            bot.strafe_timer = bot.rng.gen_range(0.75..1.85);
            bot.scan_offset = bot.rng.gen_range(-0.42..0.42);
        }

        // Dynamic Blueprint & Trench Job Selection (respects MatchConfig::ai_building & ai_trenches!)
        let ctf_push_only = game_mode == GameMode::IntelCtf
            && bot.squad != SquadKind::DeltaDefense
            && role != BotRole::Sapper;
        let can_build_role = !ctf_push_only && match build_mode {
            AiBuildIntensity::Off => false,
            AiBuildIntensity::Normal => role == BotRole::Sapper || bot.personality == BotPersonality::Builder,
            AiBuildIntensity::Heavy => !has_enemy_intel,
        };
        let can_dig_trench = build_mode != AiBuildIntensity::Off
            && allow_trenches
            && !has_enemy_intel
            && !ctf_push_only
            && matches!(role, BotRole::Sapper | BotRole::Rifleman | BotRole::Defender);
        if let Some(bb) = broken_bridge {
            if is_repairer && !has_enemy_intel && blocks >= 6 && build_mode != AiBuildIntensity::Off && bot.build_cd <= 0.0 {
                if !matches!(bot.job, EngineeringJob::RepairBridge { .. }) {
                    let dir_x = if team == Team::Blue { 1 } else { -1 };
                    bot.job = EngineeringJob::RepairBridge { y: bb.y, dir_x, deck_z: bb.deck_z, attempts: 0 };
                    bot.job_timer = 0.0;
                    radio_msg = Some(format!("REPAIRING BRIDGE AT {}!", GameWorld::grid_coord(Vec3::new(256.0, 6.0, bb.y as f32))));
                }
            }
        } else if matches!(bot.job, EngineeringJob::RepairBridge { .. }) {
            bot.job = EngineeringJob::None;
            bot.job_timer = 0.0;
        }
        if has_enemy_intel && !matches!(bot.job, EngineeringJob::None) {
            bot.job = EngineeringJob::None;
            bot.job_timer = 0.0;
        }
        // Suspend nonessential trench/barricade jobs when an uncaptured/contested objective is right nearby!
        if near_urgent_objective
            && !matches!(bot.job, EngineeringJob::None | EngineeringJob::RepairBridge { .. } | EngineeringJob::PatchFort { .. })
        {
            bot.job = EngineeringJob::None;
            bot.job_timer = 0.0;
        }

        let (pb_x0, pb_x1, pb_y0, pb_y1) = world.meta.play_bounds;
        let b_min_x = (pb_x0 + 14).max(24);
        let b_max_x = (pb_x1 - 14).min(488);
        let b_min_y = (pb_y0 + 14).max(24);
        let b_max_y = (pb_y1 - 14).min(488);

        if matches!(bot.job, EngineeringJob::None)
            && !near_urgent_objective
            && (can_build_role || can_dig_trench)
            && bot.build_cd <= 0.0
            && !has_enemy_intel
            && blocks >= 10
            && pos.x > b_min_x as f32 && pos.x < b_max_x as f32
            && pos.z > b_min_y as f32 && pos.z < b_max_y as f32
            && pos.y > 2.2
        {
            let face_x = if (enemy_tent.x - pos.x) >= 0.0 { 1 } else { -1 };
            let gz = world.map.surface_z(pos.x.floor() as i32, pos.z.floor() as i32);
            let feet_z = (MAP_H as i32 - pos.y.round() as i32).clamp(6, 61);
            let origin = IVec3::new(pos.x.floor() as i32, pos.z.floor() as i32, gz);
            let on_bridge = has_bridges && world.nav.grid.bridges.iter().any(|b| (pos.z as i32 - b.y).abs() <= 5 && pos.x > 224.0 && pos.x < 288.0);
            let on_surface_layer = (feet_z - gz).abs() <= 1;
            let roof_overhead = world.map.is_solid(origin.x, origin.y, (feet_z - 3).max(0))
                || world.map.is_solid(origin.x, origin.y, (feet_z - 4).max(0))
                || world.map.is_solid(origin.x, origin.y, (gz - 3).max(0));
            if on_surface_layer && !on_bridge && !roof_overhead && gz < 60 && gz > 20 {
                let cd_range = if build_mode == AiBuildIntensity::Heavy { 2.5..5.2 } else { 6.8..12.5 };
                bot.build_cd = bot.rng.gen_range(cd_range);
                let gstr = GameWorld::grid_coord(pos);
                let roll = bot.rng.gen_range(0..10);
                if pos.distance(home_intel_pos) < 5.2 && role == BotRole::Sapper && can_build_role {
                    let igz = world.map.surface_z(home_intel_pos.x.floor() as i32, home_intel_pos.z.floor() as i32);
                    let io = IVec3::new(home_intel_pos.x.floor() as i32, home_intel_pos.z.floor() as i32, igz);
                    bot.job = EngineeringJob::PatchFort { origin: io, step: 0 };
                    radio_msg = Some(format!("FORTIFYING INTEL AT {}!", GameWorld::grid_coord(home_intel_pos)));
                } else if pos.distance(home_tent) > 14.0 && pos.distance(enemy_tent) > 14.0 {
                    let dir_cands = if bot.rng.gen_bool(0.5) { [1i32, -1] } else { [-1i32, 1] };
                    let mut trench_plan: Option<(i32, u8)> = None;
                    for &t_len in &[5u8, 3u8] {
                        if let Some(dy) = dir_cands.into_iter().find(|&dy| {
                            (0..t_len as i32).all(|k| {
                                let ty = origin.y + dy * k;
                                let cell_gz = world.map.surface_z(origin.x, ty);
                                let near_bridge = has_bridges && world.nav.grid.bridges.iter().any(|b| (ty - b.y).abs() <= 6 && origin.x > 224 && origin.x < 288);
                                origin.x > b_min_x && origin.x < b_max_x && ty > b_min_y && ty < b_max_y
                                    && !near_bridge
                                    && cell_gz < 60 && cell_gz == gz
                                    && world.map.is_solid(origin.x, ty, gz)
                                    && world.map.is_solid(origin.x, ty, gz + 1)
                                    && world.map.is_solid(origin.x + face_x, ty, gz)
                                    && !world.map.is_solid(origin.x, ty, (gz - 3).max(0))
                                    && !world.map.is_solid(origin.x + 1, ty, gz - 1)
                                    && !world.map.is_solid(origin.x - 1, ty, gz - 1)
                                    && !world.map.is_solid(origin.x, ty + 1, gz - 1)
                                    && !world.map.is_solid(origin.x, ty - 1, gz - 1)
                            })
                        }) {
                            trench_plan = Some((dy, t_len));
                            break;
                        }
                    }
                    let sap_center_ok = (0..4i32).all(|k| {
                        let tx = origin.x + face_x * k;
                        let cell_gz = world.map.surface_z(tx, origin.y);
                        let near_bridge = has_bridges && world.nav.grid.bridges.iter().any(|b| (origin.y - b.y).abs() <= 6 && tx > 224 && tx < 288);
                        tx > (b_min_x + 4) && tx < (b_max_x - 4)
                            && !near_bridge
                            && cell_gz < 60 && cell_gz == gz
                            && world.map.is_solid(tx, origin.y, gz)
                            && world.map.is_solid(tx, origin.y, gz + 1)
                            && !world.map.is_solid(tx, origin.y, (gz - 3).max(0))
                            && !world.map.is_solid(tx + 1, origin.y, gz - 1)
                            && !world.map.is_solid(tx - 1, origin.y, gz - 1)
                            && !world.map.is_solid(tx, origin.y + 1, gz - 1)
                            && !world.map.is_solid(tx, origin.y - 1, gz - 1)
                    });
                    let sap_side_y = if sap_center_ok {
                        let cands = if bot.rng.gen_bool(0.5) { [1i32, -1] } else { [-1i32, 1] };
                        cands.into_iter().find(|&sy| {
                            let by = origin.y + sy;
                            by > (b_min_y + 4) && by < (b_max_y - 4) && (0..4i32).all(|k| {
                                let tx = origin.x + face_x * k;
                                let berm_gz = world.map.surface_z(tx, by);
                                let near_bridge = has_bridges && world.nav.grid.bridges.iter().any(|b| (by - b.y).abs() <= 6 && tx > 224 && tx < 288);
                                !near_bridge
                                    && berm_gz == gz
                                    && world.map.is_solid(tx, by, gz)
                                    && !world.map.is_solid(tx, by, gz - 1)
                                    && !world.map.is_solid(tx, by, gz - 2)
                            })
                        })
                    } else {
                        None
                    };
                    if allow_trenches && can_dig_trench && roll < 4 && trench_plan.is_some() && pos.distance(home_tent) > 6.5 && pos.distance(home_intel_pos) > 5.5 {
                        let (dir_y, t_len) = trench_plan.unwrap();
                        bot.job = EngineeringJob::DigTrench { origin, face_x, dir_y, step: 0, length: t_len };
                        radio_msg = Some(format!("DIGGING TRENCH AT {gstr}!"));
                    } else if allow_trenches && can_dig_trench && roll == 4 && sap_side_y.is_some() && pos.distance(home_tent) > 6.5 && pos.distance(home_intel_pos) > 5.5 {
                        let side_y = sap_side_y.unwrap();
                        bot.job = EngineeringJob::DigApproachSap { origin, face_x, side_y, step: 0, length: 4 };
                        radio_msg = Some(format!("DIGGING APPROACH SAP AT {gstr}!"));
                    } else if can_build_role && bot.squad == SquadKind::CharlieOverwatch && roll < 7 {
                        bot.job = EngineeringJob::BuildSniperTower { origin, face_x, step: 0 };
                        radio_msg = Some(format!("BUILDING WATCHTOWER AT {gstr}!"));
                    } else if allow_trenches && can_build_role && role == BotRole::Sapper && gz <= 55 && roll >= 8 {
                        let feet_z = (MAP_H as i32 - pos.y.round() as i32).clamp(12, 61);
                        let t_origin = IVec3::new(pos.x.floor() as i32, pos.z.floor() as i32, feet_z);
                        bot.job = EngineeringJob::DigTunnel { origin: t_origin, dir_x: face_x, step: 0, max_steps: 6 };
                        radio_msg = Some(format!("DIGGING TUNNEL AT {gstr}!"));
                    } else if can_build_role && (!allow_trenches || roll < 7) {
                        bot.job = EngineeringJob::BuildBunker { origin, face_x, step: 0 };
                        radio_msg = Some(format!("BUILDING BARRICADE AT {gstr}!"));
                    } else if allow_trenches && can_build_role {
                        bot.job = EngineeringJob::DigFoxhole { origin, face_x, step: 0 };
                        radio_msg = Some(format!("DIGGING FOXHOLE AT {gstr}!"));
                    }
                }
            }
        }

        // Tactical goal update (Intel CTF or Frontline Sectors + Command Tent/Supply Crate healing retreat)
        if bot.think_timer <= 0.0 {
            bot.think_timer = bot.rng.gen_range(0.28..0.52);
            let critically_hurt = hp < 32.0 && bot.target_id.is_none();
            let w_stats = weapon.stats();
            let needs_crate = hp < 55.0
                || reserve < w_stats.mag_size.min(w_stats.reserve_max / 2)
                || (role == BotRole::Sapper && blocks < 12);
            let nearest_crate = if needs_crate && !has_enemy_intel {
                find_nearest_eligible_crate(&world.supply_crates, team, pos, home_tent)
            } else {
                None
            };
            let urgent_beats_escort = friendly_intel_urgent.is_some_and(|(fp, is_intercept)| {
                (is_intercept && bot.squad == SquadKind::DeltaDefense)
                    || (!is_intercept && pos.distance(fp) <= 16.0)
            });
            let g = if has_enemy_intel {
                carrier_return_pos
            } else if let Some(cp) = nearest_crate {
                cp
            } else if critically_hurt || out_of_ammo || (role == BotRole::Sapper && blocks < 8) {
                home_tent // Heal/resupply at Command Tent!
            } else if let EngineeringJob::RepairBridge { y, dir_x, deck_z, .. } = bot.job {
                let gx = broken_bridge.and_then(|bb| if dir_x > 0 { bb.broken_x_west } else { bb.broken_x_east }).unwrap_or(256);
                let tx = gx - dir_x * 2;
                let deck_y = (MAP_H as i32 - deck_z) as f32;
                Vec3::new(tx as f32 + 0.5, world.map.ground_world_y_near(tx as f32, y as f32, deck_y), y as f32 + 0.5)
            } else if urgent_beats_escort {
                let (fpos, is_intercept) = friendly_intel_urgent.unwrap();
                if radio_msg.is_none() && bot.goal.distance(fpos) > 10.0 {
                    radio_msg = Some(if is_intercept {
                        "INTERCEPTING ENEMY CARRIER!".to_string()
                    } else {
                        "RECOVERING OUR INTEL!".to_string()
                    });
                }
                let spread = if is_intercept { 3.0 } else { 1.5 };
                fpos + Vec3::new(bot.rng.gen_range(-spread..spread), 0.0, bot.rng.gen_range(-spread..spread))
            } else if let Some(cpos) = friendly_carrier_pos {
                cpos + Vec3::new(bot.rng.gen_range(-4.0..4.0), 0.0, bot.rng.gen_range(-4.0..4.0))
            } else if let Some((fpos, is_intercept)) = friendly_intel_urgent {
                if radio_msg.is_none() && bot.goal.distance(fpos) > 10.0 {
                    radio_msg = Some(if is_intercept {
                        "INTERCEPTING ENEMY CARRIER!".to_string()
                    } else {
                        "RECOVERING OUR INTEL!".to_string()
                    });
                }
                let spread = if is_intercept { 3.0 } else { 1.5 };
                fpos + Vec3::new(bot.rng.gen_range(-spread..spread), 0.0, bot.rng.gen_range(-spread..spread))
            } else if listens_to_player && sq_order == SquadOrder::Follow {
                player_pos + Vec3::new(bot.rng.gen_range(-6.5..6.5), 0.0, bot.rng.gen_range(-6.5..6.5))
            } else if listens_to_player && sq_order == SquadOrder::Defend {
                if game_mode == GameMode::IntelCtf {
                    if has_bridges {
                        let by = pick_best_bridge_y(&world.nav.grid, pos);
                        let bx = if team == Team::Blue { 228.0 } else { 284.0 };
                        Vec3::new(bx, world.map.surface_world_y(bx, by), by)
                    } else {
                        let dpos = home_intel_pos.lerp(sectors_snap[1].0, 0.36);
                        Vec3::new(dpos.x, world.map.surface_world_y(dpos.x, dpos.z), dpos.z)
                    }
                } else if game_mode == GameMode::FrontlineSectors {
                    sectors_snap.iter()
                        .filter(|(_, owner, _)| *owner == Some(team))
                        .min_by(|(pa, _, _), (pb, _, _)| pa.distance_squared(pos).total_cmp(&pb.distance_squared(pos)))
                        .map(|(p, _, _)| *p)
                        .unwrap_or(sectors_snap[1].0)
                        + Vec3::new(bot.rng.gen_range(-4.0..4.0), 0.0, bot.rng.gen_range(-4.0..4.0))
                } else {
                    sectors_snap[1].0 + Vec3::new(bot.rng.gen_range(-4.5..4.5), 0.0, bot.rng.gen_range(-4.5..4.5))
                }
            } else if world.squad_ping.as_ref().is_some_and(|pg| {
                pg.team == team && pg.pos.distance_squared(pos) < 120.0 * 120.0
            }) && bot.squad != SquadKind::CharlieOverwatch {
                let pg = world.squad_ping.unwrap();
                pg.pos + Vec3::new(bot.rng.gen_range(-4.0..4.0), 0.0, bot.rng.gen_range(-4.0..4.0))
            } else if listens_to_player && allow_flank && sq_order == SquadOrder::Flank {
                // Explicit Flank order works across CTF, Frontline Sectors, AND King of the Hill without bridge loops!
                let mode_obj = if game_mode == GameMode::FrontlineSectors {
                    sectors_snap.iter()
                        .filter(|(_, owner, _)| *owner != Some(team))
                        .min_by(|(pa, _, _), (pb, _, _)| pa.distance_squared(pos).total_cmp(&pb.distance_squared(pos)))
                        .map(|(p, _, _)| *p)
                        .unwrap_or(sectors_snap[1].0)
                } else if game_mode == GameMode::KingOfTheHill {
                    sectors_snap[1].0
                } else {
                    enemy_intel_pos
                };
                if has_bridges && ((team == Team::Blue && pos.x < 234.0 && mode_obj.x >= 242.0) || (team == Team::Green && pos.x > 278.0 && mode_obj.x <= 270.0))
                    && (pos.z - flank_bridge_y).abs() > 14.0
                {
                    let cross_x = if team == Team::Blue { 228.0 } else { 284.0 };
                    Vec3::new(cross_x, world.map.surface_world_y(cross_x, flank_bridge_y), flank_bridge_y)
                } else if !has_bridges && !world.meta.flank_waypoints.is_empty() {
                    let wp = world.meta.flank_waypoints[team_ord % world.meta.flank_waypoints.len()];
                    if (wp.x - pos.x).hypot(wp.z - pos.z) <= 18.0 || (mode_obj.x - pos.x).hypot(mode_obj.z - pos.z) <= 36.0 {
                        bot.flank_wp_reached = true;
                    }
                    if !bot.flank_wp_reached {
                        wp
                    } else if game_mode == GameMode::IntelCtf {
                        mode_obj + Vec3::new(bot.rng.gen_range(-1.4..1.4), 0.0, bot.rng.gen_range(-1.4..1.4))
                    } else {
                        mode_obj + Vec3::new(bot.rng.gen_range(-4.5..4.5), 0.0, bot.rng.gen_range(-4.5..4.5))
                    }
                } else if game_mode == GameMode::IntelCtf {
                    mode_obj + Vec3::new(bot.rng.gen_range(-1.4..1.4), 0.0, bot.rng.gen_range(-1.4..1.4))
                } else {
                    mode_obj + Vec3::new(bot.rng.gen_range(-4.5..4.5), 0.0, bot.rng.gen_range(-4.5..4.5))
                }
            } else if game_mode == GameMode::FrontlineSectors {
                if bot.squad == SquadKind::CharlieOverwatch && !world.meta.overwatch_spots.is_empty() {
                    pick_overwatch_spot(&world.meta.overwatch_spots, team == Team::Blue, bot.overwatch_rank as usize)
                        .unwrap_or_else(|| sectors_snap[1].0 + Vec3::new(bot.rng.gen_range(-4.5..4.5), 0.0, bot.rng.gen_range(-4.5..4.5)))
                } else {
                    // Defend nearby decaying/contested friendly sector first (signed toward owner!), else push closest unowned sector tightly!
                    let decaying_friendly = sectors_snap.iter()
                        .filter(|(p, owner, prog)| {
                            let decaying = if team == Team::Blue { *prog < 0.72 } else { *prog > -0.72 };
                            *owner == Some(team)
                                && decaying
                                && (p.x - pos.x).hypot(p.z - pos.z) < 75.0
                                && (p.y - pos.y).abs() < 6.5
                        })
                        .min_by(|(pa, _, _), (pb, _, _)| pa.distance_squared(pos).total_cmp(&pb.distance_squared(pos)))
                        .map(|(p, _, _)| *p);
                    let target_sec = decaying_friendly.unwrap_or_else(|| {
                        sectors_snap.iter()
                            .filter(|(_, owner, _)| *owner != Some(team))
                            .min_by(|(pa, _, _), (pb, _, _)| pa.distance_squared(pos).total_cmp(&pb.distance_squared(pos)))
                            .map(|(p, _, _)| *p)
                            .unwrap_or(sectors_snap[1].0)
                    });
                    target_sec + Vec3::new(bot.rng.gen_range(-4.5..4.5), 0.0, bot.rng.gen_range(-4.5..4.5))
                }
            } else if game_mode == GameMode::KingOfTheHill {
                if bot.squad == SquadKind::CharlieOverwatch {
                    pick_overwatch_spot(&world.meta.overwatch_spots, team == Team::Blue, bot.overwatch_rank as usize)
                        .unwrap_or_else(|| sectors_snap[1].0 + Vec3::new(bot.rng.gen_range(-5.0..5.0), 0.0, bot.rng.gen_range(-5.0..5.0)))
                } else if allow_flank && has_bridges && bot.squad == SquadKind::AlphaFlank
                    && ((team == Team::Blue && pos.x < 232.0) || (team == Team::Green && pos.x > 280.0))
                    && (pos.z - flank_bridge_y).abs() > 14.0
                {
                    let cross_x = if team == Team::Blue { 228.0 } else { 284.0 };
                    Vec3::new(cross_x, world.map.surface_world_y(cross_x, flank_bridge_y), flank_bridge_y)
                } else {
                    let z_off = if has_bridges { 3.5 } else { 5.0 };
                    sectors_snap[1].0 + Vec3::new(bot.rng.gen_range(-5.0..5.0), 0.0, bot.rng.gen_range(-z_off..z_off))
                }
            } else if bot.squad == SquadKind::DeltaDefense {
                if has_bridges {
                    let by = pick_best_bridge_y(&world.nav.grid, pos);
                    let bx = if team == Team::Blue { 228.0 } else { 284.0 };
                    Vec3::new(bx, world.map.surface_world_y(bx, by), by)
                } else {
                    let dpos = home_intel_pos.lerp(sectors_snap[1].0, 0.14);
                    Vec3::new(dpos.x, world.map.surface_world_y(dpos.x, dpos.z), dpos.z)
                }
            } else if allow_flank && bot.squad == SquadKind::AlphaFlank {
                if !has_bridges {
                    if !world.meta.flank_waypoints.is_empty() {
                        let wp = world.meta.flank_waypoints[team_ord % world.meta.flank_waypoints.len()];
                        if (wp.x - pos.x).hypot(wp.z - pos.z) <= 18.0 || (enemy_intel_pos.x - pos.x).hypot(enemy_intel_pos.z - pos.z) <= 36.0 {
                            bot.flank_wp_reached = true;
                        }
                        if !bot.flank_wp_reached {
                            wp
                        } else {
                            enemy_intel_pos + Vec3::new(bot.rng.gen_range(-1.4..1.4), 0.0, bot.rng.gen_range(-1.4..1.4))
                        }
                    } else {
                        enemy_intel_pos + Vec3::new(bot.rng.gen_range(-1.4..1.4), 0.0, bot.rng.gen_range(-1.4..1.4))
                    }
                } else if (team == Team::Blue && pos.x < 276.0) || (team == Team::Green && pos.x > 236.0) {
                    let cross_x = if team == Team::Blue && pos.x < 232.0 && (pos.z - flank_bridge_y).abs() > 18.0 {
                        228.0
                    } else if team == Team::Green && pos.x > 280.0 && (pos.z - flank_bridge_y).abs() > 18.0 {
                        284.0
                    } else if team == Team::Blue {
                        284.0
                    } else {
                        228.0
                    };
                    Vec3::new(cross_x, world.map.surface_world_y(cross_x, flank_bridge_y), flank_bridge_y)
                } else {
                    enemy_intel_pos + Vec3::new(bot.rng.gen_range(-1.4..1.4), 0.0, bot.rng.gen_range(-1.4..1.4))
                }
            } else if bot.squad == SquadKind::CharlieOverwatch && weapon == WeaponKind::Sniper {
                // Zero-alloc sniper-priority lookup for 2-story house windows & landmark balconies!
                pick_overwatch_spot(&world.meta.overwatch_spots, team == Team::Blue, bot.overwatch_rank as usize)
                    .unwrap_or_else(|| {
                        let target_flank = sectors_snap[if bot.overwatch_rank % 2 == 0 { 0 } else { 2 }].0;
                        let o = home_tent.lerp(target_flank, 0.38);
                        Vec3::new(o.x, world.map.surface_world_y(o.x, o.z), o.z)
                    })
            } else if let Some(mem) = bot.last_seen_pos.filter(|_| enemy_intel_pos.distance(pos) > 120.0) {
                mem
            } else if has_bridges && broken_bridge.is_some()
                && ((team == Team::Blue && pos.x < 276.0) || (team == Team::Green && pos.x > 236.0))
            {
                let cross_x = if team == Team::Blue && pos.x < 232.0 && (pos.z - flank_bridge_y).abs() > 18.0 {
                    228.0
                } else if team == Team::Green && pos.x > 280.0 && (pos.z - flank_bridge_y).abs() > 18.0 {
                    284.0
                } else if team == Team::Blue {
                    284.0
                } else {
                    228.0
                };
                Vec3::new(cross_x, world.map.surface_world_y(cross_x, flank_bridge_y), flank_bridge_y)
            } else if let Some(bp) = buddy_pos.filter(|_| enemy_intel_pos.distance(pos) > 120.0) {
                bp + Vec3::new(bot.rng.gen_range(-3.0..3.0), 0.0, bot.rng.gen_range(-4.0..4.0))
            } else {
                enemy_intel_pos + Vec3::new(bot.rng.gen_range(-1.4..1.4), 0.0, bot.rng.gen_range(-1.4..1.4))
            };
            if out_of_ammo && bot.path_goal.distance_squared(g) > 1.0 {
                bot.path.clear();
                bot.path_cursor = 0;
                bot.replan_cd = 0.0;
            }
            bot.goal = g;
        }

        (
            bot.target_id, bot.goal, bot.squad, bot.personality, bot.job, bot.strafe_dir,
            bot.alert_pos, bot.suppression, bot.scan_phase, bot.scan_offset,
            bot.crouch_peeking, bot.flinch_aim_err, bot.suppress_target, bot.suppress_timer,
            bot.last_seen_pos, bot.memory_timer, bot.unstuck_timer > 0.0,
            bot.parapet_threat_pos, bot.parapet_hold_timer,
        )
    };
    if let Some(ref msg) = radio_msg {
        world.push_radio_from(id, msg);
    }

    // ---------- 1B. AI SAPPER SUPPLY CRATE DROP (heal/rearm nearby frontline squadmates, deduplicated!) ----------
    if role == BotRole::Sapper
        && world.ai_supply_cd[team as usize] <= 0.0
        && pos.distance(home_tent) > 16.0
        && pos.distance(enemy_tent) > 16.0
        && pos.y > 2.2
        && world.entities[id].bot.as_ref().unwrap().think_timer < 0.06
    {
        let crate_nearby = world.supply_crates.iter().any(|c| {
            c.team == team && c.uses_left > 0 && c.life > 0.0 && c.pos.distance_squared(pos) < 14.0 * 14.0
        });
        if !crate_nearby {
            let ally_needs_supply = world.entities.iter().any(|o| {
                let d2 = o.body.pos.distance_squared(pos);
                if !o.alive || o.id == id || o.team != team || d2 >= 14.0 * 14.0 {
                    return false;
                }
                let st = o.weapon.stats();
                o.hp < 55.0
                    || (o.hp < 75.0 && d2 < 2.6 * 2.6)
                    || o.reserve < st.mag_size
                    || (o.mag == 0 && o.reserve == 0)
            });
            let self_critical = hp < 55.0 || out_of_ammo;
            if ally_needs_supply || self_critical {
                let _ = world.drop_supply_crate(id);
            }
        }
    }

    // ---------- 1C. DEMOLITION BRIDGE-BUSTER (Breachers plant TNT or throw frags at contested bridges!) ----------
    let tnt_retreat = {
        let b = world.entities[id].bot.as_mut().unwrap();
        if b.tnt_retreat_pos.is_some() {
            b.tnt_retreat_timer = (b.tnt_retreat_timer - dt).max(0.0);
        }
        (b.tnt_retreat_pos, b.tnt_retreat_timer)
    };
    if let (Some(tp), rt_left) = tnt_retreat {
        let has_mine = world.placed_satchels.iter().any(|s| s.owner_id == id);
        // Safe clearance >= 15m (outside TNT blast radius!) or 4.2s timeout so blocked bots never loop forever!
        if !has_mine || pos.distance(tp) >= 15.0 || rt_left <= 0.0 {
            world.entities[id].bot.as_mut().unwrap().tnt_retreat_pos = None;
            if has_mine {
                inp.detonate_pressed = true;
                world.push_radio_from(id, "FIRE IN THE HOLE!");
            }
            return inp;
        }
        let raw_away = Vec3::new(pos.x - tp.x, 0.0, pos.z - tp.z);
        let away = if raw_away.length_squared() < 0.01 { Vec3::X } else { raw_away.normalize() };
        let (fwd, right, jump) = steer_toward_point(&world.map, pos, pos + away * 10.0, yaw_cur);
        inp.forward = fwd;
        inp.right = right;
        inp.jump_just_pressed = jump;
        inp.sprint = true;
        return inp;
    }

    if role == BotRole::Breacher && world.entities[id].satchels > 0 && world.entities[id].fire_cd <= 0.0
        && build_mode != AiBuildIntensity::Off && world.entities[id].bot.as_ref().unwrap().think_timer < 0.06
    {
        let e_intel = if team == Team::Blue { world.meta.green_intel } else { world.meta.blue_intel };
        let near_enemy_fort = pos.distance(e_intel) < 16.0;
        let intact_bridges = world.nav.grid.bridges.iter().filter(|b| b.intact).count();
        let near_bridge_pier = has_bridges && intact_bridges >= 2 && world.nav.grid.bridges.iter().any(|b| {
            let deck_y = (MAP_H as i32 - b.deck_z) as f32;
            b.intact
                && (pos.x - 256.0).abs() < 12.0
                && (pos.z - b.y as f32).abs() < 5.0
                && (pos.y - deck_y).abs() < 2.8
                && world.entities.iter().any(|o| {
                    o.alive
                        && o.team != team
                        && (o.body.pos.x - 256.0).abs() < 20.0
                        && (o.body.pos.z - b.y as f32).abs() < 8.0
                        && (o.body.pos.y - deck_y).abs() < 3.2
                })
        });
        let allies_close = world.entities.iter().any(|o| {
            o.alive && o.id != id && o.team == team && o.body.pos.distance(pos) < 8.5
        });
        if (near_enemy_fort || near_bridge_pier) && !allies_close {
            let saved_pitch = world.entities[id].pitch;
            world.entities[id].pitch = -0.85;
            let planted = world.place_satchel(id);
            world.entities[id].pitch = saved_pitch;
            if planted {
                let bot = world.entities[id].bot.as_mut().unwrap();
                bot.tnt_retreat_pos = Some(pos);
                bot.tnt_retreat_timer = 4.2;
                world.push_radio_from(id, &format!("TNT PLANTED AT {}!", GameWorld::grid_coord(pos)));
                return inp;
            }
        }
    }

    let intact_bridges_g = world.nav.grid.bridges.iter().filter(|b| b.intact).count();
    if allow_nades && has_bridges && intact_bridges_g >= 2 && role == BotRole::Breacher && grenades > 0 && world.entities[id].fire_cd <= 0.0 && world.entities[id].bot.as_ref().unwrap().think_timer < 0.06 {
        for b in &world.nav.grid.bridges {
            if !b.intact {
                continue;
            }
            let b_center = Vec3::new(256.5, (64 - b.deck_z) as f32, b.y as f32 + 0.5);
            let db = pos.distance(b_center);
            if db > 14.0 && db < 29.0 {
                let enemies_on = world.entities.iter().filter(|o| {
                    o.alive && o.team != team && (o.body.pos.x - 256.0).abs() < 16.0 && (o.body.pos.z - b.y as f32).abs() < 6.0
                }).count();
                let allies_on = world.entities.iter().any(|o| {
                    o.alive && o.team == team && (o.body.pos.x - 256.0).abs() < 18.0 && (o.body.pos.z - b.y as f32).abs() < 8.0
                });
                if enemies_on >= 2 && !allies_on {
                    let gstr = GameWorld::grid_coord(b_center);
                    world.push_radio_from(id, &format!("BLOWING BRIDGE AT {gstr}!"));
                    let e_eye = world.entities[id].body.eye_pos();
                    let to_b = (b_center - e_eye).normalize_or_zero();
                    let e = &mut world.entities[id];
                    e.yaw = (-to_b.x).atan2(-to_b.z);
                    e.pitch = (0.24 + (db / 30.0) * 0.28).clamp(0.24, 0.52);
                    e.tool = ToolSlot::Grenade;
                    e.grenade_fuse = 2.0;
                    e.cooking_grenade = true;
                    inp.fire_just_released = true;
                    return inp;
                }
            }
        }
    }

    // ---------- 2. SCAN FOR VISIBLE HOSTILES (threat-priority scoring + strict sight-range enforcement) ----------
    let eye = world.entities[id].body.eye_pos();
    let hide_player = world.screen == ScreenState::MainMenu;
    let sight = diff.sight_range();
    let sight_sq = sight * sight;
    let mut best_target: Option<(usize, Vec3, f32)> = None;
    let mut best_score = f32::INFINITY;
    let aim_h_for = |crouching: bool| if human_aim {
        match (diff, crouching) {
            (AiDifficulty::Recruit, true) => 0.92,
            (AiDifficulty::Recruit, false) => 1.24,
            (AiDifficulty::Veteran, true) => 1.02,
            (AiDifficulty::Veteran, false) => 1.32,
            (AiDifficulty::Elite, true) => 1.12,
            (AiDifficulty::Elite, false) => 1.44,
        }
    } else {
        match (diff, crouching) {
            (AiDifficulty::Recruit, true) => 1.05,
            (AiDifficulty::Recruit, false) => 1.38,
            (AiDifficulty::Veteran, true) => 1.18,
            (AiDifficulty::Veteran, false) => 1.56,
            (AiDifficulty::Elite, true) => 1.34,
            (AiDifficulty::Elite, false) => 1.72,
        }
    };
    let look_fx = -yaw_cur.sin();
    let look_fz = -yaw_cur.cos();

    let spotted_target_id = world.squad_ping
        .filter(|pg| pg.is_enemy && pg.team == team)
        .and_then(|pg| pg.target_id);

    // Fast path: verify previous target first before scanning all entities
    if let Some(ptid) = prev_tid {
        if ptid < world.entities.len() {
            let other = &world.entities[ptid];
            if other.alive && other.team != team && !(hide_player && other.is_player) {
                let target_pt = other.body.pos + Vec3::Y * aim_h_for(other.body.crouching);
                let d2 = eye.distance_squared(target_pt);
                if d2 < sight_sq {
                    let dx = other.body.pos.x - pos.x;
                    let dz = other.body.pos.z - pos.z;
                    let hlen = dx.hypot(dz).max(0.01);
                    let fdot = (look_fx * dx + look_fz * dz) / hlen;
                    let fov_ok = !human_aim
                        || Some(other.id) == spotted_target_id
                        || fdot > -0.35
                        || d2 < 10.5 * 10.5;
                    if fov_ok {
                        let d = d2.sqrt();
                        let dir = (target_pt - eye) / d.max(0.01);
                        if !world.is_smoke_occluded(eye, target_pt) && world.map.raycast(eye, dir, d - 0.5).is_none() {
                            let on_obj = world.in_active_objective_zone(other.body.pos);
                            best_score = target_threat_score(
                                d2, other, Some(other.id) == enemy_carrier_id, weapon, on_obj, true,
                                Some(other.id) == spotted_target_id,
                            );
                            best_target = Some((other.id, target_pt, d));
                        }
                    }
                }
            }
        }
    }

    let vcd = world.entities[id].bot.as_ref().unwrap().vision_cd;
    let need_full_scan = vcd <= 0.0;
    if need_full_scan {
        for other in &world.entities {
            if !other.alive || other.team == team || (hide_player && other.is_player) || Some(other.id) == prev_tid {
                continue;
            }
            let target_pt = other.body.pos + Vec3::Y * aim_h_for(other.body.crouching);
            let d2 = eye.distance_squared(target_pt);
            if d2 >= sight_sq {
                continue;
            }
            if human_aim && Some(other.id) != spotted_target_id {
                let near_alert = alert_pos.is_some_and(|ap| ap.distance_squared(other.body.pos) < 16.0 * 16.0);
                let moving_loud = other.body.vel.x.hypot(other.body.vel.z) > 1.2 && d2 < 10.5 * 10.5;
                let very_close = d2 < 5.5 * 5.5;
                if !near_alert && !moving_loud && !very_close {
                    let dx = other.body.pos.x - pos.x;
                    let dz = other.body.pos.z - pos.z;
                    let hlen = dx.hypot(dz).max(0.01);
                    let facing_dot = (look_fx * dx + look_fz * dz) / hlen;
                    if facing_dot <= -0.15 {
                        continue;
                    }
                }
            }
            let on_obj = world.in_active_objective_zone(other.body.pos);
            let score = target_threat_score(
                d2, other, Some(other.id) == enemy_carrier_id, weapon, on_obj, false,
                Some(other.id) == spotted_target_id,
            );
            if score >= best_score {
                continue;
            }
            let d = d2.sqrt();
            let dir = (target_pt - eye) / d.max(0.01);
            if !world.is_smoke_occluded(eye, target_pt) && world.map.raycast(eye, dir, d - 0.5).is_none() {
                best_score = score;
                best_target = Some((other.id, target_pt, d));
            }
        }
        world.entities[id].bot.as_mut().unwrap().vision_cd = if best_target.is_some() { 0.11 } else { 0.085 };
    }

    // ---------- 3. ACTIVE COMBAT MICRO-AI ----------
    if let Some((tid, tpos, dist)) = best_target {
        let is_new = prev_tid != Some(tid);
        {
            let bot = world.entities[id].bot.as_mut().unwrap();
            bot.stuck_timer = 0.0;
            bot.stuck_anchor = pos;
            bot.target_id = Some(tid);
            bot.last_seen_pos = Some(tpos);
            bot.memory_timer = 3.5;
            if is_new {
                let re_peeking = bot.parapet_hold_timer > 0.0
                    && bot.parapet_threat_pos.is_some_and(|p| p.distance_squared(tpos) < 8.0 * 8.0);
                if re_peeking {
                    bot.reaction_timer = 0.0;
                    bot.acquire_bloom = 0.0;
                } else if human_aim {
                    let dx = tpos.x - pos.x;
                    let dz = tpos.z - pos.z;
                    let hlen = dx.hypot(dz).max(0.01);
                    let facing_dot = (look_fx * dx + look_fz * dz) / hlen;
                    let periph_bonus = if facing_dot < 0.45 { 0.16 } else { 0.0 };
                    let base_react = match diff {
                        AiDifficulty::Recruit => 0.46,
                        AiDifficulty::Veteran => 0.27,
                        AiDifficulty::Elite => 0.15,
                    };
                    bot.reaction_timer = (base_react + periph_bonus) * bot.rng.gen_range(0.80..1.25);
                    bot.acquire_bloom = match diff {
                        AiDifficulty::Recruit => 1.0,
                        AiDifficulty::Veteran => 0.72,
                        AiDifficulty::Elite => 0.42,
                    };
                } else {
                    bot.reaction_timer = diff.reaction_delay() * bot.rng.gen_range(0.75..1.25);
                    bot.acquire_bloom = 0.0;
                }
            }
        }
        if is_new && dist < 48.0 {
            let gstr = GameWorld::grid_coord(tpos);
            world.push_radio_from(id, &format!("ENEMY AT {gstr}!"));
        }
        if reloading {
            world.push_radio_from(id, "COVER ME, RELOADING!");
        }

        // AI Spotter Artillery Call-In on clustered enemy formations (keep clear of bridge spans!)
        let team_idx = team as usize;
        if allow_nades
            && (role == BotRole::Rifleman || squad == SquadKind::CharlieOverwatch)
            && dist > 26.0 && dist < 95.0
            && !(has_bridges && (tpos.x - 256.0).abs() < 24.0)
            && world.ai_artillery_cd[team_idx] <= 0.0
        {
            let mut clustered_enemies = 0usize;
            let mut ally_too_close = false;
            for o in &world.entities {
                if !o.alive { continue; }
                let d2 = o.body.pos.distance_squared(tpos);
                if o.team == team {
                    if d2 < 16.0 * 16.0 {
                        ally_too_close = true;
                        break;
                    }
                } else if d2 < 12.0 * 12.0 {
                    clustered_enemies += 1;
                }
            }
            if clustered_enemies >= 2 && !ally_too_close {
                let _ = world.call_artillery(id, tpos);
            }
        }

        // Cover-seeking when suppressed, low HP (personality-scaled), or reloading!
        let needs_cover = hp < personality.retreat_hp() || suppression > 0.65 || reloading;
        if !has_enemy_intel && !out_of_ammo && needs_cover {
            let (cover_opt, cover_cd) = {
                let b = world.entities[id].bot.as_ref().unwrap();
                (b.cover_goal, b.cover_timer)
            };
            let chosen_cover = if cover_opt.is_some() {
                cover_opt
            } else if cover_cd <= 0.0 {
                let c = world.nav.grid.resolve_node(pos).and_then(|start_n| {
                    world.nav.grid.find_nearby_cover(start_n, tpos, &world.map)
                });
                let bot = world.entities[id].bot.as_mut().unwrap();
                bot.cover_goal = c;
                bot.cover_timer = 1.6;
                c
            } else {
                None
            };
            if let Some(cnode) = chosen_cover {
                // Keep empty-mag reload moving even while diving for cover!
                if world.entities[id].mag == 0 && world.entities[id].reload_timer <= 0.0 && world.entities[id].reserve > 0 {
                    world.entities[id].tool = ToolSlot::Weapon;
                    inp.reload = true;
                }
                let (fwd, right, jump, crouch) = follow_path(world, id, cnode.feet(), true, dt);
                inp.forward = fwd;
                inp.right = right;
                inp.jump_just_pressed = jump;
                inp.crouch = crouch || hp < 50.0 || suppression > 0.65;
                inp.sprint = !inp.crouch;
                return inp;
            } else if build_mode != AiBuildIntensity::Off
                && (role == BotRole::Sapper || personality == BotPersonality::Builder)
                && hp < 50.0
                && blocks >= 4
            {
                // Emergency 2-block cover shield in front of bot facing the threat!
                let dir_f = Vec3::new(tpos.x - pos.x, 0.0, tpos.z - pos.z).normalize_or_zero();
                let fx = if dir_f.x.abs() > dir_f.z.abs() { dir_f.x.signum() as i32 } else { 0 };
                let fy = if dir_f.x.abs() <= dir_f.z.abs() { dir_f.z.signum() as i32 } else { 0 };
                let gz = world.map.surface_z(pos.x.floor() as i32, pos.z.floor() as i32);
                let v1 = IVec3::new(pos.x.floor() as i32 + fx, pos.z.floor() as i32 + fy, gz - 1);
                let v2 = v1 + IVec3::new(0, 0, -1);
                if world.bot_place_block_at(id, v1, [162, 146, 104]) || world.bot_place_block_at(id, v2, [162, 146, 104]) {
                    inp.crouch = true;
                    return inp;
                }
            }
        }

        // Humanized aim: compass-independent perpendicular sway + sight-in bloom + flinch error kick
        let base_sway_mul = match diff {
            AiDifficulty::Recruit => 0.24,
            AiDifficulty::Veteran => 0.11,
            AiDifficulty::Elite => 0.04,
        };
        let bot_bloom = world.entities[id].bot.as_ref().map(|b| b.acquire_bloom).unwrap_or(0.0);
        let sway_mul = if human_aim {
            base_sway_mul * (1.35 + bot_bloom * 1.25 + suppression * 1.65)
        } else {
            base_sway_mul
        };
        let to_raw = (tpos - eye).normalize_or_zero();
        let right_perp = Vec3::new(-to_raw.z, 0.0, to_raw.x).normalize_or_zero();
        let sway = right_perp * ((sim_time * 2.1 + scan_phase).sin() * sway_mul)
            + Vec3::Y * ((sim_time * 1.7 + scan_phase * 1.3).cos() * (sway_mul * 0.7));
        let aim_pt = tpos + sway + flinch_err * (0.6 + hit_flinch * 0.8);
        let to_t = (aim_pt - eye).normalize_or_zero();
        let target_yaw = (-to_t.x).atan2(-to_t.z);
        let target_pitch = to_t.y.clamp(-0.98, 0.98).asin();
        let eff_turn_rate = if human_aim { diff.aim_turn_rate() * 0.76 } else { diff.aim_turn_rate() };
        let turn_t = (dt * eff_turn_rate).min(1.0);
        let ff_blocked = would_hit_ally(world, id, team, eye, to_t, dist);
        let ally_near_blast = world.entities.iter().any(|o| {
            o.alive && o.id != id && o.team == team && o.body.pos.distance(tpos) < 7.5
        });

        let react_done = world.entities[id].bot.as_ref().unwrap().reaction_timer <= 0.0;
        // Tactical Smoke Doctrine: pop smoke screen aimed along flat trajectory when suppressed, hurt, or escaping with Intel!
        let wants_smoke = allow_nades && react_done && ((suppression > 0.58 || hp < 58.0) || (has_enemy_intel && hp < 82.0));
        if wants_smoke && world.entities[id].smokes > 0 && world.entities[id].fire_cd <= 0.0 && dist > 14.0 && dist < 56.0 {
            let to_s_flat = Vec3::new(tpos.x - pos.x, 0.0, tpos.z - pos.z).normalize_or_zero();
            let est_screen_dist = (dist * 0.45).clamp(8.0, 22.0);
            let screen_pt = pos + to_s_flat * est_screen_dist;
            let already_smoked = world.smoke_clouds.iter().any(|c| c.life > 1.5 && c.pos.distance_squared(screen_pt) < 9.5 * 9.5)
                || world.grenades.iter().any(|g| g.is_smoke && g.team == team && g.pos.distance_squared(screen_pt) < 10.0 * 10.0);
            if !already_smoked {
                let to_s = (tpos - eye).normalize_or_zero();
                let e = &mut world.entities[id];
                e.yaw = (-to_s.x).atan2(-to_s.z);
                e.pitch = (0.04 + (dist / 56.0) * 0.22).clamp(0.04, 0.26);
                e.tool = ToolSlot::Grenade;
                if world.throw_smoke_grenade(id) {
                    world.push_radio_from(id, "POPPING SMOKE!");
                    return inp;
                }
            }
        }

        let target_entrenched = world.entities.get(tid).is_some_and(|te| {
            te.body.crouching || has_front_parapet_cover(&world.map, te.body.pos, pos)
        });
        let (yaw_after_turn, bot_vel) = {
            let e = &mut world.entities[id];
            e.yaw = lerp_angle(e.yaw, target_yaw, turn_t);
            e.pitch += (target_pitch - e.pitch) * turn_t;
            (e.yaw, e.body.vel)
        };
        let can_frag_role = role == BotRole::Breacher || (role == BotRole::Rifleman && target_entrenched);
        let frag_yaw_ok = angle_diff(yaw_after_turn, target_yaw).abs() < 0.18;
        if allow_nades && react_done && frag_yaw_ok && can_frag_role && !out_of_ammo && !has_enemy_intel && grenades > 0 && dist > 12.0 && dist < 30.0 && world.entities[id].fire_cd <= 0.0 && !ff_blocked {
            let cands: [f32; 6] = [0.30, 0.55, 0.78, 0.96, 1.12, 1.24];
            let mut best_frag: Option<(f32, f32)> = None;
            for &elev in &cands {
                let det = predict_frag_detonation(&world.map, eye, yaw_after_turn, elev, bot_vel, 2.2);
                let d_err = det.distance(tpos);
                if d_err > 4.8 {
                    continue;
                }
                let hit_ally = world.entities.iter().any(|o| {
                    o.alive && o.team == team && o.body.pos.distance_squared(det) < 7.5 * 7.5
                });
                if hit_ally {
                    continue;
                }
                let hit_last_bridge = has_bridges && intact_bridges_g <= 1 && world.nav.grid.bridges.iter().any(|b| {
                    b.intact && ((det.x - 256.0).abs() < 26.0 && (det.z - b.y as f32).abs() < 8.0)
                });
                if hit_last_bridge {
                    continue;
                }
                if best_frag.is_none_or(|(be, _)| d_err < be) {
                    best_frag = Some((d_err, elev));
                }
            }
            if let Some((_, best_elev)) = best_frag {
                let p = if target_entrenched { (dt * 0.95).clamp(0.0, 0.35) } else { (dt * 0.55).clamp(0.0, 0.25) } as f64;
                if world.entities[id].bot.as_mut().unwrap().rng.gen_bool(p) {
                    let e = &mut world.entities[id];
                    e.tool = ToolSlot::Grenade;
                    e.pitch = best_elev;
                    inp.fire_just_released = true;
                    e.grenade_fuse = 2.2;
                    e.cooking_grenade = true;
                    world.push_radio_from(id, if target_entrenched { "FLUSHING TRENCH!" } else { "FRAG OUT!" });
                    return inp;
                }
            }
        }
        let _ = ally_near_blast;
        let e = &mut world.entities[id];

        if out_of_ammo && !has_enemy_intel {
            let yaw_err = angle_diff(e.yaw, target_yaw).abs();
            let pitch_err = (e.pitch - target_pitch).abs();
            e.bot.as_mut().unwrap().burst_timer = 0.0;
            if dist < 3.4 && !ff_blocked {
                // Desperate CQC Spade counter-attack when cornered with zero ammo!
                e.tool = ToolSlot::Spade;
                inp.forward = if dist > 1.8 { 1.0 } else { 0.0 };
                inp.right = strafe_dir * 0.35;
                inp.crouch = false;
                inp.sprint = dist > 2.2;
                inp.fire_just_pressed = dist < 3.1 && e.fire_cd <= 0.0 && yaw_err < 0.25 && pitch_err < 0.25;
                return inp;
            }
            // Tactical retreat toward closest friendly Supply Crate (<30m & closer than tent) or Command Tent!
            let resupply_goal = find_nearest_eligible_crate(&world.supply_crates, team, pos, home_tent).unwrap_or(home_tent);
            {
                let bot = world.entities[id].bot.as_mut().unwrap();
                if bot.path_goal.distance_squared(resupply_goal) > 1.0 {
                    bot.path.clear();
                    bot.path_cursor = 0;
                    bot.replan_cd = 0.0;
                }
                bot.goal = resupply_goal;
            }
            let (fwd, right, jump, crouch) = follow_path(world, id, resupply_goal, true, dt);
            inp.forward = fwd;
            inp.right = right;
            inp.jump_just_pressed = jump;
            inp.crouch = crouch;
            inp.sprint = !crouch;
            return inp;
        }

        e.tool = ToolSlot::Weapon;
        let unable_to_fire = e.reload_timer > 0.0 || e.mag == 0;
        let reloading_or_empty = e.reload_timer > 0.0 || (e.mag == 0 && e.reserve > 0);
        if e.mag == 0 && e.reload_timer <= 0.0 && e.reserve > 0 {
            inp.reload = true;
        }
        inp.rmb_held = !unable_to_fire && dist > 16.0;

        let yaw_err = angle_diff(e.yaw, target_yaw).abs();
        let pitch_err = (e.pitch - target_pitch).abs();
        let max_err = match weapon {
            WeaponKind::Rifle => diff.max_fire_err(),
            WeaponKind::Sniper => diff.max_fire_err() * 0.85,
            WeaponKind::Smg => diff.max_fire_err() * 1.25,
            WeaponKind::Lmg => diff.max_fire_err() * 1.30,
            WeaponKind::Shotgun => diff.max_fire_err() * 1.45,
        };
        let in_parapet = !has_enemy_intel
            && !out_of_ammo
            && dist > 10.0
            && role != BotRole::Breacher
            && squad != SquadKind::AlphaFlank
            && has_front_parapet_cover(&world.map, pos, tpos);
        let bot = e.bot.as_mut().unwrap();
        if in_parapet {
            let parapet_duck = reloading_or_empty
                || suppression > 0.55
                || !react_done
                || (matches!(weapon, WeaponKind::Smg | WeaponKind::Lmg) && bot.burst_cooldown > 0.0);
            if parapet_duck {
                // Duck safely behind the parapet lip BEFORE consuming burst accounting!
                bot.parapet_threat_pos = Some(tpos);
                bot.parapet_hold_timer = 0.75;
                inp.crouch = true;
                inp.sprint = false;
                inp.forward = 0.0;
                inp.right = 0.0;
                inp.fire_held = false;
                inp.fire_just_pressed = false;
                return inp;
            }
        }
        let ready_to_fire = !unable_to_fire && !ff_blocked && bot.reaction_timer <= 0.0 && yaw_err < max_err && pitch_err < max_err;
        if unable_to_fire {
            bot.burst_timer = 0.0;
        }
        let can_burst = if matches!(weapon, WeaponKind::Smg | WeaponKind::Lmg) {
            let (burst_len, burst_cd) = if weapon == WeaponKind::Lmg { (0.95, 0.35) } else { (0.52, 0.30) };
            if bot.burst_cooldown > 0.0 {
                false
            } else if ready_to_fire {
                bot.burst_timer += dt;
                if bot.burst_timer > burst_len {
                    bot.burst_timer = 0.0;
                    bot.burst_cooldown = burst_cd;
                    false
                } else {
                    true
                }
            } else {
                true
            }
        } else {
            true
        };

        if !unable_to_fire && ready_to_fire && can_burst {
            inp.fire_held = true;
            inp.fire_just_pressed = e.fire_cd <= 0.0;
        }

        if in_parapet {
            if !can_burst {
                bot.parapet_threat_pos = Some(tpos);
                bot.parapet_hold_timer = 0.75;
                inp.crouch = true;
                inp.sprint = false;
                inp.forward = 0.0;
                inp.right = 0.0;
                inp.fire_held = false;
                inp.fire_just_pressed = false;
            } else {
                // Stand squarely inside the firing slit & peek cleanly over the parapet lip!
                bot.parapet_hold_timer = 0.0;
                inp.crouch = false;
                inp.sprint = false;
                inp.forward = 0.0;
                inp.right = 0.0;
            }
            return inp;
        }

        let active_obj_zone: Option<(Vec3, f32)> = match game_mode {
            GameMode::FrontlineSectors => sectors_snap.iter()
                .find(|(p, own, _)| *own != Some(team) && GameWorld::in_capture_zone(pos, *p, false))
                .map(|(p, _, _)| (*p, 12.0)),
            GameMode::KingOfTheHill => {
                if GameWorld::in_capture_zone(pos, sectors_snap[1].0, true) && sectors_snap[1].1 != Some(team) {
                    Some((sectors_snap[1].0, 16.0))
                } else {
                    None
                }
            }
            GameMode::IntelCtf => None,
        };
        let on_uncaptured_obj = active_obj_zone.is_some();
        let goal_is_objective = match game_mode {
            GameMode::FrontlineSectors => sectors_snap.iter().any(|(p, own, _)| *own != Some(team) && goal.distance_squared(*p) < 5.5 * 5.5),
            GameMode::KingOfTheHill => goal.distance_squared(sectors_snap[1].0) < 6.5 * 6.5,
            GameMode::IntelCtf => {
                goal.distance_squared(enemy_intel_pos) < 3.0 * 3.0
                    || friendly_intel_urgent.is_some_and(|(fp, _)| goal.distance_squared(fp) < 4.5 * 4.5)
            }
        };
        let goal_d3 = (goal.x - pos.x).hypot(goal.z - pos.z).max((goal.y - pos.y).abs());
        let pushing_objective = match game_mode {
            GameMode::IntelCtf => {
                !has_enemy_intel
                    && hp >= 35.0
                    && goal_is_objective
                    && goal_d3 > 1.8
                    && dist > 6.5
            }
            GameMode::FrontlineSectors | GameMode::KingOfTheHill => {
                squad != SquadKind::CharlieOverwatch
                    && !on_uncaptured_obj
                    && hp >= 35.0
                    && goal_is_objective
                    && goal_d3 > 4.5
                    && dist > 8.5
            }
        };
        if has_enemy_intel {
            let (fwd, right, jump, crouch) = follow_path(world, id, carrier_return_pos, true, dt);
            inp.forward = fwd;
            inp.right = right;
            inp.jump_just_pressed = jump;
            inp.crouch = crouch;
            inp.sprint = !crouch;
            if world.entities[id].bot.as_mut().unwrap().rng.gen_bool((dt * 0.12).clamp(0.0, 0.2) as f64) {
                world.push_radio_from(id, "GOT INTEL, ESCORT ME!");
            }
        } else if reloading_or_empty {
            // Duck, weave, and create space while reloading under enemy fire (stay inside capture edge!)
            let near_ring_edge = active_obj_zone.is_some_and(|(zc, zr)| (pos.x - zc.x).hypot(pos.z - zc.z) > zr - 2.6);
            inp.crouch = true;
            inp.sprint = false;
            inp.right = if near_ring_edge { 0.0 } else { strafe_dir * 0.85 };
            inp.forward = if dist < 22.0 && !near_ring_edge { -0.65 } else { 0.0 };
        } else if let Some((zone_center, zone_r)) = active_obj_zone {
            // Stay STRICTLY inside the capture ring (steer inward near boundary, hold crouched inside!)
            let r_dist = (pos.x - zone_center.x).hypot(pos.z - zone_center.z);
            if r_dist > zone_r - 2.6 {
                let (fwd, right, jump) = steer_toward_point(&world.map, pos, zone_center, world.entities[id].yaw);
                inp.forward = fwd;
                inp.right = right;
                inp.jump_just_pressed = jump;
                inp.crouch = true;
                inp.sprint = false;
            } else {
                inp.crouch = true;
                inp.sprint = false;
                inp.forward = 0.0;
                inp.right = 0.0;
            }
        } else if weapon == WeaponKind::Lmg && dist > 16.0 && ready_to_fire {
            // Deploy LMG bipod crouch stance while actively suppressing/firing at range!
            inp.crouch = true;
            inp.sprint = false;
            inp.forward = 0.0;
            inp.right = strafe_dir * 0.25;
        } else if pushing_objective
            || ((matches!(squad, SquadKind::AlphaFlank | SquadKind::BravoCenter)
                || (squad == SquadKind::DeltaDefense && enemy_carrier_id.is_some()))
                && dist > 20.0
                && ((goal.x - pos.x).hypot(goal.z - pos.z) > 6.0
                    || (has_bridges && ((team == Team::Blue && pos.x < 276.0) || (team == Team::Green && pos.x > 236.0)))))
        {
            let avoid_danger = hp < 55.0;
            let (fwd, right, jump, crouch) = follow_path(world, id, goal, avoid_danger, dt);
            inp.forward = fwd;
            inp.right = right;
            inp.jump_just_pressed = jump;
            inp.crouch = crouch;
            inp.sprint = !crouch;
        } else {
            inp.crouch = (weapon == WeaponKind::Lmg && dist > 16.0) || dist > 26.0 || hp < 45.0 || (allow_flank && crouch_peeking);
            inp.right = strafe_dir * 0.72;
            inp.forward = match weapon {
                WeaponKind::Shotgun if dist > 14.0 => 0.90,
                WeaponKind::Smg if dist > 22.0 => 0.75,
                WeaponKind::Sniper if dist < 14.0 => -0.55,
                WeaponKind::Lmg if dist < 10.0 => -0.45,
                _ if dist < 9.0 => -0.5,
                _ => 0.0,
            };
        }
        return inp;
    }

    // ---------- 4. PARAPET ENGAGEMENT RETENTION & SUPPRESSING FIRE ----------
    world.entities[id].bot.as_mut().unwrap().target_id = None;
    if parapet_hold_timer > 0.0 && !has_enemy_intel && !out_of_ammo {
        if let Some(ppos) = parapet_threat_pos {
            if has_front_parapet_cover(&world.map, pos, ppos) {
                let (reloading_or_empty, burst_cd) = {
                    let e = &world.entities[id];
                    let bcd = e.bot.as_ref().map(|b| b.burst_cooldown).unwrap_or(0.0);
                    (e.reload_timer > 0.0 || (e.mag == 0 && e.reserve > 0), bcd)
                };
                if reloading_or_empty || suppression > 0.55 || burst_cd > 0.0 {
                    inp.crouch = true;
                    inp.sprint = false;
                    inp.forward = 0.0;
                    inp.right = 0.0;
                    return inp;
                }
                let to_p = (ppos - eye).normalize_or_zero();
                let pyaw = (-to_p.x).atan2(-to_p.z);
                let ppitch = to_p.y.clamp(-0.98, 0.98).asin();
                let e = &mut world.entities[id];
                e.yaw = lerp_angle(e.yaw, pyaw, (dt * 10.0).min(1.0));
                e.pitch += (ppitch - e.pitch) * (dt * 10.0).min(1.0);
                if let Some(ref mut bot) = e.bot {
                    bot.vision_cd = 0.0;
                    bot.reaction_timer = 0.0;
                }
                inp.crouch = false;
                inp.sprint = false;
                inp.forward = 0.0;
                inp.right = 0.0;
                return inp;
            }
        }
    }
    let active_suppress = suppress_timer > 0.0 && suppress_target.is_some();
    if active_suppress || (last_seen_pos.is_some() && memory_timer > 1.7) {
        let can_suppress = weapon == WeaponKind::Lmg || matches!(personality, BotPersonality::Aggressive | BotPersonality::Tactical);
        let st_pos = if active_suppress {
            suppress_target.unwrap()
        } else {
            last_seen_pos.unwrap()
        };
        let d_lsp = eye.distance(st_pos);
        let mag_now = world.entities[id].mag;
        let reload_now = world.entities[id].reload_timer;
        if can_suppress && reload_now <= 0.0 && d_lsp < 46.0 && d_lsp > 5.0 && mag_now > 2 {
            if !active_suppress {
                let bot = world.entities[id].bot.as_mut().unwrap();
                bot.suppress_target = Some(st_pos);
                bot.suppress_timer = if weapon == WeaponKind::Lmg { 1.05 } else { 0.65 };
                bot.memory_timer = 1.6; // One clean suppression burst per lost target!
            }
            let to_s = (st_pos - eye).normalize_or_zero();
            if !would_hit_ally(world, id, team, eye, to_s, d_lsp) {
                let syaw = (-to_s.x).atan2(-to_s.z);
                let spitch = to_s.y.clamp(-0.98, 0.98).asin();
                let e = &mut world.entities[id];
                e.tool = ToolSlot::Weapon;
                e.yaw = lerp_angle(e.yaw, syaw, (dt * 7.5).min(1.0));
                e.pitch += (spitch - e.pitch) * (dt * 7.5).min(1.0);
                if angle_diff(e.yaw, syaw).abs() < 0.14 && e.fire_cd <= 0.0 {
                    inp.fire_held = true;
                    inp.fire_just_pressed = true;
                }
                inp.crouch = true;
                inp.right = strafe_dir * 0.45;
                return inp;
            }
        }
    }

    // ---------- 5. NON-COMBAT ENGINEERING BLUEPRINTS ----------
    world.entities[id].bot.as_mut().unwrap().target_id = None;
    world.entities[id].bot.as_mut().unwrap().burst_timer = 0.0;

    if !matches!(job, EngineeringJob::None) {
        let (did_action, next_job) = execute_engineering_job(world, id, job, team, pos);
        if let Some(nj) = next_job {
            let bot = world.entities[id].bot.as_mut().unwrap();
            if matches!(nj, EngineeringJob::None) {
                bot.job_timer = 0.0;
            }
            bot.job = nj;
        }
        if did_action {
            // Active progress resets the inactivity watchdog & stands steady briefly while building!
            world.entities[id].bot.as_mut().unwrap().job_timer = 0.0;
            return inp;
        }
        // Walk along the active trench / approach-sap line when digging subsequent cells out of reach
        let cur_job = world.entities[id].bot.as_ref().unwrap().job;
        let walk_goal_opt = match cur_job {
            EngineeringJob::DigTrench { origin, dir_y, step, .. } => {
                let k = (step / 3) as i32;
                Some(Vec3::new(origin.x as f32 + 0.5, pos.y, (origin.y + dir_y * k) as f32 + 0.5))
            }
            EngineeringJob::DigApproachSap { origin, face_x, step, .. } => {
                let k = (step / 2) as i32;
                Some(Vec3::new((origin.x + face_x * k) as f32 + 0.5, pos.y, origin.y as f32 + 0.5))
            }
            _ => None,
        };
        if let Some(t_goal) = walk_goal_opt {
            if (t_goal.x - pos.x).hypot(t_goal.z - pos.z) > 1.2 {
                let (fwd, right, jump) = steer_toward_point(&world.map, pos, t_goal, yaw_cur);
                inp.forward = fwd;
                inp.right = right;
                inp.jump_just_pressed = jump;
                return inp;
            }
        }
    }

    // ---------- 6. 3-STAGE VOXEL UNSTUCK (3D distance so bots under 2nd-floor targets still climb!) ----------
    let dist_to_goal = (goal.x - pos.x).hypot(goal.z - pos.z).max((goal.y - pos.y).abs() * 0.8);
    let unstuck_action = if dist_to_goal <= 3.0 {
        let bot = world.entities[id].bot.as_mut().unwrap();
        bot.stuck_anchor = pos;
        bot.stuck_timer = 0.0;
        bot.unstuck_stage = 0;
        0u8
    } else {
        let bot = world.entities[id].bot.as_mut().unwrap();
        if (pos.x - bot.stuck_anchor.x).hypot(pos.z - bot.stuck_anchor.z) > 1.35 {
            bot.stuck_anchor = pos;
            bot.stuck_timer = 0.0;
            bot.unstuck_stage = 0;
            0u8
        } else {
            bot.stuck_timer += dt;
            if bot.stuck_timer > 2.8 {
                bot.stuck_timer = 0.0;
                bot.unstuck_stage = 0;
                bot.path.clear();
                bot.replan_cd = 0.0;
                3u8
            } else if bot.stuck_timer > 1.8 && bot.unstuck_stage < 2 {
                bot.unstuck_stage = 2;
                2u8
            } else if bot.stuck_timer > 0.90 && bot.unstuck_stage < 1 {
                bot.unstuck_stage = 1;
                bot.path.clear();
                bot.replan_cd = 0.0;
                bot.unstuck_dir = if bot.rng.gen_bool(0.5) { 1.0 } else { -1.0 };
                bot.unstuck_timer = 0.45;
                1u8
            } else {
                0u8
            }
        }
    };

    if unstuck_active {
        let dir_s = world.entities[id].bot.as_ref().unwrap().unstuck_dir;
        inp.right = dir_s;
        inp.forward = 0.35;
        inp.jump_just_pressed = true;
        return inp;
    }

    match unstuck_action {
        1 => {
            inp.right = world.entities[id].bot.as_ref().unwrap().unstuck_dir;
            inp.jump_just_pressed = true;
            return inp;
        }
        2 => {
            let fwd_flat = Vec3::new(-yaw_cur.sin(), 0.0, -yaw_cur.cos()).normalize_or_zero();
            let to_goal_flat = Vec3::new(goal.x - pos.x, 0.0, goal.z - pos.z).normalize_or_zero();
            let chest = pos + Vec3::Y * 1.25;
            let knee = pos + Vec3::Y * 0.55;
            if world.map.raycast(chest, fwd_flat, 2.5).is_some() {
                let e = &mut world.entities[id];
                e.tool = ToolSlot::Spade;
                e.pitch = -0.05;
                inp.rmb_just_pressed = true;
                return inp;
            } else if world.map.raycast(knee, fwd_flat, 2.2).is_some() {
                // Dig through low 1.5-block trench lips!
                let e = &mut world.entities[id];
                e.tool = ToolSlot::Spade;
                e.pitch = -0.35;
                inp.rmb_just_pressed = true;
                return inp;
            } else if to_goal_flat.length_squared() > 0.01 && world.map.raycast(chest, to_goal_flat, 2.5).is_some() {
                let e = &mut world.entities[id];
                e.yaw = (-to_goal_flat.x).atan2(-to_goal_flat.z);
                e.tool = ToolSlot::Spade;
                e.pitch = -0.05;
                inp.rmb_just_pressed = true;
                return inp;
            } else if to_goal_flat.length_squared() > 0.01 && world.map.raycast(knee, to_goal_flat, 2.2).is_some() {
                let e = &mut world.entities[id];
                e.yaw = (-to_goal_flat.x).atan2(-to_goal_flat.z);
                e.tool = ToolSlot::Spade;
                e.pitch = -0.35;
                inp.rmb_just_pressed = true;
                return inp;
            } else if blocks > 0 {
                let e = &mut world.entities[id];
                e.tool = ToolSlot::Block;
                e.pitch = -0.82;
                inp.fire_just_pressed = true;
                inp.jump_just_pressed = true;
                return inp;
            }
        }
        3 => {
            let alt_goal = if has_bridges {
                let alt_x = 256.0;
                Vec3::new(alt_x, world.map.surface_world_y(alt_x, flank_bridge_y), flank_bridge_y)
            } else if allow_flank && !world.meta.flank_waypoints.is_empty() {
                world.meta.flank_waypoints[team_ord % world.meta.flank_waypoints.len()]
            } else {
                world.meta.sector_positions[1]
            };
            let bot = world.entities[id].bot.as_mut().unwrap();
            bot.goal = alt_goal;
            bot.think_timer = 1.6;
            goal = alt_goal;
        }
        _ => {}
    }

    // ---------- 7. MULTILAYER A* NAVIGATION + NATURAL HEAD GLANCES ----------
    world.entities[id].tool = ToolSlot::Weapon;
    // Human tactical top-off reload while safely disengaged (empty-mag always reloads if reserve > 0)
    let e_ro = &world.entities[id];
    let top_off_thr = (weapon.stats().mag_size / 2).max(1);
    let disengaged = last_seen_pos.is_none() && alert_pos.is_none() && suppression < 0.25;
    if e_ro.reload_timer <= 0.0 && e_ro.reserve > 0 && (e_ro.mag == 0 || (disengaged && e_ro.mag <= top_off_thr)) {
        inp.reload = true;
    }
    let avoid_danger = has_enemy_intel || hp < 60.0 || suppression > 0.4;
    let (fwd, right, jump, crouch) = follow_path(world, id, goal, avoid_danger, dt);
    inp.forward = fwd;
    inp.right = right;
    inp.jump_just_pressed = jump;
    inp.crouch = crouch;
    inp.sprint = !crouch;

    if let Some(apos) = alert_pos {
        let to_a = (apos - eye).normalize_or_zero();
        if to_a.length_squared() > 0.01 {
            let ayaw = (-to_a.x).atan2(-to_a.z);
            world.entities[id].yaw = lerp_angle(world.entities[id].yaw, ayaw, (dt * diff.aim_turn_rate()).min(1.0));
        }
    } else {
        let to_g = Vec3::new(goal.x - pos.x, 0.0, goal.z - pos.z).normalize_or_zero();
        if to_g.length_squared() > 0.01 {
            let glance = if (sim_time + scan_phase).sin() > 0.65 { scan_offset } else { 0.0 };
            let gyaw = (-to_g.x).atan2(-to_g.z) + glance;
            world.entities[id].yaw = lerp_angle(world.entities[id].yaw, gyaw, (dt * 4.8).min(1.0));
            world.entities[id].pitch += (0.0 - world.entities[id].pitch) * (dt * 4.0).min(1.0);
        }
    }
    inp
}

#[inline]
fn angle_diff(a: f32, b: f32) -> f32 {
    let mut diff = (b - a) % std::f32::consts::TAU;
    if diff > std::f32::consts::PI {
        diff -= std::f32::consts::TAU;
    } else if diff < -std::f32::consts::PI {
        diff += std::f32::consts::TAU;
    }
    diff
}

#[inline]
fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    a + angle_diff(a, b) * t
}

fn pick_overwatch_spot(spots: &[(bool, Vec3)], is_blue: bool, rank: usize) -> Option<Vec3> {
    let count = spots.iter().filter(|(b, _)| *b == is_blue).count();
    if count == 0 {
        return None;
    }
    spots.iter()
        .filter(|(b, _)| *b == is_blue)
        .nth(rank % count)
        .map(|(_, p)| *p)
}
