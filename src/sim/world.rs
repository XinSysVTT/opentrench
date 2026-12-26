//! Complete headless-compatible simulation world for OpenTrench.
//! Runs AoS 0.75 Intel CTF + Frontline Sectors, rock-solid voxel physics, class-lock rules,
//! stance-aware hitboxes, 32-sound triggers, grenades, debris, kill feed, and 31 smart AI bots.

use glam::{IVec3, Vec3};
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use crate::ai::bot::{AiBuildIntensity, AiDifficulty, BotRole, BotState, SquadKind, SquadOrder};
use crate::ai::pathfind::NavigationService;
use crate::audio::{AudioEvent, SoundCmd};
use crate::sim::physics::{can_stand, PhysicsBody, CROUCH_SPEED, SPRINT_SPEED, WALK_SPEED};
use crate::sim::weapons::{ToolSlot, WeaponKind, BLOCK_PALETTE};
use crate::vxl::collapse::collapse_floating_around;
use crate::vxl::mapgen::{generate_map, MapKind, MapMeta};
use crate::vxl::{VoxelMap, MAP_D, MAP_H, MAP_W, WATER_LEVEL_Z};

pub const BOT_COUNT_PRESETS: [usize; 7] = [0, 8, 16, 24, 31, 47, 63];
pub const MATCH_TIME_LIMIT_SECS: f32 = 600.0;

const BOT_CALLSIGNS: [&str; 32] = [
    "KOWALSKI", "MILLER", "VANCE", "SGT_ROSS", "BRICKLAYER", "SAPPER_JOE", "EAGLE_EYE", "TRENCHRAT",
    "PIPER", "FROST", "WEBER", "RICHTER", "KRAUSE", "SCHULZ", "VOGEL", "BAUER",
    "HOFFMANN", "WAGNER", "ZIMMER", "MULLER", "KELLER", "BRANDT", "HARTMANN", "LINDNER",
    "NOVAK", "BECKER", "KLEIN", "WOLF", "ADLER", "SCHMIDT", "MEYER", "BRAUN",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeOfDay {
    Day,
    Overcast,
    Sunset,
    Night,
}

impl TimeOfDay {
    pub fn name(self) -> &'static str {
        match self {
            TimeOfDay::Day => "DAY",
            TimeOfDay::Overcast => "FOG",
            TimeOfDay::Sunset => "SUNSET",
            TimeOfDay::Night => "NIGHT",
        }
    }

    pub fn next(self) -> Self {
        match self {
            TimeOfDay::Day => TimeOfDay::Overcast,
            TimeOfDay::Overcast => TimeOfDay::Sunset,
            TimeOfDay::Sunset => TimeOfDay::Night,
            TimeOfDay::Night => TimeOfDay::Day,
        }
    }

    pub fn sky_clear(self) -> [f64; 3] {
        match self {
            TimeOfDay::Day => [0.44, 0.66, 0.86],
            TimeOfDay::Overcast => [0.54, 0.58, 0.62],
            TimeOfDay::Sunset => [0.80, 0.44, 0.28],
            TimeOfDay::Night => [0.05, 0.08, 0.16],
        }
    }

    pub fn fog_color_density(self) -> [f32; 4] {
        match self {
            TimeOfDay::Day => [0.58, 0.74, 0.88, 0.0023],
            TimeOfDay::Overcast => [0.60, 0.64, 0.68, 0.0044],
            TimeOfDay::Sunset => [0.84, 0.52, 0.34, 0.0030],
            TimeOfDay::Night => [0.07, 0.10, 0.18, 0.0040],
        }
    }

    pub fn ambient_tint(self) -> [f32; 4] {
        match self {
            TimeOfDay::Day => [1.0, 1.0, 1.0, 0.0],
            TimeOfDay::Overcast => [0.86, 0.88, 0.92, 0.0],
            TimeOfDay::Sunset => [1.08, 0.84, 0.68, 0.25],
            TimeOfDay::Night => [0.44, 0.52, 0.74, 1.0],
        }
    }

    pub fn sun_dir(self) -> [f32; 3] {
        match self {
            TimeOfDay::Day => [0.46, 0.78, 0.42],
            TimeOfDay::Overcast => [0.22, 0.94, 0.22],
            TimeOfDay::Sunset => [0.86, 0.26, 0.44],
            TimeOfDay::Night => [-0.42, 0.72, -0.54],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayerTeamChoice {
    Blue,
    Green,
    Spectator,
}

impl PlayerTeamChoice {
    pub fn name(self) -> &'static str {
        match self {
            PlayerTeamChoice::Blue => "BLUE",
            PlayerTeamChoice::Green => "GREEN",
            PlayerTeamChoice::Spectator => "SPEC",
        }
    }

    pub fn next(self) -> Self {
        match self {
            PlayerTeamChoice::Blue => PlayerTeamChoice::Green,
            PlayerTeamChoice::Green => PlayerTeamChoice::Spectator,
            PlayerTeamChoice::Spectator => PlayerTeamChoice::Blue,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeatherKind {
    Clear,
    Rain,
    Snow,
}

impl WeatherKind {
    pub fn name(self) -> &'static str {
        match self {
            WeatherKind::Clear => "CLEAR",
            WeatherKind::Rain => "RAIN",
            WeatherKind::Snow => "SNOW",
        }
    }

    pub fn next(self) -> Self {
        match self {
            WeatherKind::Clear => WeatherKind::Rain,
            WeatherKind::Rain => WeatherKind::Snow,
            WeatherKind::Snow => WeatherKind::Clear,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatchConfig {
    pub bot_count: usize,
    pub ai_building: AiBuildIntensity,
    pub score_limit: u32,
    pub time_of_day: TimeOfDay,
    pub weather: WeatherKind,
    pub player_team: PlayerTeamChoice,
    pub unlimited_blocks: bool,
    pub ai_trenches: bool,
    pub ai_human_aim: bool,
    pub ai_grenades: bool,
    pub ai_flanking: bool,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            bot_count: 31,
            ai_building: AiBuildIntensity::Normal,
            score_limit: 5,
            time_of_day: TimeOfDay::Day,
            weather: WeatherKind::Clear,
            player_team: PlayerTeamChoice::Blue,
            unlimited_blocks: false,
            ai_trenches: true,
            ai_human_aim: true,
            ai_grenades: true,
            ai_flanking: true,
        }
    }
}

impl MatchConfig {
    pub fn step_bot_count(&mut self, delta: i32) {
        let cur = BOT_COUNT_PRESETS.iter().position(|&v| v >= self.bot_count).unwrap_or(4) as i32;
        let next = (cur + delta).clamp(0, BOT_COUNT_PRESETS.len() as i32 - 1) as usize;
        self.bot_count = BOT_COUNT_PRESETS[next];
    }

    pub fn cycle_score_limit(&mut self) -> u32 {
        self.score_limit = match self.score_limit {
            3 => 5,
            5 => 10,
            _ => 3,
        };
        self.score_limit
    }

    pub fn toggle_ai_trenches_effective(&mut self) -> &'static str {
        let eff_on = self.ai_trenches && self.ai_building != AiBuildIntensity::Off;
        if eff_on {
            self.ai_trenches = false;
            "AI TRENCHES: OFF"
        } else {
            self.ai_trenches = true;
            if self.ai_building == AiBuildIntensity::Off {
                self.ai_building = AiBuildIntensity::Normal;
                "AI TRENCHES: ON (BUILDING: NORMAL)"
            } else {
                "AI TRENCHES: ON"
            }
        }
    }
}

#[derive(Clone)]
pub struct RadioEntry {
    pub text: String,
    pub life: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScreenState {
    MainMenu,
    Playing,
    PauseMenu,
    Victory,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Team {
    Blue = 0,
    Green = 1,
}

impl Team {
    pub fn color(self) -> [u8; 3] {
        match self {
            Team::Blue => [52, 118, 212],
            Team::Green => [62, 168, 76],
        }
    }
    pub fn enemy(self) -> Team {
        match self {
            Team::Blue => Team::Green,
            Team::Green => Team::Blue,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Team::Blue => "BLUE",
            Team::Green => "GREEN",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameMode {
    IntelCtf,
    FrontlineSectors,
    KingOfTheHill,
}

impl GameMode {
    pub fn name(self) -> &'static str {
        match self {
            GameMode::IntelCtf => "INTEL CTF",
            GameMode::FrontlineSectors => "FRONTLINE SECTORS",
            GameMode::KingOfTheHill => "KING OF THE HILL",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitZone {
    Head,
    Torso,
    Limb,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DamageCredit {
    pub attacker_id: usize,
    pub damage: f32,
    pub expire_time: f32,
}

pub struct Entity {
    pub id: usize,
    pub name: String,
    pub team: Team,
    pub is_player: bool,
    pub alive: bool,
    pub respawn_timer: f32,
    pub hp: f32,
    pub body: PhysicsBody,
    pub smooth_eye_y: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub tool: ToolSlot,
    pub prev_tool: ToolSlot,
    pub last_tool: ToolSlot,
    pub weapon: WeaponKind,
    pub mag: u32,
    pub reserve: u32,
    pub blocks: u32,
    pub block_color: [u8; 3],
    pub palette_idx: usize,
    pub grenades: u32,
    pub smokes: u32,
    pub satchels: u32,
    pub cooking_grenade: bool,
    pub grenade_fuse: f32,
    pub fire_cd: f32,
    pub reload_timer: f32,
    pub reload_total: f32,
    pub ads: bool,
    pub ads_blend: f32,
    pub sprinting: bool,
    pub swing_anim: f32,
    pub recoil_kick: f32,
    pub recoil_recover_pitch: f32,
    pub muzzle_flash: f32,
    pub walk_phase: f32,
    pub step_dist_acc: f32,
    pub hit_flinch: f32,
    pub supply_pickup_cd: f32,
    pub kills: u32,
    pub headshots: u32,
    pub assists: u32,
    pub deaths: u32,
    pub caps: u32,
    pub blocks_built: u32,
    pub multi_kill_count: u32,
    pub multi_kill_timer: f32,
    pub martyrdom_until: f32,
    pub kill_streak: u32,
    pub best_streak: u32,
    pub damage_credits: [DamageCredit; 4],
    pub bot: Option<BotState>,
    pub bot_role: BotRole,
}

pub struct Grenade {
    pub pos: Vec3,
    pub vel: Vec3,
    pub fuse: f32,
    pub owner_id: usize,
    pub team: Team,
    pub is_smoke: bool,
}

pub struct SmokeCloud {
    pub pos: Vec3,
    pub radius: f32,
    pub life: f32,
    pub max_life: f32,
    pub emit_acc: f32,
    pub anim_seed: f32,
}

impl SmokeCloud {
    #[inline]
    pub fn effective_scale(&self) -> f32 {
        let ramp_in = ((self.max_life - self.life) / 0.85).clamp(0.25, 1.0);
        let fade_out = (self.life / 2.2).clamp(0.0, 1.0);
        ramp_in * fade_out
    }
}

pub struct Satchel {
    pub pos: Vec3,
    pub voxel: IVec3,
    pub owner_id: usize,
    pub team: Team,
    pub blink: f32,
}

pub struct ArtilleryStrike {
    pub target: Vec3,
    pub owner_id: usize,
    pub team: Team,
    pub warning_timer: f32,
    pub shells_left: u8,
    pub next_shell_cd: f32,
    pub whistle_played: bool,
    pub smoke_acc: f32,
}

pub struct SupplyCrate {
    pub pos: Vec3,
    pub team: Team,
    pub uses_left: u8,
    pub life: f32,
    pub owner_is_player: bool,
}

#[derive(Clone, Copy)]
pub struct SquadPing {
    pub pos: Vec3,
    pub team: Team,
    pub is_enemy: bool,
    pub timer: f32,
    pub target_id: Option<usize>,
    pub spotter_id: Option<usize>,
}

pub struct Tracer {
    pub from: Vec3,
    pub to: Vec3,
    pub color: [f32; 3],
    pub life: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleKind {
    Debris,
    Smoke,
    Splash,
}

pub struct Debris {
    pub pos: Vec3,
    pub vel: Vec3,
    pub color: [f32; 3],
    pub size: f32,
    pub life: f32,
    pub kind: ParticleKind,
}

#[derive(Clone)]
pub struct KillFeedEntry {
    pub text: String,
    pub team: Team,
    pub life: f32,
    pub is_player_involved: bool,
}

pub struct Sector {
    pub label: char,
    pub pos: Vec3,
    pub owner: Option<Team>,
    pub progress: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObjectiveZoneHud {
    pub label: char,
    pub is_hill: bool,
    pub progress: f32,
    pub owner: Option<Team>,
    pub blue_in: i32,
    pub green_in: i32,
    pub contested: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpectatorFollowHud {
    pub entity_id: usize,
    pub team: Team,
    pub weapon: WeaponKind,
    pub hp: f32,
    pub mag: u32,
    pub reserve: u32,
    pub kills: u32,
    pub assists: u32,
    pub deaths: u32,
    pub kill_streak: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlastWarningHud {
    pub pos: Vec3,
    pub dist: f32,
    pub is_artillery: bool,
    pub urgent: bool,
}

pub const INTEL_AUTO_RETURN_SECS: f32 = 25.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmmoPromptKind {
    LowAmmo(u32, bool),
    ReloadNeeded,
    OutOfAmmo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompassMarkerKind {
    Sector { label: char, owner: Option<Team> },
    Hill { owner: Option<Team> },
    Intel { team: Team, is_friendly_alert: bool },
    ReturnBase,
    SquadPing { is_enemy: bool },
    SupplyCrate { urgent: bool },
    Danger { is_artillery: bool },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompassMarker {
    pub kind: CompassMarkerKind,
    pub pos: Vec3,
    pub bearing_deg: f32,
    pub dist: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CrosshairTarget {
    pub entity_id: usize,
    pub name: String,
    pub team: Team,
    pub is_ally: bool,
    pub hp: f32,
    pub dist: f32,
    pub carrying_intel: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntelHudState {
    Safe,
    CarriedByPlayer,
    CarriedByAlly,
    CarriedByEnemy,
    CarriedSpectator,
    Dropped,
}

pub struct IntelFlag {
    pub team: Team,
    pub home_pos: Vec3,
    pub pos: Vec3,
    pub carrier_id: Option<usize>,
    pub drop_timer: f32,
}

impl IntelFlag {
    /// Single source of truth for whether an uncarried flag is displaced/dropped from home.
    #[inline]
    pub fn is_dropped(&self) -> bool {
        self.carrier_id.is_none() && self.pos.distance(self.home_pos) > 2.0
    }
}

#[derive(Default)]
pub struct InputState {
    pub forward: f32,
    pub right: f32,
    pub jump_just_pressed: bool,
    pub jump_held: bool,
    pub sprint: bool,
    pub crouch: bool,
    pub fire_held: bool,
    pub fire_just_pressed: bool,
    pub fire_just_released: bool,
    pub rmb_held: bool,
    pub rmb_just_pressed: bool,
    pub rmb_just_released: bool,
    pub detonate_pressed: bool,
    pub drop_supply_pressed: bool,
    pub ping_pressed: bool,
    pub build_barricade_pressed: bool,
    pub reload: bool,
}

pub struct GameWorld {
    pub map: VoxelMap,
    pub meta: MapMeta,
    pub nav: NavigationService,
    pub map_kind: MapKind,
    pub custom_map_loaded: bool,
    pub seed: u64,
    pub mode: GameMode,
    pub screen: ScreenState,
    pub difficulty: AiDifficulty,
    pub config: MatchConfig,
    pub sfx_volume: f32,
    pub pending_weapon: WeaponKind,
    pub entities: Vec<Entity>,
    pub grenades: Vec<Grenade>,
    pub smoke_clouds: Vec<SmokeCloud>,
    pub placed_satchels: Vec<Satchel>,
    pub artillery_strikes: Vec<ArtilleryStrike>,
    pub player_artillery_cd: f32,
    pub ai_artillery_cd: [f32; 2],
    pub supply_crates: Vec<SupplyCrate>,
    pub player_supply_cd: f32,
    pub ai_supply_cd: [f32; 2],
    pub squad_ping: Option<SquadPing>,
    pub player_ping_cd: f32,
    pub player_barricade_cd: f32,
    pub spec_follow_id: Option<usize>,
    pub tracers: Vec<Tracer>,
    pub debris: Vec<Debris>,
    pub kill_feed: Vec<KillFeedEntry>,
    pub radio_feed: Vec<RadioEntry>,
    pub radio_cd: f32,
    pub sector_score_timer: f32,
    pub sector_scoring_team: Option<Team>,
    pub sectors: [Sector; 3],
    pub intels: [IntelFlag; 2],
    pub blue_score: u32,
    pub green_score: u32,
    pub score_limit: u32,
    pub winner: Option<Team>,
    pub squad_order: SquadOrder,
    pub hitmarker_timer: f32,
    pub hitmarker_headshot: bool,
    pub kill_banner_text: String,
    pub kill_banner_timer: f32,
    pub kill_banner_headshot: bool,
    pub kill_banner_afterlife: bool,
    pub assist_banner_text: String,
    pub assist_banner_timer: f32,
    pub toast_text: String,
    pub toast_timer: f32,
    pub damage_flash: f32,
    pub screen_shake: f32,
    pub flash_pos: Vec3,
    pub flash_intensity: f32,
    pub damage_dir_yaw: Option<f32>,
    pub damage_dir_timer: f32,
    pub last_killer_id: Option<usize>,
    pub last_killer_weapon: String,
    pub last_killer_headshot: bool,
    pub last_killer_dist: Option<f32>,
    pub block_line_start: Option<IVec3>,
    pub spec_pos: Vec3,
    pub spec_yaw: f32,
    pub spec_pitch: f32,
    pub scoreboard_open: bool,
    pub map_overlay_open: bool,
    pub audio_events: Vec<SoundCmd>,
    pub distant_shots_this_frame: u8,
    pub weather_audio_cd: f32,
    pub low_hp_pulse_cd: f32,
    pub collapse_audio_cd: f32,
    pub resupply_toast_cd: f32,
    pub time: f32,
    pub match_time: f32,
    pub team_kills: [u32; 2],
    pub team_caps: [u32; 2],
    pub rng: StdRng,
    pub collapsed_total: usize,
    pub blocks_placed_total: usize,
    pub blocks_dug_total: usize,
}

impl GameWorld {
    pub fn new(map_kind: MapKind, seed: u64, mode: GameMode) -> Self {
        Self::new_with_config(map_kind, seed, mode, MatchConfig::default())
    }

    pub fn new_with_config(map_kind: MapKind, seed: u64, mode: GameMode, config: MatchConfig) -> Self {
        let (map, meta) = generate_map(map_kind, seed);
        let mut nav = NavigationService::new(&map, &meta.bridge_ys);
        nav.set_frame_budget(config.bot_count);
        let rng = StdRng::seed_from_u64(seed ^ 0x5A5A5A);

        let sectors = [
            Sector { label: 'A', pos: meta.sector_positions[0], owner: Some(Team::Blue), progress: 1.0 },
            Sector { label: 'B', pos: meta.sector_positions[1], owner: None, progress: 0.0 },
            Sector { label: 'C', pos: meta.sector_positions[2], owner: Some(Team::Green), progress: -1.0 },
        ];
        let intels = [
            IntelFlag { team: Team::Blue, home_pos: meta.blue_intel, pos: meta.blue_intel, carrier_id: None, drop_timer: 0.0 },
            IntelFlag { team: Team::Green, home_pos: meta.green_intel, pos: meta.green_intel, carrier_id: None, drop_timer: 0.0 },
        ];

        let initial_spec_pos = meta.sector_positions[1] + Vec3::new(0.0, 40.0, 68.0);
        let mut w = Self {
            map,
            meta,
            nav,
            map_kind,
            custom_map_loaded: false,
            seed,
            mode,
            screen: ScreenState::MainMenu,
            difficulty: AiDifficulty::Veteran,
            config,
            sfx_volume: 1.0,
            pending_weapon: WeaponKind::Rifle,
            entities: Vec::new(),
            grenades: Vec::new(),
            smoke_clouds: Vec::new(),
            placed_satchels: Vec::new(),
            artillery_strikes: Vec::new(),
            player_artillery_cd: 0.0,
            ai_artillery_cd: [24.0, 28.0],
            supply_crates: Vec::new(),
            player_supply_cd: 0.0,
            ai_supply_cd: [12.0, 14.0],
            squad_ping: None,
            player_ping_cd: 0.0,
            player_barricade_cd: 0.0,
            spec_follow_id: None,
            tracers: Vec::new(),
            debris: Vec::new(),
            kill_feed: Vec::new(),
            radio_feed: Vec::new(),
            radio_cd: 0.0,
            sector_score_timer: 12.0,
            sector_scoring_team: None,
            sectors,
            intels,
            blue_score: 0,
            green_score: 0,
            score_limit: config.score_limit,
            winner: None,
            squad_order: SquadOrder::Assault,
            hitmarker_timer: 0.0,
            hitmarker_headshot: false,
            kill_banner_text: String::new(),
            kill_banner_timer: 0.0,
            kill_banner_headshot: false,
            kill_banner_afterlife: false,
            assist_banner_text: String::new(),
            assist_banner_timer: 0.0,
            toast_text: String::new(),
            toast_timer: 0.0,
            damage_flash: 0.0,
            screen_shake: 0.0,
            flash_pos: Vec3::ZERO,
            flash_intensity: 0.0,
            damage_dir_yaw: None,
            damage_dir_timer: 0.0,
            last_killer_id: None,
            last_killer_weapon: String::new(),
            last_killer_headshot: false,
            last_killer_dist: None,
            block_line_start: None,
            spec_pos: initial_spec_pos,
            spec_yaw: 0.0,
            spec_pitch: -0.45,
            scoreboard_open: false,
            map_overlay_open: false,
            audio_events: Vec::new(),
            distant_shots_this_frame: 0,
            weather_audio_cd: 0.0,
            low_hp_pulse_cd: 0.15,
            collapse_audio_cd: 0.0,
            resupply_toast_cd: 0.0,
            time: 0.0,
            match_time: 0.0,
            team_kills: [0, 0],
            team_caps: [0, 0],
            rng,
            collapsed_total: 0,
            blocks_placed_total: 0,
            blocks_dug_total: 0,
        };

        let p_team = if config.player_team == PlayerTeamChoice::Green { Team::Green } else { Team::Blue };
        let p_spawn = if p_team == Team::Blue { w.meta.blue_spawns[0] } else { w.meta.green_spawns[0] };
        let p_spawn = Vec3::new(p_spawn.x, w.map.surface_world_y(p_spawn.x, p_spawn.z), p_spawn.z);
        w.entities.push(w.make_entity(0, "YOU".into(), p_team, true, WeaponKind::Rifle, BotRole::Rifleman, p_spawn));
        let to_mid = Vec3::new(w.meta.sector_positions[1].x - p_spawn.x, 0.0, w.meta.sector_positions[1].z - p_spawn.z);
        w.entities[0].yaw = if to_mid.length_squared() > 0.01 {
            (-to_mid.x).atan2(-to_mid.z)
        } else if p_team == Team::Blue {
            -std::f32::consts::FRAC_PI_2
        } else {
            std::f32::consts::FRAC_PI_2
        };
        w.entities[0].pitch = -0.05;
        if config.player_team == PlayerTeamChoice::Spectator {
            w.entities[0].alive = false;
        }

        w.rebuild_bots();
        w
    }

    pub fn display_map_name(&self) -> &'static str {
        if self.custom_map_loaded { "Custom VXL" } else { self.map_kind.name() }
    }

    pub fn map_selector_label(&self) -> String {
        if self.custom_map_loaded {
            "CUSTOM VXL".to_string()
        } else {
            format!("{:02}/{:02} {}", self.map_kind.index(), MapKind::COUNT, self.map_kind.name().to_uppercase())
        }
    }

    /// Replaces terrain with an imported `.vxl` map, clearing stale authored metadata
    /// (overwatch spots, bridges) and re-projecting tents, intel, spawns & sectors onto the new surface.
    pub fn load_custom_map(&mut self, mut map: VoxelMap) {
        map.mark_all_dirty();
        map.rebuild_minimap_full();
        self.map = map;
        self.custom_map_loaded = true;
        self.meta.overwatch_spots.clear();
        self.meta.bridge_ys.clear();
        self.meta.play_bounds = (64, 448, 64, 448);
        self.meta.flank_waypoints.clear();
        self.meta.blue_tent.y = self.map.surface_world_y(self.meta.blue_tent.x, self.meta.blue_tent.z);
        self.meta.green_tent.y = self.map.surface_world_y(self.meta.green_tent.x, self.meta.green_tent.z);
        self.meta.blue_intel.y = self.map.surface_world_y(self.meta.blue_intel.x, self.meta.blue_intel.z);
        self.meta.green_intel.y = self.map.surface_world_y(self.meta.green_intel.x, self.meta.green_intel.z);
        for sp in &mut self.meta.blue_spawns {
            sp.y = self.map.surface_world_y(sp.x, sp.z);
        }
        for sp in &mut self.meta.green_spawns {
            sp.y = self.map.surface_world_y(sp.x, sp.z);
        }
        for pos in &mut self.meta.sector_positions {
            pos.y = self.map.surface_world_y(pos.x, pos.z);
        }
        for (i, sec) in self.sectors.iter_mut().enumerate() {
            sec.pos = self.meta.sector_positions[i];
        }
        self.intels[0].home_pos = self.meta.blue_intel;
        self.intels[0].pos = self.meta.blue_intel;
        self.intels[0].drop_timer = 0.0;
        self.intels[1].home_pos = self.meta.green_intel;
        self.intels[1].pos = self.meta.green_intel;
        self.intels[1].drop_timer = 0.0;
        self.nav = NavigationService::new(&self.map, &[]);
        self.nav.set_frame_budget(self.config.bot_count);
        self.reset_objectives();
        self.play_again();
    }

    pub fn grid_coord(pos: Vec3) -> String {
        let cols = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];
        let ci = ((pos.x / MAP_W as f32) * 8.0).floor().clamp(0.0, 7.0) as usize;
        let ri = ((pos.z / MAP_D as f32) * 8.0).floor().clamp(0.0, 7.0) as usize + 1;
        format!("{}{}", cols[ci], ri)
    }

    /// 3D Bresenham voxel line for classic AoS drag-to-build block lines (capped at `max_len`).
    pub fn compute_block_line(a: IVec3, b: IVec3, max_len: usize) -> Vec<IVec3> {
        let mut out = Vec::with_capacity(max_len);
        let mut x = a.x;
        let mut y = a.y;
        let mut z = a.z;
        let dx = (b.x - a.x).abs();
        let dy = (b.y - a.y).abs();
        let dz = (b.z - a.z).abs();
        let sx = if b.x >= a.x { 1 } else { -1 };
        let sy = if b.y >= a.y { 1 } else { -1 };
        let sz = if b.z >= a.z { 1 } else { -1 };
        let dm = dx.max(dy).max(dz);
        out.push(a);
        if dm == 0 {
            return out;
        }
        let mut ex = dm / 2;
        let mut ey = dm / 2;
        let mut ez = dm / 2;
        for _ in 0..dm {
            if out.len() >= max_len {
                break;
            }
            ex -= dx;
            if ex < 0 { ex += dm; x += sx; }
            ey -= dy;
            if ey < 0 { ey += dm; y += sy; }
            ez -= dz;
            if ez < 0 { ez += dm; z += sz; }
            out.push(IVec3::new(x, y, z));
        }
        out
    }

    pub fn apply_player_team_choice(&mut self, choice: PlayerTeamChoice) {
        self.drop_player_intel();
        self.config.player_team = choice;
        match choice {
            PlayerTeamChoice::Blue => {
                self.entities[0].team = Team::Blue;
                self.entities[0].alive = true;
            }
            PlayerTeamChoice::Green => {
                self.entities[0].team = Team::Green;
                self.entities[0].alive = true;
            }
            PlayerTeamChoice::Spectator => {
                self.entities[0].team = Team::Blue;
                self.entities[0].alive = false;
                self.block_line_start = None;
            }
        }
        self.rebuild_bots();
        if self.screen == ScreenState::Playing && choice != PlayerTeamChoice::Spectator {
            self.respawn_entity(0);
        }
    }

    pub fn rebuild_bots(&mut self) {
        // Clear bot-owned grenades, satchels & artillery strikes so reduced bot counts never leave stale owner_id references
        // (preserve active player-owned artillery barrages so adjusting bot count never wastes a player's cooldown!)
        self.grenades.clear();
        self.placed_satchels.clear();
        self.artillery_strikes.retain(|s| s.owner_id == 0);
        // Return any intel carried by removed bots
        for intel in &mut self.intels {
            if let Some(cid) = intel.carrier_id {
                if cid > 0 {
                    intel.carrier_id = None;
                    intel.pos = intel.home_pos;
                    intel.drop_timer = 0.0;
                }
            }
        }
        self.entities.truncate(1);
        // Clear retained player's damage credits so removed bot IDs never transfer assists to replacements!
        self.entities[0].damage_credits = [DamageCredit::default(); 4];
        if self.squad_ping.is_some_and(|pg| pg.target_id.is_some() || pg.spotter_id.is_some()) {
            self.squad_ping = None;
        }
        self.spec_follow_id = None;
        self.clear_last_killer();
        self.nav.set_frame_budget(self.config.bot_count);

        let bot_count = self.config.bot_count;
        if bot_count == 0 {
            return;
        }
        let (blue_bots, green_bots) = match self.config.player_team {
            PlayerTeamChoice::Green => (bot_count - bot_count / 2, bot_count / 2),
            _ => (bot_count / 2, bot_count - bot_count / 2),
        };

        // Deterministic shuffled callsign pool per seed
        let mut names: Vec<&str> = BOT_CALLSIGNS.to_vec();
        let mut shuf = StdRng::seed_from_u64(self.seed ^ 0xC0FFEE);
        for i in (1..names.len()).rev() {
            let j = shuf.gen_range(0..=i);
            names.swap(i, j);
        }

        let mut next_id = 1usize;
        // Interleave Blue & Green bots so both teams share the A* frame budget 50/50 every tick!
        let max_side = blue_bots.max(green_bots);
        for local_i in 0..max_side {
            for (team, count) in [(Team::Blue, blue_bots), (Team::Green, green_bots)] {
                if local_i >= count {
                    continue;
                }
                let role = match local_i % 4 {
                    0 => BotRole::Sapper,
                    1 => BotRole::Rifleman,
                    2 => BotRole::Breacher,
                    _ => BotRole::Defender,
                };
                let squad = match (local_i / 4) % 4 {
                    0 => SquadKind::BravoCenter,
                    1 => SquadKind::AlphaFlank,
                    2 => SquadKind::CharlieOverwatch,
                    _ => SquadKind::DeltaDefense,
                };
                let weapon = match role {
                    BotRole::Rifleman if squad == SquadKind::CharlieOverwatch => WeaponKind::Sniper,
                    BotRole::Defender if squad == SquadKind::BravoCenter => WeaponKind::Lmg,
                    BotRole::Rifleman | BotRole::Defender => WeaponKind::Rifle,
                    BotRole::Breacher => if local_i % 8 == 2 { WeaponKind::Shotgun } else { WeaponKind::Smg },
                    BotRole::Sapper => WeaponKind::Smg,
                };
                let spawns = if team == Team::Blue { &self.meta.blue_spawns } else { &self.meta.green_spawns };
                let sp = spawns[local_i % spawns.len()];
                let name_idx = next_id - 1;
                let base_name = names[name_idx % names.len()];
                let name = if name_idx >= names.len() {
                    format!("{}{}", base_name, (name_idx / names.len()) + 1)
                } else {
                    base_name.to_string()
                };
                let mut e = self.make_entity(next_id, name, team, false, weapon, role, sp);
                e.bot = Some(BotState::new(next_id as u64 * 1337 + self.seed, squad, role));
                let to_mid = Vec3::new(self.meta.sector_positions[1].x - sp.x, 0.0, self.meta.sector_positions[1].z - sp.z);
                e.yaw = if to_mid.length_squared() > 0.01 {
                    (-to_mid.x).atan2(-to_mid.z)
                } else if team == Team::Blue {
                    -std::f32::consts::FRAC_PI_2
                } else {
                    std::f32::consts::FRAC_PI_2
                };
                self.entities.push(e);
                next_id += 1;
            }
        }

        // Team-symmetric sniper-priority overwatch ranks so Bolt-Action Snipers always take slot 0!
        for team in [Team::Blue, Team::Green] {
            let mut rank: u8 = 0;
            for pass_sniper in [true, false] {
                for e in self.entities.iter_mut().skip(1) {
                    if e.team != team {
                        continue;
                    }
                    let is_sniper = e.weapon == WeaponKind::Sniper;
                    if is_sniper != pass_sniper {
                        continue;
                    }
                    if let Some(ref mut bot) = e.bot {
                        if bot.squad == SquadKind::CharlieOverwatch {
                            bot.overwatch_rank = rank;
                            rank = rank.saturating_add(1);
                        }
                    }
                }
            }
        }
    }

    pub fn push_radio(&mut self, team: Team, sender: &str, msg: &str) {
        if self.radio_cd > 0.0 || self.screen == ScreenState::MainMenu {
            return;
        }
        let show = match self.config.player_team {
            PlayerTeamChoice::Spectator => true,
            _ => team == self.entities[0].team,
        };
        if !show {
            return;
        }
        self.radio_cd = 3.0;
        let text = if self.config.player_team == PlayerTeamChoice::Spectator {
            let tag = if team == Team::Blue { "[B]" } else { "[G]" };
            format!("{tag} {sender}: {msg}")
        } else {
            format!("{sender}: {msg}")
        };
        self.radio_feed.insert(0, RadioEntry { text, life: 6.5 });
        if self.radio_feed.len() > 3 {
            self.radio_feed.truncate(3);
        }
        if self.screen == ScreenState::Playing {
            self.audio_events.push(SoundCmd::spatial(AudioEvent::SquadOrder, 0.26, 1.05));
        }
    }

    /// Zero-alloc radio callout helper that checks cooldown/visibility before touching `name`.
    pub fn push_radio_from(&mut self, id: usize, msg: &str) -> bool {
        if self.radio_cd > 0.0 || self.screen == ScreenState::MainMenu || id >= self.entities.len() {
            return false;
        }
        let team = self.entities[id].team;
        let show = match self.config.player_team {
            PlayerTeamChoice::Spectator => true,
            _ => team == self.entities[0].team,
        };
        if !show {
            return false;
        }
        self.radio_cd = 3.0;
        let text = if self.config.player_team == PlayerTeamChoice::Spectator {
            let tag = if team == Team::Blue { "[B]" } else { "[G]" };
            format!("{tag} {}: {msg}", self.entities[id].name)
        } else {
            format!("{}: {msg}", self.entities[id].name)
        };
        self.radio_feed.insert(0, RadioEntry { text, life: 6.5 });
        if self.radio_feed.len() > 3 {
            self.radio_feed.truncate(3);
        }
        if self.screen == ScreenState::Playing {
            self.audio_events.push(SoundCmd::spatial(AudioEvent::SquadOrder, 0.26, 1.05));
        }
        true
    }

    fn make_entity(&self, id: usize, name: String, team: Team, is_player: bool, weapon: WeaponKind, role: BotRole, pos: Vec3) -> Entity {
        let st = weapon.stats();
        let body = PhysicsBody::new(pos);
        let smooth_eye_y = body.eye_pos().y;
        Entity {
            id,
            name,
            team,
            is_player,
            alive: true,
            respawn_timer: 0.0,
            hp: 100.0,
            body,
            smooth_eye_y,
            yaw: 0.0,
            pitch: 0.0,
            tool: ToolSlot::Weapon,
            prev_tool: ToolSlot::Weapon,
            last_tool: ToolSlot::Block,
            weapon,
            mag: st.mag_size,
            reserve: st.reserve_max,
            blocks: 50,
            block_color: BLOCK_PALETTE[0],
            palette_idx: 0,
            grenades: 3,
            smokes: 2,
            satchels: 2,
            cooking_grenade: false,
            grenade_fuse: 3.0,
            fire_cd: 0.0,
            reload_timer: 0.0,
            reload_total: st.reload_time,
            ads: false,
            ads_blend: 0.0,
            sprinting: false,
            swing_anim: 0.0,
            recoil_kick: 0.0,
            recoil_recover_pitch: 0.0,
            muzzle_flash: 0.0,
            walk_phase: 0.0,
            step_dist_acc: 0.0,
            hit_flinch: 0.0,
            supply_pickup_cd: 0.0,
            kills: 0,
            headshots: 0,
            assists: 0,
            deaths: 0,
            caps: 0,
            blocks_built: 0,
            multi_kill_count: 0,
            multi_kill_timer: 0.0,
            martyrdom_until: -1.0,
            kill_streak: 0,
            best_streak: 0,
            damage_credits: [DamageCredit::default(); 4],
            bot: None,
            bot_role: role,
        }
    }

    pub fn listener_pos(&self) -> Vec3 {
        if self.config.player_team == PlayerTeamChoice::Spectator {
            self.spec_pos
        } else {
            self.entities[0].body.pos
        }
    }

    pub fn look_dir(yaw: f32, pitch: f32) -> Vec3 {
        let cp = pitch.cos();
        Vec3::new(-yaw.sin() * cp, pitch.sin(), -yaw.cos() * cp).normalize_or_zero()
    }

    pub fn player(&self) -> &Entity {
        &self.entities[0]
    }

    pub fn player_mut(&mut self) -> &mut Entity {
        &mut self.entities[0]
    }

    pub fn player_at_tent(&self) -> bool {
        let tent = if self.entities[0].team == Team::Blue { self.meta.blue_tent } else { self.meta.green_tent };
        self.entities[0].body.pos.distance(tent) < 6.5
    }

    pub fn show_toast(&mut self, msg: impl Into<String>, secs: f32) {
        self.toast_text = msg.into();
        self.toast_timer = secs;
    }

    pub fn cycle_squad_order(&mut self) {
        self.squad_order = self.squad_order.next();
        if !self.config.ai_flanking && self.squad_order == SquadOrder::Flank {
            self.squad_order = self.squad_order.next();
        }
        self.show_toast(format!("SQUAD ORDER: {}", self.squad_order.label(self.mode)), 2.4);
        self.audio_events.push(SoundCmd::new(AudioEvent::SquadOrder));
    }

    /// Authentic class change rule: instant on Main Menu or inside friendly Command Tent;
    /// otherwise queued for next respawn (or Redeploy) so players never hot-swap mid-firefight!
    pub fn select_player_class(&mut self, wk: WeaponKind) {
        self.pending_weapon = wk;
        if self.screen == ScreenState::MainMenu || self.player_at_tent() {
            let st = wk.stats();
            let p = &mut self.entities[0];
            let changed = p.weapon != wk;
            p.weapon = wk;
            if changed {
                p.mag = st.mag_size;
                p.reserve = st.reserve_max;
                p.reload_timer = 0.0;
                p.reload_total = st.reload_time;
            }
            p.fire_cd = p.fire_cd.max(0.12);
            self.audio_events.push(SoundCmd::new(AudioEvent::ReloadFinish));
            if self.screen != ScreenState::MainMenu {
                self.show_toast(format!("EQUIPPED {} AT COMMAND TENT", wk.name().to_uppercase()), 2.6);
            }
        } else {
            self.audio_events.push(SoundCmd::new(AudioEvent::UiClick));
            self.show_toast(
                format!("NEXT SPAWN: {} (VISIT TENT OR REDEPLOY)", wk.name().to_uppercase()),
                3.2,
            );
        }
    }

    pub fn drop_player_intel(&mut self) {
        let ppos = self.entities[0].body.pos;
        for intel in &mut self.intels {
            if intel.carrier_id == Some(0) {
                intel.carrier_id = None;
                intel.drop_timer = 0.0;
                let drop_pos = Vec3::new(ppos.x, self.map.ground_world_y_near(ppos.x, ppos.z, ppos.y), ppos.z);
                if drop_pos.distance(intel.home_pos) <= 2.0 {
                    intel.pos = intel.home_pos;
                } else {
                    intel.pos = drop_pos;
                }
            }
        }
    }

    pub fn reset_objectives(&mut self) {
        self.grenades.clear();
        self.smoke_clouds.clear();
        self.placed_satchels.clear();
        self.artillery_strikes.clear();
        self.player_artillery_cd = 0.0;
        self.ai_artillery_cd = [24.0, 28.0];
        self.supply_crates.clear();
        self.player_supply_cd = 0.0;
        self.ai_supply_cd = [12.0, 14.0];
        self.squad_ping = None;
        self.player_ping_cd = 0.0;
        self.player_barricade_cd = 0.0;
        self.spec_follow_id = None;
        self.weather_audio_cd = 0.0;
        self.collapse_audio_cd = 0.0;
        self.tracers.clear();
        self.debris.clear();
        self.kill_feed.clear();
        self.radio_feed.clear();
        self.hitmarker_timer = 0.0;
        self.kill_banner_timer = 0.0;
        self.kill_banner_headshot = false;
        self.kill_banner_afterlife = false;
        self.assist_banner_text.clear();
        self.assist_banner_timer = 0.0;
        self.damage_flash = 0.0;
        self.screen_shake = 0.0;
        self.block_line_start = None;
        self.scoreboard_open = false;
        self.clear_last_killer();
        self.damage_dir_yaw = None;
        self.damage_dir_timer = 0.0;
        self.blue_score = 0;
        self.green_score = 0;
        self.winner = None;
        self.match_time = 0.0;
        self.team_kills = [0, 0];
        self.team_caps = [0, 0];
        self.sector_score_timer = if self.mode == GameMode::KingOfTheHill { 8.0 } else { 12.0 };
        self.sector_scoring_team = None;
        self.sectors[0].pos = self.meta.sector_positions[0];
        self.sectors[0].owner = Some(Team::Blue);
        self.sectors[0].progress = 1.0;
        self.sectors[1].pos = self.meta.sector_positions[1];
        self.sectors[1].owner = None;
        self.sectors[1].progress = 0.0;
        self.sectors[2].pos = self.meta.sector_positions[2];
        self.sectors[2].owner = Some(Team::Green);
        self.sectors[2].progress = -1.0;
        for intel in &mut self.intels {
            intel.carrier_id = None;
            intel.pos = intel.home_pos;
            intel.drop_timer = 0.0;
        }
    }

    fn clear_last_killer(&mut self) {
        self.last_killer_id = None;
        self.last_killer_weapon.clear();
        self.last_killer_headshot = false;
        self.last_killer_dist = None;
    }

    pub fn reset_match_stats(&mut self) {
        self.match_time = 0.0;
        self.team_kills = [0, 0];
        self.team_caps = [0, 0];
        self.low_hp_pulse_cd = 0.15;
        self.clear_last_killer();
        for e in &mut self.entities {
            e.kills = 0;
            e.headshots = 0;
            e.assists = 0;
            e.deaths = 0;
            e.caps = 0;
            e.blocks_built = 0;
            e.multi_kill_count = 0;
            e.multi_kill_timer = 0.0;
            e.kill_streak = 0;
            e.martyrdom_until = -1.0;
            e.best_streak = 0;
            e.damage_credits = [DamageCredit::default(); 4];
        }
    }

    pub fn deploy_from_main_menu(&mut self) {
        self.reset_objectives();
        self.reset_match_stats();
        self.screen = ScreenState::Playing;
        self.map_overlay_open = false;
        if self.config.player_team == PlayerTeamChoice::Spectator {
            self.entities[0].alive = false;
            self.spec_pos = self.meta.sector_positions[1] + Vec3::new(0.0, 40.0, 68.0);
            self.spec_yaw = 0.0;
            self.spec_pitch = -0.45;
            self.show_toast("SPECTATOR MODE: WASD + SPACE/C FLY", 3.2);
        } else {
            self.respawn_entity(0);
            self.entities[0].tool = ToolSlot::Weapon;
            self.entities[0].prev_tool = ToolSlot::Weapon;
            self.entities[0].last_tool = ToolSlot::Block;
            self.show_toast(format!("DEPLOYED: {}", self.pending_weapon.name().to_uppercase()), 2.6);
            self.audio_events.push(SoundCmd::new(AudioEvent::ReloadFinish));
        }
    }

    pub fn play_again(&mut self) {
        self.reset_objectives();
        self.reset_match_stats();
        for e in &mut self.entities {
            if !e.is_player {
                e.alive = true;
            }
        }
        self.screen = ScreenState::Playing;
        self.map_overlay_open = false;
        for i in 1..self.entities.len() {
            self.respawn_entity(i);
        }
        if self.config.player_team != PlayerTeamChoice::Spectator {
            self.respawn_entity(0);
        }
        self.show_toast("NEW MATCH STARTED!", 2.4);
    }

    pub fn redeploy_player(&mut self) {
        if self.config.player_team == PlayerTeamChoice::Spectator {
            self.screen = ScreenState::Playing;
            self.map_overlay_open = false;
            return;
        }
        self.drop_player_intel();
        self.screen = ScreenState::Playing;
        self.map_overlay_open = false;
        self.respawn_entity(0);
        self.entities[0].tool = ToolSlot::Weapon;
        self.entities[0].prev_tool = ToolSlot::Weapon;
        self.entities[0].last_tool = ToolSlot::Block;
        self.show_toast(format!("REDEPLOYED: {}", self.pending_weapon.name().to_uppercase()), 2.6);
        self.audio_events.push(SoundCmd::new(AudioEvent::ReloadFinish));
    }

    pub fn step(&mut self, player_input: &InputState, dt: f32) {
        let dt = dt.min(0.05);
        // Truly pause the simulation when PauseMenu or Victory is open
        if matches!(self.screen, ScreenState::PauseMenu | ScreenState::Victory) {
            return;
        }

        self.time += dt;
        if self.screen == ScreenState::Playing && self.winner.is_none() {
            self.match_time += dt;
        }
        self.nav.begin_frame(&mut self.map, dt);
        self.distant_shots_this_frame = 0;
        self.weather_audio_cd = (self.weather_audio_cd - dt).max(0.0);
        self.collapse_audio_cd = (self.collapse_audio_cd - dt).max(0.0);
        if self.screen == ScreenState::Playing
            && self.config.weather != WeatherKind::Clear
            && self.weather_audio_cd <= 0.0
        {
            self.weather_audio_cd = 1.35;
            let (gain, pitch) = if self.config.weather == WeatherKind::Rain {
                (0.22, 1.12)
            } else {
                (0.16, 0.72)
            };
            self.audio_events.push(SoundCmd::spatial(AudioEvent::WeatherAmbient, gain, pitch));
        }
        self.hitmarker_timer = (self.hitmarker_timer - dt).max(0.0);
        self.kill_banner_timer = (self.kill_banner_timer - dt).max(0.0);
        if self.kill_banner_timer <= 0.0 {
            self.kill_banner_afterlife = false;
        }
        self.assist_banner_timer = (self.assist_banner_timer - dt).max(0.0);
        if self.assist_banner_timer <= 0.0 {
            self.assist_banner_text.clear();
        }
        self.toast_timer = (self.toast_timer - dt).max(0.0);
        self.damage_flash = (self.damage_flash - dt * 1.8).max(0.0);
        self.screen_shake = (self.screen_shake - dt * 3.2).max(0.0);
        self.player_ping_cd = (self.player_ping_cd - dt).max(0.0);
        self.player_barricade_cd = (self.player_barricade_cd - dt).max(0.0);
        if let Some(mut ping) = self.squad_ping {
            ping.timer -= dt;
            if ping.timer <= 0.0 {
                self.squad_ping = None;
            } else if let Some(tid) = ping.target_id {
                if tid >= self.entities.len()
                    || !self.entities[tid].alive
                    || self.entities[tid].team == ping.team
                {
                    self.squad_ping = None;
                } else {
                    let tpos = self.entities[tid].body.pos + Vec3::Y * 1.2;
                    let spotter_smoked = ping.spotter_id
                        .filter(|&sid| sid < self.entities.len() && self.entities[sid].alive && self.entities[sid].team == ping.team)
                        .is_some_and(|sid| self.is_smoke_occluded(self.entities[sid].body.eye_pos(), tpos));
                    if self.is_smoke_occluded(tpos, tpos) || spotter_smoked {
                        // Smoke (immersed target or intervening sightline) breaks live tracking lock, leaving static last-known position
                        ping.target_id = None;
                        ping.spotter_id = None;
                        self.squad_ping = Some(ping);
                    } else {
                        ping.pos = tpos;
                        self.squad_ping = Some(ping);
                    }
                }
            } else {
                self.squad_ping = Some(ping);
            }
        }
        self.flash_intensity = (self.flash_intensity - dt * 4.8).max(0.0);
        self.damage_dir_timer = (self.damage_dir_timer - dt).max(0.0);
        if self.damage_dir_timer <= 0.0 {
            self.damage_dir_yaw = None;
        }
        self.resupply_toast_cd = (self.resupply_toast_cd - dt).max(0.0);
        self.radio_cd = (self.radio_cd - dt).max(0.0);

        // Spectator free-fly camera movement (manual input seamlessly exits follow-cam!)
        if self.screen == ScreenState::Playing && self.config.player_team == PlayerTeamChoice::Spectator {
            if let Some(fid) = self.spec_follow_id {
                if !self.entities.get(fid).is_some_and(|e| e.alive) {
                    self.spec_follow_id = None;
                }
            }
            let manual_move = player_input.forward.abs() > 0.05
                || player_input.right.abs() > 0.05
                || player_input.jump_held
                || player_input.jump_just_pressed
                || player_input.crouch
                || player_input.fire_held;
            if manual_move {
                self.spec_follow_id = None;
            }
            if let Some(fid) = self.spec_follow_id {
                if let Some(fe) = self.entities.get(fid).filter(|e| e.alive) {
                    let target_pt = fe.body.pos + Vec3::Y * 1.5;
                    let fwd_flat = Vec3::new(-fe.yaw.sin(), 0.0, -fe.yaw.cos()).normalize_or_zero();
                    let desired = fe.body.pos - fwd_flat * 6.0 + Vec3::Y * 4.2;
                    let to_cam = desired - target_pt;
                    let dist = to_cam.length();
                    let cam_pos = if dist > 0.2 {
                        let dir = to_cam / dist;
                        if let Some(hit) = self.map.raycast(target_pt, dir, dist) {
                            target_pt + dir * (hit.dist - 0.45).max(1.0)
                        } else {
                            desired
                        }
                    } else {
                        desired
                    };
                    let to_f = (target_pt - cam_pos).normalize_or_zero();
                    self.spec_pos = cam_pos;
                    self.spec_yaw = (-to_f.x).atan2(-to_f.z);
                    self.spec_pitch = to_f.y.clamp(-0.95, 0.95).asin();
                }
            }
            let speed = if player_input.sprint { 38.0 } else { 18.0 };
            let fwd = Self::look_dir(self.spec_yaw, self.spec_pitch);
            let right = Vec3::new(self.spec_yaw.cos(), 0.0, -self.spec_yaw.sin());
            let mut move_v = fwd * player_input.forward + right * player_input.right;
            if player_input.jump_held || player_input.jump_just_pressed || player_input.fire_held {
                move_v.y += 1.0;
            }
            if player_input.crouch {
                move_v.y -= 1.0;
            }
            if move_v.length_squared() > 0.01 {
                self.spec_pos += move_v.normalize() * speed * dt;
            }
            self.spec_pos.x = self.spec_pos.x.clamp(8.0, MAP_W as f32 - 8.0);
            self.spec_pos.z = self.spec_pos.z.clamp(8.0, MAP_D as f32 - 8.0);
            self.spec_pos.y = self.spec_pos.y.clamp(3.0, 96.0);
        }

        // Respawn dead entities (on MainMenu or Spectator keep player untouched)
        for i in 0..self.entities.len() {
            if !self.entities[i].alive {
                self.entities[i].multi_kill_timer = (self.entities[i].multi_kill_timer - dt).max(0.0);
                if self.entities[i].multi_kill_timer <= 0.0 {
                    self.entities[i].multi_kill_count = 0;
                }
            }
            if i == 0 && (self.screen == ScreenState::MainMenu || self.config.player_team == PlayerTeamChoice::Spectator) {
                continue;
            }
            if !self.entities[i].alive {
                self.entities[i].respawn_timer -= dt;
                if self.entities[i].respawn_timer <= 0.0 {
                    self.respawn_entity(i);
                }
            }
        }

        // Player tick only during active non-spectator play
        if self.screen == ScreenState::Playing
            && self.config.player_team != PlayerTeamChoice::Spectator
            && self.entities[0].alive
        {
            self.tick_entity_controls(0, player_input, dt);
        }

        // Bot AI ticks (also active on MainMenu for the live orbiting battle backdrop!)
        for i in 1..self.entities.len() {
            if self.entities[i].alive {
                let ai_inp = crate::ai::bot::compute_bot_input(self, i, dt);
                self.tick_entity_controls(i, &ai_inp, dt);
            }
        }

        self.tick_grenades(dt);
        self.tick_smoke_clouds(dt);
        self.tick_artillery(dt);
        self.tick_supply_crates(dt);
        self.tick_fx(dt);
        self.tick_objectives(dt);
        let critical_hp = self.screen == ScreenState::Playing
            && self.winner.is_none()
            && self.config.player_team != PlayerTeamChoice::Spectator
            && self.entities[0].alive
            && self.entities[0].hp > 0.0
            && self.entities[0].hp <= 28.0;
        if critical_hp {
            self.low_hp_pulse_cd = (self.low_hp_pulse_cd - dt).max(0.0);
            if self.low_hp_pulse_cd <= 0.0 {
                let u = ((28.0 - self.entities[0].hp) / 28.0).clamp(0.0, 1.0);
                self.low_hp_pulse_cd = 0.95 - 0.30 * u;
                let gain = 0.26 + 0.22 * u;
                let pitch = 0.96 + 0.14 * u;
                self.audio_events.push(SoundCmd::spatial(AudioEvent::LowHealthPulse, gain, pitch));
            }
        } else {
            self.low_hp_pulse_cd = 0.15;
        }
    }

    fn respawn_entity(&mut self, id: usize) {
        let team = self.entities[id].team;
        let spawns = if team == Team::Blue { &self.meta.blue_spawns } else { &self.meta.green_spawns };
        let mut sp = spawns[self.rng.gen_range(0..spawns.len())];
        if self.map.surface_z(sp.x as i32, sp.z as i32) >= WATER_LEVEL_Z - 1 {
            sp = if team == Team::Blue { self.meta.blue_tent } else { self.meta.green_tent };
        }
        let y = self.map.ground_world_y_near(sp.x, sp.z, sp.y);
        let chosen_weapon = if id == 0 { self.pending_weapon } else { self.entities[id].weapon };
        let e = &mut self.entities[id];
        e.alive = true;
        e.hp = 100.0;
        e.body = PhysicsBody::new(Vec3::new(sp.x, y, sp.z));
        e.smooth_eye_y = e.body.eye_pos().y;
        e.weapon = chosen_weapon;
        let st = e.weapon.stats();
        e.mag = st.mag_size;
        e.reserve = st.reserve_max;
        e.blocks = 50;
        e.grenades = 3;
        e.smokes = 2;
        e.satchels = 2;
        e.cooking_grenade = false;
        self.placed_satchels.retain(|s| s.owner_id != id);
        e.reload_timer = 0.0;
        e.reload_total = st.reload_time;
        e.fire_cd = 0.2;
        e.ads = false;
        e.ads_blend = 0.0;
        e.kill_streak = 0;
        if id == 0 {
            e.tool = ToolSlot::Weapon;
            e.prev_tool = ToolSlot::Weapon;
            e.last_tool = ToolSlot::Block;
        }
        e.multi_kill_count = 0;
        e.multi_kill_timer = 0.0;
        e.damage_credits = [DamageCredit::default(); 4];
        e.recoil_recover_pitch = 0.0;
        let is_player = e.is_player;
        if is_player {
            let e_tent = if team == Team::Blue { self.meta.green_tent } else { self.meta.blue_tent };
            let aim_target = if (self.meta.sector_positions[1].x - sp.x).hypot(self.meta.sector_positions[1].z - sp.z) > 1.0 {
                self.meta.sector_positions[1]
            } else {
                e_tent
            };
            let to_t = Vec3::new(aim_target.x - sp.x, 0.0, aim_target.z - sp.z);
            e.yaw = if to_t.length_squared() > 0.01 {
                (-to_t.x).atan2(-to_t.z)
            } else if team == Team::Blue {
                -std::f32::consts::FRAC_PI_2
            } else {
                std::f32::consts::FRAC_PI_2
            };
            e.pitch = -0.04;
        } else if let Some(ref mut bot) = e.bot {
            bot.reset_on_respawn(Vec3::new(sp.x, y, sp.z));
        }
        if is_player {
            self.clear_last_killer();
            self.low_hp_pulse_cd = 0.15;
        }
    }

    fn surface_footstep_sound(&self, pos: Vec3, in_water: bool) -> AudioEvent {
        if in_water {
            return AudioEvent::FootstepWater;
        }
        let vx = pos.x.floor() as i32;
        let vy = pos.z.floor() as i32;
        let vz = (MAP_H as i32 - 1) - (pos.y - 0.3).floor() as i32;
        let c = self.map.get_color(vx, vy, vz);
        // Stone/cobble/concrete are low-saturation grays; grass/dirt have stronger green/brown delta
        let maxc = c[0].max(c[1]).max(c[2]) as i32;
        let minc = c[0].min(c[1]).min(c[2]) as i32;
        if maxc - minc <= 18 {
            AudioEvent::FootstepStone
        } else {
            AudioEvent::FootstepGrass
        }
    }

    /// Selects a player tool slot while tracking `last_tool` for `[X]` quick-switch.
    pub fn select_player_tool(&mut self, slot: ToolSlot) -> bool {
        if self.config.player_team == PlayerTeamChoice::Spectator {
            return false;
        }
        let p = &mut self.entities[0];
        if !p.alive || p.tool == slot {
            return false;
        }
        p.last_tool = p.tool;
        p.tool = slot;
        true
    }

    /// Toggles between the current tool and the previously equipped tool (`[X]`).
    pub fn quick_switch_tool(&mut self) -> bool {
        if self.config.player_team == PlayerTeamChoice::Spectator || !self.entities[0].alive {
            return false;
        }
        let target = {
            let p = &self.entities[0];
            if p.last_tool != p.tool {
                p.last_tool
            } else if p.tool == ToolSlot::Weapon {
                ToolSlot::Block
            } else {
                ToolSlot::Weapon
            }
        };
        self.select_player_tool(target)
    }

    fn tick_entity_controls(&mut self, id: usize, inp: &InputState, dt: f32) {
        let mut footstep_ev: Option<AudioEvent> = None;
        let mut reload_done = false;
        let mut tool_switched = false;
        let (yaw, pitch, tool, mut weapon, fire_cd, mut reload_t, ads_now, is_player, pos_now);
        {
            let e = &mut self.entities[id];
            let mut clear_drag = false;
            if e.tool != e.prev_tool {
                let old_prev = e.prev_tool;
                e.prev_tool = e.tool;
                if e.last_tool == e.tool {
                    e.last_tool = old_prev;
                }
                e.cooking_grenade = false;
                tool_switched = e.is_player;
                clear_drag = e.is_player;
            }
            e.fire_cd = (e.fire_cd - dt).max(0.0);
            e.swing_anim = (e.swing_anim - dt * 5.0).max(0.0);
            e.recoil_kick = (e.recoil_kick - dt * 8.5).max(0.0);
            e.muzzle_flash = (e.muzzle_flash - dt).max(0.0);
            e.hit_flinch = (e.hit_flinch - dt * 5.5).max(0.0);
            e.supply_pickup_cd = (e.supply_pickup_cd - dt).max(0.0);
            e.multi_kill_timer = (e.multi_kill_timer - dt).max(0.0);
            if e.multi_kill_timer <= 0.0 {
                e.multi_kill_count = 0;
            }

            // Smooth camera recoil recovery for crisp rifle feel
            if e.recoil_recover_pitch > 0.0001 {
                let rec = e.recoil_recover_pitch * (dt * 7.5).min(1.0);
                e.pitch = (e.pitch - rec).clamp(-1.45, 1.45);
                e.recoil_recover_pitch -= rec;
            }

            if e.reload_timer > 0.0 {
                e.reload_timer -= dt;
                if e.reload_timer <= 0.0 {
                    let st = e.weapon.stats();
                    let need = st.mag_size.saturating_sub(e.mag);
                    let take = need.min(e.reserve);
                    e.mag += take;
                    e.reserve -= take;
                    reload_done = e.is_player;
                }
            }

            // Never stand up straight into a low tunnel ceiling!
            e.body.crouching = inp.crouch || (e.body.crouching && !can_stand(&self.map, e.body.pos));
            let fwd = Vec3::new(-e.yaw.sin(), 0.0, -e.yaw.cos());
            let right = Vec3::new(e.yaw.cos(), 0.0, -e.yaw.sin());
            let wish = (fwd * inp.forward + right * inp.right).normalize_or_zero();
            e.ads = inp.rmb_held && e.tool == ToolSlot::Weapon && e.reload_timer <= 0.0;
            let target_ads = if e.ads { 1.0 } else { 0.0 };
            e.ads_blend += (target_ads - e.ads_blend) * (dt * 13.0).min(1.0);
            e.sprinting = inp.sprint && inp.forward > 0.1 && !e.ads && !inp.crouch;

            let speed = if inp.crouch {
                CROUCH_SPEED
            } else if e.sprinting {
                SPRINT_SPEED
            } else {
                WALK_SPEED
            };
            let was_in_water = e.body.in_water;
            let step_res = e.body.step(&self.map, wish, speed, inp.jump_just_pressed, dt);
            let entered_water = !was_in_water && e.body.in_water;

            // Smooth eye height lerp eliminates any visual snap on step-ups / crouching
            let target_eye_y = e.body.eye_pos().y;
            e.smooth_eye_y += (target_eye_y - e.smooth_eye_y) * (dt * 16.0).min(1.0);

            if e.is_player {
                if step_res.jumped {
                    self.audio_events.push(SoundCmd::new(AudioEvent::Jump));
                }
                if step_res.fall_dmg > 0.0 {
                    self.audio_events.push(SoundCmd::new(AudioEvent::FallHurt));
                } else if step_res.landed_speed > 7.0 {
                    let g = ((step_res.landed_speed - 6.0) / 14.0).clamp(0.35, 1.0);
                    self.audio_events.push(SoundCmd::spatial(AudioEvent::Land, g, 1.0));
                }
            }

            if step_res.fall_dmg > 0.0 {
                e.hp -= step_res.fall_dmg;
                if e.is_player {
                    self.damage_flash = 0.65;
                }
                if e.hp <= 0.0 {
                    self.kill_entity(id, None, "FALL", false);
                    return;
                }
            }

            let hspd = Vec3::new(e.body.vel.x, 0.0, e.body.vel.z).length();
            if hspd > 0.45 && e.body.on_ground {
                e.walk_phase += dt * hspd * 1.12;
                if e.is_player {
                    e.step_dist_acc += hspd * dt;
                    let stride = if inp.crouch { 1.7 } else if e.sprinting { 2.55 } else { 2.2 };
                    if e.step_dist_acc >= stride {
                        e.step_dist_acc = 0.0;
                        footstep_ev = Some(AudioEvent::FootstepGrass); // Resolved below
                    }
                }
            }

            let fire_blocks_reload = (inp.fire_held || inp.fire_just_pressed) && e.mag > 0;
            if inp.reload
                && !fire_blocks_reload
                && e.tool == ToolSlot::Weapon
                && e.reload_timer <= 0.0
            {
                let st = e.weapon.stats();
                if e.mag < st.mag_size && e.reserve > 0 {
                    e.reload_timer = st.reload_time;
                    e.reload_total = st.reload_time;
                    if e.is_player {
                        self.audio_events.push(SoundCmd::new(AudioEvent::ReloadStart));
                    }
                }
            }

            yaw = e.yaw;
            pitch = e.pitch;
            tool = e.tool;
            weapon = e.weapon;
            fire_cd = e.fire_cd;
            reload_t = e.reload_timer;
            ads_now = e.ads;
            is_player = e.is_player;
            pos_now = e.body.pos;
            if clear_drag {
                self.block_line_start = None;
            }
            if entered_water {
                let sp_pos = Vec3::new(pos_now.x, 1.32, pos_now.z);
                self.spawn_water_splash(sp_pos, 5);
            }
        }

        if tool_switched {
            self.audio_events.push(SoundCmd::new(AudioEvent::ToolSwitch));
        }
        if reload_done {
            self.audio_events.push(SoundCmd::new(AudioEvent::ReloadFinish));
        }
        if footstep_ev.is_some() {
            let in_w = self.entities[id].body.in_water;
            let ev = self.surface_footstep_sound(pos_now, in_w);
            let p = self.rng.gen_range(0.92..1.08);
            self.audio_events.push(SoundCmd::spatial(ev, 0.78, p));
        }

        // Resupply near friendly Command Tent!
        let home_tent = if self.entities[id].team == Team::Blue { self.meta.blue_tent } else { self.meta.green_tent };
        if self.entities[id].body.pos.distance(home_tent) < 6.5 {
            let was_low = self.entities[id].hp < 95.0
                || self.entities[id].blocks < 50
                || self.entities[id].grenades < 3
                || self.entities[id].smokes < 2
                || self.entities[id].satchels < 2
                || self.entities[id].reserve < self.entities[id].weapon.stats().reserve_max;
            let st = self.entities[id].weapon.stats();
            let e = &mut self.entities[id];
            e.hp = (e.hp + dt * 35.0).min(100.0);
            e.reserve = st.reserve_max;
            e.blocks = 50;
            e.grenades = 3;
            e.smokes = 2;
            e.satchels = 2;
            let mut swapped_class = false;
            if is_player && e.weapon != self.pending_weapon {
                let pst = self.pending_weapon.stats();
                e.weapon = self.pending_weapon;
                e.mag = pst.mag_size;
                e.reserve = pst.reserve_max;
                e.reload_timer = 0.0;
                e.reload_total = pst.reload_time;
                weapon = e.weapon;
                reload_t = 0.0;
                swapped_class = true;
            }
            if is_player && (swapped_class || (was_low && self.resupply_toast_cd <= 0.0)) {
                self.resupply_toast_cd = 6.0;
                if swapped_class {
                    self.audio_events.push(SoundCmd::new(AudioEvent::ReloadFinish));
                    self.show_toast(format!("EQUIPPED {} AT COMMAND TENT", self.pending_weapon.name().to_uppercase()), 2.6);
                } else {
                    self.show_toast("RESUPPLIED AT COMMAND TENT", 2.0);
                }
            }
        }

        // Remote TNT detonation works with ANY tool equipped via [G]!
        if inp.detonate_pressed {
            self.detonate_satchels(id);
            if !self.entities[id].alive {
                return;
            }
        }
        if inp.drop_supply_pressed {
            self.drop_supply_crate(id);
        }
        if inp.ping_pressed {
            self.trigger_squad_ping(id);
        }
        if inp.build_barricade_pressed && self.deploy_sandbag_barricade(id) > 0 {
            return;
        }

        // Handle Tool actions
        match tool {
            ToolSlot::Spade => {
                if inp.fire_just_pressed && fire_cd <= 0.0 {
                    self.use_spade(id, false);
                } else if inp.rmb_just_pressed && fire_cd <= 0.0 {
                    self.use_spade(id, true);
                }
            }
            ToolSlot::Block => {
                if inp.fire_just_pressed && fire_cd <= 0.0 {
                    self.use_block_place(id);
                } else if inp.rmb_just_pressed && inp.rmb_just_released {
                    self.block_line_start = None;
                    self.use_block_eyedropper(id);
                } else if inp.rmb_just_pressed {
                    if is_player {
                        let eye = self.entities[0].body.eye_pos();
                        let dir = Self::look_dir(self.entities[0].yaw, self.entities[0].pitch);
                        self.block_line_start = self.map.raycast(eye, dir, 5.8).map(|h| h.prev_voxel);
                    } else {
                        self.use_block_eyedropper(id);
                    }
                } else if inp.rmb_just_released && is_player {
                    if let Some(start_v) = self.block_line_start.take() {
                        if fire_cd <= 0.0 {
                            let eye = self.entities[0].body.eye_pos();
                            let dir = Self::look_dir(self.entities[0].yaw, self.entities[0].pitch);
                            let start_wp = VoxelMap::aos_to_render_center(start_v);
                            if start_wp.distance(eye) <= 6.5 {
                                if let Some(hit) = self.map.raycast(eye, dir, 5.8) {
                                    if hit.prev_voxel == start_v {
                                        self.use_block_eyedropper(0);
                                    } else {
                                        let line = Self::compute_block_line(start_v, hit.prev_voxel, 8);
                                        let col = self.entities[0].block_color;
                                        let inf = self.config.unlimited_blocks;
                                        let mut placed = 0u32;
                                        for v in line {
                                            if !inf && self.entities[0].blocks == 0 {
                                                break;
                                            }
                                            if self.map.is_solid(v.x, v.y, v.z) {
                                                continue;
                                            }
                                            let supported = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
                                                .iter()
                                                .any(|&(dx, dy, dz)| self.map.is_solid(v.x + dx, v.y + dy, v.z + dz));
                                            if !supported {
                                                continue;
                                            }
                                            if self.voxel_hits_entity(v) {
                                                continue;
                                            }
                                            if self.map.set_block(v.x, v.y, v.z, col) {
                                                if !inf {
                                                    self.entities[0].blocks = self.entities[0].blocks.saturating_sub(1);
                                                }
                                                self.entities[0].blocks_built += 1;
                                                self.blocks_placed_total += 1;
                                                placed += 1;
                                            }
                                        }
                                        if placed > 0 {
                                            self.entities[0].fire_cd = 0.24;
                                            self.entities[0].swing_anim = 0.85;
                                            self.audio_events.push(SoundCmd::spatial(AudioEvent::BlockPlace, 0.96, 1.0));
                                            self.show_toast(format!("BUILT {placed}-BLOCK LINE"), 1.6);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            ToolSlot::Weapon => {
                let mut reload_rem = reload_t;
                let mut cancelled_reload = false;
                if is_player
                    && inp.fire_just_pressed
                    && reload_rem > 0.0
                    && self.entities[id].mag > 0
                    && fire_cd <= 0.0
                {
                    self.entities[id].reload_timer = 0.0;
                    reload_rem = 0.0;
                    cancelled_reload = true;
                }
                let st = weapon.stats();
                let wants_fire = cancelled_reload || if st.full_auto { inp.fire_held } else { inp.fire_just_pressed };
                if wants_fire && fire_cd <= 0.0 && reload_rem <= 0.0 {
                    self.fire_weapon(id, yaw, pitch, ads_now);
                }
            }
            ToolSlot::Grenade => {
                if inp.fire_just_pressed && fire_cd <= 0.0 && !self.entities[id].cooking_grenade {
                    if self.entities[id].grenades > 0 {
                        self.entities[id].cooking_grenade = true;
                        self.entities[id].grenade_fuse = 3.0;
                        if is_player {
                            self.audio_events.push(SoundCmd::new(AudioEvent::GrenadePin));
                        }
                    } else if is_player {
                        self.audio_events.push(SoundCmd::new(AudioEvent::DryFire));
                    }
                } else if inp.rmb_just_pressed && !self.entities[id].cooking_grenade && fire_cd <= 0.0 {
                    if !self.throw_smoke_grenade(id) && is_player {
                        self.audio_events.push(SoundCmd::new(AudioEvent::DryFire));
                    }
                }
                if self.entities[id].cooking_grenade {
                    self.entities[id].grenade_fuse -= dt;
                    if inp.fire_just_released || self.entities[id].grenade_fuse <= 0.0 {
                        self.throw_grenade(id);
                    }
                }
            }
            ToolSlot::Satchel => {
                if inp.fire_just_pressed && fire_cd <= 0.0 {
                    self.place_satchel(id);
                } else if inp.rmb_just_pressed {
                    self.detonate_satchels(id);
                }
            }
            ToolSlot::Artillery => {
                if inp.fire_just_pressed && fire_cd <= 0.0 {
                    let eye = self.entities[id].body.eye_pos();
                    let dir = Self::look_dir(yaw, pitch);
                    if let Some(hit) = self.map.raycast(eye, dir, 160.0) {
                        self.call_artillery(id, VoxelMap::aos_to_render_center(hit.voxel));
                    } else if is_player {
                        self.show_toast("AIM AT GROUND OR STRUCTURE", 1.8);
                    }
                }
            }
        }
    }

    pub fn call_artillery(&mut self, id: usize, target: Vec3) -> bool {
        if id >= self.entities.len() || !self.entities[id].alive {
            return false;
        }
        let team = self.entities[id].team;
        let team_idx = team as usize;
        let is_player = id == 0;
        if is_player {
            if self.player_artillery_cd > 0.0 {
                self.show_toast(format!("ARTILLERY READY IN {:.0}S", self.player_artillery_cd.ceil()), 1.8);
                return false;
            }
        } else if self.ai_artillery_cd[team_idx] > 0.0 {
            return false;
        }

        // Reject targets too close to map edge instead of silently shifting crosshair aim
        if target.x < 16.0 || target.x > MAP_W as f32 - 16.0 || target.z < 16.0 || target.z > MAP_D as f32 - 16.0 {
            if is_player {
                self.show_toast("TARGET OUTSIDE PLAYABLE AREA!", 2.2);
            }
            return false;
        }
        let tx = target.x;
        let tz = target.z;
        let snapped = Vec3::new(tx, self.map.surface_world_y(tx, tz), tz);

        // Horizontal 2D safety guard: tall towers cannot bypass friendly base protection!
        let (friendly_intel, friendly_tent) = if team == Team::Blue {
            (self.meta.blue_intel, self.meta.blue_tent)
        } else {
            (self.meta.green_intel, self.meta.green_tent)
        };
        let d_intel_2d = (snapped.x - friendly_intel.x).hypot(snapped.z - friendly_intel.z);
        let d_tent_2d = (snapped.x - friendly_tent.x).hypot(snapped.z - friendly_tent.z);
        if (self.mode == GameMode::IntelCtf && d_intel_2d < 14.0) || d_tent_2d < 14.0 {
            if is_player {
                self.show_toast("TOO CLOSE TO FRIENDLY BASE!", 2.2);
            }
            return false;
        }

        self.artillery_strikes.push(ArtilleryStrike {
            target: snapped,
            owner_id: id,
            team,
            warning_timer: 2.2,
            shells_left: 3,
            next_shell_cd: 0.0,
            whistle_played: false,
            smoke_acc: 0.0,
        });
        let g = Self::grid_coord(snapped);
        let saved_cd = self.radio_cd;
        self.radio_cd = 0.0;
        let emitted = self.push_radio_from(id, &format!("ARTILLERY INBOUND AT {g}!"));
        self.radio_cd = if emitted { saved_cd.max(1.5) } else { saved_cd };
        if is_player {
            self.player_artillery_cd = 30.0;
            self.entities[0].fire_cd = 0.6;
            if !emitted {
                self.audio_events.push(SoundCmd::new(AudioEvent::SquadOrder));
            }
            self.show_toast(format!("ARTILLERY INBOUND AT {g}!"), 3.0);
        } else {
            self.ai_artillery_cd[team_idx] = 48.0;
        }
        true
    }

    fn tick_artillery(&mut self, dt: f32) {
        self.player_artillery_cd = (self.player_artillery_cd - dt).max(0.0);
        self.ai_artillery_cd[0] = (self.ai_artillery_cd[0] - dt).max(0.0);
        self.ai_artillery_cd[1] = (self.ai_artillery_cd[1] - dt).max(0.0);

        let cam_ref = if self.config.player_team == PlayerTeamChoice::Spectator {
            self.spec_pos
        } else {
            self.entities[0].body.pos
        };
        let menu_mul = if self.screen == ScreenState::MainMenu { 0.28 } else { 1.0 };
        let mut impacts: Vec<(Vec3, usize, Team)> = Vec::new();
        let mut smoke_spawns: Vec<Vec3> = Vec::new();

        for s in &mut self.artillery_strikes {
            if s.warning_timer > 0.0 {
                s.warning_timer -= dt;
                s.smoke_acc += dt;
                if s.smoke_acc >= 0.14 {
                    s.smoke_acc = 0.0;
                    smoke_spawns.push(s.target + Vec3::Y * 0.5);
                }
                if s.warning_timer <= 1.1 && !s.whistle_played {
                    s.whistle_played = true;
                    let d = s.target.distance(cam_ref);
                    if d < 120.0 {
                        let g = (1.0 / (1.0 + d * 0.024)) * 0.92 * menu_mul;
                        self.audio_events.push(SoundCmd::spatial(AudioEvent::ArtilleryWhistle, g, 1.0));
                    }
                }
            } else if s.shells_left > 0 {
                s.next_shell_cd -= dt;
                if s.next_shell_cd <= 0.0 {
                    let ox = self.rng.gen_range(-4.0..4.0);
                    let oz = self.rng.gen_range(-4.0..4.0);
                    let sx = (s.target.x + ox).clamp(12.0, MAP_W as f32 - 12.0);
                    let sz = (s.target.z + oz).clamp(12.0, MAP_D as f32 - 12.0);
                    let impact = Vec3::new(sx, self.map.surface_world_y(sx, sz) + 0.4, sz);
                    impacts.push((impact, s.owner_id, s.team));
                    s.shells_left -= 1;
                    s.next_shell_cd = 0.55;
                }
            }
        }
        self.artillery_strikes.retain(|s| s.shells_left > 0);

        for sp in smoke_spawns {
            if self.debris.len() < 580 {
                self.debris.push(Debris {
                    pos: sp + Vec3::new(self.rng.gen_range(-0.35..0.35), 0.0, self.rng.gen_range(-0.35..0.35)),
                    vel: Vec3::new(self.rng.gen_range(-0.4..0.4), self.rng.gen_range(4.5..7.0), self.rng.gen_range(-0.4..0.4)),
                    color: [0.96, 0.24, 0.16],
                    size: self.rng.gen_range(0.32..0.52),
                    life: self.rng.gen_range(1.1..1.8),
                    kind: ParticleKind::Smoke,
                });
            }
        }
        for (impact, owner_id, team) in impacts {
            self.explode_at_with_weapon(impact, 2.8, Some(owner_id), "ARTILLERY", Some(team));
        }
    }

    pub fn drop_supply_crate(&mut self, id: usize) -> bool {
        if id >= self.entities.len() || !self.entities[id].alive {
            return false;
        }
        let team = self.entities[id].team;
        let team_idx = team as usize;
        let is_player = id == 0;
        if is_player {
            if self.player_supply_cd > 0.0 {
                self.show_toast(format!("SUPPLY READY IN {:.0}S", self.player_supply_cd.ceil()), 1.8);
                return false;
            }
        } else if self.ai_supply_cd[team_idx] > 0.0 {
            return false;
        }
        let e = &self.entities[id];
        let fwd = Vec3::new(-e.yaw.sin(), 0.0, -e.yaw.cos()).normalize_or_zero();
        let mut drop_x = (e.body.pos.x + fwd.x * 1.6).clamp(12.0, MAP_W as f32 - 12.0);
        let mut drop_z = (e.body.pos.z + fwd.z * 1.6).clamp(12.0, MAP_D as f32 - 12.0);
        let mut drop_y = e.body.pos.y;
        // Drop onto floor below deployer's feet (never teleport crates onto roofs or bridge decks!)
        let start_z = (MAP_H as i32 - e.body.pos.y.round() as i32 - 1).clamp(1, MAP_H as i32 - 1);
        let mut found_floor = false;
        for z in start_z..MAP_H as i32 {
            if self.map.is_solid(drop_x.floor() as i32, drop_z.floor() as i32, z) {
                drop_y = (MAP_H as i32 - z) as f32;
                found_floor = true;
                break;
            }
        }
        if !found_floor {
            drop_x = e.body.pos.x.clamp(12.0, MAP_W as f32 - 12.0);
            drop_z = e.body.pos.z.clamp(12.0, MAP_D as f32 - 12.0);
        }
        // Reject dropping into a wall right in front of the player
        let eye = e.body.eye_pos();
        let wall_check = Vec3::new(drop_x, drop_y + 0.5, drop_z) - eye;
        let wc_len = wall_check.length();
        if wc_len > 0.25 && self.map.raycast(eye, wall_check / wc_len, wc_len - 0.1).is_some() {
            drop_x = e.body.pos.x;
            drop_z = e.body.pos.z;
            drop_y = e.body.pos.y;
        }
        // Prevent AI Sappers on dry riverbanks from throwing supply crates into water!
        if !is_player && drop_y <= 2.2 {
            if e.body.pos.y > 2.2 {
                drop_x = e.body.pos.x;
                drop_z = e.body.pos.z;
                drop_y = e.body.pos.y;
            } else {
                return false;
            }
        }
        let drop_pos = Vec3::new(drop_x, drop_y, drop_z);
        if self.supply_crates.len() >= 6 {
            self.supply_crates.remove(0);
        }
        self.supply_crates.push(SupplyCrate { pos: drop_pos, team, uses_left: 4, life: 45.0, owner_is_player: is_player });
        if is_player {
            self.player_supply_cd = 20.0;
            self.audio_events.push(SoundCmd::spatial(AudioEvent::BlockPlace, 0.90, 0.85));
            self.show_toast("SUPPLY CRATE DROPPED!", 2.2);
        } else {
            self.ai_supply_cd[team_idx] = 26.0;
        }
        let g = Self::grid_coord(drop_pos);
        let _ = self.push_radio_from(id, &format!("SUPPLY CRATE AT {g}!"));
        true
    }

    fn tick_supply_crates(&mut self, dt: f32) {
        self.player_supply_cd = (self.player_supply_cd - dt).max(0.0);
        self.ai_supply_cd[0] = (self.ai_supply_cd[0] - dt).max(0.0);
        self.ai_supply_cd[1] = (self.ai_supply_cd[1] - dt).max(0.0);

        let mut player_toast: Option<String> = None;
        let mut ally_resupplied_n = 0usize;
        let mut first_ally_name: Option<String> = None;
        for c in &mut self.supply_crates {
            c.life -= dt;
            if c.uses_left == 0 || c.life <= 0.0 {
                continue;
            }
            // Drop crate smoothly if terrain/bridge/ice below it was destroyed!
            let cx = c.pos.x.floor() as i32;
            let cz_w = c.pos.z.floor() as i32;
            let cur_z = (MAP_H as i32 - c.pos.y.round() as i32).clamp(1, MAP_H as i32 - 1);
            if !self.map.is_solid(cx, cz_w, cur_z) {
                for z in (cur_z + 1)..MAP_H as i32 {
                    if self.map.is_solid(cx, cz_w, z) {
                        c.pos.y = (MAP_H as i32 - z) as f32;
                        break;
                    }
                }
            }
            let c_eye = c.pos + Vec3::Y * 0.65;
            for e in &mut self.entities {
                if c.uses_left == 0 {
                    break;
                }
                if !e.alive || e.team != c.team || e.supply_pickup_cd > 0.0 {
                    continue;
                }
                if (e.body.pos.y - c.pos.y).abs() > 1.8 {
                    continue;
                }
                let d = e.body.pos.distance(c.pos);
                if d < 2.6 {
                    // Require line-of-sight so soldiers cannot heal through solid walls!
                    let to_c = c_eye - (e.body.pos + Vec3::Y * 0.9);
                    let len = to_c.length();
                    if len > 0.35 && self.map.raycast(e.body.pos + Vec3::Y * 0.9, to_c / len, len - 0.25).is_some() {
                        continue;
                    }
                    let st = e.weapon.stats();
                    let needs_hp = e.hp < 95.0;
                    let needs_ammo = e.reserve < st.reserve_max / 2;
                    let needs_blk = e.blocks < 30;
                    let needs_smoke = e.smokes < 2;
                    if needs_hp || needs_ammo || needs_blk || (e.is_player && needs_smoke) {
                        let hp_gain = (100.0 - e.hp).min(45.0).round() as i32;
                        let ammo_gain = (st.reserve_max - e.reserve).min(st.mag_size);
                        let blk_gain = (50 - e.blocks).min(15);
                        let smoke_gain = (2 - e.smokes).min(1);
                        e.hp = (e.hp + 45.0).min(100.0);
                        e.reserve = (e.reserve + st.mag_size).min(st.reserve_max);
                        e.blocks = (e.blocks + 15).min(50);
                        e.smokes = (e.smokes + 1).min(2);
                        e.supply_pickup_cd = 1.5;
                        c.uses_left -= 1;
                        if e.is_player {
                            let mut parts: Vec<String> = Vec::with_capacity(4);
                            if hp_gain > 0 { parts.push(format!("+{hp_gain} HP")); }
                            if ammo_gain > 0 { parts.push(format!("+{ammo_gain} AMMO")); }
                            if smoke_gain > 0 { parts.push(format!("+{smoke_gain} SMOKE")); }
                            if blk_gain > 0 { parts.push(format!("+{blk_gain} BLK")); }
                            let prefix = if hp_gain > 0 && ammo_gain == 0 { "MEDKIT" } else { "RESUPPLY" };
                            player_toast = Some(if parts.is_empty() {
                                "RESUPPLIED!".to_string()
                            } else {
                                format!("{prefix}: {}", parts.join("  "))
                            });
                        } else if c.owner_is_player {
                            ally_resupplied_n += 1;
                            if first_ally_name.is_none() {
                                first_ally_name = Some(e.name.clone());
                            }
                        }
                    }
                }
            }
        }
        self.supply_crates.retain(|c| c.uses_left > 0 && c.life > 0.0);
        if self.screen == ScreenState::Playing && self.config.player_team != PlayerTeamChoice::Spectator {
            let ally_msg = if ally_resupplied_n == 1 {
                Some(format!("RESUPPLIED ALLY {}!", first_ally_name.unwrap_or_default()))
            } else if ally_resupplied_n > 1 {
                Some(format!("RESUPPLIED {ally_resupplied_n} ALLIES!"))
            } else {
                None
            };
            match (player_toast, ally_msg) {
                (Some(pmsg), Some(amsg)) => {
                    self.audio_events.push(SoundCmd::new(AudioEvent::SupplyPickup));
                    self.show_toast(format!("{pmsg}  +  {amsg}"), 2.4);
                }
                (Some(pmsg), None) => {
                    self.audio_events.push(SoundCmd::new(AudioEvent::SupplyPickup));
                    self.show_toast(pmsg, 2.2);
                }
                (None, Some(amsg)) => {
                    self.audio_events.push(SoundCmd::spatial(AudioEvent::AssistChime, 0.48, 1.16));
                    self.show_toast(amsg, 2.2);
                }
                (None, None) => {}
            }
        }
    }

    /// Shared physics-capsule overlap check for voxel placement (derived from physics HALF_W).
    #[inline]
    pub fn voxel_hits_entity(&self, v: IVec3) -> bool {
        let wp = VoxelMap::aos_to_render_center(v);
        let hx = crate::sim::physics::HALF_W + 0.50;
        self.entities.iter().any(|o| {
            o.alive
                && (wp.x - o.body.pos.x).abs() < hx
                && (wp.z - o.body.pos.z).abs() < hx
                && (wp.y - o.body.pos.y) > -0.499
                && (wp.y - o.body.pos.y) < o.body.height() + 0.499
        })
    }

    pub fn deploy_sandbag_barricade(&mut self, id: usize) -> usize {
        if id >= self.entities.len() || !self.entities[id].alive {
            return 0;
        }
        if id == 0 && self.config.player_team == PlayerTeamChoice::Spectator {
            return 0;
        }
        if id == 0 && self.player_barricade_cd > 0.0 {
            self.show_toast(format!("BARRICADE READY IN {:.0}S", self.player_barricade_cd.ceil()), 1.8);
            return 0;
        }
        let inf = id == 0 && self.config.unlimited_blocks;
        if !inf && self.entities[id].blocks == 0 {
            if id == 0 {
                self.show_toast("NO BLOCKS LEFT FOR BARRICADE", 1.8);
            }
            return 0;
        }
        let (pos, yaw, eye) = (self.entities[id].body.pos, self.entities[id].yaw, self.entities[id].body.eye_pos());
        let fwd = Vec3::new(-yaw.sin(), 0.0, -yaw.cos()).normalize_or_zero();
        let (fx, fy) = if fwd.x.abs() >= fwd.z.abs() {
            (fwd.x.signum() as i32, 0i32)
        } else {
            (0i32, fwd.z.signum() as i32)
        };
        let (rx, ry) = (-fy, fx);
        let bx = pos.x.floor() as i32 + fx * 2;
        let by = pos.z.floor() as i32 + fy * 2;
        let start_z = (MAP_H as i32 - pos.y.round() as i32 - 1).clamp(4, MAP_H as i32 - 2);
        let mut gz_opt = None;
        for z in start_z..=(start_z + 4).min(MAP_H as i32 - 1) {
            if self.map.is_solid(bx, by, z) {
                gz_opt = Some(z);
                break;
            }
        }
        let Some(gz) = gz_opt.filter(|&z| z < WATER_LEVEL_Z) else {
            if id == 0 {
                self.show_toast("NO CLEAR GROUND FOR BARRICADE", 1.8);
            }
            return 0;
        };
        // Reject building through solid intervening walls!
        let anchor_wp = VoxelMap::aos_to_render_center(IVec3::new(bx, by, gz - 1));
        let to_anchor = anchor_wp - eye;
        let anchor_dist = to_anchor.length();
        if anchor_dist > 0.6 && self.map.raycast(eye, to_anchor / anchor_dist, anchor_dist - 0.35).is_some() {
            if id == 0 {
                self.show_toast("NO CLEAR GROUND FOR BARRICADE", 1.8);
            }
            return 0;
        }
        let offsets: [(i32, i32); 7] = [
            (0, -1), (-1, -1), (1, -1), (-2, -1), (2, -1),
            (-2, -2), (2, -2),
        ];
        let sandbag = [156, 140, 100];
        let mut placed = 0usize;
        for (lat, dz) in offsets {
            if !inf && self.entities[id].blocks == 0 {
                break;
            }
            let vx = bx + rx * lat;
            let vy = by + ry * lat;
            let vz = gz + dz;
            if vx < 2 || vx >= MAP_W as i32 - 2 || vy < 2 || vy >= MAP_D as i32 - 2 || vz < 4 || vz >= MAP_H as i32 - 1 {
                continue;
            }
            if self.map.is_solid(vx, vy, vz) {
                continue;
            }
            let supported = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
                .iter()
                .any(|&(dx, dy, dz2)| self.map.is_solid(vx + dx, vy + dy, vz + dz2));
            if !supported {
                continue;
            }
            if self.voxel_hits_entity(IVec3::new(vx, vy, vz)) {
                continue;
            }
            if self.map.set_block(vx, vy, vz, sandbag) {
                if !inf {
                    self.entities[id].blocks = self.entities[id].blocks.saturating_sub(1);
                }
                self.entities[id].blocks_built += 1;
                self.blocks_placed_total += 1;
                placed += 1;
            }
        }
        if placed > 0 {
            self.entities[id].fire_cd = self.entities[id].fire_cd.max(0.35);
            self.entities[id].swing_anim = 0.9;
            if id == 0 {
                self.player_barricade_cd = 2.5;
                self.audio_events.push(SoundCmd::spatial(AudioEvent::BarricadeDeploy, 0.98, 1.0));
                self.show_toast(format!("BUILT SANDBAG BARRICADE ({placed} BLK)"), 2.0);
            }
        } else if id == 0 {
            self.show_toast("NO CLEAR GROUND FOR BARRICADE", 1.8);
        }
        placed
    }

    pub fn cycle_spectator_follow(&mut self) {
        let alive_ids: Vec<usize> = self.entities.iter()
            .filter(|e| e.alive && !e.is_player)
            .map(|e| e.id)
            .collect();
        if alive_ids.is_empty() {
            self.spec_follow_id = None;
            self.show_toast("SPECTATOR: FREE FLY", 2.0);
            return;
        }
        let next = match self.spec_follow_id.and_then(|cur| alive_ids.iter().position(|&id| id == cur)) {
            None => Some(alive_ids[0]),
            Some(idx) if idx + 1 < alive_ids.len() => Some(alive_ids[idx + 1]),
            Some(_) => None,
        };
        self.spec_follow_id = next;
        if let Some(nid) = next {
            let nm = self.entities[nid].name.clone();
            self.show_toast(format!("FOLLOWING {nm}"), 2.2);
        } else {
            self.show_toast("SPECTATOR: FREE FLY", 2.0);
        }
    }

    pub fn trigger_squad_ping(&mut self, id: usize) -> bool {
        if id >= self.entities.len() || !self.entities[id].alive {
            return false;
        }
        if id == 0 && (self.config.player_team == PlayerTeamChoice::Spectator || self.player_ping_cd > 0.0) {
            return false;
        }
        let team = self.entities[id].team;
        let eye = self.entities[id].body.eye_pos();
        let dir = Self::look_dir(self.entities[id].yaw, self.entities[id].pitch);
        let terrain_hit = self.map.raycast(eye, dir, 160.0);
        let max_d = terrain_hit.as_ref().map(|h| h.dist).unwrap_or(160.0);

        let (ping_pos, is_enemy, target_id, spotter_id) = if let Some((eid, dist, _)) = self.raycast_entities(id, eye, dir, max_d) {
            let epos = self.entities[eid].body.pos + Vec3::Y * 1.2;
            if dist < max_d && !self.is_smoke_occluded(eye, epos) {
                (epos, true, Some(eid), Some(id))
            } else if let Some(h) = terrain_hit {
                (VoxelMap::aos_to_render_center(h.voxel) + h.normal * 0.5, false, None, None)
            } else {
                return false;
            }
        } else if let Some(h) = terrain_hit {
            (VoxelMap::aos_to_render_center(h.voxel) + h.normal * 0.5, false, None, None)
        } else {
            return false;
        };

        self.squad_ping = Some(SquadPing {
            pos: ping_pos,
            team,
            is_enemy,
            timer: if is_enemy { 8.0 } else { 10.0 },
            target_id,
            spotter_id,
        });
        if id == 0 {
            self.player_ping_cd = 1.5;
        }
        if is_enemy {
            for e in &mut self.entities[1..] {
                if e.alive && e.team == team
                    && (e.body.pos.distance_squared(ping_pos) < 55.0 * 55.0
                        || e.body.pos.distance_squared(eye) < 28.0 * 28.0)
                {
                    if let Some(ref mut bot) = e.bot {
                        bot.alert_pos = Some(ping_pos);
                        bot.alert_timer = 5.0;
                    }
                }
            }
        }
        let g = Self::grid_coord(ping_pos);
        let saved_cd = self.radio_cd;
        self.radio_cd = 0.0;
        let msg = if is_enemy {
            format!("SPOTTED ENEMY AT {g}!")
        } else {
            format!("MOVE TO {g}!")
        };
        let audio_len_before = self.audio_events.len();
        let emitted = self.push_radio_from(id, &msg);
        self.radio_cd = if emitted { saved_cd.max(1.0) } else { saved_cd };
        if id == 0 {
            if emitted
                && self.audio_events.len() > audio_len_before
                && self.audio_events.last().is_some_and(|c| c.event == AudioEvent::SquadOrder)
            {
                self.audio_events.pop();
            }
            if self.screen == ScreenState::Playing {
                let (gain, pitch) = if is_enemy { (0.85, 1.24) } else { (0.72, 0.96) };
                self.audio_events.push(SoundCmd::spatial(AudioEvent::PingMark, gain, pitch));
            }
            self.show_toast(
                if is_enemy { format!("SPOTTED ENEMY AT {g}!") } else { format!("SQUAD PING SET AT {g}!") },
                2.2,
            );
        }
        true
    }

    pub fn place_satchel(&mut self, id: usize) -> bool {
        if self.entities[id].satchels == 0 || self.entities[id].fire_cd > 0.0 {
            return false;
        }
        let eye = self.entities[id].body.eye_pos();
        let dir = Self::look_dir(self.entities[id].yaw, self.entities[id].pitch);
        if let Some(hit) = self.map.raycast(eye, dir, 4.5) {
            let team = self.entities[id].team;
            let is_player = self.entities[id].is_player;
            self.entities[id].satchels -= 1;
            self.entities[id].fire_cd = 0.45;
            self.entities[id].swing_anim = 0.9;
            let pos = VoxelMap::aos_to_render_center(hit.voxel) + hit.normal * 0.55;
            self.placed_satchels.push(Satchel {
                pos,
                voxel: hit.voxel,
                owner_id: id,
                team,
                blink: 0.0,
            });
            if is_player {
                self.audio_events.push(SoundCmd::new(AudioEvent::SatchelPlant));
                self.show_toast("TNT PLANTED - PRESS G OR RMB TO DETONATE", 2.8);
            }
            return true;
        }
        false
    }

    /// Returns the number of live armed satchel TNT charges owned by the local player.
    pub fn player_armed_satchels(&self) -> usize {
        if self.config.player_team == PlayerTeamChoice::Spectator || !self.entities[0].alive {
            return 0;
        }
        self.placed_satchels.iter().filter(|s| s.owner_id == 0).count()
    }

    /// Single source of truth for the center-screen low-ammo / reload / empty prompt.
    pub fn player_ammo_prompt(&self) -> Option<AmmoPromptKind> {
        if self.config.player_team == PlayerTeamChoice::Spectator {
            return None;
        }
        let p = &self.entities[0];
        if !p.alive || p.tool != ToolSlot::Weapon || p.reload_timer > 0.0 || p.cooking_grenade {
            return None;
        }
        if p.mag == 0 {
            return Some(if p.reserve == 0 { AmmoPromptKind::OutOfAmmo } else { AmmoPromptKind::ReloadNeeded });
        }
        let low_thr = (p.weapon.stats().mag_size / 5).max(2);
        if p.mag <= low_thr {
            Some(AmmoPromptKind::LowAmmo(p.mag, p.reserve > 0))
        } else {
            None
        }
    }

    /// World-space compass bearing in degrees [0, 360) where 0=North (-Z), 90=East (+X).
    /// Returns None when `to` is within 0.5m horizontally of `from`.
    #[inline]
    pub fn compass_bearing_deg(from: Vec3, to: Vec3) -> Option<f32> {
        let dx = to.x - from.x;
        let dz = to.z - from.z;
        if dx * dx + dz * dz < 0.25 {
            return None;
        }
        Some(dx.atan2(-dz).to_degrees().rem_euclid(360.0))
    }

    /// Signed shortest angular offset in [-180, 180) from `heading_deg` to `bearing_deg`.
    #[inline]
    pub fn compass_rel_deg(heading_deg: f32, bearing_deg: f32) -> f32 {
        (bearing_deg - heading_deg + 540.0).rem_euclid(360.0) - 180.0
    }

    /// Single source of truth for tactical compass markers (objectives, pings, incoming danger).
    pub fn compass_markers(&self, cam_pos: Vec3) -> Vec<CompassMarker> {
        let mut out = Vec::with_capacity(8);
        let is_spec = self.config.player_team == PlayerTeamChoice::Spectator;
        let p = &self.entities[0];
        let ref_ent: Option<(usize, Team)> = if is_spec {
            self.spec_follow_id
                .filter(|&fid| fid < self.entities.len() && self.entities[fid].alive)
                .map(|fid| (fid, self.entities[fid].team))
        } else if p.alive {
            Some((0, p.team))
        } else {
            None
        };

        let mut push_marker = |kind: CompassMarkerKind, pos: Vec3| {
            if let Some(bearing_deg) = Self::compass_bearing_deg(cam_pos, pos) {
                let dist = (pos.x - cam_pos.x).hypot(pos.z - cam_pos.z);
                out.push(CompassMarker { kind, pos, bearing_deg, dist });
            }
        };

        // 1. Mode objectives
        match self.mode {
            GameMode::FrontlineSectors => {
                for sec in &self.sectors {
                    push_marker(CompassMarkerKind::Sector { label: sec.label, owner: sec.owner }, sec.pos);
                }
            }
            GameMode::KingOfTheHill => {
                let hill = &self.sectors[1];
                push_marker(CompassMarkerKind::Hill { owner: hill.owner }, hill.pos);
            }
            GameMode::IntelCtf => {
                if !is_spec && p.alive && self.intels.iter().any(|it| it.carrier_id == Some(0)) {
                    let ret = self.carrier_return_target(p.team, p.body.pos);
                    push_marker(CompassMarkerKind::ReturnBase, ret);
                }
                for it in &self.intels {
                    if !is_spec && it.carrier_id == Some(0) {
                        continue;
                    }
                    let show = is_spec || it.team != p.team || it.carrier_id.is_some() || it.is_dropped();
                    if show {
                        let is_friendly_alert = !is_spec && it.team == p.team;
                        push_marker(CompassMarkerKind::Intel { team: it.team, is_friendly_alert }, it.pos);
                    }
                }
            }
        }

        // 2. Active squad ping (team-filtered unless Spectator)
        if let Some(ref pg) = self.squad_ping {
            if is_spec || pg.team == p.team {
                push_marker(CompassMarkerKind::SquadPing { is_enemy: pg.is_enemy }, pg.pos);
            }
        }

        // 3. Incoming danger (Playing only + valid living reference entity; deduplicated across all strikes)
        if self.screen == ScreenState::Playing {
            if let Some((ref_id, ref_team)) = ref_ent {
                let mut emitted_arty: Vec<Vec3> = Vec::new();
                if let Some(bw) = self.nearest_blast_warning() {
                    if bw.is_artillery {
                        emitted_arty.push(bw.pos);
                    }
                    push_marker(CompassMarkerKind::Danger { is_artillery: bw.is_artillery }, bw.pos);
                }
                for st in &self.artillery_strikes {
                    if st.shells_left == 0 {
                        continue;
                    }
                    let is_friendly_safe = st.team == ref_team && st.owner_id != ref_id;
                    if is_friendly_safe {
                        continue;
                    }
                    if emitted_arty.iter().any(|p| p.distance_squared(st.target) < 0.01) {
                        continue;
                    }
                    let d = st.target.distance(cam_pos);
                    if d < 45.0 {
                        emitted_arty.push(st.target);
                        push_marker(CompassMarkerKind::Danger { is_artillery: true }, st.target);
                    }
                }
            }
        }

        // 4. Nearest friendly Supply Crate (when living reference soldier needs HP, ammo, or blocks)
        if self.screen == ScreenState::Playing {
            if let Some((ref_id, ref_team)) = ref_ent {
                let re = &self.entities[ref_id];
                let st = re.weapon.stats();
                let needs_supply = re.hp < 75.0 || re.reserve < st.mag_size || re.blocks < 10;
                if needs_supply {
                    let urgent = re.hp < 45.0 || (re.mag == 0 && re.reserve == 0);
                    if let Some((_, cp, bearing_deg)) = self.supply_crates.iter()
                        .filter(|c| c.team == ref_team && c.uses_left > 0 && c.life > 0.0)
                        .filter_map(|c| {
                            let d2 = c.pos.distance_squared(cam_pos);
                            if d2 >= 45.0 * 45.0 {
                                return None;
                            }
                            Self::compass_bearing_deg(cam_pos, c.pos).map(|b| (d2, c.pos, b))
                        })
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                    {
                        let dist = (cp.x - cam_pos.x).hypot(cp.z - cam_pos.z);
                        out.push(CompassMarker {
                            kind: CompassMarkerKind::SupplyCrate { urgent },
                            pos: cp,
                            bearing_deg,
                            dist,
                        });
                    }
                }
            }
        }

        out
    }

    /// True when the local player is actively looking through the Sniper optical scope.
    #[inline]
    pub fn player_sniper_scoped(&self) -> bool {
        if self.config.player_team == PlayerTeamChoice::Spectator {
            return false;
        }
        let p = &self.entities[0];
        p.alive && p.tool == ToolSlot::Weapon && p.weapon == WeaponKind::Sniper && p.ads_blend >= 0.72
    }

    /// Identifies the nearest living ally or enemy directly under the local player's crosshair.
    pub fn crosshair_target(&self) -> Option<CrosshairTarget> {
        if self.screen != ScreenState::Playing || self.config.player_team == PlayerTeamChoice::Spectator {
            return None;
        }
        let p = &self.entities[0];
        if !p.alive {
            return None;
        }
        let eye = p.body.eye_pos();
        let dir = Self::look_dir(p.yaw, p.pitch);
        let sniper_scoped = self.player_sniper_scoped();
        let enemy_range: f32 = if sniper_scoped { 110.0 } else { 56.0 };
        let ally_range: f32 = 72.0;
        let max_range = enemy_range.max(ally_range);
        let wall_d = self.map.raycast(eye, dir, max_range).map(|h| h.dist).unwrap_or(max_range);
        if wall_d <= 0.4 {
            return None;
        }

        let dh2 = dir.x * dir.x + dir.z * dir.z;
        let mut best_d = max_range + 1.0;
        let mut best: Option<(usize, bool, f32)> = None;
        for o in &self.entities {
            if !o.alive || o.id == 0 {
                continue;
            }
            let is_ally = o.team == p.team;
            let cap_range = (if is_ally { ally_range } else { enemy_range }).min(wall_d);
            let body_h = if o.body.crouching { 1.35 } else { 1.85 };
            let t_h = if dh2 > 1e-5 {
                ((o.body.pos.x - eye.x) * dir.x + (o.body.pos.z - eye.z) * dir.z) / dh2
            } else {
                (o.body.pos.y + body_h * 0.5 - eye.y) * dir.y
            };
            let t_clamped = t_h.clamp(0.4, cap_range);
            let seg_y = (eye.y + dir.y * t_clamped).clamp(o.body.pos.y, o.body.pos.y + body_h);
            let seg_pt = Vec3::new(o.body.pos.x, seg_y, o.body.pos.z);
            let t = (seg_pt - eye).dot(dir);
            if t <= 0.4 || t >= best_d || t > cap_range {
                continue;
            }
            if (eye + dir * t).distance_squared(seg_pt) >= 0.58 * 0.58 {
                continue;
            }
            let to_s = seg_pt - eye;
            let sl = to_s.length();
            if sl > 0.25 && self.map.raycast(eye, to_s / sl, sl - 0.12).is_some() {
                continue;
            }
            if !is_ally && self.is_smoke_occluded(eye, seg_pt) {
                continue;
            }
            best_d = t;
            best = Some((o.id, is_ally, t));
        }

        let (oid, is_ally, dist) = best?;
        let oe = &self.entities[oid];
        let carrying_intel = self.mode == GameMode::IntelCtf
            && self.intels.iter().any(|it| it.carrier_id == Some(oid));
        Some(CrosshairTarget {
            entity_id: oid,
            name: oe.name.clone(),
            team: oe.team,
            is_ally,
            hp: oe.hp,
            dist,
            carrying_intel,
        })
    }

    pub fn detonate_satchels(&mut self, owner_id: usize) -> usize {
        let mut blast = Vec::new();
        for i in (0..self.placed_satchels.len()).rev() {
            if self.placed_satchels[i].owner_id == owner_id {
                blast.push(self.placed_satchels.remove(i));
            }
        }
        let count = blast.len();
        if count > 0 && owner_id == 0 {
            self.audio_events.push(SoundCmd::new(AudioEvent::SatchelDetonate));
        }
        for s in blast {
            self.explode_at_with_weapon(s.pos, 4.6, Some(owner_id), "TNT", Some(s.team));
        }
        count
    }

    pub fn use_spade(&mut self, id: usize, dig_three_high: bool) {
        let eye = self.entities[id].body.eye_pos();
        let dir = Self::look_dir(self.entities[id].yaw, self.entities[id].pitch);
        self.entities[id].fire_cd = if dig_three_high { 0.42 } else { 0.24 };
        self.entities[id].swing_anim = 1.0;

        // Terrain raycast FIRST so spade melee never reaches through walls
        let terrain_hit = self.map.raycast(eye, dir, 4.5);
        let max_melee = terrain_hit.as_ref().map_or(3.2, |h| h.dist.min(3.2));
        if let Some((target_id, dist, _)) = self.raycast_entities(id, eye, dir, max_melee) {
            if dist < max_melee {
                self.apply_damage(target_id, Some(id), 58.0, "SPADE", false);
                if self.entities[id].is_player {
                    self.audio_events.push(SoundCmd::new(AudioEvent::SpadeMeleeHit));
                } else if target_id == 0 && self.screen == ScreenState::Playing {
                    self.audio_events.push(SoundCmd::spatial(AudioEvent::SpadeMeleeHit, 0.90, 0.95));
                }
                return;
            }
        }

        if let Some(hit) = terrain_hit {
            let mut removed_coords = Vec::new();
            let mut hit_stone = false;
            let dz_range: &[i32] = if dig_three_high { &[-1, 0, 1] } else { &[0] };
            for &dz in dz_range {
                let vz = hit.voxel.z + dz;
                if let Some(col) = self.map.remove_block(hit.voxel.x, hit.voxel.y, vz) {
                    let maxc = col[0].max(col[1]).max(col[2]) as i32;
                    let minc = col[0].min(col[1]).min(col[2]) as i32;
                    if maxc - minc <= 18 {
                        hit_stone = true;
                    }
                    removed_coords.push(IVec3::new(hit.voxel.x, hit.voxel.y, vz));
                    let wp = VoxelMap::aos_to_render_center(IVec3::new(hit.voxel.x, hit.voxel.y, vz));
                    self.spawn_debris(wp, col, 3);
                    self.entities[id].blocks = (self.entities[id].blocks + 1).min(50);
                    self.blocks_dug_total += 1;
                }
            }
            if !removed_coords.is_empty() {
                if self.entities[id].is_player {
                    let ev = if hit_stone { AudioEvent::SpadeDigStone } else { AudioEvent::SpadeDigDirt };
                    self.audio_events.push(SoundCmd::spatial(ev, 0.95, self.rng.gen_range(0.92..1.08)));
                }
                let collapsed = collapse_floating_around(&mut self.map, &removed_coords, 1800);
                self.spawn_collapsed_debris(&collapsed);
            }
        } else if self.entities[id].is_player {
            self.audio_events.push(SoundCmd::new(AudioEvent::SpadeSwing));
        }
    }

    pub fn use_block_place(&mut self, id: usize) {
        let inf = self.entities[id].is_player && self.config.unlimited_blocks;
        if !inf && self.entities[id].blocks == 0 {
            if self.entities[id].is_player {
                self.audio_events.push(SoundCmd::new(AudioEvent::DryFire));
            }
            return;
        }
        let eye = self.entities[id].body.eye_pos();
        let dir = Self::look_dir(self.entities[id].yaw, self.entities[id].pitch);
        if let Some(hit) = self.map.raycast(eye, dir, 5.2) {
            let pv = hit.prev_voxel;
            if self.voxel_hits_entity(pv) {
                return;
            }
            let col = self.entities[id].block_color;
            if self.map.set_block(pv.x, pv.y, pv.z, col) {
                if !inf {
                    self.entities[id].blocks = self.entities[id].blocks.saturating_sub(1);
                }
                self.entities[id].blocks_built += 1;
                self.entities[id].fire_cd = 0.20;
                self.entities[id].swing_anim = 0.8;
                self.blocks_placed_total += 1;
                if self.entities[id].is_player {
                    self.audio_events.push(SoundCmd::spatial(AudioEvent::BlockPlace, 0.92, self.rng.gen_range(0.94..1.08)));
                }
            }
        }
    }

    pub fn use_block_eyedropper(&mut self, id: usize) {
        let eye = self.entities[id].body.eye_pos();
        let dir = Self::look_dir(self.entities[id].yaw, self.entities[id].pitch);
        if let Some(hit) = self.map.raycast(eye, dir, 10.0) {
            self.entities[id].block_color = self.map.get_color(hit.voxel.x, hit.voxel.y, hit.voxel.z);
            if self.entities[id].is_player {
                self.audio_events.push(SoundCmd::new(AudioEvent::BlockPick));
            }
        }
    }

    /// Physics-safe direct voxel placement for AI engineering blueprints (bridge decks, bunkers, towers, foxholes).
    /// Enforces structural support (no floating blocks!), reach, bounds, and zero entity AABB overlap.
    pub fn bot_place_block_at(&mut self, id: usize, v: IVec3, col: [u8; 3]) -> bool {
        if v.x < 2 || v.x >= MAP_W as i32 - 2 || v.y < 2 || v.y >= MAP_D as i32 - 2 || v.z < 4 || v.z >= MAP_H as i32 - 1 {
            return false;
        }
        if self.map.is_solid(v.x, v.y, v.z) {
            return false;
        }
        let eye = {
            let e = &self.entities[id];
            if !e.alive || e.blocks == 0 || e.fire_cd > 0.0 {
                return false;
            }
            e.body.eye_pos()
        };
        let wp = VoxelMap::aos_to_render_center(v);
        let to_wp = wp - eye;
        let dist = to_wp.length();
        if dist > 5.4 {
            return false;
        }
        // Require unobstructed line-of-sight so bots never build through solid walls
        if dist > 1.0 && self.map.raycast(eye, to_wp / dist, dist - 0.85).is_some() {
            return false;
        }
        // Require at least one solid cardinal neighbor so bots never create floating magic blocks
        let supported = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
            .iter()
            .any(|&(dx, dy, dz)| self.map.is_solid(v.x + dx, v.y + dy, v.z + dz));
        if !supported {
            return false;
        }
        // True AABB overlap check against every living soldier (feet to head!)
        if self.voxel_hits_entity(v) {
            return false;
        }
        if self.map.set_block(v.x, v.y, v.z, col) {
            let d_player = wp.distance(self.entities[0].body.pos);
            let e = &mut self.entities[id];
            let to_v = (wp - eye).normalize_or_zero();
            if to_v.length_squared() > 0.01 {
                e.yaw = (-to_v.x).atan2(-to_v.z);
                e.pitch = to_v.y.clamp(-0.98, 0.98).asin();
            }
            e.tool = ToolSlot::Block;
            e.block_color = col;
            e.blocks = e.blocks.saturating_sub(1);
            e.blocks_built += 1;
            e.fire_cd = 0.22;
            e.swing_anim = 0.8;
            self.blocks_placed_total += 1;
            if d_player < 28.0 && self.screen != ScreenState::MainMenu {
                let g = (1.0 / (1.0 + d_player * 0.09)) * 0.65;
                self.audio_events.push(SoundCmd::spatial(AudioEvent::BlockPlace, g, self.rng.gen_range(0.92..1.08)));
            }
            return true;
        }
        false
    }

    /// Physics-safe direct voxel digging for AI foxholes & trenches.
    pub fn bot_dig_voxel_at(&mut self, id: usize, v: IVec3) -> bool {
        if v.x < 2 || v.x >= MAP_W as i32 - 2 || v.y < 2 || v.y >= MAP_D as i32 - 2 || v.z < 4 || v.z >= MAP_H as i32 - 2 {
            return false;
        }
        if !self.map.is_solid(v.x, v.y, v.z) {
            return false;
        }
        let eye = {
            let e = &self.entities[id];
            if !e.alive || e.fire_cd > 0.0 {
                return false;
            }
            e.body.eye_pos()
        };
        let wp = VoxelMap::aos_to_render_center(v);
        let to_wp = wp - eye;
        let dist = to_wp.length();
        if dist > 4.6 {
            return false;
        }
        // Require unobstructed line-of-sight so bots never dig through intervening walls
        if dist > 1.0 && self.map.raycast(eye, to_wp / dist, dist - 0.85).is_some() {
            return false;
        }
        if let Some(col) = self.map.remove_block(v.x, v.y, v.z) {
            let maxc = col[0].max(col[1]).max(col[2]) as i32;
            let minc = col[0].min(col[1]).min(col[2]) as i32;
            let hit_stone = maxc - minc <= 18;
            self.spawn_debris(wp, col, 3);
            let collapsed = collapse_floating_around(&mut self.map, &[v], 900);
            self.spawn_collapsed_debris(&collapsed);
            let d_player = wp.distance(self.entities[0].body.pos);
            let e = &mut self.entities[id];
            let to_v = (wp - eye).normalize_or_zero();
            if to_v.length_squared() > 0.01 {
                e.yaw = (-to_v.x).atan2(-to_v.z);
                e.pitch = to_v.y.clamp(-0.98, 0.98).asin();
            }
            e.tool = ToolSlot::Spade;
            e.blocks = (e.blocks + 1).min(50);
            e.fire_cd = 0.28;
            e.swing_anim = 1.0;
            self.blocks_dug_total += 1;
            if d_player < 24.0 && self.screen != ScreenState::MainMenu {
                let g = (1.0 / (1.0 + d_player * 0.10)) * 0.60;
                let ev = if hit_stone { AudioEvent::SpadeDigStone } else { AudioEvent::SpadeDigDirt };
                self.audio_events.push(SoundCmd::spatial(ev, g, self.rng.gen_range(0.92..1.08)));
            }
            return true;
        }
        false
    }

    pub fn fire_weapon(&mut self, id: usize, yaw: f32, pitch: f32, ads: bool) {
        let st = self.entities[id].weapon.stats();
        if self.entities[id].mag == 0 {
            self.entities[id].fire_cd = 0.28;
            if self.entities[id].is_player {
                self.audio_events.push(SoundCmd::new(AudioEvent::DryFire));
            }
            if self.entities[id].reserve > 0 {
                self.entities[id].reload_timer = st.reload_time;
                self.entities[id].reload_total = st.reload_time;
                if self.entities[id].is_player {
                    self.audio_events.push(SoundCmd::new(AudioEvent::ReloadStart));
                }
            }
            return;
        }
        self.entities[id].mag -= 1;
        self.entities[id].fire_cd = st.fire_interval;
        self.entities[id].recoil_kick = 1.0;
        self.entities[id].muzzle_flash = 0.055;
        let is_player = self.entities[id].is_player;
        let team = self.entities[id].team;
        let wname = self.entities[id].weapon.short_name();
        let shooter_pos = self.entities[id].body.pos;
        let player_pos = self.entities[0].body.pos;
        let player_eye = self.entities[0].body.eye_pos();

        let is_lmg = self.entities[id].weapon == WeaponKind::Lmg;
        let lmg_bipod = is_lmg && self.entities[id].body.crouching;
        if is_player {
            let rec_mul = if lmg_bipod { 0.50 } else { 1.0 };
            let rx = self.rng.gen_range(-st.recoil_yaw..st.recoil_yaw) * rec_mul;
            let rp = st.recoil_pitch * rec_mul;
            self.entities[id].pitch = (self.entities[id].pitch + rp).clamp(-1.45, 1.45);
            self.entities[id].recoil_recover_pitch += rp * 0.72;
            self.entities[id].yaw += rx;
            let ev = match self.entities[id].weapon {
                WeaponKind::Rifle => AudioEvent::RifleShot,
                WeaponKind::Smg => AudioEvent::SmgShot,
                WeaponKind::Shotgun => AudioEvent::ShotgunShot,
                WeaponKind::Sniper => AudioEvent::SniperShot,
                WeaponKind::Lmg => AudioEvent::LmgShot,
            };
            self.audio_events.push(SoundCmd::spatial(ev, 1.0, self.rng.gen_range(0.95..1.05)));
            if self.entities[id].mag <= 2 {
                let p = if self.entities[id].mag == 0 { 1.22 } else { 0.96 };
                self.audio_events.push(SoundCmd::spatial(AudioEvent::LowAmmoClick, 0.62, p));
            }
        } else if self.distant_shots_this_frame < 3 {
            let d = shooter_pos.distance(player_pos);
            let is_sniper = self.entities[id].weapon == WeaponKind::Sniper;
            let max_audible = if is_sniper { 140.0 } else if is_lmg { 115.0 } else { 95.0 };
            if d < max_audible {
                let menu_mul = if self.screen == ScreenState::MainMenu { 0.22 } else { 1.0 };
                let s_mul = if is_sniper { 1.45 } else if is_lmg { 1.20 } else { 1.0 };
                let g = (1.0 / (1.0 + d * 0.042)) * 0.58 * menu_mul * s_mul;
                if g > 0.04 {
                    self.distant_shots_this_frame += 1;
                    let pitch = if is_sniper {
                        self.rng.gen_range(0.72..0.84)
                    } else if is_lmg {
                        self.rng.gen_range(0.78..0.92)
                    } else {
                        self.rng.gen_range(0.85..1.18)
                    };
                    self.audio_events.push(SoundCmd::spatial(AudioEvent::DistantShot, g.min(1.0), pitch));
                }
            }
        }

        let eye = self.entities[id].body.eye_pos();
        let cam_ref = if self.config.player_team == PlayerTeamChoice::Spectator { self.spec_pos } else { player_pos };
        let muzzle_int = if is_player { 0.55 } else { 0.35 };
        if shooter_pos.distance(cam_ref) < 38.0 && muzzle_int >= self.flash_intensity {
            self.flash_pos = eye;
            self.flash_intensity = muzzle_int;
        }
        let fwd = Self::look_dir(yaw, pitch);
        let eff_ads_t = if self.entities[id].weapon == WeaponKind::Sniper {
            self.entities[id].ads_blend.clamp(0.0, 1.0)
        } else if ads {
            1.0
        } else {
            0.0
        };
        let spread_base = (st.spread_hip + (st.spread_ads - st.spread_hip) * eff_ads_t)
            * if lmg_bipod { 0.55 } else { 1.0 };
        let spread = if is_player {
            spread_base
        } else if self.config.ai_human_aim {
            let (sup, bloom, heat) = self.entities[id].bot.as_ref()
                .map(|b| (b.suppression, b.acquire_bloom, b.fire_heat))
                .unwrap_or((0.0, 0.0, 0.0));
            let hspeed = self.entities[id].body.vel.x.hypot(self.entities[id].body.vel.z);
            let human_mul = 1.04 + sup * 1.35 + bloom * 0.65 + heat * 0.42 + (hspeed / 9.0).clamp(0.0, 0.40);
            spread_base * self.difficulty.spread_mul() * human_mul
        } else {
            spread_base * self.difficulty.spread_mul()
        };
        if !is_player && self.config.ai_human_aim {
            let heat_step = match self.entities[id].weapon {
                WeaponKind::Smg => 0.09,
                WeaponKind::Lmg => 0.095,
                WeaponKind::Rifle => 0.24,
                WeaponKind::Shotgun => 0.42,
                WeaponKind::Sniper => 0.52,
            };
            if let Some(ref mut bot) = self.entities[id].bot {
                bot.fire_heat = (bot.fire_heat + heat_step).min(1.25);
            }
        }
        let tracer_col = if self.entities[id].weapon == WeaponKind::Sniper {
            if team == Team::Blue { [1.0, 0.96, 0.75] } else { [1.0, 0.58, 0.30] }
        } else if is_lmg {
            if team == Team::Blue { [1.0, 0.82, 0.34] } else { [1.0, 0.42, 0.18] }
        } else if team == Team::Blue {
            [1.0, 0.90, 0.45]
        } else {
            [1.0, 0.46, 0.24]
        };

        let mut played_hit_sfx = false;
        let mut played_whiz_sfx = false;
        let mut suppressed_this_shot = [false; 64];
        for _ in 0..st.pellets {
            let dir = (fwd + Vec3::new(
                self.rng.gen_range(-spread..spread),
                self.rng.gen_range(-spread..spread),
                self.rng.gen_range(-spread..spread),
            )).normalize_or_zero();

            let vhit = self.map.raycast(eye, dir, 190.0);
            let max_d = vhit.as_ref().map(|h| h.dist).unwrap_or(190.0);
            let ehit = self.raycast_entities(id, eye, dir, max_d);
            let actual_d = ehit.as_ref().map(|(_, d, _)| *d).unwrap_or(max_d);

            // Bullet whiz past player ear on near misses (max 1 per shot, before impact!)
            if !played_whiz_sfx && !is_player && team != self.entities[0].team && self.screen == ScreenState::Playing && self.entities[0].alive {
                let to_p = player_eye - eye;
                let proj = to_p.dot(dir);
                if proj > 2.0 && proj < actual_d {
                    let perp = (player_eye - (eye + dir * proj)).length();
                    if perp > 0.55 && perp < 2.4 {
                        played_whiz_sfx = true;
                        self.audio_events.push(SoundCmd::spatial(AudioEvent::BulletWhiz, 0.55, self.rng.gen_range(0.9..1.2)));
                    }
                }
            }

            // Near-miss suppression for enemy bots (strictly once per shot per bot, even for shotguns!)
            for b_idx in 1..self.entities.len() {
                if b_idx < suppressed_this_shot.len() && suppressed_this_shot[b_idx] {
                    continue;
                }
                if self.entities[b_idx].alive && self.entities[b_idx].team != team {
                    let beye = self.entities[b_idx].body.eye_pos();
                    let to_b = beye - eye;
                    let proj = to_b.dot(dir);
                    if proj > 2.0 && proj < actual_d {
                        let perp2 = (beye - (eye + dir * proj)).length_squared();
                        if perp2 < 2.4 * 2.4 {
                            if b_idx < suppressed_this_shot.len() {
                                suppressed_this_shot[b_idx] = true;
                            }
                            if let Some(ref mut bot) = self.entities[b_idx].bot {
                                let sup_add = if is_lmg { 0.42 } else { 0.24 };
                                let sup_dur = if is_lmg { 3.2 } else { 2.6 };
                                bot.suppression = (bot.suppression + sup_add).min(1.0);
                                bot.alert_pos = Some(shooter_pos);
                                bot.alert_timer = bot.alert_timer.max(sup_dur);
                            }
                        }
                    }
                }
            }

            if let Some((tid, hit_dist, zone)) = ehit {
                let end_p = eye + dir * hit_dist;
                self.tracers.push(Tracer { from: eye + dir * 0.8 + Vec3::Y * -0.06, to: end_p, color: tracer_col, life: 0.08 });
                let (dmg, is_hs) = match zone {
                    HitZone::Head => (st.damage_head, true),
                    HitZone::Torso => (st.damage_torso, false),
                    HitZone::Limb => (st.damage_limb, false),
                };
                self.apply_damage(tid, Some(id), dmg, wname, is_hs);
                self.spawn_debris(end_p, [190, 28, 22], 3);
                if is_player {
                    self.hitmarker_timer = 0.16;
                    self.hitmarker_headshot = is_hs;
                    if !played_hit_sfx {
                        played_hit_sfx = true;
                        self.audio_events.push(SoundCmd::new(if is_hs { AudioEvent::Headshot } else { AudioEvent::Hit }));
                    }
                }
            } else if let Some(h) = vhit {
                let end_p = eye + dir * h.dist;
                self.tracers.push(Tracer { from: eye + dir * 0.8 + Vec3::Y * -0.06, to: end_p, color: tracer_col, life: 0.07 });
                if let Some(broken_col) = self.map.damage_block(h.voxel.x, h.voxel.y, h.voxel.z, st.block_damage) {
                    let wp = VoxelMap::aos_to_render_center(h.voxel);
                    self.spawn_debris(wp, broken_col, 4);
                    let collapsed = collapse_floating_around(&mut self.map, &[h.voxel], 1200);
                    self.spawn_collapsed_debris(&collapsed);
                } else {
                    self.spawn_debris(end_p + h.normal * 0.08, self.map.get_color(h.voxel.x, h.voxel.y, h.voxel.z), 1);
                }
            } else {
                self.tracers.push(Tracer { from: eye + dir * 0.8 + Vec3::Y * -0.06, to: eye + dir * 120.0, color: tracer_col, life: 0.06 });
            }
        }
    }

    pub fn throw_grenade(&mut self, id: usize) {
        let e = &mut self.entities[id];
        if e.grenades == 0 {
            e.cooking_grenade = false;
            return;
        }
        e.grenades -= 1;
        e.cooking_grenade = false;
        e.fire_cd = 0.85;
        let fuse = e.grenade_fuse.max(0.05);
        let eye = e.body.eye_pos();
        let dir = Self::look_dir(e.yaw, e.pitch);
        let team = e.team;
        self.grenades.push(Grenade {
            pos: eye + dir * 0.65,
            vel: dir * 21.0 + Vec3::Y * 5.8 + e.body.vel * 0.25,
            fuse,
            owner_id: id,
            team,
            is_smoke: false,
        });
    }

    pub fn throw_smoke_grenade(&mut self, id: usize) -> bool {
        if id >= self.entities.len() || !self.entities[id].alive {
            return false;
        }
        let e = &mut self.entities[id];
        if e.smokes == 0 || e.fire_cd > 0.0 {
            return false;
        }
        e.smokes -= 1;
        e.cooking_grenade = false;
        e.fire_cd = 0.75;
        let is_player = e.is_player;
        let eye = e.body.eye_pos();
        let dir = Self::look_dir(e.yaw, e.pitch);
        let team = e.team;
        let vel = e.body.vel;
        self.grenades.push(Grenade {
            pos: eye + dir * 0.65,
            vel: dir * 19.5 + Vec3::Y * 5.2 + vel * 0.2,
            fuse: 1.15,
            owner_id: id,
            team,
            is_smoke: true,
        });
        if is_player {
            self.audio_events.push(SoundCmd::new(AudioEvent::GrenadePin));
        }
        true
    }

    pub fn spawn_smoke_cloud(&mut self, pos: Vec3) {
        if self.smoke_clouds.len() >= 12 {
            // Retire the cloud closest to expiring instead of blindly popping index 0!
            if let Some((min_i, _)) = self.smoke_clouds.iter().enumerate().min_by(|a, b| a.1.life.total_cmp(&b.1.life)) {
                self.smoke_clouds.remove(min_i);
            }
        }
        let anim_seed = self.rng.gen_range(0.0..std::f32::consts::TAU);
        self.smoke_clouds.push(SmokeCloud {
            pos,
            radius: 5.4,
            life: 13.0,
            max_life: 13.0,
            emit_acc: 0.0,
            anim_seed,
        });
        for _ in 0..12 {
            if self.debris.len() >= 580 {
                break;
            }
            let shade = self.rng.gen_range(0.78..0.88);
            self.debris.push(Debris {
                pos: pos + Vec3::new(self.rng.gen_range(-1.6..1.6), self.rng.gen_range(0.2..1.5), self.rng.gen_range(-1.6..1.6)),
                vel: Vec3::new(self.rng.gen_range(-0.9..0.9), self.rng.gen_range(1.1..2.3), self.rng.gen_range(-0.9..0.9)),
                color: [shade, shade, shade + 0.02],
                size: self.rng.gen_range(0.85..1.45),
                life: self.rng.gen_range(2.0..3.6),
                kind: ParticleKind::Smoke,
            });
        }
        let d = pos.distance(self.listener_pos());
        if d < 56.0 {
            let menu_mul = if self.screen == ScreenState::MainMenu { 0.25 } else { 1.0 };
            let g = (1.0 / (1.0 + d * 0.045)) * 0.85 * menu_mul;
            self.audio_events.push(SoundCmd::spatial(AudioEvent::SmokeHiss, g, self.rng.gen_range(0.92..1.08)));
        }
    }

    fn tick_smoke_clouds(&mut self, dt: f32) {
        let mut emits = Vec::new();
        for c in &mut self.smoke_clouds {
            c.life -= dt;
            if c.life > 1.5 {
                c.emit_acc += dt;
                if c.emit_acc >= 0.22 {
                    c.emit_acc = 0.0;
                    emits.push((c.pos, c.radius * 0.75));
                }
            }
        }
        for (pos, rad) in emits {
            if self.debris.len() < 540 {
                let shade = self.rng.gen_range(0.76..0.88);
                self.debris.push(Debris {
                    pos: pos + Vec3::new(self.rng.gen_range(-rad..rad), self.rng.gen_range(0.2..1.2), self.rng.gen_range(-rad..rad)),
                    vel: Vec3::new(self.rng.gen_range(-0.5..0.5), self.rng.gen_range(1.0..2.0), self.rng.gen_range(-0.5..0.5)),
                    color: [shade, shade, (shade + 0.02).min(1.0)],
                    size: self.rng.gen_range(0.75..1.35),
                    life: self.rng.gen_range(1.8..3.0),
                    kind: ParticleKind::Smoke,
                });
            }
        }
        self.smoke_clouds.retain(|c| c.life > 0.0);
    }

    pub fn player_block_line_preview(&self) -> Option<(usize, bool)> {
        if self.screen != ScreenState::Playing || self.config.player_team == PlayerTeamChoice::Spectator {
            return None;
        }
        let p = &self.entities[0];
        if !p.alive || p.tool != ToolSlot::Block {
            return None;
        }
        let start_v = self.block_line_start?;
        let eye = p.body.eye_pos();
        if VoxelMap::aos_to_render_center(start_v).distance(eye) > 6.5 {
            return None;
        }
        let dir = Self::look_dir(p.yaw, p.pitch);
        let hit = self.map.raycast(eye, dir, 5.8)?;
        if hit.prev_voxel == start_v {
            return None;
        }
        let mut temp_placed: Vec<IVec3> = Vec::new();
        for v in Self::compute_block_line(start_v, hit.prev_voxel, 8) {
            if self.map.is_solid(v.x, v.y, v.z) {
                continue;
            }
            let supported = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
                .iter()
                .any(|&(dx, dy, dz)| {
                    let nb = IVec3::new(v.x + dx, v.y + dy, v.z + dz);
                    self.map.is_solid(nb.x, nb.y, nb.z) || temp_placed.contains(&nb)
                });
            if !supported || self.voxel_hits_entity(v) {
                continue;
            }
            temp_placed.push(v);
        }
        let count = temp_placed.len();
        if count == 0 {
            return None;
        }
        let affordable = self.config.unlimited_blocks || (p.blocks as usize) >= count;
        Some((count, affordable))
    }

    pub fn is_smoke_occluded(&self, a: Vec3, b: Vec3) -> bool {
        if self.smoke_clouds.is_empty() {
            return false;
        }
        let ab = b - a;
        let ab_len2 = ab.length_squared().max(1e-6);
        for c in &self.smoke_clouds {
            let scale = c.effective_scale();
            if scale < 0.08 {
                continue;
            }
            let r = c.radius * scale;
            let center = c.pos + Vec3::Y * (1.5 * scale);
            let t = ((center - a).dot(ab) / ab_len2).clamp(0.0, 1.0);
            let closest = a + ab * t;
            if closest.distance_squared(center) < r * r {
                return true;
            }
        }
        false
    }

    pub fn explode_at(&mut self, pos: Vec3, radius: f32, owner_id: Option<usize>) {
        self.explode_at_with_weapon(pos, radius, owner_id, "GRENADE", None);
    }

    pub fn explode_at_with_weapon(
        &mut self,
        pos: Vec3,
        radius: f32,
        owner_id: Option<usize>,
        weapon_name: &str,
        no_ff_team: Option<Team>,
    ) {
        // Compute cover-aware splash damage & suppression BEFORE carving the crater so walls genuinely shield soldiers!
        let dmg_rad = radius * 3.1;
        let mut pending_dmg: Vec<(usize, f32)> = Vec::new();
        for e in &mut self.entities {
            if !e.alive {
                continue;
            }
            let target_pt = e.body.pos + Vec3::Y * 1.2;
            let delta = target_pt - pos;
            let d = delta.length();
            if d < 14.0 {
                if let Some(ref mut bot) = e.bot {
                    bot.suppression = (bot.suppression + 0.55).min(1.0);
                    bot.alert_pos = Some(pos);
                    bot.alert_timer = 3.0;
                }
            }
            if d <= dmg_rad {
                let falloff = 1.0 - (d / dmg_rad);
                let cover_mul = if d > 0.8 {
                    let dir = delta / d;
                    if self.map.raycast(pos, dir, d - 0.5).is_some() { 0.25 } else { 1.0 }
                } else {
                    1.0
                };
                pending_dmg.push((e.id, 130.0 * falloff * cover_mul));
            }
        }

        let vx = pos.x.floor() as i32;
        let vy = pos.z.floor() as i32;
        let hit_water = pos.y < 2.2 && !self.map.is_solid(vx, vy, WATER_LEVEL_Z);
        let aos = VoxelMap::render_to_aos(pos);
        let carved = self.map.carve_sphere(aos, radius);
        let coords: Vec<IVec3> = carved.iter().map(|(v, _)| *v).collect();
        for (i, (v, c)) in carved.iter().enumerate() {
            if i % 3 == 0 {
                self.spawn_debris(VoxelMap::aos_to_render_center(*v), *c, 1);
            }
        }
        let collapsed = collapse_floating_around(&mut self.map, &coords, 2800);
        self.spawn_collapsed_debris(&collapsed);
        self.spawn_smoke_plume(pos, 10);
        if hit_water {
            self.spawn_water_splash(Vec3::new(pos.x, 1.35, pos.z), 12);
        }

        let cam_ref = if self.config.player_team == PlayerTeamChoice::Spectator { self.spec_pos } else { self.entities[0].body.pos };
        let d_player = pos.distance(cam_ref);
        if d_player < 90.0 {
            self.flash_pos = pos;
            self.flash_intensity = 1.0;
        }
        if d_player < 32.0 {
            let sk = ((1.0 - d_player / 32.0) * (radius / 3.5)).clamp(0.0, 1.0);
            self.screen_shake = (self.screen_shake + sk).min(1.0);
        }
        let menu_mul = if self.screen == ScreenState::MainMenu { 0.30 } else { 1.0 };
        let g = (1.0 / (1.0 + d_player * 0.025)) * menu_mul;
        self.audio_events.push(SoundCmd::spatial(AudioEvent::Explosion, g, self.rng.gen_range(0.92..1.08)));

        for (tid, dmg) in pending_dmg {
            if let Some(ft) = no_ff_team {
                if self.entities[tid].team == ft && Some(tid) != owner_id {
                    continue; // TNT does not teamkill teammates!
                }
            }
            let att = if Some(tid) == owner_id && no_ff_team.is_some() { None } else { owner_id };
            self.apply_damage(tid, att, dmg, weapon_name, false);
        }
    }

    pub fn spawn_collapsed_debris(&mut self, collapsed: &[(IVec3, [u8; 3])]) {
        self.collapsed_total += collapsed.len();
        let mut sum = Vec3::ZERO;
        for (i, (v, c)) in collapsed.iter().enumerate() {
            let wp = VoxelMap::aos_to_render_center(*v);
            sum += wp;
            if i % 2 == 0 && self.debris.len() < 420 {
                self.debris.push(Debris {
                    pos: wp,
                    vel: Vec3::new(self.rng.gen_range(-2.5..2.5), self.rng.gen_range(-1.0..2.0), self.rng.gen_range(-2.5..2.5)),
                    color: [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0],
                    size: 0.72,
                    life: 2.2,
                    kind: ParticleKind::Debris,
                });
            }
        }
        if collapsed.len() >= 4 && self.screen == ScreenState::Playing {
            let center = sum / collapsed.len() as f32;
            let cam_ref = if self.config.player_team == PlayerTeamChoice::Spectator {
                self.spec_pos
            } else {
                self.entities[0].body.pos
            };
            let d = center.distance(cam_ref);
            let mass = ((collapsed.len() as f32 - 4.0) / 60.0).clamp(0.0, 1.0);
            if d < 110.0 && self.collapse_audio_cd <= 0.0 {
                let pitch = (1.14 - 0.36 * mass).clamp(0.74, 1.16);
                let gain = ((0.42 + 0.56 * mass) / (1.0 + d * 0.045)).clamp(0.08, 1.0);
                self.audio_events.push(SoundCmd::spatial(AudioEvent::StructureCollapse, gain, pitch));
                self.collapse_audio_cd = 0.28;
            }
            if d < 36.0 && collapsed.len() >= 12
                && self.config.player_team != PlayerTeamChoice::Spectator
                && self.entities[0].alive
            {
                let shake = ((0.12 + 0.36 * mass) * (1.0 - d / 36.0)).clamp(0.0, 0.45);
                self.screen_shake = self.screen_shake.max(shake);
            }
        }
    }

    fn spawn_debris(&mut self, pos: Vec3, rgb: [u8; 3], count: usize) {
        for _ in 0..count {
            if self.debris.len() >= 540 {
                break;
            }
            self.debris.push(Debris {
                pos,
                vel: Vec3::new(self.rng.gen_range(-6.0..6.0), self.rng.gen_range(2.5..8.5), self.rng.gen_range(-6.0..6.0)),
                color: [rgb[0] as f32 / 255.0, rgb[1] as f32 / 255.0, rgb[2] as f32 / 255.0],
                size: self.rng.gen_range(0.18..0.34),
                life: self.rng.gen_range(0.45..1.1),
                kind: ParticleKind::Debris,
            });
        }
    }

    pub fn spawn_smoke_plume(&mut self, pos: Vec3, count: usize) {
        for _ in 0..count {
            if self.debris.len() >= 580 {
                break;
            }
            let shade = self.rng.gen_range(0.18..0.34);
            self.debris.push(Debris {
                pos: pos + Vec3::new(self.rng.gen_range(-0.9..0.9), self.rng.gen_range(0.2..1.0), self.rng.gen_range(-0.9..0.9)),
                vel: Vec3::new(self.rng.gen_range(-0.8..0.8), self.rng.gen_range(1.6..3.4), self.rng.gen_range(-0.8..0.8)),
                color: [shade, shade * 0.98, shade * 0.95],
                size: self.rng.gen_range(0.42..0.78),
                life: self.rng.gen_range(1.8..3.4),
                kind: ParticleKind::Smoke,
            });
        }
    }

    pub fn spawn_water_splash(&mut self, pos: Vec3, count: usize) {
        for _ in 0..count {
            if self.debris.len() >= 580 {
                break;
            }
            self.debris.push(Debris {
                pos,
                vel: Vec3::new(self.rng.gen_range(-3.6..3.6), self.rng.gen_range(3.2..7.4), self.rng.gen_range(-3.6..3.6)),
                color: [0.80, 0.92, 1.0],
                size: self.rng.gen_range(0.16..0.30),
                life: self.rng.gen_range(0.45..0.95),
                kind: ParticleKind::Splash,
            });
        }
    }

    /// Stance-aware Head / Torso / Limb hitbox raycast.
    fn raycast_entities(&self, shooter_id: usize, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<(usize, f32, HitZone)> {
        let shooter_team = self.entities[shooter_id].team;
        let mut best: Option<(usize, f32, HitZone)> = None;
        let mut best_d = max_dist;
        for e in &self.entities {
            if e.id == shooter_id || !e.alive || e.team == shooter_team {
                continue;
            }
            let h = e.body.height();
            let center = e.body.pos + Vec3::Y * (h * 0.5);
            let to_c = center - origin;
            let proj = to_c.dot(dir);
            if proj < 0.0 || proj > best_d {
                continue;
            }
            let closest = origin + dir * proj;
            let dx = closest.x - e.body.pos.x;
            let dz = closest.z - e.body.pos.z;
            let r2 = dx * dx + dz * dz;
            let dy = closest.y - e.body.pos.y;
            let max_y = if e.body.crouching { 2.04 } else { 2.45 };
            if dy < 0.0 || dy > max_y {
                continue;
            }
            let (head_y, torso_y) = if e.body.crouching { (1.48, 0.65) } else { (1.94, 0.90) };
            let zone_opt = if dy >= head_y && r2 <= 0.28 * 0.28 {
                Some(HitZone::Head)
            } else if dy >= torso_y && dy < head_y && r2 <= 0.44 * 0.44 {
                Some(HitZone::Torso)
            } else if dy < torso_y && r2 <= 0.36 * 0.36 {
                Some(HitZone::Limb)
            } else {
                None
            };
            if let Some(zone) = zone_opt {
                best_d = proj;
                best = Some((e.id, proj, zone));
            }
        }
        best
    }

    pub fn apply_damage(&mut self, target_id: usize, attacker_id: Option<usize>, amount: f32, weapon_name: &str, is_headshot: bool) {
        if !self.entities[target_id].alive {
            return;
        }
        // Protect player while browsing the live Main Menu backdrop!
        if self.entities[target_id].is_player && self.screen == ScreenState::MainMenu {
            return;
        }
        let attacker_id = attacker_id.filter(|&aid| aid < self.entities.len());
        let attacker_pos = attacker_id.map(|aid| self.entities[aid].body.pos);
        self.entities[target_id].hp -= amount;
        // Record credit ONLY on nonlethal hits so a 5th finishing attacker never evicts a legitimate assister!
        if amount > 0.0 && self.entities[target_id].hp > 0.0 {
            if let Some(aid) = attacker_id {
                if aid != target_id && self.entities[aid].team != self.entities[target_id].team {
                    let exp = self.time + 10.0;
                    let now = self.time;
                    let credits = &mut self.entities[target_id].damage_credits;
                    if let Some(slot) = credits.iter_mut().find(|c| c.attacker_id == aid && c.damage > 0.0 && c.expire_time >= now) {
                        slot.damage += amount;
                        slot.expire_time = exp;
                    } else if let Some(slot) = credits.iter_mut().find(|c| c.damage <= 0.0 || c.expire_time < now) {
                        *slot = DamageCredit { attacker_id: aid, damage: amount, expire_time: exp };
                    } else if let Some(slot) = credits.iter_mut().min_by(|a, b| a.damage.total_cmp(&b.damage)) {
                        *slot = DamageCredit { attacker_id: aid, damage: amount, expire_time: exp };
                    }
                }
            }
        }
        self.entities[target_id].hit_flinch = 1.0;

        // Alert bot to incoming fire + spike suppression & slight aim flinch!
        if let Some(apos) = attacker_pos {
            let flinch_x = self.rng.gen_range(-0.32..0.32);
            let flinch_y = self.rng.gen_range(-0.22..0.28);
            let flinch_z = self.rng.gen_range(-0.32..0.32);
            if let Some(ref mut bot) = self.entities[target_id].bot {
                bot.alert_pos = Some(apos);
                bot.alert_timer = 3.2;
                bot.suppression = (bot.suppression + 0.48).min(1.0);
                bot.flinch_aim_err = Vec3::new(flinch_x, flinch_y, flinch_z);
            }
        }
        if self.entities[target_id].is_player {
            self.damage_flash = 0.72;
            if amount >= 25.0 {
                self.screen_shake = (self.screen_shake + (amount / 110.0).clamp(0.14, 0.55)).min(1.0);
            }
            if let Some(apos) = attacker_pos {
                let to_a = apos - self.entities[0].body.pos;
                if to_a.x.hypot(to_a.z) > 0.25 {
                    self.damage_dir_yaw = Some((-to_a.x).atan2(-to_a.z));
                    self.damage_dir_timer = 1.25;
                }
            }
            self.audio_events.push(SoundCmd::new(AudioEvent::PlayerHurt));
        }
        if self.entities[target_id].hp <= 0.0 {
            self.kill_entity(target_id, attacker_id, weapon_name, is_headshot);
        }
    }

    fn kill_entity(&mut self, target_id: usize, attacker_id: Option<usize>, weapon_name: &str, is_headshot: bool) {
        if target_id == 0 {
            self.last_killer_id = attacker_id.filter(|&aid| aid != 0 && aid < self.entities.len());
            self.last_killer_weapon = weapon_name.to_string();
            self.last_killer_headshot = is_headshot;
            self.last_killer_dist = self.last_killer_id.map(|aid| {
                self.entities[aid].body.pos.distance(self.entities[0].body.pos)
            });
        }
        let (vname, vteam, vpos, vvel, dropped_fuse, credits) = {
            let v = &mut self.entities[target_id];
            v.alive = false;
            v.hp = 0.0;
            v.kill_streak = 0;
            v.deaths += 1;
            v.respawn_timer = if v.is_player {
                2.8
            } else if self.mode == GameMode::IntelCtf {
                9.5
            } else {
                4.2
            };
            let dropped_fuse = if v.cooking_grenade && v.grenades > 0 {
                v.cooking_grenade = false;
                v.grenades -= 1;
                let rem = v.grenade_fuse.max(0.0);
                v.martyrdom_until = self.time + rem + 0.25;
                Some(rem)
            } else {
                v.cooking_grenade = false;
                None
            };
            if v.is_player {
                self.block_line_start = None;
            }
            let c = v.damage_credits;
            v.damage_credits = [DamageCredit::default(); 4];
            (v.name.clone(), v.team, v.body.pos, v.body.vel, dropped_fuse, c)
        };
        if let Some(fuse) = dropped_fuse {
            self.grenades.push(Grenade {
                pos: vpos + Vec3::Y * 0.9,
                vel: Vec3::new(vvel.x * 0.35, 1.8, vvel.z * 0.35),
                fuse,
                owner_id: target_id,
                team: vteam,
                is_smoke: false,
            });
            if self.screen == ScreenState::Playing && (target_id == 0 || vpos.distance(self.entities[0].body.pos) < 18.0) {
                self.audio_events.push(SoundCmd::spatial(AudioEvent::GrenadeBounce, 0.85, 0.90));
            }
        }
        // Clear active enemy spot ping on target death and remember spotter for assist credit
        let spotter_for_assist = if let Some(pg) = self.squad_ping {
            if pg.is_enemy && pg.target_id == Some(target_id) {
                self.squad_ping = None;
                if pg.team != vteam {
                    pg.spotter_id.filter(|&sid| {
                        sid < self.entities.len() && self.entities[sid].team == pg.team
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        // Award zero-alloc kill assists for credited enemy kills (>= 20 dmg within 10s since last hit)
        let valid_enemy_kill = attacker_id
            .filter(|&aid| aid < self.entities.len() && aid != target_id)
            .is_some_and(|aid| self.entities[aid].team != vteam);
        let mut awarded = [usize::MAX; 5];
        let mut awarded_n = 0usize;
        if valid_enemy_kill {
            for c in credits {
                if c.damage >= 20.0
                    && c.expire_time >= self.time
                    && c.attacker_id < self.entities.len()
                    && c.attacker_id != target_id
                    && Some(c.attacker_id) != attacker_id
                    && self.entities[c.attacker_id].team != vteam
                    && !awarded[..awarded_n].contains(&c.attacker_id)
                {
                    awarded[awarded_n] = c.attacker_id;
                    awarded_n += 1;
                    self.entities[c.attacker_id].assists += 1;
                    if c.attacker_id == 0 && self.screen == ScreenState::Playing {
                        // Dedicated assist banner channel prevents Assist->Kill or Kill->Assist clobbering
                        self.assist_banner_text.clear();
                        self.assist_banner_text.push_str("+50 KILL ASSIST");
                        self.assist_banner_timer = 1.8;
                        self.audio_events.push(SoundCmd::new(AudioEvent::AssistChime));
                    }
                }
            }
            if let Some(sid) = spotter_for_assist {
                if sid < self.entities.len()
                    && sid != target_id
                    && Some(sid) != attacker_id
                    && self.entities[sid].team != vteam
                    && !awarded[..awarded_n].contains(&sid)
                {
                    if awarded_n < awarded.len() {
                        awarded[awarded_n] = sid;
                        awarded_n += 1;
                    }
                    self.entities[sid].assists += 1;
                    if sid == 0 && self.screen == ScreenState::Playing {
                        // Dedicated assist banner channel works identically alive or dead
                        self.assist_banner_text.clear();
                        self.assist_banner_text.push_str("+50 SPOT ASSIST");
                        self.assist_banner_timer = 1.8;
                        self.audio_events.push(SoundCmd::new(AudioEvent::AssistChime));
                    }
                }
            }
        }
        let mut dropped_team: Option<Team> = None;
        for intel in &mut self.intels {
            if intel.carrier_id == Some(target_id) {
                intel.carrier_id = None;
                intel.drop_timer = 0.0;
                let drop_pos = Vec3::new(vpos.x, self.map.ground_world_y_near(vpos.x, vpos.z, vpos.y), vpos.z);
                if drop_pos.distance(intel.home_pos) <= 2.0 {
                    intel.pos = intel.home_pos;
                } else {
                    intel.pos = drop_pos;
                    dropped_team = Some(intel.team);
                }
            }
        }
        if self.mode == GameMode::IntelCtf {
            if let Some(dt_team) = dropped_team {
                self.show_toast(format!("{} INTEL DROPPED!", dt_team.name()), 2.2);
            }
        }
        self.spawn_debris(vpos + Vec3::Y * 1.4, [180, 26, 20], 8);
        self.nav.grid.record_death(vpos);

        // Alert nearby friendly bots when a teammate falls!
        let attacker_id = attacker_id.filter(|&aid| aid < self.entities.len());
        let killer_pos = attacker_id.map(|aid| self.entities[aid].body.pos);
        for other in &mut self.entities[1..] {
            if other.alive && other.team == vteam && other.body.pos.distance(vpos) < 16.0 {
                if let Some(ref mut bot) = other.bot {
                    bot.suppression = (bot.suppression + 0.25).min(1.0);
                    if let Some(kp) = killer_pos {
                        bot.alert_pos = Some(kp);
                        bot.alert_timer = 3.5;
                    }
                }
            }
        }

        let (kname, kteam, is_player_kill, is_afterlife_kill) = if let Some(aid) = attacker_id {
            let ke = &mut self.entities[aid];
            let is_afterlife = !ke.alive || (weapon_name == "GRENADE" && self.time <= ke.martyrdom_until);
            if target_id != aid && vteam != ke.team {
                ke.kills += 1;
                let kti = if ke.team == Team::Blue { 0 } else { 1 };
                self.team_kills[kti] += 1;
                if is_headshot {
                    ke.headshots += 1;
                }
                if !is_afterlife {
                    ke.kill_streak += 1;
                    ke.best_streak = ke.best_streak.max(ke.kill_streak);
                }
            }
            (ke.name.clone(), ke.team, ke.is_player, is_afterlife)
        } else {
            ("WORLD".into(), vteam.enemy(), false, false)
        };
        if is_player_kill && target_id != 0 && vteam != kteam {
            let (mk, ks) = {
                let ke = &mut self.entities[attacker_id.unwrap_or(0)];
                ke.multi_kill_count = if ke.multi_kill_timer > 0.0 { ke.multi_kill_count + 1 } else { 1 };
                ke.multi_kill_timer = 4.5;
                (ke.multi_kill_count, ke.kill_streak)
            };
            let kill_dist = killer_pos.map(|kp| kp.distance(vpos)).unwrap_or(0.0);
            let is_gun_longshot = kill_dist >= 55.0 && !matches!(weapon_name, "SPADE" | "GRENADE" | "TNT" | "ARTILLERY");
            self.kill_banner_text = if mk == 2 {
                format!("DOUBLE KILL!  +200  {}", vname)
            } else if mk == 3 {
                format!("TRIPLE KILL!  +300  {}", vname)
            } else if mk >= 4 {
                format!("MULTI KILL X{mk}!  {}", vname)
            } else if ks >= 10 && ks % 5 == 0 {
                format!("UNSTOPPABLE ({ks})!  {}", vname)
            } else if ks >= 5 && ks % 5 == 0 {
                format!("KILLING SPREE ({ks})!  {}", vname)
            } else if is_afterlife_kill {
                format!("+100 AFTERLIFE {} [{}]", vname, weapon_name)
            } else if weapon_name == "SPADE" {
                format!("+100 MELEE KILL {} [SPADE]", vname)
            } else if is_gun_longshot && is_headshot {
                format!("+100 LONGSHOT {}M {} [HS]", kill_dist.round() as u32, vname)
            } else if is_gun_longshot {
                format!("+100 LONGSHOT {}M {}", kill_dist.round() as u32, vname)
            } else if is_headshot {
                format!("+100 ELIMINATED {} [HEADSHOT]", vname)
            } else {
                format!("+100 ELIMINATED {}", vname)
            };
            // Crimson-red accent highlight for headshots, multikills, streak milestones, afterlife & melee kills
            self.kill_banner_headshot = is_headshot || mk >= 2 || (ks >= 5 && ks % 5 == 0) || is_afterlife_kill || weapon_name == "SPADE";
            self.kill_banner_afterlife = is_afterlife_kill;
            self.kill_banner_timer = 2.4;
            let sfx = if mk >= 2 || (ks >= 5 && ks % 5 == 0) {
                AudioEvent::KillStreak
            } else {
                AudioEvent::KillConfirm
            };
            self.audio_events.push(SoundCmd::new(sfx));
        }

        let hs = if is_headshot { " [HS]" } else { "" };
        let killer_disp = if valid_enemy_kill && awarded_n > 0 {
            let disp_id = if awarded[..awarded_n].contains(&0) { 0 } else { awarded[0] };
            format!("{kname} + {}", self.entities[disp_id].name)
        } else {
            kname
        };
        let is_player_involved = target_id == 0
            || attacker_id == Some(0)
            || awarded[..awarded_n].contains(&0);
        self.kill_feed.insert(0, KillFeedEntry {
            text: format!("{killer_disp} [{weapon_name}]{hs} {vname}"),
            team: kteam,
            life: 6.5,
            is_player_involved,
        });
        if self.kill_feed.len() > 5 {
            self.kill_feed.truncate(5);
        }
    }

    fn tick_grenades(&mut self, dt: f32) {
        let mut detonations = Vec::new();
        let mut bounces = Vec::new();
        for i in (0..self.grenades.len()).rev() {
            let g = &mut self.grenades[i];
            g.fuse -= dt;
            g.vel.y -= 26.0 * dt;
            let next = g.pos + g.vel * dt;
            let dir = next - g.pos;
            let d = dir.length();
            if d > 0.001 {
                if let Some(hit) = self.map.raycast(g.pos, dir / d, d) {
                    if g.vel.length() > 3.2 {
                        bounces.push(g.pos);
                    }
                    let refl = g.vel - 2.0 * g.vel.dot(hit.normal) * hit.normal;
                    g.vel = refl * 0.44;
                    g.pos += hit.normal * 0.16;
                } else {
                    g.pos = next;
                }
            }
            if g.fuse <= 0.0 {
                let removed = self.grenades.remove(i);
                detonations.push((removed.pos, removed.owner_id, removed.is_smoke));
            }
        }
        let ppos = self.listener_pos();
        for bp in bounces {
            let d = bp.distance(ppos);
            if d < 36.0 {
                let g = (1.0 / (1.0 + d * 0.08)) * 0.72;
                self.audio_events.push(SoundCmd::spatial(AudioEvent::GrenadeBounce, g, self.rng.gen_range(0.9..1.15)));
            }
        }
        for (p, oid, is_smoke) in detonations {
            if is_smoke {
                self.spawn_smoke_cloud(p);
            } else {
                self.explode_at(p, 3.1, Some(oid));
            }
        }

        // Tick placed remote TNT satchels (auto-detonate if stuck voxel is blown away!)
        let mut s_blasts = Vec::new();
        for i in (0..self.placed_satchels.len()).rev() {
            self.placed_satchels[i].blink += dt;
            let v = self.placed_satchels[i].voxel;
            if !self.map.is_solid(v.x, v.y, v.z) {
                let s = self.placed_satchels.remove(i);
                s_blasts.push((s.pos, s.owner_id, s.team));
            }
        }
        for (p, oid, team) in s_blasts {
            self.explode_at_with_weapon(p, 4.6, Some(oid), "TNT", Some(team));
        }
    }

    fn tick_fx(&mut self, dt: f32) {
        for i in (0..self.tracers.len()).rev() {
            self.tracers[i].life -= dt;
            if self.tracers[i].life <= 0.0 {
                self.tracers.remove(i);
            }
        }
        for i in (0..self.debris.len()).rev() {
            let d = &mut self.debris[i];
            d.life -= dt;
            match d.kind {
                ParticleKind::Smoke => {
                    d.vel.y = (d.vel.y + 0.6 * dt).min(3.8);
                    d.vel.x *= 1.0 - (dt * 0.6).min(0.4);
                    d.vel.z *= 1.0 - (dt * 0.6).min(0.4);
                    d.size += 0.45 * dt;
                    d.pos += d.vel * dt;
                }
                ParticleKind::Splash => {
                    d.vel.y -= 18.0 * dt;
                    d.pos += d.vel * dt;
                }
                ParticleKind::Debris => {
                    d.vel.y -= 22.0 * dt;
                    d.pos += d.vel * dt;
                    let gy = self.map.surface_world_y(d.pos.x, d.pos.z);
                    if d.pos.y < gy {
                        d.pos.y = gy;
                        d.vel.y *= -0.35;
                        d.vel.x *= 0.6;
                        d.vel.z *= 0.6;
                    }
                }
            }
            if d.life <= 0.0 {
                self.debris.remove(i);
            }
        }
        for i in (0..self.kill_feed.len()).rev() {
            self.kill_feed[i].life -= dt;
            if self.kill_feed[i].life <= 0.0 {
                self.kill_feed.remove(i);
            }
        }
        for i in (0..self.radio_feed.len()).rev() {
            self.radio_feed[i].life -= dt;
            if self.radio_feed[i].life <= 0.0 {
                self.radio_feed.remove(i);
            }
        }
    }

    /// Returns live capture-zone info for the player (or followed spectator target)
    /// when standing inside an active Frontline Sector or KOTH Hill during Playing.
    pub fn active_objective_zone(&self) -> Option<ObjectiveZoneHud> {
        if self.screen != ScreenState::Playing || self.mode == GameMode::IntelCtf {
            return None;
        }
        let ref_id = if self.config.player_team == PlayerTeamChoice::Spectator {
            self.spec_follow_id?
        } else {
            0
        };
        if ref_id >= self.entities.len() || !self.entities[ref_id].alive {
            return None;
        }
        let ref_pos = self.entities[ref_id].body.pos;
        if self.mode == GameMode::KingOfTheHill {
            let hill = &self.sectors[1];
            if Self::in_capture_zone(ref_pos, hill.pos, true) {
                let mut blue_in = 0i32;
                let mut green_in = 0i32;
                for e in &self.entities {
                    if !e.alive { continue; }
                    if Self::in_capture_zone(e.body.pos, hill.pos, true) {
                        if e.team == Team::Blue { blue_in += 1; } else { green_in += 1; }
                    }
                }
                return Some(ObjectiveZoneHud {
                    label: 'H',
                    is_hill: true,
                    progress: hill.progress,
                    owner: hill.owner,
                    blue_in,
                    green_in,
                    contested: blue_in > 0 && green_in > 0,
                });
            }
            return None;
        }
        for sec in &self.sectors {
            if Self::in_capture_zone(ref_pos, sec.pos, false) {
                let mut blue_in = 0i32;
                let mut green_in = 0i32;
                for e in &self.entities {
                    if !e.alive { continue; }
                    if Self::in_capture_zone(e.body.pos, sec.pos, false) {
                        if e.team == Team::Blue { blue_in += 1; } else { green_in += 1; }
                    }
                }
                return Some(ObjectiveZoneHud {
                    label: sec.label,
                    is_hill: false,
                    progress: sec.progress,
                    owner: sec.owner,
                    blue_in,
                    green_in,
                    contested: blue_in > 0 && green_in > 0,
                });
            }
        }
        None
    }

    /// Builds the rich death kill-card string (killer callsign, weapon tag, headshot tag, range).
    pub fn death_banner_text(&self) -> Option<String> {
        if self.entities[0].alive || self.config.player_team == PlayerTeamChoice::Spectator {
            return None;
        }
        let w_tag = if self.last_killer_weapon.is_empty() {
            String::new()
        } else {
            format!(" [{}]", self.last_killer_weapon)
        };
        let hs_tag = if self.last_killer_headshot { " [HS]" } else { "" };
        if let Some(kid) = self.last_killer_id {
            if let Some(ke) = self.entities.get(kid) {
                let d_tag = self.last_killer_dist
                    .map(|d| format!(" ({:.0}M)", d.max(0.0)))
                    .unwrap_or_default();
                return Some(format!("ELIMINATED BY {}{w_tag}{hs_tag}{d_tag}", ke.name));
            }
        }
        if !w_tag.is_empty() {
            return Some(format!("ELIMINATED{w_tag}{hs_tag}"));
        }
        None
    }

    /// Returns broadcast HUD snapshot for the living soldier currently followed in Spectator mode.
    pub fn spectator_follow_hud(&self) -> Option<SpectatorFollowHud> {
        if self.config.player_team != PlayerTeamChoice::Spectator {
            return None;
        }
        let fid = self.spec_follow_id?;
        let fe = self.entities.get(fid)?;
        if !fe.alive {
            return None;
        }
        Some(SpectatorFollowHud {
            entity_id: fid,
            team: fe.team,
            weapon: fe.weapon,
            hp: fe.hp,
            mag: fe.mag,
            reserve: fe.reserve,
            kills: fe.kills,
            assists: fe.assists,
            deaths: fe.deaths,
            kill_streak: fe.kill_streak,
        })
    }

    /// Returns the highest-priority nearby live frag grenade or incoming artillery strike
    /// threatening the local player (or followed spectator target) during Playing.
    pub fn nearest_blast_warning(&self) -> Option<BlastWarningHud> {
        if self.screen != ScreenState::Playing {
            return None;
        }
        let ref_id = if self.config.player_team == PlayerTeamChoice::Spectator {
            self.spec_follow_id?
        } else {
            0
        };
        if ref_id >= self.entities.len() || !self.entities[ref_id].alive {
            return None;
        }
        let ref_pos = self.entities[ref_id].body.pos;
        let ref_team = self.entities[ref_id].team;
        let mut best: Option<BlastWarningHud> = None;
        let consider = |best: &mut Option<BlastWarningHud>, cand: BlastWarningHud| {
            let better = match *best {
                None => true,
                Some(cur) => {
                    (cand.urgent && !cur.urgent)
                        || (cand.urgent == cur.urgent && cand.dist < cur.dist)
                }
            };
            if better {
                *best = Some(cand);
            }
        };
        for g in &self.grenades {
            if g.is_smoke {
                continue;
            }
            if g.owner_id == ref_id && g.fuse > 1.35 {
                continue;
            }
            let d = g.pos.distance(ref_pos);
            if d < 10.5 {
                consider(&mut best, BlastWarningHud {
                    pos: g.pos,
                    dist: d,
                    is_artillery: false,
                    urgent: g.fuse < 1.2 || d < 5.5,
                });
            }
        }
        for s in &self.artillery_strikes {
            if s.team == ref_team && s.owner_id != ref_id {
                continue;
            }
            let hd = (ref_pos.x - s.target.x).hypot(ref_pos.z - s.target.z);
            if hd < 22.0 {
                consider(&mut best, BlastWarningHud {
                    pos: s.target,
                    dist: hd,
                    is_artillery: true,
                    urgent: hd < 12.0,
                });
            }
        }
        best
    }

    /// Single source of truth for CTF intel status pill label and state.
    pub fn intel_hud_status(&self, idx: usize) -> (String, IntelHudState) {
        let it = &self.intels[idx.min(1)];
        let prefix = it.team.name();
        let is_spec = self.config.player_team == PlayerTeamChoice::Spectator;
        if let Some(cid) = it.carrier_id {
            if !is_spec && cid == 0 {
                (format!("{prefix} INTEL: YOU!"), IntelHudState::CarriedByPlayer)
            } else if let Some(ce) = self.entities.get(cid) {
                let cname: String = ce.name.chars().take(11).collect();
                let state = if is_spec {
                    IntelHudState::CarriedSpectator
                } else if ce.team == self.entities[0].team {
                    IntelHudState::CarriedByAlly
                } else {
                    IntelHudState::CarriedByEnemy
                };
                (format!("{prefix} INTEL: {cname}"), state)
            } else {
                (format!("{prefix} INTEL: TAKEN!"), IntelHudState::CarriedSpectator)
            }
        } else if it.is_dropped() {
            let rem = (INTEL_AUTO_RETURN_SECS - it.drop_timer)
                .ceil()
                .clamp(1.0, INTEL_AUTO_RETURN_SECS) as u32;
            (format!("{prefix} INTEL: DROPPED {rem}S"), IntelHudState::Dropped)
        } else {
            (format!("{prefix} INTEL: SAFE"), IntelHudState::Safe)
        }
    }

    /// Returns the nearer valid CTF scoring location (Command Tent or authoritative friendly intel home depot).
    #[inline]
    pub fn carrier_return_target(&self, team: Team, pos: Vec3) -> Vec3 {
        let home_tent = if team == Team::Blue { self.meta.blue_tent } else { self.meta.green_tent };
        let friendly_idx = if team == Team::Blue { 0 } else { 1 };
        let friendly_home = self.intels[friendly_idx].home_pos;
        if pos.distance_squared(home_tent) <= pos.distance_squared(friendly_home) {
            home_tent
        } else {
            friendly_home
        }
    }

    #[inline]
    pub fn in_capture_zone(pos: Vec3, zone_pos: Vec3, is_hill: bool) -> bool {
        let r = if is_hill { 16.0 } else { 12.0 };
        (pos.x - zone_pos.x).hypot(pos.z - zone_pos.z) < r && (pos.y - zone_pos.y).abs() < 3.8
    }

    pub fn in_active_objective_zone(&self, pos: Vec3) -> bool {
        match self.mode {
            GameMode::KingOfTheHill => Self::in_capture_zone(pos, self.sectors[1].pos, true),
            GameMode::FrontlineSectors => self.sectors.iter().any(|s| Self::in_capture_zone(pos, s.pos, false)),
            GameMode::IntelCtf => false,
        }
    }

    fn tick_objectives(&mut self, dt: f32) {
        if self.winner.is_some() {
            return;
        }
        if self.mode == GameMode::IntelCtf {
            for idx in 0..2 {
                let flag_team = self.intels[idx].team;
                if let Some(cid) = self.intels[idx].carrier_id {
                    if cid < self.entities.len() && self.entities[cid].alive {
                        self.intels[idx].pos = self.entities[cid].body.pos + Vec3::Y * 1.3;
                        let target_tent = if flag_team == Team::Blue { self.meta.green_tent } else { self.meta.blue_tent };
                        let friendly_home = self.intels[if flag_team == Team::Blue { 1 } else { 0 }].home_pos;
                        let cpos = self.entities[cid].body.pos;
                        let at_tent = (cpos.x - target_tent.x).hypot(cpos.z - target_tent.z) < 5.5
                            && (cpos.y - target_tent.y).abs() < 3.8;
                        let at_home = (cpos.x - friendly_home.x).hypot(cpos.z - friendly_home.z) < 5.5
                            && (cpos.y - friendly_home.y).abs() < 3.8;
                        if at_tent || at_home {
                            self.entities[cid].caps += 1;
                            self.intels[idx].carrier_id = None;
                            self.intels[idx].pos = self.intels[idx].home_pos;
                            self.intels[idx].drop_timer = 0.0;
                            let scorer = if flag_team == Team::Green {
                                self.blue_score += 1;
                                self.team_caps[0] += 1;
                                "BLUE"
                            } else {
                                self.green_score += 1;
                                self.team_caps[1] += 1;
                                "GREEN"
                            };
                            self.show_toast(format!("{scorer} TEAM CAPTURED INTEL!"), 3.2);
                            let won = if self.blue_score >= self.score_limit {
                                self.winner = Some(Team::Blue);
                                true
                            } else if self.green_score >= self.score_limit {
                                self.winner = Some(Team::Green);
                                true
                            } else {
                                false
                            };
                            if self.screen == ScreenState::Playing {
                                self.audio_events.push(SoundCmd::new(if won { AudioEvent::VictoryFanfare } else { AudioEvent::IntelCap }));
                            }
                            if won {
                                break;
                            }
                        }
                    } else {
                        self.intels[idx].carrier_id = None;
                        self.intels[idx].drop_timer = 0.0;
                    }
                } else {
                    let mut picked_by: Option<(usize, Team, String)> = None;
                    let mut returned = false;
                    for e in &self.entities {
                        if !e.alive || e.body.pos.distance(self.intels[idx].pos) > 3.2 {
                            continue;
                        }
                        if e.team != flag_team {
                            picked_by = Some((e.id, e.team, e.name.clone()));
                            break;
                        } else if self.intels[idx].is_dropped() {
                            returned = true;
                            break;
                        }
                    }
                    if let Some((eid, eteam, ename)) = picked_by {
                        self.intels[idx].carrier_id = Some(eid);
                        self.intels[idx].drop_timer = 0.0;
                        self.show_toast(
                            format!("{} ({}) STOLE {} INTEL!", ename, eteam.name(), flag_team.name()),
                            3.0,
                        );
                        if self.screen == ScreenState::Playing {
                            self.audio_events.push(SoundCmd::new(AudioEvent::IntelAlert));
                        }
                    } else if returned {
                        self.intels[idx].pos = self.intels[idx].home_pos;
                        self.intels[idx].drop_timer = 0.0;
                        self.show_toast(format!("{} INTEL RETURNED!", flag_team.name()), 2.4);
                        if self.screen == ScreenState::Playing {
                            let pitch = if self.config.player_team == PlayerTeamChoice::Spectator {
                                1.0
                            } else if flag_team == self.entities[0].team {
                                1.06
                            } else {
                                0.90
                            };
                            self.audio_events.push(SoundCmd::spatial(AudioEvent::IntelReturn, 0.90, pitch));
                        }
                    } else if self.intels[idx].is_dropped() {
                        self.intels[idx].drop_timer += dt;
                        if self.intels[idx].drop_timer >= INTEL_AUTO_RETURN_SECS {
                            self.intels[idx].pos = self.intels[idx].home_pos;
                            self.intels[idx].drop_timer = 0.0;
                            self.show_toast(format!("{} INTEL AUTO-RETURNED!", flag_team.name()), 2.4);
                            if self.screen == ScreenState::Playing {
                                let pitch = if self.config.player_team == PlayerTeamChoice::Spectator {
                                    1.0
                                } else if flag_team == self.entities[0].team {
                                    1.06
                                } else {
                                    0.90
                                };
                                self.audio_events.push(SoundCmd::spatial(AudioEvent::IntelReturn, 0.90, pitch));
                            }
                        }
                    } else {
                        self.intels[idx].pos = self.intels[idx].home_pos;
                        self.intels[idx].drop_timer = 0.0;
                    }
                }
            }
        } else if self.mode == GameMode::KingOfTheHill {
            let hill = &mut self.sectors[1];
            let anchor_y = self.meta.sector_positions[1].y;
            let cand_y = self.map.ground_world_y_near(hill.pos.x, hill.pos.z, anchor_y);
            if (cand_y - anchor_y).abs() <= 2.5 {
                hill.pos.y = cand_y;
            }
            let mut b = 0i32;
            let mut g = 0i32;
            for e in &self.entities {
                if !e.alive {
                    continue;
                }
                if Self::in_capture_zone(e.body.pos, hill.pos, true) {
                    if e.team == Team::Blue { b += 1; } else { g += 1; }
                }
            }
            let prev_owner = hill.owner;
            if b != g {
                hill.progress = (hill.progress + (b - g) as f32 * 0.12 * dt).clamp(-1.0, 1.0);
                if hill.progress >= 0.90 {
                    hill.owner = Some(Team::Blue);
                } else if hill.progress <= -0.90 {
                    hill.owner = Some(Team::Green);
                } else if hill.progress.abs() < 0.25 {
                    hill.owner = None;
                }
            }
            let contested = b > 0 && g > 0;
            let owner = hill.owner;
            let hill_pos = hill.pos;
            if owner != prev_owner {
                if let Some(new_team) = owner {
                    self.team_caps[if new_team == Team::Blue { 0 } else { 1 }] += 1;
                    for e in &mut self.entities {
                        if e.alive && e.team == new_team && Self::in_capture_zone(e.body.pos, hill_pos, true) {
                            e.caps += 1;
                        }
                    }
                    if self.screen == ScreenState::Playing {
                        let pitch = if self.config.player_team == PlayerTeamChoice::Spectator {
                            1.0
                        } else if new_team == self.entities[0].team {
                            1.08
                        } else {
                            0.86
                        };
                        self.audio_events.push(SoundCmd::spatial(AudioEvent::SectorCaptured, 0.9, pitch));
                    }
                    self.show_toast(format!("HILL CAPTURED BY {}!", new_team.name()), 2.6);
                }
            }
            if owner != self.sector_scoring_team {
                self.sector_scoring_team = owner;
                self.sector_score_timer = 8.0;
            }
            if let Some(mteam) = owner {
                if !contested {
                    self.sector_score_timer -= dt;
                }
                if self.sector_score_timer <= 0.0 {
                    self.sector_score_timer = 8.0;
                    if mteam == Team::Blue {
                        self.blue_score += 1;
                        self.show_toast("BLUE HOLDS THE HILL (+1)", 2.6);
                    } else {
                        self.green_score += 1;
                        self.show_toast("GREEN HOLDS THE HILL (+1)", 2.6);
                    }
                    let won = if self.blue_score >= self.score_limit {
                        self.winner = Some(Team::Blue);
                        true
                    } else if self.green_score >= self.score_limit {
                        self.winner = Some(Team::Green);
                        true
                    } else {
                        false
                    };
                    if self.screen == ScreenState::Playing {
                        self.audio_events.push(SoundCmd::new(if won { AudioEvent::VictoryFanfare } else { AudioEvent::IntelCap }));
                    }
                }
            }
        } else {
            let mut captured = [(' ', Team::Blue, Vec3::ZERO); 3];
            let mut captured_n = 0usize;
            for (idx, sec) in self.sectors.iter_mut().enumerate() {
                let anchor_y = self.meta.sector_positions[idx].y;
                let cand_y = self.map.ground_world_y_near(sec.pos.x, sec.pos.z, anchor_y);
                if (cand_y - anchor_y).abs() <= 2.5 {
                    sec.pos.y = cand_y;
                }
                let mut b = 0i32;
                let mut g = 0i32;
                for e in &self.entities {
                    if !e.alive {
                        continue;
                    }
                    if Self::in_capture_zone(e.body.pos, sec.pos, false) {
                        if e.team == Team::Blue { b += 1; } else { g += 1; }
                    }
                }
                let prev_owner = sec.owner;
                if b != g {
                    sec.progress = (sec.progress + (b - g) as f32 * 0.08 * dt).clamp(-1.0, 1.0);
                    if sec.progress >= 0.95 { sec.owner = Some(Team::Blue); }
                    else if sec.progress <= -0.95 { sec.owner = Some(Team::Green); }
                }
                if sec.owner != prev_owner {
                    if let Some(new_team) = sec.owner {
                        if captured_n < captured.len() {
                            captured[captured_n] = (sec.label, new_team, sec.pos);
                            captured_n += 1;
                        }
                    }
                }
            }
            if captured_n > 0 {
                for &(_, cap_team, cap_pos) in &captured[..captured_n] {
                    self.team_caps[if cap_team == Team::Blue { 0 } else { 1 }] += 1;
                    for e in &mut self.entities {
                        if e.alive && e.team == cap_team && Self::in_capture_zone(e.body.pos, cap_pos, false) {
                            e.caps += 1;
                        }
                    }
                }
                let mut blue_sfx = false;
                let mut green_sfx = false;
                let first_team = captured[0].1;
                let all_same_team = captured[..captured_n].iter().all(|&(_, t, _)| t == first_team);
                let toast = if captured_n == 1 {
                    format!("SECTOR {} CAPTURED BY {}!", captured[0].0, first_team.name())
                } else if all_same_team {
                    let labels = captured[..captured_n]
                        .iter()
                        .map(|&(l, _, _)| l.to_string())
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("SECTORS {labels} CAPTURED BY {}!", first_team.name())
                } else {
                    let parts = captured[..captured_n]
                        .iter()
                        .map(|&(l, t, _)| format!("{l} ({})", t.name()))
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("SECTORS {parts} CAPTURED!")
                };
                if self.screen == ScreenState::Playing {
                    for &(_, new_team, _) in &captured[..captured_n] {
                        let flag = if new_team == Team::Blue { &mut blue_sfx } else { &mut green_sfx };
                        if !*flag {
                            *flag = true;
                            let pitch = if self.config.player_team == PlayerTeamChoice::Spectator {
                                1.0
                            } else if new_team == self.entities[0].team {
                                1.08
                            } else {
                                0.86
                            };
                            self.audio_events.push(SoundCmd::spatial(AudioEvent::SectorCaptured, 0.9, pitch));
                        }
                    }
                }
                self.show_toast(toast, 2.6);
            }

            // Frontline Sectors scoring: holding >=2 sectors earns 1 point every 12s (per-team timer!)
            let blue_owned = self.sectors.iter().filter(|s| s.owner == Some(Team::Blue)).count();
            let green_owned = self.sectors.iter().filter(|s| s.owner == Some(Team::Green)).count();
            let majority = if blue_owned >= 2 {
                Some(Team::Blue)
            } else if green_owned >= 2 {
                Some(Team::Green)
            } else {
                None
            };
            if majority != self.sector_scoring_team {
                self.sector_scoring_team = majority;
                self.sector_score_timer = 12.0;
            }
            if let Some(mteam) = majority {
                self.sector_score_timer -= dt;
                if self.sector_score_timer <= 0.0 {
                    self.sector_score_timer = 12.0;
                    if mteam == Team::Blue {
                        self.blue_score += 1;
                        self.show_toast("BLUE HOLDS FRONTLINE (+1)", 2.6);
                    } else {
                        self.green_score += 1;
                        self.show_toast("GREEN HOLDS FRONTLINE (+1)", 2.6);
                    }
                    let won = if self.blue_score >= self.score_limit {
                        self.winner = Some(Team::Blue);
                        true
                    } else if self.green_score >= self.score_limit {
                        self.winner = Some(Team::Green);
                        true
                    } else {
                        false
                    };
                    if self.screen == ScreenState::Playing {
                        self.audio_events.push(SoundCmd::new(if won { AudioEvent::VictoryFanfare } else { AudioEvent::IntelCap }));
                    }
                }
            }
        }

        // 10-minute match clock tiebreaker so stalled matches always end with a winner!
        if self.screen == ScreenState::Playing && self.winner.is_none() && self.match_time >= MATCH_TIME_LIMIT_SECS {
            let win_team = if self.blue_score > self.green_score {
                Team::Blue
            } else if self.green_score > self.blue_score {
                Team::Green
            } else {
                let [b_kills, g_kills] = self.team_kills;
                if b_kills > g_kills {
                    Team::Blue
                } else if g_kills > b_kills {
                    Team::Green
                } else {
                    let [b_caps, g_caps] = self.team_caps;
                    if b_caps > g_caps {
                        Team::Blue
                    } else if g_caps > b_caps {
                        Team::Green
                    } else if (self.seed & 1) == 0 {
                        Team::Blue
                    } else {
                        Team::Green
                    }
                }
            };
            self.winner = Some(win_team);
            self.show_toast(format!("TIME EXPIRED - {} TEAM WINS!", win_team.name()), 4.0);
            self.audio_events.push(SoundCmd::new(AudioEvent::VictoryFanfare));
        }

        let _ = WATER_LEVEL_Z;
    }
}
