//! Classic Ace of Spades 0.75 weapons, Spade (1-block & 3-high trench dig), Block tool, & Grenade.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolSlot {
    Spade = 0,   // [1] LMB: dig 1 block (+1 block), RMB: dig 3-high trench!
    Block = 1,   // [2] LMB: place block, RMB: drag-line / eyedropper color copy
    Weapon = 2,  // [3] Primary gun (Rifle / SMG / Shotgun)
    Grenade = 3,   // [4] Hold LMB to cook 3.0s frag, release to throw
    Satchel = 4,   // [5] LMB: plant remote TNT charge, RMB or [G]: detonate!
    Artillery = 5, // [6] Radio designator: LMB calls 3-shell mortar barrage!
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeaponKind {
    Rifle,
    Smg,
    Shotgun,
    Sniper,
    Lmg,
}

#[derive(Clone, Copy, Debug)]
pub struct WeaponStats {
    pub name: &'static str,
    pub mag_size: u32,
    pub reserve_max: u32,
    pub fire_interval: f32,
    pub reload_time: f32,
    pub pellets: u32,
    pub damage_head: f32,
    pub damage_torso: f32,
    pub damage_limb: f32,
    pub spread_hip: f32,
    pub spread_ads: f32,
    pub recoil_pitch: f32,
    pub recoil_yaw: f32,
    pub block_damage: u8,
    pub full_auto: bool,
    pub ads_fov_deg: f32,
}

impl WeaponKind {
    pub fn name(self) -> &'static str {
        self.stats().name
    }

    pub fn short_name(self) -> &'static str {
        match self {
            WeaponKind::Rifle => "RIFLE",
            WeaponKind::Smg => "SMG",
            WeaponKind::Shotgun => "SHOTGUN",
            WeaponKind::Sniper => "SNIPER",
            WeaponKind::Lmg => "LMG",
        }
    }

    pub fn next(self) -> Self {
        match self {
            WeaponKind::Rifle => WeaponKind::Smg,
            WeaponKind::Smg => WeaponKind::Shotgun,
            WeaponKind::Shotgun => WeaponKind::Sniper,
            WeaponKind::Sniper => WeaponKind::Lmg,
            WeaponKind::Lmg => WeaponKind::Rifle,
        }
    }

    /// Exact classic Ace of Spades 0.75 weapon tuning!
    pub fn stats(self) -> WeaponStats {
        match self {
            WeaponKind::Rifle => WeaponStats {
                name: "Semi-Auto Rifle",
                mag_size: 10,
                reserve_max: 50,
                fire_interval: 0.50,
                reload_time: 2.50,
                pellets: 1,
                damage_head: 100.0, // Classic 1-hit headshot!
                damage_torso: 49.0, // 3-shot torso / 2-shot close feel
                damage_limb: 33.0,
                spread_hip: 0.014,
                spread_ads: 0.0012,
                recoil_pitch: 0.036,
                recoil_yaw: 0.006,
                block_damage: 1, // 3 hits break a voxel
                full_auto: false,
                ads_fov_deg: 46.0,
            },
            WeaponKind::Smg => WeaponStats {
                name: "SMG",
                mag_size: 30,
                reserve_max: 120,
                fire_interval: 0.11,
                reload_time: 2.50,
                pellets: 1,
                damage_head: 75.0,
                damage_torso: 29.0,
                damage_limb: 18.0,
                spread_hip: 0.028,
                spread_ads: 0.009,
                recoil_pitch: 0.018,
                recoil_yaw: 0.010,
                block_damage: 1,
                full_auto: true,
                ads_fov_deg: 56.0,
            },
            WeaponKind::Shotgun => WeaponStats {
                name: "Shotgun",
                mag_size: 6,
                reserve_max: 48,
                fire_interval: 1.00,
                reload_time: 2.4,
                pellets: 8,
                damage_head: 37.0,
                damage_torso: 27.0,
                damage_limb: 16.0,
                spread_hip: 0.068,
                spread_ads: 0.046,
                recoil_pitch: 0.064,
                recoil_yaw: 0.014,
                block_damage: 2, // Blasts walls fast at CQC
                full_auto: false,
                ads_fov_deg: 60.0,
            },
            WeaponKind::Sniper => WeaponStats {
                name: "Bolt-Action Sniper",
                mag_size: 5,
                reserve_max: 25,
                fire_interval: 1.35,
                reload_time: 2.85,
                pellets: 1,
                damage_head: 135.0, // Guaranteed 1-hit kill headshot
                damage_torso: 85.0, // Heavy chest punch
                damage_limb: 50.0,
                spread_hip: 0.042,
                spread_ads: 0.00025, // Surgical optical scope accuracy
                recoil_pitch: 0.072,
                recoil_yaw: 0.005,
                block_damage: 2,
                full_auto: false,
                ads_fov_deg: 24.0,
            },
            WeaponKind::Lmg => WeaponStats {
                name: "Light Machine Gun",
                mag_size: 40,
                reserve_max: 160,
                fire_interval: 0.135,
                reload_time: 3.30,
                pellets: 1,
                damage_head: 62.0,
                damage_torso: 34.0,
                damage_limb: 22.0,
                spread_hip: 0.036,
                spread_ads: 0.011,
                recoil_pitch: 0.024,
                recoil_yaw: 0.013,
                block_damage: 1,
                full_auto: true,
                ads_fov_deg: 52.0,
            },
        }
    }
}

/// Classic 16-color BuildandShoot / military fort builder palette
pub const BLOCK_PALETTE: [[u8; 3]; 16] = [
    [156, 140, 100], // 0: Sandbag Tan
    [108, 78, 48],   // 1: Trench Timber
    [116, 114, 108], // 2: Concrete Grey
    [136, 70, 54],   // 3: Brick Red
    [76, 110, 52],   // 4: Grass Olive
    [98, 74, 52],    // 5: Dirt Brown
    [52, 102, 168],  // 6: Blue Team
    [58, 134, 68],   // 7: Green Team
    [158, 150, 132], // 8: Plaster Limestone
    [72, 74, 78],    // 9: Steel Dark
    [198, 178, 130], // 10: Sandstone
    [82, 58, 38],    // 11: Dark Oak
    [190, 186, 174], // 12: Whitewash
    [164, 102, 42],  // 13: Amber Crate
    [142, 46, 42],   // 14: Signal Red
    [48, 48, 46],    // 15: Charcoal
];
