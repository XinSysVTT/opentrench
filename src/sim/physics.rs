//! Direct AABB-vs-voxel physics faithful to classic Ace of Spades 0.75.
//! Standing box: 0.6 x 2.65 x 0.6 (eye height 2.25). Crouch box: 0.6 x 1.75 x 0.6 (eye height 1.42).
//! Uses tight epsilon + explicit ground lock so grounded players NEVER bounce or jump randomly.

use glam::Vec3;
use crate::vxl::{VoxelMap, MAP_D, MAP_H, MAP_W, WATER_LEVEL_Z};

pub const HALF_W: f32 = 0.30;
pub const STAND_H: f32 = 2.65;
pub const CROUCH_H: f32 = 1.75;
pub const EYE_STAND: f32 = 2.25;
pub const EYE_CROUCH: f32 = 1.42;
pub const GRAVITY: f32 = 28.0;
pub const JUMP_VEL: f32 = 10.6;
pub const WALK_SPEED: f32 = 8.4;
pub const SPRINT_SPEED: f32 = 12.0;
pub const CROUCH_SPEED: f32 = 4.6;

const EPS_Y: f32 = 0.002;

#[derive(Clone, Copy, Debug, Default)]
pub struct StepResult {
    pub fall_dmg: f32,
    pub jumped: bool,
    pub landed_speed: f32,
}

pub struct PhysicsBody {
    pub pos: Vec3, // Feet center in render space (Y-up)
    pub vel: Vec3,
    pub on_ground: bool,
    pub in_water: bool,
    pub crouching: bool,
    pub max_fall_speed: f32,
    pub coyote_timer: f32,
}

impl PhysicsBody {
    pub fn new(pos: Vec3) -> Self {
        Self {
            pos,
            vel: Vec3::ZERO,
            on_ground: false,
            in_water: false,
            crouching: false,
            max_fall_speed: 0.0,
            coyote_timer: 0.0,
        }
    }

    pub fn height(&self) -> f32 {
        if self.crouching { CROUCH_H } else { STAND_H }
    }

    pub fn eye_pos(&self) -> Vec3 {
        self.pos + Vec3::Y * if self.crouching { EYE_CROUCH } else { EYE_STAND }
    }

    /// Steps physics by `dt`. `jump_just_pressed` must be edge-triggered so holding SPACE never bounces.
    pub fn step(
        &mut self,
        map: &VoxelMap,
        wish_dir: Vec3,
        speed: f32,
        jump_just_pressed: bool,
        dt: f32,
    ) -> StepResult {
        let clamped_dt = dt.min(0.05);
        let h = self.height();
        let mut res = StepResult::default();

        // Check water immersion at feet
        let feet_aos_z = (MAP_H as i32 - 1) - (self.pos.y + 0.05).floor() as i32;
        self.in_water = feet_aos_z >= WATER_LEVEL_Z;

        // Ground lock BEFORE gravity ONLY when already grounded (so falling entities always trigger landing/fall dmg!)
        if self.on_ground && self.vel.y <= 0.0 {
            let supported = collides(map, Vec3::new(self.pos.x, self.pos.y - 0.04, self.pos.z), h);
            if supported {
                self.vel.y = 0.0;
                self.max_fall_speed = 0.0;
                self.coyote_timer = 0.10;
            } else {
                self.on_ground = false;
                self.coyote_timer = (self.coyote_timer - clamped_dt).max(0.0);
            }
        } else {
            self.coyote_timer = (self.coyote_timer - clamped_dt).max(0.0);
        }

        let eff_speed = if self.in_water { speed * 0.62 } else { speed };
        let accel = if self.on_ground || self.in_water { 14.0 } else { 4.2 };
        let target_vx = wish_dir.x * eff_speed;
        let target_vz = wish_dir.z * eff_speed;
        let t = (accel * clamped_dt).min(1.0);
        self.vel.x += (target_vx - self.vel.x) * t;
        self.vel.z += (target_vz - self.vel.z) * t;

        // Edge-triggered jump with brief coyote window
        if jump_just_pressed && (self.on_ground || self.coyote_timer > 0.0 || self.in_water) {
            self.vel.y = if self.in_water { JUMP_VEL * 0.72 } else { JUMP_VEL };
            self.on_ground = false;
            self.coyote_timer = 0.0;
            res.jumped = true;
        }

        // Apply gravity only when airborne or submerged (moving downward)
        if !self.on_ground || self.vel.y > 0.0 || self.in_water {
            self.vel.y -= (if self.in_water { GRAVITY * 0.45 } else { GRAVITY }) * clamped_dt;
            if self.in_water && self.vel.y < -4.0 {
                self.vel.y = -4.0;
            }
            if !self.on_ground && self.vel.y < 0.0 {
                self.max_fall_speed = self.max_fall_speed.max(-self.vel.y);
            }
        }

        // Horizontal movement with clean 1-block auto step-up (only when actively walking on ground)
        let moving = wish_dir.length_squared() > 0.01;
        let step_y = (self.pos.y + 1.0).floor();

        let nx = self.pos.x + self.vel.x * clamped_dt;
        if !collides(map, Vec3::new(nx, self.pos.y, self.pos.z), h) {
            self.pos.x = nx;
        } else if moving
            && self.on_ground
            && !res.jumped
            && self.vel.y <= 0.1
            && !collides(map, Vec3::new(nx, step_y, self.pos.z), h)
            && collides(map, Vec3::new(nx, step_y - 0.1, self.pos.z), h)
        {
            self.pos.x = nx;
            self.pos.y = step_y;
        } else {
            self.vel.x = 0.0;
        }

        let nz = self.pos.z + self.vel.z * clamped_dt;
        if !collides(map, Vec3::new(self.pos.x, self.pos.y, nz), h) {
            self.pos.z = nz;
        } else if moving
            && self.on_ground
            && !res.jumped
            && self.vel.y <= 0.1
            && !collides(map, Vec3::new(self.pos.x, step_y, nz), h)
            && collides(map, Vec3::new(self.pos.x, step_y - 0.1, nz), h)
        {
            self.pos.z = nz;
            self.pos.y = step_y;
        } else {
            self.vel.z = 0.0;
        }

        // Vertical movement (skip when resting cleanly on ground)
        if !self.on_ground || self.vel.y != 0.0 {
            let ny = self.pos.y + self.vel.y * clamped_dt;
            if !collides(map, Vec3::new(self.pos.x, ny, self.pos.z), h) {
                self.pos.y = ny;
                self.on_ground = false;
            } else {
                if self.vel.y < 0.0 {
                    // Exact voxel top surface snap (never drops into the block below!)
                    self.pos.y = (ny + EPS_Y).floor() + 1.0;
                    if collides(map, self.pos, h) {
                        self.pos.y = self.pos.y.ceil();
                    }
                    res.landed_speed = self.max_fall_speed;
                    if !self.in_water && self.max_fall_speed > 20.0 {
                        res.fall_dmg = ((self.max_fall_speed - 19.0) * 5.2).min(95.0);
                    }
                    self.max_fall_speed = 0.0;
                    self.on_ground = true;
                    self.coyote_timer = 0.10;
                } else if self.vel.y > 0.0 {
                    // Ceiling bump
                    self.pos.y = ((ny + h - EPS_Y).floor() - h).max(self.pos.y - 0.25);
                }
                self.vel.y = 0.0;
            }
        }

        // Re-verify ground support when walking off a ledge so gravity kicks in immediately
        if self.on_ground && !res.jumped {
            if !collides(map, Vec3::new(self.pos.x, self.pos.y - 0.04, self.pos.z), h) {
                self.on_ground = false;
            }
        }

        // Clamp within 512x512 map bounds
        self.pos.x = self.pos.x.clamp(2.0, MAP_W as f32 - 2.0);
        self.pos.z = self.pos.z.clamp(2.0, MAP_D as f32 - 2.0);
        if self.pos.y < 1.0 {
            self.pos.y = 1.0;
            self.vel.y = 0.0;
            self.on_ground = true;
        }
        res
    }
}

pub fn can_stand(map: &VoxelMap, feet: Vec3) -> bool {
    !collides(map, feet, STAND_H)
}

pub fn collides(map: &VoxelMap, feet: Vec3, height: f32) -> bool {
    let x0 = (feet.x - HALF_W).floor() as i32;
    let x1 = (feet.x + HALF_W).floor() as i32;
    let z0 = (feet.z - HALF_W).floor() as i32;
    let z1 = (feet.z + HALF_W).floor() as i32;
    let y0 = (feet.y + EPS_Y).floor() as i32;
    let y1 = (feet.y + height - EPS_Y).floor() as i32;

    for ry in y0..=y1 {
        let aos_z = (MAP_H as i32 - 1) - ry;
        for rz in z0..=z1 {
            for rx in x0..=x1 {
                if map.is_solid(rx, rz, aos_z) {
                    return true;
                }
            }
        }
    }
    false
}
