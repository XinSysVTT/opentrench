//! Procedural OpenSpades / KV6-style voxel mesh builders for soldiers, equipped weapons/tools,
//! smooth ADS viewmodels, Intel briefcases, tracers, and debris.

use glam::{Mat4, Vec3};
use crate::sim::weapons::{ToolSlot, WeaponKind};
use crate::sim::world::{Entity, Team, TimeOfDay};
use crate::vxl::mesher::VoxelVertex;

/// Emits a shaded box transformed by `xform`.
pub fn push_box(out: &mut Vec<VoxelVertex>, center: Vec3, half: Vec3, rgb: [f32; 3], xform: Mat4) {
    let corners = [
        Vec3::new(-half.x, -half.y, -half.z),
        Vec3::new( half.x, -half.y, -half.z),
        Vec3::new( half.x,  half.y, -half.z),
        Vec3::new(-half.x,  half.y, -half.z),
        Vec3::new(-half.x, -half.y,  half.z),
        Vec3::new( half.x, -half.y,  half.z),
        Vec3::new( half.x,  half.y,  half.z),
        Vec3::new(-half.x,  half.y,  half.z),
    ];
    let faces: [([usize; 4], Vec3, f32); 6] = [
        ([4, 5, 6, 7], Vec3::Z,     0.94),
        ([1, 0, 3, 2], Vec3::NEG_Z, 0.80),
        ([5, 1, 2, 6], Vec3::X,     0.96),
        ([0, 4, 7, 3], Vec3::NEG_X, 0.74),
        ([3, 7, 6, 2], Vec3::Y,     1.05),
        ([0, 1, 5, 4], Vec3::NEG_Y, 0.60),
    ];
    for (idx, n, mul) in faces {
        let tn = xform.transform_vector3(n).normalize_or_zero();
        let c = [(rgb[0] * mul).min(1.0), (rgb[1] * mul).min(1.0), (rgb[2] * mul).min(1.0), 1.0];
        let p = |i: usize| -> [f32; 3] {
            (xform.transform_point3(center + corners[i])).to_array()
        };
        let v = |i: usize| VoxelVertex { pos: p(i), normal: tn.to_array(), color: c };
        let (a, b, c_i, d) = (v(idx[0]), v(idx[1]), v(idx[2]), v(idx[3]));
        out.push(a); out.push(b); out.push(c_i);
        out.push(a); out.push(c_i); out.push(d);
    }
}

/// Builds an articulated classic Ace of Spades soldier voxel model showing actual equipped weapon/tool!
pub fn push_soldier(out: &mut Vec<VoxelVertex>, e: &Entity, has_intel: bool) {
    let tc = e.team.color();
    let uniform = [tc[0] as f32 / 255.0 * 0.88, tc[1] as f32 / 255.0 * 0.88, tc[2] as f32 / 255.0 * 0.88];
    let helmet = [uniform[0] * 0.70, uniform[1] * 0.70, uniform[2] * 0.70];
    let gear = [0.22, 0.19, 0.14];
    let skin = [0.80, 0.64, 0.50];
    let wood = [0.42, 0.25, 0.13];
    let steel = [0.19, 0.20, 0.21];

    let crouch_off = if e.body.crouching { -0.58 } else { 0.0 };
    let swing = e.walk_phase.sin() * 0.42;
    let base = Mat4::from_translation(e.body.pos) * Mat4::from_rotation_y(e.yaw);

    // Legs (pivoted around hips)
    let leg_l = base * Mat4::from_translation(Vec3::new(-0.18, 0.90 + crouch_off * 0.4, 0.0)) * Mat4::from_rotation_x(swing);
    let leg_r = base * Mat4::from_translation(Vec3::new(0.18, 0.90 + crouch_off * 0.4, 0.0)) * Mat4::from_rotation_x(-swing);
    push_box(out, Vec3::new(0.0, -0.42, 0.0), Vec3::new(0.13, 0.42, 0.14), uniform, leg_l);
    push_box(out, Vec3::new(0.0, -0.42, 0.0), Vec3::new(0.13, 0.42, 0.14), uniform, leg_r);
    push_box(out, Vec3::new(0.0, -0.82, -0.04), Vec3::new(0.14, 0.12, 0.18), gear, leg_l);
    push_box(out, Vec3::new(0.0, -0.82, -0.04), Vec3::new(0.14, 0.12, 0.18), gear, leg_r);

    // Torso + belt + backpack
    let torso_y = 1.42 + crouch_off * 0.65;
    let flinch_rot = Mat4::from_rotation_x(e.hit_flinch * 0.28);
    let upper = base * Mat4::from_translation(Vec3::new(0.0, torso_y, 0.0)) * flinch_rot;
    push_box(out, Vec3::ZERO, Vec3::new(0.32, 0.48, 0.19), uniform, upper);
    push_box(out, Vec3::new(0.0, -0.26, 0.0), Vec3::new(0.34, 0.06, 0.21), gear, upper);
    push_box(out, Vec3::new(0.0, 0.05, 0.24), Vec3::new(0.22, 0.28, 0.10), gear, upper);

    // Carried Intel briefcase on back!
    if has_intel {
        let ic = e.team.enemy().color();
        let icf = [ic[0] as f32 / 255.0, ic[1] as f32 / 255.0, ic[2] as f32 / 255.0];
        push_box(out, Vec3::new(0.0, 0.15, 0.42), Vec3::new(0.30, 0.22, 0.08), icf, upper);
    }

    // Head + Helmet
    push_box(out, Vec3::new(0.0, 0.72, 0.0), Vec3::new(0.19, 0.20, 0.19), skin, upper);
    push_box(out, Vec3::new(0.0, 0.86, 0.0), Vec3::new(0.23, 0.12, 0.24), helmet, upper);
    if e.team == Team::Green {
        push_box(out, Vec3::new(0.0, 0.79, 0.03), Vec3::new(0.26, 0.06, 0.25), helmet, upper);
    }

    // Arms + Actual Equipped Tool/Weapon!
    push_box(out, Vec3::new(-0.42, 0.10, -0.18), Vec3::new(0.10, 0.12, 0.26), uniform, upper);
    push_box(out, Vec3::new(0.40, 0.10, -0.18), Vec3::new(0.10, 0.12, 0.26), uniform, upper);
    match e.tool {
        ToolSlot::Spade => {
            push_box(out, Vec3::new(0.32, 0.08, -0.58), Vec3::new(0.035, 0.035, 0.34), wood, upper);
            push_box(out, Vec3::new(0.32, 0.08, -0.94), Vec3::new(0.12, 0.02, 0.14), steel, upper);
        }
        ToolSlot::Block => {
            let bc = [
                e.block_color[0] as f32 / 255.0,
                e.block_color[1] as f32 / 255.0,
                e.block_color[2] as f32 / 255.0,
            ];
            push_box(out, Vec3::new(0.26, 0.06, -0.52), Vec3::splat(0.18), bc, upper);
        }
        ToolSlot::Grenade => {
            push_box(out, Vec3::new(0.32, 0.10, -0.44), Vec3::new(0.08, 0.10, 0.08), [0.22, 0.34, 0.18], upper);
        }
        ToolSlot::Satchel => {
            push_box(out, Vec3::new(0.30, 0.08, -0.48), Vec3::new(0.14, 0.08, 0.10), [0.54, 0.24, 0.16], upper);
            push_box(out, Vec3::new(0.30, 0.16, -0.48), Vec3::splat(0.04), [0.98, 0.22, 0.18], upper);
        }
        ToolSlot::Artillery => {
            push_box(out, Vec3::new(0.28, 0.10, -0.44), Vec3::new(0.12, 0.08, 0.10), [0.26, 0.30, 0.20], upper);
            push_box(out, Vec3::new(0.28, 0.10, -0.56), Vec3::new(0.05, 0.05, 0.03), [1.0, 0.46, 0.14], upper);
        }
        ToolSlot::Weapon => match e.weapon {
            WeaponKind::Rifle => {
                push_box(out, Vec3::new(0.26, 0.06, -0.58), Vec3::new(0.05, 0.07, 0.36), wood, upper);
                push_box(out, Vec3::new(0.26, 0.11, -0.78), Vec3::new(0.035, 0.04, 0.50), steel, upper);
                if e.muzzle_flash > 0.0 {
                    push_box(out, Vec3::new(0.26, 0.12, -1.35), Vec3::splat(0.16), [1.0, 0.86, 0.28], upper);
                }
            }
            WeaponKind::Smg => {
                push_box(out, Vec3::new(0.26, 0.08, -0.50), Vec3::new(0.045, 0.065, 0.28), steel, upper);
                push_box(out, Vec3::new(0.26, -0.06, -0.52), Vec3::new(0.03, 0.12, 0.04), steel, upper);
                if e.muzzle_flash > 0.0 {
                    push_box(out, Vec3::new(0.26, 0.10, -0.88), Vec3::splat(0.14), [1.0, 0.86, 0.28], upper);
                }
            }
            WeaponKind::Shotgun => {
                push_box(out, Vec3::new(0.26, 0.05, -0.52), Vec3::new(0.06, 0.07, 0.32), wood, upper);
                push_box(out, Vec3::new(0.26, 0.12, -0.72), Vec3::new(0.048, 0.048, 0.42), steel, upper);
                if e.muzzle_flash > 0.0 {
                    push_box(out, Vec3::new(0.26, 0.12, -1.20), Vec3::splat(0.22), [1.0, 0.86, 0.28], upper);
                }
            }
            WeaponKind::Sniper => {
                push_box(out, Vec3::new(0.26, 0.06, -0.62), Vec3::new(0.048, 0.068, 0.42), wood, upper);
                push_box(out, Vec3::new(0.26, 0.11, -0.92), Vec3::new(0.032, 0.036, 0.64), steel, upper);
                push_box(out, Vec3::new(0.26, 0.19, -0.64), Vec3::new(0.030, 0.030, 0.20), steel, upper); // Optical scope!
                if e.muzzle_flash > 0.0 {
                    push_box(out, Vec3::new(0.26, 0.12, -1.58), Vec3::splat(0.18), [1.0, 0.92, 0.46], upper);
                }
            }
            WeaponKind::Lmg => {
                // Heavy receiver + under-slung ammo box + long barrel + bipod legs
                push_box(out, Vec3::new(0.26, 0.08, -0.58), Vec3::new(0.064, 0.084, 0.36), steel, upper);
                push_box(out, Vec3::new(0.26, -0.04, -0.54), Vec3::new(0.072, 0.095, 0.09), [0.28, 0.32, 0.22], upper);
                push_box(out, Vec3::new(0.26, 0.10, -0.94), Vec3::new(0.042, 0.044, 0.48), steel, upper);
                push_box(out, Vec3::new(0.19, -0.08, -1.16), Vec3::new(0.018, 0.16, 0.018), steel, upper);
                push_box(out, Vec3::new(0.33, -0.08, -1.16), Vec3::new(0.018, 0.16, 0.018), steel, upper);
                if e.muzzle_flash > 0.0 {
                    push_box(out, Vec3::new(0.26, 0.10, -1.44), Vec3::splat(0.20), [1.0, 0.82, 0.32], upper);
                }
            }
        },
    }
}

/// Crisp 3-axis intersecting WWII muzzle flash star for first-person viewmodels.
fn push_muzzle_star(out: &mut Vec<VoxelVertex>, center: Vec3, scale: f32, col: [f32; 3], xf: Mat4) {
    let core = [
        (col[0] + 0.12).min(1.0),
        (col[1] + 0.12).min(1.0),
        (col[2] + 0.35).min(1.0),
    ];
    push_box(out, center, Vec3::splat(scale * 0.36), core, xf);
    push_box(out, center, Vec3::new(scale * 1.15, scale * 0.22, scale * 0.22), col, xf);
    push_box(out, center, Vec3::new(scale * 0.22, scale * 1.15, scale * 0.22), col, xf);
    push_box(out, center + Vec3::new(0.0, 0.0, -scale * 0.32), Vec3::new(scale * 0.24, scale * 0.24, scale * 0.90), col, xf);
}

/// Builds crisp first-person viewmodels with smooth ADS blending, sprint tilt, & reload dip.
pub fn push_viewmodel(out: &mut Vec<VoxelVertex>, e: &Entity) {
    let tc = e.team.color();
    let sleeve = [tc[0] as f32 / 255.0 * 0.82, tc[1] as f32 / 255.0 * 0.82, tc[2] as f32 / 255.0 * 0.82];
    let skin = [0.80, 0.64, 0.50];
    let wood = [0.42, 0.25, 0.13];
    let steel = [0.19, 0.20, 0.22];
    let brass = [0.76, 0.62, 0.28];

    let ab = e.ads_blend.clamp(0.0, 1.0);
    let bob_scale = 1.0 - ab * 0.84;
    let bob_x = e.walk_phase.sin() * 0.012 * bob_scale;
    let bob_y = (e.walk_phase * 2.0).cos().abs() * -0.012 * bob_scale;
    let reload_frac = if e.reload_timer > 0.0 && e.reload_total > 0.01 {
        let t = 1.0 - (e.reload_timer / e.reload_total).clamp(0.0, 1.0);
        (t * std::f32::consts::PI).sin()
    } else {
        0.0
    };
    let reload_y = -0.20 * reload_frac;
    let sprint_y = if e.sprinting { -0.05 } else { 0.0 };
    let sprint_roll = if e.sprinting { 0.22 } else { 0.0 };
    let kick_z = e.recoil_kick * 0.085;
    let kick_pitch = e.recoil_kick * 0.08;
    let swing_rot = e.swing_anim * 0.72;

    let hip_pos = Vec3::new(0.24 + bob_x, -0.22 + bob_y + reload_y + sprint_y, -0.38 + kick_z);
    let sy = match e.weapon {
        WeaponKind::Rifle | WeaponKind::Sniper => 0.072,
        WeaponKind::Smg => 0.076,
        WeaponKind::Shotgun => 0.068,
        WeaponKind::Lmg => 0.078,
    };
    let ads_pos = Vec3::new(bob_x, -sy + bob_y + reload_y, -0.30 + kick_z);
    let base_pos = if e.tool == ToolSlot::Weapon {
        hip_pos.lerp(ads_pos, ab)
    } else {
        hip_pos
    };

    let xf = Mat4::from_translation(base_pos)
        * Mat4::from_rotation_z(sprint_roll * (1.0 - ab))
        * Mat4::from_rotation_x(-swing_rot + kick_pitch - reload_frac * 0.48 - if e.sprinting { 0.14 } else { 0.0 });

    match e.tool {
        ToolSlot::Spade => {
            push_box(out, Vec3::new(0.02, -0.12, 0.04), Vec3::new(0.045, 0.045, 0.14), sleeve, xf);
            push_box(out, Vec3::new(0.0, -0.04, -0.08), Vec3::new(0.036, 0.036, 0.04), skin, xf);
            let sxf = xf * Mat4::from_rotation_x(0.35);
            push_box(out, Vec3::new(0.0, 0.06, -0.26), Vec3::new(0.018, 0.018, 0.24), wood, sxf);
            push_box(out, Vec3::new(0.0, 0.06, -0.52), Vec3::new(0.085, 0.012, 0.11), steel, sxf);
        }
        ToolSlot::Block => {
            let c = [
                e.block_color[0] as f32 / 255.0,
                e.block_color[1] as f32 / 255.0,
                e.block_color[2] as f32 / 255.0,
            ];
            push_box(out, Vec3::new(0.02, -0.14, 0.02), Vec3::new(0.05, 0.05, 0.15), sleeve, xf);
            push_box(out, Vec3::new(0.0, -0.06, -0.10), Vec3::new(0.04, 0.04, 0.05), skin, xf);
            push_box(out, Vec3::new(0.0, 0.02, -0.28), Vec3::splat(0.11), c, xf);
        }
        ToolSlot::Grenade => {
            push_box(out, Vec3::new(0.02, -0.12, 0.04), Vec3::new(0.048, 0.048, 0.14), sleeve, xf);
            push_box(out, Vec3::new(0.0, -0.03, -0.10), Vec3::new(0.04, 0.04, 0.05), skin, xf);
            let col = if e.cooking_grenade && (e.grenade_fuse * 8.0) as i32 % 2 == 0 {
                [0.95, 0.35, 0.18]
            } else {
                [0.24, 0.34, 0.20]
            };
            push_box(out, Vec3::new(0.0, 0.02, -0.18), Vec3::new(0.055, 0.072, 0.055), col, xf);
            push_box(out, Vec3::new(0.0, 0.10, -0.18), Vec3::new(0.025, 0.022, 0.025), steel, xf);
        }
        ToolSlot::Satchel => {
            push_box(out, Vec3::new(0.02, -0.12, 0.04), Vec3::new(0.048, 0.048, 0.14), sleeve, xf);
            push_box(out, Vec3::new(0.0, -0.03, -0.10), Vec3::new(0.04, 0.04, 0.05), skin, xf);
            push_box(out, Vec3::new(0.0, 0.02, -0.22), Vec3::new(0.10, 0.052, 0.07), [0.56, 0.24, 0.16], xf);
            push_box(out, Vec3::new(0.0, 0.08, -0.22), Vec3::splat(0.024), [0.98, 0.22, 0.16], xf);
        }
        ToolSlot::Artillery => {
            // Olive-drab WWII field binoculars / radio target designator with orange reticle lens
            let olive = [0.24, 0.28, 0.19];
            push_box(out, Vec3::new(0.02, -0.13, 0.04), Vec3::new(0.046, 0.046, 0.14), sleeve, xf);
            push_box(out, Vec3::new(-0.08, -0.11, 0.02), Vec3::new(0.042, 0.042, 0.12), sleeve, xf);
            push_box(out, Vec3::new(-0.05, 0.02, -0.22), Vec3::new(0.042, 0.042, 0.10), olive, xf);
            push_box(out, Vec3::new( 0.05, 0.02, -0.22), Vec3::new(0.042, 0.042, 0.10), olive, xf);
            push_box(out, Vec3::new( 0.00, 0.02, -0.20), Vec3::new(0.040, 0.020, 0.04), steel, xf);
            push_box(out, Vec3::new(-0.05, 0.02, -0.33), Vec3::new(0.032, 0.032, 0.015), [1.0, 0.50, 0.16], xf);
            push_box(out, Vec3::new( 0.05, 0.02, -0.33), Vec3::new(0.032, 0.032, 0.015), [1.0, 0.50, 0.16], xf);
            // Radio antenna stub
            push_box(out, Vec3::new( 0.08, 0.12, -0.18), Vec3::new(0.008, 0.09, 0.008), steel, xf);
        }
        ToolSlot::Weapon => {
            if e.weapon == WeaponKind::Sniper && e.ads_blend >= 0.72 {
                // Full-screen optical scope overlay takes over — hide gun geometry cleanly!
                return;
            }
            push_box(out, Vec3::new(-0.08, -0.09, -0.16), Vec3::new(0.038, 0.038, 0.13), sleeve, xf);
            push_box(out, Vec3::new(-0.02, -0.04, -0.26), Vec3::new(0.032, 0.032, 0.04), skin, xf);
            push_box(out, Vec3::new(0.05, -0.11, 0.06), Vec3::new(0.040, 0.040, 0.11), sleeve, xf);
            match e.weapon {
                WeaponKind::Rifle => {
                    push_box(out, Vec3::new(0.0, -0.028, -0.18), Vec3::new(0.032, 0.042, 0.28), wood, xf);
                    push_box(out, Vec3::new(0.0, 0.020, -0.24), Vec3::new(0.022, 0.024, 0.26), steel, xf);
                    push_box(out, Vec3::new(0.0, 0.022, -0.52), Vec3::new(0.014, 0.016, 0.18), steel, xf);
                    push_box(out, Vec3::new(0.0, -0.005, -0.34), Vec3::new(0.034, 0.034, 0.015), brass, xf);
                    push_box(out, Vec3::new(-0.016, 0.056, -0.02), Vec3::new(0.005, 0.014, 0.008), steel, xf);
                    push_box(out, Vec3::new( 0.016, 0.056, -0.02), Vec3::new(0.005, 0.014, 0.008), steel, xf);
                    push_box(out, Vec3::new( 0.000, 0.057, -0.58), Vec3::new(0.004, 0.015, 0.006), steel, xf);
                    if e.muzzle_flash > 0.0 {
                        push_muzzle_star(out, Vec3::new(0.0, 0.022, -0.74), 0.095, [1.0, 0.86, 0.28], xf);
                    }
                }
                WeaponKind::Smg => {
                    push_box(out, Vec3::new(0.0, 0.008, -0.16), Vec3::new(0.030, 0.044, 0.22), steel, xf);
                    push_box(out, Vec3::new(0.0, 0.022, -0.40), Vec3::new(0.016, 0.016, 0.16), steel, xf);
                    push_box(out, Vec3::new(0.0, -0.11, -0.19), Vec3::new(0.020, 0.095, 0.028), steel, xf);
                    push_box(out, Vec3::new(0.0, -0.04, -0.32), Vec3::new(0.028, 0.034, 0.09), wood, xf);
                    push_box(out, Vec3::new(-0.018, 0.060, -0.02), Vec3::new(0.006, 0.014, 0.008), steel, xf);
                    push_box(out, Vec3::new( 0.018, 0.060, -0.02), Vec3::new(0.006, 0.014, 0.008), steel, xf);
                    push_box(out, Vec3::new( 0.000, 0.062, -0.46), Vec3::new(0.004, 0.014, 0.006), steel, xf);
                    if e.muzzle_flash > 0.0 {
                        push_muzzle_star(out, Vec3::new(0.0, 0.022, -0.58), 0.085, [1.0, 0.86, 0.28], xf);
                    }
                }
                WeaponKind::Shotgun => {
                    push_box(out, Vec3::new(0.0, -0.022, -0.16), Vec3::new(0.034, 0.040, 0.24), wood, xf);
                    push_box(out, Vec3::new(0.0, 0.022, -0.28), Vec3::new(0.022, 0.022, 0.34), steel, xf);
                    push_box(out, Vec3::new(0.0, -0.012, -0.38), Vec3::new(0.030, 0.028, 0.12), wood, xf);
                    push_box(out, Vec3::new(0.0, 0.056, -0.56), Vec3::new(0.005, 0.012, 0.006), brass, xf);
                    if e.muzzle_flash > 0.0 {
                        push_muzzle_star(out, Vec3::new(0.0, 0.022, -0.66), 0.12, [1.0, 0.84, 0.26], xf);
                    }
                }
                WeaponKind::Sniper => {
                    push_box(out, Vec3::new(0.0, -0.028, -0.20), Vec3::new(0.032, 0.042, 0.32), wood, xf);
                    push_box(out, Vec3::new(0.0, 0.020, -0.28), Vec3::new(0.022, 0.024, 0.30), steel, xf);
                    push_box(out, Vec3::new(0.0, 0.022, -0.60), Vec3::new(0.013, 0.015, 0.24), steel, xf);
                    push_box(out, Vec3::new(0.0, -0.005, -0.38), Vec3::new(0.034, 0.034, 0.016), brass, xf);
                    // Top-mounted WWII telescopic scope tube + optic rings
                    push_box(out, Vec3::new(0.0, 0.068, -0.22), Vec3::new(0.018, 0.018, 0.16), steel, xf);
                    push_box(out, Vec3::new(0.0, 0.068, -0.07), Vec3::new(0.024, 0.024, 0.016), [0.12, 0.13, 0.15], xf);
                    push_box(out, Vec3::new(0.0, 0.068, -0.37), Vec3::new(0.026, 0.026, 0.016), [0.12, 0.13, 0.15], xf);
                    push_box(out, Vec3::new(0.0, 0.046, -0.15), Vec3::new(0.010, 0.018, 0.012), steel, xf);
                    push_box(out, Vec3::new(0.0, 0.046, -0.29), Vec3::new(0.010, 0.018, 0.012), steel, xf);
                    if e.muzzle_flash > 0.0 {
                        push_muzzle_star(out, Vec3::new(0.0, 0.022, -0.88), 0.115, [1.0, 0.94, 0.44], xf);
                    }
                }
                WeaponKind::Lmg => {
                    // Heavy wooden stock, boxy receiver, under-slung ammo box, carry handle & ventilated barrel shroud
                    push_box(out, Vec3::new(0.0, -0.026, -0.14), Vec3::new(0.036, 0.048, 0.24), wood, xf);
                    push_box(out, Vec3::new(0.0, 0.012, -0.22), Vec3::new(0.038, 0.048, 0.28), steel, xf);
                    push_box(out, Vec3::new(0.0, -0.088, -0.24), Vec3::new(0.046, 0.068, 0.072), [0.28, 0.34, 0.22], xf);
                    push_box(out, Vec3::new(0.024, 0.072, -0.18), Vec3::new(0.010, 0.022, 0.060), [0.16, 0.17, 0.18], xf);
                    push_box(out, Vec3::new(0.0, 0.022, -0.50), Vec3::new(0.026, 0.026, 0.26), [0.26, 0.27, 0.29], xf);
                    push_box(out, Vec3::new(0.0, 0.022, -0.72), Vec3::new(0.014, 0.016, 0.14), steel, xf);
                    // Bipod folded forward under barrel shroud
                    push_box(out, Vec3::new(-0.024, -0.014, -0.56), Vec3::new(0.008, 0.010, 0.14), steel, xf);
                    push_box(out, Vec3::new( 0.024, -0.014, -0.56), Vec3::new(0.008, 0.010, 0.14), steel, xf);
                    // Dual iron sights
                    push_box(out, Vec3::new(-0.018, 0.062, -0.04), Vec3::new(0.006, 0.016, 0.008), steel, xf);
                    push_box(out, Vec3::new( 0.018, 0.062, -0.04), Vec3::new(0.006, 0.016, 0.008), steel, xf);
                    push_box(out, Vec3::new( 0.000, 0.064, -0.68), Vec3::new(0.005, 0.016, 0.006), steel, xf);
                    if e.muzzle_flash > 0.0 {
                        push_muzzle_star(out, Vec3::new(0.0, 0.022, -0.88), 0.105, [1.0, 0.84, 0.30], xf);
                    }
                }
            }
        }
    }
}

pub fn push_intel_briefcase(out: &mut Vec<VoxelVertex>, pos: Vec3, team: Team, bob: f32) {
    let tc = team.color();
    let c = [tc[0] as f32 / 255.0, tc[1] as f32 / 255.0, tc[2] as f32 / 255.0];
    let xf = Mat4::from_translation(pos + Vec3::Y * (0.9 + bob)) * Mat4::from_rotation_y(bob * 4.0);
    push_box(out, Vec3::ZERO, Vec3::new(0.45, 0.32, 0.14), c, xf);
    push_box(out, Vec3::new(0.0, 0.38, 0.0), Vec3::new(0.16, 0.06, 0.05), [0.88, 0.78, 0.30], xf);
}

pub fn push_tracer(out: &mut Vec<VoxelVertex>, from: Vec3, to: Vec3, color: [f32; 3]) {
    let delta = to - from;
    let len = delta.length();
    if len < 0.4 {
        return;
    }
    let dir = delta / len;
    let mid = from + dir * len.min(18.0) * 0.5;
    let up = if dir.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let right = dir.cross(up).normalize();
    let u2 = right.cross(dir).normalize();
    let basis = glam::Mat3::from_cols(right, u2, -dir);
    let xf = Mat4::from_translation(mid) * Mat4::from_mat3(basis);
    let start = out.len();
    push_box(out, Vec3::ZERO, Vec3::new(0.04, 0.04, len.min(18.0) * 0.5), color, xf);
    for v in &mut out[start..] {
        v.normal = [0.0, 0.0, 0.0];
    }
}

pub fn push_satchel(out: &mut Vec<VoxelVertex>, pos: Vec3, blink: f32) {
    push_box(out, pos, Vec3::new(0.22, 0.12, 0.16), [0.54, 0.24, 0.16], Mat4::IDENTITY);
    let led_on = (blink * 4.0).sin() > 0.0;
    let led_col = if led_on { [1.0, 0.18, 0.14] } else { [0.32, 0.08, 0.06] };
    let start = out.len();
    push_box(out, pos + Vec3::Y * 0.14, Vec3::splat(0.06), led_col, Mat4::IDENTITY);
    if led_on {
        for v in &mut out[start..] {
            v.normal = [0.0, 0.0, 0.0];
        }
    }
}

/// Animated waving team/sector flag on a tall steel pole with brass finial.
pub fn push_waving_flag(out: &mut Vec<VoxelVertex>, base_pos: Vec3, rgb: [f32; 3], time: f32, height_frac: f32) {
    let pole_h = 6.2f32;
    let pole_col = [0.22, 0.23, 0.24];
    let brass = [0.88, 0.72, 0.28];
    push_box(out, base_pos + Vec3::Y * (pole_h * 0.5), Vec3::new(0.08, pole_h * 0.5, 0.08), pole_col, Mat4::IDENTITY);
    push_box(out, base_pos + Vec3::Y * (pole_h + 0.16), Vec3::splat(0.14), brass, Mat4::IDENTITY);

    let flag_y = base_pos.y + 1.8 + 4.0 * height_frac.clamp(0.25, 1.0);
    for seg in 0..4usize {
        let wave = (time * 4.5 - seg as f32 * 0.55).sin() * (0.04 + seg as f32 * 0.035);
        let seg_x = base_pos.x + 0.34 + seg as f32 * 0.46;
        let seg_z = base_pos.z + wave;
        let shade = 0.90 + (wave * 1.6).clamp(-0.14, 0.14);
        let col = [(rgb[0] * shade).min(1.0), (rgb[1] * shade).min(1.0), (rgb[2] * shade).min(1.0)];
        let h_half = if seg == 3 { 0.42 } else { 0.52 };
        push_box(out, Vec3::new(seg_x, flag_y, seg_z), Vec3::new(0.29, h_half, 0.085), col, Mat4::IDENTITY);
    }
}

/// Ground artillery target smoke flare canister + emissive pulsing crimson beacon.
pub fn push_artillery_flare(out: &mut Vec<VoxelVertex>, pos: Vec3, time: f32) {
    push_box(out, pos + Vec3::Y * 0.18, Vec3::new(0.16, 0.18, 0.16), [0.36, 0.14, 0.12], Mat4::IDENTITY);
    let pulse = (time * 10.0).sin() * 0.5 + 0.5;
    let glow_col = [1.0, 0.22 + pulse * 0.36, 0.10];
    let start = out.len();
    push_box(out, pos + Vec3::Y * 0.48, Vec3::splat(0.14 + pulse * 0.06), glow_col, Mat4::IDENTITY);
    for v in &mut out[start..] {
        v.normal = [0.0, 0.0, 0.0];
    }
}

/// Wooden field supply & medkit crate with red cross emblem and team corner bands.
pub fn push_supply_crate(out: &mut Vec<VoxelVertex>, pos: Vec3, team: Team) {
    let tc = team.color();
    let band = [tc[0] as f32 / 255.0, tc[1] as f32 / 255.0, tc[2] as f32 / 255.0];
    let wood = [0.46, 0.38, 0.22];
    let white = [0.95, 0.95, 0.92];
    let red = [0.90, 0.18, 0.16];
    let c = pos + Vec3::Y * 0.38;
    push_box(out, c, Vec3::new(0.52, 0.38, 0.42), wood, Mat4::IDENTITY);
    push_box(out, c + Vec3::new(-0.46, 0.0, 0.0), Vec3::new(0.09, 0.40, 0.44), band, Mat4::IDENTITY);
    push_box(out, c + Vec3::new( 0.46, 0.0, 0.0), Vec3::new(0.09, 0.40, 0.44), band, Mat4::IDENTITY);
    // White medkit patch + crisp red cross on lid
    push_box(out, c + Vec3::Y * 0.39, Vec3::new(0.28, 0.03, 0.28), white, Mat4::IDENTITY);
    push_box(out, c + Vec3::Y * 0.42, Vec3::new(0.18, 0.02, 0.06), red, Mat4::IDENTITY);
    push_box(out, c + Vec3::Y * 0.42, Vec3::new(0.06, 0.02, 0.18), red, Mat4::IDENTITY);
}

/// Double-sided unshaded emissive quad (12 vertices — 3x lighter than a 36-vertex box for sky/stars).
fn push_emissive_quad(
    out: &mut Vec<VoxelVertex>,
    center: Vec3,
    right: Vec3,
    up: Vec3,
    half_w: f32,
    half_h: f32,
    rgb: [f32; 3],
) {
    let c = [rgb[0].clamp(0.0, 1.0), rgb[1].clamp(0.0, 1.0), rgb[2].clamp(0.0, 1.0), 1.0];
    let n = [0.0, 0.0, 0.0];
    let p0 = (center - right * half_w - up * half_h).to_array();
    let p1 = (center + right * half_w - up * half_h).to_array();
    let p2 = (center + right * half_w + up * half_h).to_array();
    let p3 = (center - right * half_w + up * half_h).to_array();
    let v = |pos: [f32; 3]| VoxelVertex { pos, normal: n, color: c };
    // Double-sided so sky discs/stars never backface-cull regardless of hemisphere view
    out.push(v(p0)); out.push(v(p1)); out.push(v(p2));
    out.push(v(p0)); out.push(v(p2)); out.push(v(p3));
    out.push(v(p0)); out.push(v(p2)); out.push(v(p1));
    out.push(v(p0)); out.push(v(p3)); out.push(v(p2));
}

/// Emissive convex octagonal celestial skybox disc (Sun / Moon / Halo) & lightweight quad stars at Night.
pub fn push_celestial_sky(out: &mut Vec<VoxelVertex>, cam_pos: Vec3, tod: TimeOfDay, time: f32) {
    let sd = tod.sun_dir();
    let dir = Vec3::new(sd[0], sd[1], sd[2]).normalize_or_zero();
    let up_ref = if dir.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let right = dir.cross(up_ref).normalize_or_zero();
    let u2 = right.cross(dir).normalize_or_zero();

    // True convex 8-vertex octagon fan (double-sided so visible from any angle)
    let push_octagon = |buf: &mut Vec<VoxelVertex>, pos: Vec3, radius: f32, col: [f32; 3]| {
        let c = [col[0].clamp(0.0, 1.0), col[1].clamp(0.0, 1.0), col[2].clamp(0.0, 1.0), 1.0];
        let n = [0.0, 0.0, 0.0];
        let center_v = VoxelVertex { pos: pos.to_array(), normal: n, color: c };
        let mut ring = [center_v; 8];
        for i in 0..8 {
            let a = i as f32 * (std::f32::consts::TAU / 8.0);
            let p = pos + (right * a.cos() + u2 * a.sin()) * radius;
            ring[i] = VoxelVertex { pos: p.to_array(), normal: n, color: c };
        }
        for i in 0..8 {
            let a = ring[i];
            let b = ring[(i + 1) % 8];
            buf.push(center_v); buf.push(a); buf.push(b);
            buf.push(center_v); buf.push(b); buf.push(a);
        }
    };

    match tod {
        TimeOfDay::Day => {
            push_octagon(out, cam_pos + dir * 282.0, 14.5, [1.0, 0.92, 0.66]);
            push_octagon(out, cam_pos + dir * 274.0, 10.5, [1.0, 0.96, 0.80]);
        }
        TimeOfDay::Sunset => {
            push_octagon(out, cam_pos + dir * 282.0, 21.0, [0.96, 0.42, 0.18]);
            push_octagon(out, cam_pos + dir * 274.0, 14.5, [1.0, 0.60, 0.26]);
        }
        TimeOfDay::Overcast => {
            push_octagon(out, cam_pos + dir * 278.0, 11.0, [0.78, 0.80, 0.84]);
        }
        TimeOfDay::Night => {
            push_octagon(out, cam_pos + dir * 274.0, 9.5, [0.88, 0.93, 1.0]);
            for i in 0..48u32 {
                let h1 = ((i.wrapping_mul(2654435761)) & 0xFFFF) as f32 / 65535.0;
                let h2 = ((i.wrapping_mul(2246822519)) & 0xFFFF) as f32 / 65535.0;
                let h3 = ((i.wrapping_mul(3266489917)) & 0xFFFF) as f32 / 65535.0;
                let az = h1 * std::f32::consts::TAU;
                let el = 0.16 + h2 * 1.15;
                let sdir = Vec3::new(az.cos() * el.cos(), el.sin(), az.sin() * el.cos());
                let sr = sdir.cross(Vec3::Y).normalize_or_zero();
                let su = sr.cross(sdir).normalize_or_zero();
                let twinkle = 0.78 + 0.22 * (time * 1.8 + h3 * 19.0).sin();
                let sz = 0.62 + h3 * 0.48;
                push_emissive_quad(
                    out,
                    cam_pos + sdir * 285.0,
                    sr, su, sz, sz,
                    [0.86 * twinkle, 0.90 * twinkle, 1.0 * twinkle],
                );
            }
        }
    }
}
