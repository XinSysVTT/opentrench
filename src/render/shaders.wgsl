// Cross-platform WGSL shaders for OpenTrench (DX12 / Vulkan / WebGL2).

struct Camera {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    fog_color: vec4<f32>,    // rgb + density
    time_sun: vec4<f32>,     // x = time (s), yzw = sun_dir
    ambient_tint: vec4<f32>, // rgb = scene light tint, w = night glow factor
    flash_light: vec4<f32>,  // xyz = dynamic explosion/muzzle pos, w = intensity
};

@group(0) @binding(0)
var<uniform> cam: Camera;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct VOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) normal: vec3<f32>,
};

@vertex
fn vs_world(in: VIn) -> VOut {
    var out: VOut;
    out.clip_pos = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    out.world_pos = in.pos;
    out.normal = in.normal;
    return out;
}

@fragment
fn fs_world(in: VOut) -> @location(0) vec4<f32> {
    var rgb = in.color.rgb;
    let dist = distance(in.world_pos, cam.cam_pos.xyz);

    // Subtle animated ripple shimmer on translucent river water plane
    if (in.color.a < 0.95) {
        let t = cam.time_sun.x;
        let w1 = sin(in.world_pos.x * 0.42 + t * 1.6 + in.world_pos.z * 0.14);
        let w2 = cos(in.world_pos.z * 0.31 - t * 1.25 + in.world_pos.x * 0.19);
        let shimmer = (w1 * w2) * 0.055;
        rgb = clamp(rgb + vec3<f32>(shimmer * 0.55, shimmer * 0.78, shimmer * 1.0), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // Per-fragment directional sunlight + Time-of-Day tint (tracers emit normal=0 so they glow at night!)
    let is_emissive = length(in.normal) < 0.25;
    if (is_emissive) {
        let glow = 1.0 + cam.ambient_tint.w * 0.35;
        rgb = clamp(rgb * glow, vec3<f32>(0.0), vec3<f32>(1.0));
    } else {
        let sun_dir = normalize(cam.time_sun.yzw);
        let ndl = max(dot(normalize(in.normal), sun_dir), 0.0);
        rgb = rgb * (0.92 + ndl * 0.14) * cam.ambient_tint.rgb;
        // Dynamic warm orange point light from nearby explosions & night muzzle flashes!
        if (cam.flash_light.w > 0.01) {
            let dp = in.world_pos - cam.flash_light.xyz;
            let d2 = dot(dp, dp);
            let fl = cam.flash_light.w / (1.0 + d2 * 0.025);
            rgb = clamp(rgb + vec3<f32>(1.0, 0.58, 0.22) * fl * 0.65, vec3<f32>(0.0), vec3<f32>(1.0));
        }
    }

    // Reduce fog only for distant celestial sky discs/stars (>220m) so tracers/flares stay naturally fogged
    let fog_mul = select(1.0, 0.14, is_emissive && dist > 220.0);
    let fog_f = clamp(1.0 - exp(-pow(dist * cam.fog_color.w, 1.40)), 0.0, 0.92) * fog_mul;
    let col = mix(rgb, cam.fog_color.rgb, fog_f);
    return vec4<f32>(col, in.color.a);
}

@vertex
fn vs_viewmodel(in: VIn) -> VOut {
    var out: VOut;
    out.clip_pos = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    out.world_pos = in.pos;
    out.normal = in.normal;
    return out;
}

@fragment
fn fs_viewmodel(in: VOut) -> @location(0) vec4<f32> {
    return in.color;
}

// ---------- 2D UI & Live Minimap Pipeline ----------
struct UiIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct UiOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@group(0) @binding(0)
var minimap_tex: texture_2d<f32>;
@group(0) @binding(1)
var minimap_samp: sampler;

@vertex
fn vs_ui(in: UiIn) -> UiOut {
    var out: UiOut;
    out.clip_pos = vec4<f32>(in.pos, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_ui_color(in: UiOut) -> @location(0) vec4<f32> {
    return in.color;
}

@fragment
fn fs_ui_tex(in: UiOut) -> @location(0) vec4<f32> {
    return textureSample(minimap_tex, minimap_samp, in.uv) * in.color;
}
