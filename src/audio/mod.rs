//! Pure-Rust multi-layer procedural PCM sound engine (50 distinct WWII voxel battlefield sounds).
//! Backends: WASAPI via rodio on Windows, WebAudio AudioContext on Browser WASM, no-op on Linux headless.

use std::cell::Cell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioEvent {
    // Weapons
    RifleShot,
    SmgShot,
    ShotgunShot,
    DistantShot,
    DryFire,
    ReloadStart,
    ReloadFinish,
    ToolSwitch,
    // Voxel Tools
    SpadeSwing,
    SpadeDigDirt,
    SpadeDigStone,
    SpadeMeleeHit,
    BlockPlace,
    BlockPick,
    // Explosives
    GrenadePin,
    GrenadeBounce,
    Explosion,
    // Movement
    FootstepGrass,
    FootstepStone,
    FootstepWater,
    Jump,
    Land,
    FallHurt,
    // Combat / Objectives / UI
    Hit,
    Headshot,
    KillConfirm,
    PlayerHurt,
    BulletWhiz,
    IntelAlert,
    IntelCap,
    SquadOrder,
    UiClick,
    ArtilleryWhistle,
    SatchelPlant,
    SatchelDetonate,
    KillStreak,
    SupplyPickup,
    SmokeHiss,
    SniperShot,
    WeatherAmbient,
    LmgShot,
    LowAmmoClick,
    AssistChime,
    BarricadeDeploy,
    VictoryFanfare,
    SectorCaptured,
    IntelReturn,
    LowHealthPulse,
    PingMark,
    StructureCollapse,
}

#[derive(Clone, Copy, Debug)]
pub struct SoundCmd {
    pub event: AudioEvent,
    pub gain: f32,
    pub pitch: f32,
}

impl SoundCmd {
    pub fn new(event: AudioEvent) -> Self {
        Self { event, gain: 1.0, pitch: 1.0 }
    }

    pub fn spatial(event: AudioEvent, gain: f32, pitch: f32) -> Self {
        Self { event, gain: gain.clamp(0.0, 1.5), pitch: pitch.clamp(0.5, 1.8) }
    }
}

#[cfg(windows)]
pub struct AudioEngine {
    _stream: Option<rodio::OutputStream>,
    handle: Option<rodio::OutputStreamHandle>,
    volume: Cell<f32>,
}

#[cfg(windows)]
impl AudioEngine {
    pub fn new() -> Self {
        match rodio::OutputStream::try_default() {
            Ok((stream, handle)) => Self {
                _stream: Some(stream),
                handle: Some(handle),
                volume: Cell::new(1.0),
            },
            Err(_) => Self { _stream: None, handle: None, volume: Cell::new(1.0) },
        }
    }

    pub fn unlock(&self) {}

    pub fn set_volume(&self, v: f32) {
        self.volume.set(v.clamp(0.0, 1.0));
    }

    pub fn volume(&self) -> f32 {
        self.volume.get()
    }

    pub fn play(&self, cmd: SoundCmd) {
        let eff = cmd.gain * self.volume.get();
        if eff < 0.015 {
            return;
        }
        let Some(ref handle) = self.handle else { return };
        let samples = synth(cmd.event, eff, cmd.pitch);
        if samples.is_empty() {
            return;
        }
        let buf = rodio::buffer::SamplesBuffer::new(1, 22050, samples);
        let _ = handle.play_raw(buf);
    }
}

#[cfg(target_arch = "wasm32")]
pub struct AudioEngine {
    ctx: std::cell::RefCell<Option<web_sys::AudioContext>>,
    volume: Cell<f32>,
}

#[cfg(target_arch = "wasm32")]
impl AudioEngine {
    pub fn new() -> Self {
        Self {
            ctx: std::cell::RefCell::new(None),
            volume: Cell::new(1.0),
        }
    }

    pub fn set_volume(&self, v: f32) {
        self.volume.set(v.clamp(0.0, 1.0));
    }

    pub fn volume(&self) -> f32 {
        self.volume.get()
    }

    pub fn unlock(&self) {
        let mut guard = self.ctx.borrow_mut();
        if guard.is_none() {
            if let Ok(ctx) = web_sys::AudioContext::new() {
                *guard = Some(ctx);
            }
        }
        if let Some(ref ctx) = *guard {
            if ctx.state() == web_sys::AudioContextState::Suspended {
                let _ = ctx.resume();
            }
        }
    }

    pub fn play(&self, cmd: SoundCmd) {
        let eff = cmd.gain * self.volume.get();
        if eff < 0.015 {
            return;
        }
        let guard = self.ctx.borrow();
        let Some(ref ctx) = *guard else { return };
        // Never queue audio while browser context is still suspended (prevents burst playback on unlock!)
        if ctx.state() != web_sys::AudioContextState::Running {
            return;
        }
        let samples = synth(cmd.event, eff, cmd.pitch);
        if samples.is_empty() {
            return;
        }
        let Ok(buf) = ctx.create_buffer(1, samples.len() as u32, 22050.0) else { return };
        if buf.copy_to_channel(&samples, 0).is_err() {
            return;
        }
        let Ok(src) = ctx.create_buffer_source() else { return };
        src.set_buffer(Some(&buf));
        let dest = ctx.destination();
        if src.connect_with_audio_node(&dest).is_err() {
            return;
        }
        let _ = src.start();
    }
}

#[cfg(not(any(windows, target_arch = "wasm32")))]
pub struct AudioEngine {
    volume: Cell<f32>,
}

#[cfg(not(any(windows, target_arch = "wasm32")))]
impl AudioEngine {
    pub fn new() -> Self {
        Self { volume: Cell::new(1.0) }
    }
    pub fn unlock(&self) {}
    pub fn set_volume(&self, v: f32) {
        self.volume.set(v.clamp(0.0, 1.0));
    }
    pub fn volume(&self) -> f32 {
        self.volume.get()
    }
    pub fn play(&self, _cmd: SoundCmd) {}
}

#[cfg(any(windows, target_arch = "wasm32"))]
#[inline]
fn next_noise(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed >> 16) as f32 / 32768.0) - 1.0
}

#[cfg(any(windows, target_arch = "wasm32"))]
fn push_tone(buf: &mut [f32], sr: f32, start_s: f32, dur_s: f32, f0: f32, f1: f32, gain: f32, decay: f32) {
    let i0 = (start_s * sr) as usize;
    let len = (dur_s * sr) as usize;
    let eff_len = len.min(buf.len().saturating_sub(i0));
    let rel = ((sr * 0.004) as usize).min(eff_len / 2);
    let mut phase = 0.0f32;
    for k in 0..eff_len {
        let i = i0 + k;
        let t = k as f32 / sr;
        let frac = (k as f32 / len.max(1) as f32).clamp(0.0, 1.0);
        let freq = f0 + (f1 - f0) * frac;
        phase += std::f32::consts::TAU * freq / sr;
        let tail = if rel > 0 && k + rel >= eff_len {
            ((eff_len - 1 - k) as f32 / rel as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let env = (-t * decay).exp() * (1.0 - (-t * 260.0).exp()) * tail;
        buf[i] += phase.sin() * env * gain;
    }
}

#[cfg(any(windows, target_arch = "wasm32"))]
fn push_noise(
    buf: &mut [f32],
    sr: f32,
    start_s: f32,
    dur_s: f32,
    gain: f32,
    decay: f32,
    lp_alpha: f32,
    hp: bool,
    seed: &mut u32,
) {
    let i0 = (start_s * sr) as usize;
    let len = (dur_s * sr) as usize;
    let eff_len = len.min(buf.len().saturating_sub(i0));
    let rel = ((sr * 0.004) as usize).min(eff_len / 2);
    let mut lp = 0.0f32;
    for k in 0..eff_len {
        let i = i0 + k;
        let t = k as f32 / sr;
        let raw = next_noise(seed);
        lp += (raw - lp) * lp_alpha;
        let n = if hp { raw - lp } else { lp };
        let tail = if rel > 0 && k + rel >= eff_len {
            ((eff_len - 1 - k) as f32 / rel as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let env = (-t * decay).exp() * (1.0 - (-t * 420.0).exp()) * tail;
        buf[i] += n * env * gain;
    }
}

#[cfg(any(windows, target_arch = "wasm32"))]
fn synth(ev: AudioEvent, gain_mul: f32, pitch_mul: f32) -> Vec<f32> {
    let sr = 22050.0f32;
    let p = pitch_mul.clamp(0.6, 1.6);
    let dur = match ev {
        AudioEvent::RifleShot => 0.34,
        AudioEvent::SmgShot => 0.14,
        AudioEvent::ShotgunShot => 0.56,
        AudioEvent::DistantShot => 0.26,
        AudioEvent::DryFire => 0.06,
        AudioEvent::ReloadStart => 0.22,
        AudioEvent::ReloadFinish => 0.24,
        AudioEvent::ToolSwitch => 0.09,
        AudioEvent::SpadeSwing => 0.16,
        AudioEvent::SpadeDigDirt => 0.18,
        AudioEvent::SpadeDigStone => 0.16,
        AudioEvent::SpadeMeleeHit => 0.18,
        AudioEvent::BlockPlace => 0.11,
        AudioEvent::BlockPick => 0.09,
        AudioEvent::GrenadePin => 0.18,
        AudioEvent::GrenadeBounce => 0.12,
        AudioEvent::Explosion => 1.05,
        AudioEvent::FootstepGrass => 0.09,
        AudioEvent::FootstepStone => 0.08,
        AudioEvent::FootstepWater => 0.16,
        AudioEvent::Jump => 0.12,
        AudioEvent::Land => 0.16,
        AudioEvent::FallHurt => 0.26,
        AudioEvent::Hit => 0.06,
        AudioEvent::Headshot => 0.22,
        AudioEvent::KillConfirm => 0.28,
        AudioEvent::PlayerHurt => 0.22,
        AudioEvent::BulletWhiz => 0.16,
        AudioEvent::IntelAlert => 0.55,
        AudioEvent::IntelCap => 0.72,
        AudioEvent::SquadOrder => 0.20,
        AudioEvent::UiClick => 0.06,
        AudioEvent::ArtilleryWhistle => 0.95,
        AudioEvent::SatchelPlant => 0.20,
        AudioEvent::SatchelDetonate => 0.12,
        AudioEvent::KillStreak => 0.48,
        AudioEvent::SupplyPickup => 0.28,
        AudioEvent::SmokeHiss => 0.95,
        AudioEvent::SniperShot => 0.62,
        AudioEvent::WeatherAmbient => 1.60,
        AudioEvent::LmgShot => 0.24,
        AudioEvent::LowAmmoClick => 0.08,
        AudioEvent::AssistChime => 0.26,
        AudioEvent::BarricadeDeploy => 0.34,
        AudioEvent::VictoryFanfare => 0.85,
        AudioEvent::SectorCaptured => 0.36,
        AudioEvent::IntelReturn => 0.30,
        AudioEvent::LowHealthPulse => 0.28,
        AudioEvent::PingMark => 0.22,
        AudioEvent::StructureCollapse => 0.78,
    };

    let n = (sr * dur) as usize;
    let mut out = vec![0.0f32; n];
    let mut seed = (ev as u32).wrapping_mul(747796405).wrapping_add(2891336453);

    match ev {
        AudioEvent::RifleShot => {
            // Punchy WWII bolt/semi-auto crack + low boom + delayed mechanical bolt clack
            push_tone(&mut out, sr, 0.0, 0.16, 175.0 * p, 52.0 * p, 0.48, 18.0);
            push_noise(&mut out, sr, 0.0, 0.24, 0.52, 13.0, 0.65, false, &mut seed);
            push_noise(&mut out, sr, 0.0, 0.06, 0.34, 48.0, 0.28, true, &mut seed);
            push_noise(&mut out, sr, 0.14, 0.04, 0.16, 60.0, 0.45, true, &mut seed);
        }
        AudioEvent::SmgShot => {
            // Snappy rapid-fire submachine gun pop
            push_tone(&mut out, sr, 0.0, 0.08, 220.0 * p, 78.0 * p, 0.32, 28.0);
            push_noise(&mut out, sr, 0.0, 0.11, 0.34, 24.0, 0.55, false, &mut seed);
            push_noise(&mut out, sr, 0.0, 0.04, 0.18, 65.0, 0.35, true, &mut seed);
        }
        AudioEvent::ShotgunShot => {
            // Heavy chest-thumping boom + delayed pump-action rack clack-clack!
            push_tone(&mut out, sr, 0.0, 0.26, 118.0 * p, 34.0 * p, 0.58, 10.5);
            push_noise(&mut out, sr, 0.0, 0.36, 0.60, 8.2, 0.38, false, &mut seed);
            push_noise(&mut out, sr, 0.0, 0.07, 0.28, 38.0, 0.25, true, &mut seed);
            push_noise(&mut out, sr, 0.30, 0.07, 0.18, 42.0, 0.40, true, &mut seed);
            push_noise(&mut out, sr, 0.40, 0.07, 0.20, 44.0, 0.48, true, &mut seed);
        }
        AudioEvent::DistantShot => {
            // Low-pass muffled battlefield gunshot pop
            push_tone(&mut out, sr, 0.0, 0.12, 130.0 * p, 58.0 * p, 0.22, 16.0);
            push_noise(&mut out, sr, 0.0, 0.22, 0.28, 11.0, 0.16, false, &mut seed);
        }
        AudioEvent::DryFire => {
            push_noise(&mut out, sr, 0.0, 0.03, 0.24, 90.0, 0.55, true, &mut seed);
            push_tone(&mut out, sr, 0.0, 0.03, 980.0 * p, 540.0 * p, 0.14, 95.0);
        }
        AudioEvent::ReloadStart => {
            // Magazine release click + slide out
            push_noise(&mut out, sr, 0.0, 0.05, 0.20, 62.0, 0.48, true, &mut seed);
            push_tone(&mut out, sr, 0.0, 0.05, 620.0 * p, 410.0 * p, 0.14, 52.0);
            push_noise(&mut out, sr, 0.10, 0.07, 0.16, 40.0, 0.35, false, &mut seed);
        }
        AudioEvent::ReloadFinish => {
            // Mag lock + crisp bolt forward rack
            push_tone(&mut out, sr, 0.0, 0.05, 420.0 * p, 720.0 * p, 0.18, 48.0);
            push_noise(&mut out, sr, 0.09, 0.08, 0.24, 34.0, 0.52, true, &mut seed);
            push_tone(&mut out, sr, 0.11, 0.06, 860.0 * p, 1280.0 * p, 0.16, 46.0);
        }
        AudioEvent::ToolSwitch => {
            push_noise(&mut out, sr, 0.0, 0.06, 0.14, 48.0, 0.40, true, &mut seed);
            push_tone(&mut out, sr, 0.0, 0.05, 480.0 * p, 340.0 * p, 0.10, 56.0);
        }
        AudioEvent::SpadeSwing => {
            push_noise(&mut out, sr, 0.0, 0.14, 0.18, 16.0, 0.22, false, &mut seed);
        }
        AudioEvent::SpadeDigDirt => {
            push_tone(&mut out, sr, 0.0, 0.11, 130.0 * p, 58.0 * p, 0.32, 24.0);
            push_noise(&mut out, sr, 0.0, 0.15, 0.34, 18.0, 0.24, false, &mut seed);
        }
        AudioEvent::SpadeDigStone => {
            push_tone(&mut out, sr, 0.0, 0.09, 440.0 * p, 190.0 * p, 0.26, 30.0);
            push_noise(&mut out, sr, 0.0, 0.12, 0.30, 26.0, 0.52, true, &mut seed);
        }
        AudioEvent::SpadeMeleeHit => {
            push_tone(&mut out, sr, 0.0, 0.12, 160.0 * p, 48.0 * p, 0.42, 20.0);
            push_noise(&mut out, sr, 0.0, 0.10, 0.28, 32.0, 0.32, false, &mut seed);
        }
        AudioEvent::BlockPlace => {
            push_tone(&mut out, sr, 0.0, 0.07, 240.0 * p, 120.0 * p, 0.28, 34.0);
            push_noise(&mut out, sr, 0.0, 0.07, 0.18, 42.0, 0.26, false, &mut seed);
        }
        AudioEvent::BlockPick => {
            push_tone(&mut out, sr, 0.0, 0.06, 560.0 * p, 840.0 * p, 0.18, 40.0);
        }
        AudioEvent::GrenadePin => {
            push_tone(&mut out, sr, 0.0, 0.04, 1900.0 * p, 2400.0 * p, 0.20, 62.0);
            push_noise(&mut out, sr, 0.06, 0.08, 0.18, 36.0, 0.60, true, &mut seed);
        }
        AudioEvent::GrenadeBounce => {
            push_tone(&mut out, sr, 0.0, 0.07, 520.0 * p, 280.0 * p, 0.22, 34.0);
            push_noise(&mut out, sr, 0.0, 0.06, 0.14, 48.0, 0.48, true, &mut seed);
        }
        AudioEvent::Explosion => {
            // Massive sub-bass impact + rolling debris rumble + sharp shockwave crack
            push_tone(&mut out, sr, 0.0, 0.72, 92.0 * p, 24.0 * p, 0.65, 3.6);
            push_noise(&mut out, sr, 0.0, 0.98, 0.72, 2.9, 0.22, false, &mut seed);
            push_noise(&mut out, sr, 0.0, 0.12, 0.46, 18.0, 0.45, true, &mut seed);
            push_noise(&mut out, sr, 0.22, 0.55, 0.22, 4.5, 0.35, false, &mut seed);
        }
        AudioEvent::FootstepGrass => {
            push_noise(&mut out, sr, 0.0, 0.07, 0.14, 34.0, 0.22, false, &mut seed);
            push_tone(&mut out, sr, 0.0, 0.05, 95.0 * p, 58.0 * p, 0.08, 42.0);
        }
        AudioEvent::FootstepStone => {
            push_tone(&mut out, sr, 0.0, 0.05, 220.0 * p, 110.0 * p, 0.14, 48.0);
            push_noise(&mut out, sr, 0.0, 0.05, 0.14, 52.0, 0.45, true, &mut seed);
        }
        AudioEvent::FootstepWater => {
            push_noise(&mut out, sr, 0.0, 0.14, 0.22, 16.0, 0.34, false, &mut seed);
            push_noise(&mut out, sr, 0.02, 0.11, 0.12, 22.0, 0.48, true, &mut seed);
        }
        AudioEvent::Jump => {
            push_tone(&mut out, sr, 0.0, 0.09, 140.0 * p, 240.0 * p, 0.12, 26.0);
            push_noise(&mut out, sr, 0.0, 0.08, 0.10, 32.0, 0.24, false, &mut seed);
        }
        AudioEvent::Land => {
            push_tone(&mut out, sr, 0.0, 0.12, 118.0 * p, 44.0 * p, 0.28, 22.0);
            push_noise(&mut out, sr, 0.0, 0.11, 0.22, 26.0, 0.22, false, &mut seed);
        }
        AudioEvent::FallHurt => {
            push_tone(&mut out, sr, 0.0, 0.18, 120.0 * p, 38.0 * p, 0.40, 14.0);
            push_noise(&mut out, sr, 0.0, 0.18, 0.30, 16.0, 0.30, false, &mut seed);
        }
        AudioEvent::Hit => {
            push_tone(&mut out, sr, 0.0, 0.05, 1380.0 * p, 980.0 * p, 0.24, 52.0);
        }
        AudioEvent::Headshot => {
            // Classic satisfying metallic helmet "DING!"
            push_tone(&mut out, sr, 0.0, 0.20, 2140.0 * p, 2080.0 * p, 0.30, 14.0);
            push_tone(&mut out, sr, 0.0, 0.14, 3210.0 * p, 3160.0 * p, 0.14, 20.0);
        }
        AudioEvent::KillConfirm => {
            push_tone(&mut out, sr, 0.0, 0.10, 587.3 * p, 587.3 * p, 0.18, 22.0);
            push_tone(&mut out, sr, 0.08, 0.18, 880.0 * p, 880.0 * p, 0.22, 14.0);
        }
        AudioEvent::PlayerHurt => {
            push_tone(&mut out, sr, 0.0, 0.16, 110.0 * p, 46.0 * p, 0.36, 16.0);
            push_noise(&mut out, sr, 0.0, 0.14, 0.24, 20.0, 0.20, false, &mut seed);
        }
        AudioEvent::BulletWhiz => {
            // Fast Doppler zip past ear
            push_tone(&mut out, sr, 0.0, 0.12, 1900.0 * p, 420.0 * p, 0.12, 18.0);
            push_noise(&mut out, sr, 0.0, 0.13, 0.18, 20.0, 0.50, true, &mut seed);
        }
        AudioEvent::IntelAlert => {
            // Two-tone urgent radio klaxon
            push_tone(&mut out, sr, 0.0, 0.16, 440.0, 440.0, 0.24, 6.0);
            push_tone(&mut out, sr, 0.18, 0.16, 330.0, 330.0, 0.24, 6.0);
            push_tone(&mut out, sr, 0.36, 0.16, 440.0, 440.0, 0.20, 8.0);
        }
        AudioEvent::IntelCap => {
            // Triumphant 3-note brass fanfare
            push_tone(&mut out, sr, 0.0, 0.20, 392.0, 392.0, 0.24, 6.0);
            push_tone(&mut out, sr, 0.16, 0.20, 523.25, 523.25, 0.24, 5.5);
            push_tone(&mut out, sr, 0.32, 0.38, 659.25, 659.25, 0.28, 4.0);
        }
        AudioEvent::SquadOrder => {
            // Crisp military radio chirp
            push_noise(&mut out, sr, 0.0, 0.03, 0.12, 70.0, 0.60, true, &mut seed);
            push_tone(&mut out, sr, 0.02, 0.06, 1100.0, 1420.0, 0.16, 38.0);
            push_tone(&mut out, sr, 0.09, 0.06, 1420.0, 1100.0, 0.14, 38.0);
        }
        AudioEvent::UiClick => {
            push_tone(&mut out, sr, 0.0, 0.04, 720.0 * p, 960.0 * p, 0.16, 60.0);
        }
        AudioEvent::ArtilleryWhistle => {
            // Descending incoming mortar shell whistle + rushing air noise with smooth tail fade-out
            push_tone(&mut out, sr, 0.0, 0.92, 1280.0 * p, 320.0 * p, 0.26, 0.65);
            push_noise(&mut out, sr, 0.0, 0.92, 0.18, 0.85, 0.28, false, &mut seed);
            let fade_n = (sr * 0.16) as usize;
            let len = out.len();
            if len > fade_n {
                for k in 0..fade_n {
                    let g = 1.0 - (k as f32 / fade_n as f32);
                    out[len - fade_n + k] *= g;
                }
            }
        }
        AudioEvent::SatchelPlant => {
            // Crisp two-tone electronic arming beep
            push_tone(&mut out, sr, 0.0, 0.07, 1320.0 * p, 1320.0 * p, 0.26, 12.0);
            push_tone(&mut out, sr, 0.10, 0.08, 1760.0 * p, 1760.0 * p, 0.28, 12.0);
        }
        AudioEvent::SatchelDetonate => {
            // Sharp metallic clacker switch snap
            push_noise(&mut out, sr, 0.0, 0.04, 0.34, 72.0, 0.52, true, &mut seed);
            push_tone(&mut out, sr, 0.01, 0.07, 920.0 * p, 540.0 * p, 0.28, 38.0);
        }
        AudioEvent::KillStreak => {
            // Bright 3-note rising brass/chime fanfare
            push_tone(&mut out, sr, 0.0, 0.18, 523.25, 523.25, 0.24, 6.5);
            push_tone(&mut out, sr, 0.12, 0.18, 659.25, 659.25, 0.24, 6.0);
            push_tone(&mut out, sr, 0.24, 0.24, 783.99, 783.99, 0.28, 5.0);
        }
        AudioEvent::SupplyPickup => {
            // Warm two-note medkit & ammo resupply chime with smooth tail fade-out
            push_noise(&mut out, sr, 0.0, 0.04, 0.14, 58.0, 0.42, true, &mut seed);
            push_tone(&mut out, sr, 0.0, 0.12, 440.0 * p, 440.0 * p, 0.22, 10.0);
            push_tone(&mut out, sr, 0.10, 0.18, 659.25 * p, 659.25 * p, 0.24, 8.0);
            let fade_n = (sr * 0.06) as usize;
            let len = out.len();
            if len > fade_n {
                for k in 0..fade_n {
                    out[len - fade_n + k] *= 1.0 - (k as f32 / fade_n as f32);
                }
            }
        }
        AudioEvent::SmokeHiss => {
            // Pressurized gas release with subtle canister pop and smooth 0.18s tail fade
            push_tone(&mut out, sr, 0.0, 0.05, 320.0 * p, 120.0 * p, 0.22, 45.0);
            push_noise(&mut out, sr, 0.0, 0.95, 0.26, 0.85, 0.34, true, &mut seed);
            push_noise(&mut out, sr, 0.02, 0.93, 0.12, 0.70, 0.18, false, &mut seed);
            let fade_n = (sr * 0.18) as usize;
            let len = out.len();
            if len > fade_n {
                for k in 0..fade_n {
                    out[len - fade_n + k] *= 1.0 - (k as f32 / fade_n as f32);
                }
            }
        }
        AudioEvent::SniperShot => {
            // Deep high-caliber bolt-action rifle crack + boom + crisp bolt cycle clicks at 0.38s & 0.50s
            push_tone(&mut out, sr, 0.0, 0.26, 145.0 * p, 36.0 * p, 0.62, 11.0);
            push_noise(&mut out, sr, 0.0, 0.34, 0.68, 9.5, 0.70, false, &mut seed);
            push_noise(&mut out, sr, 0.0, 0.07, 0.44, 42.0, 0.32, true, &mut seed);
            // Bolt unlock/pull click
            push_noise(&mut out, sr, 0.38, 0.05, 0.26, 52.0, 0.58, true, &mut seed);
            push_tone(&mut out, sr, 0.38, 0.04, 1080.0 * p, 720.0 * p, 0.16, 48.0);
            // Bolt push/lock clack
            push_noise(&mut out, sr, 0.50, 0.05, 0.28, 48.0, 0.52, true, &mut seed);
            push_tone(&mut out, sr, 0.50, 0.05, 860.0 * p, 1240.0 * p, 0.18, 44.0);
            let fade_n = (sr * 0.08) as usize;
            let len = out.len();
            if len > fade_n {
                for k in 0..fade_n {
                    out[len - fade_n + k] *= 1.0 - (k as f32 / fade_n as f32);
                }
            }
        }
        AudioEvent::WeatherAmbient => {
            // Soft continuous wind/rain bed with matched 0.25s sine crossfade envelope
            push_noise(&mut out, sr, 0.0, 1.60, 0.24, 0.05, 0.24 * p.clamp(0.7, 1.3), false, &mut seed);
            push_noise(&mut out, sr, 0.0, 1.60, 0.10, 0.05, 0.55 * p.clamp(0.7, 1.3), true, &mut seed);
            let len = out.len();
            let fi = ((sr * 0.25) as usize).min(len);
            let fo = ((sr * 0.25) as usize).min(len);
            for k in 0..fi {
                let t = k as f32 / fi.max(1) as f32;
                out[k] *= (t * std::f32::consts::FRAC_PI_2).sin();
            }
            for k in 0..fo {
                let t = k as f32 / fo.max(1) as f32;
                out[len - fo + k] *= ((1.0 - t) * std::f32::consts::FRAC_PI_2).sin();
            }
        }
        AudioEvent::LmgShot => {
            // Deep mechanical light machine gun chug + crisp bolt-carrier clack
            push_tone(&mut out, sr, 0.0, 0.14, 145.0 * p, 44.0 * p, 0.44, 15.0);
            push_noise(&mut out, sr, 0.0, 0.18, 0.46, 14.0, 0.48, false, &mut seed);
            push_noise(&mut out, sr, 0.0, 0.05, 0.24, 52.0, 0.30, true, &mut seed);
            push_noise(&mut out, sr, 0.06, 0.04, 0.20, 62.0, 0.46, true, &mut seed);
        }
        AudioEvent::LowAmmoClick => {
            // Crisp metallic magazine-follower ping / empty-clip warning click
            push_tone(&mut out, sr, 0.0, 0.075, 1680.0 * p, 1320.0 * p, 0.24, 32.0);
            push_noise(&mut out, sr, 0.0, 0.025, 0.28, 72.0, 0.62, true, &mut seed);
        }
        AudioEvent::AssistChime => {
            // Crisp ascending two-note reward chime (D5 -> A5) distinct from bullet hit ticks
            push_tone(&mut out, sr, 0.0, 0.11, 587.33 * p, 587.33 * p, 0.22, 14.0);
            push_tone(&mut out, sr, 0.07, 0.18, 880.0 * p, 880.0 * p, 0.26, 11.0);
            push_tone(&mut out, sr, 0.07, 0.14, 1760.0 * p, 1760.0 * p, 0.08, 18.0);
            let fade_n = (sr * 0.05) as usize;
            let len = out.len();
            if len > fade_n {
                for k in 0..fade_n {
                    out[len - fade_n + k] *= 1.0 - (k as f32 / fade_n as f32);
                }
            }
        }
        AudioEvent::BarricadeDeploy => {
            // Heavy sandbag canvas thump followed by two crisp stacked stake/sandbag impacts
            push_tone(&mut out, sr, 0.0, 0.11, 110.0 * p, 52.0 * p, 0.34, 18.0);
            push_noise(&mut out, sr, 0.0, 0.09, 0.28, 22.0, 0.30, false, &mut seed);
            push_tone(&mut out, sr, 0.11, 0.09, 132.0 * p, 64.0 * p, 0.26, 22.0);
            push_noise(&mut out, sr, 0.11, 0.06, 0.22, 34.0, 0.36, true, &mut seed);
            push_tone(&mut out, sr, 0.21, 0.13, 148.0 * p, 72.0 * p, 0.28, 16.0);
            push_noise(&mut out, sr, 0.21, 0.10, 0.24, 24.0, 0.34, false, &mut seed);
            let fade_n = (sr * 0.05) as usize;
            let len = out.len();
            if len > fade_n {
                for k in 0..fade_n {
                    out[len - fade_n + k] *= 1.0 - (k as f32 / fade_n as f32);
                }
            }
        }
        AudioEvent::VictoryFanfare => {
            // Triumphant rising brass/chime victory fanfare: C5 -> E5 -> G5 -> sustained C6 chord
            push_tone(&mut out, sr, 0.00, 0.16, 523.25 * p, 523.25 * p, 0.26, 9.0);
            push_tone(&mut out, sr, 0.00, 0.14, 1046.50 * p, 1046.50 * p, 0.08, 12.0);
            push_noise(&mut out, sr, 0.00, 0.06, 0.12, 42.0, 0.45, true, &mut seed);
            push_tone(&mut out, sr, 0.13, 0.16, 659.25 * p, 659.25 * p, 0.28, 9.0);
            push_tone(&mut out, sr, 0.26, 0.18, 783.99 * p, 783.99 * p, 0.30, 8.5);
            push_tone(&mut out, sr, 0.40, 0.45, 1046.50 * p, 1046.50 * p, 0.32, 4.5);
            push_tone(&mut out, sr, 0.40, 0.45, 523.25 * p, 523.25 * p, 0.18, 5.0);
            push_tone(&mut out, sr, 0.40, 0.42, 783.99 * p, 783.99 * p, 0.14, 5.5);
            let fade_n = (sr * 0.06) as usize;
            let len = out.len();
            if len > fade_n {
                for k in 0..fade_n {
                    out[len - fade_n + k] *= 1.0 - (k as f32 / fade_n as f32);
                }
            }
        }
        AudioEvent::SectorCaptured => {
            // Crisp two-note field-radio telegraph & brass confirmation chime (G5 -> C6)
            push_noise(&mut out, sr, 0.00, 0.04, 0.16, 65.0, 0.55, true, &mut seed);
            push_tone(&mut out, sr, 0.02, 0.12, 783.99 * p, 783.99 * p, 0.24, 13.0);
            push_tone(&mut out, sr, 0.12, 0.24, 1046.50 * p, 1046.50 * p, 0.28, 8.5);
            push_tone(&mut out, sr, 0.12, 0.20, 2093.00 * p, 2093.00 * p, 0.09, 14.0);
            let fade_n = (sr * 0.05) as usize;
            let len = out.len();
            if len > fade_n {
                for k in 0..fade_n {
                    out[len - fade_n + k] *= 1.0 - (k as f32 / fade_n as f32);
                }
            }
        }
        AudioEvent::IntelReturn => {
            // Bright ascending safety triad chime: E5 -> G5 -> B5 with octave shimmer
            push_tone(&mut out, sr, 0.00, 0.11, 659.25 * p, 659.25 * p, 0.22, 13.0);
            push_tone(&mut out, sr, 0.07, 0.12, 783.99 * p, 783.99 * p, 0.24, 12.0);
            push_tone(&mut out, sr, 0.14, 0.16, 987.77 * p, 987.77 * p, 0.26, 9.5);
            push_tone(&mut out, sr, 0.14, 0.14, 1975.53 * p, 1975.53 * p, 0.08, 15.0);
            let fade_n = (sr * 0.045) as usize;
            let len = out.len();
            if len > fade_n {
                for k in 0..fade_n {
                    out[len - fade_n + k] *= 1.0 - (k as f32 / fade_n as f32);
                }
            }
        }
        AudioEvent::LowHealthPulse => {
            // Warm critical-HP sub-bass double-thump ("lub-dub") heartbeat
            push_tone(&mut out, sr, 0.00, 0.11, 62.0 * p, 42.0 * p, 0.44, 15.0);
            push_tone(&mut out, sr, 0.12, 0.16, 72.0 * p, 48.0 * p, 0.34, 14.0);
            let fade_n = (sr * 0.045) as usize;
            let len = out.len();
            if len > fade_n {
                for k in 0..fade_n {
                    out[len - fade_n + k] *= 1.0 - (k as f32 / fade_n as f32);
                }
            }
        }
        AudioEvent::PingMark => {
            // Crisp two-pip tactical radar/radio lock chirp for [Z] squad pings & enemy spots
            push_noise(&mut out, sr, 0.00, 0.025, 0.14, 70.0, 0.58, true, &mut seed);
            push_tone(&mut out, sr, 0.00, 0.09, 1046.50 * p, 1174.66 * p, 0.22, 16.0);
            push_tone(&mut out, sr, 0.09, 0.11, 1318.51 * p, 1567.98 * p, 0.24, 13.0);
            let fade_n = (sr * 0.04) as usize;
            let len = out.len();
            if len > fade_n {
                for k in 0..fade_n {
                    out[len - fade_n + k] *= 1.0 - (k as f32 / fade_n as f32);
                }
            }
        }
        AudioEvent::StructureCollapse => {
            // 50th Sound Milestone: Structural collapse — sub-bass thud, fracture crack, rubble avalanche & tumbling masonry
            push_tone(&mut out, sr, 0.00, 0.34, 86.0 * p, 34.0 * p, 0.42, 5.5);
            push_noise(&mut out, sr, 0.02, 0.12, 0.28, 24.0, 0.52, true, &mut seed);
            push_noise(&mut out, sr, 0.06, 0.72, 0.38, 3.6, 0.14, false, &mut seed);
            push_tone(&mut out, sr, 0.18, 0.14, 115.0 * p, 52.0 * p, 0.22, 13.0);
            push_tone(&mut out, sr, 0.34, 0.15, 96.0 * p, 44.0 * p, 0.19, 12.0);
            push_tone(&mut out, sr, 0.50, 0.16, 82.0 * p, 38.0 * p, 0.16, 11.0);
            let fade_n = (sr * 0.06) as usize;
            let len = out.len();
            if len > fade_n {
                for k in 0..fade_n {
                    out[len - fade_n + k] *= 1.0 - (k as f32 / fade_n as f32);
                }
            }
        }
    }

    for s in &mut out {
        *s = (*s * gain_mul).clamp(-0.98, 0.98);
    }
    out
}
