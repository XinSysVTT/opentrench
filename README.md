# OpenTrench

A custom **Rust + wgpu** destructible **`512×512×64` voxel WWII FPS** inspired by classic **Ace of Spades 0.75 / BuildandShoot** — playable directly **in your browser via WebAssembly + WebGL2 + WebAudio**, or natively on desktop.

> ### 🎮 [Play OpenTrench in Your Browser →](https://xinsysvtt.github.io/opentrench/)
> Runs standalone on **GitHub Pages** (`https://xinsysvtt.github.io/opentrench/`) — no downloads, servers, or accounts required. *A desktop browser with WebGL2 and keyboard/mouse is recommended.*

![OpenTrench — Wakistan Ridge](docs/screenshots/01_wakistan_ridge.png)

## Screenshots

| Main Menu & Loadout Hub | BFS Bridge Collapse |
| :---: | :---: |
| ![Main Menu](docs/screenshots/00_main_menu.png) | ![Bridge Collapse](docs/screenshots/04_bridge_collapse.png) |

| Midtown Manhattan (with Playable Subway) | London Tower Bridge |
| :---: | :---: |
| ![Midtown Manhattan](docs/screenshots/09_midtown_manhattan.png) | ![London Tower](docs/screenshots/15_london_tower.png) |

| Full A1–H8 Tactical Grid Map (`M`) |
| :---: |
| ![Tactical Map](docs/screenshots/06_tactical_map.png) |

## Key Features

### Voxel Engine & Structural Destruction
- **Authentic `512×512×64` `.vxl` Engine** — Voxlap-compatible coordinate layout with lossless RLE `.vxl` import/export (`src/vxl/vxl_io.rs`) and `SAVE VXL` / `LOAD VXL` right from the Pause menu.
- **6-Neighbor BFS Structural Collapse** — destroy bridge piers, wharf pilings, or tower foundations and watch unsupported spans crash into falling voxel debris.
- **Face-Culled Chunk Mesher** — per-vertex Ambient Occlusion (AO), baked directional sun shadows, dynamic fog/time-of-day, and weather presets (`Clear`, `Rain`, `Fog`, `Overcast`).

### Classic AoS 0.75 Arsenal & Gadgets
- **5 Weapon Classes**:
  - **Semi-Auto Rifle** — 10-round mag, crisp 1-hit headshot, balanced mid-to-long range.
  - **SMG** — 30-round full-auto, fast CQC mobility and breach pushes.
  - **Shotgun** — 6-round pump, 8 pellets, devastating close-range & rapid wall breaching.
  - **Bolt-Action Sniper** — 5-round mag, 24° optical scope, 135 dmg headshot.
  - **Light Machine Gun (LMG)** — 40-round mag, heavy suppression, crouch bipod halves recoil and tightens spread.
- **Trench Warfare Tools**:
  - `1` **Spade** — `LMB` dig 1 block (with block refund & melee blocked by solid walls) · `RMB` dig centered **3-high trench/tunnel**.
  - `2` **Block** — `LMB` place colored voxel · `RMB` drag to build 3D Bresenham block lines (with live `LINE: N BLK` cost readout) · `F` eyedropper · `Q`/`E` 16-color military palette.
  - `4` **Grenades** — cookable **Frag** (3.0s fuse, cover-aware splash, craters & structural collapse) · `RMB` **Smoke Screen** (blocks AI line of sight and breaks spot lock).
  - `5` / `G` **Satchel Charge TNT** — remote-detonated demolition charge for bunkers & bridges.
  - `6` **Artillery Radio** — calls a 3-shell barrage onto the targeted point.
  - `H` **Supply & Medkit Crate** — heals & rearms nearby allies.
  - `B` **Quick Barricade** — deploys a 5-wide sandbag cover wall ahead of you.

### Smart Adjustable AI Squads (`0–63` Bots)
Customize **bot count**, **skill** (`Recruit` / `Veteran` / `Elite`), **building intensity** (`Off` / `Normal` / `Heavy`), and **live AI feature toggles** from both the Main and Pause menus:
- **`TRENCH:ON/OFF`** — both Blue and Green squads dig real 5/3-block fighting trenches with parapets & firing slits, 4-block forward approach saps, duck-and-peek combat, and bridge breaching/rebuilding.
- **`FAIR:ON/OFF`** — humanized non-aimbot vision (~197° horizontal FOV with genuine rear blind spots), moving-footstep hearing (`<10.5m`), peripheral reaction delay, sight-in/suppression bloom, and recoil heat.
- **`NADE:ON/OFF`** — cover-aware frag arcs, mortar-lob trench-flushing throws, smoke screens, and artillery calls.
- **`FLANK:ON/OFF`** — multi-route flanking, buddy rallies, and crouch-peeks.
- **Objective-First AI** across **3 Game Modes** (`CTF / Intel`, `Frontline Sectors`, `King of the Hill`): flag grabs & carrier escort, dropped-intel recovery, decaying-sector defense, objective urgency gating, capture-ring push & hold, and scoreboard `caps` credit.
- **Squad Command** — `V` cycles squad orders (`Assault` / `Defend` / `Follow` / `Flank`); `Z` places tactical terrain pings or live enemy spot markers.

### Authentic HUD & Procedural Audio
- **Ace of Spades 0.75 Classic HUD** — frameless bold bottom-center HP with medical cross, pale-yellow ammo & block counters with bullet pips, 16-color palette grid, top-right zoomed minimap with live grid coordinates (`A1–H8`), top-left killfeed, bottom-left radio chat, and minimalist compass strip with tactical bearing markers.
- **50 Procedural Synthesized Sounds** — WebAudio in the browser and `rodio` natively (gunshots, distant cracks, reloads, footsteps, trench digging, block placement, explosions, artillery whistles, radio chirps, low-HP heartbeat, and fanfare).

## 10 Curated Battlefields

Every map spans **368–400m × 352–384m** across the full **`512×512×64`** destructible voxel grid with tight corners, multi-elevation tiers, and balanced objectives:

| # | Map | Design Inspiration & Highlights |
| :-: | :--- | :--- |
| 01 | **Wakistan Ridge** | Diagonal highland ridge, gorge stone arch bridge, radio mast, quarry, sawmill & under-ridge mine tunnel |
| 02 | **Mirage Bazaar** | Tactical 3-lane layout — A-Site palace & triple boxes, Mid sniper nest & playable underpass, B-Site apartments & bazaar |
| 03 | **Crash District** | Diagonal urban streets, downed helicopter crash plaza, 3-story hotel & elevated highway overpass |
| 04 | **Midtown Manhattan** | Multi-block Broadway grid, Central Park fountain, Financial Plaza, yellow taxis & **220m multi-station underground subway** |
| 05 | **Normandy River** | Classic wide river crossing, 3 destructible bridges, zig-zag trenches, 6 farmhouses & pillboxes |
| 06 | **Omaha Beach** | Coastal surf, Higgins landing craft, hedgehogs, 3 graded bluff assault draws & Atlantic Wall bunkers |
| 07 | **Stalingrad Ruins** | Pavlov's Fountain Square, grain elevator, red-brick tractor foundry & 8 sniper ruins |
| 08 | **Alpine Pass** | Diagonal mountain gorge, 3 stone viaduct bridges, snow peaks, pines & 6 alpine ski lodges |
| 09 | **Desert Canyon** | Diagonal red-rock mesas with 1:1 switchback ramps, palm oasis & adobe outposts |
| 10 | **London Tower** | Thames waterfront, iconic Tower Bridge with Gothic bascule towers, sky-walkways, steam tugboat & Georgian townhouses |

## Controls

| Key | Action |
| :--- | :--- |
| `WASD` / `Shift` | Move / Sprint |
| `Space` / `C` (`Ctrl`) | Jump (auto-steps 1-block ledges) / Crouch |
| `1` | Spade (`LMB` dig 1 block + refund · `RMB` dig centered 3-high trench) |
| `2` | Block (`LMB` place · `RMB` drag 3D line · `F` eyedropper · `Q`/`E` palette) |
| `3` | Primary Weapon (`LMB` fire · `RMB` Iron Sights ADS / Scope · `R` reload) |
| `4` | Grenades (`LMB` cook Frag · `RMB` throw Smoke) |
| `5` / `G` | Satchel Charge TNT (`LMB` plant/throw · `G` detonate) |
| `6` | Artillery Radio Designator (3-shell barrage) |
| `H` | Drop Field Supply & Medkit Crate |
| `B` | Quick 5-wide Sandbag Barricade |
| `X` / Mouse Wheel | Quick-switch last tool / Cycle tools |
| `V` / `Z` | Cycle Squad Order / Tactical Ping & Enemy Spot |
| `M` / `Tab` / `Esc` | Tactical Grid Map (`A1–H8`) / Scoreboard / Pause & Loadout Menu |
| `F` *(Spectator)* | Follow next living soldier (`WASD` returns to free-fly) |

## Build & Run Locally

### Native Desktop (Rust)
```bash
cargo run --release
```

### Run Test Suite
```bash
cargo test --offline -- --test-threads=1
```

### Build & Serve WebAssembly (Browser)
Requires the `wasm32-unknown-unknown` Rust target and [`wasm-bindgen-cli`](https://rustwasm.github.io/wasm-bindgen/):
```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli
bash tools/export_web.sh
python3 -m http.server 8080 --directory build/web
# Open http://localhost:8080/
```

## Credits & Inspiration
Built in Rust with [`wgpu`](https://wgpu.rs/), [`winit`](https://github.com/rust-windowing/winit), [`glam`](https://github.com/bitshifter/glam), and [`rodio`](https://github.com/RustAudio/rodio). Inspired by the classic voxel FPS heritage of **Ace of Spades 0.75 / BuildandShoot**, [**OpenSpades**](https://github.com/yvt/openspades), and [**Iceball**](https://github.com/iamgreaser/iceball).
