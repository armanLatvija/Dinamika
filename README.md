# Dinamika Engine

> **A high-fidelity, browser-based motorsport physics simulator powered by WebGPU, TypeScript, and WGSL.**

**Dinamika Engine** is built from the ground up to deliver uncompromising vehicle dynamics, physically coupled terrain deformation, and photorealistic real-time rendering, The game will be exported through tauri or other web to exe conversion apps.

## 1. Project Vision (What This Project Wants To Be)

The core goal of **Dinamika Engine** is to bridge the gap between hardcore desktop racing simulators and instant browser accessibility—without dumbing down the tire physics or visual realism.

### Target Audience

* **Strictly motorsport physics enthusiasts and sim racers.**

* Every system—from tire carcass flex and thermal degradation to rut tramlining and aerodynamic wake—exists to make driving feel authentic, reactive, and rewarding on the limit.

### Explicit Non-Goals (Scope Guardrails)

* **This is NOT a public game engine or creator/modding sandbox.**

* Although the project is named *Dinamika Engine* and includes live HUD overlays, telemetry readouts, and debug controls, **all editor and tuning panels are strictly for internal development only.**

* **Do not** design or build user-facing engine-building UI, public level-editor workflows, or "creator studio" dashboards.

## 2. Current State (Where The Project Is Right Now)

### Tech Stack

* **Core Language & UI:** TypeScript + React

* **Graphics & Compute:** WebGPU + custom WGSL render and compute shaders

* **3D Assets:** `.glb` vehicle and environment meshes

* **Workflow:** Local development + GitHub repository sync

### Implemented & Recently Completed

* **Core Vehicle & Tire Physics Foundation:**

  * Pacejka-based tire force model with tunable friction (`mu0`), relaxation length (`relaxationLength`), vertical load sensitivity, suspension damping, and slip calculations.

  * Tire sidewall flex simulation and visual synchronization.

* **Cockpit, Camera & Controls:**

  * Steering wheel alignment, rotation mapping, and smoothing fixes.

  * Fixed motion blur artifacts during high-speed driving.

* **Internal Telemetry & Dev HUD:**

  * Real-time telemetry readout with **Celsius** temperature scaling (tires/brakes/surfaces).

* **Visual & Surface Baseline:**

  * Initial photorealistic lighting/rendering pass.

  * Early groundwork for physically simulated track ruts.

### Known Work-In-Progress / Needs Refinement

* Upgrading early rut prototypes into a full **hybrid 3D/2D LOD + physics-coupled** deformation pipeline.

* Building camera-distance-aware **volumetric tire smoke** driven directly by tire telemetry.

* Adding **procedural Web Audio API** engine, drivetrain, and tire acoustics.

* Expanding track environments via **Procedural Content Generation (PCG)**.

* Maintaining locked **60+ FPS** frame pacing as photorealistic shaders and terrain deformation scale up.

## 3. Core Architecture & Engineering Standards

Contributors and AI agents working on this repository must respect the following pillars:

1. **Physics First, Visuals Coupled:** Visual effects (ruts, smoke, tire flex, chassis roll) must be driven by real simulation telemetry—never faked independently of the vehicle solver.

2. **Zero-Popping Distance LOD:** Because Dinamika runs in a browser over WebGPU, high-cost detail (true 3D mesh displacement, multi-octave volumetric noise) must be concentrated close to the camera and smoothly transitioned to lightweight 2D/billboard approximations at distance.

3. **60+ FPS Budget:** Never sacrifice physics stability or smooth frame pacing for unoptimized post-processing or excessive shader overdraw.

4. **Scoped Edits:** Keep physics, rendering shaders, telemetry HUD, and audio cleanly decoupled so tuning a shader never breaks suspension math.

## 4. Priority Feature Roadmap & Technical Specifications

Below are the major systems targeted next, written as concrete specs ready for implementation.

### Milestone 1: Hybrid 3D-to-2D Physically Simulated Deformable Ruts

A true track-surface deformation system that looks razor-sharp up close, stays fast down long straights, and physically affects the car's handling.

#### A. Shared World-Space Rut Heightmap (Volume-Conserving)

* **Dual-Resolution Storage:** High-resolution rolling clipmap centered around the player car for crisp local grooves, paired with a lower-resolution persistent track map for long-distance history.

* **Physics-Driven Stamping:** Stamp ruts at each wheel's contact patch scaled by vertical tire load, slip intensity, tire width, and surface softness (deep carving on dirt/gravel/mud/verges; subtle surface wear on tarmac).

* **Volume Conservation:** Depressing the groove center must displace material upward into compacted shoulders/berms along both edges of the rut.

#### B. Hybrid 3D-to-2D Rendering LOD (Zero Popping)

* **Near Camera (`0m - 25m`):** True **3D geometric vertex displacement** on a high-density local ground ring/clipmap mesh sampling the rut heightmap. Pair with height-derived normals, groove ambient occlusion, and material contrast (compacted, glossier/damper groove bottom vs. loose matte berms).

* **Mid Transition (`25m - 60m`):** Use a `smoothstep` distance morph factor to smoothly fade vertex displacement to `0` while cross-fading into **Parallax Occlusion Mapping (POM)** / steep normal mapping so transitions are invisible at speed.

* **Far Distance (`> 60m`):** Pure lightweight **2D albedo darkening, roughness shift, and 2D normal perturbation** on low-poly track geometry.

#### C. Full Physics Coupling

* Sample the exact same rut height and surface normal gradient at each wheel's contact patch inside the physics step.

* Feed vertical height offsets directly into suspension compression.

* Feed lateral rut wall slopes into the tire solver so dropping a wheel into a rut produces realistic **tramlining (steering tug)**, resistance when climbing back out over raised berms, and rolling/sinkage drag proportional to rut depth.

### Milestone 2: Realistic Volumetric Tire Smoke (Camera-Distance LOD)

GPU-simulated smoke that reacts to real tire heat, slip, and car aerodynamics while scaling cleanly across view distances.

#### A. Physics-Driven Emission (Per Wheel)

* Drive spawn rate, initial opacity, plume density, and subtle blue-grey/white heat tint directly from each wheel's **longitudinal + lateral slip velocity**, **tire surface temperature** (minimal smoke when cold, thick billowing plumes when hot), and **vertical load**.

* Eject smoke tangentially behind the contact patch using wheel angular velocity, then blend particles into the car's **aerodynamic wake** so plumes wrap naturally around the rear bodywork and diffuser instead of rising straight vertically.

#### B. WGSL Compute Fluid Simulation

* Simulate particles in a GPU storage buffer using a WGSL compute pass featuring **3D curl-noise turbulence**, aerodynamic drag, gentle thermal buoyancy, and progressive expansion/dissipation over lifetime.

* Randomize rotation, noise phase, and non-linear density falloff to completely eliminate uniform "puffball" billboard artifacts.

#### C. Volumetric Lighting & Depth Softness

* Depth-buffer soft-particle fading so smoke never clips harshly against asphalt, curbs, or car geometry.

* Directional sun forward-scattering (**Henyey-Greenstein phase function**), subtle self-shadowing (darker undersides, bright sunlit rims), and sky/ground ambient bounce.

#### D. Camera-Distance LOD

* **Near (`< 20m`):** Maximum sharpness—multi-octave animated 3D noise wisps, crisp backlit edges, full volumetric lighting.

* **Mid (`20m - 70m`):** `smoothstep` reduction in noise octaves and volumetric shading cost with zero visual popping.

* **Far (`> 70m`):** Collapse to lightweight single-pass soft billboards with aggressive overdraw culling while preserving the macro plume silhouette.

### Milestone 3: Procedural Motorsport Audio (Web Audio API)

Zero-bloat, fully reactive sound synthesis generated directly from real-time vehicle telemetry—no bulky sample packs required.

* **Engine Synthesis:** Dynamic RPM-driven harmonic oscillator/granular layers modeling motorsport/GT3 engine load (throttle-dependent induction roar vs. off-throttle overrun/deceleration).

* **Drivetrain & Forced Induction:** Crisp gear-shift ignition cut/barks, transmission whine proportional to wheel speed, and optional turbo spool/flutter.

* **Tire & Surface Acoustics:** Procedural filtered noise and tonal squeal/scrub modulated per wheel by slip angle, slip ratio, load, tire temperature, and surface type (asphalt vs. gravel/curb rumble).

### Milestone 4: Procedural Content Generation (PCG)

Expand driving environments dynamically without bloating repository file sizes.

* **Procedural Track & Spline Generation:** Generate drivable circuits, elevation profiles, camber/banking, and apex curbs from splines or seed parameters.

* **Surface & Edge Blending:** Automatic transition zones from tarmac to painted curbs, run-off verges, gravel traps, and deformable dirt shoulders.

* **Trackside Scenery:** GPU-instanced barriers, gantries, foliage, and distance markers with frustum culling and aggressive LODs.

## 5. Project Structure (Quick Reference)

> *Note for maintainers: Update these paths if you reorganize `src/` so collaborators and AI tools can locate subsystems immediately.*

```
dinamika-engine/
├── public/                 # Static assets & .glb 3D car/environment models
├── src/
│   ├── physics/            # Pacejka tire solver, suspension, steering, rut contact queries
│   ├── rendering/          # WebGPU pipeline, lighting, post-processing, camera
│   ├── shaders/            # WGSL vertex/fragment/compute shaders (ruts, smoke, PBR)
│   ├── audio/              # [Planned] Procedural Web Audio API synth modules
│   ├── pcg/                # [Planned] Procedural track, curb, and scenery generators
│   ├── hud/                # Internal dev telemetry (Celsius, tire temps, debug graphs)
│   └── App.tsx             # Application entry & viewport wiring
├── package.json
└── README.md

```

## 6. Getting Started (Local Development)

### Prerequisites

* A WebGPU-capable browser (latest **Chrome**, **Edge**, or **Firefox Nightly** with WebGPU enabled).

* **Node.js** (v18+ recommended).

### Setup & Run

```
# 1. Clone the repository
git clone https://github.com/<YOUR-USERNAME>/<YOUR-REPO>.git
cd <YOUR-REPO>

# 2. Install dependencies
npm install

# 3. Start the local dev server
npm run dev

```

*(Never commit API keys, `.env` secrets, or temporary build artifacts to the repository.)*

## 7. Guidelines for Collaborators & AI Agents

If you are contributing code or running an AI coding agent on this repo:

1. **Work on a Branch:** Always create a feature branch (e.g., `feat/hybrid-ruts`, `feat/volumetric-smoke`, `feat/web-audio-engine`) and open a Pull Request rather than pushing untested refactors straight to `main`.

2. **One System Per PR:** Do not combine physics rewrites, shader overhauls, and HUD changes in a single commit.

3. **Verify Before Shipping:**

   * Confirm there are zero TypeScript or WGSL shader compilation errors.

   * Test drive at both low speed (checking close-up 3D ruts, steering tug, and near-camera smoke detail) and high speed (checking 60+ FPS stability and seamless LOD transitions).

4. **Respect the Scope:** Do not add public creator-editor menus or alter calibrated physics constants (`mu0`, `relaxationLength`, damping) unless the task specifically targets vehicle handling.