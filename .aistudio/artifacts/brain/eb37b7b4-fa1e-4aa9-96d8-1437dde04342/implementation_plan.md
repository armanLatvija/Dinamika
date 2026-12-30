# True 6-DOF Physics, Unified Multi-Discipline Proving Ground & Photorealistic WebGPU Overhaul

This upgrade eliminates the airborne "slow-float" physics bug by restoring true 6-DOF gravity, suspension droop, and multi-point chassis ground impacts, while transforming the proving ground into a photorealistic multi-discipline testing facility with live tire-carved 3D mud/sand ruts, hybrid AI + procedural PBR surfaces, real 3D volumetric cloud shadows on both car and terrain, and RT-like contact shadow depth.

---

## User Review & Critical Decisions

> [!IMPORTANT]
> All four core design decisions below were confirmed in our kickoff Q&A. Please review the unified blueprint and approve to begin implementation, or request any adjustments before code changes start.

- **Confirmed Decision 1 — Hybrid AI + Procedural PBR Surfaces**: Seamless photorealistic base textures will be generated for racing asphalt, wet mud, soft sand, rally gravel, and meadow grass, then fused inside WebGPU TSL with anti-tiling stochastic rotation, height-derived micro-bump normals, procedural roughness variation, and wet puddle reflections.
- **Confirmed Decision 2 — Live Tire-Carved 3D Ruts + Full Wheel Sink Physics**: Driving through soft mud and desert sand will physically deform a live 3D heightfield beneath each tire, pushing up displaced soil berms, sinking the wheels into the trough, adding bulldozing drag, and feeding lateral rut-wall slopes back into the steering and suspension.
- **Confirmed Decision 3 — Unified Multi-Discipline Proving Ground**: A single connected proving ground will combine a flat high-speed perimeter race track and central skidpad, a dedicated suspension testing arena (speed bumps, washboard whoops, alternating articulation humps, and a drop/launch ramp), and full-scale mud, sand, and rally gravel testing pads.
- **Confirmed Decision 4 — Full Photorealistic Graphics Suite**: All four selected visual upgrades will ship together: true 3D raymarched volumetric cloud shadows across both terrain and vehicle, deep under-car contact shadows paired with WebGPU GTAO, wet mud puddles with dynamic reflections and micro-bump normals, and tuned cinematic lighting, aerial haze, and World Environment exposure presets.

---

## 1. Overview & Core Concept

- **What It Does**: Elevates the simulator into an authentic multi-discipline vehicle dynamics sandbox. Dropping the car from mid-air in the editor now produces realistic freefall acceleration (`9.81 m/s²`), full wheel droop, heavy bump-stop compression, rebound, and multi-point chassis/roof ground impacts. Surrounding the central spawn pad is a complete proving ground tailored to road racing, rally, off-road mud, sand, and suspension tuning—rendered with photorealistic lighting, deep grounded shadows, and volumetric cloud shading.
- **Target Audience / Persona**: Motorsport physics enthusiasts, vehicle dynamics tuners, and creators using the built-in scene editor to test street, track, rally, and off-road setups under realistic physical and visual conditions.
- **Key Value**: Bridges the gap between flat arcade test pads and a genuine multi-surface engineering proving ground—every visual cue (rut depth, mud puddle wetness, cloud shadow passes, deep chassis occlusion, and bump geometry) corresponds directly to real 360 Hz physics forces.

---

## 2. User Experience & Visual Design

### Key User Flows
1. **Airborne Drop & Jump Validation**: In Edit Mode, the user lifts or tilts the vehicle above the ground and presses **Play** (or drives off the proving ground launch ramp). The car accelerates freely under gravity with wheels dangling at full droop, slams onto the ground with audible/visible suspension compression and chassis bounce, and collides realistically on bumpers, sills, or roof if dropped upside-down or nose-first.
2. **Multi-Discipline Driving Loop**: Starting from the central asphalt paddock, the user can immediately branch into:
   - **Flat Race Circuit & Skidpad**: Sweeping flat tarmac corners with painted red/white apex curbs, braking distance markers, and a wide asphalt skidpad for grip/aero testing.
   - **Suspension Test Arena**: Dedicated lanes with calibrated speed bumps, high-frequency washboard corrugations, alternating left/right articulation humps, and a launch ramp.
   - **Soft-Surface Zones (Wet Mud Pit, Deep Sand Pad, Loose Rally Gravel)**: Entering mud or sand visibly sinks the tires into the terrain, carves persistent 3D dual wheel tracks with raised soil berms, fills mud troughs with reflective standing water, and creates palpable steering pull and heavy rolling drag. Resetting the car or scene cleanly clears or preserves carved ruts on demand.
3. **Real-Time World Environment Tuning**: Opening the World Environment inspector lets the user switch cinematic atmosphere presets (e.g., *Crisp Alpine Noon*, *Golden Hour Trackday*, *Overcast Rally Storm*, *High-Contrast Studio Sun*) and fine-tune cloud shadow density, GTAO/under-car shadow depth, aerial haze, exposure, and puddle wetness live without restarting.

### Visual Identity & Theme
- **Aesthetic Direction**: Photorealistic motorsport photography—crisp natural sunlight, physically grounded contrast, tactile raw surfaces, and zero "plastic CGI" gloss. The existing dark precision engineering editor shell (`#0b0e14` slate panels, high-contrast neutral labels, sharp amber/cyan telemetry accents) remains intact and clean, keeping the 3D viewport completely unobstructed.
- **Color Palette & Mood**:
  - *Lighting & Atmosphere*: Warm direct sunlight (`5400K–6200K`) contrasted against cool Rayleigh sky fill (`8500K+`) and soft horizon aerial haze so shaded areas feel deep, natural, and three-dimensional rather than washed-out gray.
  - *Ground Materials*: Weathered charcoal-slate tarmac with aggregate sparkle, deep chocolate wet clay mud with mirror-like sky reflections inside ruts, sunlit ochre-tan rippled desert sand, crushed pale-gray rally gravel, and muted organic meadow grass.
- **Typography & Hierarchy**: Preserves the existing technical monospace telemetry readouts and compact inspector controls, introducing clean collapsible sections in the World Environment panel for Lighting Presets, Contact/RT-Style Shadows, and Soft-Surface Ruts.
- **Component Styling & Layout**: Zero viewport clutter—new environment controls and a one-click *Clear Terrain Ruts* action integrate cleanly inside the existing right-hand Inspector panel without adding floating overlays over the driving view.

### Interactive Feedback & Motion
- **Physical Weight & Impact Feel**: Crisp wheel extension during airtime, progressive bump-stop resistance on landing, subtle steering tug when crossing or straddling carved mud/sand ruts, and realistic low-speed bogging/wheelspin resistance in deep wet mud.
- **Dynamic Environmental Realism**: Moving overhead 3D clouds smoothly sweep matching shadow patterns across both the ground and the vehicle's metallic paintwork and cabin; dark contact occlusion tracks the car's exact chassis footprint and lifts naturally as the car becomes airborne.

---

## 3. Key Product Decisions & Trade-Offs

- **Decision 1 — True Airborne Gating & Multi-Point Rigid-Body Ground Contacts**
  - *Chosen Approach*: Strictly gate suspension spring, damper, anti-roll bar, tire, and unsprung-mass reaction forces on true tire-to-ground contact (`clearance <= 0`), let airborne wheels extend naturally to full droop, and add multi-point 3D hull-to-terrain rigid-body impulse collisions (bumpers, sills, undertray, and roof pillars) with restitution, friction, and impact deformation.
  - *Why*: Previously, airborne wheels still fed downward body velocity into the four-way damper and applied upward unsprung-mass reactions even in mid-air, creating an artificial parachute effect that made lifted cars float gently down. Gating forces on actual contact restores true `9.81 m/s²` freefall and authentic crash/landing dynamics.
  - *Alternatives Considered*: Artificially increasing gravity or multiplying downward velocity—rejected because it corrupts jump trajectories, cornering load transfer, and suspension frequencies.

- **Decision 2 — Dedicated High-Resolution Live 3D Rut Field for Soft Surfaces**
  - *Chosen Approach*: Layer a live dynamic 2D displacement grid (`rutDepth`, `bermHeight`) over the mud and sand testing zones, paired with high-density deformable 3D terrain patch geometry and GPU-sampled normal/wetness maps synced cleanly from the 360 Hz physics loop.
  - *Why*: Stretching one giant coarse heightfield across a kilometer-wide map cannot resolve tire-width ruts (`~0.3 m`). Focusing a high-resolution deformable grid and dense mesh over the dedicated mud and sand arenas delivers razor-sharp 3D ruts that cast real shadows, pool shiny puddle water, and feed exact height and slope gradients back into wheel physics at high frame rates.
  - *Alternatives Considered*: Flat 2D tire-track decals—rejected because decals have no real 3D geometry, no shadow relief, and no physical sinkage or rut-wall steering forces.

- **Decision 3 — Hybrid AI PBR Textures + WebGPU TSL Anti-Tiling & Micro-Normals**
  - *Chosen Approach*: Generate 5 seamless photorealistic surface textures (asphalt, wet mud, soft sand, rally gravel, meadow grass) and blend them in TSL using dual-scale rotated UV sampling, Sobel height-to-normal micro-relief, macro-color variation, and rut-driven puddle masks.
  - *Why*: Pure procedural noise looks synthetic up close, while raw tiled bitmaps create obvious grid repetition across large proving grounds. Combining AI-authored micro-detail with procedural TSL breakup yields crisp close-up aggregate and zero distant repetition.
  - *Alternatives Considered*: Pure procedural noise alone (lacks photographic surface authenticity) or huge pre-baked world megatextures (excessive memory and blurry close-up).

- **Decision 4 — True 3D Volumetric Cloud Shadow Transmittance (Car + Terrain)**
  - *Chosen Approach*: Share the exact planetary-shell 3D cloud density model between the sky dome and a multi-step Beer-Lambert sun-ray transmittance node applied to direct sunlight across both the terrain and vehicle materials.
  - *Why*: Previously, cloud shadows used mismatched 2D ground-only noise that did not align with the clouds overhead and left the car brightly lit even inside a cloud shadow. Raymarching the same 3D cloud shell along the sun vector locks ground and vehicle shadows 1:1 to overhead clouds while preserving cool blue sky fill in shadowed regions.
  - *Alternatives Considered*: Projected shadow-map plane for clouds—rejected because flat planes distort at low sun angles and miss volumetric cloud thickness.

- **Decision 5 — RT-Like Shadow Depth via WebGPU GTAO + Physical Under-Car OBB Contact Occlusion**
  - *Chosen Approach*: Combine high-contrast player-following directional shadows, WebGPU Ground-Truth Ambient Occlusion (`GTAO`) across the scene, and an analytical world-space under-car oriented bounding box (OBB) occlusion field that darkens indirect sky/IBL light beneath the chassis floorpan, splitter, diffuser, and wheel wells, fading physically with ride height.
  - *Why*: Standard shadow maps cannot darken ambient sky light trapped underneath a low car, making vehicles look slightly detached on overcast or bright days. Combining real WebGPU GTAO with a ride-height-aware under-car contact shadow produces deep, rich, raytraced-style grounding that lifts cleanly the moment the car goes airborne.
  - *Alternatives Considered*: Static dark blob mesh attached under the car—rejected because flat blobs clip into hills/ruts and do not blend properly with PBR lighting or wheel wells.

---

## 4. Technical Architecture & Data Strategy *(Technical Reference)*

### Architecture & Component Diagram

```
┌────────────────────────────────────────────────────────────────────────────┐
│                        DINAMIKA ENGINE RUNTIME                             │
├─────────────────────────────────┬──────────────────────────────────────────┤
│      360 Hz PHYSICS ENGINE      │        WEBGPU / TSL RENDER PIPELINE      │
│                                 │                                          │
│ ┌─────────────────────────────┐ │ ┌──────────────────────────────────────┐ │
│ │   6-DOF Rigid Body Solver   │ │ │  Volumetric Cloud Shell & Sun Rig    │ │
│ │  • True 9.81 m/s² freefall  │ │ │  • Shared 3D density & wind fields   │ │
│ │  • Multi-point hull/roof    │ │ │  • Sun-ray Beer-Lambert transmittance│ │
│ │    ground impact impulses   │ │ │  • Player-following snapped shadows  │ │
│ └──────────────┬──────────────┘ │ └───────────────────┬──────────────────┘ │
│                │                │                     │                    │
│ ┌──────────────▼──────────────┐ │ ┌───────────────────▼──────────────────┐ │
│ │  Contact-Gated Suspension   │ │ │  Unified Proving Ground & Materials  │ │
│ │  • Zero airborne damping    │ │ │  • Track, skidpad, suspension lanes  │ │
│ │  • Full droop & bump stops  │ │ │  • Hybrid AI textures + TSL breakup  │ │
│ │  • Terramechanics sinkage   │ │ │  • High-res 3D mud & sand rut meshes │ │
│ │  • Bulldoze drag & rut pull │ │ │  • Wet mud puddles & micro-normals   │ │
│ └──────────────┬──────────────┘ │ └───────────────────┬──────────────────┘ │
│                │                │                     │                    │
│ ┌──────────────▼──────────────┐ │ ┌───────────────────▼──────────────────┐ │
│ │  Live Soft-Surface Rut Grid │─┼─►   GPU DataTexture (Rut + Berm Map)   │ │
│ │  • Tire carving & berms     │ │ └───────────────────┬──────────────────┘ │
│ │  • Height & slope queries   │ │                     │                    │
│ └─────────────────────────────┘ │ ┌───────────────────▼──────────────────┐ │
│                                 │ │  Post-Processing & Lighting Passes   │ │
│ ┌─────────────────────────────┐ │ │  • Scene MRT (Color, Depth, Normal,  │ │
│ │   World Environment Store   │─┼─►    Motion Velocity)                  │ │
│ │  • Cinematic lighting       │ │ │  • WebGPU GTAO + Under-Car OBB AO    │ │
│ │    presets & aerial haze    │ │ │  • Aerial perspective + Bloom +      │ │
│ │  • GTAO, cloud shadow &     │ │ │    3-Pass Velocity Motion Blur       │ │
│ │    puddle wetness controls  │ │ │  • Filmic Exposure & Color Grading   │ │
│ └─────────────────────────────┘ │ └──────────────────────────────────────┘ │
└─────────────────────────────────┴──────────────────────────────────────────┘
```

### Data Model & State
- **Extended Surface Physics Model**: Surface catalog expands from four types (`asphalt`, `curb`, `gravel`, `grass`) to six (`+ mud`, `+ sand`), each defining grip multiplier, optimal slip angle/ratio, baseline rolling resistance, deformability stiffness, maximum sinkage depth, and rut-wall recovery stiffness.
- **Ground Sample Payload**: Each 360 Hz wheel terrain query returns world height (base terrain + live rut trough/berm offset), perturbed surface normal (including lateral rut-wall slope), surface type, current carved rut depth, and local puddle wetness.
- **Live Soft-Surface Rut State**: Compact floating-point displacement fields bound to the mud and sand testing pads storing `(rutDepth, bermHeight)` per texel with dirty-region tracking so GPU texture uploads occur only while tires are actively carving soil.
- **Vehicle Contact Occlusion Uniforms**: Per-frame chassis world center, oriented local basis axes, floorpan half-extents, and live ground clearance streamed into the terrain and post-processing pipeline so under-car shadow darkness responds dynamically to suspension compression, body roll, jumps, and flips.
- **World Environment Configuration**: Extended environment state holding active cinematic preset, sun/sky intensity contrast, aerial haze density/height, 3D cloud shadow opacity, GTAO intensity/radius, under-car contact shadow depth, and mud puddle wetness.

### Interactive Component & State Mapping
- **Editor Play/Pause & Transform Gizmo**: Lifting or rotating the vehicle in Edit Mode and pressing Play resets wheel contact state cleanly so the car drops freely under gravity; stopping Play restores initial transform and optionally resets carved ruts.
- **World Environment Inspector**: Changing any lighting preset smoothly updates sun elevation/color, sky atmosphere scattering, IBL intensity, exposure, aerial haze, cloud coverage/shadows, and shadow darkness in real time; sliders mutate uniforms directly without rebuilding the scene.
- **Proving Ground & Rut Reset Controls**: Clicking *Clear Ruts* (or resetting the scene) zeroes the live displacement buffers, restores smooth mud/sand meshes, and refreshes the GPU texture immediately.
- **Camera Modes & Motion Blur Compatibility**: All new MRT normal/GTAO/under-car shadow passes integrate cleanly with the existing 3-pass camera-relative motion blur and cockpit view so zero visual artifacts or regressions are introduced.

### Key Sequences & Integrations
1. **Asset Generation Phase (Execution Turn 1)**: Generate the 5 seamless photorealistic surface textures (`asphalt`, `wet mud`, `soft sand`, `rally gravel`, `meadow grass`) in a single parallel image-generation batch before wiring them into the TSL terrain shader.
2. **Per-Frame Physics → GPU Sync**: At 360 Hz, wheels query base terrain + live rut height, compute Bekker-Wong-inspired soft-soil sinkage and bulldozing drag, carve the rut grid and raise adjacent berms, and resolve airborne/hull-impact rigid-body impulses. Once per render frame, dirty rut regions upload to the GPU `DataTexture`, vehicle OBB occlusion uniforms update, and the WebGPU pipeline renders 3D cloud-shadowed PBR surfaces, GTAO, deep under-car shadows, aerial haze, and motion blur.
