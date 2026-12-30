import * as THREE from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  abs,
  clamp,
  convertToTexture,
  cos,
  cross,
  dot,
  exp,
  float,
  floor,
  fract,
  getScreenPosition,
  getViewPosition,
  interleavedGradientNoise,
  length,
  max,
  min,
  mix,
  mrt,
  normalWorld,
  output,
  pass,
  perspectiveDepthToViewZ,
  pow,
  saturation,
  screenSize,
  screenUV,
  sin,
  smoothstep,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  velocity,
} from 'three/tsl';
import { bloom, type default as BloomNodeType } from 'three/addons/tsl/display/BloomNode.js';
import { ShadingMode, WorldEnvironmentParams } from '../core/types';
import { EngineLogger } from '../core/Logger';
import type { WheelBlurKinematics } from '../nodes/VehicleNode';

interface SavedMaterialState {
  material: THREE.Material | THREE.Material[];
}

const TILE_W = 96;
const TILE_H = 54;

/**
 * Manages the Three.js r183+ native WebGPU node-based RenderPipeline.
 *
 * Implements a true 3-pass AAA physically accurate motion blur pipeline:
 *  - Pass 1: Full-resolution RGBA16F velocity vector map + wheel-ID MRT attachment
 *            with NearestFilter (zero silhouette bleed) and exact skinned-chassis
 *            velocity tracking.
 *  - Pass 2A/2B: Downsampled 128x72 TileMax -> 3x3 NeighborMax velocity dilation
 *            vector maps (McGuire 2012 / Jimenez 2014).
 *  - Pass 3: Dual-branch reconstruction:
 *      (A) True 3D Rodrigues curved-arc rotational shutter integration in camera
 *          view space for all 4 spinning wheels (and translucent spoke sweeps over
 *          stationary brake calipers inside the rim opening) — zero fake blur discs.
 *      (B) Dual-direction depth-aware Jimenez/McGuire bilateral reconstruction with
 *          tight physical depth separation & temporal Interleaved Gradient Noise.
 */
export class RenderPipelineManager {
  private readonly renderer: THREE.WebGPURenderer;
  private readonly scene: THREE.Scene;
  private pipeline: THREE.RenderPipeline;
  private bloomNode: BloomNodeType | null = null;
  private activeCamera: THREE.Camera;
  private readonly rttDisposables: Array<{ renderTarget?: THREE.RenderTarget | null }> = [];

  private readonly uBloomEnabled = uniform(1.0);
  private readonly uVignetteStrength = uniform(0.16);
  private readonly uGtaoEnabled = uniform(1.0);
  private readonly uGtaoIntensity = uniform(1.15);
  private readonly uGtaoRadius = uniform(0.85);
  private readonly uAerialHazeStrength = uniform(0.28);
  private readonly uHazeColor = uniform(new THREE.Color('#c8d8ee'));
  private readonly uContrast = uniform(1.06);
  private readonly uSaturation = uniform(1.08);
  private readonly uMotionBlurEnabled = uniform(1.0);
  private readonly uMotionBlurStrength = uniform(0.45);
  private readonly uMotionBlurSamples = uniform(12);
  private readonly uShutterScale = uniform(1.0);
  private readonly uJitterPhase = uniform(0.0);
  private readonly uCameraNear = uniform(0.2);
  private readonly uCameraFar = uniform(3200.0);
  private readonly uProjMatrix = uniform(new THREE.Matrix4());
  private readonly uProjInverse = uniform(new THREE.Matrix4());

  // Per-wheel exact 3D view-space rotational shutter kinematics (FL=1, FR=2, RL=3, RR=4)
  private readonly uWheelHub0 = uniform(new THREE.Vector3());
  private readonly uWheelHub1 = uniform(new THREE.Vector3());
  private readonly uWheelHub2 = uniform(new THREE.Vector3());
  private readonly uWheelHub3 = uniform(new THREE.Vector3());
  private readonly uWheelAxis0 = uniform(new THREE.Vector3(1, 0, 0));
  private readonly uWheelAxis1 = uniform(new THREE.Vector3(1, 0, 0));
  private readonly uWheelAxis2 = uniform(new THREE.Vector3(1, 0, 0));
  private readonly uWheelAxis3 = uniform(new THREE.Vector3(1, 0, 0));
  private readonly uWheelArc0 = uniform(0.0);
  private readonly uWheelArc1 = uniform(0.0);
  private readonly uWheelArc2 = uniform(0.0);
  private readonly uWheelArc3 = uniform(0.0);

  private smoothedShutterScale = 1.0;
  private frameCounter = 0;
  private cameraCutSkipFrames = 0;

  private shadingMode: ShadingMode = 'lit';
  private readonly savedMaterials = new Map<THREE.Mesh, SavedMaterialState>();
  private readonly wireframeDebugMaterial: THREE.MeshBasicNodeMaterial;
  private readonly normalDebugMaterial: THREE.MeshBasicNodeMaterial;
  private readonly unlitCache = new Map<THREE.Mesh, THREE.MeshBasicNodeMaterial>();

  constructor(renderer: THREE.WebGPURenderer, scene: THREE.Scene, camera: THREE.Camera) {
    this.renderer = renderer;
    this.scene = scene;
    this.activeCamera = camera;
    this.syncCameraDepthUniforms(camera);

    this.pipeline = new THREE.RenderPipeline(renderer);

    this.wireframeDebugMaterial = new THREE.MeshBasicNodeMaterial({
      color: '#c8d4e6',
      wireframe: true,
    });

    this.normalDebugMaterial = new THREE.MeshBasicNodeMaterial();
    this.normalDebugMaterial.colorNode = vec4(normalWorld.mul(0.5).add(0.5), 1.0);

    this.rebuildPipeline(camera);
  }

  private syncCameraDepthUniforms(camera: THREE.Camera): void {
    const persp = camera as THREE.PerspectiveCamera;
    if (typeof persp.near === 'number' && typeof persp.far === 'number') {
      this.uCameraNear.value = Math.max(0.01, persp.near);
      this.uCameraFar.value = Math.max(this.uCameraNear.value + 1.0, persp.far);
    }
    this.uProjMatrix.value.copy(camera.projectionMatrix);
    this.uProjInverse.value.copy(camera.projectionMatrixInverse);
  }

  private disposeRttTargets(): void {
    for (const node of this.rttDisposables) {
      node.renderTarget?.dispose();
    }
    this.rttDisposables.length = 0;
  }

  public setHorizonColor(col: THREE.Color): void {
    this.uHazeColor.value.copy(col);
  }

  /**
   * Skips 2 frames of motion blur immediately after a camera cut or mode switch
   * (e.g. chase -> cockpit) so instant camera teleports never streak the frame.
   */
  public notifyCameraCut(): void {
    this.cameraCutSkipFrames = 2;
    this.uShutterScale.value = 0.0;
  }

  public setFrameDelta(dt: number): void {
    this.syncCameraDepthUniforms(this.activeCamera);

    // Golden-ratio temporal phase for Interleaved Gradient Noise (eliminates static grain)
    this.frameCounter = (this.frameCounter + 1) % 64;
    this.uJitterPhase.value = (this.frameCounter * 0.61803398875) % 1.0;

    if (this.cameraCutSkipFrames > 0) {
      this.cameraCutSkipFrames--;
      this.uShutterScale.value = 0.0;
      return;
    }

    if (dt <= 1e-5) {
      this.uShutterScale.value = 0.0;
      return;
    }

    // Normalize per-frame velocity vectors to a 180-degree cinema shutter anchored at 60 FPS
    // so blur length stays frame-rate consistent across 60/120/144 Hz displays
    const clampedDt = Math.max(1 / 240, Math.min(dt, 1 / 20));
    const targetShutter = Math.max(0.35, Math.min((1 / 60) / clampedDt, 1.85));
    this.smoothedShutterScale += (targetShutter - this.smoothedShutterScale) * 0.25;
    this.uShutterScale.value = this.smoothedShutterScale;
  }

  /**
   * Uploads exact 3D view-space wheel hubs, spin axes, and physical shutter sweep angles
   * for true curved-arc Rodrigues rotational shutter integration in Pass 3.
   */
  public setWheelBlurData(wheels: WheelBlurKinematics[] | null, camera: THREE.Camera): void {
    this.syncCameraDepthUniforms(camera);

    const hubs = [this.uWheelHub0, this.uWheelHub1, this.uWheelHub2, this.uWheelHub3];
    const axes = [this.uWheelAxis0, this.uWheelAxis1, this.uWheelAxis2, this.uWheelAxis3];
    const arcs = [this.uWheelArc0, this.uWheelArc1, this.uWheelArc2, this.uWheelArc3];

    const blurActive =
      wheels !== null &&
      wheels.length > 0 &&
      this.uMotionBlurEnabled.value > 0.5 &&
      this.uShutterScale.value > 0.001 &&
      this.uMotionBlurStrength.value > 0.001;

    if (!blurActive) {
      for (let i = 0; i < 4; i++) {
        arcs[i].value = 0.0;
      }
      return;
    }

    // Physical 180° cinema shutter at 60 FPS = 1/120 s (omegaRadS is already in rad/s).
    // Clamp sweep angle at ±1.28 rad (~73.3°, matching the 5-twin-spoke 72° symmetry period)
    // so high-speed wheels integrate smoothly into a full glossy radial spin with ~3° sample density.
    const shutterSec = (1 / 120) * (this.uMotionBlurStrength.value / 0.45);
    const maxArcRad = 1.28;

    for (let i = 0; i < 4; i++) {
      const kin = wheels[i];
      if (!kin) {
        arcs[i].value = 0.0;
        continue;
      }
      hubs[i].value.copy(kin.hubViewPos);
      axes[i].value.copy(kin.axisView);
      const rawArc = kin.omegaRadS * shutterSec;
      arcs[i].value = Math.max(-maxArcRad, Math.min(maxArcRad, rawArc));
    }
  }

  public rebuildPipeline(camera: THREE.Camera): void {
    this.disposeRttTargets();

    this.activeCamera = camera;
    this.syncCameraDepthUniforms(camera);
    this.cameraCutSkipFrames = 2;

    const scenePass = pass(this.scene, camera);
    // 4-channel RGBA16F velocity buffer:
    //   .xy = NDC screen-space velocity (currNdc - prevNdc)
    //   .z  = wheel ID tag (0 = scene/chassis/caliper, 1..4 = FL/FR/RL/RR spinning wheel)
    //   .w  = spinning wheel flag (1.0 on opaque wheel meshes, 0.0 everywhere else)
    // Using MaterialBlending on the velocity attachment means:
    //   - Opaque meshes (transparent=false): NO blending -> verbatim 4-channel write!
    //   - Transparent glass (transparent=true, .w=0.0): src.a=0 -> 100% preserves the
    //     fast-moving road/scenery velocity behind windshields and side windows!
    const sceneMRT = mrt({ output, velocity: vec4(velocity, 0.0, 0.0) });
    sceneMRT.setBlendMode('velocity', new THREE.BlendMode(THREE.MaterialBlending));
    scenePass.setMRT(sceneMRT);

    // Nearest filtering prevents cross-silhouette velocity/ID contamination
    const velTex = scenePass.getTexture('velocity');
    if (velTex) {
      velTex.minFilter = THREE.NearestFilter;
      velTex.magFilter = THREE.NearestFilter;
      velTex.generateMipmaps = false;
    }

    const scenePassColor = scenePass.getTextureNode('output');
    const scenePassVelocity = scenePass.getTextureNode('velocity');
    const scenePassDepth = scenePass.getTextureNode('depth');

    const maxBlurRadius = float(0.064);
    const tileStep = vec2(1.0 / TILE_W, 1.0 / TILE_H);

    // Decode NDC velocity [-2, 2] -> WebGPU UV offset with Y-flip (0.5, -0.5)
    // and true Euclidean radial length clamp (never axis-aligned square clamping).
    const decodeVel = (rawNdc: ReturnType<typeof vec2>) => {
      const velScale = this.uMotionBlurStrength.mul(this.uShutterScale);
      const vUv = rawNdc.mul(vec2(0.5, -0.5)).mul(velScale);
      const vLen = length(vUv);
      return vUv.mul(min(float(1.0), maxBlurRadius.div(max(vLen, float(1e-6)))));
    };

    // ==================== Pass 2A: TileMax (128x72 RGBA16F) ====================
    const buildTileMax = Fn(() => {
      const baseUv = uv();
      const maxVel = vec2(0.0, 0.0).toVar();
      const maxSq = float(0.0).toVar();

      If(this.uMotionBlurEnabled.greaterThan(0.5).and(this.uShutterScale.greaterThan(0.001)), () => {
        // 4x4 stratified taps spanning the exact tile centered at baseUv
        Loop(16, ({ i }) => {
          const fi = i.toFloat();
          const iy = floor(fi.mul(0.25));
          const ix = fi.sub(iy.mul(4.0));
          const fracOffset = vec2(
            ix.add(0.5).mul(0.25).sub(0.5),
            iy.add(0.5).mul(0.25).sub(0.5),
          );
          const sUv = clamp(
            baseUv.add(fracOffset.mul(tileStep)),
            vec2(0.0005, 0.0005),
            vec2(0.9995, 0.9995),
          );
          const v = decodeVel(scenePassVelocity.sample(sUv).xy);
          const sq = dot(v, v);
          If(sq.greaterThan(maxSq), () => {
            maxVel.assign(v);
            maxSq.assign(sq);
          });
        });
      });

      return vec4(maxVel, 0.0, 1.0);
    });

    const tileMaxTex = convertToTexture(buildTileMax(), TILE_W, TILE_H, {
      type: THREE.HalfFloatType,
    });
    tileMaxTex.value.minFilter = THREE.NearestFilter;
    tileMaxTex.value.magFilter = THREE.NearestFilter;
    tileMaxTex.value.generateMipmaps = false;
    this.rttDisposables.push(tileMaxTex);

    // ==================== Pass 2B: NeighborMax (3x3 Tile Dilation) ====================
    const buildNeighborMax = Fn(() => {
      const baseUv = uv();
      const maxVel = vec2(0.0, 0.0).toVar();
      const maxSq = float(0.0).toVar();

      If(this.uMotionBlurEnabled.greaterThan(0.5).and(this.uShutterScale.greaterThan(0.001)), () => {
        Loop(9, ({ i }) => {
          const fi = i.toFloat();
          const row = floor(fi.div(3.0));
          const col = fi.sub(row.mul(3.0));
          const offset = vec2(col.sub(1.0), row.sub(1.0)).mul(tileStep);
          const sUv = clamp(
            baseUv.add(offset),
            vec2(0.0005, 0.0005),
            vec2(0.9995, 0.9995),
          );
          const v = tileMaxTex.sample(sUv).xy;
          const sq = dot(v, v);
          If(sq.greaterThan(maxSq), () => {
            maxVel.assign(v);
            maxSq.assign(sq);
          });
        });
      });

      return vec4(maxVel, 0.0, 1.0);
    });

    const neighborMaxTex = convertToTexture(buildNeighborMax(), TILE_W, TILE_H, {
      type: THREE.HalfFloatType,
    });
    neighborMaxTex.value.minFilter = THREE.NearestFilter;
    neighborMaxTex.value.magFilter = THREE.NearestFilter;
    neighborMaxTex.value.generateMipmaps = false;
    this.rttDisposables.push(neighborMaxTex);

    // ==================== Pass 3: Dual-Branch AAA Reconstruction ====================
    const applyMotionBlur = Fn(() => {
      const baseUv = uv();
      const centerColor = scenePassColor.sample(baseUv);
      const result = vec4(centerColor).toVar();

      If(this.uMotionBlurEnabled.greaterThan(0.5).and(this.uShutterScale.greaterThan(0.001)), () => {
        const centerVelSample = scenePassVelocity.sample(baseUv);
        const centerWheelId = centerVelSample.z;
        const centerIsWheel = centerVelSample.w;
        const rawDepthCenter = scenePassDepth.sample(baseUv).r;
        const zCenter = perspectiveDepthToViewZ(
          rawDepthCenter,
          this.uCameraNear,
          this.uCameraFar,
        ).negate();

        // Temporal Interleaved Gradient Noise (Jimenez 2014)
        const pix = baseUv.mul(screenSize);
        const ign = fract(
          interleavedGradientNoise(pix).add(this.uJitterPhase),
        );

        // Determine if pixel is either:
        //  (1) directly on a spinning wheel mesh (centerIsWheel > 0.5), OR
        //  (2) stationary inside a spinning wheel's inner rim cavity (brake caliper / inner barrel)
        //      so spinning spokes blur seamlessly across the caliper in front of it!
        const activeWheelId = float(0.0).toVar();
        const isCaliperCavity = float(0.0).toVar();
        const wHub = vec3(0.0, 0.0, 0.0).toVar();
        const wAxis = vec3(1.0, 0.0, 0.0).toVar();
        const wArc = float(0.0).toVar();
        const viewPos = getViewPosition(baseUv, rawDepthCenter, this.uProjInverse).toVar();

        If(centerIsWheel.greaterThan(0.5), () => {
          activeWheelId.assign(centerWheelId);
          If(centerWheelId.lessThan(1.5), () => {
            wHub.assign(this.uWheelHub0);
            wAxis.assign(this.uWheelAxis0);
            wArc.assign(this.uWheelArc0);
          })
            .ElseIf(centerWheelId.lessThan(2.5), () => {
              wHub.assign(this.uWheelHub1);
              wAxis.assign(this.uWheelAxis1);
              wArc.assign(this.uWheelArc1);
            })
            .ElseIf(centerWheelId.lessThan(3.5), () => {
              wHub.assign(this.uWheelHub2);
              wAxis.assign(this.uWheelAxis2);
              wArc.assign(this.uWheelArc2);
            })
            .Else(() => {
              wHub.assign(this.uWheelHub3);
              wAxis.assign(this.uWheelAxis3);
              wArc.assign(this.uWheelArc3);
            });
        }).Else(() => {
          // Check if non-wheel pixel is physically inside one of the 4 inner rim openings
          // (r < 0.242m, |axial| < 0.155m -> strictly inside rim lip, never hits fender/body)
          const testRimCavity = (
            idVal: number,
            hubU: typeof this.uWheelHub0,
            axisU: typeof this.uWheelAxis0,
            arcU: typeof this.uWheelArc0,
          ) => {
            If(activeWheelId.lessThan(0.5).and(abs(arcU).greaterThan(0.04)), () => {
              const rel = viewPos.sub(hubU);
              const axial = dot(rel, axisU);
              const radial = length(rel.sub(axisU.mul(axial)));
              If(radial.lessThan(0.242).and(abs(axial).lessThan(0.155)), () => {
                activeWheelId.assign(float(idVal));
                isCaliperCavity.assign(float(1.0));
                wHub.assign(hubU);
                wAxis.assign(axisU);
                wArc.assign(arcU);
              });
            });
          };
          testRimCavity(1.0, this.uWheelHub0, this.uWheelAxis0, this.uWheelArc0);
          testRimCavity(2.0, this.uWheelHub1, this.uWheelAxis1, this.uWheelArc1);
          testRimCavity(3.0, this.uWheelHub2, this.uWheelAxis2, this.uWheelArc2);
          testRimCavity(4.0, this.uWheelHub3, this.uWheelAxis3, this.uWheelArc3);
        });

        // ------------------------------------------------------------------
        // BRANCH A: True 3D Rodrigues Curved-Arc Rotational Shutter Integration
        // ------------------------------------------------------------------
        If(activeWheelId.greaterThan(0.5), () => {
          const hubVelUv = decodeVel(centerVelSample.xy);
          const hubSpeedSq = dot(hubVelUv, hubVelUv);
          const absArc = abs(wArc);

          If(absArc.greaterThan(0.015).or(hubSpeedSq.greaterThan(2.5e-7)), () => {
            const r0 = viewPos.sub(wHub);
            const axialComp = dot(r0, wAxis);
            const radialDist = length(r0.sub(wAxis.mul(axialComp)));
            const isInsideRimZone = radialDist.lessThan(0.256);

            // High-density 24-tap curved-arc shutter integration (~3° angular step at top speed)
            const wheelSamples = clamp(this.uMotionBlurSamples.mul(2.0), float(12.0), float(24.0));
            const accumCol = vec4(0.0, 0.0, 0.0, 0.0).toVar();
            const accumWeight = float(0.0).toVar();

            Loop(24, ({ i }) => {
              If(i.toFloat().greaterThanEqual(wheelSamples), () => {
                Break();
              });

              const t = i.toFloat().add(ign).div(wheelSamples).sub(0.5);
              const alpha = t.mul(wArc);
              const cA = cos(alpha);
              const sA = sin(alpha);

              // Exact 3D Rodrigues rotation of r0 around unit spin axis wAxis in Camera View Space
              const rRot = r0
                .mul(cA)
                .add(cross(wAxis, r0).mul(sA))
                .add(wAxis.mul(axialComp).mul(float(1.0).sub(cA)));

              const rotViewPos = wHub.add(rRot);
              const projUv = getScreenPosition(rotViewPos, this.uProjMatrix);
              const sampleUv = clamp(
                projUv.add(hubVelUv.mul(t)),
                vec2(0.001, 0.001),
                vec2(0.999, 0.999),
              );

              const sCol = scenePassColor.sample(sampleUv);
              const sVel = scenePassVelocity.sample(sampleUv);
              const sDepth = scenePassDepth.sample(sampleUv).r;
              const zSample = perspectiveDepthToViewZ(
                sDepth,
                this.uCameraNear,
                this.uCameraFar,
              ).negate();

              const sameWheel = sVel.w
                .greaterThan(0.5)
                .and(abs(sVel.z.sub(activeWheelId)).lessThan(0.25));
              // Smooth optical shutter curve (gentle taper at shutter edges, zero box ringing)
              const shutterW = float(1.0).sub(abs(t).mul(0.45));

              If(isCaliperCavity.greaterThan(0.5), () => {
                // Stationary caliper/inner-barrel pixel: accept spinning spokes sweeping IN FRONT,
                // keep crisp stationary caliper color where no spoke covers it at angle alpha.
                If(sameWheel.and(zSample.lessThan(zCenter.add(0.015))), () => {
                  accumCol.addAssign(sCol.mul(shutterW));
                }).Else(() => {
                  accumCol.addAssign(centerColor.mul(shutterW));
                });
                accumWeight.addAssign(shutterW);
              }).Else(() => {
                // Spinning wheel mesh pixel (spoke, rim lip, tire, brake disc):
                // Accept same-wheel samples anywhere, plus behind-spoke cavity/caliper samples
                // strictly inside the rim opening (never accept fender arch in front!).
                const behindSpokeGap = isInsideRimZone.and(
                  zSample.greaterThan(zCenter.sub(0.025)),
                );
                If(sameWheel.or(behindSpokeGap), () => {
                  accumCol.addAssign(sCol.mul(shutterW));
                  accumWeight.addAssign(shutterW);
                });
              });
            });

            If(accumWeight.greaterThan(1e-4), () => {
              result.assign(accumCol.div(accumWeight));
            });
          });
        }).Else(() => {
          // ------------------------------------------------------------------
          // BRANCH B: AAA Jimenez/McGuire Dual-Direction Tile Vector-Map Blur
          // ------------------------------------------------------------------
          const centerVel = decodeVel(centerVelSample.xy);
          const centerSpeed = length(centerVel);

          // Tiny per-pixel IGN jitter on tile lookup removes any 15px tile boundary seam
          const ign2 = fract(ign.mul(1.61803398875));
          const tileLookupUv = clamp(
            baseUv.add(vec2(ign.sub(0.5), ign2.sub(0.5)).mul(tileStep).mul(0.5)),
            vec2(0.0005, 0.0005),
            vec2(0.9995, 0.9995),
          );
          const tileVel = neighborMaxTex.sample(tileLookupUv).xy;
          const tileSpeedSq = dot(tileVel, tileVel);

          // Skip below ~0.35px of screen motion so static elements remain 100% razor sharp
          If(tileSpeedSq.greaterThan(2.0e-7), () => {
            const tileSpeed = tileSpeedSq.sqrt();

            // Scale physical depth separation down to 1.5 cm for close-range cockpit geometry
            // (steering wheel 0.38m, dash 0.55m, A-pillar 0.70m) while staying robust at distance
            const softZ = clamp(zCenter.mul(0.02), float(0.015), float(0.45));

            // Allow up to 24 jittered taps for silky long peripheral streaks at 250+ km/h
            const fSamples = clamp(this.uMotionBlurSamples.mul(1.5), float(8.0), float(24.0));

            // Physical velocity-scaled center weight (McGuire 2012):
            //   - Stationary cabin/chassis (centerSpeed ~ 0): strong anchor (~1.6) -> razor sharp
            //   - Fast moving road/curbs (centerSpeed >> 0): ~1 tap's weight (~0.08) -> zero crisp ghosting
            const centerAnchor = clamp(
              float(0.0014).div(max(centerSpeed, float(0.0008))),
              float(0.08),
              float(1.65),
            );
            const accumCol = vec4(centerColor.mul(centerAnchor)).toVar();
            const accumWeight = float(centerAnchor).toVar();

            const hasCenterDir = centerSpeed.greaterThan(0.0012);

            Loop(24, ({ i }) => {
              If(i.toFloat().greaterThanEqual(fSamples), () => {
                Break();
              });

              const fi = i.toFloat();
              const t = fi.add(ign).div(fSamples).sub(0.5);

              // Dual-direction sampling (Jimenez 2014): alternate between NeighborMax
              // dominant velocity (even taps) and pixel's own velocity (odd taps) so
              // crossing foreground & background motions both reconstruct cleanly.
              const isOdd = fract(fi.mul(0.5)).greaterThan(0.25);
              const dirVel = vec2(tileVel).toVar();
              const dirSpeed = float(tileSpeed).toVar();
              If(isOdd.and(hasCenterDir), () => {
                dirVel.assign(centerVel);
                dirSpeed.assign(centerSpeed);
              });

              const sampleUv = clamp(
                baseUv.add(dirVel.mul(t)),
                vec2(0.001, 0.001),
                vec2(0.999, 0.999),
              );

              const sampleCol = scenePassColor.sample(sampleUv);
              const sampleVelRaw = scenePassVelocity.sample(sampleUv);
              const sampleVel = decodeVel(sampleVelRaw.xy);
              const sampleSpeed = length(sampleVel);
              const rawDepthSample = scenePassDepth.sample(sampleUv).r;
              const zSample = perspectiveDepthToViewZ(
                rawDepthSample,
                this.uCameraNear,
                this.uCameraFar,
              ).negate();

              const distUv = abs(t).mul(dirSpeed);

              // McGuire 2012 soft depth classification + cone/cylinder reach functions
              const sampleInFront = clamp(
                float(1.0).sub(zSample.sub(zCenter).div(softZ)),
                0.0,
                1.0,
              );
              const centerInFront = clamp(
                float(1.0).sub(zCenter.sub(zSample).div(softZ)),
                0.0,
                1.0,
              );

              // Cone falloff: can sample's motion reach center pixel? / can center's motion reach sample?
              const fgCone = clamp(
                float(1.0).sub(distUv.div(max(sampleSpeed.mul(0.52), float(1e-5)))),
                0.0,
                1.0,
              );
              const bgCone = clamp(
                float(1.0).sub(distUv.div(max(centerSpeed.mul(0.52), float(1e-5)))),
                0.0,
                1.0,
              );

              // Cylinder overlap: both surfaces moving fast at similar depth (e.g. road asphalt)
              const cylSample = clamp(
                float(1.0).sub(
                  distUv.sub(sampleSpeed.mul(0.48)).div(max(sampleSpeed.mul(0.08), float(1e-5))),
                ),
                0.0,
                1.0,
              );
              const cylCenter = clamp(
                float(1.0).sub(
                  distUv.sub(centerSpeed.mul(0.48)).div(max(centerSpeed.mul(0.08), float(1e-5))),
                ),
                0.0,
                1.0,
              );
              const sameDepth = clamp(
                float(1.0).sub(abs(zSample.sub(zCenter)).div(softZ)),
                0.0,
                1.0,
              );
              const coMoving = sameDepth.mul(cylSample).mul(cylCenter);

              // Real-life rotary cinema shutter transmission window (flat energy-conserving top
              // with soft feathered optical roll-off at the very ends of the exposure)
              const shutterCurve = clamp(float(1.22).sub(abs(t).mul(0.85)), 0.35, 1.0);
              const weight = max(
                sampleInFront.mul(fgCone),
                max(centerInFront.mul(bgCone), coMoving),
              ).mul(shutterCurve);

              accumCol.addAssign(sampleCol.mul(weight));
              accumWeight.addAssign(weight);
            });

            result.assign(accumCol.div(max(accumWeight, float(1e-4))));
          });
        });
      });

      return result;
    });
    const blurredColor = applyMotionBlur();

    // ==================== Pass 4: Pure-TSL WebGPU Horizon GTAO (640x360 HalfFloat + Bilateral Filter) ====================
    // Built natively in TSL without discard or implicit derivatives so WGSL uniform control flow validates cleanly.
    const GTAO_W = 640;
    const GTAO_H = 360;
    const gtaoTexel = vec2(1.0 / GTAO_W, 1.0 / GTAO_H);

    const buildRawGtao = Fn(() => {
      const baseUv = uv();
      const dC = scenePassDepth.sample(baseUv).r;
      const vC = getViewPosition(baseUv, dC, this.uProjInverse);
      const zC = vC.z.negate();
      const aoOut = float(1.0).toVar();

      If(
        this.uGtaoEnabled
          .greaterThan(0.5)
          .and(dC.lessThan(0.9996))
          .and(zC.lessThan(115.0)),
        () => {
          // Edge-preserving view-space normal reconstruction from 4 adjacent depth samples
          const uvR = clamp(baseUv.add(vec2(gtaoTexel.x, 0.0)), vec2(0.001), vec2(0.999));
          const uvL = clamp(baseUv.sub(vec2(gtaoTexel.x, 0.0)), vec2(0.001), vec2(0.999));
          const uvU = clamp(baseUv.add(vec2(0.0, gtaoTexel.y)), vec2(0.001), vec2(0.999));
          const uvD = clamp(baseUv.sub(vec2(0.0, gtaoTexel.y)), vec2(0.001), vec2(0.999));

          const pR = getViewPosition(uvR, scenePassDepth.sample(uvR).r, this.uProjInverse);
          const pL = getViewPosition(uvL, scenePassDepth.sample(uvL).r, this.uProjInverse);
          const pU = getViewPosition(uvU, scenePassDepth.sample(uvU).r, this.uProjInverse);
          const pD = getViewPosition(uvD, scenePassDepth.sample(uvD).r, this.uProjInverse);

          const dxR = pR.sub(vC);
          const dxL = vC.sub(pL);
          const dx = abs(dxR.z).lessThan(abs(dxL.z)).select(dxR, dxL);

          const dyU = pU.sub(vC);
          const dyD = vC.sub(pD);
          const dy = abs(dyU.z).lessThan(abs(dyD.z)).select(dyU, dyD);

          const rawN = cross(dx, dy);
          const nLen = max(length(rawN), float(1e-5));
          const nCand = rawN.div(nLen);
          const viewDir = vC.negate().div(max(length(vC), float(1e-5)));
          // Ensure reconstructed normal always faces the camera regardless of UV orientation
          const nView = dot(nCand, viewDir).lessThan(0.0).select(nCand.negate(), nCand);

          // Orthonormal tangent frame around viewDir for 3D hemisphere sampling
          const upRef = abs(viewDir.y).lessThan(0.92).select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0));
          const t1Raw = cross(upRef, viewDir);
          const t1 = t1Raw.div(max(length(t1Raw), float(1e-5)));
          const t2 = cross(viewDir, t1);

          const ign = interleavedGradientNoise(baseUv.mul(vec2(GTAO_W, GTAO_H)));
          const occSum = float(0.0).toVar();
          const radius = max(this.uGtaoRadius, float(0.15));

          // 12-tap golden-angle spiral projected physically in 3D view space
          Loop(12, ({ i }) => {
            const fi = i.toFloat();
            const frac = fi.add(0.5).div(12.0);
            const angle = fi.mul(2.39996323).add(ign.mul(6.2831853));
            const rWorld = radius.mul(frac.mul(0.86).add(0.14));

            const sampleView = vC
              .add(t1.mul(cos(angle).mul(rWorld)))
              .add(t2.mul(sin(angle).mul(rWorld)));
            const sUv = clamp(
              getScreenPosition(sampleView, this.uProjMatrix),
              vec2(0.001),
              vec2(0.999),
            );
            const sDepth = scenePassDepth.sample(sUv).r;
            const pSample = getViewPosition(sUv, sDepth, this.uProjInverse);

            const delta = pSample.sub(vC);
            const dist = max(length(delta), float(1e-4));
            const dir = delta.div(dist);

            // Cosine elevation above surface tangent plane with 0.07 flat-plane bias
            const cosH = max(dot(nView, dir).sub(0.07), float(0.0));
            const rangeFalloff = smoothstep(radius.mul(1.85), radius.mul(0.12), dist);
            occSum.addAssign(cosH.mul(rangeFalloff));
          });

          const rawAo = clamp(float(1.0).sub(occSum.div(12.0).mul(1.95)), float(0.08), float(1.0));
          aoOut.assign(rawAo);
        },
      );

      return vec4(aoOut, zC, 0.0, 1.0);
    });

    const rawGtaoTex = convertToTexture(buildRawGtao(), GTAO_W, GTAO_H, {
      type: THREE.HalfFloatType,
    });
    rawGtaoTex.value.minFilter = THREE.LinearFilter;
    rawGtaoTex.value.magFilter = THREE.LinearFilter;
    rawGtaoTex.value.generateMipmaps = false;
    this.rttDisposables.push(rawGtaoTex);

    const rawDepthPx = scenePassDepth.sample(screenUV).r;
    const isGeometry = float(1.0).sub(smoothstep(float(0.9996), float(0.99995), rawDepthPx));
    const viewZ = perspectiveDepthToViewZ(rawDepthPx, this.uCameraNear, this.uCameraFar).negate();

    // Depth-aware 5-tap bilateral upsample eliminates IGN grain while preserving crisp vehicle silhouettes
    const filterGtao = Fn(() => {
      const cUv = screenUV;
      const s0 = rawGtaoTex.sample(cUv);
      const s1 = rawGtaoTex.sample(clamp(cUv.add(vec2(gtaoTexel.x.mul(1.35), 0.0)), vec2(0.001), vec2(0.999)));
      const s2 = rawGtaoTex.sample(clamp(cUv.sub(vec2(gtaoTexel.x.mul(1.35), 0.0)), vec2(0.001), vec2(0.999)));
      const s3 = rawGtaoTex.sample(clamp(cUv.add(vec2(0.0, gtaoTexel.y.mul(1.35))), vec2(0.001), vec2(0.999)));
      const s4 = rawGtaoTex.sample(clamp(cUv.sub(vec2(0.0, gtaoTexel.y.mul(1.35))), vec2(0.001), vec2(0.999)));

      const invZScale = float(1.0).div(max(viewZ.mul(0.08), float(0.18)));
      const w0 = float(1.0);
      const w1 = exp(abs(s1.g.sub(viewZ)).mul(invZScale).negate()).mul(0.75);
      const w2 = exp(abs(s2.g.sub(viewZ)).mul(invZScale).negate()).mul(0.75);
      const w3 = exp(abs(s3.g.sub(viewZ)).mul(invZScale).negate()).mul(0.75);
      const w4 = exp(abs(s4.g.sub(viewZ)).mul(invZScale).negate()).mul(0.75);

      const sumAo = s0.r.mul(w0).add(s1.r.mul(w1)).add(s2.r.mul(w2)).add(s3.r.mul(w3)).add(s4.r.mul(w4));
      const sumW = w0.add(w1).add(w2).add(w3).add(w4);
      return clamp(sumAo.div(max(sumW, float(1e-4))), float(0.08), float(1.0));
    });

    // Apply WebGPU GTAO cleanly on vehicle, curbs, suspension obstacles & 3D ruts (fade gently past 55m, never sky)
    const aoRaw = filterGtao();
    const aoDistFade = float(1.0).sub(smoothstep(float(48.0), float(115.0), viewZ));
    const aoShaped = pow(max(aoRaw, float(0.02)), max(this.uGtaoIntensity, float(0.05)));
    const aoFactor = mix(float(1.0), aoShaped, this.uGtaoEnabled.mul(isGeometry).mul(aoDistFade));

    // Distance-based physical aerial perspective scattering for crisp alpine mountain depth
    const hazeAmt = clamp(
      float(1.0).sub(exp(viewZ.negate().mul(0.00095))).mul(this.uAerialHazeStrength).mul(isGeometry),
      0.0,
      0.68,
    );
    const aoLitRgb = blurredColor.rgb.mul(aoFactor);
    const hazedRgb = mix(aoLitRgb, this.uHazeColor, hazeAmt);
    const preBloomColor = vec4(hazedRgb, blurredColor.a);

    const bloomPass = bloom(preBloomColor, 0.28, 0.48, 1.15);
    this.bloomNode = bloomPass;

    // Subtle cinematic radial vignette in TSL
    const centered = screenUV.sub(vec2(0.5, 0.5)).mul(vec2(1.0, 0.92));
    const distSq = centered.dot(centered);
    const vig = clamp(float(1.0).sub(distSq.mul(this.uVignetteStrength).mul(1.85)), 0.35, 1.0);

    // Additive HDR bloom + subtle filmic saturation & contrast grade before AgX/ACES tone mapping
    const combinedHdr = max(
      hazedRgb.add(bloomPass.rgb.mul(this.uBloomEnabled)).mul(vig),
      vec3(0.0),
    );
    const satGraded = max(saturation(combinedHdr, this.uSaturation), vec3(0.0));
    const safeSat = max(satGraded, vec3(1e-4));
    const contrastGraded = vec3(
      pow(safeSat.r, this.uContrast),
      pow(safeSat.g, this.uContrast),
      pow(safeSat.b, this.uContrast),
    );
    this.pipeline.outputNode = vec4(contrastGraded, blurredColor.a);
    this.pipeline.needsUpdate = true;
  }

  public setCamera(camera: THREE.Camera): void {
    if (this.activeCamera === camera) return;
    this.rebuildPipeline(camera);
  }

  public applyEnvironment(params: WorldEnvironmentParams): void {
    const nextToneMapping =
      params.toneMapping === 'ACESFilmic'
        ? THREE.ACESFilmicToneMapping
        : THREE.AgXToneMapping;
    if (this.renderer.toneMapping !== nextToneMapping) {
      this.renderer.toneMapping = nextToneMapping;
    }
    this.renderer.toneMappingExposure = params.exposure;

    if (this.renderer.shadowMap.enabled !== params.shadowsEnabled) {
      this.renderer.shadowMap.enabled = params.shadowsEnabled;
    }
    const nextShadowType =
      params.shadowType === 'PCF'
        ? THREE.PCFShadowMap
        : params.shadowType === 'Basic'
          ? THREE.BasicShadowMap
          : params.shadowType === 'VSM'
            ? THREE.VSMShadowMap
            : THREE.PCFSoftShadowMap;
    if (this.renderer.shadowMap.type !== nextShadowType) {
      this.renderer.shadowMap.type = nextShadowType;
    }

    this.uBloomEnabled.value = params.bloomEnabled ? 1.0 : 0.0;
    if (this.bloomNode) {
      this.bloomNode.strength.value = params.bloomStrength;
      this.bloomNode.radius.value = params.bloomRadius;
      this.bloomNode.threshold.value = params.bloomThreshold;
    }

    this.uVignetteStrength.value = params.vignetteStrength;
    this.uGtaoEnabled.value = params.gtaoEnabled ? 1.0 : 0.0;
    this.uGtaoIntensity.value = Math.max(0.05, Math.min(2.4, params.gtaoIntensity));
    this.uGtaoRadius.value = Math.max(0.15, Math.min(2.5, params.gtaoRadius));
    this.uAerialHazeStrength.value = Math.max(0.0, Math.min(1.0, params.aerialHazeStrength));
    this.uContrast.value = Math.max(0.85, Math.min(1.25, params.contrast));
    this.uSaturation.value = Math.max(0.6, Math.min(1.5, params.saturation));
    this.uMotionBlurEnabled.value = params.motionBlurEnabled ? 1.0 : 0.0;
    this.uMotionBlurStrength.value = params.motionBlurStrength;
    this.uMotionBlurSamples.value = Math.max(4, Math.min(16, Math.round(params.motionBlurSamples)));
  }

  public getShadingMode(): ShadingMode {
    return this.shadingMode;
  }

  public setShadingMode(mode: ShadingMode): void {
    if (this.shadingMode === mode) return;
    this.restoreOriginalMaterials();
    this.shadingMode = mode;

    if (mode === 'lit') {
      EngineLogger.info('Viewport', 'Shading mode: Lit');
      return;
    }

    this.scene.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      if (mesh.userData.isEditorHelper || !mesh.material) return;
      if (this.isInsideHelper(mesh)) return;

      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      this.savedMaterials.set(mesh, {
        material: mesh.material,
      });

      if (mode === 'wireframe') {
        mesh.material = this.wireframeDebugMaterial;
      } else if (mode === 'normals') {
        mesh.material = this.normalDebugMaterial;
      } else if (mode === 'unlit') {
        let unlitMat = this.unlitCache.get(mesh);
        if (!unlitMat) {
          const first = mats[0] as THREE.MeshStandardMaterial;
          const baseColor = first?.color ? first.color.clone() : new THREE.Color('#777c85');
          unlitMat = new THREE.MeshBasicNodeMaterial({ color: baseColor });
          this.unlitCache.set(mesh, unlitMat);
        }
        mesh.material = unlitMat;
      }
    });

    EngineLogger.info('Viewport', `Shading mode: ${mode[0].toUpperCase() + mode.slice(1)}`);
  }

  private isInsideHelper(obj: THREE.Object3D): boolean {
    let cursor: THREE.Object3D | null = obj;
    while (cursor) {
      if (cursor.userData?.isEditorHelper) return true;
      cursor = cursor.parent;
    }
    return false;
  }

  public restoreOriginalMaterials(): void {
    for (const [mesh, saved] of this.savedMaterials.entries()) {
      mesh.material = saved.material;
    }
    this.savedMaterials.clear();
  }

  public refreshShadingMode(): void {
    if (this.shadingMode === 'lit') return;
    const mode = this.shadingMode;
    this.shadingMode = 'lit';
    this.setShadingMode(mode);
  }

  public render(): void {
    this.pipeline.render();
  }

  public dispose(): void {
    this.disposeRttTargets();
    this.restoreOriginalMaterials();
    this.wireframeDebugMaterial.dispose();
    this.normalDebugMaterial.dispose();
    for (const mat of this.unlitCache.values()) {
      mat.dispose();
    }
    this.unlitCache.clear();
    const p = this.pipeline as unknown as { dispose?: () => void };
    p.dispose?.();
  }
}
