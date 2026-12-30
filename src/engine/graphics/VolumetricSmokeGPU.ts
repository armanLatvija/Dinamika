import * as THREE from 'three/webgpu';
import {
  Discard,
  Fn,
  If,
  cameraFar,
  cameraNear,
  cameraPosition,
  cameraWorldMatrix,
  clamp as tslClamp,
  cos,
  dot,
  exp,
  float,
  instanceIndex,
  interleavedGradientNoise,
  length,
  max,
  min,
  mix,
  mrt,
  normalize,
  perspectiveDepthToViewZ,
  positionLocal,
  positionView,
  pow,
  screenCoordinate,
  select,
  sin,
  smoothstep,
  sqrt,
  storage,
  transformDirection,
  uint,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
  viewportDepthTexture,
} from 'three/tsl';
import type ComputeNode from 'three/src/nodes/gpgpu/ComputeNode.js';
import { clamp } from '../physics/PhysicsMath';
import type { SmokeQuality } from '../core/types';
import { dualLobeHG, valueNoise3D } from './TSLNoise';

export interface SmokeSpawnParams {
  x: number;
  y: number;
  z: number;
  radius: number;
  vx: number;
  vy: number;
  vz: number;
  life: number;
  temp: number; // >0 buoyant hot tire smoke, <0 heavy wet mist
  opacity: number;
  r: number;
  g: number;
  b: number;
  heatTint: number; // 0..1 thermal whiteness / scatter boost
  groundY: number;
  spinRate?: number;
}

export interface VehicleWakeParams {
  active: boolean;
  posX: number;
  posY: number;
  posZ: number;
  fwdX: number;
  fwdY: number;
  fwdZ: number;
  rightX: number;
  rightY: number;
  rightZ: number;
  upX: number;
  upY: number;
  upZ: number;
  velX: number;
  velY: number;
  velZ: number;
  speedMs: number;
}

interface SmokeQualitySpec {
  maxParticles: number;
  emissionScale: number;
}

const SMOKE_QUALITY_SPECS: Record<SmokeQuality, SmokeQualitySpec> = {
  low: { maxParticles: 640, emissionScale: 0.72 },
  medium: { maxParticles: 1280, emissionScale: 1.0 },
  high: { maxParticles: 2048, emissionScale: 1.25 },
  ultra: { maxParticles: 3072, emissionScale: 1.5 },
};

const MAX_SPAWNS_PER_FRAME = 160;
const WORKGROUP_SIZE = 64;

/**
 * WebGPU Compute-Simulated Volumetric Tire Smoke System with 3-Tier Camera-Distance LOD.
 *
 * - **GPU Storage Buffers + WGSL Compute Passes**:
 *   1. `emitCompute`: copies newly spawned wheel/wake particles from a tiny staging buffer
 *      directly into the main GPU ring-buffer storage arrays (zero CPU readback, zero full-buffer upload).
 *   2. `simCompute`: advances all live particles on the GPU with divergence-free 3D curl-noise
 *      turbulence, car aerodynamic wake / rear diffuser wrap & trailing vortices, aerodynamic drag,
 *      cooling thermal buoyancy, ground-plane deflection, spin, and non-linear expansion.
 * - **Volumetric Lighting & Depth Softness**:
 *   - Depth-buffer soft-particle fading via `viewportDepthTexture()` so smoke never clips harshly
 *     against asphalt, curbs, or car bodywork.
 *   - Dual-lobe Henyey-Greenstein sun forward-scattering, directional noise-offset self-shadowing
 *     (darker undersides, bright sunlit rims), and ambient sky/ground bounce.
 * - **Camera-Distance LOD**:
 *   - Near (< 20m): full 3-octave animated 3D noise wisps, directional self-shadowing, crisp backlit rims.
 *   - Mid (20m–70m): smoothstep blend down of noise octaves & volumetric shading (zero popping).
 *   - Far (> 70m): lightweight single-pass soft billboards + deterministic overdraw culling (~60%)
 *     while boosting macro cluster survivors to preserve the plume silhouette.
 */
export class VolumetricSmokeGPU {
  public readonly group = new THREE.Group();

  private quality: SmokeQuality = 'medium';
  private maxParticles = SMOKE_QUALITY_SPECS.medium.maxParticles;
  private enabled = true;
  private castShadows = true;

  // Ring-buffer write cursor & active lifetime tracker for 0.00 ms zero-idle sleep
  private ringCursor = 0;
  private pendingSpawns = 0;
  private awakeTimerSec = 0;
  private elapsedTime = 0;

  // Main GPU particle storage attributes (vec4-aligned for WGSL array<vec4<f32>>)
  private posRadiusAttr!: THREE.StorageBufferAttribute;
  private velAgeAttr!: THREE.StorageBufferAttribute;
  private lifeTempOpRotAttr!: THREE.StorageBufferAttribute;
  private colorHeatAttr!: THREE.StorageBufferAttribute;
  private seedSpinPhaseGndAttr!: THREE.StorageBufferAttribute;

  // Small CPU->GPU staging buffers for per-frame particle spawning
  private spawnSlotArr!: Float32Array;
  private spawnPosRadiusArr!: Float32Array;
  private spawnVelAgeArr!: Float32Array;
  private spawnLifeTempOpRotArr!: Float32Array;
  private spawnColorHeatArr!: Float32Array;
  private spawnSeedSpinPhaseGndArr!: Float32Array;

  private spawnSlotAttr!: THREE.StorageBufferAttribute;
  private spawnPosRadiusAttr!: THREE.StorageBufferAttribute;
  private spawnVelAgeAttr!: THREE.StorageBufferAttribute;
  private spawnLifeTempOpRotAttr!: THREE.StorageBufferAttribute;
  private spawnColorHeatAttr!: THREE.StorageBufferAttribute;
  private spawnSeedSpinPhaseGndAttr!: THREE.StorageBufferAttribute;

  // Compute nodes
  private emitCompute: ComputeNode | null = null;
  private simCompute: ComputeNode | null = null;
  private clearCompute: ComputeNode | null = null;
  private needsGpuClear = false;

  // Render mesh
  private quadGeo: THREE.InstancedBufferGeometry | null = null;
  private smokeMat: THREE.MeshBasicNodeMaterial | null = null;
  private smokeMesh: THREE.Mesh | null = null;

  // Simulation & lighting uniforms
  private readonly uDt = uniform(0.016);
  private readonly uTime = uniform(0.0);
  private readonly uSpawnCount = uniform(0);
  private readonly uSunDir = uniform(new THREE.Vector3(0.4, 0.7, 0.4).normalize());
  private readonly uDensityScale = uniform(1.0);
  private readonly uShadowDensityScale = uniform(1.0);

  // Primary vehicle aerodynamic wake uniforms (for rear bodywork / diffuser wrap)
  private readonly uWakeActive = uniform(0.0);
  private readonly uCarPos = uniform(new THREE.Vector3());
  private readonly uCarFwd = uniform(new THREE.Vector3(0, 0, 1));
  private readonly uCarRight = uniform(new THREE.Vector3(1, 0, 0));
  private readonly uCarUp = uniform(new THREE.Vector3(0, 1, 0));
  private readonly uCarVel = uniform(new THREE.Vector3());
  private readonly uCarSpeed = uniform(0.0);

  constructor(initialQuality: SmokeQuality = 'medium') {
    this.group.name = '__VolumetricSmokeGPU__';
    this.rebuildBuffers(initialQuality);
  }

  public getEmissionScale(): number {
    return (SMOKE_QUALITY_SPECS[this.quality] ?? SMOKE_QUALITY_SPECS.medium).emissionScale;
  }

  public isAwake(): boolean {
    return this.awakeTimerSec > 0.001 || this.pendingSpawns > 0;
  }

  public setSettings(
    enabled: boolean,
    quality: SmokeQuality,
    density: number,
    castShadows: boolean,
  ): void {
    this.enabled = enabled;
    this.castShadows = castShadows;
    const dens = clamp(density, 0.2, 2.5);
    this.uDensityScale.value = dens;
    this.uShadowDensityScale.value = dens * (castShadows ? 1.0 : 0.0);

    if (quality !== this.quality) {
      this.rebuildBuffers(quality);
    }

    if (this.smokeMesh) {
      this.smokeMesh.castShadow = castShadows;
      this.smokeMesh.visible = this.enabled && this.isAwake();
    }
    this.group.visible = this.enabled;
  }

  public clear(): void {
    this.pendingSpawns = 0;
    this.ringCursor = 0;
    this.awakeTimerSec = 0;
    this.needsGpuClear = true;
    if (this.smokeMesh) {
      this.smokeMesh.visible = false;
    }
  }

  public updateVehicleWake(wake: VehicleWakeParams | null): void {
    if (!wake || !wake.active) {
      this.uWakeActive.value = 0.0;
      this.uCarSpeed.value = 0.0;
      return;
    }
    this.uWakeActive.value = 1.0;
    this.uCarPos.value.set(wake.posX, wake.posY, wake.posZ);
    this.uCarFwd.value.set(wake.fwdX, wake.fwdY, wake.fwdZ);
    this.uCarRight.value.set(wake.rightX, wake.rightY, wake.rightZ);
    this.uCarUp.value.set(wake.upX, wake.upY, wake.upZ);
    this.uCarVel.value.set(wake.velX, wake.velY, wake.velZ);
    this.uCarSpeed.value = wake.speedMs;
  }

  /**
   * Stages a smoke particle for GPU insertion in the upcoming WGSL `emitCompute` pass.
   */
  public queueSpawn(p: SmokeSpawnParams): void {
    if (!this.enabled || this.pendingSpawns >= MAX_SPAWNS_PER_FRAME) return;

    const slot = this.ringCursor;
    this.ringCursor = (this.ringCursor + 1) % this.maxParticles;

    const idx = this.pendingSpawns;
    this.pendingSpawns++;
    const i4 = idx * 4;

    this.spawnSlotArr[idx] = slot;

    this.spawnPosRadiusArr[i4] = p.x;
    this.spawnPosRadiusArr[i4 + 1] = p.y;
    this.spawnPosRadiusArr[i4 + 2] = p.z;
    this.spawnPosRadiusArr[i4 + 3] = p.radius;

    this.spawnVelAgeArr[i4] = p.vx;
    this.spawnVelAgeArr[i4 + 1] = p.vy;
    this.spawnVelAgeArr[i4 + 2] = p.vz;
    this.spawnVelAgeArr[i4 + 3] = 0.0; // age = 0

    this.spawnLifeTempOpRotArr[i4] = p.life;
    this.spawnLifeTempOpRotArr[i4 + 1] = p.temp;
    this.spawnLifeTempOpRotArr[i4 + 2] = p.opacity;
    this.spawnLifeTempOpRotArr[i4 + 3] = Math.random() * Math.PI * 2.0; // randomized initial rotation

    this.spawnColorHeatArr[i4] = p.r;
    this.spawnColorHeatArr[i4 + 1] = p.g;
    this.spawnColorHeatArr[i4 + 2] = p.b;
    this.spawnColorHeatArr[i4 + 3] = clamp(p.heatTint, 0, 1);

    const spinRate = p.spinRate ?? (Math.random() - 0.5) * 2.6;
    this.spawnSeedSpinPhaseGndArr[i4] = Math.random(); // deterministic LOD cull & variation seed
    this.spawnSeedSpinPhaseGndArr[i4 + 1] = spinRate;
    this.spawnSeedSpinPhaseGndArr[i4 + 2] = Math.random() * 64.0; // randomized 3D noise phase
    this.spawnSeedSpinPhaseGndArr[i4 + 3] = p.groundY;

    if (p.life + 0.25 > this.awakeTimerSec) {
      this.awakeTimerSec = p.life + 0.25;
    }
  }

  /**
   * Dispatches WGSL compute passes (clear / emit / simulate) on the active WebGPURenderer.
   */
  public step(
    dt: number,
    sunDirection: THREE.Vector3,
    renderer: THREE.WebGPURenderer | null,
  ): void {
    if (!this.enabled) {
      if (this.smokeMesh) this.smokeMesh.visible = false;
      this.pendingSpawns = 0;
      return;
    }

    const safeDt = clamp(dt, 0, 0.05);
    this.elapsedTime += safeDt;
    this.uDt.value = safeDt;
    this.uTime.value = this.elapsedTime;
    this.uSunDir.value.copy(sunDirection).normalize();

    const canCompute = renderer !== null && typeof renderer.compute === 'function';

    // 1. Handle explicit GPU clear (e.g. PIE Stop/Reset)
    if (this.needsGpuClear) {
      if (canCompute && this.clearCompute) {
        void renderer.compute(this.clearCompute);
      }
      this.needsGpuClear = false;
    }

    // 2. Upload tiny spawn staging buffer & dispatch WGSL emit pass if any particles spawned
    if (this.pendingSpawns > 0) {
      this.uSpawnCount.value = this.pendingSpawns;
      this.spawnSlotAttr.needsUpdate = true;
      this.spawnPosRadiusAttr.needsUpdate = true;
      this.spawnVelAgeAttr.needsUpdate = true;
      this.spawnLifeTempOpRotAttr.needsUpdate = true;
      this.spawnColorHeatAttr.needsUpdate = true;
      this.spawnSeedSpinPhaseGndAttr.needsUpdate = true;

      if (canCompute && this.emitCompute) {
        void renderer.compute(this.emitCompute);
      }
      this.pendingSpawns = 0;
    }

    // 3. Zero-idle gate: sleep at 0.00 ms GPU cost when no live smoke exists
    if (this.awakeTimerSec <= 0.001) {
      if (this.smokeMesh) this.smokeMesh.visible = false;
      return;
    }

    // 4. Advance GPU particle simulation via WGSL compute pass
    if (safeDt > 0 && canCompute && this.simCompute) {
      void renderer.compute(this.simCompute);
      this.awakeTimerSec = Math.max(0, this.awakeTimerSec - safeDt);
    }

    if (this.smokeMesh) {
      this.smokeMesh.visible = this.awakeTimerSec > 0.001;
    }
  }

  private rebuildBuffers(quality: SmokeQuality): void {
    this.disposeGpu();
    this.quality = quality;
    const spec = SMOKE_QUALITY_SPECS[quality] ?? SMOKE_QUALITY_SPECS.medium;
    this.maxParticles = spec.maxParticles;
    const n = this.maxParticles;

    this.ringCursor = 0;
    this.pendingSpawns = 0;
    this.awakeTimerSec = 0;
    this.needsGpuClear = false;

    // Main GPU storage buffers (initialized to zero -> all particles dead until emitted)
    this.posRadiusAttr = new THREE.StorageBufferAttribute(new Float32Array(n * 4), 4);
    this.velAgeAttr = new THREE.StorageBufferAttribute(new Float32Array(n * 4), 4);
    this.lifeTempOpRotAttr = new THREE.StorageBufferAttribute(new Float32Array(n * 4), 4);
    this.colorHeatAttr = new THREE.StorageBufferAttribute(new Float32Array(n * 4), 4);
    this.seedSpinPhaseGndAttr = new THREE.StorageBufferAttribute(new Float32Array(n * 4), 4);

    // Staging spawn storage buffers
    this.spawnSlotArr = new Float32Array(MAX_SPAWNS_PER_FRAME);
    this.spawnPosRadiusArr = new Float32Array(MAX_SPAWNS_PER_FRAME * 4);
    this.spawnVelAgeArr = new Float32Array(MAX_SPAWNS_PER_FRAME * 4);
    this.spawnLifeTempOpRotArr = new Float32Array(MAX_SPAWNS_PER_FRAME * 4);
    this.spawnColorHeatArr = new Float32Array(MAX_SPAWNS_PER_FRAME * 4);
    this.spawnSeedSpinPhaseGndArr = new Float32Array(MAX_SPAWNS_PER_FRAME * 4);

    this.spawnSlotAttr = new THREE.StorageBufferAttribute(this.spawnSlotArr, 1);
    this.spawnPosRadiusAttr = new THREE.StorageBufferAttribute(this.spawnPosRadiusArr, 4);
    this.spawnVelAgeAttr = new THREE.StorageBufferAttribute(this.spawnVelAgeArr, 4);
    this.spawnLifeTempOpRotAttr = new THREE.StorageBufferAttribute(this.spawnLifeTempOpRotArr, 4);
    this.spawnColorHeatAttr = new THREE.StorageBufferAttribute(this.spawnColorHeatArr, 4);
    this.spawnSeedSpinPhaseGndAttr = new THREE.StorageBufferAttribute(this.spawnSeedSpinPhaseGndArr, 4);

    this.buildComputePasses(n);
    this.buildRenderMesh(n);
  }

  private buildComputePasses(maxParticles: number): void {
    const posRadiusBuf = storage(this.posRadiusAttr, 'vec4', maxParticles);
    const velAgeBuf = storage(this.velAgeAttr, 'vec4', maxParticles);
    const lifeTempOpRotBuf = storage(this.lifeTempOpRotAttr, 'vec4', maxParticles);
    const colorHeatBuf = storage(this.colorHeatAttr, 'vec4', maxParticles);
    const seedSpinPhaseGndBuf = storage(this.seedSpinPhaseGndAttr, 'vec4', maxParticles);

    const spawnSlotBuf = storage(this.spawnSlotAttr, 'float', MAX_SPAWNS_PER_FRAME).toReadOnly();
    const spawnPosRadiusBuf = storage(this.spawnPosRadiusAttr, 'vec4', MAX_SPAWNS_PER_FRAME).toReadOnly();
    const spawnVelAgeBuf = storage(this.spawnVelAgeAttr, 'vec4', MAX_SPAWNS_PER_FRAME).toReadOnly();
    const spawnLifeTempOpRotBuf = storage(this.spawnLifeTempOpRotAttr, 'vec4', MAX_SPAWNS_PER_FRAME).toReadOnly();
    const spawnColorHeatBuf = storage(this.spawnColorHeatAttr, 'vec4', MAX_SPAWNS_PER_FRAME).toReadOnly();
    const spawnSeedSpinPhaseGndBuf = storage(this.spawnSeedSpinPhaseGndAttr, 'vec4', MAX_SPAWNS_PER_FRAME).toReadOnly();

    // --- Compute Pass 0: Clear all GPU particles (PIE Stop/Reset) ---
    const clearFn = Fn(() => {
      If(instanceIndex.lessThan(uint(maxParticles)), () => {
        posRadiusBuf.element(instanceIndex).assign(vec4(0.0, 0.0, 0.0, 0.0));
        velAgeBuf.element(instanceIndex).assign(vec4(0.0, 0.0, 0.0, 0.0));
        lifeTempOpRotBuf.element(instanceIndex).assign(vec4(0.0, 0.0, 0.0, 0.0));
      });
    });
    this.clearCompute = clearFn().compute(maxParticles, [WORKGROUP_SIZE]).setName('SmokeClearCompute');

    // --- Compute Pass 1: Emit staged particles into GPU ring-buffer storage ---
    const emitFn = Fn(() => {
      If(instanceIndex.lessThan(uint(this.uSpawnCount)), () => {
        const targetSlot = uint(spawnSlotBuf.element(instanceIndex));
        If(targetSlot.lessThan(uint(maxParticles)), () => {
          posRadiusBuf.element(targetSlot).assign(spawnPosRadiusBuf.element(instanceIndex));
          velAgeBuf.element(targetSlot).assign(spawnVelAgeBuf.element(instanceIndex));
          lifeTempOpRotBuf.element(targetSlot).assign(spawnLifeTempOpRotBuf.element(instanceIndex));
          colorHeatBuf.element(targetSlot).assign(spawnColorHeatBuf.element(instanceIndex));
          seedSpinPhaseGndBuf.element(targetSlot).assign(spawnSeedSpinPhaseGndBuf.element(instanceIndex));
        });
      });
    });
    this.emitCompute = emitFn().compute(MAX_SPAWNS_PER_FRAME, [WORKGROUP_SIZE]).setName('SmokeEmitCompute');

    // Smooth 3D vector potential Ψ(p, t) for divergence-free 3D curl-noise turbulence
    const curlPotential = Fn(([p, t]: [ReturnType<typeof vec3>, ReturnType<typeof float>]) => {
      const q1 = p.mul(0.55);
      const a = vec3(
        sin(q1.y.mul(1.31).add(q1.z.mul(0.73)).add(t.mul(0.65)))
          .add(cos(q1.z.mul(1.93).sub(q1.x.mul(0.57)).sub(t.mul(0.42))).mul(0.55)),
        sin(q1.z.mul(1.27).add(q1.x.mul(0.79)).sub(t.mul(0.58)))
          .add(cos(q1.x.mul(1.87).sub(q1.y.mul(0.61)).add(t.mul(0.49))).mul(0.55)),
        sin(q1.x.mul(1.37).add(q1.y.mul(0.67)).add(t.mul(0.53)))
          .add(cos(q1.y.mul(1.97).sub(q1.z.mul(0.53)).sub(t.mul(0.46))).mul(0.55)),
      );
      const q2 = p.mul(1.28).add(a.mul(0.45));
      const b = vec3(
        cos(q2.y.mul(1.73).sub(t.mul(0.95))).mul(sin(q2.z.mul(1.41).add(t.mul(0.72)))),
        cos(q2.z.mul(1.67).add(t.mul(0.88))).mul(sin(q2.x.mul(1.49).sub(t.mul(0.68)))),
        cos(q2.x.mul(1.79).sub(t.mul(0.91))).mul(sin(q2.y.mul(1.37).add(t.mul(0.77)))),
      );
      return a.mul(0.68).add(b.mul(0.32));
    });

    // Divergence-free 3D curl velocity: ∇ × Ψ(p, t)
    const sampleCurlNoise3D = Fn(([p, t]: [ReturnType<typeof vec3>, ReturnType<typeof float>]) => {
      const eps = float(0.14);
      const inv2Eps = float(1.0 / 0.28);

      const pxP = curlPotential(p.add(vec3(eps, 0.0, 0.0)), t);
      const pxN = curlPotential(p.sub(vec3(eps, 0.0, 0.0)), t);
      const pyP = curlPotential(p.add(vec3(0.0, eps, 0.0)), t);
      const pyN = curlPotential(p.sub(vec3(0.0, eps, 0.0)), t);
      const pzP = curlPotential(p.add(vec3(0.0, 0.0, eps)), t);
      const pzN = curlPotential(p.sub(vec3(0.0, 0.0, eps)), t);

      const dPz_dy = pyP.z.sub(pyN.z).mul(inv2Eps);
      const dPy_dz = pzP.y.sub(pzN.y).mul(inv2Eps);
      const dPx_dz = pzP.x.sub(pzN.x).mul(inv2Eps);
      const dPz_dx = pxP.z.sub(pxN.z).mul(inv2Eps);
      const dPy_dx = pxP.y.sub(pxN.y).mul(inv2Eps);
      const dPx_dy = pyP.x.sub(pyN.x).mul(inv2Eps);

      return vec3(dPz_dy.sub(dPy_dz), dPx_dz.sub(dPz_dx), dPy_dx.sub(dPx_dy));
    });

    // --- Compute Pass 2: Simulate all live volumetric smoke particles on GPU ---
    const simFn = Fn(() => {
      If(instanceIndex.lessThan(uint(maxParticles)), () => {
        const lifeTempOpRot = lifeTempOpRotBuf.element(instanceIndex).toVar();
        const life = lifeTempOpRot.x;

        If(life.greaterThan(float(0.001)), () => {
          const velAge = velAgeBuf.element(instanceIndex).toVar();
          const nextAge = velAge.w.add(this.uDt);

          If(nextAge.greaterThanEqual(life), () => {
            // Mark dead and collapse radius so vertex shader skips immediately
            posRadiusBuf.element(instanceIndex).w.assign(float(0.0));
            velAgeBuf.element(instanceIndex).w.assign(life);
            lifeTempOpRotBuf.element(instanceIndex).assign(vec4(0.0, 0.0, 0.0, 0.0));
          }).Else(() => {
            const posRadius = posRadiusBuf.element(instanceIndex).toVar();
            const seedSpinPhaseGnd = seedSpinPhaseGndBuf.element(instanceIndex);

            const pos = posRadius.xyz.toVar();
            const radius = posRadius.w.toVar();
            const vel = velAge.xyz.toVar();
            const temp = lifeTempOpRot.y.toVar();
            const rot = lifeTempOpRot.w.toVar();

            const spinRate = seedSpinPhaseGnd.y;
            const noisePhase = seedSpinPhaseGnd.z;
            const groundY = seedSpinPhaseGnd.w;

            const ageFrac = tslClamp(nextAge.div(life), float(0.0), float(1.0));
            const dt = this.uDt;

            // 1. 3D Curl-Noise Turbulence (organic swirling eddies, never uniform puffballs)
            const curlSamplePos = pos.add(vec3(noisePhase.mul(0.17), noisePhase.mul(0.11), noisePhase.mul(0.23)));
            const curlVel = sampleCurlNoise3D(curlSamplePos, this.uTime);
            const turbGain = mix(float(0.75), float(1.85), smoothstep(float(0.05), float(0.55), ageFrac));
            vel.addAssign(curlVel.mul(turbGain).mul(dt));

            // 2. Car Aerodynamic Wake, Rear Bodywork Wrap & Diffuser Trailing Vortices
            If(this.uWakeActive.greaterThan(float(0.5)), () => {
              const rel = pos.sub(this.uCarPos);
              const lx = dot(rel, this.uCarRight);
              const ly = dot(rel, this.uCarUp);
              const lz = dot(rel, this.uCarFwd); // +Z forward, -Z rear

              const wakeSpeedGain = smoothstep(float(1.5), float(20.0), this.uCarSpeed);

              // A. Bodywork / Rear Fender Deflection (wraps smoke around rear quarters instead of clipping)
              const inBodyZ = lz.greaterThan(float(-2.35)).and(lz.lessThan(float(2.25)));
              const inBodyX = lx.abs().lessThan(float(1.16));
              const inBodyY = ly.greaterThan(float(-0.1)).and(ly.lessThan(float(1.38)));
              If(inBodyZ.and(inBodyX).and(inBodyY), () => {
                const sideSign = select(lx.greaterThanEqual(float(0.0)), float(1.0), float(-1.0));
                const pushOut = float(1.16).sub(lx.abs()).mul(6.5);
                vel.addAssign(this.uCarRight.mul(sideSign.mul(pushOut).mul(dt)));
                // Sweep along sidepod toward rear diffuser
                vel.subAssign(this.uCarFwd.mul(this.uCarSpeed.mul(0.32).add(1.8)).mul(dt));
              });

              // B. Rear Diffuser & GT3 Wing Trailing Wake (lz in [-11.5, -1.65])
              const inWakeZ = lz.greaterThan(float(-11.5)).and(lz.lessThan(float(-1.65)));
              const inWakeX = lx.abs().lessThan(float(2.75));
              const inWakeY = ly.greaterThan(float(-0.15)).and(ly.lessThan(float(3.2)));
              If(inWakeZ.and(inWakeX).and(inWakeY).and(wakeSpeedGain.greaterThan(float(0.01))), () => {
                const wakeDistBehind = max(float(0.0), float(-1.65).sub(lz));
                const zEnv = smoothstep(float(0.0), float(0.75), wakeDistBehind).mul(
                  float(1.0).sub(smoothstep(float(3.2), float(9.8), wakeDistBehind)),
                );
                const xEnv = float(1.0).sub(smoothstep(float(0.95), float(2.75), lx.abs()));
                const yEnv = float(1.0).sub(smoothstep(float(1.4), float(3.2), ly));
                const wakeW = zEnv.mul(xEnv).mul(yEnv).mul(wakeSpeedGain);

                // Slipstream entrainment: draws plume behind rear bumper & diffuser
                const slipstreamTarget = this.uCarVel.mul(0.42);
                vel.addAssign(slipstreamTarget.sub(vel).mul(wakeW.mul(2.1).mul(dt)));

                // Inward diffuser low-pressure suction pulls tire smoke around rear quarters
                const suctionX = lx.negate().mul(1.85).mul(wakeW);
                vel.addAssign(this.uCarRight.mul(suctionX.mul(dt)));

                // Diffuser upwash lifts low smoke behind rear bumper, then rolls into twin vortices
                const lowDiffuserMask = float(1.0).sub(smoothstep(float(0.35), float(1.25), ly));
                const upwash = float(2.65).mul(lowDiffuserMask).mul(wakeW);
                vel.addAssign(this.uCarUp.mul(upwash.mul(dt)));

                // Counter-rotating twin trailing wing/diffuser vortices centered at (±0.78m, 0.82m)
                const vSide = select(lx.greaterThanEqual(float(0.0)), float(1.0), float(-1.0));
                const dxV = lx.sub(vSide.mul(0.78));
                const dyV = ly.sub(0.82);
                const r2V = dxV.mul(dxV).add(dyV.mul(dyV)).add(0.28);
                const swirlStrength = float(3.4).mul(wakeW).div(r2V);
                // Left (+X) swirls inward-at-top / outward-at-bottom; Right (-X) mirrors
                const swirlRight = dyV.negate().mul(vSide).mul(swirlStrength);
                const swirlUp = dxV.mul(vSide).mul(swirlStrength);
                vel.addAssign(this.uCarRight.mul(swirlRight.mul(dt)));
                vel.addAssign(this.uCarUp.mul(swirlUp.mul(dt)));
              });
            });

            // 3. Aerodynamic Drag (fast ejection jet decelerates rapidly into ambient air)
            const dragRate = mix(float(2.35), float(0.88), smoothstep(float(0.0), float(0.45), ageFrac));
            vel.mulAssign(exp(dragRate.negate().mul(dt)));

            // 4. Gentle Thermal Buoyancy (hot smoke rises slowly as it cools; negative temp settles)
            temp.mulAssign(exp(float(-0.46).mul(dt)));
            vel.y.addAssign(temp.mul(0.56).mul(dt));

            // 5. Integrate Position & Ground-Plane Roll Deflection
            pos.addAssign(vel.mul(dt));
            const floorY = groundY.add(radius.mul(0.24));
            If(pos.y.lessThan(floorY), () => {
              pos.y.assign(floorY);
              If(vel.y.lessThan(float(0.0)), () => {
                // Convert downward impact into gentle horizontal ground-roll spread
                const downSpeed = vel.y.negate();
                vel.y.assign(float(0.0));
                const spreadAngle = rot.add(noisePhase);
                vel.x.addAssign(cos(spreadAngle).mul(downSpeed).mul(0.32));
                vel.z.addAssign(sin(spreadAngle).mul(downSpeed).mul(0.32));
              });
            });

            // 6. Progressive Non-Linear Expansion & Rotation Damping
            const curlMag = length(curlVel);
            const expandRate = float(0.46)
              .add(max(float(0.0), temp).mul(0.18))
              .add(min(curlMag, float(2.5)).mul(0.14));
            const nextRadius = min(
              float(2.75),
              radius.add(expandRate.mul(dt).div(float(1.0).add(nextAge.mul(0.58)))),
            );
            const nextRot = rot.add(spinRate.mul(dt).mul(float(1.0).sub(ageFrac.mul(0.45))));

            // Write updated GPU particle state
            posRadiusBuf.element(instanceIndex).assign(vec4(pos, nextRadius));
            velAgeBuf.element(instanceIndex).assign(vec4(vel, nextAge));
            lifeTempOpRotBuf.element(instanceIndex).assign(vec4(life, temp, lifeTempOpRot.z, nextRot));
          });
        });
      });
    });
    this.simCompute = simFn().compute(maxParticles, [WORKGROUP_SIZE]).setName('SmokeSimCompute');
  }

  private buildRenderMesh(maxParticles: number): void {
    const posRadiusRead = storage(this.posRadiusAttr, 'vec4', maxParticles).toReadOnly();
    const velAgeRead = storage(this.velAgeAttr, 'vec4', maxParticles).toReadOnly();
    const lifeTempOpRotRead = storage(this.lifeTempOpRotAttr, 'vec4', maxParticles).toReadOnly();
    const colorHeatRead = storage(this.colorHeatAttr, 'vec4', maxParticles).toReadOnly();
    const seedSpinPhaseGndRead = storage(this.seedSpinPhaseGndAttr, 'vec4', maxParticles).toReadOnly();

    const baseQuad = new THREE.PlaneGeometry(2, 2); // [-1, 1] local quad
    const geo = new THREE.InstancedBufferGeometry();
    geo.index = baseQuad.index;
    geo.attributes.position = baseQuad.attributes.position;
    geo.attributes.uv = baseQuad.attributes.uv;
    geo.instanceCount = maxParticles;

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = `VolumetricSmokeGPU_${this.quality}`;
    mat.transparent = true;
    mat.depthWrite = false;
    mat.depthTest = true;
    mat.side = THREE.DoubleSide;

    // Read per-particle GPU storage buffers in the vertex stage
    const pPosRad = posRadiusRead.element(instanceIndex);
    const pVelAge = velAgeRead.element(instanceIndex);
    const pLifeTempOpRot = lifeTempOpRotRead.element(instanceIndex);
    const pColorHeat = colorHeatRead.element(instanceIndex);
    const pSeedPhaseGnd = seedSpinPhaseGndRead.element(instanceIndex);

    const center = pPosRad.xyz;
    const rawRadius = pPosRad.w;
    const age = pVelAge.w;
    const life = pLifeTempOpRot.x;
    const baseOpacity = pLifeTempOpRot.z;
    const rotAngle = pLifeTempOpRot.w;
    const seed = pSeedPhaseGnd.x;
    const noisePhase = pSeedPhaseGnd.z;
    const groundY = pSeedPhaseGnd.w;

    const isAlive = life.greaterThan(float(0.001)).and(age.lessThan(life)).and(rawRadius.greaterThan(float(0.001)));
    const ageFrac = tslClamp(age.div(max(life, float(0.001))), float(0.0), float(1.0));
    const camVec = center.sub(cameraPosition);
    const camDist = length(camVec);

    // --- Far LOD (> 70m) Aggressive Overdraw Culling ---
    // Deterministically cull ~60% of overlapping sub-particles smoothly between 64m and 82m
    // while boosting surviving macro-cluster particles to preserve the exact macro plume silhouette.
    const isCullCandidate = seed.greaterThan(float(0.40));
    const farCullRamp = smoothstep(float(64.0), float(82.0), camDist);
    const cullScale = select(isCullCandidate, float(1.0).sub(farCullRamp), float(1.0).add(farCullRamp.mul(0.36)));
    const cullOpacityBoost = select(isCullCandidate, float(1.0).sub(farCullRamp), float(1.0).add(farCullRamp.mul(0.28)));

    const effectiveRadius = select(isAlive, rawRadius.mul(cullScale), float(0.0));
    const effectiveOpacity = select(isAlive, baseOpacity.mul(cullOpacityBoost), float(0.0));

    // Pass compact varyings from vertex to fragment stage (zero storage reads per fragment!)
    const vColorHeat = varying(pColorHeat, 'vSmokeColorHeat');
    const vMeta = varying(vec4(ageFrac, effectiveOpacity, camDist, effectiveRadius), 'vSmokeMeta');
    const vNoiseRot = varying(vec4(noisePhase, rotAngle, seed, max(float(0.0), center.y.sub(groundY))), 'vSmokeNoiseRot');
    const vWorldCenter = varying(center, 'vSmokeWorldCenter');

    // Vertex Shader: Camera-facing rotated volumetric billboard with slight toward-camera pull
    mat.positionNode = Fn(() => {
      const camRight = normalize(transformDirection(vec3(1.0, 0.0, 0.0), cameraWorldMatrix));
      const camUp = normalize(transformDirection(vec3(0.0, 1.0, 0.0), cameraWorldMatrix));
      const toCam = cameraPosition.sub(center).div(max(camDist, float(1e-4)));

      const cA = cos(rotAngle);
      const sA = sin(rotAngle);
      const rx = positionLocal.x.mul(cA).sub(positionLocal.y.mul(sA));
      const ry = positionLocal.x.mul(sA).add(positionLocal.y.mul(cA));

      // Subtle toward-camera offset avoids hard ground-plane clipping while depth-soft fade handles contacts
      const pullForward = min(effectiveRadius.mul(0.24), camDist.mul(0.14));
      return center
        .add(toCam.mul(pullForward))
        .add(camRight.mul(rx.mul(effectiveRadius)))
        .add(camUp.mul(ry.mul(effectiveRadius)));
    })();

    // Fragment Shader: Depth-Buffer Softness + 3-Tier Camera-Distance LOD + Volumetric Lighting
    mat.outputNode = Fn(() => {
      // CRITICAL: Sample viewportDepthTexture in uniform control flow BEFORE any If/Discard!
      const sceneDepthRaw = viewportDepthTexture().r;
      const sceneViewDist = perspectiveDepthToViewZ(sceneDepthRaw, cameraNear, cameraFar).negate();
      const fragViewDist = max(positionView.z.negate(), float(1e-4));

      const fAgeFrac = vMeta.x;
      const fBaseOpacity = vMeta.y;
      const fCamDist = vMeta.z;
      const fRadius = vMeta.w;

      // Soft-particle depth fade against asphalt, curbs, and car chassis
      const softThickness = max(fRadius.mul(1.15), float(0.28));
      const depthSoft = smoothstep(float(0.0), softThickness, sceneViewDist.sub(fragViewDist));

      // Local billboard coords [-1, 1]^2
      const p = uv().sub(vec2(0.5, 0.5)).mul(2.0);
      const r2 = dot(p, p);

      If(
        r2
          .greaterThanEqual(float(1.0))
          .or(fBaseOpacity.lessThanEqual(float(0.003)))
          .or(depthSoft.lessThanEqual(float(0.004))),
        () => {
          Discard();
        },
      );

      // Non-linear lifetime fade: fast organic bloom-in, long wispy dissipation
      const fadeIn = smoothstep(float(0.0), float(0.09), fAgeFrac);
      const fadeOut = pow(tslClamp(float(1.0).sub(fAgeFrac), float(0.0), float(1.0)), float(1.38));
      const lifeFade = fadeIn.mul(fadeOut);

      // Hemispherical 3D puff depth & world-space normal
      const nz = sqrt(max(float(0.04), float(1.0).sub(r2)));
      const camRight = normalize(transformDirection(vec3(1.0, 0.0, 0.0), cameraWorldMatrix));
      const camUp = normalize(transformDirection(vec3(0.0, 1.0, 0.0), cameraWorldMatrix));
      const camToParticle = normalize(vWorldCenter.sub(cameraPosition));
      const puffNormalWorld = normalize(
        camRight.mul(p.x).add(camUp.mul(p.y)).sub(camToParticle.mul(nz)),
      );

      const fNoisePhase = vNoiseRot.x;
      const fRot = vNoiseRot.y;
      const fSeed = vNoiseRot.z;
      const fHeightAboveGnd = vNoiseRot.w;

      // --- 3-Tier Camera-Distance LOD Weights (zero popping via smoothstep) ---
      // Near (< 20m): full 3-octave 3D animated wisps + directional self-shadow tap
      // Mid (20m–70m): smoothly blend down octave 3 (20..42m) and octave 2 + self-shadow (34..68m)
      // Far (> 70m): single-pass lightweight soft billboard
      const wOct3 = float(1.0).sub(smoothstep(float(18.0), float(42.0), fCamDist));
      const wOct2 = float(1.0).sub(smoothstep(float(32.0), float(66.0), fCamDist));
      const wVolShadow = float(1.0).sub(smoothstep(float(34.0), float(68.0), fCamDist));
      const wMidNear = float(1.0).sub(smoothstep(float(62.0), float(74.0), fCamDist));

      // Cheap analytic wisp modulation (always evaluated — drives Far > 70m soft billboard breakup)
      const tAnim = this.uTime.mul(0.55);
      const angWarp = sin(p.x.mul(3.1).add(fNoisePhase).add(tAnim))
        .mul(cos(p.y.mul(2.9).sub(fRot).sub(tAnim.mul(0.75))));
      const farWisp = angWarp.mul(0.24).add(0.76);

      // 3D animated wisp coordinate anchored to particle world center + rotated local hemisphere
      const p3D = vWorldCenter
        .mul(0.72)
        .add(puffNormalWorld.mul(fRadius.mul(1.15)))
        .add(vec3(fNoisePhase.mul(0.31), tAnim.mul(-0.42), fSeed.mul(17.3)));

      const wispNoise = float(farWisp).toVar();
      const sunSelfOcc = float(0.0).toVar();

      // Near & Mid LOD (< 70m): multi-octave 3D noise wisps + directional sun-offset self-shadowing
      If(fCamDist.lessThan(float(70.0)), () => {
        const oct1 = valueNoise3D(p3D.mul(1.15));
        const warp = vec3(oct1.sub(0.5).mul(0.75), oct1.sub(0.5).mul(-0.62), oct1.sub(0.5).mul(0.68));
        const oct2 = valueNoise3D(p3D.mul(2.35).add(warp).add(vec3(0.0, tAnim.mul(-0.55), 0.0)));

        const detail2 = mix(oct1, oct1.mul(0.60).add(oct2.mul(0.40)), wOct2).toVar();

        // Near LOD (< 20m, smoothly fading out by 42m): crisp 3rd octave wispy tendrils
        If(fCamDist.lessThan(float(42.0)), () => {
          const oct3 = valueNoise3D(p3D.mul(4.85).sub(warp.mul(1.2)).add(vec3(tAnim.mul(0.4), tAnim.mul(-0.8), 0.0)));
          // Billowy ridge-like fine wisp modulation
          const ridge3 = float(1.0).sub(oct3.mul(2.0).sub(1.0).abs());
          detail2.assign(mix(detail2, detail2.mul(0.72).add(ridge3.mul(0.28)), wOct3));
        });

        wispNoise.assign(mix(farWisp, detail2, wMidNear));

        // Directional self-shadowing tap offset toward uSunDir
        If(wVolShadow.greaterThan(float(0.01)), () => {
          const sunOffsetP = p3D.add(this.uSunDir.mul(0.78));
          const sunNoise = valueNoise3D(sunOffsetP.mul(1.35));
          // Higher density toward the sun casts deeper shadow onto this point
          const directionalOcc = tslClamp(sunNoise.sub(oct1.mul(0.55)).add(0.32), float(0.0), float(1.0));
          sunSelfOcc.assign(directionalOcc.mul(wVolShadow));
        });
      });

      // Non-linear radial + wisp density falloff (breaks up uniform circular puffballs!)
      const coreProfile = pow(tslClamp(float(1.0).sub(r2), float(0.0), float(1.0)), float(1.42));
      const edgeMask = smoothstep(float(0.08), float(0.92), r2);
      // Stronger wisp erosion near edges for realistic wispy tendrils, thicker core inside
      const wispThreshold = mix(float(0.14), float(0.46), edgeMask).add(fAgeFrac.mul(0.14));
      const shapedDensity = smoothstep(wispThreshold, wispThreshold.add(0.52), coreProfile.mul(wispNoise.mul(1.38)));

      const finalAlpha = tslClamp(
        shapedDensity
          .mul(fBaseOpacity)
          .mul(lifeFade)
          .mul(depthSoft)
          .mul(this.uDensityScale),
        float(0.0),
        float(0.92),
      );

      If(finalAlpha.lessThan(float(0.004)), () => {
        Discard();
      });

      // --- Volumetric Lighting ---
      // 1. Directional Sun Forward-Scattering (Dual-Lobe Henyey-Greenstein)
      const cosTheta = dot(camToParticle, this.uSunDir);
      const hgPhase = dualLobeHG(cosTheta, float(0.64), float(-0.22));
      // Normalize HG energy into balanced artistic/physical scatter gain
      const phaseGain = tslClamp(hgPhase.mul(4.6).add(0.72), float(0.68), float(2.45));

      // 2. Subtle Self-Shadowing (darker undersides, bright sunlit rims)
      const nDotSun = dot(puffNormalWorld, this.uSunDir);
      const wrapSun = tslClamp(nDotSun.mul(0.55).add(0.45), float(0.0), float(1.0));
      const opticalDepth = shapedDensity.mul(1.15).add(sunSelfOcc.mul(1.25));
      const beerDirect = exp(opticalDepth.mul(-1.15));
      const beerMulti = exp(opticalDepth.mul(-0.32));
      // Beer-Powder silver-lining rim boost at optically thin sunlit edges
      const powderRim = float(1.0).sub(exp(opticalDepth.mul(-2.2))).mul(0.48).add(0.52);
      const rimMask = pow(tslClamp(float(1.0).sub(nz), float(0.0), float(1.0)), float(1.65));
      const backlitRim = rimMask
        .mul(smoothstep(float(0.15), float(0.92), cosTheta))
        .mul(float(0.42).add(wOct3.mul(0.28)));

      const undersideShade = smoothstep(float(-0.85), float(0.55), puffNormalWorld.y);
      const sunEnergy = mix(beerDirect, beerMulti, float(0.46))
        .mul(mix(float(0.58), float(1.0), wrapSun))
        .mul(mix(float(0.76), float(1.0), undersideShade))
        .mul(powderRim)
        .add(backlitRim);

      // 3. Ambient Sky / Ground Bounce
      const heightBounce = tslClamp(fHeightAboveGnd.mul(0.45).add(0.22), float(0.22), float(1.0));
      const upFactor = tslClamp(puffNormalWorld.y.mul(0.5).add(0.5), float(0.0), float(1.0)).mul(heightBounce);
      const skyFillCol = vec3(0.54, 0.64, 0.78);
      const groundBounceCol = vec3(0.23, 0.22, 0.21);
      const ambientLight = mix(groundBounceCol, skyFillCol, upFactor);

      // Sun warmth + subtle heat tint brightness boost on scorching hot tire plumes
      const sunLightCol = vec3(1.26, 1.18, 1.06).mul(phaseGain);
      const baseAlbedo = vColorHeat.xyz;
      const heatBoost = float(1.0).add(vColorHeat.w.mul(0.12));

      const finalRgb = baseAlbedo.mul(ambientLight.add(sunLightCol.mul(sunEnergy))).mul(heatBoost);

      return vec4(finalRgb, finalAlpha);
    })();

    // Fast dithered shadow-map mask so smoke casts soft ground shadows without evaluating viewportDepthTexture()
    mat.maskShadowNode = Fn(() => {
      const p = uv().sub(vec2(0.5, 0.5)).mul(2.0);
      const r2 = dot(p, p);
      const fAgeFrac = vMeta.x;
      const fBaseOpacity = vMeta.y;
      const fadeIn = smoothstep(float(0.0), float(0.10), fAgeFrac);
      const fadeOut = pow(tslClamp(float(1.0).sub(fAgeFrac), float(0.0), float(1.0)), float(1.4));
      const core = pow(tslClamp(float(1.0).sub(r2), float(0.0), float(1.0)), float(1.55));
      const shadowOpacity = tslClamp(
        core.mul(fBaseOpacity).mul(fadeIn).mul(fadeOut).mul(this.uShadowDensityScale).mul(0.68),
        float(0.0),
        float(0.75),
      );
      const dither = interleavedGradientNoise(screenCoordinate.xy);
      return dither.lessThanEqual(shadowOpacity);
    })();

    // Clean zero-velocity MRT so post-process motion blur doesn't smear volumetric smoke
    mat.mrtNode = mrt({ velocity: vec4(0.0, 0.0, 0.0, 0.0) });

    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = '__VolumetricSmokeGPUMesh__';
    mesh.frustumCulled = false;
    mesh.castShadow = this.castShadows;
    mesh.receiveShadow = false;
    mesh.renderOrder = 6;
    mesh.visible = false;

    this.quadGeo = geo;
    this.smokeMat = mat;
    this.smokeMesh = mesh;
    this.group.add(mesh);
  }

  private disposeGpu(): void {
    if (this.smokeMesh) {
      this.group.remove(this.smokeMesh);
      this.smokeMesh = null;
    }
    this.quadGeo?.dispose();
    this.quadGeo = null;
    this.smokeMat?.dispose();
    this.smokeMat = null;
    this.emitCompute = null;
    this.simCompute = null;
    this.clearCompute = null;
  }

  public dispose(): void {
    this.disposeGpu();
  }
}
