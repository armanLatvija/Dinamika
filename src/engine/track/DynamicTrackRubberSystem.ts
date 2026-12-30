import * as THREE from 'three/webgpu';
import {
  Fn,
  If,
  abs,
  clamp,
  color,
  compute,
  dot,
  exp,
  float,
  floor,
  instanceIndex,
  length,
  mix,
  smoothstep,
  texture,
  textureStore,
  uniform,
  uvec2,
  vec2,
  vec4,
} from 'three/tsl';
import { PROTOTYPE_TRACK_SPLINE } from './TrackSpline';

export interface TrackRubberDeposit {
  /** Deterministic wheel corner index (0=FL, 1=FR, 2=RL, 3=RR) for continuous swept trails */
  wheelIndex?: 0 | 1 | 2 | 3;
  /** Normalized lateral coordinate across track width [0 = left edge .. 1 = right edge] */
  uLat: number;
  /** Normalized longitudinal coordinate along closed track loop [0..1) */
  vNorm: number;
  /** Rubber deposit strength proportional to slip power and vertical tire load */
  rubber: number;
  /** Off-line rubber marble shedding strength */
  marbles: number;
  /** Live average tire tread temperature (°C) imprinted into the thermal channel */
  tireTempC?: number;
}

const TEX_W = 512;
const TEX_H = 8192;
const CPU_W = 128;
const CPU_H = 1024;
const TRACK_WIDTH_M = 12.0;
const getTrackLenM = () => Math.max(100, PROTOTYPE_TRACK_SPLINE.totalLength);

/**
 * GPU Dynamic Track State Map (Ping-Pong rgba16float StorageTexture Compute Pipeline).
 *
 * Channel layout:
 *  R = accumulated racing-line rubber buildup [0..1]
 *  G = off-line shed rubber marbles [0..1]
 *  B = fresh skid heat flash [0..1] (slowly decays)
 *  A = 1.0
 *
 * Also mirrors rubber buildup in a lightweight 64x512 Float32Array on CPU for
 * real-time grip boost queries (`1.00 .. 1.06`) in the 360 Hz vehicle solver.
 */
export class DynamicTrackRubberSystem {
  private readonly texA: THREE.StorageTexture;
  private readonly texB: THREE.StorageTexture;
  private readonly computeA: ReturnType<typeof compute>;
  private readonly computeB: ReturnType<typeof compute>;

  private readonly uWheel0 = uniform(new THREE.Vector4(-1, -1, 0, 0));
  private readonly uWheel1 = uniform(new THREE.Vector4(-1, -1, 0, 0));
  private readonly uWheel2 = uniform(new THREE.Vector4(-1, -1, 0, 0));
  private readonly uWheel3 = uniform(new THREE.Vector4(-1, -1, 0, 0));
  private readonly uWheelPrev0 = uniform(new THREE.Vector4(-1, -1, 0, 0));
  private readonly uWheelPrev1 = uniform(new THREE.Vector4(-1, -1, 0, 0));
  private readonly uWheelPrev2 = uniform(new THREE.Vector4(-1, -1, 0, 0));
  private readonly uWheelPrev3 = uniform(new THREE.Vector4(-1, -1, 0, 0));
  private readonly uWheelTemps = uniform(new THREE.Vector4(0.35, 0.35, 0.35, 0.35));
  private readonly uTrackLenM = uniform(getTrackLenM());
  private readonly uDecayDt = uniform(0.016);
  private readonly uClearFlag = uniform(1.0);
  public readonly uActiveIndex = uniform(0.0);
  public readonly uDebugOverlay = uniform(0.0);

  // Lightweight CPU mirror for zero-stall 360 Hz racing-line grip boost queries
  private readonly cpuRubber = new Float32Array(CPU_W * CPU_H);
  private readonly prevWheelUV: Array<{ u: number; v: number; valid: boolean }> = [
    { u: 0, v: 0, valid: false },
    { u: 0, v: 0, valid: false },
    { u: 0, v: 0, valid: false },
    { u: 0, v: 0, valid: false },
  ];
  private pingPong = 0; // 0 -> read B / write A, 1 -> read A / write B
  private debugOverlayEnabled = false;
  private debugOverlayTarget = 0.0;
  private debugOverlayBlend = 0.0;
  private needsClear = true;
  private initialized = false;

  constructor() {
    this.texA = this.createStorageTexture('TrackRubberStateA');
    this.texB = this.createStorageTexture('TrackRubberStateB');

    this.computeA = compute(this.buildComputePass(this.texB, this.texA)(), TEX_W * TEX_H, [256]);
    this.computeB = compute(this.buildComputePass(this.texA, this.texB)(), TEX_W * TEX_H, [256]);
    this.computeA.name = 'TrackRubberComputeA';
    this.computeB.name = 'TrackRubberComputeB';
  }

  private createStorageTexture(name: string): THREE.StorageTexture {
    const tex = new THREE.StorageTexture(TEX_W, TEX_H);
    tex.name = name;
    tex.type = THREE.HalfFloatType;
    tex.format = THREE.RGBAFormat;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    return tex;
  }

  private buildComputePass(
    readTex: THREE.StorageTexture,
    writeTex: THREE.StorageTexture,
  ) {
    return Fn(() => {
      const idx = instanceIndex.toFloat();
      const px = idx.mod(float(TEX_W));
      const py = floor(idx.div(float(TEX_W)));
      const uvCoord = vec2(px.add(0.5).div(float(TEX_W)), py.add(0.5).div(float(TEX_H)));
      const pixelCoord = uvec2(px.toUint(), py.toUint());

      const r = float(0.0).toVar();
      const g = float(0.0).toVar();
      const b = float(0.0).toVar();

      If(this.uClearFlag.lessThan(0.5), () => {
        const prev = vec4(texture(readTex, uvCoord).level(float(0)));
        r.assign(prev.r);
        g.assign(prev.g);
        b.assign(prev.b.mul(exp(this.uDecayDt.negate().mul(0.045))));
      });

      const wheels = [this.uWheel0, this.uWheel1, this.uWheel2, this.uWheel3];
      const wheelPrevs = [this.uWheelPrev0, this.uWheelPrev1, this.uWheelPrev2, this.uWheelPrev3];
      const wheelTempNodes = [
        this.uWheelTemps.x,
        this.uWheelTemps.y,
        this.uWheelTemps.z,
        this.uWheelTemps.w,
      ];
      for (let i = 0; i < 4; i++) {
        const w = wheels[i];
        const wp = wheelPrevs[i];
        const wTempNorm = wheelTempNodes[i];
        If(w.z.greaterThan(0.0001).or(w.w.greaterThan(0.0001)), () => {
          // Isotropic swept segment capsule distance in meters (eliminates dotted blobs at any speed!)
          const ax = wp.z.greaterThan(0.5).select(wp.x, w.x);
          const ay = wp.z.greaterThan(0.5).select(wp.y, w.y);

          // Wrap longitudinal deltas across Start/Finish seam (v=0 == v=1) into [-0.5, 0.5]
          const dvABRaw = w.y.sub(ay);
          const dvAB = dvABRaw.sub(floor(dvABRaw.add(0.5)));
          const dvPRaw = uvCoord.y.sub(ay);
          const dvP = dvPRaw.sub(floor(dvPRaw.add(0.5)));

          const seg = vec2(w.x.sub(ax).mul(float(TRACK_WIDTH_M)), dvAB.mul(this.uTrackLenM));
          const p = vec2(uvCoord.x.sub(ax).mul(float(TRACK_WIDTH_M)), dvP.mul(this.uTrackLenM));

          const segLenSq = dot(seg, seg);
          const segLen = length(seg);
          const tSeg = segLenSq.greaterThan(0.00001).select(clamp(dot(p, seg).div(segLenSq), 0.0, 1.0), float(0.0));
          const closest = seg.mul(tSeg);
          const distM = length(p.sub(closest));

          // Eliminate double-stamping at frame-to-frame segment junctions (no beaded/diamond nodes)
          const alongStartM = segLen.greaterThan(0.001).select(dot(p, seg).div(segLen), float(0.0));
          const startNoDouble = wp.z.greaterThan(0.5).select(smoothstep(float(-0.06), float(0.06), alongStartM), float(1.0));

          // Crisp GT3 slick footprint (~0.34m wide continuous smooth ribbon)
          const halfW = float(0.18);
          const falloff = exp(distM.div(halfW).pow(2.0).negate().mul(2.1)).mul(startNoDouble);

          const rubAdd = w.z.mul(falloff);
          r.assign(clamp(r.add(float(1.0).sub(r).mul(rubAdd)), 0.0, 1.0));

          // Live tire thermal imprint blended smoothly into B channel ([25°C..125°C] -> [0..1])
          b.assign(clamp(mix(b, wTempNorm, clamp(falloff.mul(0.58), 0.0, 0.80)), 0.0, 1.0));

          // Subtle off-line marbles shed slightly outside the tire tread edge
          const marbleDist = abs(distM.sub(float(0.36)));
          const marbleRing = exp(marbleDist.div(float(0.11)).pow(2.0).negate().mul(2.2));
          g.assign(clamp(g.add(w.w.mul(marbleRing)), 0.0, 1.0));
        });
      }

      textureStore(writeTex, pixelCoord, vec4(r, g, b, float(1.0))).toWriteOnly();
    });
  }

  public setDebugOverlay(enabled: boolean): void {
    this.debugOverlayEnabled = enabled;
    this.debugOverlayTarget = enabled ? 1.0 : 0.0;
  }

  /**
   * Smoothly animates the Thermal Map overlay transition (no jarring pop/snap).
   */
  public stepOverlayTransition(dt: number): void {
    const safeDt = Math.min(0.05, Math.max(0.0, dt));
    const speed = 5.2;
    const diff = this.debugOverlayTarget - this.debugOverlayBlend;
    if (Math.abs(diff) < 0.001) {
      this.debugOverlayBlend = this.debugOverlayTarget;
    } else {
      this.debugOverlayBlend += diff * Math.min(1.0, safeDt * speed);
    }
    // Smoothstep cubic easing for silky visual crossfade
    const x = Math.max(0, Math.min(1, this.debugOverlayBlend));
    this.uDebugOverlay.value = x * x * (3 - 2 * x);
  }

  public isDebugOverlayEnabled(): boolean {
    return this.debugOverlayEnabled;
  }

  public breakTrails(): void {
    for (let i = 0; i < 4; i++) {
      this.prevWheelUV[i].valid = false;
    }
  }

  public reset(): void {
    this.cpuRubber.fill(0);
    this.breakTrails();
    this.needsClear = true;
    this.initialized = false;
  }

  /**
   * Samples live accumulated rubber/marbles/heat in TSL across the ping-pong storage textures.
   */
  public createTrackSampleNode(
    uLatNode: ReturnType<typeof float>,
    vNormNode: ReturnType<typeof float>,
  ) {
    const sampleUV = vec2(clamp(uLatNode, 0.0, 1.0), vNormNode);
    const sA = vec4(texture(this.texA, sampleUV));
    const sB = vec4(texture(this.texB, sampleUV));
    return mix(sA, sB, this.uActiveIndex);
  }

  /**
   * Smooth thermal/rubber overlay heatmap:
   *  - Untouched green track: cool emerald-teal
   *  - Rubbered racing line: green -> lime -> bright yellow
   *  - Live tire thermal imprint (heatB): warm amber -> orange -> red
   */
  public createDebugHeatmapColor(
    rubberR: ReturnType<typeof float>,
    marblesG: ReturnType<typeof float>,
    heatB?: ReturnType<typeof float>,
  ) {
    const t = clamp(rubberR.mul(1.35), 0.0, 1.0);
    const c0 = color('#0f766e'); // cool green track teal
    const c1 = color('#16a34a'); // clean green
    const c2 = color('#65c424'); // lime green
    const c3 = color('#e2e82a'); // bright rubbered yellow
    const lo = mix(c0, c1, smoothstep(0.0, 0.30, t));
    const mid = mix(lo, c2, smoothstep(0.30, 0.65, t));
    const hi = mix(mid, c3, smoothstep(0.65, 1.0, t));
    const withMarbles = mix(hi, color('#1e3a4c'), clamp(marblesG.mul(0.45), 0.0, 0.35));
    if (!heatB) return withMarbles;
    const hotCol = mix(color('#f59e0b'), color('#ef4444'), smoothstep(0.55, 0.95, heatB));
    return mix(withMarbles, hotCol, clamp(smoothstep(0.08, 0.72, heatB).mul(0.85), 0.0, 0.85));
  }

  /**
   * Lightweight CPU grip multiplier query (1.00 on green track .. 1.06 on heavily rubbered line).
   */
  public sampleGripMultiplier(uLat: number, vNorm: number): number {
    const u = Math.max(0, Math.min(0.9999, uLat));
    const v = ((vNorm % 1) + 1) % 1;
    const ix = Math.floor(u * CPU_W);
    const iy = Math.floor(v * CPU_H) % CPU_H;
    const rubber = this.cpuRubber[iy * CPU_W + ix];
    return 1.0 + Math.min(1, rubber) * 0.06;
  }

  private depositCpu(d: TrackRubberDeposit): void {
    const u = Math.max(0, Math.min(0.9999, d.uLat));
    const v = ((d.vNorm % 1) + 1) % 1;
    const cx = Math.floor(u * CPU_W);
    const cy = Math.floor(v * CPU_H);
    for (let dy = -1; dy <= 1; dy++) {
      const iy = (cy + dy + CPU_H) % CPU_H;
      const wY = dy === 0 ? 1.0 : 0.45;
      for (let dx = -1; dx <= 1; dx++) {
        const ix = cx + dx;
        if (ix < 0 || ix >= CPU_W) continue;
        const w = (dx === 0 ? 1.0 : 0.45) * wY;
        const idx = iy * CPU_W + ix;
        const cur = this.cpuRubber[idx];
        this.cpuRubber[idx] = Math.min(1.0, cur + (1.0 - cur) * d.rubber * w);
      }
    }
  }

  /**
   * Dispatches one ping-pong WebGPU compute step updating rubber buildup & marbles.
   * Skips compute dispatch automatically when idle (no deposits & no decay flash needed)
   * or when running on WebGL2 fallback.
   */
  public step(
    renderer: THREE.WebGPURenderer | null,
    dt: number,
    deposits: readonly TrackRubberDeposit[],
  ): void {
    this.stepOverlayTransition(dt);
    const trackLenM = getTrackLenM();
    this.uTrackLenM.value = trackLenM;

    const wheelUniforms = [this.uWheel0, this.uWheel1, this.uWheel2, this.uWheel3];
    const wheelPrevUniforms = [this.uWheelPrev0, this.uWheelPrev1, this.uWheelPrev2, this.uWheelPrev3];
    const temps: [number, number, number, number] = [0.35, 0.35, 0.35, 0.35];
    const seen = [false, false, false, false];
    let hasDeposit = false;

    for (let i = 0; i < deposits.length; i++) {
      const d = deposits[i];
      if (!d) continue;
      const slot = d.wheelIndex !== undefined ? d.wheelIndex : (i & 3);
      seen[slot] = true;
      if (d.rubber > 0.0001 || d.marbles > 0.0001) {
        const prev = this.prevWheelUV[slot];
        // Break segment on teleport/reset (> 30m single-frame jump)
        let prevValid = prev.valid;
        if (prevValid) {
          const duM = (d.uLat - prev.u) * TRACK_WIDTH_M;
          let dv = d.vNorm - prev.v;
          dv -= Math.floor(dv + 0.5);
          const dvM = dv * trackLenM;
          if (Math.hypot(duM, dvM) > 30.0) prevValid = false;
        }
        wheelPrevUniforms[slot].value.set(prev.u, prev.v, prevValid ? 1.0 : 0.0, 0.0);
        wheelUniforms[slot].value.set(d.uLat, d.vNorm, d.rubber, d.marbles);

        const rawTempC = d.tireTempC ?? 60;
        temps[slot] = Math.max(0, Math.min(1, (rawTempC - 25) / 100));
        prev.u = d.uLat;
        prev.v = d.vNorm;
        prev.valid = true;

        this.depositCpu(d);
        hasDeposit = true;
      } else {
        wheelUniforms[slot].value.set(-1, -1, 0, 0);
        wheelPrevUniforms[slot].value.set(-1, -1, 0, 0);
        this.prevWheelUV[slot].valid = false;
      }
    }

    for (let i = 0; i < 4; i++) {
      if (!seen[i]) {
        wheelUniforms[i].value.set(-1, -1, 0, 0);
        wheelPrevUniforms[i].value.set(-1, -1, 0, 0);
        this.prevWheelUV[i].valid = false;
      }
    }
    this.uWheelTemps.value.set(temps[0], temps[1], temps[2], temps[3]);

    if (!renderer) return;
    const backendObj = renderer.backend as { isWebGPUBackend?: boolean };
    if (!backendObj?.isWebGPUBackend) return;

    // Sleep when idle after initial clear
    if (this.initialized && !this.needsClear && !hasDeposit) return;

    this.uDecayDt.value = Math.min(0.1, Math.max(0.001, dt));
    this.uClearFlag.value = this.needsClear ? 1.0 : 0.0;

    const passNode = this.pingPong === 0 ? this.computeA : this.computeB;
    try {
      renderer.compute(passNode);
      this.uActiveIndex.value = this.pingPong === 0 ? 0.0 : 1.0;
      this.pingPong = 1 - this.pingPong;
      this.needsClear = false;
      this.initialized = true;
    } catch {
      // Safe fallback if compute queue isn't ready yet during init
    }
  }

  public dispose(): void {
    this.texA.dispose();
    this.texB.dispose();
  }
}

export const ACTIVE_TRACK_RUBBER_SYSTEM = new DynamicTrackRubberSystem();
