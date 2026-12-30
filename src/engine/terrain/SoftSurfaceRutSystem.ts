import * as THREE from 'three/webgpu';
import { Vec3 as PhysVec3 } from '../physics/PhysicsMath';
import type { SurfaceType, WheelCarveInfo } from '../physics/PhysicsTypes';
import { PROVING_GROUND_ZONES } from './ProvingGroundLayout';

export type DeformableSurfaceKey = 'mud' | 'sand' | 'gravel';

export interface RutSampleResult {
  /** Net vertical surface offset in meters (negative in trough, positive on displaced side berm / mound) */
  heightOffsetM: number;
  /** Pure carved rut trough depth in meters (>= 0, unbounded) */
  rutDepthM: number;
  /** Displaced soil berm / pileup mound height in meters (>= 0, unbounded) */
  bermHeightM: number;
  /** Surface-specific detail channel: mud wetness/tread sheen, sand disturbance, gravel compaction [0..1] */
  detail: number;
  /** Surface normal slope contribution (dH/dx, dH/dz) from carved rut walls */
  gradX: number;
  gradZ: number;
}

export interface SurfaceRutProfile {
  key: DeformableSurfaceKey;
  bounds: { minX: number; maxX: number; minZ: number; maxZ: number };
  /** GPU HalfFloat heightmap resolution */
  gridW: number;
  gridH: number;
  /** Base Bekker-Wong single-pass sinkage at nominal wheel load (meters) */
  baseSoftnessM: number;
  /** Trough wall steepness exponent (higher = steeper cohesive clay walls; lower = slumped dry sand) */
  wallExponent: number;
  /** Width multiplier relative to physical tire width */
  widthScale: number;
  /** Displaced lateral edge berm height ratio relative to excavated depth (volume conservation) */
  bermScale: number;
  /** Berm lateral peak distance relative to half-trough width */
  bermPeakRatio: number;
  /** Berm lateral spread relative to half-trough width */
  bermSpreadRatio: number;
  /** Carving responsiveness rate */
  carveRate: number;
  /** Progressive digging gain for repeated passes / wheelspin (unlimited depth!) */
  progressiveDigGain: number;
  /** Whether tire lug/rib tread imprints are embossed into the trough floor */
  hasTreadRibs: boolean;
  /** Granular angle-of-repose or Bingham viscoplastic yield slope (tan(theta)) */
  criticalSlope: number;
  /** Relaxation flow rate [0..1] per step when slope exceeds criticalSlope */
  flowRate: number;
  /** Directional mound pileup gain when wheels spin/plow soil behind or ahead of the tire */
  moundPileGain: number;
  /** Physical maximum rut trough depth in meters (synced with GPU displacement clamp!) */
  maxDepthM: number;
  /** Physical maximum displaced berm/mound height in meters (synced with GPU displacement clamp!) */
  maxBermM: number;
}

const SURFACE_PROFILES: Record<DeformableSurfaceKey, SurfaceRutProfile> = {
  mud: {
    key: 'mud',
    bounds: PROVING_GROUND_ZONES.mudPit,
    gridW: 1536,
    gridH: 1280,
    baseSoftnessM: 0.16,
    wallExponent: 3.3,
    widthScale: 0.56,
    bermScale: 0.76,
    bermPeakRatio: 1.44,
    bermSpreadRatio: 0.54,
    carveRate: 7.0,
    progressiveDigGain: 0.045,
    hasTreadRibs: true,
    criticalSlope: 0.40,
    flowRate: 0.18,
    moundPileGain: 0.95,
    maxDepthM: 0.28,
    maxBermM: 0.22,
  },
  sand: {
    key: 'sand',
    bounds: PROVING_GROUND_ZONES.sandPad,
    gridW: 1536,
    gridH: 1280,
    baseSoftnessM: 0.13,
    wallExponent: 2.05,
    widthScale: 0.68,
    bermScale: 0.80,
    bermPeakRatio: 1.6,
    bermSpreadRatio: 0.78,
    carveRate: 8.2,
    progressiveDigGain: 0.052,
    hasTreadRibs: false,
    criticalSlope: 0.62,
    flowRate: 0.28,
    moundPileGain: 1.05,
    maxDepthM: 0.22,
    maxBermM: 0.18,
  },
  gravel: {
    key: 'gravel',
    bounds: PROVING_GROUND_ZONES.gravelStage,
    gridW: 1536,
    gridH: 1280,
    baseSoftnessM: 0.06,
    wallExponent: 3.0,
    widthScale: 0.58,
    bermScale: 0.72,
    bermPeakRatio: 1.48,
    bermSpreadRatio: 0.62,
    carveRate: 5.5,
    progressiveDigGain: 0.025,
    hasTreadRibs: false,
    criticalSlope: 0.84,
    flowRate: 0.14,
    moundPileGain: 0.85,
    maxDepthM: 0.14,
    maxBermM: 0.11,
  },
};

export const CLIPMAP_RES = 512;
export const CLIPMAP_SIZE_M = 36.0; // ~7.0 cm/texel sharp rolling clipmap around player vehicle

export const PERSISTENT_RES = 512;
export const PERSISTENT_MIN_X = -270;
export const PERSISTENT_MAX_X = 270;
export const PERSISTENT_MIN_Z = -270;
export const PERSISTENT_MAX_Z = 270;
export const PERSISTENT_SIZE_M = 540.0;

interface GenericSurfaceCarveSpec {
  baseSoftnessM: number;
  wallExponent: number;
  widthScale: number;
  bermScale: number;
  bermPeakRatio: number;
  bermSpreadRatio: number;
  carveRate: number;
  progressiveDigGain: number;
  maxDepthM: number;
  maxBermM: number;
  wearOnly?: boolean;
}

const GENERIC_SURFACE_SPECS: Record<SurfaceType, GenericSurfaceCarveSpec> = {
  mud: {
    baseSoftnessM: 0.16,
    wallExponent: 3.2,
    widthScale: 0.58,
    bermScale: 0.74,
    bermPeakRatio: 1.44,
    bermSpreadRatio: 0.56,
    carveRate: 6.5,
    progressiveDigGain: 0.045,
    maxDepthM: 0.28,
    maxBermM: 0.22,
  },
  sand: {
    baseSoftnessM: 0.13,
    wallExponent: 2.05,
    widthScale: 0.68,
    bermScale: 0.78,
    bermPeakRatio: 1.6,
    bermSpreadRatio: 0.8,
    carveRate: 8.0,
    progressiveDigGain: 0.052,
    maxDepthM: 0.22,
    maxBermM: 0.18,
  },
  gravel: {
    baseSoftnessM: 0.06,
    wallExponent: 3.0,
    widthScale: 0.58,
    bermScale: 0.7,
    bermPeakRatio: 1.48,
    bermSpreadRatio: 0.64,
    carveRate: 5.2,
    progressiveDigGain: 0.025,
    maxDepthM: 0.14,
    maxBermM: 0.11,
  },
  grass: {
    baseSoftnessM: 0.042,
    wallExponent: 2.7,
    widthScale: 0.56,
    bermScale: 0.64,
    bermPeakRatio: 1.46,
    bermSpreadRatio: 0.62,
    carveRate: 4.5,
    progressiveDigGain: 0.018,
    maxDepthM: 0.08,
    maxBermM: 0.06,
  },
  asphalt: {
    baseSoftnessM: 0.0,
    wallExponent: 2.8,
    widthScale: 0.54,
    bermScale: 0.0,
    bermPeakRatio: 1.4,
    bermSpreadRatio: 0.5,
    carveRate: 6.0,
    progressiveDigGain: 0.0,
    maxDepthM: 0.0,
    maxBermM: 0.0,
    wearOnly: true,
  },
  curb: {
    baseSoftnessM: 0.0,
    wallExponent: 2.8,
    widthScale: 0.54,
    bermScale: 0.0,
    bermPeakRatio: 1.4,
    bermSpreadRatio: 0.5,
    carveRate: 5.0,
    progressiveDigGain: 0.0,
    maxDepthM: 0.0,
    maxBermM: 0.0,
    wearOnly: true,
  },
};

const STAGING_SIZE = 256;
const HALF_ONE = THREE.DataUtils.toHalfFloat(1.0);
const HALF_ZERO = THREE.DataUtils.toHalfFloat(0.0);

const EMPTY_SAMPLE: RutSampleResult = {
  heightOffsetM: 0,
  rutDepthM: 0,
  bermHeightM: 0,
  detail: 0,
  gradX: 0,
  gradZ: 0,
};

/**
 * Unlimited-Height Float32 CPU / RGBA16Float (HalfFloatType) GPU Rut Heightmap.
 *
 * Channel layout (raw world meters, unbounded up to ±65,504 m):
 *  R = carved rut trough depth in meters (>= 0, unlimited)
 *  G = volume-conserved displaced berm/mound height in meters (>= 0, unlimited)
 *  B = compaction / surface wear / wetness sheen [0..1]
 *  A = 1.0
 */
export class SurfaceRutMap {
  public readonly profile: SurfaceRutProfile;
  public minX: number;
  public maxX: number;
  public minZ: number;
  public maxZ: number;
  public sizeX: number;
  public sizeZ: number;
  public readonly gridW: number;
  public readonly gridH: number;
  public cellSizeX: number;
  public cellSizeZ: number;

  // Exact Float32 meters on CPU (R=depthM, G=bermM, B=detail) — zero height ceiling!
  private readonly floatData: Float32Array;
  // Hardware-filterable RGBA16Float GPU texture backing array
  private readonly halfData: Uint16Array;
  public readonly dataTexture: THREE.DataTexture;

  private activeProfile: SurfaceRutProfile;
  private readonly prevWheelPos = new Map<string, { x: number; z: number }>();
  private readonly prevWheelAccumDt = new Map<string, number>();
  private hasCarvedData = false;

  private dirty = false;
  private fullUploadPending = true;
  private dirtyMinX = 0;
  private dirtyMaxX = 0;
  private dirtyMinZ = 0;
  private dirtyMaxZ = 0;

  // Localized fluid/granular relaxation window (auto-sleeps at 0.00 ms when idle)
  private relaxTimer = 0;
  private relaxMinX = 0;
  private relaxMaxX = 0;
  private relaxMinZ = 0;
  private relaxMaxZ = 0;
  private relaxAcc = 0;

  constructor(profile: SurfaceRutProfile) {
    this.profile = profile;
    this.activeProfile = profile;
    this.minX = profile.bounds.minX;
    this.maxX = profile.bounds.maxX;
    this.minZ = profile.bounds.minZ;
    this.maxZ = profile.bounds.maxZ;
    this.sizeX = this.maxX - this.minX;
    this.sizeZ = this.maxZ - this.minZ;
    this.gridW = profile.gridW;
    this.gridH = profile.gridH;
    this.cellSizeX = this.sizeX / (this.gridW - 1);
    this.cellSizeZ = this.sizeZ / (this.gridH - 1);

    const count = this.gridW * this.gridH;
    this.floatData = new Float32Array(count * 3);
    this.halfData = new Uint16Array(count * 4);
    for (let i = 0; i < count; i++) {
      this.halfData[i * 4 + 3] = HALF_ONE;
    }

    const tex = new THREE.DataTexture(
      this.halfData,
      this.gridW,
      this.gridH,
      THREE.RGBAFormat,
      THREE.HalfFloatType,
    );
    tex.name = `RutMapFloat16_${profile.key}`;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.generateMipmaps = false;
    tex.flipY = false;
    tex.colorSpace = THREE.NoColorSpace;
    tex.needsUpdate = true;
    this.dataTexture = tex;
  }

  public contains(x: number, z: number): boolean {
    return x >= this.minX && x <= this.maxX && z >= this.minZ && z <= this.maxZ;
  }

  /**
   * Repositions this rut map onto a new world-space XZ bounding box (e.g., Biķernieki
   * sand/gravel runoff traps) and clears prior rut data for a clean start.
   */
  public setBounds(
    bounds: { minX: number; maxX: number; minZ: number; maxZ: number },
    profileOverride?: SurfaceRutProfile,
  ): void {
    this.minX = bounds.minX;
    this.maxX = bounds.maxX;
    this.minZ = bounds.minZ;
    this.maxZ = bounds.maxZ;
    this.sizeX = Math.max(1, this.maxX - this.minX);
    this.sizeZ = Math.max(1, this.maxZ - this.minZ);
    this.cellSizeX = this.sizeX / (this.gridW - 1);
    this.cellSizeZ = this.sizeZ / (this.gridH - 1);
    this.activeProfile = profileOverride ?? this.profile;
    this.clearData();
  }

  public hasActiveFluidRelax(): boolean {
    return this.relaxTimer > 0;
  }

  public hasActiveRuts(): boolean {
    return this.hasCarvedData;
  }

  public hasRutActivityInUVRect(_u0: number, _v0: number, _u1: number, _v1: number): boolean {
    return this.hasCarvedData;
  }

  public getMaxReliefInUVRect(u0: number, v0: number, u1: number, v1: number): number {
    const cx = this.minX + (u0 + u1) * 0.5 * this.sizeX;
    const cz = this.minZ + (v0 + v1) * 0.5 * this.sizeZ;
    const s = this.sampleAt(cx, cz);
    return s.rutDepthM + s.bermHeightM;
  }

  /**
   * Stamps a carved tire trough + mass-conserving lateral edge berms with UNLIMITED depth/height.
   */
  public stampTireTrackPoint(
    wx: number,
    wz: number,
    fwdX: number,
    fwdZ: number,
    targetDepthM: number,
    tireWidthM: number,
    slipFactor = 0.0,
    lateralBias = 0.0,
    wakeFluid = false,
    extraDigM = 0.0,
  ): boolean {
    const p = this.activeProfile;
    const u = ((wx - this.minX) / this.sizeX) * (this.gridW - 1);
    const v = ((wz - this.minZ) / this.sizeZ) * (this.gridH - 1);

    const halfW = tireWidthM * p.widthScale;
    const footprintRadiusM = halfW * (p.bermPeakRatio + p.bermSpreadRatio * 1.85);
    const radX = Math.max(1, Math.ceil(footprintRadiusM / this.cellSizeX));
    const radZ = Math.max(1, Math.ceil(footprintRadiusM / this.cellSizeZ));

    const ix0 = Math.max(1, Math.floor(u) - radX);
    const ix1 = Math.min(this.gridW - 2, Math.ceil(u) + radX);
    const iz0 = Math.max(1, Math.floor(v) - radZ);
    const iz1 = Math.min(this.gridH - 2, Math.ceil(v) + radZ);
    if (ix0 > ix1 || iz0 > iz1) return false;

    const latX = -fwdZ;
    const latZ = fwdX;
    const bermPeakDist = halfW * p.bermPeakRatio;
    const invTwoBermVar = 1 / (2 * (halfW * p.bermSpreadRatio) ** 2);
    const invLongVar = 1 / (halfW * halfW * 2.1);

    const bermFactor = p.bermScale * (1.0 + Math.min(0.75, slipFactor * 0.65));
    const maxAcross = halfW * 1.42;
    const data = this.floatData;
    const clampedLatBias = Math.max(-0.55, Math.min(0.55, lateralBias));

    let anyChanged = false;

    for (let iz = iz0; iz <= iz1; iz++) {
      const dz = this.minZ + iz * this.cellSizeZ - wz;
      const rowOffset = iz * this.gridW;

      for (let ix = ix0; ix <= ix1; ix++) {
        const dx = this.minX + ix * this.cellSizeX - wx;

        const along = Math.abs(dx * fwdX + dz * fwdZ);
        const longFalloff = Math.exp(-(along * along) * invLongVar);
        if (longFalloff < 0.04) continue;

        const acrossSigned = dx * latX + dz * latZ;
        const across = Math.abs(acrossSigned);
        const o3 = (rowOffset + ix) * 3;

        // 1. Unlimited-depth tire trough profile
        if (across < maxAcross) {
          const normAcross = across / halfW;
          let troughProfile = Math.exp(-Math.pow(normAcross, p.wallExponent)) * longFalloff;

          if (p.hasTreadRibs && normAcross < 0.96) {
            const ribWave = 0.91 + 0.09 * Math.cos(normAcross * Math.PI * 3.0);
            const lugWave = 0.93 + 0.07 * Math.sin((wx * fwdX + wz * fwdZ) * 24.0 + across * 14.0);
            troughProfile *= ribWave * lugWave;
          }

          const curD = data[o3];
          const desiredD = Math.min(p.maxDepthM, Math.max(targetDepthM * troughProfile, curD + extraDigM * troughProfile));
          if (desiredD > curD + 0.0004) {
            data[o3] = desiredD;
            anyChanged = true;
            if (data[o3 + 1] > 0) {
              data[o3 + 1] *= Math.max(0, 1 - troughProfile * 0.85);
            }
          }

          const detailStrength = p.key === 'mud' ? 1.0 : p.key === 'sand' ? 0.92 : 0.86;
          const desiredDetail = Math.min(1.0, troughProfile * detailStrength);
          if (desiredDetail > data[o3 + 2] + 0.005) {
            data[o3 + 2] = desiredDetail;
            anyChanged = true;
          }
        }

        // 2. Volume-conserving displaced lateral edge berms (physically capped to match GPU shader)
        if (across > halfW * 0.62) {
          const bermDist = across - bermPeakDist;
          const bermProfile = Math.exp(-(bermDist * bermDist) * invTwoBermVar) * longFalloff;
          if (bermProfile > 0.04) {
            const sideDir = acrossSigned >= 0 ? 1 : -1;
            const sideBiasMult = 1.0 + sideDir * clampedLatBias;
            const clodNoise = 0.88 + 0.12 * Math.sin(ix * 0.63 + iz * 0.41);
            const curB = data[o3 + 1];
            const baseB = targetDepthM * bermFactor * sideBiasMult * bermProfile * clodNoise;
            const addB = extraDigM * bermFactor * sideBiasMult * bermProfile * clodNoise;
            const desiredB = Math.min(p.maxBermM, Math.max(baseB, curB + addB));
            if (desiredB > curB + 0.0004) {
              data[o3 + 1] = desiredB;
              anyChanged = true;
            }
          }
        }
      }
    }

    if (anyChanged) {
      this.hasCarvedData = true;
      this.markDirtyRect(ix0, ix1, iz0, iz1);
      if (wakeFluid) {
        this.wakeFluidRelaxRect(ix0, ix1, iz0, iz1);
      }
    }
    return anyChanged;
  }

  /**
   * Deposits an unbounded directional granular/fluid soil buildup mound IN FRONT OF or BEHIND a tire!
   */
  public depositSoilMound(
    wx: number,
    wz: number,
    fwdX: number,
    fwdZ: number,
    moundHeightAddM: number,
    radiusLongM: number,
    radiusLatM: number,
  ): boolean {
    if (moundHeightAddM <= 0.0004) return false;
    const u = ((wx - this.minX) / this.sizeX) * (this.gridW - 1);
    const v = ((wz - this.minZ) / this.sizeZ) * (this.gridH - 1);

    const maxRadM = Math.max(radiusLongM, radiusLatM) * 1.5;
    const radX = Math.max(1, Math.ceil(maxRadM / this.cellSizeX));
    const radZ = Math.max(1, Math.ceil(maxRadM / this.cellSizeZ));

    const ix0 = Math.max(1, Math.floor(u) - radX);
    const ix1 = Math.min(this.gridW - 2, Math.ceil(u) + radX);
    const iz0 = Math.max(1, Math.floor(v) - radZ);
    const iz1 = Math.min(this.gridH - 2, Math.ceil(v) + radZ);
    if (ix0 > ix1 || iz0 > iz1) return false;

    const latX = -fwdZ;
    const latZ = fwdX;
    const invLong = 1 / (2 * radiusLongM * radiusLongM);
    const invLat = 1 / (2 * radiusLatM * radiusLatM);
    const data = this.floatData;

    let anyChanged = false;

    for (let iz = iz0; iz <= iz1; iz++) {
      const dz = this.minZ + iz * this.cellSizeZ - wz;
      const rowOffset = iz * this.gridW;

      for (let ix = ix0; ix <= ix1; ix++) {
        const dx = this.minX + ix * this.cellSizeX - wx;
        const along = dx * fwdX + dz * fwdZ;
        const across = dx * latX + dz * latZ;
        const falloff = Math.exp(-(along * along) * invLong - (across * across) * invLat);
        if (falloff < 0.05) continue;

        const o3 = (rowOffset + ix) * 3;
        const addM = moundHeightAddM * falloff;

        const maxBermM = this.activeProfile.maxBermM;
        const curDepthM = data[o3];
        if (curDepthM > 0.002) {
          const fill = Math.min(curDepthM, addM * 0.75);
          data[o3] = Math.max(0, curDepthM - fill);
          const leftover = addM - fill;
          if (leftover > 0.0004) {
            data[o3 + 1] = Math.min(maxBermM, data[o3 + 1] + leftover);
          }
          anyChanged = true;
        } else {
          data[o3 + 1] = Math.min(maxBermM, data[o3 + 1] + addM);
          anyChanged = true;
        }

        const det = Math.min(1.0, falloff * 0.75);
        if (det > data[o3 + 2]) data[o3 + 2] = det;
      }
    }

    if (anyChanged) {
      this.hasCarvedData = true;
      this.markDirtyRect(ix0, ix1, iz0, iz1);
      this.wakeFluidRelaxRect(ix0, ix1, iz0, iz1);
    }
    return anyChanged;
  }

  private wakeFluidRelaxRect(ix0: number, ix1: number, iz0: number, iz1: number): void {
    const pad = 4;
    const x0 = Math.max(2, ix0 - pad);
    const x1 = Math.min(this.gridW - 3, ix1 + pad);
    const z0 = Math.max(2, iz0 - pad);
    const z1 = Math.min(this.gridH - 3, iz1 + pad);

    if (this.relaxTimer <= 0) {
      this.relaxMinX = x0;
      this.relaxMaxX = x1;
      this.relaxMinZ = z0;
      this.relaxMaxZ = z1;
    } else {
      if (x0 < this.relaxMinX) this.relaxMinX = x0;
      if (x1 > this.relaxMaxX) this.relaxMaxX = x1;
      if (z0 < this.relaxMinZ) this.relaxMinZ = z0;
      if (z1 > this.relaxMaxZ) this.relaxMaxZ = z1;
    }
    const maxSpan = 80;
    if (this.relaxMaxX - this.relaxMinX > maxSpan) {
      const cx = (x0 + x1) >> 1;
      this.relaxMinX = Math.max(2, cx - (maxSpan >> 1));
      this.relaxMaxX = Math.min(this.gridW - 3, cx + (maxSpan >> 1));
    }
    if (this.relaxMaxZ - this.relaxMinZ > maxSpan) {
      const cz = (z0 + z1) >> 1;
      this.relaxMinZ = Math.max(2, cz - (maxSpan >> 1));
      this.relaxMaxZ = Math.min(this.gridH - 3, cz + (maxSpan >> 1));
    }
    this.relaxTimer = 0.35;
  }

  public stepFluidRelaxation(dt: number): boolean {
    if (this.relaxTimer <= 0) return false;
    this.relaxTimer = Math.max(0, this.relaxTimer - dt);
    this.relaxAcc += dt;
    if (this.relaxAcc < 0.10) return false;
    this.relaxAcc = 0;

    const p = this.activeProfile;
    const data = this.floatData;
    const dxM = this.cellSizeX;
    const maxDeltaH = p.criticalSlope * dxM;
    const flow = p.flowRate;
    const gw = this.gridW;

    const x0 = Math.max(1, this.relaxMinX);
    const x1 = Math.min(this.gridW - 2, this.relaxMaxX);
    const z0 = Math.max(1, this.relaxMinZ);
    const z1 = Math.min(this.gridH - 2, this.relaxMaxZ);

    let anyMoved = false;

    for (let iz = z0; iz <= z1; iz++) {
      const row = iz * gw;
      for (let ix = x0; ix <= x1; ix++) {
        const o3 = (row + ix) * 3;
        const hc = data[o3 + 1] - data[o3];

        const neighbors = [o3 + 3, o3 - 3, o3 + gw * 3, o3 - gw * 3];
        for (let k = 0; k < 4; k++) {
          const no3 = neighbors[k];
          const hn = data[no3 + 1] - data[no3];
          const diff = hc - hn;
          if (diff <= maxDeltaH) continue;

          const transfer = (diff - maxDeltaH) * flow * 0.25;
          if (transfer < 0.001) continue;

          if (data[o3 + 1] >= transfer) {
            data[o3 + 1] -= transfer;
          } else {
            const rem = transfer - data[o3 + 1];
            data[o3 + 1] = 0;
            data[o3] = Math.min(p.maxDepthM, data[o3] + rem);
          }

          if (data[no3] >= transfer) {
            data[no3] -= transfer;
          } else {
            const rem = transfer - data[no3];
            data[no3] = 0;
            data[no3 + 1] = Math.min(p.maxBermM, data[no3 + 1] + rem);
          }
          anyMoved = true;
        }
      }
    }

    if (anyMoved) {
      this.markDirtyRect(x0, x1, z0, z1);
    }
    return anyMoved;
  }

  public carveWheel(info: WheelCarveInfo): number {
    const p = this.activeProfile;
    const margin = 0.8;
    if (
      info.worldX < this.minX + margin ||
      info.worldX > this.maxX - margin ||
      info.worldZ < this.minZ + margin ||
      info.worldZ > this.maxZ - margin
    ) {
      return 0;
    }

    const vxWheel = info.vxWheel ?? info.speedMs;
    const wheelRimVelMs = info.wheelRimVelMs ?? vxWheel;
    const latSlipVel = info.lateralSlipVelMs ?? 0;

    const currentDepth = this.sampleDepthFast(info.worldX, info.worldZ);
    const motionMag = Math.max(info.speedMs, Math.abs(wheelRimVelMs));

    // Require proper wheel movement or active spin before carving
    if (motionMag < 0.45 && info.slipMag < 0.25) {
      return currentDepth;
    }

    // Real-time dt accumulator per wheelId so 360 Hz substeps NEVER dig 6x too fast!
    const stepDt = Math.min(0.05, Math.max(0.0005, info.dt));
    const wKey = info.wheelId ?? '';
    const accumDt = wKey ? (this.prevWheelAccumDt.get(wKey) ?? 0) + stepDt : stepDt;
    if (wKey) this.prevWheelAccumDt.set(wKey, accumDt);

    // Distance-gate stamping at 360 Hz: stamp when wheel moved >= 8 cm or spun in place >= 25 ms
    let prevX = info.worldX;
    let prevZ = info.worldZ;
    let steps = 1;
    const spinDiff = wheelRimVelMs - vxWheel;
    const isSpinningInPlace = Math.abs(spinDiff) > 1.8 && info.fz > 350 && accumDt >= 0.025;
    if (wKey) {
      const prev = this.prevWheelPos.get(wKey);
      if (prev) {
        const dist = Math.hypot(info.worldX - prev.x, info.worldZ - prev.z);
        if (dist < 0.08 && !isSpinningInPlace) {
          return currentDepth;
        }
        if (dist >= 0.08 && dist <= 2.0) {
          prevX = prev.x;
          prevZ = prev.z;
          steps = Math.min(8, Math.max(1, Math.ceil(dist / 0.075)));
        }
      }
      this.prevWheelPos.set(wKey, { x: info.worldX, z: info.worldZ });
      this.prevWheelAccumDt.set(wKey, 0);
    }

    const effDt = Math.min(0.08, accumDt);
    const loadNorm = Math.min(3.0, Math.max(0.05, info.fz / 3400));
    const slipDig = 1.0 + Math.min(2.0, info.slipMag * (p.key === 'gravel' ? 1.55 : 1.35));
    const speedSkim = 1.0 / (1.0 + info.speedMs * 0.015);

    // Physically bounded progressive digging (single pass carves Bekker-Wong sinkage; spin digs down to maxDepthM!)
    const singlePassDepth = Math.min(
      p.maxDepthM,
      p.baseSoftnessM * Math.pow(loadNorm, 0.72) * slipDig * speedSkim,
    );
    const extraDigM =
      p.progressiveDigGain *
      Math.pow(loadNorm, 0.75) *
      (0.35 + Math.min(2.0, info.slipMag) * 1.45) *
      effDt *
      1.6;

    const nextDepth = Math.min(p.maxDepthM, Math.max(singlePassDepth, currentDepth + extraDigM));

    const fLen = Math.hypot(info.forwardX, info.forwardZ);
    const fx = fLen > 1e-4 ? info.forwardX / fLen : 0;
    const fz = fLen > 1e-4 ? info.forwardZ / fLen : -1;
    const latBias = Math.max(-0.55, Math.min(0.55, -latSlipVel * 0.14));

    for (let s = 1; s <= steps; s++) {
      const t = s / steps;
      const sx = prevX + (info.worldX - prevX) * t;
      const sz = prevZ + (info.worldZ - prevZ) * t;
      this.stampTireTrackPoint(
        sx,
        sz,
        fx,
        fz,
        nextDepth,
        info.tireWidthM,
        info.slipMag,
        latBias,
        s === steps,
        extraDigM / steps,
      );
    }

    // Directional wheelspin roost mound & braking bow-wave mound (capped cleanly at maxBermM!)
    const excavatedStepM =
      Math.max(0, nextDepth - currentDepth) + Math.min(2.0, info.slipMag) * 0.015 * effDt;
    if (Math.abs(spinDiff) > 1.2 && info.fz > 300) {
      const ejectSign = -Math.sign(spinDiff);
      const throwDist = 0.5 + Math.min(0.6, Math.abs(spinDiff) * 0.045);
      const pileAdd = Math.min(
        0.025,
        (excavatedStepM * 0.95 + Math.abs(spinDiff) * 0.0025 * effDt) * p.moundPileGain,
      );
      this.depositSoilMound(
        info.worldX + fx * ejectSign * throwDist,
        info.worldZ + fz * ejectSign * throwDist,
        fx,
        fz,
        pileAdd,
        0.36,
        info.tireWidthM * 0.74,
      );
    }

    if (Math.abs(vxWheel) > 0.85 && info.fz > 350) {
      const travelSign = Math.sign(vxWheel);
      const isBrakingWedge = spinDiff * travelSign < -0.4;
      const plowFactor = isBrakingWedge ? 1.25 : currentDepth > 0.04 ? 0.45 : 0;
      if (plowFactor > 0) {
        const bowDist = 0.45 + (isBrakingWedge ? 0.14 : 0.06);
        const bowAdd = Math.min(
          0.02,
          (excavatedStepM * 0.85 + Math.abs(vxWheel) * 0.0014 * effDt) *
            plowFactor *
            p.moundPileGain,
        );
        this.depositSoilMound(
          info.worldX + fx * travelSign * bowDist,
          info.worldZ + fz * travelSign * bowDist,
          fx,
          fz,
          bowAdd,
          0.28,
          info.tireWidthM * 0.8,
        );
      }
    }

    return nextDepth;
  }

  private sampleDepthFast(wx: number, wz: number): number {
    const u = ((wx - this.minX) / this.sizeX) * (this.gridW - 1);
    const v = ((wz - this.minZ) / this.sizeZ) * (this.gridH - 1);
    const ix = Math.max(0, Math.min(this.gridW - 1, Math.round(u)));
    const iz = Math.max(0, Math.min(this.gridH - 1, Math.round(v)));
    return this.floatData[(iz * this.gridW + ix) * 3];
  }

  public sampleAt(wx: number, wz: number): RutSampleResult {
    const u = ((wx - this.minX) / this.sizeX) * (this.gridW - 1);
    const v = ((wz - this.minZ) / this.sizeZ) * (this.gridH - 1);

    const x0 = Math.max(0, Math.min(this.gridW - 2, Math.floor(u)));
    const z0 = Math.max(0, Math.min(this.gridH - 2, Math.floor(v)));
    const fx = Math.max(0, Math.min(1, u - x0));
    const fz = Math.max(0, Math.min(1, v - z0));

    const data = this.floatData;
    const o00 = (z0 * this.gridW + x0) * 3;
    const o10 = o00 + 3;
    const o01 = o00 + this.gridW * 3;
    const o11 = o01 + 3;

    const bilerpCh = (ch: number): number => {
      const a = data[o00 + ch] + (data[o10 + ch] - data[o00 + ch]) * fx;
      const b = data[o01 + ch] + (data[o11 + ch] - data[o01 + ch]) * fx;
      return a + (b - a) * fz;
    };

    const r = bilerpCh(0);
    const b = bilerpCh(1);
    const detail = bilerpCh(2);
    const heightOffsetM = b - r;

    const xm = Math.max(0, x0 - 1);
    const xp = Math.min(this.gridW - 1, x0 + 1);
    const zm = Math.max(0, z0 - 1);
    const zp = Math.min(this.gridH - 1, z0 + 1);

    const hAt = (ix: number, iz: number): number => {
      const o = (iz * this.gridW + ix) * 3;
      return data[o + 1] - data[o];
    };

    const gradX = Math.max(
      -0.85,
      Math.min(0.85, (hAt(xp, z0) - hAt(xm, z0)) / Math.max(0.05, (xp - xm) * this.cellSizeX)),
    );
    const gradZ = Math.max(
      -0.85,
      Math.min(0.85, (hAt(x0, zp) - hAt(x0, zm)) / Math.max(0.05, (zp - zm) * this.cellSizeZ)),
    );

    return { heightOffsetM, rutDepthM: r, bermHeightM: b, detail, gradX, gradZ };
  }

  private markDirtyRect(x0: number, x1: number, z0: number, z1: number): void {
    if (!this.dirty) {
      this.dirty = true;
      this.dirtyMinX = x0;
      this.dirtyMaxX = x1;
      this.dirtyMinZ = z0;
      this.dirtyMaxZ = z1;
    } else {
      if (x0 < this.dirtyMinX) this.dirtyMinX = x0;
      if (x1 > this.dirtyMaxX) this.dirtyMaxX = x1;
      if (z0 < this.dirtyMinZ) this.dirtyMinZ = z0;
      if (z1 > this.dirtyMaxZ) this.dirtyMaxZ = z1;
    }
  }

  public clearData(): void {
    this.floatData.fill(0);
    const count = this.gridW * this.gridH;
    for (let i = 0; i < count; i++) {
      const o4 = i * 4;
      this.halfData[o4] = HALF_ZERO;
      this.halfData[o4 + 1] = HALF_ZERO;
      this.halfData[o4 + 2] = HALF_ZERO;
      this.halfData[o4 + 3] = HALF_ONE;
    }
    this.prevWheelPos.clear();
    this.prevWheelAccumDt.clear();
    this.hasCarvedData = false;
    this.relaxTimer = 0;
    this.fullUploadPending = true;
    this.dirty = true;
    this.dirtyMinX = 0;
    this.dirtyMaxX = this.gridW - 1;
    this.dirtyMinZ = 0;
    this.dirtyMaxZ = this.gridH - 1;
  }

  public markFullDirty(): void {
    this.fullUploadPending = true;
    this.dirty = true;
    this.dirtyMinX = 0;
    this.dirtyMaxX = this.gridW - 1;
    this.dirtyMinZ = 0;
    this.dirtyMaxZ = this.gridH - 1;
  }

  public flushToGPU(
    renderer: THREE.WebGPURenderer | null,
    stagingData: Uint16Array,
    stagingTex: THREE.DataTexture,
  ): boolean {
    if (!this.dirty) return false;

    const x0 = Math.max(0, this.dirtyMinX);
    const x1 = Math.min(this.gridW - 1, this.dirtyMaxX);
    const z0 = Math.max(0, this.dirtyMinZ);
    const z1 = Math.min(this.gridH - 1, this.dirtyMaxZ);

    const toHalf = THREE.DataUtils.toHalfFloat;
    const fData = this.floatData;
    const hData = this.halfData;
    const gw = this.gridW;

    // Pack only the dirty rectangle from Float32 meters -> IEEE float16
    for (let iz = z0; iz <= z1; iz++) {
      const row = iz * gw;
      for (let ix = x0; ix <= x1; ix++) {
        const idx = row + ix;
        const f3 = idx * 3;
        const h4 = idx * 4;
        hData[h4] = toHalf(fData[f3]);
        hData[h4 + 1] = toHalf(fData[f3 + 1]);
        hData[h4 + 2] = toHalf(fData[f3 + 2]);
        hData[h4 + 3] = HALF_ONE;
      }
    }

    if (this.fullUploadPending || !renderer) {
      this.dataTexture.needsUpdate = true;
      this.fullUploadPending = false;
    } else {
      const srcRegion = new THREE.Box2();
      const dstPos = new THREE.Vector2();

      for (let cz = z0; cz <= z1; cz += STAGING_SIZE) {
        const ch = Math.min(STAGING_SIZE, z1 - cz + 1);
        for (let cx = x0; cx <= x1; cx += STAGING_SIZE) {
          const cw = Math.min(STAGING_SIZE, x1 - cx + 1);
          const rowElems = cw * 4;
          for (let row = 0; row < ch; row++) {
            const srcStart = ((cz + row) * gw + cx) * 4;
            const dstStart = row * STAGING_SIZE * 4;
            stagingData.set(hData.subarray(srcStart, srcStart + rowElems), dstStart);
          }

          stagingTex.needsUpdate = true;
          srcRegion.min.set(0, 0);
          srcRegion.max.set(cw, ch);
          dstPos.set(cx, cz);

          try {
            renderer.copyTextureToTexture(stagingTex, this.dataTexture, srcRegion, dstPos);
          } catch {
            this.dataTexture.needsUpdate = true;
          }
        }
      }
    }

    this.dirty = false;
    return true;
  }

  public dispose(): void {
    this.dataTexture.dispose();
  }
}

/**
 * Unlimited-Height Shared World-Space Rut Grid (Float32 CPU + RGBA16Float GPU):
 *  - Rolling Local Clipmap (512×512 over 36m, ~7cm/texel) centered on the player car
 *  - Persistent World Track History Map (512×512 over 540m)
 */
export class WorldRutGrid {
  public readonly gridW: number;
  public readonly gridH: number;
  public readonly sizeX: number;
  public readonly sizeZ: number;
  public readonly cellSizeX: number;
  public readonly cellSizeZ: number;

  public minX: number;
  public minZ: number;
  public maxX: number;
  public maxZ: number;

  private readonly floatData: Float32Array;
  private scratchFloat: Float32Array | null = null;
  private readonly halfData: Uint16Array;
  public readonly dataTexture: THREE.DataTexture;

  private dirty = false;
  private fullUploadPending = true;
  private dirtyMinX = 0;
  private dirtyMaxX = 0;
  private dirtyMinZ = 0;
  private dirtyMaxZ = 0;

  constructor(
    name: string,
    gridW: number,
    gridH: number,
    minX: number,
    minZ: number,
    sizeX: number,
    sizeZ: number,
  ) {
    this.gridW = gridW;
    this.gridH = gridH;
    this.minX = minX;
    this.minZ = minZ;
    this.sizeX = sizeX;
    this.sizeZ = sizeZ;
    this.maxX = minX + sizeX;
    this.maxZ = minZ + sizeZ;
    this.cellSizeX = sizeX / (gridW - 1);
    this.cellSizeZ = sizeZ / (gridH - 1);

    const count = gridW * gridH;
    this.floatData = new Float32Array(count * 3);
    this.halfData = new Uint16Array(count * 4);
    for (let i = 0; i < count; i++) {
      this.halfData[i * 4 + 3] = HALF_ONE;
    }

    const tex = new THREE.DataTexture(
      this.halfData,
      gridW,
      gridH,
      THREE.RGBAFormat,
      THREE.HalfFloatType,
    );
    tex.name = name;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.generateMipmaps = false;
    tex.flipY = false;
    tex.colorSpace = THREE.NoColorSpace;
    tex.needsUpdate = true;
    this.dataTexture = tex;
  }

  public contains(wx: number, wz: number): boolean {
    return wx >= this.minX && wx <= this.maxX && wz >= this.minZ && wz <= this.maxZ;
  }

  public recenterRolling(
    centerX: number,
    centerZ: number,
    fallbackSample: (wx: number, wz: number) => RutSampleResult,
  ): boolean {
    const targetMinX = Math.round((centerX - this.sizeX * 0.5) / this.cellSizeX) * this.cellSizeX;
    const targetMinZ = Math.round((centerZ - this.sizeZ * 0.5) / this.cellSizeZ) * this.cellSizeZ;

    const shiftX = Math.round((targetMinX - this.minX) / this.cellSizeX);
    const shiftZ = Math.round((targetMinZ - this.minZ) / this.cellSizeZ);
    // Hysteresis of 42 texels (~3.0 m) so recentering is rare & zero-overhead during normal driving
    if (Math.abs(shiftX) < 42 && Math.abs(shiftZ) < 42) return false;

    const gw = this.gridW;
    const gh = this.gridH;
    if (!this.scratchFloat) {
      this.scratchFloat = new Float32Array(gw * gh * 3);
    }

    const src = this.floatData;
    const dst = this.scratchFloat;
    const newMinX = this.minX + shiftX * this.cellSizeX;
    const newMinZ = this.minZ + shiftZ * this.cellSizeZ;

    const copyMinX = Math.max(0, -shiftX);
    const copyMaxX = Math.min(gw, gw - shiftX);
    const copySpan = Math.max(0, copyMaxX - copyMinX);

    for (let z = 0; z < gh; z++) {
      const srcZ = z + shiftZ;
      const dstRow = z * gw;
      const wz = newMinZ + z * this.cellSizeZ;

      if (srcZ < 0 || srcZ >= gh) {
        for (let x = 0; x < gw; x++) {
          const o3 = (dstRow + x) * 3;
          const s = fallbackSample(newMinX + x * this.cellSizeX, wz);
          dst[o3] = s.rutDepthM;
          dst[o3 + 1] = s.bermHeightM;
          dst[o3 + 2] = s.detail;
        }
        continue;
      }

      if (copySpan > 0) {
        const srcStart = (srcZ * gw + (copyMinX + shiftX)) * 3;
        const dstStart = (dstRow + copyMinX) * 3;
        dst.set(src.subarray(srcStart, srcStart + copySpan * 3), dstStart);
      }

      for (let x = 0; x < copyMinX; x++) {
        const o3 = (dstRow + x) * 3;
        const s = fallbackSample(newMinX + x * this.cellSizeX, wz);
        dst[o3] = s.rutDepthM;
        dst[o3 + 1] = s.bermHeightM;
        dst[o3 + 2] = s.detail;
      }
      for (let x = copyMaxX; x < gw; x++) {
        const o3 = (dstRow + x) * 3;
        const s = fallbackSample(newMinX + x * this.cellSizeX, wz);
        dst[o3] = s.rutDepthM;
        dst[o3 + 1] = s.bermHeightM;
        dst[o3 + 2] = s.detail;
      }
    }

    this.floatData.set(dst);
    this.minX = newMinX;
    this.minZ = newMinZ;
    this.maxX = newMinX + this.sizeX;
    this.maxZ = newMinZ + this.sizeZ;
    this.fullUploadPending = true;
    this.dirty = true;
    this.dirtyMinX = 0;
    this.dirtyMaxX = gw - 1;
    this.dirtyMinZ = 0;
    this.dirtyMaxZ = gh - 1;
    return true;
  }

  public stampVolumeConserving(
    wx: number,
    wz: number,
    fwdX: number,
    fwdZ: number,
    targetDepthM: number,
    tireWidthM: number,
    spec: GenericSurfaceCarveSpec,
    slipFactor: number,
    lateralBias: number,
    wearIntensity: number,
    extraDigM = 0.0,
  ): boolean {
    const u = ((wx - this.minX) / this.sizeX) * (this.gridW - 1);
    const v = ((wz - this.minZ) / this.sizeZ) * (this.gridH - 1);

    const halfW = tireWidthM * spec.widthScale;
    const footprintRadiusM = spec.wearOnly
      ? halfW * 1.45
      : halfW * (spec.bermPeakRatio + spec.bermSpreadRatio * 1.85);
    const radX = Math.max(1, Math.ceil(footprintRadiusM / this.cellSizeX));
    const radZ = Math.max(1, Math.ceil(footprintRadiusM / this.cellSizeZ));

    const ix0 = Math.max(1, Math.floor(u) - radX);
    const ix1 = Math.min(this.gridW - 2, Math.ceil(u) + radX);
    const iz0 = Math.max(1, Math.floor(v) - radZ);
    const iz1 = Math.min(this.gridH - 2, Math.ceil(v) + radZ);
    if (ix0 > ix1 || iz0 > iz1) return false;

    const latX = -fwdZ;
    const latZ = fwdX;
    const bermPeakDist = halfW * spec.bermPeakRatio;
    const invTwoBermVar = 1 / (2 * (halfW * spec.bermSpreadRatio) ** 2);
    const invLongVar = 1 / (halfW * halfW * 2.1);
    const bermFactor = spec.bermScale * (1.0 + Math.min(0.65, slipFactor * 0.55));
    const maxAcross = halfW * 1.38;
    const clampedLatBias = Math.max(-0.55, Math.min(0.55, lateralBias));
    const data = this.floatData;

    let anyChanged = false;

    for (let iz = iz0; iz <= iz1; iz++) {
      const dz = this.minZ + iz * this.cellSizeZ - wz;
      const rowOffset = iz * this.gridW;

      for (let ix = ix0; ix <= ix1; ix++) {
        const dx = this.minX + ix * this.cellSizeX - wx;
        const along = Math.abs(dx * fwdX + dz * fwdZ);
        const longFalloff = Math.exp(-(along * along) * invLongVar);
        if (longFalloff < 0.04) continue;

        const acrossSigned = dx * latX + dz * latZ;
        const across = Math.abs(acrossSigned);
        const o3 = (rowOffset + ix) * 3;

        if (across < maxAcross) {
          const normAcross = across / halfW;
          const profile = Math.exp(-Math.pow(normAcross, spec.wallExponent)) * longFalloff;

          if (!spec.wearOnly && (targetDepthM > 0.0005 || extraDigM > 0.0002)) {
            const curD = data[o3];
            const desiredD = Math.min(spec.maxDepthM, Math.max(targetDepthM * profile, curD + extraDigM * profile));
            if (desiredD > curD + 0.0004) {
              data[o3] = desiredD;
              anyChanged = true;
              if (data[o3 + 1] > 0) {
                data[o3 + 1] *= Math.max(0, 1 - profile * 0.85);
              }
            }
          }

          const desiredWear = Math.min(1.0, profile * wearIntensity);
          if (desiredWear > data[o3 + 2] + 0.005) {
            data[o3 + 2] = desiredWear;
            anyChanged = true;
          }
        }

        if (!spec.wearOnly && targetDepthM > 0.001 && across > halfW * 0.62) {
          const bermDist = across - bermPeakDist;
          const bermProfile = Math.exp(-(bermDist * bermDist) * invTwoBermVar) * longFalloff;
          if (bermProfile > 0.04) {
            const sideDir = acrossSigned >= 0 ? 1 : -1;
            const sideBiasMult = 1.0 + sideDir * clampedLatBias;
            const curB = data[o3 + 1];
            const baseB = targetDepthM * bermFactor * sideBiasMult * bermProfile;
            const addB = extraDigM * bermFactor * sideBiasMult * bermProfile;
            const desiredB = Math.min(spec.maxBermM, Math.max(baseB, curB + addB));
            if (desiredB > curB + 0.0004) {
              data[o3 + 1] = desiredB;
              anyChanged = true;
            }
          }
        }
      }
    }

    if (anyChanged) {
      if (!this.dirty) {
        this.dirty = true;
        this.dirtyMinX = ix0;
        this.dirtyMaxX = ix1;
        this.dirtyMinZ = iz0;
        this.dirtyMaxZ = iz1;
      } else {
        if (ix0 < this.dirtyMinX) this.dirtyMinX = ix0;
        if (ix1 > this.dirtyMaxX) this.dirtyMaxX = ix1;
        if (iz0 < this.dirtyMinZ) this.dirtyMinZ = iz0;
        if (iz1 > this.dirtyMaxZ) this.dirtyMaxZ = iz1;
      }
    }
    return anyChanged;
  }

  public sampleAt(wx: number, wz: number): RutSampleResult {
    const u = ((wx - this.minX) / this.sizeX) * (this.gridW - 1);
    const v = ((wz - this.minZ) / this.sizeZ) * (this.gridH - 1);
    if (u < 0 || u > this.gridW - 1 || v < 0 || v > this.gridH - 1) return EMPTY_SAMPLE;

    const x0 = Math.max(0, Math.min(this.gridW - 2, Math.floor(u)));
    const z0 = Math.max(0, Math.min(this.gridH - 2, Math.floor(v)));
    const fx = Math.max(0, Math.min(1, u - x0));
    const fz = Math.max(0, Math.min(1, v - z0));

    const data = this.floatData;
    const o00 = (z0 * this.gridW + x0) * 3;
    const o10 = o00 + 3;
    const o01 = o00 + this.gridW * 3;
    const o11 = o01 + 3;

    const bilerpCh = (ch: number): number => {
      const a = data[o00 + ch] + (data[o10 + ch] - data[o00 + ch]) * fx;
      const b = data[o01 + ch] + (data[o11 + ch] - data[o01 + ch]) * fx;
      return a + (b - a) * fz;
    };

    const r = bilerpCh(0);
    const b = bilerpCh(1);
    const detail = bilerpCh(2);
    const heightOffsetM = b - r;

    const xm = Math.max(0, x0 - 1);
    const xp = Math.min(this.gridW - 1, x0 + 1);
    const zm = Math.max(0, z0 - 1);
    const zp = Math.min(this.gridH - 1, z0 + 1);

    const hAt = (ix: number, iz: number): number => {
      const o = (iz * this.gridW + ix) * 3;
      return data[o + 1] - data[o];
    };

    const gradX = Math.max(
      -0.85,
      Math.min(0.85, (hAt(xp, z0) - hAt(xm, z0)) / Math.max(0.05, (xp - xm) * this.cellSizeX)),
    );
    const gradZ = Math.max(
      -0.85,
      Math.min(0.85, (hAt(x0, zp) - hAt(x0, zm)) / Math.max(0.05, (zp - zm) * this.cellSizeZ)),
    );

    return { heightOffsetM, rutDepthM: r, bermHeightM: b, detail, gradX, gradZ };
  }

  public clearData(): void {
    this.floatData.fill(0);
    const count = this.gridW * this.gridH;
    for (let i = 0; i < count; i++) {
      const o4 = i * 4;
      this.halfData[o4] = HALF_ZERO;
      this.halfData[o4 + 1] = HALF_ZERO;
      this.halfData[o4 + 2] = HALF_ZERO;
      this.halfData[o4 + 3] = HALF_ONE;
    }
    this.fullUploadPending = true;
    this.dirty = true;
    this.dirtyMinX = 0;
    this.dirtyMaxX = this.gridW - 1;
    this.dirtyMinZ = 0;
    this.dirtyMaxZ = this.gridH - 1;
  }

  public flushToGPU(
    renderer: THREE.WebGPURenderer | null,
    stagingData: Uint16Array,
    stagingTex: THREE.DataTexture,
  ): boolean {
    if (!this.dirty) return false;

    const x0 = Math.max(0, this.dirtyMinX);
    const x1 = Math.min(this.gridW - 1, this.dirtyMaxX);
    const z0 = Math.max(0, this.dirtyMinZ);
    const z1 = Math.min(this.gridH - 1, this.dirtyMaxZ);

    const toHalf = THREE.DataUtils.toHalfFloat;
    const fData = this.floatData;
    const hData = this.halfData;
    const gw = this.gridW;

    for (let iz = z0; iz <= z1; iz++) {
      const row = iz * gw;
      for (let ix = x0; ix <= x1; ix++) {
        const idx = row + ix;
        const f3 = idx * 3;
        const h4 = idx * 4;
        hData[h4] = toHalf(fData[f3]);
        hData[h4 + 1] = toHalf(fData[f3 + 1]);
        hData[h4 + 2] = toHalf(fData[f3 + 2]);
        hData[h4 + 3] = HALF_ONE;
      }
    }

    if (this.fullUploadPending || !renderer) {
      this.dataTexture.needsUpdate = true;
      this.fullUploadPending = false;
    } else {
      const srcRegion = new THREE.Box2();
      const dstPos = new THREE.Vector2();
      for (let cz = z0; cz <= z1; cz += STAGING_SIZE) {
        const ch = Math.min(STAGING_SIZE, z1 - cz + 1);
        for (let cx = x0; cx <= x1; cx += STAGING_SIZE) {
          const cw = Math.min(STAGING_SIZE, x1 - cx + 1);
          const rowElems = cw * 4;
          for (let row = 0; row < ch; row++) {
            const srcStart = ((cz + row) * gw + cx) * 4;
            const dstStart = row * STAGING_SIZE * 4;
            stagingData.set(hData.subarray(srcStart, srcStart + rowElems), dstStart);
          }
          stagingTex.needsUpdate = true;
          srcRegion.min.set(0, 0);
          srcRegion.max.set(cw, ch);
          dstPos.set(cx, cz);
          try {
            renderer.copyTextureToTexture(stagingTex, this.dataTexture, srcRegion, dstPos);
          } catch {
            this.dataTexture.needsUpdate = true;
          }
        }
      }
    }

    this.dirty = false;
    return true;
  }

  public dispose(): void {
    this.dataTexture.dispose();
  }
}

export class SoftSurfaceRutSystem {
  public readonly maps: Record<DeformableSurfaceKey, SurfaceRutMap>;
  /** High-resolution chunked/tiled rut map per active Biķernieki runoff zone (512×512 each) */
  public readonly circuitZoneTiles = new Map<string, SurfaceRutMap>();
  /** Tier 1: High-res rolling clipmap centered around the player car (512×512 over 36m, ~7cm/texel) */
  public readonly localClipmap: WorldRutGrid;
  /** Tier 2: Persistent full-world track history map (512×512 over 540m) */
  public readonly persistentMap: WorldRutGrid;

  private readonly stagingData: Uint16Array;
  private readonly stagingTex: THREE.DataTexture;
  private readonly prevWheelWorldPos = new Map<string, { x: number; z: number }>();

  constructor() {
    this.maps = {
      mud: new SurfaceRutMap(SURFACE_PROFILES.mud),
      sand: new SurfaceRutMap(SURFACE_PROFILES.sand),
      gravel: new SurfaceRutMap(SURFACE_PROFILES.gravel),
    };

    this.localClipmap = new WorldRutGrid(
      'LocalRutClipmap_Float16',
      CLIPMAP_RES,
      CLIPMAP_RES,
      -CLIPMAP_SIZE_M * 0.5,
      -CLIPMAP_SIZE_M * 0.5,
      CLIPMAP_SIZE_M,
      CLIPMAP_SIZE_M,
    );

    this.persistentMap = new WorldRutGrid(
      'PersistentTrackRutMap_Float16',
      PERSISTENT_RES,
      PERSISTENT_RES,
      PERSISTENT_MIN_X,
      PERSISTENT_MIN_Z,
      PERSISTENT_SIZE_M,
      PERSISTENT_SIZE_M,
    );

    this.stagingData = new Uint16Array(STAGING_SIZE * STAGING_SIZE * 4);
    this.stagingTex = new THREE.DataTexture(
      this.stagingData,
      STAGING_SIZE,
      STAGING_SIZE,
      THREE.RGBAFormat,
      THREE.HalfFloatType,
    );
    this.stagingTex.name = 'RutMapFloat16_Staging256';
    this.stagingTex.minFilter = THREE.NearestFilter;
    this.stagingTex.magFilter = THREE.NearestFilter;
    this.stagingTex.generateMipmaps = false;
    this.stagingTex.flipY = false;
    this.stagingTex.colorSpace = THREE.NoColorSpace;

    this.seedInitialTrackRuts();
  }

  public getMap(key: DeformableSurfaceKey): SurfaceRutMap {
    return this.maps[key];
  }

  /**
   * Reconfigures the 3 dedicated high-resolution deformable rut maps to tightly cover
   * the real Biķernieki Circuit sand traps (Eizenšteina Hairpin & Smilšu kalns) and
   * gravel runoff traps (West/North + East/South forest sweepers).
   */
  public configureCircuitRunoffMaps(
    sandBounds: { minX: number; maxX: number; minZ: number; maxZ: number },
    gravelWestBounds: { minX: number; maxX: number; minZ: number; maxZ: number },
    gravelEastBounds: { minX: number; maxX: number; minZ: number; maxZ: number },
  ): void {
    this.maps.sand.setBounds(sandBounds, SURFACE_PROFILES.sand);
    this.maps.gravel.setBounds(gravelWestBounds, SURFACE_PROFILES.gravel);
    this.maps.mud.setBounds(gravelEastBounds, SURFACE_PROFILES.gravel);
    this.localClipmap.clearData();
    this.persistentMap.clearData();
    this.prevWheelWorldPos.clear();
  }

  /**
   * Creates one tightly-fitted 512×512 high-resolution tiled rut map per active
   * Biķernieki sand/gravel runoff zone (~8–14 cm/texel sharpness, zero wasted area).
   */
  public configureCircuitRunoffZones(
    zones: ReadonlyArray<{
      id: string;
      surface: 'sand' | 'gravel';
      bounds: { minX: number; maxX: number; minZ: number; maxZ: number };
    }>,
  ): void {
    for (const tile of this.circuitZoneTiles.values()) {
      tile.dispose();
    }
    this.circuitZoneTiles.clear();

    for (const zone of zones) {
      const baseProf = zone.surface === 'sand' ? SURFACE_PROFILES.sand : SURFACE_PROFILES.gravel;
      const paddedBounds = {
        minX: zone.bounds.minX - 2.5,
        maxX: zone.bounds.maxX + 2.5,
        minZ: zone.bounds.minZ - 2.5,
        maxZ: zone.bounds.maxZ + 2.5,
      };
      const tileProf: SurfaceRutProfile = {
        ...baseProf,
        bounds: paddedBounds,
        gridW: 512,
        gridH: 512,
      };
      const tile = new SurfaceRutMap(tileProf);
      tile.dataTexture.name = `CircuitRutTile_${zone.id}`;
      this.circuitZoneTiles.set(zone.id, tile);
    }

    this.localClipmap.clearData();
    this.persistentMap.clearData();
    this.prevWheelWorldPos.clear();
  }

  public getCircuitZoneTile(zoneId: string): SurfaceRutMap | null {
    return this.circuitZoneTiles.get(zoneId) ?? null;
  }

  public flushCircuitZoneTiles(renderer: THREE.WebGPURenderer | null, dt: number): void {
    for (const tile of this.circuitZoneTiles.values()) {
      if (dt > 0 && tile.hasActiveFluidRelax()) {
        tile.stepFluidRelaxation(dt);
      }
      tile.flushToGPU(renderer, this.stagingData, this.stagingTex);
    }
  }

  public syncClipmapCenter(worldX: number, worldZ: number): boolean {
    return this.localClipmap.recenterRolling(worldX, worldZ, (wx, wz) =>
      this.sampleHistoryAt(wx, wz),
    );
  }

  private resolveMapAt(wx: number, wz: number): SurfaceRutMap | null {
    if (this.circuitZoneTiles.size > 0) {
      for (const tile of this.circuitZoneTiles.values()) {
        if (tile.contains(wx, wz)) return tile;
      }
    }
    if (this.maps.mud.contains(wx, wz)) return this.maps.mud;
    if (this.maps.sand.contains(wx, wz)) return this.maps.sand;
    if (this.maps.gravel.contains(wx, wz)) return this.maps.gravel;
    return null;
  }

  private sampleHistoryAt(wx: number, wz: number): RutSampleResult {
    const padMap = this.resolveMapAt(wx, wz);
    if (padMap) return padMap.sampleAt(wx, wz);
    return this.persistentMap.sampleAt(wx, wz);
  }

  public seedInitialTrackRuts(): void {
    const halfTrack = 0.86;

    // 1. MUD PIT: Deep glossy clay-walled off-road S-curve
    for (let s = 0; s < 260; s++) {
      const t = s / 259;
      const z = -108 + t * 58;
      const cx = -49 + Math.sin(t * Math.PI * 1.6) * 5.6;
      const dx = (Math.cos(t * Math.PI * 1.6) * 5.6 * Math.PI * 1.6) / 58;
      const invLen = 1 / Math.hypot(dx, 1);
      const nx = invLen;
      const nz = -dx * invLen;
      const fade = Math.sin(t * Math.PI);
      const depth = 0.18 * Math.pow(fade, 0.42);
      const lx = cx + nx * halfTrack;
      const lz = z + nz * halfTrack;
      const rx = cx - nx * halfTrack;
      const rz = z - nz * halfTrack;
      this.maps.mud.stampTireTrackPoint(lx, lz, dx * invLen, invLen, depth, 0.36, 0.35);
      this.maps.mud.stampTireTrackPoint(rx, rz, dx * invLen, invLen, depth, 0.36, 0.35);
      this.persistentMap.stampVolumeConserving(lx, lz, dx * invLen, invLen, depth, 0.36, GENERIC_SURFACE_SPECS.mud, 0.35, 0, 0.95);
      this.persistentMap.stampVolumeConserving(rx, rz, dx * invLen, invLen, depth, 0.36, GENERIC_SURFACE_SPECS.mud, 0.35, 0, 0.95);
    }
    this.maps.mud.markFullDirty();

    // 2. DESERT SAND PAD: Wide sweeping desert powerslide drift arc
    for (let s = 0; s < 260; s++) {
      const t = s / 259;
      const angle = -0.55 + t * 1.45;
      const rad = 26;
      const cx = -76 + Math.cos(angle) * rad;
      const z = 2 + Math.sin(angle) * rad;
      const fx = -Math.sin(angle);
      const fz = Math.cos(angle);
      const nx = -fz;
      const nz = fx;
      const fade = Math.sin(t * Math.PI);
      const depth = 0.15 * Math.pow(fade, 0.45);
      const lx = cx + nx * halfTrack;
      const lz = z + nz * halfTrack;
      const rx = cx - nx * halfTrack;
      const rz = z - nz * halfTrack;
      this.maps.sand.stampTireTrackPoint(lx, lz, fx, fz, depth * 1.15, 0.40, 0.65, 0.35);
      this.maps.sand.stampTireTrackPoint(rx, rz, fx, fz, depth * 0.88, 0.40, 0.45, 0.22);
      this.persistentMap.stampVolumeConserving(lx, lz, fx, fz, depth * 1.15, 0.40, GENERIC_SURFACE_SPECS.sand, 0.65, 0.35, 0.85);
      this.persistentMap.stampVolumeConserving(rx, rz, fx, fz, depth * 0.88, 0.40, GENERIC_SURFACE_SPECS.sand, 0.45, 0.22, 0.85);
    }
    this.maps.sand.markFullDirty();

    // 3. RALLY GRAVEL STAGE: Fast Scandinavian-flick rally line
    for (let s = 0; s < 240; s++) {
      const t = s / 239;
      const z = 54 + t * 54;
      const cx = -56 - Math.sin(t * Math.PI * 1.2) * 9.5;
      const dx = (-Math.cos(t * Math.PI * 1.2) * 9.5 * Math.PI * 1.2) / 54;
      const invLen = 1 / Math.hypot(dx, 1);
      const nx = invLen;
      const nz = -dx * invLen;
      const fade = Math.sin(t * Math.PI);
      const depth = 0.075 * Math.pow(fade, 0.45);
      const lx = cx + nx * halfTrack;
      const lz = z + nz * halfTrack;
      const rx = cx - nx * halfTrack;
      const rz = z - nz * halfTrack;
      this.maps.gravel.stampTireTrackPoint(lx, lz, dx * invLen, invLen, depth, 0.36, 0.75);
      this.maps.gravel.stampTireTrackPoint(rx, rz, dx * invLen, invLen, depth, 0.36, 0.75);
      this.persistentMap.stampVolumeConserving(lx, lz, dx * invLen, invLen, depth, 0.36, GENERIC_SURFACE_SPECS.gravel, 0.75, 0, 0.85);
      this.persistentMap.stampVolumeConserving(rx, rz, dx * invLen, invLen, depth, 0.36, GENERIC_SURFACE_SPECS.gravel, 0.75, 0, 0.85);
    }
    this.maps.gravel.markFullDirty();
  }

  public carveWheel(info: WheelCarveInfo): number {
    const motionMag = Math.max(info.speedMs, Math.abs(info.wheelRimVelMs ?? info.speedMs));
    if (motionMag < 0.45 && info.slipMag < 0.25) return 0;

    let carvedDepth = 0;
    const isPadSurface = info.surface === 'mud' || info.surface === 'sand' || info.surface === 'gravel';
    if (this.circuitZoneTiles.size > 0 && (info.surface === 'sand' || info.surface === 'gravel')) {
      for (const tile of this.circuitZoneTiles.values()) {
        if (tile.contains(info.worldX, info.worldZ)) {
          const d = tile.carveWheel(info);
          if (d > carvedDepth) carvedDepth = d;
        }
      }
    } else if (info.surface === 'sand' && this.maps.sand.contains(info.worldX, info.worldZ)) {
      carvedDepth = this.maps.sand.carveWheel(info);
    } else if (info.surface === 'gravel') {
      if (this.maps.gravel.contains(info.worldX, info.worldZ)) {
        carvedDepth = this.maps.gravel.carveWheel(info);
      } else if (this.maps.mud.contains(info.worldX, info.worldZ)) {
        carvedDepth = this.maps.mud.carveWheel(info);
      }
    } else if (info.surface === 'mud' && this.maps.mud.contains(info.worldX, info.worldZ)) {
      carvedDepth = this.maps.mud.carveWheel(info);
    }

    const spec = GENERIC_SURFACE_SPECS[info.surface];
    if (spec.wearOnly) {
      if (info.slipMag < 0.22 || info.fz < 450 || motionMag < 0.8) return 0;
    }

    // Distance-gate secondary clipmap & persistent stamps to avoid redundant work
    const minDistM = isPadSurface ? 0.24 : 0.16;
    let prevX = info.worldX;
    let prevZ = info.worldZ;
    let steps = 1;
    if (info.wheelId) {
      const prev = this.prevWheelWorldPos.get(info.wheelId);
      if (prev) {
        const dist = Math.hypot(info.worldX - prev.x, info.worldZ - prev.z);
        if (dist < minDistM) return carvedDepth;
        if (dist <= 2.2) {
          prevX = prev.x;
          prevZ = prev.z;
          steps = Math.min(3, Math.max(1, Math.ceil(dist / 0.18)));
        }
      }
      this.prevWheelWorldPos.set(info.wheelId, { x: info.worldX, z: info.worldZ });
    }

    const loadNorm = Math.min(3.0, Math.max(0.05, info.fz / 3400));
    const slipClamped = Math.min(2.0, info.slipMag);
    const slipDig = 1.0 + Math.min(2.0, slipClamped * 1.45);
    const speedSkim = 1.0 / (1.0 + info.speedMs * 0.015);
    const stepDt = Math.min(0.08, Math.max(0.001, info.dt));

    const targetDepth = spec.wearOnly
      ? 0
      : carvedDepth > 0
        ? Math.min(spec.maxDepthM, carvedDepth)
        : Math.min(spec.maxDepthM, spec.baseSoftnessM * Math.pow(loadNorm, 0.72) * slipDig * speedSkim);

    const extraDigM =
      spec.wearOnly || carvedDepth > 0
        ? 0
        : spec.progressiveDigGain * Math.pow(loadNorm, 0.75) * (0.35 + slipClamped * 1.45) * stepDt * 1.6;

    const wearIntensity = spec.wearOnly
      ? Math.min(0.88, Math.max(0, (info.slipMag - 0.18) * 0.85) * Math.min(1.2, loadNorm))
      : Math.min(1.0, 0.55 + info.slipMag * 0.45);

    const fLen = Math.hypot(info.forwardX, info.forwardZ);
    const fx = fLen > 1e-4 ? info.forwardX / fLen : 0;
    const fz = fLen > 1e-4 ? info.forwardZ / fLen : -1;
    const latBias = Math.max(-0.55, Math.min(0.55, -(info.lateralSlipVelMs ?? 0) * 0.14));

    for (let s = 1; s <= steps; s++) {
      const t = s / steps;
      const sx = prevX + (info.worldX - prevX) * t;
      const sz = prevZ + (info.worldZ - prevZ) * t;
      this.localClipmap.stampVolumeConserving(
        sx,
        sz,
        fx,
        fz,
        targetDepth,
        info.tireWidthM,
        spec,
        info.slipMag,
        latBias,
        wearIntensity,
        extraDigM / steps,
      );
      if (s === steps) {
        this.persistentMap.stampVolumeConserving(
          sx,
          sz,
          fx,
          fz,
          targetDepth,
          info.tireWidthM,
          spec,
          info.slipMag,
          latBias,
          wearIntensity,
          extraDigM,
        );
      }
    }

    return Math.max(carvedDepth, targetDepth);
  }

  public sampleAt(wx: number, wz: number): RutSampleResult {
    const padMap = this.resolveMapAt(wx, wz);
    if (padMap) return padMap.sampleAt(wx, wz);

    const clip = this.localClipmap;
    if (clip.contains(wx, wz)) {
      const edgeX = Math.min(wx - clip.minX, clip.maxX - wx);
      const edgeZ = Math.min(wz - clip.minZ, clip.maxZ - wz);
      const edgeDist = Math.min(edgeX, edgeZ);
      const localS = clip.sampleAt(wx, wz);
      if (edgeDist >= 3.0) return localS;
      const histS = this.persistentMap.sampleAt(wx, wz);
      const w = Math.max(0, Math.min(1, edgeDist / 3.0));
      return {
        heightOffsetM: histS.heightOffsetM + (localS.heightOffsetM - histS.heightOffsetM) * w,
        rutDepthM: histS.rutDepthM + (localS.rutDepthM - histS.rutDepthM) * w,
        bermHeightM: histS.bermHeightM + (localS.bermHeightM - histS.bermHeightM) * w,
        detail: histS.detail + (localS.detail - histS.detail) * w,
        gradX: histS.gradX + (localS.gradX - histS.gradX) * w,
        gradZ: histS.gradZ + (localS.gradZ - histS.gradZ) * w,
      };
    }
    return this.persistentMap.sampleAt(wx, wz);
  }

  public applyNormalGradient(baseNormal: PhysVec3, rut: RutSampleResult): void {
    if (Math.abs(rut.gradX) < 1e-4 && Math.abs(rut.gradZ) < 1e-4) return;
    baseNormal.x -= rut.gradX * 0.92;
    baseNormal.z -= rut.gradZ * 0.92;
    baseNormal.normalize();
  }

  public flushWorldMaps(renderer: THREE.WebGPURenderer | null): void {
    this.localClipmap.flushToGPU(renderer, this.stagingData, this.stagingTex);
    this.persistentMap.flushToGPU(renderer, this.stagingData, this.stagingTex);
  }

  public flushSurface(
    key: DeformableSurfaceKey,
    renderer: THREE.WebGPURenderer | null,
  ): boolean {
    return this.maps[key].flushToGPU(renderer, this.stagingData, this.stagingTex);
  }

  public clearRuts(reseedDemoTracks = false): void {
    this.maps.mud.clearData();
    this.maps.sand.clearData();
    this.maps.gravel.clearData();
    for (const tile of this.circuitZoneTiles.values()) {
      tile.clearData();
    }
    this.localClipmap.clearData();
    this.persistentMap.clearData();
    this.prevWheelWorldPos.clear();
    if (reseedDemoTracks) {
      this.seedInitialTrackRuts();
    }
  }

  public dispose(): void {
    this.maps.mud.dispose();
    this.maps.sand.dispose();
    this.maps.gravel.dispose();
    for (const tile of this.circuitZoneTiles.values()) {
      tile.dispose();
    }
    this.circuitZoneTiles.clear();
    this.localClipmap.dispose();
    this.persistentMap.dispose();
    this.stagingTex.dispose();
  }
}

export const ACTIVE_RUT_SYSTEM = new SoftSurfaceRutSystem();

export type { SurfaceType };
