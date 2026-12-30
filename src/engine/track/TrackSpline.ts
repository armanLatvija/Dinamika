import * as THREE from 'three/webgpu';
import { DEFAULT_TRACK_PARAMS } from '../core/types';

export interface TrackControlPoint {
  x: number;
  y: number;
  z: number;
  bankDeg: number; // positive banks right-hand side downward (left up)
}

/**
 * Simple, completely flat (~1.95 km) club/GP race circuit centered near (0, 0, 0):
 *  - Start/Finish straight at (0, 0, 0) heading straight -Z
 *  - T1-T2 fast right-hand sweeper (outer gravel runoff)
 *  - East back straight into T3-T4 technical S-chicane
 *  - T5 heavy-braking hairpin (outer deep sand runoff)
 *  - T6-T7 sweeping final bend back onto Start/Finish (outer gravel runoff)
 * All points strictly y = 0, bankDeg = 0 (100% flat).
 */
const SIMPLE_FLAT_CIRCUIT_POINTS: ReadonlyArray<TrackControlPoint> = [
  // Start/Finish straight (heading -Z)
  { x: 0, y: 0, z: 0, bankDeg: 0 },
  { x: 0, y: 0, z: -90, bankDeg: 0 },
  { x: 0, y: 0, z: -195, bankDeg: 0 },
  // Turn 1-2: wide fast right-hander
  { x: 35, y: 0, z: -275, bankDeg: 0 },
  { x: 115, y: 0, z: -310, bankDeg: 0 },
  { x: 205, y: 0, z: -285, bankDeg: 0 },
  { x: 255, y: 0, z: -210, bankDeg: 0 },
  // East back straight
  { x: 265, y: 0, z: -100, bankDeg: 0 },
  { x: 260, y: 0, z: 10, bankDeg: 0 },
  // Turn 3-4: flowing S-chicane (right-left)
  { x: 215, y: 0, z: 80, bankDeg: 0 },
  { x: 175, y: 0, z: 135, bankDeg: 0 },
  { x: 205, y: 0, z: 205, bankDeg: 0 },
  // Turn 5: heavy-braking south hairpin (sand trap outside)
  { x: 145, y: 0, z: 260, bankDeg: 0 },
  { x: 55, y: 0, z: 255, bankDeg: 0 },
  { x: -15, y: 0, z: 205, bankDeg: 0 },
  // Turn 6-7: sweeping return onto Start/Finish straight
  { x: -55, y: 0, z: 145, bankDeg: 0 },
  { x: -35, y: 0, z: 85, bankDeg: 0 },
  { x: -4, y: 0, z: 45, bankDeg: 0 },
];

const FLAT_CIRCUIT_LANDMARKS = {
  startFinish: { x: 0, y: 0, z: 0, bankDeg: 0 },
  speedwayCenter: { x: 99999, z: 99999 }, // unused on simple flat circuit
  southHairpinSand: { x: 145, z: 260 },
  northSweeperSand: { x: 115, z: -310 },
};

export interface TrackSample {
  index: number;
  t: number; // [0..1)
  distance: number; // meters from start/finish line along loop
  position: THREE.Vector3;
  tangent: THREE.Vector3; // forward unit vector
  right: THREE.Vector3; // banked right unit vector
  normal: THREE.Vector3; // banked surface up unit vector
  bankRad: number;
  curvature: number; // signed yaw curvature (rad/m): >0 turns right, <0 turns left
  width: number;
}

export interface TrackProximityResult {
  distance: number; // unsigned 2D XZ distance to nearest centerline point
  signedLateral: number; // >0 = right side of tangent, <0 = left side
  elevation: number; // centerline Y
  bankHeightOffset: number; // Y offset at lateral position due to banking
  surfaceY: number; // elevation + bankHeightOffset
  sample: TrackSample;
}

export type TrackSurfaceType = 'asphalt' | 'curb' | 'gravel' | 'sand' | 'grass';

export interface TrackRunoffZone {
  id: string;
  surface: 'sand' | 'gravel';
  side: -1 | 1;
  startSample: number;
  endSample: number;
  maxWidth: number;
  /** World-space XZ bounding box for fast physics & deformable 3K rut map placement */
  bounds: { minX: number; maxX: number; minZ: number; maxZ: number };
  /** Whether backed by a concrete Jersey wall + catch fence (Image 6) vs Armco */
  hasCatchFence: boolean;
}

export interface OrientedPitRect {
  centerX: number;
  centerZ: number;
  dirX: number;
  dirZ: number;
  rightX: number;
  rightZ: number;
  halfWidth: number;
  halfLength: number;
  elevation: number;
}

export const BIKERNIEKI_LANDMARKS = FLAT_CIRCUIT_LANDMARKS;

/**
 * Legacy AABB export kept for compatibility with callers referencing PIT_PADDOCK_BOUNDS.
 * Precise oriented pit-lane checks should use `TrackSpline.isInsidePitPaddock(x, z, margin)`.
 */
export const PIT_PADDOCK_BOUNDS = {
  minX: -16,
  maxX: 48,
  minZ: -62,
  maxZ: 62,
};

const DEG2RAD = Math.PI / 180;
const CELL_SIZE = 24;

/**
 * Real-World Biķernieku trase ("Ātruma aplis" / Auto trase, ~3.66 km) closed Catmull-Rom spline
 * built from cached OpenStreetMap Overpass geometry + smoothed Open-Meteo real elevations.
 *
 * - `samples[0]` sits directly on the Start/Finish line beside Spīdveja Stadions,
 *   heading NE toward Smilšu kalns -> Eizenšteina straight & sand hairpin -> South forest loop.
 * - Includes real outer corner Sand Traps (Eizenšteina Hairpin & Smilšu kalns) and Gravel Traps
 *   wired to Dinamika Engine's deformable 3K rut maps and 360 Hz soft-surface physics.
 */
export class TrackSpline {
  public readonly samples: TrackSample[] = [];
  public readonly totalLength: number;
  public readonly trackWidth: number;
  public readonly bankingScale: number;
  public readonly bounds: { minX: number; maxX: number; minZ: number; maxZ: number };
  public readonly startFinishPos: THREE.Vector3;
  public readonly startFinishTangent: THREE.Vector3;
  public readonly speedwayCenter: THREE.Vector2;
  public readonly pitLaneRect: OrientedPitRect;
  public readonly runoffZones: TrackRunoffZone[] = [];

  private readonly spatialGrid = new Map<string, number[]>();

  constructor(
    trackWidth = 12.0,
    bankingScale = 0.0,
    sampleCount = 720,
  ) {
    this.trackWidth = trackWidth;
    this.bankingScale = 0.0; // Strictly flat circuit
    void bankingScale;

    const controlPoints = SIMPLE_FLAT_CIRCUIT_POINTS;
    const totalPts = controlPoints.length;

    const curvePts = controlPoints.map((p) => new THREE.Vector3(p.x, 0, p.z));
    const curve = new THREE.CatmullRomCurve3(curvePts, true, 'centripetal', 0.5);

    const bankAngles: number[] = [];
    for (let i = 0; i < sampleCount; i++) {
      bankAngles.push(0);
    }

    const positions: THREE.Vector3[] = [];
    for (let i = 0; i < sampleCount; i++) {
      const pt = curve.getPointAt(i / sampleCount);
      pt.y = 0;
      positions.push(pt);
    }

    // Index 0 in bikernieki_circuit.json is already pinned to Start/Finish line
    const worldUp = new THREE.Vector3(0, 1, 0);
    let accumDist = 0;
    let minX = Infinity;
    let maxX = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;

    for (let i = 0; i < sampleCount; i++) {
      const iPrev = (i - 1 + sampleCount) % sampleCount;
      const iNext = (i + 1) % sampleCount;
      const pos = positions[i];
      const prev = positions[iPrev];
      const next = positions[iNext];

      if (i > 0) accumDist += pos.distanceTo(prev);
      if (pos.x < minX) minX = pos.x;
      if (pos.x > maxX) maxX = pos.x;
      if (pos.z < minZ) minZ = pos.z;
      if (pos.z > maxZ) maxZ = pos.z;

      const tangent = new THREE.Vector3().subVectors(next, prev).normalize();
      const flatRight = new THREE.Vector3().crossVectors(tangent, worldUp).normalize();
      const baseNormal = new THREE.Vector3().crossVectors(flatRight, tangent).normalize();

      const bankRad = bankAngles[i];
      const right = flatRight.clone().applyAxisAngle(tangent, bankRad).normalize();
      const normal = baseNormal.clone().applyAxisAngle(tangent, bankRad).normalize();

      // Signed horizontal yaw curvature (rad/m): >0 turns right, <0 turns left
      const tPrev = new THREE.Vector3(pos.x - prev.x, 0, pos.z - prev.z).normalize();
      const tNext = new THREE.Vector3(next.x - pos.x, 0, next.z - pos.z).normalize();
      const crossY = tPrev.z * tNext.x - tPrev.x * tNext.z;
      const dotXZ = Math.max(-1, Math.min(1, tPrev.x * tNext.x + tPrev.z * tNext.z));
      const dYaw = Math.atan2(crossY, dotXZ);
      const segLen = Math.max(0.1, pos.distanceTo(prev));
      const curvature = dYaw / segLen;

      this.samples.push({
        index: i,
        t: i / sampleCount,
        distance: accumDist,
        position: pos,
        tangent,
        right,
        normal,
        bankRad,
        curvature,
        width: trackWidth,
      });
    }

    this.bounds = { minX, maxX, minZ, maxZ };
    this.totalLength = accumDist + positions[0].distanceTo(positions[sampleCount - 1]);

    // Smooth curvature with 7-tap moving average for clean kerb, barrier & runoff placement
    const rawCurv = this.samples.map((s) => s.curvature);
    const n = this.samples.length;
    for (let i = 0; i < n; i++) {
      let sum = 0;
      for (let j = -3; j <= 3; j++) {
        sum += rawCurv[(i + j + n) % n];
      }
      this.samples[i].curvature = sum / 7;
    }

    // Build 2D spatial acceleration grid
    for (let i = 0; i < n; i++) {
      const p = this.samples[i].position;
      const cx = Math.floor(p.x / CELL_SIZE);
      const cz = Math.floor(p.z / CELL_SIZE);
      const key = `${cx},${cz}`;
      let list = this.spatialGrid.get(key);
      if (!list) {
        list = [];
        this.spatialGrid.set(key, list);
      }
      list.push(i);
    }

    this.startFinishPos = this.samples[0].position.clone();
    this.startFinishTangent = this.samples[0].tangent.clone();
    this.speedwayCenter = new THREE.Vector2(
      FLAT_CIRCUIT_LANDMARKS.speedwayCenter.x,
      FLAT_CIRCUIT_LANDMARKS.speedwayCenter.z,
    );

    // Oriented Pit Lane apron on the RIGHT (+X, Spīdveja Stadions / paddock) side of Start/Finish straight
    const sf = this.samples[0];
    const dirLen = Math.hypot(sf.tangent.x, sf.tangent.z) || 1;
    const dirX = sf.tangent.x / dirLen;
    const dirZ = sf.tangent.z / dirLen;
    const rightX = -dirZ;
    const rightZ = dirX;
    const pitHalfW = 9.5;
    const pitOffset = this.trackWidth * 0.5 + pitHalfW + 1.2;
    this.pitLaneRect = {
      centerX: sf.position.x + rightX * pitOffset,
      centerZ: sf.position.z + rightZ * pitOffset,
      dirX,
      dirZ,
      rightX,
      rightZ,
      halfWidth: pitHalfW,
      halfLength: 58.0,
      elevation: sf.position.y,
    };

    // Detect outer-corner Sand & Gravel runoff traps around the real Biķernieki layout
    this.buildRunoffZones();
  }

  private buildRunoffZones(): void {
    const n = this.samples.length;
    const halfW = this.trackWidth * 0.5;
    const southSand = FLAT_CIRCUIT_LANDMARKS.southHairpinSand;
    const northSand = FLAT_CIRCUIT_LANDMARKS.northSweeperSand;
    const threshold = 0.0072;
    let zoneCounter = 0;

    for (const side of [-1, 1] as const) {
      let runStart = -1;
      for (let i = 0; i < n; i++) {
        const s = this.samples[i];
        const isOuter = side === -1 ? s.curvature > threshold : s.curvature < -threshold;
        const nearStartPit = i < 24 || i > n - 24;
        const active = isOuter && !nearStartPit;

        if (active && runStart === -1) {
          runStart = i;
        } else if (!active && runStart !== -1) {
          this.pushRunoffZone(side, Math.max(0, runStart - 3), Math.min(n - 1, i + 3), southSand, northSand, halfW, zoneCounter++);
          runStart = -1;
        }
      }
      if (runStart !== -1) {
        this.pushRunoffZone(side, Math.max(0, runStart - 3), n - 1, southSand, northSand, halfW, zoneCounter++);
      }
    }
  }

  private pushRunoffZone(
    side: -1 | 1,
    startSample: number,
    endSample: number,
    eiz: { x: number; z: number },
    smi: { x: number; z: number },
    halfW: number,
    counter: number,
  ): void {
    const len = endSample - startSample + 1;
    if (len < 6) return;

    let minX = Infinity;
    let maxX = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;
    let minDistEiz = Infinity;
    let minDistSmi = Infinity;

    for (let i = startSample; i <= endSample; i++) {
      const p = this.samples[i].position;
      minDistEiz = Math.min(minDistEiz, Math.hypot(p.x - eiz.x, p.z - eiz.z));
      minDistSmi = Math.min(minDistSmi, Math.hypot(p.x - smi.x, p.z - smi.z));
    }

    // Classify the South Hairpin as a deep SAND trap, and other outer corners as crushed GRAVEL traps.
    const isSand = minDistEiz < 150;
    const surface: 'sand' | 'gravel' = isSand ? 'sand' : 'gravel';
    const maxWidth = isSand ? 20.0 : minDistSmi < 160 ? 16.5 : 14.0;

    for (let i = startSample; i <= endSample; i++) {
      const s = this.samples[i];
      for (const lat of [side * (halfW + 0.5), side * (halfW + maxWidth + 2.5)]) {
        const x = s.position.x + s.right.x * lat;
        const z = s.position.z + s.right.z * lat;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (z < minZ) minZ = z;
        if (z > maxZ) maxZ = z;
      }
    }

    this.runoffZones.push({
      id: `${surface}_${counter}`,
      surface,
      side,
      startSample,
      endSample,
      maxWidth,
      bounds: { minX, maxX, minZ, maxZ },
      hasCatchFence: maxWidth >= 14.0,
    });
  }

  /**
   * Returns aggregated world-space bounds for Biķernieki's Sand Traps, West/North Gravel Traps,
   * and East/South Gravel Traps so `SoftSurfaceRutSystem` places 3K deformable rut maps tightly
   * over the actual traps (~5–10 cm/texel sharpness!).
   */
  public getCircuitRutMapBounds(): {
    sand: { minX: number; maxX: number; minZ: number; maxZ: number };
    gravelWest: { minX: number; maxX: number; minZ: number; maxZ: number };
    gravelEast: { minX: number; maxX: number; minZ: number; maxZ: number };
  } {
    const merge = (
      zones: TrackRunoffZone[],
      fallback: { minX: number; maxX: number; minZ: number; maxZ: number },
    ) => {
      if (zones.length === 0) return fallback;
      let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
      for (const z of zones) {
        if (z.bounds.minX < minX) minX = z.bounds.minX;
        if (z.bounds.maxX > maxX) maxX = z.bounds.maxX;
        if (z.bounds.minZ < minZ) minZ = z.bounds.minZ;
        if (z.bounds.maxZ > maxZ) maxZ = z.bounds.maxZ;
      }
      return { minX: minX - 4, maxX: maxX + 4, minZ: minZ - 4, maxZ: maxZ + 4 };
    };

    const sandZones = this.runoffZones.filter((z) => z.surface === 'sand');
    const gravelZones = this.runoffZones.filter((z) => z.surface === 'gravel');
    const gravelWest = gravelZones.filter((z) => (z.bounds.minX + z.bounds.maxX) * 0.5 < 0);
    const gravelEast = gravelZones.filter((z) => (z.bounds.minX + z.bounds.maxX) * 0.5 >= 0);

    const southSand = FLAT_CIRCUIT_LANDMARKS.southHairpinSand;
    return {
      sand: merge(sandZones, {
        minX: southSand.x - 45,
        maxX: southSand.x + 45,
        minZ: southSand.z - 45,
        maxZ: southSand.z + 45,
      }),
      gravelWest: merge(gravelWest, { minX: -120, maxX: 0, minZ: -350, maxZ: 300 }),
      gravelEast: merge(gravelEast, { minX: 0, maxX: 320, minZ: -350, maxZ: 300 }),
    };
  }

  public getSampleAtDistance(distance: number): TrackSample {
    const wrapped = ((distance % this.totalLength) + this.totalLength) % this.totalLength;
    let lo = 0;
    let hi = this.samples.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (this.samples[mid].distance < wrapped) lo = mid + 1;
      else hi = mid;
    }
    return this.samples[lo];
  }

  public queryTrackProximity(x: number, z: number): TrackProximityResult {
    const cx = Math.floor(x / CELL_SIZE);
    const cz = Math.floor(z / CELL_SIZE);

    let bestDistSq = Infinity;
    let bestIdx = 0;

    for (let dz = -2; dz <= 2; dz++) {
      for (let dx = -2; dx <= 2; dx++) {
        const list = this.spatialGrid.get(`${cx + dx},${cz + dz}`);
        if (!list) continue;
        for (let i = 0; i < list.length; i++) {
          const idx = list[i];
          const p = this.samples[idx].position;
          const ddx = x - p.x;
          const ddz = z - p.z;
          const dSq = ddx * ddx + ddz * ddz;
          if (dSq < bestDistSq) {
            bestDistSq = dSq;
            bestIdx = idx;
          }
        }
      }
    }

    if (!Number.isFinite(bestDistSq)) {
      for (let i = 0; i < this.samples.length; i++) {
        const p = this.samples[i].position;
        const ddx = x - p.x;
        const ddz = z - p.z;
        const dSq = ddx * ddx + ddz * ddz;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestIdx = i;
        }
      }
    }

    const sample = this.samples[bestIdx];
    const relX = x - sample.position.x;
    const relZ = z - sample.position.z;
    const rLen = Math.hypot(sample.right.x, sample.right.z) || 1;
    const signedLateral = (relX * sample.right.x + relZ * sample.right.z) / rLen;
    const distance = Math.abs(signedLateral);
    // Match exact 3D plane of `sample.position + sample.right * lat` used by TrackBuilder & DeformableRunoff
    // (Right-handed rotation of flatRight around tangent flips sign relative to +tan(bankRad)!)
    const bankHeightOffset = (signedLateral / rLen) * sample.right.y;
    const trueDist = Math.min(Math.sqrt(bestDistSq), distance);

    return {
      distance: Math.max(trueDist, distance * 0.92),
      signedLateral,
      elevation: sample.position.y,
      bankHeightOffset,
      surfaceY: sample.position.y + bankHeightOffset,
      sample,
    };
  }

  public queryRunoffZoneAt(
    x: number,
    z: number,
    curbWidth = DEFAULT_TRACK_PARAMS.curbWidth,
    outerPad = 0,
  ): { zone: TrackRunoffZone; u: number; width: number } | null {
    const prox = this.queryTrackProximity(x, z);
    const halfW = this.trackWidth * 0.5;
    const innerEdge = halfW + curbWidth * 0.7;
    const idx = prox.sample.index;
    const idxPad = outerPad > 0 ? Math.ceil(outerPad / 4.0) : 0;

    for (let zi = 0; zi < this.runoffZones.length; zi++) {
      const zone = this.runoffZones[zi];
      if (idx < zone.startSample - idxPad || idx > zone.endSample + idxPad) continue;
      const sideDist = zone.side * prox.signedLateral;
      const minDist = outerPad > 0 ? Math.max(halfW, innerEdge - outerPad * 0.25) : innerEdge;
      if (sideDist < minDist) continue;

      const u = Math.max(0, Math.min(1, (idx - zone.startSample) / Math.max(1, zone.endSample - zone.startSample)));
      const taper = Math.sin(u * Math.PI);
      const width = 4.2 + taper * (zone.maxWidth - 4.2);
      if (sideDist <= innerEdge + width + outerPad) {
        return { zone, u, width };
      }
    }
    return null;
  }

  public isInsidePitPaddock(x: number, z: number, margin = 0): boolean {
    const pr = this.pitLaneRect;
    const rx = x - pr.centerX;
    const rz = z - pr.centerZ;
    const localW = Math.abs(rx * pr.rightX + rz * pr.rightZ);
    const localL = Math.abs(rx * pr.dirX + rz * pr.dirZ);
    return localW <= pr.halfWidth + margin && localL <= pr.halfLength + margin;
  }

  public isInsideSpeedway(_x: number, _z: number, _margin = 0): boolean {
    return false;
  }

  public getSurfaceAt(x: number, z: number, curbWidth = DEFAULT_TRACK_PARAMS.curbWidth): TrackSurfaceType {
    const prox = this.queryTrackProximity(x, z);
    const halfW = this.trackWidth * 0.5;
    if (prox.distance <= halfW) return 'asphalt';
    if (this.isInsidePitPaddock(x, z, 0.5)) return 'asphalt';
    if (prox.distance <= halfW + curbWidth && Math.abs(prox.sample.curvature) > 0.0068) return 'curb';

    const runoff = this.queryRunoffZoneAt(x, z, curbWidth);
    if (runoff) return runoff.zone.surface;
    return 'grass';
  }
}

/**
 * Shared singleton Biķernieki circuit spline referenced by TerrainNode, TrackNode, PCGFoliage, and VehicleNode.
 */
export let PROTOTYPE_TRACK_SPLINE = new TrackSpline(
  12.0,
  DEFAULT_TRACK_PARAMS.bankingScale,
);

export function updateSharedTrackSpline(trackWidth: number, bankingScale: number): TrackSpline {
  if (
    Math.abs(PROTOTYPE_TRACK_SPLINE.trackWidth - trackWidth) > 0.01 ||
    Math.abs(PROTOTYPE_TRACK_SPLINE.bankingScale - bankingScale) > 0.01
  ) {
    PROTOTYPE_TRACK_SPLINE = new TrackSpline(trackWidth, bankingScale);
  }
  return PROTOTYPE_TRACK_SPLINE;
}
