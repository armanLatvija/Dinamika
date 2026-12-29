import * as THREE from 'three/webgpu';
import { DEFAULT_TRACK_PARAMS } from '../core/types';

export interface TrackControlPoint {
  x: number;
  y: number;
  z: number;
  bankDeg: number; // positive banks right-hand side downward (left up)
}

export interface TrackSample {
  index: number;
  t: number; // [0..1)
  distance: number; // meters from start/finish line along loop
  position: THREE.Vector3;
  tangent: THREE.Vector3; // forward unit vector (horizontal-ish)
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

export type TrackSurfaceType = 'asphalt' | 'curb' | 'gravel' | 'grass';

/**
 * Closed Club GP Prototype Circuit (~1.5 km loop) with:
 * - Flat Start/Finish Main Straight along Z (x = 0, heading -Z)
 * - Fast climbing Turn 1 right-hand sweeper
 * - Flowing uphill Esses (Turns 2–3)
 * - Elevated Carousel / Hairpin overlooking the valley (Turn 4)
 * - Descending fast western Back Straight & Kink
 * - Final Stadium Hairpin onto the Start/Finish Straight
 */
const CONTROL_POINTS: TrackControlPoint[] = [
  // Main Start/Finish Straight (flat y = 0, centered at x = 0, heading -Z)
  { x: 0, y: 0.0, z: 58, bankDeg: 0 },
  { x: 0, y: 0.0, z: 12, bankDeg: 0 },
  { x: 0, y: 0.0, z: -26, bankDeg: 0 },
  { x: 0, y: 0.0, z: -76, bankDeg: 0 },
  // Turn 1: Fast climbing right-hand sweeper
  { x: 18, y: 1.2, z: -124, bankDeg: -3.2 },
  { x: 64, y: 3.4, z: -146, bankDeg: -4.2 },
  { x: 112, y: 5.5, z: -122, bankDeg: -3.0 },
  // Turns 2–3: Flowing uphill Esses
  { x: 126, y: 7.4, z: -70, bankDeg: 2.8 },
  { x: 158, y: 9.2, z: -26, bankDeg: -3.5 },
  { x: 176, y: 10.6, z: 26, bankDeg: -4.0 },
  // Turn 4: Elevated Carousel overlooking the valley
  { x: 152, y: 11.0, z: 88, bankDeg: -4.8 },
  { x: 96, y: 9.6, z: 126, bankDeg: -4.2 },
  // Descending fast back straight & kink
  { x: 42, y: 6.4, z: 154, bankDeg: -1.5 },
  { x: -18, y: 3.2, z: 172, bankDeg: 2.2 },
  { x: -72, y: 1.8, z: 156, bankDeg: 3.0 },
  // Final Stadium Section returning onto the Start/Finish straight
  { x: -86, y: 0.9, z: 114, bankDeg: -3.5 },
  { x: -56, y: 0.25, z: 88, bankDeg: -3.2 },
  { x: -12, y: 0.0, z: 86, bankDeg: -1.0 },
];

export const PIT_PADDOCK_BOUNDS = {
  minX: -48,
  maxX: -12,
  minZ: -56,
  maxZ: 52,
};

const DEG2RAD = Math.PI / 180;
const CELL_SIZE = 20;

/**
 * Closed Catmull-Rom racing circuit centerline with dense Frenet/banked frames
 * and a fast 2D spatial grid for terrain conformity, PCG clearance, and future physics queries.
 */
export class TrackSpline {
  public readonly samples: TrackSample[] = [];
  public readonly totalLength: number;
  public readonly trackWidth: number;
  public readonly bankingScale: number;

  private readonly spatialGrid = new Map<string, number[]>();
  private readonly startIndex: number;

  constructor(
    trackWidth = DEFAULT_TRACK_PARAMS.trackWidth,
    bankingScale = DEFAULT_TRACK_PARAMS.bankingScale,
    sampleCount = 440,
  ) {
    this.trackWidth = trackWidth;
    this.bankingScale = bankingScale;

    const curvePts = CONTROL_POINTS.map((p) => new THREE.Vector3(p.x, p.y, p.z));
    const curve = new THREE.CatmullRomCurve3(curvePts, true, 'centripetal', 0.5);

    // Smooth bank curve sampled periodically
    const bankCurvePts = CONTROL_POINTS.map((p, idx) => new THREE.Vector3(idx, p.bankDeg, 0));
    const bankAngles: number[] = [];
    const totalPts = CONTROL_POINTS.length;
    for (let i = 0; i < sampleCount; i++) {
      const f = (i / sampleCount) * totalPts;
      const i0 = Math.floor(f) % totalPts;
      const i1 = (i0 + 1) % totalPts;
      const iPrev = (i0 - 1 + totalPts) % totalPts;
      const iNext = (i1 + 1) % totalPts;
      const u = f - Math.floor(f);
      // Catmull-Rom scalar interpolation for smooth banking transitions
      const p0 = bankCurvePts[iPrev].y;
      const p1 = bankCurvePts[i0].y;
      const p2 = bankCurvePts[i1].y;
      const p3 = bankCurvePts[iNext].y;
      const u2 = u * u;
      const u3 = u2 * u;
      const bDeg =
        0.5 *
        (2 * p1 +
          (-p0 + p2) * u +
          (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
          (-p0 + 3 * p1 - 3 * p2 + p3) * u3);
      bankAngles.push(bDeg * DEG2RAD * bankingScale);
    }

    // Build positions & arc lengths
    const positions: THREE.Vector3[] = [];
    for (let i = 0; i < sampleCount; i++) {
      positions.push(curve.getPointAt(i / sampleCount));
    }

    // Find closest sample to Start/Finish line (x=0, z=0) so distance=0 sits right at the gantry
    let bestStartIdx = 0;
    let bestStartDist = Infinity;
    for (let i = 0; i < sampleCount; i++) {
      const d = Math.hypot(positions[i].x, positions[i].z);
      if (d < bestStartDist && Math.abs(positions[i].x) < 6) {
        bestStartDist = d;
        bestStartIdx = i;
      }
    }
    this.startIndex = bestStartIdx;

    const worldUp = new THREE.Vector3(0, 1, 0);
    let accumDist = 0;

    for (let k = 0; k < sampleCount; k++) {
      const i = (bestStartIdx + k) % sampleCount;
      const iPrev = (i - 1 + sampleCount) % sampleCount;
      const iNext = (i + 1) % sampleCount;

      const pos = positions[i];
      const prev = positions[iPrev];
      const next = positions[iNext];

      if (k > 0) {
        accumDist += pos.distanceTo(prev);
      }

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
        index: k,
        t: k / sampleCount,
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

    this.totalLength = accumDist + positions[bestStartIdx].distanceTo(
      positions[(bestStartIdx - 1 + sampleCount) % sampleCount],
    );

    // Smooth curvature with a small 5-tap moving average for clean curb & barrier placement
    const rawCurv = this.samples.map((s) => s.curvature);
    const n = this.samples.length;
    for (let i = 0; i < n; i++) {
      let sum = 0;
      for (let j = -2; j <= 2; j++) {
        sum += rawCurv[(i + j + n) % n];
      }
      this.samples[i].curvature = sum / 5;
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
  }

  public getSampleAtDistance(distance: number): TrackSample {
    const wrapped = ((distance % this.totalLength) + this.totalLength) % this.totalLength;
    // Binary search over sorted distances
    let lo = 0;
    let hi = this.samples.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (this.samples[mid].distance < wrapped) lo = mid + 1;
      else hi = mid;
    }
    return this.samples[lo];
  }

  /**
   * Fast 2D XZ proximity query against the closed circuit centerline.
   */
  public queryTrackProximity(x: number, z: number): TrackProximityResult {
    const cx = Math.floor(x / CELL_SIZE);
    const cz = Math.floor(z / CELL_SIZE);

    let bestDistSq = Infinity;
    let bestIdx = 0;

    // Search a 5x5 cell neighborhood first (covers up to ~50m radius instantly)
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

    // Fallback brute-force scan if far from track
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
    const bankHeightOffset = signedLateral * Math.tan(sample.bankRad);

    // Also include small distance clamp for true perpendicular closeness at ends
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

  public isInsidePitPaddock(x: number, z: number, margin = 0): boolean {
    return (
      x >= PIT_PADDOCK_BOUNDS.minX - margin &&
      x <= PIT_PADDOCK_BOUNDS.maxX + margin &&
      z >= PIT_PADDOCK_BOUNDS.minZ - margin &&
      z <= PIT_PADDOCK_BOUNDS.maxZ + margin
    );
  }

  public getSurfaceAt(x: number, z: number, curbWidth = DEFAULT_TRACK_PARAMS.curbWidth): TrackSurfaceType {
    const prox = this.queryTrackProximity(x, z);
    const halfW = this.trackWidth * 0.5;
    if (prox.distance <= halfW) return 'asphalt';
    if (prox.distance <= halfW + curbWidth && Math.abs(prox.sample.curvature) > 0.0075) return 'curb';
    if (prox.distance <= halfW + 5.5 && Math.abs(prox.sample.curvature) > 0.011) return 'gravel';
    return 'grass';
  }
}

/**
 * Shared singleton prototype circuit spline referenced by TerrainNode, TrackNode, and PCGFoliage.
 */
export let PROTOTYPE_TRACK_SPLINE = new TrackSpline(
  DEFAULT_TRACK_PARAMS.trackWidth,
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
