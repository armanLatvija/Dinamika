import type { SurfaceType } from '../physics/PhysicsTypes';

export interface ProvingGroundSurfaceInfo {
  surface: SurfaceType;
  gripScale: number;
  baseWetness: number;
}

/**
 * Spatial bounds of the specialized zones inside the Unified Multi-Discipline Proving Ground
 * (shared between 360 Hz physics queries, high-resolution sub-meshes, and WebGPU TSL shaders).
 */
export const PROVING_GROUND_ZONES = {
  // High-resolution deformable soft-soil arena (Mud Pit + Desert Sand Pad)
  softArena: {
    minX: -130,
    maxX: -30,
    minZ: -120,
    maxZ: 40,
  },
  // Wet Mud Pit (North half of soft arena)
  mudPit: {
    minX: -126,
    maxX: -34,
    minZ: -116,
    maxZ: -42,
  },
  // Deep Desert Sand Pad (South half of soft arena)
  sandPad: {
    minX: -126,
    maxX: -34,
    minZ: -34,
    maxZ: 36,
  },
  // Loose Rally Gravel Stage (South-West pad)
  gravelStage: {
    minX: -126,
    maxX: -34,
    minZ: 46,
    maxZ: 116,
  },
  // High-resolution Suspension Testing Arena (East of central drag strip)
  suspensionArena: {
    minX: 22,
    maxX: 118,
    minZ: -108,
    maxZ: 42,
  },
  // Flat Perimeter High-Speed Race Circuit (rounded stadium loop)
  raceTrack: {
    halfWidth: 184,
    halfLength: 184,
    cornerRadius: 82,
    trackHalfWidth: 8.5, // 17 m wide FIA circuit ribbon
    curbWidth: 1.65,
  },
} as const;

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

/**
 * Signed distance to a rounded rectangle centered at origin (exact match to TSL shader).
 * Negative inside, 0 on centerline boundary, positive outside.
 */
export function sdRoundedBox2D(
  x: number,
  z: number,
  hx: number,
  hz: number,
  r: number,
): number {
  const qx = Math.abs(x) - hx + r;
  const qz = Math.abs(z) - hz + r;
  return Math.hypot(Math.max(qx, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qz), 0) - r;
}

/**
 * Returns signed distance to the perimeter flat race track centerline (0 = middle of track).
 */
export function distanceToRaceTrackCenterline(x: number, z: number): number {
  const rt = PROVING_GROUND_ZONES.raceTrack;
  return sdRoundedBox2D(x, z, rt.halfWidth, rt.halfLength, rt.cornerRadius);
}

/**
 * Deterministic height contribution of the Suspension Testing Arena obstacles,
 * soft-soil basin recesses, and rally gravel camber undulations.
 */
export function sampleProvingGroundFeatureHeight(x: number, z: number): number {
  let y = 0;

  // 1. Suspension Testing Arena (East side: x in [24..116], z in [-102..38])
  if (x >= 24 && x <= 116 && z >= -104 && z <= 40) {
    // Lane 1: Calibrated Speed Bumps (x in [27..41], z in [-92..28])
    if (x >= 27 && x <= 41 && z >= -94 && z <= 32) {
      const edgeX = smoothstep(27, 28.4, x) * (1 - smoothstep(39.6, 41, x));
      const bumpCenters = [18, -2, -22, -42, -62, -82];
      const bumpHeights = [0.08, 0.11, 0.145, 0.17, 0.135, 0.10];
      const bumpHalfLen = 1.35;
      for (let i = 0; i < bumpCenters.length; i++) {
        const dz = Math.abs(z - bumpCenters[i]);
        if (dz < bumpHalfLen) {
          const profile = 0.5 * (1 + Math.cos((Math.PI * dz) / bumpHalfLen));
          y = Math.max(y, bumpHeights[i] * profile * edgeX);
        }
      }
    }

    // Lane 2: High-Frequency Washboard / Whoops Corrugations (x in [47..61], z in [-92..26])
    if (x >= 47 && x <= 61 && z >= -94 && z <= 28) {
      const edgeX = smoothstep(47, 48.5, x) * (1 - smoothstep(59.5, 61, x));
      const edgeZ = smoothstep(-94, -86, z) * (1 - smoothstep(20, 28, z));
      const wave = 0.5 * (1 + Math.sin(z * 3.15)); // ~2.0 m wavelength
      y = Math.max(y, 0.062 * wave * edgeX * edgeZ);
    }

    // Lane 3: Staggered Left/Right Articulation Humps (x in [67..85], z in [-92..26])
    if (x >= 67 && x <= 85 && z >= -94 && z <= 28) {
      const edgeX = smoothstep(67, 68.5, x) * (1 - smoothstep(83.5, 85, x));
      const edgeZ = smoothstep(-94, -86, z) * (1 - smoothstep(20, 28, z));
      const midX = 76.0;
      const sideBlend = smoothstep(-1.4, 1.4, x - midX); // 0 = left track, 1 = right track
      const leftWave = 0.5 * (1 + Math.sin(z * 0.78));
      const rightWave = 0.5 * (1 + Math.sin(z * 0.78 + Math.PI));
      const hump = leftWave * (1 - sideBlend) + rightWave * sideBlend;
      y = Math.max(y, 0.19 * hump * edgeX * edgeZ);
    }

    // Lane 4: Parabolic Jump / Drop Ramp (x in [91..111], z in [-38..24])
    // Driving North (-Z) climbs smoothly from z=+22 up to a 1.75 m launch crest at z=-24,
    // followed by a steep drop-off lip so the car launches into genuine 9.81 m/s² airtime!
    if (x >= 91 && x <= 111 && z >= -36 && z <= 24) {
      const edgeX = smoothstep(91, 93.0, x) * (1 - smoothstep(109.0, 111, x));
      if (z >= -24 && z <= 22) {
        // Smooth concave-to-linear launch ramp (46 m run -> gentle ~3.2° approach)
        const t = (22 - z) / 46; // 0 at entrance (+22), 1 at lip (-24)
        const rampH = 1.75 * (0.35 * t * t + 0.65 * t);
        y = Math.max(y, rampH * edgeX);
      } else if (z < -24 && z >= -31) {
        // Clean steep drop-off back face (7 m drop transition so you can also crawl down)
        const tBack = (-24 - z) / 7;
        const dropH = 1.75 * (1 - smoothstep(0, 1, tBack));
        y = Math.max(y, dropH * edgeX);
      }
    }
  }

  // 2. Wet Mud Pit gentle natural recessed basin (-0.07 m center so puddles pool realistically)
  const mud = PROVING_GROUND_ZONES.mudPit;
  if (x >= mud.minX && x <= mud.maxX && z >= mud.minZ && z <= mud.maxZ) {
    const mx = smoothstep(mud.minX, mud.minX + 5.5, x) * (1 - smoothstep(mud.maxX - 5.5, mud.maxX, x));
    const mz = smoothstep(mud.minZ, mud.minZ + 5.5, z) * (1 - smoothstep(mud.maxZ - 5.5, mud.maxZ, z));
    const bowl = mx * mz;
    const microBasin =
      Math.sin(x * 0.14 + 0.8) * Math.cos(z * 0.16 - 0.5) * 0.025 +
      Math.sin(x * 0.31 - z * 0.24) * 0.012;
    y += (-0.065 + microBasin) * bowl;
  }

  // 3. Desert Sand Pad gentle organic dune ripples (±0.14 m)
  const sand = PROVING_GROUND_ZONES.sandPad;
  if (x >= sand.minX && x <= sand.maxX && z >= sand.minZ && z <= sand.maxZ) {
    const sx = smoothstep(sand.minX, sand.minX + 5.0, x) * (1 - smoothstep(sand.maxX - 5.0, sand.maxX, x));
    const sz = smoothstep(sand.minZ, sand.minZ + 5.0, z) * (1 - smoothstep(sand.maxZ - 5.0, sand.maxZ, z));
    const dune =
      Math.sin(x * 0.095 + z * 0.055) * 0.11 +
      Math.cos(x * 0.21 - z * 0.17) * 0.045;
    y += dune * sx * sz;
  }

  // 4. Loose Rally Gravel Stage rolling rally crest undulations (±0.18 m)
  const grav = PROVING_GROUND_ZONES.gravelStage;
  if (x >= grav.minX && x <= grav.maxX && z >= grav.minZ && z <= grav.maxZ) {
    const gx = smoothstep(grav.minX, grav.minX + 5.0, x) * (1 - smoothstep(grav.maxX - 5.0, grav.maxX, x));
    const gz = smoothstep(grav.minZ, grav.minZ + 5.0, z) * (1 - smoothstep(grav.maxZ - 5.0, grav.maxZ, z));
    const crown =
      Math.sin(x * 0.08 - 0.4) * Math.cos(z * 0.11 + 0.7) * 0.15 +
      Math.sin(x * 0.25 + z * 0.22) * 0.035;
    y += crown * gx * gz;
  }

  // 5. Raised FIA apex curbs on the perimeter race track (+0.035 m serrated profile)
  const dTrack = distanceToRaceTrackCenterline(x, z);
  const absTrack = Math.abs(dTrack);
  const rt = PROVING_GROUND_ZONES.raceTrack;
  if (absTrack > rt.trackHalfWidth && absTrack < rt.trackHalfWidth + rt.curbWidth) {
    // Only raise curbs on the 4 corner arcs (where |x| > 98 and |z| > 98)
    const cornerMask = smoothstep(92, 108, Math.abs(x)) * smoothstep(92, 108, Math.abs(z));
    if (cornerMask > 0.01) {
      const curbFrac = (absTrack - rt.trackHalfWidth) / rt.curbWidth;
      const curbRise = Math.sin(curbFrac * Math.PI) * 0.038;
      y += curbRise * cornerMask;
    }
  }

  return y;
}

/**
 * Classifies the proving ground surface discipline, tire grip multiplier, and baseline wetness
 * at any `(x, z)` coordinate in the Unified Multi-Discipline Proving Ground.
 */
export function sampleProvingGroundSurface(
  x: number,
  z: number,
  padRadius = 260,
): ProvingGroundSurfaceInfo {
  // 1. Wet Mud Pit
  const mud = PROVING_GROUND_ZONES.mudPit;
  if (x >= mud.minX && x <= mud.maxX && z >= mud.minZ && z <= mud.maxZ) {
    const puddleWave =
      0.5 + 0.5 * Math.sin(x * 0.14 + 0.8) * Math.cos(z * 0.16 - 0.5);
    const wetness = clamp01(0.45 + puddleWave * 0.55);
    return { surface: 'mud', gripScale: 0.40, baseWetness: wetness };
  }

  // 2. Deep Desert Sand Pad
  const sand = PROVING_GROUND_ZONES.sandPad;
  if (x >= sand.minX && x <= sand.maxX && z >= sand.minZ && z <= sand.maxZ) {
    return { surface: 'sand', gripScale: 0.50, baseWetness: 0.0 };
  }

  // 3. Loose Rally Gravel Stage
  const grav = PROVING_GROUND_ZONES.gravelStage;
  if (x >= grav.minX && x <= grav.maxX && z >= grav.minZ && z <= grav.maxZ) {
    return { surface: 'gravel', gripScale: 0.64, baseWetness: 0.0 };
  }

  // 4. Perimeter Flat Race Circuit & Corner Curbs
  const dTrack = distanceToRaceTrackCenterline(x, z);
  const absTrack = Math.abs(dTrack);
  const rt = PROVING_GROUND_ZONES.raceTrack;
  if (absTrack <= rt.trackHalfWidth) {
    return { surface: 'asphalt', gripScale: 1.03, baseWetness: 0.0 };
  }
  if (absTrack <= rt.trackHalfWidth + rt.curbWidth) {
    const inCorner = Math.abs(x) > 96 && Math.abs(z) > 96;
    if (inCorner) {
      return { surface: 'curb', gripScale: 0.88, baseWetness: 0.0 };
    }
  }

  // 5. Outer Perimeter Gravel Shoulder & Alpine Grass Hills
  const dist = Math.hypot(x, z);
  if (dist > padRadius + 10) {
    return { surface: 'grass', gripScale: 0.56, baseWetness: 0.0 };
  }
  if (dist > padRadius - 1) {
    return { surface: 'gravel', gripScale: 0.64, baseWetness: 0.0 };
  }

  // Default inside main tarmac proving pad, suspension lanes, and paddock
  return { surface: 'asphalt', gripScale: 1.0, baseWetness: 0.0 };
}
