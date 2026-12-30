import { clamp, smoothstep } from './PhysicsMath.ts';
import type { SurfaceType } from './PhysicsTypes.ts';

/**
 * Detailed per-surface Pacejka, Bekker-Wong terramechanics, hydrodynamic aquaplaning,
 * gravel braking wedge, mud tread clogging, and micro-roughness excitation model.
 */
export interface SurfacePhysicsProfile {
  /** Longitudinal Pacejka Magic Formula parameters */
  Bx: number;
  Cx: number;
  Ex: number;
  kappaPeak: number;
  /** Lateral Pacejka Magic Formula parameters */
  By: number;
  Cy: number;
  Ey: number;
  alphaPeak: number;
  /** Relaxation length multiplier (loose surfaces delay force build-up more than stiff tarmac) */
  relaxationScale: number;
  /** Baseline rolling resistance coefficient on smooth undisturbed surface */
  baseRollingResist: number;
  /** Nonlinear Bekker-Wong rut bulldozing drag scale */
  rutBulldozeGain: number;
  /** Lateral rut-wall channeling resistance scale */
  rutLateralGain: number;
  /** Steering plowing drag when turning wheels sharply in soft soil */
  steerPlowGain: number;
  /** Gravel/sand braking wedge grip boost under heavy locked braking */
  brakingWedgeBoost: number;
  /** Surface micro-roughness amplitude (m) exciting vertical wheel chatter */
  roughnessAmpM: number;
  /** Spatial frequency of micro-roughness (rad/m) */
  roughnessFreqRadM: number;
  /** Vertical bed compliance softening factor (1.0 = rigid tarmac, <1 = soft compressible soil) */
  verticalStiffnessMult: number;
  /** Tire heat cooling / mud-water quenching factor */
  coolingFactor: number;
}

export const SURFACE_PHYSICS_PROFILES: Record<SurfaceType, SurfacePhysicsProfile> = {
  asphalt: {
    Bx: 18.0,
    Cx: 1.66,
    Ex: 0.45,
    kappaPeak: 0.095,
    By: 11.4,
    Cy: 1.68,
    Ey: 0.42,
    alphaPeak: 0.132,
    relaxationScale: 1.0,
    baseRollingResist: 0.015,
    rutBulldozeGain: 0.0,
    rutLateralGain: 0.0,
    steerPlowGain: 0.0,
    brakingWedgeBoost: 0.0,
    roughnessAmpM: 0.0012,
    roughnessFreqRadM: 6.5,
    verticalStiffnessMult: 1.0,
    coolingFactor: 1.0,
  },
  curb: {
    Bx: 15.2,
    Cx: 1.56,
    Ex: 0.40,
    kappaPeak: 0.11,
    By: 10.0,
    Cy: 1.56,
    Ey: 0.38,
    alphaPeak: 0.148,
    relaxationScale: 1.08,
    baseRollingResist: 0.024,
    rutBulldozeGain: 0.0,
    rutLateralGain: 0.0,
    steerPlowGain: 0.0,
    brakingWedgeBoost: 0.0,
    roughnessAmpM: 0.014,
    roughnessFreqRadM: 12.5,
    verticalStiffnessMult: 0.96,
    coolingFactor: 1.0,
  },
  gravel: {
    // Broad progressive rally slip peaks so Scandinavian-flick powerslides feel alive!
    Bx: 8.4,
    Cx: 1.38,
    Ex: 0.25,
    kappaPeak: 0.22,
    By: 6.2,
    Cy: 1.36,
    Ey: 0.22,
    alphaPeak: 0.28,
    relaxationScale: 1.45,
    baseRollingResist: 0.16,
    rutBulldozeGain: 1.35,
    rutLateralGain: 1.55,
    steerPlowGain: 0.22,
    brakingWedgeBoost: 0.20, // Piled crushed stone builds braking wedge under lock-up
    roughnessAmpM: 0.012,
    roughnessFreqRadM: 18.0,
    verticalStiffnessMult: 0.84,
    coolingFactor: 1.25,
  },
  sand: {
    // Deep powdery desert sand: broad slip, heavy Bekker-Wong bulldozing & steering plow drag
    Bx: 6.6,
    Cx: 1.24,
    Ex: 0.18,
    kappaPeak: 0.28,
    By: 5.0,
    Cy: 1.22,
    Ey: 0.16,
    alphaPeak: 0.34,
    relaxationScale: 1.78,
    baseRollingResist: 0.25,
    rutBulldozeGain: 3.1,
    rutLateralGain: 2.55,
    steerPlowGain: 0.42,
    brakingWedgeBoost: 0.26, // Sand piles rapidly in front of locked wheels
    roughnessAmpM: 0.0085,
    roughnessFreqRadM: 9.2,
    verticalStiffnessMult: 0.68,
    coolingFactor: 1.15,
  },
  mud: {
    // Wet clay mud: low shear peak, heavy viscous suction, aquaplaning & sticky rut walls
    Bx: 7.2,
    Cx: 1.22,
    Ex: 0.14,
    kappaPeak: 0.24,
    By: 5.4,
    Cy: 1.18,
    Ey: 0.12,
    alphaPeak: 0.30,
    relaxationScale: 1.65,
    baseRollingResist: 0.32,
    rutBulldozeGain: 4.2,
    rutLateralGain: 3.3,
    steerPlowGain: 0.36,
    brakingWedgeBoost: 0.08,
    roughnessAmpM: 0.0105,
    roughnessFreqRadM: 11.4,
    verticalStiffnessMult: 0.62,
    coolingFactor: 2.2,
  },
  grass: {
    Bx: 10.2,
    Cx: 1.42,
    Ex: 0.28,
    kappaPeak: 0.165,
    By: 7.2,
    Cy: 1.40,
    Ey: 0.26,
    alphaPeak: 0.22,
    relaxationScale: 1.32,
    baseRollingResist: 0.12,
    rutBulldozeGain: 0.4,
    rutLateralGain: 0.4,
    steerPlowGain: 0.10,
    brakingWedgeBoost: 0.04,
    roughnessAmpM: 0.009,
    roughnessFreqRadM: 7.4,
    verticalStiffnessMult: 0.88,
    coolingFactor: 1.3,
  },
};

/**
 * Deterministic multi-octave spatial micro-roughness height perturbation (meters)
 * for wheel-hub chatter on gravel stones, sand ripples, mud clods, and serrated curbs.
 */
export function sampleSurfaceMicroRoughness(
  wx: number,
  wz: number,
  surface: SurfaceType,
): number {
  const prof = SURFACE_PHYSICS_PROFILES[surface];
  if (prof.roughnessAmpM <= 0.0015) return 0;
  const f = prof.roughnessFreqRadM;
  const n1 = Math.sin(wx * f + wz * f * 0.73);
  const n2 = Math.cos(wx * f * 1.91 - wz * f * 1.47);
  const n3 = Math.sin((wx - wz) * f * 0.52);
  return prof.roughnessAmpM * (0.52 * n1 + 0.33 * n2 + 0.15 * n3);
}

/**
 * Computes hydrodynamic aquaplaning grip/load retention factor [0.22..1.0].
 * In wet standing mud puddles above ~12 m/s (43 km/h), water wedge lifts the slick contact patch!
 */
export function computeAquaplaningFactor(
  speedMs: number,
  wetness: number,
  rutDepthM: number,
): number {
  if (wetness <= 0.25 || speedMs < 8.0) return 1.0;
  const standingWater = clamp(wetness * 0.75 + rutDepthM * 2.4, 0, 1.2);
  const hydroSpeed = smoothstep(10.0, 34.0, speedMs);
  const loss = clamp(standingWater * hydroSpeed * 0.72, 0, 0.78);
  return 1.0 - loss;
}

/**
 * Updates per-wheel tire mud-clogging state [0..1].
 * Driving in wet mud rapidly packs sticky clay into the contact patch; exiting onto
 * dry tarmac/gravel progressively slings the mud clear proportional to wheel spin speed!
 */
export function stepTireMudClogging(
  prevClog: number,
  surface: SurfaceType,
  wetness: number,
  wheelSpeedMs: number,
  slipMag: number,
  dt: number,
): number {
  if (surface === 'mud') {
    const packRate = (0.42 + wetness * 0.65 + Math.min(1.5, slipMag) * 0.5) * Math.min(1.5, 0.25 + wheelSpeedMs * 0.14);
    return clamp(prevClog + (1.0 - prevClog) * Math.min(1, packRate * dt), 0, 1);
  }
  if (prevClog <= 1e-4) return 0;
  // Centrifugal slinging + scrubbing clears mud faster at higher wheel speeds & on abrasive gravel/asphalt
  const scrubMult = surface === 'gravel' ? 1.55 : surface === 'sand' ? 1.35 : 1.0;
  const cleanRate = (0.08 + wheelSpeedMs * 0.14 + Math.min(1.5, slipMag) * 0.45) * scrubMult;
  return Math.max(0, prevClog - cleanRate * dt);
}
