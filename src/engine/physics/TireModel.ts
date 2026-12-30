import { DEG2RAD, clamp, smoothstep } from './PhysicsMath.ts';
import { BMW_M4_GT3_SPEC } from './BMWM4GT3Preset.ts';
import type { SurfaceType } from './PhysicsTypes.ts';
import { SURFACE_PHYSICS_PROFILES } from './SurfacePhysics.ts';

export interface TireSolveInput {
  dt: number;
  fz: number; // N live vertical contact load
  vxWheel: number; // m/s forward velocity in wheel plane
  vyWheel: number; // m/s lateral velocity in wheel plane (+ = left)
  wheelOmega: number; // rad/s wheel angular velocity
  loadedRadius: number; // m live loaded tire radius
  camberRad: number; // rad live camber angle (negative = top leaned in)
  casterRad: number; // rad caster angle
  sideSign: number; // +1 = left wheel, -1 = right wheel
  surface: SurfaceType; // active terrain discipline
  surfaceGrip: number; // track surface multiplier (1.0 asphalt, ~0.88 curb, ~0.64 gravel, ~0.50 sand, ~0.40 mud)
  baseMu: number; // nominal peak mu at Fz0 (~1.44 Pirelli DHF)
  gripMultiplier: number; // user setup multiplier
  loadSensitivity: number; // mu drop per dfz (~0.14)
  relaxationLengthM: number; // carcass transient relaxation length (~0.32m)
  muThermal: number;
  muPressure: number;
  muWear: number;
  carcassStiffnessScale: number;
}

export interface TireSolveOutput {
  fx: number; // N longitudinal tire force (+ = forward drive)
  fy: number; // N lateral tire force (+ = left)
  mz: number; // Nm self-aligning torque
  muEffective: number; // effective peak mu including load sensitivity, thermal, PSI, wear, surface
  kappaRaw: number; // instantaneous longitudinal slip ratio
  alphaRaw: number; // instantaneous lateral slip angle (rad)
  kappaEff: number; // carcass-relaxed slip ratio
  alphaEff: number; // carcass-relaxed slip angle (rad)
  vsx: number; // m/s longitudinal slip velocity (for thermal flash heat)
  vsy: number; // m/s lateral slip velocity
  lateralFlexM: number; // physical sidewall lateral deflection (m)
  longitudinalFlexM: number; // physical carcass longitudinal wind-up (m)
}

// Sharp GT3 Pirelli DHF Pacejka Magic Formula shape coefficients
const MF_BX = 18.0; // longitudinal stiffness (sharp peak ~9.5% slip ratio)
const MF_CX = 1.66; // realistic post-peak lock-up/spin drop-off
const MF_EX = 0.45;
const KAPPA_PEAK = 0.095;

const MF_BY = 11.4; // lateral cornering stiffness (sharp peak ~7.6° slip angle)
const MF_CY = 1.68; // sharp GT3 slick breakaway into sliding friction
const MF_EY = 0.42;
const ALPHA_PEAK = 0.132; // ~7.6 degrees

function magicFormulaNormalized(x: number, B: number, C: number, E: number): number {
  const bx = B * x;
  return Math.sin(C * Math.atan(bx - E * (bx - Math.atan(bx))));
}

/**
 * Computes load-dependent peak friction coefficient mu(Fz) with:
 * - Minimum contact-patch collapse below Fz_min (450 N)
 * - Nonlinear load sensitivity above Fz_min (dfz = (Fz - Fz0)/Fz0)
 * - Structural carcass overload cliff above Fz_max (8500 N)
 */
export function computeLoadDependentMu(
  fz: number,
  baseMu: number,
  loadSensitivity: number,
  fz0 = BMW_M4_GT3_SPEC.tireNominalLoadFz0,
  fzMin = BMW_M4_GT3_SPEC.tireMinLoadFz,
  fzMax = BMW_M4_GT3_SPEC.tireMaxLoadFz,
): number {
  if (fz <= 1) return 0;

  // Normalized load change relative to nominal corner load Fz0
  const dfz = (fz - fz0) / fz0;
  let mu = baseMu * Math.max(0.45, 1 - loadSensitivity * dfz);

  // Maximum saturation / overload cliff above Fz_max (carcass distortion & heat)
  if (fz > fzMax) {
    const over = (fz - fzMax) / fz0;
    mu -= 0.22 * over * over;
  }

  mu = Math.max(0.25, mu);

  // Smooth contact patch integrity collapse below Fz_min
  if (fz < fzMin) {
    const integrity = smoothstep(20, fzMin, fz);
    mu *= integrity;
  }

  return mu;
}

/**
 * Per-wheel Load-Dependent MF-Tyre Pacejka Solver with:
 * - Transient carcass flex & relaxation length (Bernard & Clover, zero 1/Vx blow-up)
 * - Sharp GT3 slick slip curves with post-peak drop-off
 * - Combined-slip normalized friction ellipse
 * - Dynamic camber grip bonus & camber thrust
 * - Pneumatic + mechanical trail Self-Aligning Torque (Mz)
 */
export class TireModel {
  // Unclamped transient relaxation-length slip states (allows real full-angle slides & 100% lock-ups)
  kappaEff = 0;
  alphaEff = 0;

  reset(): void {
    this.kappaEff = 0;
    this.alphaEff = 0;
  }

  solve(input: TireSolveInput): TireSolveOutput {
    const fz = Math.max(0, input.fz);
    const r = Math.max(0.15, input.loadedRadius);
    const wheelSurfaceSpeed = input.wheelOmega * r;

    // Raw slip velocities at contact patch
    const vsx = wheelSurfaceSpeed - input.vxWheel; // + = spinning forward faster than road
    const vsy = input.vyWheel; // + = sliding left (+X)

    // Smooth low-speed velocity regularization (never divide by raw Vx near 0!)
    const absVx = Math.abs(input.vxWheel);
    const vRegLong = Math.max(absVx, Math.abs(wheelSurfaceSpeed), 1.6);
    const vRegLat = Math.max(absVx, 1.6);

    const kappaRaw = clamp(vsx / vRegLong, -1.5, 1.5);
    const alphaRaw = clamp(Math.atan2(vsy, vRegLat), -1.2, 1.2);

    if (fz <= 1) {
      // Unloaded tire in air: decay transient slip cleanly to zero
      const decay = Math.exp(-18 * input.dt);
      this.kappaEff *= decay;
      this.alphaEff *= decay;
      return {
        fx: 0,
        fy: 0,
        mz: 0,
        muEffective: 0,
        kappaRaw,
        alphaRaw,
        kappaEff: this.kappaEff,
        alphaEff: this.alphaEff,
        vsx,
        vsy,
        lateralFlexM: 0,
        longitudinalFlexM: 0,
      };
    }

    const surfProf = SURFACE_PHYSICS_PROFILES[input.surface];

    // 1. Relaxation lengths & carcass stiffness (modulated by live hot PSI + loose soil compliance)
    const sigmaY = clamp(
      (input.relaxationLengthM * surfProf.relaxationScale) / Math.max(0.65, input.carcassStiffnessScale),
      0.14,
      1.15,
    );
    const sigmaX = sigmaY * 0.65;

    // Exact first-order exponential transient relaxation length integration (Bernard & Clover):
    //   d(alphaEff)/dt = (|Vx| / sigmaY) * (alphaRaw - alphaEff)
    //   d(kappaEff)/dt = (|Vx| / sigmaX) * (kappaRaw - kappaEff)
    const rateY = Math.max(absVx, 1.0) / sigmaY;
    const rateX = Math.max(absVx, 1.0) / sigmaX;

    const expY = Math.exp(-rateY * input.dt);
    const expX = Math.exp(-rateX * input.dt);

    this.alphaEff = this.alphaEff * expY + alphaRaw * (1 - expY);
    this.kappaEff = this.kappaEff * expX + kappaRaw * (1 - expX);

    const kappaEff = this.kappaEff;
    const alphaEff = this.alphaEff;

    // 2. Load-Dependent Peak Friction Coefficient mu(Fz, thermal, PSI, wear, surface, camber)
    const muLoad = computeLoadDependentMu(fz, input.baseMu, input.loadSensitivity);

    // Optimal GT3 camber window ~ -3.0° to -3.8° slightly increases peak cornering mu
    const camberDeg = input.camberRad * DEG2RAD === 0 ? 0 : input.camberRad * (180 / Math.PI);
    const camberOptLoss = Math.abs(camberDeg + 3.2) * 0.008;
    const camberGripFactor = clamp(1.02 - camberOptLoss, 0.9, 1.025);

    // Loose-surface braking wedge (gravel/sand piles ahead of a sliding/locked tire under braking)
    const isBrakingSlip = kappaEff < -0.10 && input.vxWheel > 1.5;
    const wedgeBoost = isBrakingSlip
      ? 1.0 + surfProf.brakingWedgeBoost * smoothstep(0.10, 0.55, Math.abs(kappaEff))
      : 1.0;

    const muEffective =
      muLoad *
      input.surfaceGrip *
      input.gripMultiplier *
      input.muThermal *
      input.muPressure *
      input.muWear *
      camberGripFactor;

    const Dx = fz * muEffective * 1.02 * wedgeBoost; // longitudinal peak (+ braking wedge on loose soil)
    const Dy = fz * muEffective; // lateral peak

    // 3. Combined Slip Friction Ellipse using per-surface Pacejka curves
    const sx = kappaEff / surfProf.kappaPeak;
    const sy = alphaEff / surfProf.alphaPeak;
    const sComb = Math.sqrt(sx * sx + sy * sy);

    let fx = 0;
    let fy = 0;

    if (sComb > 1e-6) {
      const magX = magicFormulaNormalized(
        sComb * surfProf.kappaPeak,
        surfProf.Bx,
        surfProf.Cx,
        surfProf.Ex,
      );
      const magY = magicFormulaNormalized(
        sComb * surfProf.alphaPeak,
        surfProf.By,
        surfProf.Cy,
        surfProf.Ey,
      );

      fx = (sx / sComb) * Dx * magX;
      fy = -(sy / sComb) * Dy * magY; // opposes positive lateral slip velocity (+X left)
    }

    // 4. Camber Thrust (negative camber leans tire inward -> force toward center of car)
    const fyCamber = fz * input.camberRad * 0.14 * input.sideSign * smoothstep(0.2, 2.0, absVx);
    fy += fyCamber;

    // Final ellipse safety bound so camber thrust cannot exceed physical friction budget
    const forceNorm = Math.sqrt((fx / Math.max(1, Dx)) ** 2 + (fy / Math.max(1, Dy)) ** 2);
    if (forceNorm > 1.02) {
      const inv = 1.02 / forceNorm;
      fx *= inv;
      fy *= inv;
    }

    // 5. Low-speed viscous bristle stabilization (eliminates jitter while parked/crawling)
    const lowSpeedBlend = 1 - smoothstep(0.4, 2.2, absVx);
    if (lowSpeedBlend > 0) {
      const damp = 1800 * (fz / BMW_M4_GT3_SPEC.tireNominalLoadFz0) * lowSpeedBlend;
      const fxStick = clamp(-vsy * 0 + vsx * damp, -Dx * 0.6, Dx * 0.6);
      const fyStick = clamp(-vsy * damp, -Dy * 0.6, Dy * 0.6);
      fx = fx * (1 - lowSpeedBlend * 0.45) + fxStick * (lowSpeedBlend * 0.45);
      fy = fy * (1 - lowSpeedBlend * 0.45) + fyStick * (lowSpeedBlend * 0.45);
    }

    // 6. Self-Aligning Torque Mz = -(pneumaticTrail + mechanicalTrail) * Fy
    const alphaRatio = Math.abs(alphaEff) / surfProf.alphaPeak;
    const pneumaticTrail = 0.038 * Math.exp(-Math.pow(alphaRatio, 1.6)) * (1 - 0.35 * Math.min(1, Math.abs(kappaEff) / 0.25));
    const mechanicalTrail = r * Math.tan(Math.max(0, input.casterRad)) * 0.42;
    const mz = -(pneumaticTrail + mechanicalTrail) * fy;

    // Expose physical visual flex scaled cleanly by force vs carcass stiffness
    const kLat = 135000 * input.carcassStiffnessScale;
    const kLong = 195000 * input.carcassStiffnessScale;
    const visualLatFlex = clamp(fy / kLat, -0.04, 0.04);
    const visualLongFlex = clamp(fx / kLong, -0.025, 0.025);

    return {
      fx,
      fy,
      mz,
      muEffective,
      kappaRaw,
      alphaRaw,
      kappaEff,
      alphaEff,
      vsx,
      vsy,
      lateralFlexM: visualLatFlex,
      longitudinalFlexM: visualLongFlex,
    };
  }
}

/**
 * Stateless helper evaluating pure steady-state MF-Tyre forces at a given (Fz, kappa, alpha)
 * for automated validation tests (load sensitivity & combined slip verification).
 */
export function evaluateSteadyStateTire(
  fz: number,
  kappa: number,
  alphaRad: number,
  baseMu = 1.44,
  loadSensitivity = 0.14,
): { fx: number; fy: number; muPeak: number } {
  const muLoad = computeLoadDependentMu(fz, baseMu, loadSensitivity);
  const Dx = fz * muLoad * 1.02;
  const Dy = fz * muLoad;
  const sx = kappa / KAPPA_PEAK;
  const sy = alphaRad / ALPHA_PEAK;
  const sComb = Math.sqrt(sx * sx + sy * sy);
  if (sComb < 1e-8) return { fx: 0, fy: 0, muPeak: muLoad };
  const magX = magicFormulaNormalized(sComb * KAPPA_PEAK, MF_BX, MF_CX, MF_EX);
  const magY = magicFormulaNormalized(sComb * ALPHA_PEAK, MF_BY, MF_CY, MF_EY);
  return {
    fx: (sx / sComb) * Dx * magX,
    fy: -(sy / sComb) * Dy * magY,
    muPeak: muLoad,
  };
}
