import { clamp, smoothstep } from './PhysicsMath.ts';
import { BMW_M4_GT3_SPEC } from './BMWM4GT3Preset.ts';

export interface TireThermoInput {
  fz: number; // N vertical contact load
  fx: number; // N longitudinal tire force
  fy: number; // N lateral tire force
  vsx: number; // m/s longitudinal slip velocity (omega*R - vx)
  vsy: number; // m/s lateral slip velocity
  wheelSpeedMs: number; // m/s longitudinal wheel speed magnitude
  verticalDeflectionM: number; // m
  lateralFlexM: number; // m
  camberRad: number; // live dynamic camber (negative = top tilted in)
  sideSign: number; // +1 = left wheel, -1 = right wheel
  brakePowerWatts: number; // W dissipated in rotor
  ambientTempC: number;
  trackTempC: number;
  coldPressurePsi: number;
}

export interface TireThermoOutput {
  muThermal: number; // thermal grip curve multiplier
  muPressure: number; // PSI pressure window grip multiplier
  muWear: number; // tread wear + graining multiplier
  verticalStiffnessScale: number; // tire vertical spring factor from hot PSI
  carcassStiffnessScale: number; // tire lateral/longitudinal carcass factor from hot PSI
  psiHot: number; // ideal gas law hot pressure (PSI)
  tempIMO: [number, number, number];
  tempCarcassC: number;
  tempCoreC: number;
  brakeTempC: number;
  brakeFadeFactor: number; // 0.65..1.0
  wear: number; // 0..1
  graining: number; // 0..1
}

const OPTIMAL_HOT_PSI = 27.0; // Pirelli P Zero DHF sweet spot (26.5–27.5 PSI)
const CELSIUS_TO_KELVIN = 273.15;

/**
 * Multi-layer GT3 Tire & Brake Thermodynamic Model:
 * - 3-zone tread Surface Flash Layer (Inner / Middle / Outer °C)
 * - Bulk Tread / Carcass Layer (°C)
 * - Core Air / Gas Cavity (°C) driving Ideal Gas Law hot PSI
 * - Heat sources: friction slip power (IMO weighted by camber/Fy/crown),
 *   cyclic carcass hysteresis flexing, and radiant brake rotor heat
 * - Heat sinks: convective airflow cooling, asphalt conduction, internal layer conduction
 * - Wear & temporary surface graining with recovery
 */
export class TireThermo {
  // Surface flash temperatures [Inner, Middle, Outer] °C
  tempInnerC = 24;
  tempMiddleC = 24;
  tempOuterC = 24;

  // Bulk layers °C
  tempCarcassC = 24;
  tempCoreC = 24;

  // Brake rotor °C
  brakeTempC = 80;

  // Dynamic pressure & degradation
  psiHot = 22.6;
  wear = 0; // 0 = brand new, 1 = completely worn
  graining = 0; // 0 = clean rubber, 1 = heavily grained

  constructor(
    coldPressurePsi = 22.6,
    ambientTempC = 24,
    tireWarmers = true,
  ) {
    this.reset(coldPressurePsi, ambientTempC, tireWarmers);
  }

  reset(coldPressurePsi: number, ambientTempC: number, tireWarmers: boolean): void {
    if (tireWarmers) {
      // Pre-heated GT3 race blanket launch (~82°C carcass / ~78°C core / ~26.9 PSI hot)
      this.tempInnerC = 82;
      this.tempMiddleC = 80;
      this.tempOuterC = 79;
      this.tempCarcassC = 81;
      this.tempCoreC = 78;
      this.brakeTempC = 340;
    } else {
      this.tempInnerC = ambientTempC;
      this.tempMiddleC = ambientTempC;
      this.tempOuterC = ambientTempC;
      this.tempCarcassC = ambientTempC;
      this.tempCoreC = ambientTempC;
      this.brakeTempC = Math.max(ambientTempC, 40);
    }
    this.wear = 0;
    this.graining = 0;
    this.psiHot = coldPressurePsi * ((this.tempCoreC + CELSIUS_TO_KELVIN) / (ambientTempC + CELSIUS_TO_KELVIN));
  }

  step(dt: number, input: TireThermoInput): TireThermoOutput {
    const fzNorm = clamp(input.fz / BMW_M4_GT3_SPEC.tireNominalLoadFz0, 0, 3.0);
    const speed = Math.max(0, input.wheelSpeedMs);

    // 1. Ideal Gas Law hot pressure update
    const tCoreK = Math.max(200, this.tempCoreC + CELSIUS_TO_KELVIN);
    const tAmbK = Math.max(200, input.ambientTempC + CELSIUS_TO_KELVIN);
    this.psiHot = clamp(input.coldPressurePsi * (tCoreK / tAmbK), 14.0, 42.0);
    const psiDelta = this.psiHot - OPTIMAL_HOT_PSI;

    // 2. Friction Slip Heat Power: P_slip = |Fx * Vsx| + |Fy * Vsy|
    const slipPowerW =
      Math.abs(input.fx * input.vsx) + Math.abs(input.fy * input.vsy);

    // Distribute flash heat across Inner / Middle / Outer zones based on camber, lateral load & crown
    // Positive camber effect pushes load toward Inner for negative camber (-3.5°)
    const camberBias = clamp(-input.camberRad * 7.5, -0.45, 0.45);
    const latBias = clamp((input.fy * input.sideSign) / 8500, -0.35, 0.35);
    const crownBias = clamp(psiDelta * 0.085, -0.25, 0.32); // over-inflated crowns Middle zone

    let wInner = Math.max(0.08, 0.33 + camberBias - latBias * 0.65 - crownBias * 0.5);
    let wMiddle = Math.max(0.12, 0.34 + crownBias * 1.15);
    let wOuter = Math.max(0.08, 0.33 - camberBias + latBias * 0.65 - crownBias * 0.5);
    const wSum = wInner + wMiddle + wOuter;
    wInner /= wSum;
    wMiddle /= wSum;
    wOuter /= wSum;

    // Fraction of slip power absorbed by rubber surface flash layer (~14% enters tire; multi-lap thermal buildup)
    const qSurfTotal = slipPowerW * 0.14;
    const cSurfZone = 780; // J/°C per tread zone (prevents unrealistic instant overheating spikes)

    // 3. Carcass Flexing Hysteresis Heating (amplified when under-inflated)
    const underInflateFlexBoost = 1 + Math.max(0, -psiDelta) * 0.14;
    const qHysteresis =
      input.fz *
      speed *
      (0.008 + input.verticalDeflectionM * 0.65 + Math.abs(input.lateralFlexM) * 1.35) *
      0.055 *
      underInflateFlexBoost;

    // 4. Brake Rotor Thermal Balance (steel ventilated disc: high thermal mass for multi-lap heat soak)
    const cBrake = 4800;
    const brakeAirCool = (8 + 1.9 * Math.pow(speed, 0.8)) * (this.brakeTempC - input.ambientTempC);
    const dTBrake = ((input.brakePowerWatts - brakeAirCool) / cBrake) * dt;
    this.brakeTempC = clamp(this.brakeTempC + dTBrake, input.ambientTempC, 1200);

    // Radiant/conductive heat transfer from hot brake rotor through rim into core air
    const qBrakeToCore = Math.max(0, this.brakeTempC - this.tempCoreC) * 0.75;

    // 5. Internal Layer Conduction (Surface <-> Carcass <-> Core Air)
    const avgSurf = (this.tempInnerC + this.tempMiddleC + this.tempOuterC) / 3;
    const kSurfToCarcass = 8.5; // W/°C per zone
    const kCarcassToCore = 6.5; // W/°C

    // External cooling: convection (velocity-dependent) + track asphalt conduction (load-dependent)
    const hAir = 2.6 + 0.78 * Math.pow(speed, 0.75); // W/°C per zone
    const hTrack = 4.2 * fzNorm; // W/°C per zone

    // Update IMO surface zones
    const updateZone = (tZone: number, weight: number): number => {
      const qIn = qSurfTotal * weight;
      const qCondInt = (tZone - this.tempCarcassC) * kSurfToCarcass;
      const qAir = (tZone - input.ambientTempC) * hAir;
      const qTrack = (tZone - input.trackTempC) * hTrack;
      // Lateral blending between neighboring tread zones
      const qBlend = (tZone - avgSurf) * 2.2;
      return clamp(tZone + ((qIn - qCondInt - qAir - qTrack - qBlend) / cSurfZone) * dt, input.ambientTempC - 5, 210);
    };

    this.tempInnerC = updateZone(this.tempInnerC, wInner);
    this.tempMiddleC = updateZone(this.tempMiddleC, wMiddle);
    this.tempOuterC = updateZone(this.tempOuterC, wOuter);

    const newAvgSurf = (this.tempInnerC + this.tempMiddleC + this.tempOuterC) / 3;
    const qSurfFromAll = (newAvgSurf - this.tempCarcassC) * (kSurfToCarcass * 3);
    const qCarcassToCore = (this.tempCarcassC - this.tempCoreC) * kCarcassToCore;
    const qCarcassAir = (this.tempCarcassC - input.ambientTempC) * (1.8 + 0.38 * Math.pow(speed, 0.7));

    // Bulk carcass & core air thermal masses (calibrated for multi-lap heat buildup & retention on straights)
    const cCarcass = 7800; // J/°C
    const cCore = 2400; // J/°C (sealed internal gas + inner liner)

    this.tempCarcassC = clamp(
      this.tempCarcassC + ((qHysteresis + qSurfFromAll - qCarcassToCore - qCarcassAir) / cCarcass) * dt,
      input.ambientTempC - 5,
      165,
    );

    const qCoreRimCool = (this.tempCoreC - input.ambientTempC) * (0.30 + 0.05 * Math.pow(speed, 0.7));
    this.tempCoreC = clamp(
      this.tempCoreC + ((qCarcassToCore + qBrakeToCore - qCoreRimCool) / cCore) * dt,
      input.ambientTempC - 5,
      145,
    );

    // 6. Wear & Graining Dynamics
    const effectiveTemp = 0.62 * newAvgSurf + 0.38 * this.tempCarcassC;
    const overheatRatio = Math.max(0, (effectiveTemp - 102) / 30);
    const slipWearRate = (slipPowerW / 180000) * (1 + overheatRatio * 2.8) * 0.00018;
    this.wear = clamp(this.wear + slipWearRate * dt, 0, 1);

    // Temporary surface graining when sliding cold or overheated
    const coldSlide = newAvgSurf < 62 && slipPowerW > 12000;
    const hotSlide = newAvgSurf > 108 && slipPowerW > 10000;
    if (coldSlide || hotSlide) {
      this.graining = clamp(this.graining + (slipPowerW / 260000) * 0.025 * dt, 0, 1);
    } else if (newAvgSurf >= 72 && newAvgSurf <= 100 && fzNorm > 0.25) {
      // Smooth scrubbing cleans off graining inside the optimal temp window
      this.graining = clamp(this.graining - 0.012 * (speed / 35) * dt, 0, 1);
    }

    // 7. Compute Thermal, Pressure, Wear & Brake Grip Multipliers
    let muThermal = 1.0;
    if (effectiveTemp < 75) {
      // Cold / glassy slick (<65°C low grip, climbs smoothly into 75°C window)
      muThermal = 0.80 + smoothstep(20, 75, effectiveTemp) * 0.20;
    } else if (effectiveTemp > 95) {
      // Overheated / blistering progressive drop-off above 95–105°C
      muThermal = 1.0 - smoothstep(95, 145, effectiveTemp) * 0.22;
    }

    // Ideal PSI window: 26.5–27.5 PSI gives 1.00x; drifting off drops grip smoothly
    const absPsiOff = Math.max(0, Math.abs(psiDelta) - 0.5);
    const muPressure = clamp(1.0 - absPsiOff * absPsiOff * 0.0095 - absPsiOff * 0.012, 0.86, 1.0);

    // Wear curve: mild drop through first 75%, sharper cliff past 75%
    const wearLoss = this.wear * 0.07 + Math.max(0, this.wear - 0.75) * 0.35;
    const muWear = clamp(1.0 - wearLoss - this.graining * 0.09, 0.65, 1.0);

    // Pressure-dependent carcass compliance scales (normalized to 27.0 PSI)
    const pRatio = clamp(this.psiHot / OPTIMAL_HOT_PSI, 0.65, 1.45);
    const verticalStiffnessScale = Math.pow(pRatio, 0.85);
    const carcassStiffnessScale = Math.pow(pRatio, 0.75);

    // Brake fade curve (cold brakes slightly weaker; >780°C fades progressively)
    let brakeFadeFactor = 1.0;
    if (this.brakeTempC < BMW_M4_GT3_SPEC.brakeOptimalTempMinC) {
      brakeFadeFactor = 0.82 + 0.18 * smoothstep(50, BMW_M4_GT3_SPEC.brakeOptimalTempMinC, this.brakeTempC);
    } else if (this.brakeTempC > BMW_M4_GT3_SPEC.brakeFadeTempStartC) {
      brakeFadeFactor = 1.0 - 0.34 * smoothstep(BMW_M4_GT3_SPEC.brakeFadeTempStartC, 1120, this.brakeTempC);
    }

    return {
      muThermal,
      muPressure,
      muWear,
      verticalStiffnessScale,
      carcassStiffnessScale,
      psiHot: this.psiHot,
      tempIMO: [this.tempInnerC, this.tempMiddleC, this.tempOuterC],
      tempCarcassC: this.tempCarcassC,
      tempCoreC: this.tempCoreC,
      brakeTempC: this.brakeTempC,
      brakeFadeFactor,
      wear: this.wear,
      graining: this.graining,
    };
  }
}
