import type { VehiclePhysicsParams } from './PhysicsTypes.ts';
import { clamp, lerp } from './PhysicsMath.ts';

/**
 * BMW M4 GT3 (P58 3.0L Twin-Turbo I6 + Xtrac 6-Speed Sequential Transaxle + Pirelli P Zero DHF)
 * Baseline reference data cross-checked with BMW Motorsport specs & ACC/iRacing homologation data.
 */
export const BMW_M4_GT3_SPEC = {
  // Masses (total 1,300 kg = 1,206 kg sprung + 4 × 23.5 kg unsprung corners)
  unsprungMassPerCornerKg: 23.5,

  // Principal moments of inertia (kg·m²) — front-mid inline-6 layout, long 2.917m wheelbase
  inertiaPitch: 2180,
  inertiaYaw: 2420,
  inertiaRoll: 640,

  // Exact geometry matching dinamika_car_2.glb
  frontAxleZ: 1.579,
  rearAxleZ: -1.338,
  wheelbase: 2.917,
  frontHalfTrack: 0.842,
  rearHalfTrack: 0.84,
  frontFreeRadius: 0.346, // 325/680-18 Pirelli DHF
  rearFreeRadius: 0.349, // 325/705-18 Pirelli DHF
  hubRestY: 0.343,

  // Double-wishbone travel & progressive bump stop envelope
  maxBumpTravelM: 0.082,
  maxDroopTravelM: 0.075,
  bumpStopEngageM: 0.056, // engages last ~26mm before hard stop
  bumpStopRateNm: 680000, // progressive quadratic rubber bump stop

  // Asymmetric 4-way dampers (velocity knee at 0.08 m/s)
  damperKneeMs: 0.08,
  frontSlowBump: 12200,
  frontFastBump: 6600,
  frontSlowRebound: 17800,
  frontFastRebound: 8900,
  rearSlowBump: 10800,
  rearFastBump: 5900,
  rearSlowRebound: 15800,
  rearFastRebound: 7800,

  // Suspension camber gain (deg per m of bump compression — double-wishbone negative gain)
  frontCamberGainDegPerM: -26.0,
  rearCamberGainDegPerM: -21.0,

  // Tire vertical sidewall compliance (nominal at 27.0 PSI)
  tireVerticalStiffnessNominal: 285000, // N/m
  tireVerticalDamping: 3200, // N·s/m
  tireNominalLoadFz0: 3600, // N rated corner load
  tireMinLoadFz: 450, // N below this contact patch integrity collapses
  tireMaxLoadFz: 8500, // N above this carcass overload cliff kicks in

  // Powertrain (BMW P58 3.0L Twin-Turbo I6)
  idleRpm: 1250,
  redlineRpm: 7250,
  peakTorqueRefNm: 650,
  peakTorqueRefRpm: 4800,
  upshiftRpm: 6750,
  downshiftRpm: 4300,
  shiftCutTimeSec: 0.055,
  drivetrainEfficiency: 0.9,
  wheelInertiaKgM2: 1.45,
  engineInertiaKgM2: 0.22,
  reverseRatio: -2.65,
  // Xtrac 6-speed sequential FIA medium-track ratios
  gearRatios: [0, 2.75, 2.06, 1.64, 1.36, 1.15, 0.99] as readonly number[],

  // Braking (6-piston front / 4-piston rear ventilated steel rotors)
  brakeWheelRadiusRef: 0.346,
  brakeOptimalTempMinC: 320,
  brakeOptimalTempMaxC: 720,
  brakeFadeTempStartC: 780,
};

/**
 * Normalized P58 twin-turbo inline-6 torque table [rpm, fraction of peak torque].
 * Flat boost-controlled plateau ~3,400–5,800 RPM reaching ~440 kW (~590 hp) near 6,500 RPM.
 */
export const BMW_P58_TORQUE_TABLE: ReadonlyArray<[number, number]> = [
  [1000, 0.42],
  [1500, 0.56],
  [2200, 0.74],
  [3000, 0.92],
  [3600, 0.99],
  [4500, 1.0],
  [5400, 0.99],
  [6000, 0.96],
  [6500, 0.92],
  [6950, 0.85],
  [7250, 0.74],
];

export function sampleBMWP58TorqueCurve(rpm: number): number {
  const table = BMW_P58_TORQUE_TABLE;
  if (rpm <= table[0][0]) return table[0][1];
  const last = table[table.length - 1];
  if (rpm >= last[0]) return last[1];

  for (let i = 0; i < table.length - 1; i++) {
    const [r0, t0] = table[i];
    const [r1, t1] = table[i + 1];
    if (rpm >= r0 && rpm <= r1) {
      const f = clamp((rpm - r0) / (r1 - r0), 0, 1);
      return lerp(t0, t1, f);
    }
  }
  return 0.85;
}

/**
 * Default BMW M4 GT3 physics parameters (used by VehicleNode, Inspector, and validation tests).
 */
export const DEFAULT_BMW_M4_GT3_PARAMS: VehiclePhysicsParams = {
  modelUrl: '/models/dinamika_car_2.glb',
  damageEnabled: true,
  tireWarmers: true,
  ambientTempC: 24,
  trackTempC: 32,

  // Chassis
  mass: 1300,
  weightDistFront: 0.51,
  cgHeight: 0.46,
  wheelbase: 2.917,
  frontTrack: 1.684,
  rearTrack: 1.68,

  // Tires (Pirelli P Zero DHF)
  gripMultiplier: 1.0,
  tireBaseMu: 1.56,
  loadSensitivity: 0.14,
  coldPressureFrontPsi: 22.6,
  coldPressureRearPsi: 22.6,
  relaxationLengthM: 0.32,

  // Double-Wishbone Suspension & ARBs
  frontSpringRate: 150000,
  rearSpringRate: 125000,
  frontArbRate: 44000,
  rearArbRate: 38000,
  damperScale: 1.0,
  suspensionStiffness: 1.0,
  frontRideHeightMm: 52,
  rearRideHeightMm: 57,

  // Alignment
  frontCamberDeg: -3.5,
  rearCamberDeg: -2.5,
  frontToeDeg: -0.12,
  rearToeDeg: 0.2,
  casterDeg: 11.8,

  // Aero
  downforceScale: 1.0,
  frontSplitterLevel: 2,
  rearWingAngleDeg: 4,

  // Powertrain & LSD
  maxPowerKw: 440,
  engineMap: 1,
  finalDrive: 3.45,
  lsdPreloadNm: 95,
  lsdPowerLock: 0.45,
  lsdCoastLock: 0.6,
  autoShift: true,

  // Brakes & Electronics
  maxBrakeForce: 26000,
  brakeBiasFront: 0.585,
  absEnabled: true,
  absLevel: 4,
  tcEnabled: true,
  tcLevel: 4,
  steerAssist: 0.55,
  steeringSmoothing: 0.45,
  throttleSmoothing: 0.35,
  brakeSmoothing: 0.30,
};
