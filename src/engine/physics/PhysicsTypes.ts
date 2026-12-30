import { Vec3 } from './PhysicsMath.ts';

export type CornerIndex = 0 | 1 | 2 | 3; // 0=FL, 1=FR, 2=RL, 3=RR
export type CornerId = 'FL' | 'FR' | 'RL' | 'RR';
export const CORNER_IDS: readonly CornerId[] = ['FL', 'FR', 'RL', 'RR'];

export type SurfaceType = 'asphalt' | 'curb' | 'gravel' | 'grass' | 'mud' | 'sand';
export type VehicleCameraMode = 'chase' | 'cockpit' | 'helmet' | 'wheel' | 'hood' | 'free';

export interface GroundSample {
  height: number;
  normal: Vec3;
  surface: SurfaceType;
  gripScale: number;
  /** Carved soft-surface rut depth at this sample point (meters, >= 0) */
  rutDepth?: number;
  /** Displaced volume-conserved berm/shoulder height at this sample point (meters, >= 0) */
  rutBermHeight?: number;
  /** Rut heightfield slope dH/dx for wheel tramlining and berm climb physics */
  rutGradX?: number;
  /** Rut heightfield slope dH/dz for wheel tramlining and berm climb physics */
  rutGradZ?: number;
  /** Local surface wetness / standing water factor [0..1] */
  wetness?: number;
}

export type GroundQueryFn = (worldX: number, worldZ: number) => GroundSample;

export interface WheelCarveInfo {
  worldX: number;
  worldZ: number;
  forwardX: number;
  forwardZ: number;
  surface: SurfaceType;
  fz: number;
  speedMs: number;
  slipMag: number;
  tireWidthM: number;
  dt: number;
  /** Signed wheel-plane forward velocity along wheel heading (m/s) */
  vxWheel?: number;
  /** Signed tire tread rim speed (wheelOmega * loadedRadius, m/s) */
  wheelRimVelMs?: number;
  /** Signed lateral sliding velocity along wheel-left axis (m/s) */
  lateralSlipVelMs?: number;
  /** Corner index (0=FL, 1=FR, 2=RL, 3=RR) for continuous swept rut stamping */
  cornerIndex?: CornerIndex;
  /** Stable per-vehicle-wheel identifier for swept rut interpolation across frames */
  wheelId?: string;
}

/**
 * Called by 360 Hz vehicle physics when a wheel rolls/slips over a deformable soft surface
 * (mud, sand, loose gravel). Returns instantaneous rut sinkage depth in meters.
 */
export type SoftSurfaceCarveFn = (info: WheelCarveInfo) => number;

export interface VehicleInput {
  throttle: number; // 0..1
  brake: number; // 0..1
  steer: number; // -1 (right) .. +1 (left) in +Z forward / +X left coords
  handbrake: number; // 0..1
  /** Optional direct front road-wheel steer angle (rad) bypassing speed-adaptive keyboard assist. */
  rawSteerRad?: number;
  /** Optional manual shift pulses (used when autoShift is disabled). */
  shiftUp?: boolean;
  shiftDown?: boolean;
}

export interface ImpactEvent {
  localPoint: Vec3; // vehicle local space (+X left, +Y up, +Z forward)
  localNormal: Vec3; // inward push direction in vehicle local space
  intensity: number; // normalized [0..1]
}

export interface VehiclePhysicsParams {
  // Model & Environment
  modelUrl: string;
  damageEnabled: boolean;
  tireWarmers: boolean;
  ambientTempC: number;
  trackTempC: number;

  // Chassis (BMW M4 GT3)
  mass: number; // kg total incl. 4 unsprung corners
  weightDistFront: number; // 0.40..0.60 (51%F / 49%R for M4 GT3)
  cgHeight: number; // m above ground
  wheelbase: number; // m (2.917m M4 GT3 EVO / dinamika_car_2.glb)
  frontTrack: number; // m (1.684m)
  rearTrack: number; // m (1.680m)

  // Tires (Pirelli P Zero DHF GT3 slick)
  gripMultiplier: number; // global grip scaler (0.5..1.8)
  tireBaseMu: number; // nominal peak mu at Fz0 (~1.44 dry slick)
  loadSensitivity: number; // mu drop per normalized load change dfz (~0.14)
  coldPressureFrontPsi: number; // cold inflation PSI (~22.6 -> ~27.0 hot)
  coldPressureRearPsi: number;
  relaxationLengthM: number; // carcass transient relaxation length (0.15..0.65m)

  // Double-Wishbone Suspension & ARBs
  frontSpringRate: number; // N/m wheel rate (~150,000)
  rearSpringRate: number; // N/m wheel rate (~125,000)
  frontArbRate: number; // N/m lateral load transfer stiffness (~52,000)
  rearArbRate: number; // N/m (~34,000)
  damperScale: number; // multiplier on 4-way dampers (0.4..2.0)
  suspensionStiffness: number; // global spring multiplier (backward compat)
  frontRideHeightMm: number; // mm static ride height (45..85)
  rearRideHeightMm: number; // mm (48..95)

  // Alignment
  frontCamberDeg: number; // negative = top tilted in (-5.0..-0.5)
  rearCamberDeg: number;
  frontToeDeg: number; // negative = toe-out, positive = toe-in
  rearToeDeg: number;
  casterDeg: number; // degrees (6..16)

  // Pitch/Rake-Sensitive GT3 Aerodynamics
  downforceScale: number; // global scaler (0..2.2)
  frontSplitterLevel: number; // 1..4
  rearWingAngleDeg: number; // 1..8

  // P58 Powertrain, Xtrac 6-speed & 1.5-way LSD
  maxPowerKw: number; // kW (~440 kW / 590 hp BMW M4 GT3)
  engineMap: number; // 1..4 (1 = Full Quali, 2 = Race, 3 = Endurance, 4 = Wet/Smooth)
  finalDrive: number; // bevel gear ratio (~3.45)
  lsdPreloadNm: number; // Nm (20..250)
  lsdPowerLock: number; // 0.1..0.9
  lsdCoastLock: number; // 0.1..0.9
  autoShift: boolean;

  // Brakes & Electronic Driver Aids
  maxBrakeForce: number; // N peak caliper clamping force (~26,000)
  brakeBiasFront: number; // 0.48..0.72 (0.585 = 58.5% front)
  absEnabled: boolean;
  absLevel: number; // 0..10
  tcEnabled: boolean;
  tcLevel: number; // 0..10
  steerAssist: number; // 0..1 speed-adaptive steering smoothing for keyboard input
  steeringSmoothing: number; // 0..1 input turn-in / return damping
  throttleSmoothing: number; // 0..1 accelerator pedal ramp smoothing
  brakeSmoothing: number; // 0..1 brake pedal ramp smoothing
}

export interface WheelTelemetry {
  id: CornerId;
  inContact: boolean;
  worldPos: [number, number, number];
  fz: number; // N vertical load
  fx: number; // N longitudinal force in wheel plane
  fy: number; // N lateral force in wheel plane
  mz: number; // Nm self-aligning torque
  muEffective: number; // effective peak mu(Fz, thermal, pressure, wear, surface)
  slipRatio: number; // kappa (dimensionless)
  slipAngleDeg: number; // alpha (degrees)
  slipSpeedMs: number; // combined contact patch sliding velocity (m/s)
  slipLongMs: number; // longitudinal contact patch sliding velocity vsx (m/s)
  slipLatMs: number; // lateral contact patch sliding velocity vsy (m/s)
  camberDeg: number; // live dynamic camber (degrees)
  suspensionCompressionMm: number; // mm
  verticalDeflectionMm: number; // mm tire sidewall compression
  lateralFlexMm: number; // mm tire sidewall lateral deflection
  loadedRadiusM: number; // m live contact radius
  tempIMO: [number, number, number]; // [Inner, Middle, Outer] surface flash °C
  tempCarcassC: number; // bulk tread/carcass °C
  tempCoreC: number; // internal core air °C
  psiHot: number; // live ideal-gas-law PSI
  wear: number; // 0 (new) .. 1 (worn)
  graining: number; // 0..1 temporary surface graining
  brakeTempC: number; // rotor °C
  omegaRadS: number; // wheel angular velocity (rad/s)
  surface: SurfaceType;
  rutDepthM: number; // live sinkage / rut trough depth under wheel (m)
  wetness: number; // local standing water / puddle wetness [0..1]
  mudClog: number; // residual mud packed onto tire tread [0..1]
}

export interface WheelRenderState {
  hubLocalPos: Vec3; // wheel hub position in vehicle local coords
  steerAngleRad: number; // steering + toe around local Y
  camberRad: number; // dynamic camber around local Z
  spinAngleRad: number; // rolling spin around local X
  verticalDeflectionNorm: number; // normalized [0..1] for TSL contact-patch shader
  lateralFlexNorm: number; // signed normalized [-1..1] for TSL sidewall shear shader
  loadedRadiusM: number;
  freeRadiusM: number;
}

export interface VehicleTelemetry {
  speedKmh: number;
  speedMs: number;
  rpm: number;
  maxRpm: number;
  gear: -1 | 0 | 1 | 2 | 3 | 4 | 5 | 6;
  throttle: number;
  brake: number;
  steering: number; // normalized [-1..1]
  boostBar: number; // modeled twin-turbo boost pressure (0..2.3 bar)
  shiftCutActive: boolean; // ignition-cut upshift event
  downshiftBlipActive: boolean; // auto-blip downshift bark
  backfireIntensity: number; // overrun exhaust pop/crackle trigger [0..1]
  landingImpactG: number; // vertical touchdown impact intensity for chassis thump & dust burst
  surface: SurfaceType;
  absActive: boolean;
  tcActive: boolean;
  absLevel: number;
  tcLevel: number;
  engineMap: number;
  brakeBiasFront: number;
  lateralG: number;
  longitudinalG: number;
  aeroDownforceN: number;
  aeroBalanceFrontPct: number;
  frontRideHeightMm: number;
  rearRideHeightMm: number;
  selfAligningTorqueNm: number;
  substepsPerSec: number;
  damageLevel: number;
  cameraMode: VehicleCameraMode;
  wheelCamCorner?: CornerId;
  wheels: [WheelTelemetry, WheelTelemetry, WheelTelemetry, WheelTelemetry];
}

export interface CrashNodeDeformState {
  id: string;
  restLocal: Vec3;
  deformLocal: Vec3; // plastic + elastic displacement in vehicle-local space
  crushRatio: number; // 0..1
  poleBiasLocal?: Vec3; // car-local pole-vector offset driven by 3D impact direction
  axialCompress?: number; // axial accordion rail shortening ratio [0.84..1.0]
}

export interface VehicleStepOutput {
  position: Vec3; // World position of the wheel-base ground center (same origin as dinamika_car_2.glb)
  orientation: { x: number; y: number; z: number; w: number };
  wheels: [WheelRenderState, WheelRenderState, WheelRenderState, WheelRenderState];
  steerAngleRad: number;
  brakeLightActive: boolean;
  reverseLightActive: boolean;
  impact: ImpactEvent | null;
  crashNodes: CrashNodeDeformState[];
  telemetry: VehicleTelemetry;
}

export interface BoundaryCollisionResult {
  collided: boolean;
  pushWorldX: number;
  pushWorldZ: number;
  normalWorldX: number;
  normalWorldZ: number;
}

export type BoundaryQueryFn = (worldX: number, worldZ: number) => BoundaryCollisionResult | null;

export interface ObstacleContact {
  penetration: number; // > 0 meters inside obstacle
  normalWorld: Vec3; // outward unit normal pointing out of obstacle toward car
}

export type ObstacleQueryFn = (worldPoint: Vec3) => ObstacleContact | null;
