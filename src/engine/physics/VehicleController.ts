import {
  DEG2RAD,
  GRAVITY,
  Quat,
  RAD2DEG,
  Vec3,
  clamp,
} from './PhysicsMath.ts';
import { BMW_M4_GT3_SPEC, DEFAULT_BMW_M4_GT3_PARAMS } from './BMWM4GT3Preset.ts';
import { RigidBody } from './RigidBody.ts';
import { SuspensionSystem } from './Suspension.ts';
import { TireModel } from './TireModel.ts';
import { TireThermo } from './TireThermo.ts';
import { AeroSystem } from './Aero.ts';
import { DrivetrainSystem } from './Drivetrain.ts';
import { SoftBodyCrashSystem } from './SoftBodyCrash.ts';
import type {
  BoundaryQueryFn,
  CornerId,
  CornerIndex,
  GroundQueryFn,
  GroundSample,
  ImpactEvent,
  ObstacleQueryFn,
  SurfaceType,
  VehicleInput,
  VehiclePhysicsParams,
  VehicleStepOutput,
  WheelRenderState,
  WheelTelemetry,
} from './PhysicsTypes.ts';

export const PHYSICS_HZ = 360;
export const PHYSICS_FIXED_DT = 1 / PHYSICS_HZ;

const CORNER_IDS: readonly CornerId[] = ['FL', 'FR', 'RL', 'RR'];

const DEFAULT_FLAT_GROUND: GroundQueryFn = () => ({
  height: 0,
  normal: new Vec3(0, 1, 0),
  surface: 'asphalt',
  gripScale: 1.0,
});

/**
 * Deterministic 360 Hz Sim-Racing GT3 Vehicle Controller (BMW M4 GT3 baseline).
 * Orchestrates:
 *  - Full 6-DOF RigidBody (mass, 3×3 inertia tensor, gyroscopic torque)
 *  - 4-Corner Double-Wishbone Suspension + ARBs + 4-way dampers + vertical tire compliance
 *  - MF-Tyre Pacejka TireModel with nonlinear load sensitivity, Fz_min/max windows,
 *    combined-slip friction ellipse, transient relaxation length & self-aligning torque Mz
 *  - 3-Depth / 3-Zone IMO TireThermo + Ideal Gas Law hot PSI + wear/graining + brake heat
 *  - Pitch/Rake-sensitive GT3 AeroSystem
 *  - P58 Engine + Xtrac 6-speed + 1.5-way LSD + ABS/TC DrivetrainSystem
 *  - Fixed-rate 360 Hz accumulator with render pose interpolation
 */
export class VehicleController {
  params: VehiclePhysicsParams;

  readonly body: RigidBody;
  readonly suspension = new SuspensionSystem();
  readonly tires: [TireModel, TireModel, TireModel, TireModel];
  readonly thermos: [TireThermo, TireThermo, TireThermo, TireThermo];
  readonly aero = new AeroSystem();
  readonly drivetrain = new DrivetrainSystem();
  readonly softBody = new SoftBodyCrashSystem();

  private groundQuery: GroundQueryFn;
  private boundaryQuery: BoundaryQueryFn | null = null;
  private obstacleQuery: ObstacleQueryFn | null = null;

  private steerRoadAngleRad = 0;
  private lastTotalMz = 0;
  private prevSlipRatios: [number, number, number, number] = [0, 0, 0, 0];
  private prevBrakeFades: [number, number, number, number] = [1, 1, 1, 1];
  private prevVertStiffScales: [number, number, number, number] = [1, 1, 1, 1];
  private prevCarcassStiffScales: [number, number, number, number] = [1, 1, 1, 1];
  private prevThermalMults: [number, number, number, number] = [1, 1, 1, 1];
  private prevPressureMults: [number, number, number, number] = [1, 1, 1, 1];
  private prevWearMults: [number, number, number, number] = [1, 1, 1, 1];

  private accumulator = 0;
  private lastSubstepsPerSec = PHYSICS_HZ;
  private substepCounter = 0;
  private substepTimer = 0;
  private impactCooldown = 0;
  private damageLevel = 0;
  private lastLongG = 0;
  private lastLatG = 0;

  // Interpolation states
  private readonly prevOriginPos = new Vec3();
  private readonly currOriginPos = new Vec3();
  private readonly prevQuat = new Quat();
  private readonly currQuat = new Quat();

  // Spawn configuration (full 3D world position & full orientation quaternion from Editor)
  private readonly spawnGroundPos = new Vec3(0, 0, 0);
  private readonly spawnQuat = new Quat().setFromEulerYXZ(0, Math.PI, 0);

  private latestOutput: VehicleStepOutput;

  // Reusable scratch objects
  private readonly sVel = new Vec3();
  private readonly sWheelFwd = new Vec3();
  private readonly sWheelLeft = new Vec3();
  private readonly sForceWorld = new Vec3();
  private readonly sLocalPt = new Vec3();
  private readonly sGravity = new Vec3();
  private readonly sQuat = new Quat();

  constructor(
    params: Partial<VehiclePhysicsParams> = {},
    groundQuery: GroundQueryFn = DEFAULT_FLAT_GROUND,
    boundaryQuery: BoundaryQueryFn | null = null,
  ) {
    this.params = { ...DEFAULT_BMW_M4_GT3_PARAMS, ...params };
    this.groundQuery = groundQuery;
    this.boundaryQuery = boundaryQuery;

    const sprungMass = Math.max(
      400,
      this.params.mass - 4 * BMW_M4_GT3_SPEC.unsprungMassPerCornerKg,
    );
    this.body = new RigidBody(
      sprungMass,
      BMW_M4_GT3_SPEC.inertiaPitch,
      BMW_M4_GT3_SPEC.inertiaYaw,
      BMW_M4_GT3_SPEC.inertiaRoll,
    );

    this.tires = [new TireModel(), new TireModel(), new TireModel(), new TireModel()];
    this.thermos = [
      new TireThermo(this.params.coldPressureFrontPsi, this.params.ambientTempC, this.params.tireWarmers),
      new TireThermo(this.params.coldPressureFrontPsi, this.params.ambientTempC, this.params.tireWarmers),
      new TireThermo(this.params.coldPressureRearPsi, this.params.ambientTempC, this.params.tireWarmers),
      new TireThermo(this.params.coldPressureRearPsi, this.params.ambientTempC, this.params.tireWarmers),
    ];

    this.latestOutput = this.createEmptyOutput();
    this.reset(this.spawnGroundPos, this.spawnQuat);
  }

  setGroundQuery(fn: GroundQueryFn): void {
    this.groundQuery = fn;
  }

  setBoundaryQuery(fn: BoundaryQueryFn | null): void {
    this.boundaryQuery = fn;
  }

  setObstacleQuery(fn: ObstacleQueryFn | null): void {
    this.obstacleQuery = fn;
  }

  updateParams(patch: Partial<VehiclePhysicsParams>): void {
    this.params = { ...this.params, ...patch };
    const sprungMass = Math.max(
      400,
      this.params.mass - 4 * BMW_M4_GT3_SPEC.unsprungMassPerCornerKg,
    );
    const scale = this.params.mass / 1300;
    this.body.setMassAndInertia(
      sprungMass,
      BMW_M4_GT3_SPEC.inertiaPitch * scale,
      BMW_M4_GT3_SPEC.inertiaYaw * scale,
      BMW_M4_GT3_SPEC.inertiaRoll * scale,
    );
  }

  setSpawn(groundPos: Vec3, yawOrQuat: number | Quat): void {
    this.spawnGroundPos.copy(groundPos);
    if (typeof yawOrQuat === 'number') {
      this.spawnQuat.setFromEulerYXZ(0, yawOrQuat, 0);
    } else {
      this.spawnQuat.copy(yawOrQuat).normalize();
    }
  }

  reset(groundPos = this.spawnGroundPos, yawOrQuat: number | Quat = this.spawnQuat): void {
    const sprungMass = Math.max(
      400,
      this.params.mass - 4 * BMW_M4_GT3_SPEC.unsprungMassPerCornerKg,
    );
    const scale = this.params.mass / 1300;
    this.body.setMassAndInertia(
      sprungMass,
      BMW_M4_GT3_SPEC.inertiaPitch * scale,
      BMW_M4_GT3_SPEC.inertiaYaw * scale,
      BMW_M4_GT3_SPEC.inertiaRoll * scale,
    );

    const gSample = this.groundQuery(groundPos.x, groundPos.z);
    // Preserve editor's full Y elevation (clamped >= ground height) & full 3D orientation (pitch/yaw/roll)
    const spawnY = Math.max(groundPos.y, gSample.height);
    const comPos = new Vec3(groundPos.x, spawnY + this.params.cgHeight, groundPos.z);
    const q =
      typeof yawOrQuat === 'number'
        ? new Quat().setFromEulerYXZ(0, yawOrQuat, 0)
        : new Quat(yawOrQuat.x, yawOrQuat.y, yawOrQuat.z, yawOrQuat.w).normalize();

    this.body.reset(comPos, q);
    this.suspension.reset(this.params);
    this.softBody.reset();
    for (let i = 0; i < 4; i++) {
      this.tires[i].reset();
      const coldPsi = i < 2 ? this.params.coldPressureFrontPsi : this.params.coldPressureRearPsi;
      this.thermos[i].reset(coldPsi, this.params.ambientTempC, this.params.tireWarmers);
      this.prevSlipRatios[i] = 0;
      this.prevBrakeFades[i] = 1;
      const ratio = clamp(this.thermos[i].psiHot / 27.0, 0.65, 1.45);
      this.prevVertStiffScales[i] = Math.pow(ratio, 0.85);
      this.prevCarcassStiffScales[i] = Math.pow(ratio, 0.75);
      this.prevThermalMults[i] = this.params.tireWarmers ? 1.0 : 0.82;
      this.prevPressureMults[i] = 1.0;
      this.prevWearMults[i] = 1.0;
    }

    this.drivetrain.reset();
    this.steerRoadAngleRad = 0;
    this.lastTotalMz = 0;
    this.accumulator = 0;
    this.impactCooldown = 0;
    this.damageLevel = 0;
    this.lastLongG = 0;
    this.lastLatG = 0;

    this.syncOriginFromCoM(this.currOriginPos);
    this.prevOriginPos.copy(this.currOriginPos);
    this.currQuat.copy(this.body.orientation);
    this.prevQuat.copy(this.currQuat);

    this.latestOutput = this.stepSubstep(PHYSICS_FIXED_DT, {
      throttle: 0,
      brake: 0,
      steer: 0,
      handbrake: 0,
    });
  }

  /**
   * Computes the world position corresponding to dinamika_car_2.glb's origin
   * (wheelbase midpoint on the ground directly beneath the sprung CoM).
   */
  private syncOriginFromCoM(out: Vec3): void {
    // Shift from CoM Y down by cgHeight along body up vector
    out.copy(this.body.position).addScaled(this.body.basisUp, -this.params.cgHeight);
  }

  /**
   * Advances physics with an internal fixed 360 Hz accumulator and returns interpolated render output.
   */
  stepFrame(frameDt: number, input: VehicleInput): VehicleStepOutput {
    const clampedDt = clamp(frameDt, 0, 0.05);
    this.accumulator += clampedDt;

    let anyImpact: ImpactEvent | null = null;
    while (this.accumulator >= PHYSICS_FIXED_DT) {
      this.prevOriginPos.copy(this.currOriginPos);
      this.prevQuat.copy(this.currQuat);

      const out = this.stepSubstep(PHYSICS_FIXED_DT, input);
      if (out.impact && !anyImpact) anyImpact = out.impact;
      this.latestOutput = out;

      this.syncOriginFromCoM(this.currOriginPos);
      this.currQuat.copy(this.body.orientation);

      this.accumulator -= PHYSICS_FIXED_DT;
      this.substepCounter++;
    }

    this.substepTimer += clampedDt;
    if (this.substepTimer >= 0.25) {
      this.lastSubstepsPerSec = Math.round(this.substepCounter / this.substepTimer);
      this.substepCounter = 0;
      this.substepTimer = 0;
    }

    const alpha = clamp(this.accumulator / PHYSICS_FIXED_DT, 0, 1);
    const interpPos = this.prevOriginPos.clone().lerp(this.currOriginPos, alpha);
    const interpQuat = this.prevQuat.slerp(this.currQuat, alpha, this.sQuat);

    return {
      ...this.latestOutput,
      position: interpPos,
      orientation: { x: interpQuat.x, y: interpQuat.y, z: interpQuat.z, w: interpQuat.w },
      impact: anyImpact,
      telemetry: {
        ...this.latestOutput.telemetry,
        substepsPerSec: this.lastSubstepsPerSec,
      },
    };
  }

  /**
   * Executes one deterministic fixed physics substep (e.g. dt = 1/360 s).
   * Directly callable from headless automated tests.
   */
  stepSubstep(dt: number, input: VehicleInput): VehicleStepOutput {
    if (this.impactCooldown > 0) this.impactCooldown -= dt;

    const vForward = this.body.linearVelocity.dot(this.body.basisForward);
    const vLeft = this.body.linearVelocity.dot(this.body.basisRight);
    const speedAbs = Math.hypot(vForward, vLeft);

    // Steering angle (raw BMW M4 GT3 rack ±20° = ±0.35 rad, or optional speed-sensitive keyboard envelope)
    const MAX_STEER_RAD = 0.35;
    if (input.rawSteerRad !== undefined) {
      this.steerRoadAngleRad = clamp(input.rawSteerRad, -MAX_STEER_RAD, MAX_STEER_RAD);
    } else {
      const assist = clamp(this.params.steerAssist, 0, 1);
      const maxSteer =
        assist > 0
          ? MAX_STEER_RAD * (0.24 + 0.76 * (1 / (1 + speedAbs * (0.018 + assist * 0.065))))
          : MAX_STEER_RAD;
      const targetSteer = clamp(input.steer, -1, 1) * maxSteer;
      const satReturnBoost = Math.abs(this.lastTotalMz) * 0.004;
      const rate =
        Math.abs(targetSteer) > Math.abs(this.steerRoadAngleRad)
          ? 4.6
          : 7.2 + satReturnBoost;
      this.steerRoadAngleRad += (targetSteer - this.steerRoadAngleRad) * Math.min(1, rate * dt);
    }

    // 1. Query ground height, surface normal & grip under all 4 corners
    const { frontZ, rearZ, frontHalfTrack, rearHalfTrack } = this.suspension.getAxleOffsets(this.params);
    const cornerXZ: ReadonlyArray<[number, number]> = [
      [frontHalfTrack, frontZ],
      [-frontHalfTrack, frontZ],
      [rearHalfTrack, rearZ],
      [-rearHalfTrack, rearZ],
    ];
    const groundSamples: GroundSample[] = [];
    for (let i = 0; i < 4; i++) {
      this.sLocalPt.set(cornerXZ[i][0], 0, cornerXZ[i][1]);
      const wp = this.body.localToWorldPoint(this.sLocalPt);
      groundSamples.push(this.groundQuery(wp.x, wp.z));
    }

    // 2. Solve Double-Wishbone Suspension, ARBs, 4-Way Dampers & Compliant Vertical Tire Sidewall
    this.suspension.solve(
      dt,
      this.body,
      this.params,
      this.steerRoadAngleRad,
      this.prevVertStiffScales,
      groundSamples as [GroundSample, GroundSample, GroundSample, GroundSample],
    );

    // 3. Apply Gravity (total mass including unsprung weight for accurate static equilibrium)
    const totalW = this.params.mass * GRAVITY;
    this.sGravity.set(0, -totalW, 0);
    // Gravity acts strictly at total CoM (which matches body.position!)
    this.body.addForceWorld(this.sGravity);

    // Apply suspension forces (spring + damper + ARB + unsprung mass offset already balanced)
    const mU = BMW_M4_GT3_SPEC.unsprungMassPerCornerKg;
    for (let i = 0; i < 4; i++) {
      const c = this.suspension.corners[i];
      // Add unsprung vertical reaction upward so total steady-state sum(Fz) === totalMass * g
      this.sForceWorld.copy(c.chassisForceWorld);
      this.sForceWorld.y += mU * GRAVITY * Math.max(0, c.groundSample.normal.y);
      this.body.addForceAtWorldPoint(this.sForceWorld, c.contactPointWorld);
    }

    // 4. Pitch / Rake-Sensitive GT3 Aerodynamics
    const frontRhM = (this.suspension.corners[0].rideHeightM + this.suspension.corners[1].rideHeightM) * 0.5;
    const rearRhM = (this.suspension.corners[2].rideHeightM + this.suspension.corners[3].rideHeightM) * 0.5;
    const aeroOut = this.aero.solve(this.body, this.params, frontRhM, rearRhM, frontZ, rearZ);

    this.body.addForceAtWorldPoint(
      this.sForceWorld.copy(this.body.basisUp).scale(-aeroOut.frontDownforceN),
      aeroOut.frontForcePosWorld,
    );
    this.body.addForceAtWorldPoint(
      this.sForceWorld.copy(this.body.basisUp).scale(-aeroOut.rearDownforceN),
      aeroOut.rearForcePosWorld,
    );
    this.body.addForceWorld(
      this.sForceWorld.copy(this.body.basisForward).scale(-aeroOut.dragN),
    );

    // 5. Drivetrain: BMW P58 Engine, Xtrac 6-Speed, 1.5-Way LSD, Brakes, ABS/TC
    const driveOut = this.drivetrain.computeTorques(
      dt,
      input,
      this.params,
      vForward,
      this.prevSlipRatios,
      this.prevBrakeFades,
    );

    // 6. Per-Wheel Compliant MF-Tyre Pacejka + Multi-Layer Thermodynamics
    const tireFx: [number, number, number, number] = [0, 0, 0, 0];
    const tireFy: [number, number, number, number] = [0, 0, 0, 0];
    const wheelLoadedRadii: [number, number, number, number] = [0, 0, 0, 0];
    const wheelSpeedsForward: [number, number, number, number] = [0, 0, 0, 0];
    const wheelTelems: WheelTelemetry[] = [];
    const wheelRenders: WheelRenderState[] = [];

    let worstSurface: SurfaceType = 'asphalt';
    const surfPriority: Record<SurfaceType, number> = { asphalt: 0, curb: 1, gravel: 2, grass: 3 };
    let totalMz = 0;
    let sumTotalFxBody = 0;
    let sumTotalFyBody = 0;

    // Wheel-plane steering yaw vectors (+X left, +Z forward)
    for (let i = 0; i < 4; i++) {
      const idx = i as CornerIndex;
      const c = this.suspension.corners[idx];
      const sideSign = i % 2 === 0 ? 1 : -1;
      const isFront = i < 2;
      const freeR = isFront ? BMW_M4_GT3_SPEC.frontFreeRadius : BMW_M4_GT3_SPEC.rearFreeRadius;

      wheelLoadedRadii[idx] = c.loadedRadiusM;

      // Wheel forward/left vectors in world space (rotated by steering + toe around chassis up)
      const cosS = Math.cos(c.steerTotalRad);
      const sinS = Math.sin(c.steerTotalRad);
      this.sWheelFwd.set(
        this.body.basisForward.x * cosS + this.body.basisRight.x * sinS,
        this.body.basisForward.y * cosS + this.body.basisRight.y * sinS,
        this.body.basisForward.z * cosS + this.body.basisRight.z * sinS,
      ).normalize();
      this.sWheelLeft.crossVectors(c.groundSample.normal, this.sWheelFwd).normalize();

      // Contact patch velocity projected onto wheel plane
      this.body.getPointVelocity(c.contactPointWorld, this.sVel);
      const vxWheel = this.sVel.dot(this.sWheelFwd);
      const vyWheel = this.sVel.dot(this.sWheelLeft);
      wheelSpeedsForward[idx] = vxWheel;

      // Track surface grip & rolling drag
      const surf = c.groundSample.surface;
      if (surfPriority[surf] > surfPriority[worstSurface]) worstSurface = surf;
      const rollingResist = surf === 'gravel' ? 0.34 : surf === 'grass' ? 0.18 : 0.015;

      // Solve compliant MF-Tyre forces
      const tireOut = this.tires[idx].solve({
        dt,
        fz: c.fz,
        vxWheel,
        vyWheel,
        wheelOmega: this.drivetrain.wheelOmegas[idx],
        loadedRadius: c.loadedRadiusM,
        camberRad: c.camberRad,
        casterRad: this.params.casterDeg * DEG2RAD,
        sideSign,
        surfaceGrip: c.groundSample.gripScale,
        baseMu: this.params.tireBaseMu,
        gripMultiplier: this.params.gripMultiplier,
        loadSensitivity: this.params.loadSensitivity,
        relaxationLengthM: this.params.relaxationLengthM,
        muThermal: this.prevThermalMults[idx],
        muPressure: this.prevPressureMults[idx],
        muWear: this.prevWearMults[idx],
        carcassStiffnessScale: this.prevCarcassStiffScales[idx],
      });

      // Rolling resistance opposes forward wheel motion
      const rollFx = -Math.sign(vxWheel) * Math.min(Math.abs(vxWheel) * 140, c.fz * rollingResist);
      const fxApplied = tireOut.fx + rollFx;
      const fyApplied = tireOut.fy;

      tireFx[idx] = tireOut.fx;
      tireFy[idx] = fyApplied;
      this.prevSlipRatios[idx] = tireOut.kappaRaw;
      totalMz += isFront ? tireOut.mz : 0;

      // Apply forces at tire contact patch (gives natural pitch dive, squat, roll, yaw!)
      this.sForceWorld
        .copy(this.sWheelFwd)
        .scale(fxApplied)
        .addScaled(this.sWheelLeft, fyApplied);
      this.body.addForceAtWorldPoint(this.sForceWorld, c.contactPointWorld);

      // Track body-frame accelerations for G-meter
      sumTotalFxBody += this.sForceWorld.dot(this.body.basisForward);
      sumTotalFyBody += this.sForceWorld.dot(this.body.basisRight);

      // Step multi-layer Tire & Brake Thermodynamics
      const coldPsi = isFront ? this.params.coldPressureFrontPsi : this.params.coldPressureRearPsi;
      const thermoOut = this.thermos[idx].step(dt, {
        fz: c.fz,
        fx: tireOut.fx,
        fy: tireOut.fy,
        vsx: tireOut.vsx,
        vsy: tireOut.vsy,
        wheelSpeedMs: Math.abs(vxWheel),
        verticalDeflectionM: c.tireDeflectionM,
        lateralFlexM: tireOut.lateralFlexM,
        camberRad: c.camberRad,
        sideSign,
        brakePowerWatts: driveOut.brakePowerWatts[idx],
        ambientTempC: this.params.ambientTempC,
        trackTempC: this.params.trackTempC,
        coldPressurePsi: coldPsi,
      });

      this.prevVertStiffScales[idx] = thermoOut.verticalStiffnessScale;
      this.prevCarcassStiffScales[idx] = thermoOut.carcassStiffnessScale;
      this.prevThermalMults[idx] = thermoOut.muThermal;
      this.prevPressureMults[idx] = thermoOut.muPressure;
      this.prevWearMults[idx] = thermoOut.muWear;
      this.prevBrakeFades[idx] = thermoOut.brakeFadeFactor;

      wheelTelems.push({
        id: CORNER_IDS[idx],
        fz: Math.round(c.fz),
        fx: Math.round(tireOut.fx),
        fy: Math.round(tireOut.fy),
        mz: Number(tireOut.mz.toFixed(1)),
        muEffective: Number(tireOut.muEffective.toFixed(3)),
        slipRatio: Number(tireOut.kappaEff.toFixed(3)),
        slipAngleDeg: Number((tireOut.alphaEff * RAD2DEG).toFixed(2)),
        camberDeg: Number((c.camberRad * RAD2DEG).toFixed(2)),
        suspensionCompressionMm: Number((c.compressionM * 1000).toFixed(1)),
        verticalDeflectionMm: Number((c.tireDeflectionM * 1000).toFixed(1)),
        lateralFlexMm: Number((tireOut.lateralFlexM * 1000).toFixed(1)),
        loadedRadiusM: Number(c.loadedRadiusM.toFixed(4)),
        tempIMO: [
          Number(thermoOut.tempIMO[0].toFixed(1)),
          Number(thermoOut.tempIMO[1].toFixed(1)),
          Number(thermoOut.tempIMO[2].toFixed(1)),
        ],
        tempCarcassC: Number(thermoOut.tempCarcassC.toFixed(1)),
        tempCoreC: Number(thermoOut.tempCoreC.toFixed(1)),
        psiHot: Number(thermoOut.psiHot.toFixed(2)),
        wear: Number(thermoOut.wear.toFixed(4)),
        graining: Number(thermoOut.graining.toFixed(3)),
        brakeTempC: Math.round(thermoOut.brakeTempC),
        omegaRadS: Number(this.drivetrain.wheelOmegas[idx].toFixed(1)),
        surface: surf,
      });

      wheelRenders.push({
        hubLocalPos: new Vec3(c.hubLocalPos.x, c.hubLocalPos.y + this.params.cgHeight, c.hubLocalPos.z),
        steerAngleRad: c.steerTotalRad,
        // Right-handed +Z forward / +X left: negative camber (top leaning INWARD) requires -camberRad * sideSign
        camberRad: -c.camberRad * sideSign,
        spinAngleRad: this.drivetrain.wheelSpinAngles[idx],
        verticalDeflectionNorm: clamp(c.tireDeflectionM / 0.045, 0, 1),
        lateralFlexNorm: clamp(tireOut.lateralFlexM / 0.036, -1, 1),
        loadedRadiusM: c.loadedRadiusM,
        freeRadiusM: freeR,
      });
    }

    this.lastTotalMz = totalMz;

    // 7. Integrate 4 wheel rotational velocities
    this.drivetrain.integrateWheels(
      dt,
      driveOut.driveTorqueWheels,
      driveOut.brakeTorqueWheels,
      tireFx,
      wheelLoadedRadii,
      wheelSpeedsForward,
    );

    // 8. Low-speed / parked stiction hold (only on near-flat ground so hill rollbacks stay smooth)
    const centerGroundPre = this.groundQuery(this.body.position.x, this.body.position.z);
    const isParkedHolding =
      centerGroundPre.normal.y > 0.96 &&
      input.throttle < 0.03 &&
      speedAbs < 0.08 &&
      Math.abs(this.body.angularVelocity.y) < 0.04;

    if (isParkedHolding) {
      const damping = Math.exp(-38 * dt);
      this.body.linearVelocity.x *= damping;
      this.body.linearVelocity.z *= damping;
      this.body.angularVelocity.y *= damping;
      if (speedAbs < 0.015) {
        this.body.linearVelocity.x = 0;
        this.body.linearVelocity.z = 0;
        this.body.angularVelocity.y = 0;
        for (let i = 0; i < 4; i++) {
          this.drivetrain.wheelOmegas[i] = 0;
          this.tires[i].reset();
        }
      }
    }

    // 8.5 Hybrid Soft-Body Crash Hull (10-node deformable cage colliding against walls & editor obstacles)
    // Collision queries use each node's LIVE DEFORMED local position so the collision shape flows with metal yield.
    const softRes = this.softBody.solve(
      dt,
      this.body,
      this.params.damageEnabled,
      this.boundaryQuery,
      this.obstacleQuery,
    );
    this.damageLevel = Math.max(this.damageLevel, softRes.damageLevel);

    // 9. Integrate 6-DOF RigidBody (no artificial yaw damping — real tire balance governs rotation)
    this.body.integrate(dt);

    // Hard ground safety floor clamp + rollover damping against extreme hill impacts
    const centerGround = this.groundQuery(this.body.position.x, this.body.position.z);
    const minCoMY = centerGround.height + 0.34;
    if (this.body.position.y < minCoMY) {
      this.body.position.y = minCoMY;
      if (this.body.linearVelocity.y < 0) {
        this.body.linearVelocity.y = Math.max(0, -this.body.linearVelocity.y * 0.12);
      }
      // Chassis belly/roof scraping friction & roll stabilization
      const scrapeDamp = Math.exp(-4.5 * dt);
      this.body.linearVelocity.x *= scrapeDamp;
      this.body.linearVelocity.z *= scrapeDamp;
      this.body.angularVelocity.scale(Math.exp(-8.0 * dt));
    }
    if (this.body.basisUp.y < 0.35) {
      // Gently damp chaotic tumbling if flipped on a steep hill
      this.body.angularVelocity.scale(Math.exp(-4.0 * dt));
    }

    // 10. Boundary guardrail / hill perimeter collisions -> smooth damped arrest + ImpactEvent
    let impact: ImpactEvent | null = null;
    if (this.boundaryQuery) {
      const bc = this.boundaryQuery(this.body.position.x, this.body.position.z);
      if (bc && bc.collided) {
        this.body.position.x += bc.pushWorldX;
        this.body.position.z += bc.pushWorldZ;

        // Keep chassis cleanly above the hill surface after horizontal pushback
        const pushedGround = this.groundQuery(this.body.position.x, this.body.position.z);
        const pushedMinY = pushedGround.height + this.params.cgHeight;
        if (this.body.position.y < pushedMinY) {
          this.body.position.y = pushedMinY;
        }

        const vDotN =
          this.body.linearVelocity.x * bc.normalWorldX +
          this.body.linearVelocity.z * bc.normalWorldZ;

        if (vDotN < 0) {
          const impactSpeed = -vDotN;
          // Soft damped barrier arrestor backup (restitution 0.10) only if chassis center itself penetrates
          this.body.linearVelocity.x -= 1.1 * vDotN * bc.normalWorldX;
          this.body.linearVelocity.z -= 1.1 * vDotN * bc.normalWorldZ;
          this.body.linearVelocity.x *= 0.65;
          this.body.linearVelocity.z *= 0.65;
          this.body.linearVelocity.y = clamp(this.body.linearVelocity.y * 0.4, -4.0, 1.5);
          this.body.angularVelocity.scale(0.35);

          if (this.params.damageEnabled && impactSpeed > 2.2 && this.impactCooldown <= 0) {
            this.impactCooldown = 0.16;
            const intensity = clamp((impactSpeed - 2.0) / 18.0, 0.08, 1.0);
            this.damageLevel = Math.max(this.damageLevel, clamp(this.damageLevel + intensity * 0.18, 0, 1));

            const localNormal = this.body.worldToLocalDir(
              new Vec3(bc.normalWorldX, 0.12, bc.normalWorldZ),
            ).normalize();
            const localPoint = new Vec3(
              clamp(-localNormal.x * 0.95, -0.95, 0.95),
              0.55,
              clamp(-localNormal.z * 2.1, -2.15, 2.2),
            );
            impact = { localPoint, localNormal, intensity };
          }
        }
      }
    }

    // Smooth G-force telemetry
    const rawLongG = (sumTotalFxBody / Math.max(100, this.params.mass)) / GRAVITY;
    const rawLatG = (sumTotalFyBody / Math.max(100, this.params.mass)) / GRAVITY;
    this.lastLongG += (rawLongG - this.lastLongG) * Math.min(1, 20 * dt);
    this.lastLatG += (rawLatG - this.lastLatG) * Math.min(1, 20 * dt);

    const originPos = new Vec3();
    this.syncOriginFromCoM(originPos);

    return {
      position: originPos,
      orientation: {
        x: this.body.orientation.x,
        y: this.body.orientation.y,
        z: this.body.orientation.z,
        w: this.body.orientation.w,
      },
      wheels: wheelRenders as [WheelRenderState, WheelRenderState, WheelRenderState, WheelRenderState],
      steerAngleRad: this.steerRoadAngleRad,
      brakeLightActive: input.brake > 0.1 || input.handbrake > 0.2,
      reverseLightActive: driveOut.gear === -1,
      impact,
      crashNodes: this.softBody.getNodeStates(),
      telemetry: {
        speedKmh: Math.round(speedAbs * 3.6),
        rpm: Math.round(driveOut.rpm),
        maxRpm: BMW_M4_GT3_SPEC.redlineRpm,
        gear: driveOut.gear,
        throttle: clamp(input.throttle, 0, 1),
        brake: clamp(input.brake, 0, 1),
        steering: clamp(this.steerRoadAngleRad / MAX_STEER_RAD, -1, 1),
        surface: worstSurface,
        absActive: driveOut.absActive,
        tcActive: driveOut.tcActive,
        absLevel: this.params.absLevel,
        tcLevel: this.params.tcLevel,
        engineMap: this.params.engineMap,
        brakeBiasFront: this.params.brakeBiasFront,
        lateralG: Number(this.lastLatG.toFixed(2)),
        longitudinalG: Number(this.lastLongG.toFixed(2)),
        aeroDownforceN: Math.round(aeroOut.totalDownforceN),
        aeroBalanceFrontPct: Number(aeroOut.aeroBalanceFrontPct.toFixed(1)),
        frontRideHeightMm: Number((frontRhM * 1000).toFixed(1)),
        rearRideHeightMm: Number((rearRhM * 1000).toFixed(1)),
        selfAligningTorqueNm: Number(totalMz.toFixed(1)),
        substepsPerSec: this.lastSubstepsPerSec,
        damageLevel: Number(this.damageLevel.toFixed(2)),
        cameraMode: 'chase',
        wheels: wheelTelems as [WheelTelemetry, WheelTelemetry, WheelTelemetry, WheelTelemetry],
      },
    };
  }

  private createEmptyOutput(): VehicleStepOutput {
    const emptyWheel = (id: CornerId): WheelTelemetry => ({
      id,
      fz: 0,
      fx: 0,
      fy: 0,
      mz: 0,
      muEffective: 0,
      slipRatio: 0,
      slipAngleDeg: 0,
      camberDeg: 0,
      suspensionCompressionMm: 0,
      verticalDeflectionMm: 0,
      lateralFlexMm: 0,
      loadedRadiusM: 0.343,
      tempIMO: [24, 24, 24],
      tempCarcassC: 24,
      tempCoreC: 24,
      psiHot: 22.6,
      wear: 0,
      graining: 0,
      brakeTempC: 40,
      omegaRadS: 0,
      surface: 'asphalt',
    });
    const emptyRender = (): WheelRenderState => ({
      hubLocalPos: new Vec3(),
      steerAngleRad: 0,
      camberRad: 0,
      spinAngleRad: 0,
      verticalDeflectionNorm: 0,
      lateralFlexNorm: 0,
      loadedRadiusM: 0.343,
      freeRadiusM: 0.346,
    });
    return {
      position: new Vec3(),
      orientation: { x: 0, y: 0, z: 0, w: 1 },
      wheels: [emptyRender(), emptyRender(), emptyRender(), emptyRender()],
      steerAngleRad: 0,
      brakeLightActive: false,
      reverseLightActive: false,
      impact: null,
      crashNodes: this.softBody.getNodeStates(),
      telemetry: {
        speedKmh: 0,
        rpm: BMW_M4_GT3_SPEC.idleRpm,
        maxRpm: BMW_M4_GT3_SPEC.redlineRpm,
        gear: 1,
        throttle: 0,
        brake: 0,
        steering: 0,
        surface: 'asphalt',
        absActive: false,
        tcActive: false,
        absLevel: this.params.absLevel,
        tcLevel: this.params.tcLevel,
        engineMap: this.params.engineMap,
        brakeBiasFront: this.params.brakeBiasFront,
        lateralG: 0,
        longitudinalG: 0,
        aeroDownforceN: 0,
        aeroBalanceFrontPct: 42,
        frontRideHeightMm: this.params.frontRideHeightMm,
        rearRideHeightMm: this.params.rearRideHeightMm,
        selfAligningTorqueNm: 0,
        substepsPerSec: PHYSICS_HZ,
        damageLevel: 0,
        cameraMode: 'chase',
        wheels: [emptyWheel('FL'), emptyWheel('FR'), emptyWheel('RL'), emptyWheel('RR')],
      },
    };
  }
}
