import { clamp } from './PhysicsMath.ts';
import { BMW_M4_GT3_SPEC, sampleBMWP58TorqueCurve } from './BMWM4GT3Preset.ts';
import type { VehicleInput, VehiclePhysicsParams } from './PhysicsTypes.ts';

export interface DrivetrainOutput {
  driveTorqueWheels: [number, number, number, number]; // Nm applied to FL, FR, RL, RR
  brakeTorqueWheels: [number, number, number, number]; // Nm braking magnitude per wheel (>= 0)
  brakePowerWatts: [number, number, number, number]; // W dissipated in rotors
  rpm: number;
  gear: -1 | 0 | 1 | 2 | 3 | 4 | 5 | 6;
  absActive: boolean;
  tcActive: boolean;
  absPerWheel: [boolean, boolean, boolean, boolean];
  tcFactor: number;
  boostBar: number;
  shiftCutActive: boolean;
  downshiftBlipActive: boolean;
  backfireIntensity: number;
}

const ENGINE_MAP_SCALE: Record<number, number> = {
  1: 1.0, // Qualifying / Full Power
  2: 0.96, // Race
  3: 0.88, // Endurance / Fuel Save
  4: 0.78, // Wet / Progressive
};

/**
 * BMW P58 Twin-Turbo I6 + Xtrac 6-Speed Sequential Transaxle + 1.5-Way Salisbury LSD
 * + Thermal Brake Bias + ABS/TC Electronics.
 */
export class DrivetrainSystem {
  gear: -1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 = 1;
  rpm = BMW_M4_GT3_SPEC.idleRpm;
  wheelOmegas: [number, number, number, number] = [0, 0, 0, 0]; // FL, FR, RL, RR (rad/s)
  wheelSpinAngles: [number, number, number, number] = [0, 0, 0, 0];

  private shiftCutTimer = 0;
  private blipTimer = 0;
  private reverseHoldTimer = 0;
  private prevShiftUp = false;
  private prevShiftDown = false;
  private boostBar = 0;
  private prevThrottle = 0;
  private backfireTimer = 0;
  private backfirePeak = 0;
  private backfirePhase = 0;

  reset(): void {
    this.gear = 1;
    this.rpm = BMW_M4_GT3_SPEC.idleRpm;
    this.wheelOmegas = [0, 0, 0, 0];
    this.wheelSpinAngles = [0, 0, 0, 0];
    this.shiftCutTimer = 0;
    this.blipTimer = 0;
    this.reverseHoldTimer = 0;
    this.prevShiftUp = false;
    this.prevShiftDown = false;
    this.boostBar = 0;
    this.prevThrottle = 0;
    this.backfireTimer = 0;
    this.backfirePeak = 0;
    this.backfirePhase = 0;
  }

  /**
   * Computes engine/LSD drive torques and ABS-modulated brake torques before tire evaluation.
   */
  computeTorques(
    dt: number,
    input: VehicleInput,
    params: VehiclePhysicsParams,
    vehicleForwardSpeedMs: number,
    prevSlipRatios: readonly [number, number, number, number],
    brakeFadeFactors: readonly [number, number, number, number],
  ): DrivetrainOutput {
    let throttle = clamp(input.throttle, 0, 1);
    let brake = clamp(input.brake, 0, 1);
    const handbrake = clamp(input.handbrake, 0, 1);

    // Auto-reverse engagement near standstill & clean 1st <-> Reverse handoff
    if (this.gear === -1) {
      if (input.throttle > 0.12 && vehicleForwardSpeedMs > -0.35) {
        this.gear = 1;
        this.reverseHoldTimer = 0;
      } else {
        throttle = clamp(input.brake, 0, 1);
        brake = clamp(input.throttle, 0, 1);
      }
    } else if (
      input.brake > 0.25 &&
      input.throttle < 0.05 &&
      vehicleForwardSpeedMs < 0.45 &&
      vehicleForwardSpeedMs > -1.5
    ) {
      this.reverseHoldTimer += dt;
      if (this.reverseHoldTimer > 0.18) {
        this.gear = -1;
        this.reverseHoldTimer = 0;
        throttle = clamp(input.brake, 0, 1);
        brake = 0;
      }
    } else {
      this.reverseHoldTimer = 0;
    }

    // Manual shift pulses (also allow 1 -> R at low speed)
    const shiftUpEdge = Boolean(input.shiftUp && !this.prevShiftUp);
    const shiftDownEdge = Boolean(input.shiftDown && !this.prevShiftDown);
    this.prevShiftUp = Boolean(input.shiftUp);
    this.prevShiftDown = Boolean(input.shiftDown);

    let upshiftTriggered = false;
    let downshiftTriggered = false;

    if (shiftUpEdge && this.gear < 6 && this.shiftCutTimer <= 0) {
      this.gear = (this.gear === -1 ? 1 : this.gear + 1) as -1 | 0 | 1 | 2 | 3 | 4 | 5 | 6;
      this.shiftCutTimer = BMW_M4_GT3_SPEC.shiftCutTimeSec;
      upshiftTriggered = true;
    } else if (shiftDownEdge && this.gear > 1) {
      this.gear = (this.gear - 1) as 1 | 2 | 3 | 4 | 5 | 6;
      this.blipTimer = 0.08;
      downshiftTriggered = true;
    } else if (shiftDownEdge && this.gear === 1 && vehicleForwardSpeedMs < 1.0) {
      this.gear = -1;
      this.reverseHoldTimer = 0;
    }

    const gearRatio =
      this.gear === -1
        ? BMW_M4_GT3_SPEC.reverseRatio
        : BMW_M4_GT3_SPEC.gearRatios[this.gear] ?? 0;
    const totalRatio = Math.abs(gearRatio) * params.finalDrive;

    // Average rear wheel angular speed drives engine RPM through clutch ONLY when wheel direction matches gear
    // (prevents engine screaming to redline when rolling backward in 1st gear!)
    const avgRearOmega = (this.wheelOmegas[2] + this.wheelOmegas[3]) * 0.5;
    const sameDirectionSpin = avgRearOmega * gearRatio > 0;
    const wheelDrivenRpm = sameDirectionSpin
      ? (Math.abs(avgRearOmega) * totalRatio * 60) / (2 * Math.PI)
      : 0;
    const clutchFreeRpm = BMW_M4_GT3_SPEC.idleRpm + throttle * 2400;
    const targetRpm = clamp(
      Math.max(wheelDrivenRpm, clutchFreeRpm, this.blipTimer > 0 ? this.rpm + 1100 : 0),
      BMW_M4_GT3_SPEC.idleRpm,
      BMW_M4_GT3_SPEC.redlineRpm,
    );
    this.rpm += (targetRpm - this.rpm) * Math.min(1, 20 * dt);

    // Shift timers & automatic sequential shifting
    if (this.shiftCutTimer > 0) this.shiftCutTimer -= dt;
    if (this.blipTimer > 0) this.blipTimer -= dt;

    if (params.autoShift && this.shiftCutTimer <= 0 && this.gear >= 1) {
      if (this.gear < 6 && this.rpm >= BMW_M4_GT3_SPEC.upshiftRpm && vehicleForwardSpeedMs > 8) {
        this.gear = (this.gear + 1) as 1 | 2 | 3 | 4 | 5 | 6;
        this.shiftCutTimer = BMW_M4_GT3_SPEC.shiftCutTimeSec;
        upshiftTriggered = true;
      } else if (this.gear > 1 && this.rpm <= BMW_M4_GT3_SPEC.downshiftRpm) {
        this.gear = (this.gear - 1) as 1 | 2 | 3 | 4 | 5 | 6;
        this.blipTimer = 0.08;
        downshiftTriggered = true;
      }
    }

    // Twin-turbo P58 boost pressure dynamics (0..2.25 bar) + overrun exhaust pop/crackle trigger
    const rpmSpool = clamp((this.rpm - 2000) / 3600, 0, 1);
    const targetBoost =
      this.shiftCutTimer > 0
        ? this.boostBar * 0.65
        : throttle * rpmSpool * 2.25 * (ENGINE_MAP_SCALE[clamp(Math.round(params.engineMap), 1, 4)] ?? 1.0);
    const boostRate = targetBoost > this.boostBar ? 4.4 : 9.2;
    this.boostBar += (targetBoost - this.boostBar) * Math.min(1, boostRate * dt);

    const throttleDrop = this.prevThrottle - throttle;
    this.prevThrottle = throttle;
    if (upshiftTriggered && this.rpm > 4800) {
      this.backfireTimer = Math.max(this.backfireTimer, 0.12);
      this.backfirePeak = Math.max(this.backfirePeak, 0.95);
    } else if (downshiftTriggered && this.rpm > 3400) {
      this.backfireTimer = Math.max(this.backfireTimer, 0.24);
      this.backfirePeak = Math.max(this.backfirePeak, 0.85);
    } else if (throttleDrop > 0.24 && throttle < 0.12 && this.rpm > 3500) {
      const rpmWeight = clamp((this.rpm - 3500) / 3400, 0.35, 1.0);
      this.backfireTimer = Math.max(this.backfireTimer, 0.36 * rpmWeight);
      this.backfirePeak = Math.max(this.backfirePeak, 0.78 * rpmWeight);
    }

    let backfireIntensity = 0;
    if (this.backfireTimer > 0) {
      this.backfireTimer = Math.max(0, this.backfireTimer - dt);
      this.backfirePhase += dt * 46;
      const crackleGate = Math.pow(Math.max(0, Math.sin(this.backfirePhase) * Math.cos(this.backfirePhase * 0.63)), 2);
      const env = clamp(this.backfireTimer / 0.22, 0, 1);
      backfireIntensity = clamp(this.backfirePeak * env * (0.28 + 0.72 * crackleGate), 0, 1);
      if (this.backfireTimer <= 0) this.backfirePeak = 0;
    }

    // Engine torque from configured maxPowerKw & P58 torque curve
    // At 6,500 RPM curve value is 0.92, so peak torque = P / (0.92 * omega_6500)
    const omegaAtPeakPow = (6500 * 2 * Math.PI) / 60;
    const peakTorqueNm = (params.maxPowerKw * 1000) / (0.92 * omegaAtPeakPow);
    const mapScale = ENGINE_MAP_SCALE[clamp(Math.round(params.engineMap), 1, 4)] ?? 1.0;
    const cutMult = this.shiftCutTimer > 0 ? 0.12 : 1.0;
    const revLim = this.rpm >= BMW_M4_GT3_SPEC.redlineRpm - 60 ? 0.05 : 1.0;

    // Traction Control (TC 0..10): higher level cuts earlier on rear slip
    let tcFactor = 1.0;
    let tcActive = false;
    const maxRearSlip = Math.max(Math.abs(prevSlipRatios[2]), Math.abs(prevSlipRatios[3]));
    if (params.tcEnabled && params.tcLevel > 0 && throttle > 0.15 && Math.abs(vehicleForwardSpeedMs) > 2.5) {
      const slipThresh = 0.165 - params.tcLevel * 0.0085; // lvl 1 ~15.6%, lvl 4 ~13.1%, lvl 10 ~8.0%
      if (maxRearSlip > slipThresh) {
        const excess = clamp((maxRearSlip - slipThresh) / 0.08, 0, 1);
        tcFactor = 1.0 - excess * 0.72;
        tcActive = true;
      }
    }

    // Engine braking on lift-off: MUST always oppose actual wheel rotation direction (avgRearOmega),
    // so rolling backward in 1st gear brakes the roll instead of accelerating backward!
    const engineBrakeNm =
      throttle < 0.05 && Math.abs(avgRearOmega) > 1.5 && gearRatio !== 0
        ? -Math.sign(avgRearOmega) * Math.sign(gearRatio) * (45 + (this.rpm / BMW_M4_GT3_SPEC.redlineRpm) * 75)
        : 0;

    const rawEngineTorque =
      peakTorqueNm *
        sampleBMWP58TorqueCurve(this.rpm) *
        throttle *
        mapScale *
        cutMult *
        revLim *
        tcFactor +
      engineBrakeNm;

    const totalAxleDriveTorque = rawEngineTorque * gearRatio * params.finalDrive * BMW_M4_GT3_SPEC.drivetrainEfficiency;

    // 1.5-Way Clutch-Pack Limited Slip Differential (LSD) between RL (2) and RR (3)
    const omegaDiff = this.wheelOmegas[2] - this.wheelOmegas[3];
    const lockRatio = totalAxleDriveTorque >= 0 ? params.lsdPowerLock : params.lsdCoastLock;
    const maxLockTorque = params.lsdPreloadNm + Math.abs(totalAxleDriveTorque) * lockRatio;
    const lockSign = Math.tanh(omegaDiff * 2.4); // smooth zero-crossing lock engagement
    const lsdTransferTorque = maxLockTorque * lockSign;

    const driveRL = totalAxleDriveTorque * 0.5 - lsdTransferTorque;
    const driveRR = totalAxleDriveTorque * 0.5 + lsdTransferTorque;

    // Brakes: Brake Bias + Thermal Fade + Per-Wheel ABS (0..10)
    const refR = BMW_M4_GT3_SPEC.brakeWheelRadiusRef;
    const totalBrakeTorque = brake * params.maxBrakeForce * refR;
    const frontBias = clamp(params.brakeBiasFront, 0.45, 0.75);
    const rearBias = 1 - frontBias;

    const baseBrakeTorques: [number, number, number, number] = [
      totalBrakeTorque * frontBias * 0.5 * brakeFadeFactors[0],
      totalBrakeTorque * frontBias * 0.5 * brakeFadeFactors[1],
      (totalBrakeTorque * rearBias * 0.5 + handbrake * 4200) * brakeFadeFactors[2],
      (totalBrakeTorque * rearBias * 0.5 + handbrake * 4200) * brakeFadeFactors[3],
    ];

    const brakeTorqueWheels: [number, number, number, number] = [0, 0, 0, 0];
    const brakePowerWatts: [number, number, number, number] = [0, 0, 0, 0];
    const absPerWheel: [boolean, boolean, boolean, boolean] = [false, false, false, false];
    let absActive = false;

    const absThresh = 0.17 - params.absLevel * 0.008; // lvl 1 ~16.2%, lvl 4 ~13.8%, lvl 10 ~9.0%
    for (let i = 0; i < 4; i++) {
      let bt = baseBrakeTorques[i];
      if (
        params.absEnabled &&
        params.absLevel > 0 &&
        brake > 0.15 &&
        Math.abs(vehicleForwardSpeedMs) > 2.5 &&
        Math.abs(prevSlipRatios[i]) > absThresh
      ) {
        const excess = clamp((Math.abs(prevSlipRatios[i]) - absThresh) / 0.09, 0, 1);
        bt *= 1.0 - excess * 0.78;
        absPerWheel[i] = true;
        absActive = true;
      }
      brakeTorqueWheels[i] = Math.max(0, bt);
      brakePowerWatts[i] = brakeTorqueWheels[i] * Math.abs(this.wheelOmegas[i]);
    }

    return {
      driveTorqueWheels: [0, 0, driveRL, driveRR],
      brakeTorqueWheels,
      brakePowerWatts,
      rpm: this.rpm,
      gear: this.gear,
      absActive,
      tcActive,
      absPerWheel,
      tcFactor,
      boostBar: this.boostBar,
      shiftCutActive: this.shiftCutTimer > 0,
      downshiftBlipActive: this.blipTimer > 0,
      backfireIntensity,
    };
  }

  /**
   * Integrates all 4 wheel angular velocities using drive torque, tire reaction torque,
   * and static-safe braking torque clamping (prevents wheel spin reversal during braking).
   */
  integrateWheels(
    dt: number,
    driveTorque: readonly [number, number, number, number],
    brakeTorque: readonly [number, number, number, number],
    tireFx: readonly [number, number, number, number],
    loadedRadii: readonly [number, number, number, number],
    wheelSpeedsForward: readonly [number, number, number, number],
  ): void {
    const invI = 1 / BMW_M4_GT3_SPEC.wheelInertiaKgM2;
    for (let i = 0; i < 4; i++) {
      const omega = this.wheelOmegas[i];
      const tireTorque = -tireFx[i] * loadedRadii[i];
      let nextOmega = omega + (driveTorque[i] + tireTorque) * invI * dt;

      // Apply Coulomb brake torque without reversing wheel direction
      const maxBrakeDeltaOmega = brakeTorque[i] * invI * dt;
      if (Math.abs(nextOmega) <= maxBrakeDeltaOmega) {
        nextOmega = 0;
      } else {
        nextOmega -= Math.sign(nextOmega) * maxBrakeDeltaOmega;
      }

      // Guard against runaway free-wheel spin at near-zero road speed
      const maxSpin = Math.max(12, Math.abs(wheelSpeedsForward[i]) / Math.max(0.2, loadedRadii[i]) + 45);
      this.wheelOmegas[i] = clamp(nextOmega, -maxSpin, maxSpin);
      this.wheelSpinAngles[i] += this.wheelOmegas[i] * dt;
    }
  }
}
