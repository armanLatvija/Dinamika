import { DEG2RAD, GRAVITY, Vec3, clamp, smoothstep } from './PhysicsMath.ts';
import { BMW_M4_GT3_SPEC } from './BMWM4GT3Preset.ts';
import type { CornerIndex, GroundSample, VehiclePhysicsParams } from './PhysicsTypes.ts';
import type { RigidBody } from './RigidBody.ts';

export interface CornerSuspensionState {
  inContact: boolean; // true only when tire bottom is physically touching ground
  compressionM: number; // bump travel from droop-extended rest (0..maxTravel)
  compressionVelMs: number; // positive = compressing (bump)
  visualDroopOffsetM: number; // negative when wheel hangs in droop below static hub
  tireDeflectionM: number; // vertical sidewall compression (>= 0)
  loadedRadiusM: number; // r_free - tireDeflectionM
  contactPatchLenM: number; // 2 * sqrt(2 * r * deflection)
  fz: number; // live vertical tire normal force (N)
  chassisForceWorld: Vec3; // total spring+damper+ARB force pushed onto sprung chassis
  contactPointWorld: Vec3; // ground contact patch world point
  camberRad: number; // live dynamic camber angle (rad, negative = top inward)
  steerTotalRad: number; // steering angle + static toe (rad)
  rideHeightM: number; // vertical clearance of chassis reference above ground
  hubLocalPos: Vec3; // visual hub position in car-local coords
  groundSample: GroundSample;
}

/**
 * Asymmetric 4-way motorsport damper with separate low-speed / high-speed slopes
 * split at the 0.08 m/s knee (pitch/roll control vs curb absorption).
 */
function evalFourWayDamper(
  vel: number, // positive = bump/compression, negative = rebound
  slowBump: number,
  fastBump: number,
  slowRebound: number,
  fastRebound: number,
  scale: number,
): number {
  const knee = BMW_M4_GT3_SPEC.damperKneeMs;
  if (vel >= 0) {
    if (vel <= knee) return vel * slowBump * scale;
    return (knee * slowBump + (vel - knee) * fastBump) * scale;
  }
  const absV = -vel;
  if (absV <= knee) return -absV * slowRebound * scale;
  return -(knee * slowRebound + (absV - knee) * fastRebound) * scale;
}

/**
 * 4-Corner Double-Wishbone Suspension + Compliant Vertical Tire Sidewall + Front/Rear ARBs.
 * Computes live suspension compression, bump-stop engagement, asymmetric 4-way damping,
 * lateral ARB load transfer, dynamic camber gain, and vertical tire radius deflection.
 * Strictly contact-gated so airborne wheels exert zero spring/damper/ARB force and extend
 * cleanly into physical droop travel.
 */
export class SuspensionSystem {
  readonly corners: [
    CornerSuspensionState,
    CornerSuspensionState,
    CornerSuspensionState,
    CornerSuspensionState,
  ];

  // Top mount height relative to the sprung CoM (derived during static equilibrium setup)
  mountLocalY = 0;

  private readonly sLocalPt = new Vec3();
  private readonly sWorldMount = new Vec3();
  private readonly sMountVel = new Vec3();

  constructor() {
    const makeCorner = (): CornerSuspensionState => ({
      inContact: true,
      compressionM: 0.025,
      compressionVelMs: 0,
      visualDroopOffsetM: 0,
      tireDeflectionM: 0.013,
      loadedRadiusM: BMW_M4_GT3_SPEC.frontFreeRadius - 0.013,
      contactPatchLenM: 0.19,
      fz: 0,
      chassisForceWorld: new Vec3(),
      contactPointWorld: new Vec3(),
      camberRad: -3.5 * DEG2RAD,
      steerTotalRad: 0,
      rideHeightM: 0.055,
      hubLocalPos: new Vec3(),
      groundSample: {
        height: 0,
        normal: new Vec3(0, 1, 0),
        surface: 'asphalt',
        gripScale: 1,
      },
    });
    this.corners = [makeCorner(), makeCorner(), makeCorner(), makeCorner()];
  }

  /**
   * Computes nominal static axle positions relative to total vehicle CoM
   * so weight distribution strictly equals `params.weightDistFront` (e.g. 51%F / 49%R).
   */
  getAxleOffsets(params: VehiclePhysicsParams): {
    frontZ: number;
    rearZ: number;
    frontHalfTrack: number;
    rearHalfTrack: number;
    restSuspLength: number;
  } {
    const wb = params.wheelbase;
    const frontZ = wb * (1 - params.weightDistFront); // distance ahead of CoM
    const rearZ = -wb * params.weightDistFront; // negative behind CoM
    return {
      frontZ,
      rearZ,
      frontHalfTrack: params.frontTrack * 0.5,
      rearHalfTrack: params.rearTrack * 0.5,
      restSuspLength: 0.24,
    };
  }

  /**
   * Computes exact static chassis CoM height above ground so suspension sits cleanly
   * at its nominal equilibrium sag with zero bounce on spawn.
   */
  getStaticCoMHeight(params: VehiclePhysicsParams): number {
    return params.cgHeight;
  }

  reset(params: VehiclePhysicsParams): void {
    const totalW = params.mass * GRAVITY;
    const frontCornerFz = (totalW * params.weightDistFront) * 0.5;
    const rearCornerFz = (totalW * (1 - params.weightDistFront)) * 0.5;
    const stiffMult = params.suspensionStiffness;
    const fK = params.frontSpringRate * stiffMult;
    const rK = params.rearSpringRate * stiffMult;
    const mU = BMW_M4_GT3_SPEC.unsprungMassPerCornerKg;

    for (let i = 0; i < 4; i++) {
      const isFront = i < 2;
      const fz = isFront ? frontCornerFz : rearCornerFz;
      const sprungFz = Math.max(0, fz - mU * GRAVITY);
      const comp = clamp(sprungFz / (isFront ? fK : rK), 0.005, BMW_M4_GT3_SPEC.maxBumpTravelM);
      const freeR = isFront ? BMW_M4_GT3_SPEC.frontFreeRadius : BMW_M4_GT3_SPEC.rearFreeRadius;
      const tireDefl = fz / BMW_M4_GT3_SPEC.tireVerticalStiffnessNominal;

      const c = this.corners[i];
      c.inContact = true;
      c.compressionM = comp;
      c.compressionVelMs = 0;
      c.visualDroopOffsetM = 0;
      c.tireDeflectionM = tireDefl;
      c.loadedRadiusM = freeR - tireDefl;
      c.contactPatchLenM = 2 * Math.sqrt(Math.max(0, 2 * freeR * tireDefl));
      c.fz = fz;
      c.chassisForceWorld.zero();
      c.rideHeightM = (isFront ? params.frontRideHeightMm : params.rearRideHeightMm) * 0.001;
    }
  }

  /**
   * Solves all 4 corners using body pose, vertical tire compliance, progressive springs,
   * rubber bump stops, asymmetric 4-way dampers, and front/rear Anti-Roll Bars.
   */
  solve(
    dt: number,
    body: RigidBody,
    params: VehiclePhysicsParams,
    steerRoadAngleRad: number,
    verticalStiffnessScales: readonly [number, number, number, number],
    groundSamples: readonly [GroundSample, GroundSample, GroundSample, GroundSample],
  ): void {
    const { frontZ, rearZ, frontHalfTrack, rearHalfTrack } = this.getAxleOffsets(params);
    const stiffMult = params.suspensionStiffness;
    const fSpringK = params.frontSpringRate * stiffMult;
    const rSpringK = params.rearSpringRate * stiffMult;
    const mU = BMW_M4_GT3_SPEC.unsprungMassPerCornerKg;

    // Reference static equilibrium height offsets so springs deliver exact static sag
    const totalW = params.mass * GRAVITY;
    const fStaticSprungFz = (totalW * params.weightDistFront) * 0.5 - mU * GRAVITY;
    const rStaticSprungFz = (totalW * (1 - params.weightDistFront)) * 0.5 - mU * GRAVITY;
    const fStaticComp = fStaticSprungFz / fSpringK;
    const rStaticComp = rStaticSprungFz / rSpringK;
    const fStaticTireDefl = (fStaticSprungFz + mU * GRAVITY) / BMW_M4_GT3_SPEC.tireVerticalStiffnessNominal;
    const rStaticTireDefl = (rStaticSprungFz + mU * GRAVITY) / BMW_M4_GT3_SPEC.tireVerticalStiffnessNominal;

    // Unloaded nominal mount height above static ground in body local frame
    const fNomHubY = BMW_M4_GT3_SPEC.frontFreeRadius - fStaticTireDefl;
    const rNomHubY = BMW_M4_GT3_SPEC.rearFreeRadius - rStaticTireDefl;
    const maxTravel = BMW_M4_GT3_SPEC.maxBumpTravelM + BMW_M4_GT3_SPEC.maxDroopTravelM;
    const maxDroop = BMW_M4_GT3_SPEC.maxDroopTravelM;
    const baseMountLocalOffset = [
      // Nominal hub position relative to CoM when body is at static cgHeight
      fNomHubY - params.cgHeight,
      fNomHubY - params.cgHeight,
      rNomHubY - params.cgHeight,
      rNomHubY - params.cgHeight,
    ];

    const cornerCoords: ReadonlyArray<[number, number, number]> = [
      [frontHalfTrack, baseMountLocalOffset[0], frontZ], // FL
      [-frontHalfTrack, baseMountLocalOffset[1], frontZ], // FR
      [rearHalfTrack, baseMountLocalOffset[2], rearZ], // RL
      [-rearHalfTrack, baseMountLocalOffset[3], rearZ], // RR
    ];

    const bodyUp = body.basisUp;
    const upY = Math.max(0.45, bodyUp.y);
    // Smoothly disable wheel spring forces if chassis rolls over past ~60°
    const uprightFactor = smoothstep(0.15, 0.5, bodyUp.y);

    const springForces = [0, 0, 0, 0];

    for (let i = 0; i < 4; i++) {
      const idx = i as CornerIndex;
      const isFront = i < 2;
      const c = this.corners[idx];
      const gs = groundSamples[idx];
      c.groundSample = gs;

      const [lx, staticHubRelY, lz] = cornerCoords[idx];
      const freeR = isFront ? BMW_M4_GT3_SPEC.frontFreeRadius : BMW_M4_GT3_SPEC.rearFreeRadius;
      const staticComp = isFront ? fStaticComp : rStaticComp;
      const staticTireDefl = isFront ? fStaticTireDefl : rStaticTireDefl;
      const kSpring = isFront ? fSpringK : rSpringK;
      const kTire = BMW_M4_GT3_SPEC.tireVerticalStiffnessNominal * verticalStiffnessScales[idx];

      // Body anchor point corresponding to nominal static hub height
      this.sLocalPt.set(lx, staticHubRelY, lz);
      body.localToWorldPoint(this.sLocalPt, this.sWorldMount);
      body.getPointVelocity(this.sWorldMount, this.sMountVel);

      // Vertical clearance from nominal body mount to ground
      const bodyMountClearanceY = this.sWorldMount.y - gs.height;
      const staticClearanceY = freeR - staticTireDefl;
      // Positive delta = chassis moved closer to ground than static ride height
      const totalClosure = (staticClearanceY - bodyMountClearanceY) / upY;

      // Contact patch world point projected vertically onto ground directly below wheel
      c.contactPointWorld.set(this.sWorldMount.x, gs.height, this.sWorldMount.z);

      // Ride height above ground (accurate even when high in the air!)
      const baseRh = (isFront ? params.frontRideHeightMm : params.rearRideHeightMm) * 0.001;
      c.rideHeightM = Math.max(0, baseRh - totalClosure);

      // Check true tire-to-ground contact:
      // The main spring becomes fully unloaded when totalClosure <= -(staticComp + staticTireDefl).
      // Beyond that, the wheel hangs in droop and has ZERO contact with the ground!
      const contactThreshold = -(staticComp + staticTireDefl);
      const isTouchingGround = uprightFactor > 0.05 && totalClosure > contactThreshold;

      if (!isTouchingGround) {
        // AIRBORNE WHEEL: ZERO spring, ZERO damper, ZERO tire force!
        // Smoothly extend visual wheel hub into physical droop travel (like real coilovers on droop straps).
        c.inContact = false;
        c.compressionM = 0;
        c.compressionVelMs = 0;
        c.tireDeflectionM = 0;
        c.loadedRadiusM = freeR;
        c.contactPatchLenM = 0;
        springForces[idx] = 0;

        // Droop travel smoothly extends under unsprung weight + helper spring (~18 rad/s)
        const targetDroop = clamp(totalClosure + staticTireDefl, -maxDroop, -staticComp);
        c.visualDroopOffsetM += (targetDroop - c.visualDroopOffsetM) * Math.min(1, 22 * dt);

        c.hubLocalPos.set(
          lx,
          staticHubRelY + c.visualDroopOffsetM,
          lz,
        );
      } else {
        // GROUNDED WHEEL: Series spring + tire sidewall compliance
        const complianceRatioSusp = (1 / kSpring) / (1 / kSpring + 1 / kTire);
        const targetComp = clamp(staticComp + totalClosure * complianceRatioSusp, 0, maxTravel);
        const deltaTire = totalClosure - (targetComp - staticComp);
        const tireDefl = clamp(staticTireDefl + deltaTire, 0, freeR * 0.30);

        if (tireDefl <= 1e-5) {
          c.inContact = false;
          c.compressionM = 0;
          c.compressionVelMs = 0;
          c.tireDeflectionM = 0;
          c.loadedRadiusM = freeR;
          c.contactPatchLenM = 0;
          springForces[idx] = 0;
          c.visualDroopOffsetM = -staticComp;
          c.hubLocalPos.set(lx, staticHubRelY - staticComp, lz);
        } else {
          c.inContact = true;
          c.compressionM = targetComp;
          c.tireDeflectionM = tireDefl;
          c.loadedRadiusM = freeR - tireDefl;
          c.contactPatchLenM = 2 * Math.sqrt(Math.max(0, 2 * freeR * tireDefl));
          c.visualDroopOffsetM = targetComp - staticComp;

          // True impact compression velocity (raised cap to ±16 m/s for high drops & jump landings)
          const relVelY = clamp(-this.sMountVel.dot(gs.normal), -16.0, 16.0);
          const rawSuspVel = relVelY * complianceRatioSusp;
          c.compressionVelMs = rawSuspVel;

          // Smooth touchdown damping ramp over the first 4 mm of tire deflection so initial
          // ground contact feels crisp and progressive with zero instantaneous velocity spike
          const contactRamp = smoothstep(0.0, 0.004, tireDefl);

          // Linear coilover spring + progressive quadratic rubber bump stop + hard bottom-out stop
          let fSusp = kSpring * c.compressionM;
          if (c.compressionM > BMW_M4_GT3_SPEC.bumpStopEngageM) {
            const pen = Math.min(0.08, c.compressionM - BMW_M4_GT3_SPEC.bumpStopEngageM);
            fSusp += BMW_M4_GT3_SPEC.bumpStopRateNm * pen * pen * 3.5;
          }
          // Chassis/suspension mechanical hard stop if extreme drop compresses past maxTravel
          const hardBottomPen = totalClosure - (maxTravel - staticComp) - freeR * 0.14;
          if (hardBottomPen > 0) {
            fSusp += hardBottomPen * 480000;
          }

          // Asymmetric 4-way motorsport damper (active only when wheel is in contact!)
          const fDamp =
            (isFront
              ? evalFourWayDamper(
                  c.compressionVelMs,
                  BMW_M4_GT3_SPEC.frontSlowBump,
                  BMW_M4_GT3_SPEC.frontFastBump,
                  BMW_M4_GT3_SPEC.frontSlowRebound,
                  BMW_M4_GT3_SPEC.frontFastRebound,
                  params.damperScale,
                )
              : evalFourWayDamper(
                  c.compressionVelMs,
                  BMW_M4_GT3_SPEC.rearSlowBump,
                  BMW_M4_GT3_SPEC.rearFastBump,
                  BMW_M4_GT3_SPEC.rearSlowRebound,
                  BMW_M4_GT3_SPEC.rearFastRebound,
                  params.damperScale,
                )) * contactRamp;

          // Tire sidewall damping prevents micro-bounces on hard landings
          const fTireDamp =
            relVelY * (1 - complianceRatioSusp) * BMW_M4_GT3_SPEC.tireVerticalDamping * contactRamp;

          // Structural ceiling raised to 75 kN so drops from 5–10 m absorb energy realistically
          springForces[idx] = clamp((fSusp + fDamp + fTireDamp) * uprightFactor, 0, 75000);

          // Live hub visual position relative to vehicle CoM
          c.hubLocalPos.set(
            lx,
            staticHubRelY + (c.compressionM - staticComp),
            lz,
          );
        }
      }

      // Dynamic double-wishbone camber gain + caster camber gain from steering
      const sideSign = i % 2 === 0 ? 1 : -1; // +1 = left, -1 = right
      const staticCamberDeg = isFront ? params.frontCamberDeg : params.rearCamberDeg;
      const camberGain = isFront
        ? BMW_M4_GT3_SPEC.frontCamberGainDegPerM
        : BMW_M4_GT3_SPEC.rearCamberGainDegPerM;
      const compFromStatic = c.inContact ? c.compressionM - staticComp : c.visualDroopOffsetM;
      const casterGainDeg = isFront
        ? -Math.sin(params.casterDeg * DEG2RAD) * steerRoadAngleRad * (180 / Math.PI) * sideSign * 0.65
        : 0;
      c.camberRad = (staticCamberDeg + camberGain * compFromStatic + casterGainDeg) * DEG2RAD;

      // Ackermann front steering + static toe (toe-out negative = front wheels point slightly outward)
      const staticToeDeg = isFront ? params.frontToeDeg : params.rearToeDeg;
      const toeRad = staticToeDeg * DEG2RAD * -sideSign;
      let wheelSteerRad = 0;
      if (isFront && Math.abs(steerRoadAngleRad) > 1e-4) {
        const tanDelta = Math.tan(steerRoadAngleRad);
        const wb = Math.max(1.5, params.wheelbase);
        const halfT = params.frontTrack * 0.5;
        // Left turn (steerRoadAngleRad > 0): FL (sideSign=+1) is inside wheel -> tighter angle
        const denom = Math.max(0.25, wb - sideSign * halfT * tanDelta);
        wheelSteerRad = Math.atan((wb * tanDelta) / denom);
      }
      c.steerTotalRad = wheelSteerRad + toeRad;
    }

    // Second pass: Front & Rear Anti-Roll Bars (ARB) lateral load transfer
    // Only transfer ARB force to wheels that are physically in contact with the ground!
    if (this.corners[0].inContact || this.corners[1].inContact) {
      const fArbDelta =
        (this.corners[0].compressionM - this.corners[1].compressionM) * params.frontArbRate * uprightFactor;
      if (this.corners[0].inContact) springForces[0] = clamp(springForces[0] + fArbDelta, 0, 75000);
      if (this.corners[1].inContact) springForces[1] = clamp(springForces[1] - fArbDelta, 0, 75000);
    }
    if (this.corners[2].inContact || this.corners[3].inContact) {
      const rArbDelta =
        (this.corners[2].compressionM - this.corners[3].compressionM) * params.rearArbRate * uprightFactor;
      if (this.corners[2].inContact) springForces[2] = clamp(springForces[2] + rArbDelta, 0, 75000);
      if (this.corners[3].inContact) springForces[3] = clamp(springForces[3] - rArbDelta, 0, 75000);
    }

    // Final vertical tire load Fz = sprung suspension force + unsprung weight on ground
    for (let i = 0; i < 4; i++) {
      const c = this.corners[i];
      if (!c.inContact) {
        c.fz = 0;
        c.chassisForceWorld.zero();
        continue;
      }
      const fChassis = springForces[i];
      const fz = Math.max(0, fChassis + mU * GRAVITY * Math.max(0, c.groundSample.normal.y));

      c.fz = fz;
      c.chassisForceWorld.set(
        c.groundSample.normal.x * fChassis,
        c.groundSample.normal.y * fChassis,
        c.groundSample.normal.z * fChassis,
      );
    }
  }
}
