import { Vec3, clamp, smoothstep } from './PhysicsMath.ts';
import type { VehiclePhysicsParams } from './PhysicsTypes.ts';
import type { RigidBody } from './RigidBody.ts';

export interface AeroOutput {
  frontDownforceN: number; // positive = pushes nose downward
  rearDownforceN: number; // positive = pushes rear downward
  totalDownforceN: number;
  dragN: number;
  aeroBalanceFrontPct: number; // % of total downforce acting on front axle
  frontForcePosWorld: Vec3;
  rearForcePosWorld: Vec3;
}

const AIR_DENSITY = 1.225; // kg/m³ sea-level standard

/**
 * Pitch- & Ride-Height / Rake-Sensitive GT3 Aerodynamics (BMW M4 GT3 map):
 * - Separate front splitter & rear wing/diffuser forces applied at real aero centers
 * - Dynamic rake curve: forward brake dive shifts aero balance forward
 * - Diffuser stall below 15mm ride height (ground-effect sealing collapse)
 * - Speed-squared drag & downforce: F = 0.5 * rho * v² * C * A
 */
export class AeroSystem {
  private readonly sLocal = new Vec3();

  solve(
    body: RigidBody,
    params: VehiclePhysicsParams,
    frontRideHeightM: number,
    rearRideHeightM: number,
    frontAxleZ: number,
    rearAxleZ: number,
  ): AeroOutput {
    // Project velocity onto vehicle forward axis (headwind / forward speed)
    const vForward = body.linearVelocity.dot(body.basisForward);
    const speedSq = vForward * vForward;
    const dynamicPressure = 0.5 * AIR_DENSITY * speedSq;

    const frontRhMm = frontRideHeightM * 1000;
    const rearRhMm = rearRideHeightM * 1000;
    const rakeMm = rearRhMm - frontRhMm;

    // Ground-effect diffuser rake efficiency: peaks around +4..+14 mm positive rake
    const rakeFactor = 0.88 + 0.16 * Math.exp(-Math.pow((rakeMm - 9.0) / 14.0, 2));
    // Front ride height sensitivity: lower splitter generates stronger front suction until stall
    const frontHeightGain = 0.85 + 0.25 * (1 - smoothstep(22, 85, frontRhMm));

    // Smooth diffuser/splitter stall when bottoming out (< 15 mm ride height)
    const frontStall = 0.58 + 0.42 * smoothstep(6, 18, frontRhMm);
    const rearStall = 0.55 + 0.45 * smoothstep(8, 22, rearRhMm);

    // Setup trim adjustments (BMW M4 GT3 splitter 1..4, wing 1..8 deg)
    const splitterScale = 0.84 + clamp(params.frontSplitterLevel, 1, 4) * 0.08;
    const wingScale = 0.72 + clamp(params.rearWingAngleDeg, 1, 8) * 0.07;

    // Target total ClA ≈ 2.55 m² (balanced ~42% F / 58% R giving ~6,100 N downforce at 223 km/h)
    const clAFront = 1.07 * splitterScale * frontHeightGain * frontStall * params.downforceScale;
    const clARear = 1.48 * wingScale * rakeFactor * rearStall * params.downforceScale;

    // Apply downforce only in forward motion (negative speed produces minimal spoiler lift/drag)
    const forwardMask = vForward >= 0 ? 1.0 : 0.15;
    const frontDownforceN = dynamicPressure * clAFront * forwardMask;
    const rearDownforceN = dynamicPressure * clARear * forwardMask;
    const totalDownforceN = frontDownforceN + rearDownforceN;

    // Aerodynamic drag scales with wing angle & splitter trim (baseline CdA ≈ 0.88 m²)
    const cdA = 0.76 + clamp(params.rearWingAngleDeg, 1, 8) * 0.025 + clamp(params.frontSplitterLevel, 1, 4) * 0.012;
    const dragN = dynamicPressure * cdA * (vForward >= 0 ? 1 : -1);

    const aeroBalanceFrontPct = totalDownforceN > 1 ? (frontDownforceN / totalDownforceN) * 100 : 42;

    // Force application points on sprung body
    const frontForcePosWorld = body.localToWorldPoint(
      this.sLocal.set(0, -params.cgHeight * 0.65, frontAxleZ + 0.55),
    );
    const rearForcePosWorld = body.localToWorldPoint(
      this.sLocal.set(0, 0.25, rearAxleZ - 0.52),
    );

    return {
      frontDownforceN,
      rearDownforceN,
      totalDownforceN,
      dragN,
      aeroBalanceFrontPct,
      frontForcePosWorld,
      rearForcePosWorld,
    };
  }
}
