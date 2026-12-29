import { Mat3, Quat, Vec3 } from './PhysicsMath.ts';
import type { Vec3Like } from './PhysicsMath.ts';

/**
 * Full 6-DOF Rigid Body solver representing the vehicle sprung chassis.
 * Integrates world linear velocity/position and body-frame angular velocity/quaternion
 * using symplectic (semi-implicit) Euler with Euler's gyroscopic torque term:
 *   I · ω̇ = τ_body - ω × (I · ω)
 */
export class RigidBody {
  mass: number;
  invMass: number;
  inertiaBody: Vec3; // diagonal (Ix=pitch, Iy=yaw, Iz=roll)
  invInertiaBody: Vec3;

  // World-space state of the sprung CoM
  readonly position = new Vec3();
  readonly orientation = new Quat();
  readonly linearVelocity = new Vec3();
  // Body-space angular velocity (rad/s: x=pitch, y=yaw, z=roll)
  readonly angularVelocity = new Vec3();

  // Force / torque accumulators cleared each substep
  readonly forceAccum = new Vec3();
  readonly torqueAccumWorld = new Vec3();

  // World-space basis & inverse inertia cached for fast point-velocity queries
  readonly basisRight = new Vec3(1, 0, 0);
  readonly basisUp = new Vec3(0, 1, 0);
  readonly basisForward = new Vec3(0, 0, 1);
  readonly worldInvInertia = new Mat3();

  // Scratch vectors to avoid GC churn at 360 Hz
  private readonly sRel = new Vec3();
  private readonly sCross = new Vec3();
  private readonly sTauBody = new Vec3();
  private readonly sIw = new Vec3();
  private readonly sGyro = new Vec3();
  private readonly sOmegaWorld = new Vec3();
  private readonly sOmegaQuat = new Quat();
  private readonly sQDot = new Quat();

  constructor(mass: number, inertiaPitch: number, inertiaYaw: number, inertiaRoll: number) {
    this.mass = Math.max(100, mass);
    this.invMass = 1 / this.mass;
    this.inertiaBody = new Vec3(inertiaPitch, inertiaYaw, inertiaRoll);
    this.invInertiaBody = new Vec3(1 / inertiaPitch, 1 / inertiaYaw, 1 / inertiaRoll);
    this.updateDerived();
  }

  setMassAndInertia(mass: number, inertiaPitch: number, inertiaYaw: number, inertiaRoll: number): void {
    this.mass = Math.max(100, mass);
    this.invMass = 1 / this.mass;
    this.inertiaBody.set(inertiaPitch, inertiaYaw, inertiaRoll);
    this.invInertiaBody.set(1 / inertiaPitch, 1 / inertiaYaw, 1 / inertiaRoll);
  }

  reset(pos: Vec3Like, quat: Quat): void {
    this.position.copy(pos);
    this.orientation.copy(quat).normalize();
    this.linearVelocity.zero();
    this.angularVelocity.zero();
    this.clearAccumulators();
    this.updateDerived();
  }

  clearAccumulators(): void {
    this.forceAccum.zero();
    this.torqueAccumWorld.zero();
  }

  updateDerived(): void {
    this.orientation.toBasis(this.basisRight, this.basisUp, this.basisForward);
    this.worldInvInertia.setWorldInverseInertia(
      this.orientation,
      this.invInertiaBody.x,
      this.invInertiaBody.y,
      this.invInertiaBody.z,
      this.basisRight,
      this.basisUp,
      this.basisForward,
    );
  }

  localToWorldPoint(local: Vec3Like, out = new Vec3()): Vec3 {
    this.orientation.rotateVec3(local, out);
    return out.add(this.position);
  }

  localToWorldDir(local: Vec3Like, out = new Vec3()): Vec3 {
    return this.orientation.rotateVec3(local, out);
  }

  worldToLocalDir(world: Vec3Like, out = new Vec3()): Vec3 {
    return this.orientation.inverseRotateVec3(world, out);
  }

  addForceWorld(force: Vec3Like): void {
    this.forceAccum.add(force);
  }

  addForceAtWorldPoint(force: Vec3Like, worldPoint: Vec3Like): void {
    this.forceAccum.add(force);
    this.sRel.copy(worldPoint).sub(this.position);
    this.sCross.crossVectors(this.sRel, force);
    this.torqueAccumWorld.add(this.sCross);
  }

  addTorqueWorld(torque: Vec3Like): void {
    this.torqueAccumWorld.add(torque);
  }

  addTorqueBody(torqueBody: Vec3Like): void {
    this.orientation.rotateVec3(torqueBody, this.sCross);
    this.torqueAccumWorld.add(this.sCross);
  }

  /**
   * Computes world-space linear velocity of a point rigidly attached to this body:
   *   v_p = v_com + ω_world × (p - x_com)
   */
  getPointVelocity(worldPoint: Vec3Like, out = new Vec3()): Vec3 {
    this.orientation.rotateVec3(this.angularVelocity, this.sOmegaWorld);
    this.sRel.copy(worldPoint).sub(this.position);
    this.sCross.crossVectors(this.sOmegaWorld, this.sRel);
    return out.copy(this.linearVelocity).add(this.sCross);
  }

  /**
   * Semi-implicit (symplectic) Euler integration step.
   */
  integrate(dt: number): void {
    // Linear acceleration -> velocity -> position
    this.linearVelocity.addScaled(this.forceAccum, this.invMass * dt);
    this.position.addScaled(this.linearVelocity, dt);

    // Rotational acceleration in body frame with gyroscopic term ω × (I·ω)
    this.orientation.inverseRotateVec3(this.torqueAccumWorld, this.sTauBody);
    const maxTauXZ = 80000;
    const maxTauRoll = 45000;
    this.sTauBody.x = Math.max(-maxTauXZ, Math.min(maxTauXZ, this.sTauBody.x));
    this.sTauBody.y = Math.max(-maxTauXZ, Math.min(maxTauXZ, this.sTauBody.y));
    this.sTauBody.z = Math.max(-maxTauRoll, Math.min(maxTauRoll, this.sTauBody.z));

    const wx = this.angularVelocity.x;
    const wy = this.angularVelocity.y;
    const wz = this.angularVelocity.z;
    this.sIw.set(
      this.inertiaBody.x * wx,
      this.inertiaBody.y * wy,
      this.inertiaBody.z * wz,
    );
    this.sGyro.crossVectors(this.angularVelocity, this.sIw);

    this.angularVelocity.x += (this.sTauBody.x - this.sGyro.x) * this.invInertiaBody.x * dt;
    this.angularVelocity.y += (this.sTauBody.y - this.sGyro.y) * this.invInertiaBody.y * dt;
    this.angularVelocity.z += (this.sTauBody.z - this.sGyro.z) * this.invInertiaBody.z * dt;

    // Hard numerical stability ceilings (prevents quadratic Euler gyroscopic blow-up -> NaN)
    const linSpd = this.linearVelocity.length();
    if (linSpd > 125) {
      this.linearVelocity.scale(125 / linSpd);
    }
    const angSpd = this.angularVelocity.length();
    if (angSpd > 8.0) {
      this.angularVelocity.scale(8.0 / angSpd);
    }

    // Integrate orientation quaternion from world angular velocity: q̇ = 0.5 * ω_world * q
    this.orientation.rotateVec3(this.angularVelocity, this.sOmegaWorld);
    this.sOmegaQuat.set(this.sOmegaWorld.x, this.sOmegaWorld.y, this.sOmegaWorld.z, 0);
    this.sQDot.multiplyQuats(this.sOmegaQuat, this.orientation);

    this.orientation.x += 0.5 * this.sQDot.x * dt;
    this.orientation.y += 0.5 * this.sQDot.y * dt;
    this.orientation.z += 0.5 * this.sQDot.z * dt;
    this.orientation.w += 0.5 * this.sQDot.w * dt;
    this.orientation.normalize();

    // Non-finite failsafe: never allow NaN/Infinity to poison the renderer or camera
    if (
      !Number.isFinite(this.position.x) ||
      !Number.isFinite(this.position.y) ||
      !Number.isFinite(this.position.z) ||
      !Number.isFinite(this.orientation.w)
    ) {
      this.position.set(0, 1.0, 0);
      this.linearVelocity.zero();
      this.angularVelocity.zero();
      this.orientation.set(0, 0, 0, 1);
    }

    this.clearAccumulators();
    this.updateDerived();
  }
}
