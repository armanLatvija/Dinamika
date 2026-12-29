/**
 * Pure TypeScript 3D math library for headless 360Hz GT3 vehicle physics.
 * Right-handed SI coordinate convention matching Three.js / dinamika_car_2.glb:
 *   +X = Left, +Y = Up, +Z = Forward.
 * Zero external dependencies so physics runs cleanly in Node.js and WebGPU builds.
 */

export const DEG2RAD = Math.PI / 180;
export const RAD2DEG = 180 / Math.PI;
export const GRAVITY = 9.81;

export function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const denom = edge1 - edge0;
  if (Math.abs(denom) < 1e-12) return x >= edge1 ? 1 : 0;
  const t = clamp((x - edge0) / denom, 0, 1);
  return t * t * (3 - 2 * t);
}

export function sign(v: number): number {
  return v > 0 ? 1 : v < 0 ? -1 : 0;
}

export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

export class Vec3 {
  x: number;
  y: number;
  z: number;

  constructor(x = 0, y = 0, z = 0) {
    this.x = x;
    this.y = y;
    this.z = z;
  }

  set(x: number, y: number, z: number): this {
    this.x = x;
    this.y = y;
    this.z = z;
    return this;
  }

  copy(v: Vec3Like): this {
    this.x = v.x;
    this.y = v.y;
    this.z = v.z;
    return this;
  }

  clone(): Vec3 {
    return new Vec3(this.x, this.y, this.z);
  }

  zero(): this {
    this.x = 0;
    this.y = 0;
    this.z = 0;
    return this;
  }

  add(v: Vec3Like): this {
    this.x += v.x;
    this.y += v.y;
    this.z += v.z;
    return this;
  }

  sub(v: Vec3Like): this {
    this.x -= v.x;
    this.y -= v.y;
    this.z -= v.z;
    return this;
  }

  scale(s: number): this {
    this.x *= s;
    this.y *= s;
    this.z *= s;
    return this;
  }

  addScaled(v: Vec3Like, s: number): this {
    this.x += v.x * s;
    this.y += v.y * s;
    this.z += v.z * s;
    return this;
  }

  dot(v: Vec3Like): number {
    return this.x * v.x + this.y * v.y + this.z * v.z;
  }

  crossVectors(a: Vec3Like, b: Vec3Like): this {
    const ax = a.x, ay = a.y, az = a.z;
    const bx = b.x, by = b.y, bz = b.z;
    this.x = ay * bz - az * by;
    this.y = az * bx - ax * bz;
    this.z = ax * by - ay * bx;
    return this;
  }

  lengthSq(): number {
    return this.x * this.x + this.y * this.y + this.z * this.z;
  }

  length(): number {
    return Math.sqrt(this.x * this.x + this.y * this.y + this.z * this.z);
  }

  normalize(): this {
    const len = this.length();
    if (len > 1e-12) {
      const inv = 1 / len;
      this.x *= inv;
      this.y *= inv;
      this.z *= inv;
    } else {
      this.x = 0;
      this.y = 0;
      this.z = 0;
    }
    return this;
  }

  lerp(v: Vec3Like, t: number): this {
    this.x += (v.x - this.x) * t;
    this.y += (v.y - this.y) * t;
    this.z += (v.z - this.z) * t;
    return this;
  }

  distanceTo(v: Vec3Like): number {
    const dx = this.x - v.x;
    const dy = this.y - v.y;
    const dz = this.z - v.z;
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  }
}

export interface QuatLike {
  x: number;
  y: number;
  z: number;
  w: number;
}

export class Quat {
  x: number;
  y: number;
  z: number;
  w: number;

  constructor(x = 0, y = 0, z = 0, w = 1) {
    this.x = x;
    this.y = y;
    this.z = z;
    this.w = w;
  }

  set(x: number, y: number, z: number, w: number): this {
    this.x = x;
    this.y = y;
    this.z = z;
    this.w = w;
    return this;
  }

  identity(): this {
    this.x = 0;
    this.y = 0;
    this.z = 0;
    this.w = 1;
    return this;
  }

  copy(q: QuatLike): this {
    this.x = q.x;
    this.y = q.y;
    this.z = q.z;
    this.w = q.w;
    return this;
  }

  clone(): Quat {
    return new Quat(this.x, this.y, this.z, this.w);
  }

  normalize(): this {
    const len = Math.sqrt(this.x * this.x + this.y * this.y + this.z * this.z + this.w * this.w);
    if (len > 1e-12) {
      const inv = 1 / len;
      this.x *= inv;
      this.y *= inv;
      this.z *= inv;
      this.w *= inv;
    } else {
      this.identity();
    }
    return this;
  }

  setFromAxisAngle(axis: Vec3Like, angleRad: number): this {
    const half = angleRad * 0.5;
    const s = Math.sin(half);
    this.x = axis.x * s;
    this.y = axis.y * s;
    this.z = axis.z * s;
    this.w = Math.cos(half);
    return this.normalize();
  }

  setFromEulerYXZ(pitchX: number, yawY: number, rollZ: number): this {
    const c1 = Math.cos(pitchX * 0.5);
    const c2 = Math.cos(yawY * 0.5);
    const c3 = Math.cos(rollZ * 0.5);
    const s1 = Math.sin(pitchX * 0.5);
    const s2 = Math.sin(yawY * 0.5);
    const s3 = Math.sin(rollZ * 0.5);
    this.x = s1 * c2 * c3 + c1 * s2 * s3;
    this.y = c1 * s2 * c3 - s1 * c2 * s3;
    this.z = c1 * c2 * s3 - s1 * s2 * c3;
    this.w = c1 * c2 * c3 + s1 * s2 * s3;
    return this.normalize();
  }

  multiplyQuats(a: QuatLike, b: QuatLike): this {
    const ax = a.x, ay = a.y, az = a.z, aw = a.w;
    const bx = b.x, by = b.y, bz = b.z, bw = b.w;
    this.x = ax * bw + aw * bx + ay * bz - az * by;
    this.y = ay * bw + aw * by + az * bx - ax * bz;
    this.z = az * bw + aw * bz + ax * by - ay * bx;
    this.w = aw * bw - ax * bx - ay * by - az * bz;
    return this;
  }

  multiply(b: QuatLike): this {
    return this.multiplyQuats(this, b);
  }

  premultiply(a: QuatLike): this {
    return this.multiplyQuats(a, this);
  }

  rotateVec3(v: Vec3Like, out = new Vec3()): Vec3 {
    const vx = v.x, vy = v.y, vz = v.z;
    const qx = this.x, qy = this.y, qz = this.z, qw = this.w;

    const ix = qw * vx + qy * vz - qz * vy;
    const iy = qw * vy + qz * vx - qx * vz;
    const iz = qw * vz + qx * vy - qy * vx;
    const iw = -qx * vx - qy * vy - qz * vz;

    out.x = ix * qw + iw * -qx + iy * -qz - iz * -qy;
    out.y = iy * qw + iw * -qy + iz * -qx - ix * -qz;
    out.z = iz * qw + iw * -qz + ix * -qy - iy * -qx;
    return out;
  }

  inverseRotateVec3(v: Vec3Like, out = new Vec3()): Vec3 {
    const vx = v.x, vy = v.y, vz = v.z;
    const qx = -this.x, qy = -this.y, qz = -this.z, qw = this.w;

    const ix = qw * vx + qy * vz - qz * vy;
    const iy = qw * vy + qz * vx - qx * vz;
    const iz = qw * vz + qx * vy - qy * vx;
    const iw = -qx * vx - qy * vy - qz * vz;

    out.x = ix * qw + iw * -qx + iy * -qz - iz * -qy;
    out.y = iy * qw + iw * -qy + iz * -qx - ix * -qz;
    out.z = iz * qw + iw * -qz + ix * -qy - iy * -qx;
    return out;
  }

  /**
   * Extracts orthonormal basis columns (right/+X, up/+Y, forward/+Z) in world space.
   */
  toBasis(outX: Vec3, outY: Vec3, outZ: Vec3): void {
    const x = this.x, y = this.y, z = this.z, w = this.w;
    const x2 = x + x, y2 = y + y, z2 = z + z;
    const xx = x * x2, xy = x * y2, xz = x * z2;
    const yy = y * y2, yz = y * z2, zz = z * z2;
    const wx = w * x2, wy = w * y2, wz = w * z2;

    outX.set(1 - (yy + zz), xy + wz, xz - wy);
    outY.set(xy - wz, 1 - (xx + zz), yz + wx);
    outZ.set(xz + wy, yz - wx, 1 - (xx + yy));
  }

  slerp(target: QuatLike, t: number, out = new Quat()): Quat {
    let bx = target.x, by = target.y, bz = target.z, bw = target.w;
    let cosHalf = this.x * bx + this.y * by + this.z * bz + this.w * bw;
    if (cosHalf < 0) {
      cosHalf = -cosHalf;
      bx = -bx;
      by = -by;
      bz = -bz;
      bw = -bw;
    }
    if (cosHalf >= 0.9995) {
      out.set(
        lerp(this.x, bx, t),
        lerp(this.y, by, t),
        lerp(this.z, bz, t),
        lerp(this.w, bw, t),
      );
      return out.normalize();
    }
    const halfTheta = Math.acos(clamp(cosHalf, -1, 1));
    const sinHalf = Math.sqrt(1 - cosHalf * cosHalf);
    const ratioA = Math.sin((1 - t) * halfTheta) / sinHalf;
    const ratioB = Math.sin(t * halfTheta) / sinHalf;
    out.set(
      this.x * ratioA + bx * ratioB,
      this.y * ratioA + by * ratioB,
      this.z * ratioA + bz * ratioB,
      this.w * ratioA + bw * ratioB,
    );
    return out.normalize();
  }
}

/**
 * Row-major 3x3 matrix for inertia tensors and world-space inverse inertia transforms.
 */
export class Mat3 {
  readonly e: Float64Array;

  constructor() {
    this.e = new Float64Array(9);
    this.identity();
  }

  identity(): this {
    this.e.set([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    return this;
  }

  setDiagonal(ix: number, iy: number, iz: number): this {
    this.e.set([ix, 0, 0, 0, iy, 0, 0, 0, iz]);
    return this;
  }

  multiplyVec3(v: Vec3Like, out = new Vec3()): Vec3 {
    const m = this.e;
    const x = v.x, y = v.y, z = v.z;
    out.x = m[0] * x + m[1] * y + m[2] * z;
    out.y = m[3] * x + m[4] * y + m[5] * z;
    out.z = m[6] * x + m[7] * y + m[8] * z;
    return out;
  }

  /**
   * Computes I_world_inv = R * diag(invIx, invIy, invIz) * R^T from unit quaternion R.
   */
  setWorldInverseInertia(
    q: QuatLike,
    invIx: number,
    invIy: number,
    invIz: number,
    outX = new Vec3(),
    outY = new Vec3(),
    outZ = new Vec3(),
  ): this {
    const qt = new Quat(q.x, q.y, q.z, q.w);
    qt.toBasis(outX, outY, outZ);
    const m = this.e;
    // Columns of R are outX, outY, outZ
    const r00 = outX.x, r01 = outY.x, r02 = outZ.x;
    const r10 = outX.y, r11 = outY.y, r12 = outZ.y;
    const r20 = outX.z, r21 = outY.z, r22 = outZ.z;

    m[0] = r00 * r00 * invIx + r01 * r01 * invIy + r02 * r02 * invIz;
    m[1] = r00 * r10 * invIx + r01 * r11 * invIy + r02 * r12 * invIz;
    m[2] = r00 * r20 * invIx + r01 * r21 * invIy + r02 * r22 * invIz;
    m[3] = m[1];
    m[4] = r10 * r10 * invIx + r11 * r11 * invIy + r12 * r12 * invIz;
    m[5] = r10 * r20 * invIx + r11 * r21 * invIy + r12 * r22 * invIz;
    m[6] = m[2];
    m[7] = m[5];
    m[8] = r20 * r20 * invIx + r21 * r21 * invIy + r22 * r22 * invIz;
    return this;
  }
}
