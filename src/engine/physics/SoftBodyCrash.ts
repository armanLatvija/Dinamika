import { Vec3, clamp } from './PhysicsMath.ts';
import type {
  BoundaryQueryFn,
  CrashNodeDeformState,
  ObstacleQueryFn,
} from './PhysicsTypes.ts';
import type { RigidBody } from './RigidBody.ts';

interface HullNodeSpec {
  id: string;
  restLocal: [number, number, number];
  maxCrushM: number;
  neighbors: number[];
}

/**
 * 10-node structural crash cage matching dinamika_car_2.glb's exterior envelope
 * (+X left, +Y up relative to CoM, +Z forward) and 17-bone Chassis deformation rig.
 */
const HULL_SPECS: readonly HullNodeSpec[] = [
  { id: 'frontLeft', restLocal: [0.92, 0.08, 2.22], maxCrushM: 0.48, neighbors: [1, 3] },
  { id: 'frontCenter', restLocal: [0.0, 0.06, 2.35], maxCrushM: 0.52, neighbors: [0, 2] },
  { id: 'frontRight', restLocal: [-0.92, 0.08, 2.22], maxCrushM: 0.48, neighbors: [1, 4] },
  { id: 'midLeftFront', restLocal: [0.98, 0.12, 0.95], maxCrushM: 0.36, neighbors: [0, 5] },
  { id: 'midRightFront', restLocal: [-0.98, 0.12, 0.95], maxCrushM: 0.36, neighbors: [2, 6] },
  { id: 'midLeftRear', restLocal: [0.98, 0.12, -0.75], maxCrushM: 0.36, neighbors: [3, 7] },
  { id: 'midRightRear', restLocal: [-0.98, 0.12, -0.75], maxCrushM: 0.36, neighbors: [4, 9] },
  { id: 'rearLeft', restLocal: [0.92, 0.15, -2.15], maxCrushM: 0.44, neighbors: [5, 8] },
  { id: 'rearCenter', restLocal: [0.0, 0.14, -2.26], maxCrushM: 0.46, neighbors: [7, 9] },
  { id: 'rearRight', restLocal: [-0.92, 0.15, -2.15], maxCrushM: 0.44, neighbors: [6, 8] },
];

interface HullNodeInternal {
  id: string;
  restLocal: Vec3;
  plasticOffset: Vec3;
  elasticOffset: Vec3;
  elasticVel: Vec3;
  currentLocal: Vec3;
  maxCrushM: number;
  neighbors: number[];
}

export interface SoftBodyStepResult {
  anyContact: boolean;
  damageLevel: number;
  maxImpactForceN: number;
  hasActiveDeform: boolean;
}

/**
 * Hybrid Rigid + Soft-Body Crash Solver (360 Hz):
 * - Maintains a 10-node deformable structural cage around the 6-DOF RigidBody.
 * - Collision queries run against each node's LIVE DEFORMED local position
 *   (`currentLocal = restLocal + plasticOffset + elasticOffset`), so the physical
 *   collision shape literally shrinks & flows with metal deformation.
 * - Soft progressive crush spring-damper absorbs kinetic energy plastically instead
 *   of bouncing elastically like a hard rigid box, while propagating realistic structural
 *   bending to neighboring panels and driving the 17-bone Chassis skeleton.
 */
export class SoftBodyCrashSystem {
  private readonly nodes: HullNodeInternal[];
  private readonly sWorldPt = new Vec3();
  private readonly sVel = new Vec3();
  private readonly sNormalWorld = new Vec3();
  private readonly sLocalNormal = new Vec3();
  private readonly sForce = new Vec3();
  private readonly sTangentVel = new Vec3();

  damageLevel = 0;

  constructor() {
    this.nodes = HULL_SPECS.map((s) => ({
      id: s.id,
      restLocal: new Vec3(s.restLocal[0], s.restLocal[1], s.restLocal[2]),
      plasticOffset: new Vec3(),
      elasticOffset: new Vec3(),
      elasticVel: new Vec3(),
      currentLocal: new Vec3(s.restLocal[0], s.restLocal[1], s.restLocal[2]),
      maxCrushM: s.maxCrushM,
      neighbors: s.neighbors,
    }));
  }

  reset(): void {
    this.damageLevel = 0;
    for (const n of this.nodes) {
      n.plasticOffset.zero();
      n.elasticOffset.zero();
      n.elasticVel.zero();
      n.currentLocal.copy(n.restLocal);
    }
  }

  /**
   * Solves soft-body contacts at all 10 deformable hull nodes against both world boundaries
   * and editor-placed solid obstacles, applying softened energy-absorbing forces & torques
   * to the 6-DOF RigidBody and updating plastic + elastic deformation.
   */
  solve(
    dt: number,
    body: RigidBody,
    damageEnabled: boolean,
    boundaryQuery: BoundaryQueryFn | null,
    obstacleQuery: ObstacleQueryFn | null,
  ): SoftBodyStepResult {
    let anyContact = false;
    let maxImpactForceN = 0;
    let totalCrushRatio = 0;
    let maxElasticSq = 0;

    for (let i = 0; i < this.nodes.length; i++) {
      const n = this.nodes[i];

      // Update live collision shape position = rest + plastic + elastic
      n.currentLocal
        .copy(n.restLocal)
        .add(n.plasticOffset)
        .add(n.elasticOffset);

      body.localToWorldPoint(n.currentLocal, this.sWorldPt);

      // Query deepest contact (boundary wall or editor-placed solid obstacle)
      let pen = 0;
      let hasHit = false;

      if (boundaryQuery) {
        const bc = boundaryQuery(this.sWorldPt.x, this.sWorldPt.z);
        if (bc && bc.collided) {
          const bPen = Math.hypot(bc.pushWorldX, bc.pushWorldZ);
          if (bPen > pen) {
            pen = bPen;
            this.sNormalWorld.set(bc.normalWorldX, 0.08, bc.normalWorldZ).normalize();
            hasHit = true;
          }
        }
      }

      if (obstacleQuery) {
        const oc = obstacleQuery(this.sWorldPt);
        if (oc && oc.penetration > pen) {
          pen = oc.penetration;
          this.sNormalWorld.copy(oc.normalWorld).normalize();
          hasHit = true;
        }
      }

      if (hasHit && pen > 1e-4) {
        anyContact = true;
        body.getPointVelocity(this.sWorldPt, this.sVel);
        const vn = this.sVel.dot(this.sNormalWorld); // < 0 means crushing inward

        const plasticLen = n.plasticOffset.length();
        const crushFrac = clamp(plasticLen / n.maxCrushM, 0, 1);

        // Progressive soft-body stiffness: soft outer bumper/fender -> stiff structural rollcage
        const kSoft = 78000 + crushFrac * crushFrac * 185000;
        // High damping during inward crush (absorbs energy like bending steel), low rebound
        const cDamp = vn < 0 ? 15500 : 3200;

        const rawNormalForce = kSoft * Math.min(pen, 0.65) - cDamp * vn;
        const normalForce = clamp(rawNormalForce, 0, 68000);
        if (normalForce > maxImpactForceN) maxImpactForceN = normalForce;

        // Tangential metal-on-obstacle scraping friction
        this.sTangentVel
          .copy(this.sVel)
          .addScaled(this.sNormalWorld, -vn);
        const tSpeed = this.sTangentVel.length();
        const muScrape = 0.36;

        this.sForce.copy(this.sNormalWorld).scale(normalForce);
        if (tSpeed > 0.05 && normalForce > 10) {
          const frictionMag = Math.min(normalForce * muScrape, tSpeed * 4200);
          this.sForce.addScaled(this.sTangentVel, -frictionMag / tSpeed);
        }

        // Apply softened crash force at the LIVE DEFORMED hull point (authentic corner spin & dive)
        body.addForceAtWorldPoint(this.sForce, this.sWorldPt);

        // Drive local elastic flex & permanent plastic metal yield
        if (damageEnabled) {
          body.worldToLocalDir(this.sNormalWorld, this.sLocalNormal).normalize();

          // Elastic inward deflection proportional to contact load
          const elasticTargetMag = clamp(pen * 0.45, 0, 0.12);
          n.elasticOffset.addScaled(this.sLocalNormal, elasticTargetMag * Math.min(1, 28 * dt));

          // Plastic yield when crush force exceeds bumper yield threshold (~11 kN)
          const yieldThreshold = 11000;
          if (normalForce > yieldThreshold && plasticLen < n.maxCrushM) {
            const excessRatio = (normalForce - yieldThreshold) / 55000;
            const yieldStep = clamp(
              Math.min(pen * 0.55, excessRatio * 1.15 * dt + Math.max(0, -vn) * 0.045 * dt),
              0,
              n.maxCrushM - plasticLen,
            );

            if (yieldStep > 1e-5) {
              n.plasticOffset.addScaled(this.sLocalNormal, yieldStep);
              const newLen = n.plasticOffset.length();
              if (newLen > n.maxCrushM) {
                n.plasticOffset.scale(n.maxCrushM / newLen);
              }

              // Couple ~32% of structural panel deformation to neighboring hull nodes
              for (const nbIdx of n.neighbors) {
                const nb = this.nodes[nbIdx];
                const nbLen = nb.plasticOffset.length();
                if (nbLen < nb.maxCrushM) {
                  nb.plasticOffset.addScaled(this.sLocalNormal, yieldStep * 0.32);
                  const nbNewLen = nb.plasticOffset.length();
                  if (nbNewLen > nb.maxCrushM) {
                    nb.plasticOffset.scale(nb.maxCrushM / nbNewLen);
                  }
                }
              }
            }
          }
        }
      }

      // Elastic spring-damper recovery back toward plastic resting shape (smooth metal flex)
      const kElastic = 220;
      const cElastic = 24;
      n.elasticVel.x += (-kElastic * n.elasticOffset.x - cElastic * n.elasticVel.x) * dt;
      n.elasticVel.y += (-kElastic * n.elasticOffset.y - cElastic * n.elasticVel.y) * dt;
      n.elasticVel.z += (-kElastic * n.elasticOffset.z - cElastic * n.elasticVel.z) * dt;

      n.elasticOffset.x = clamp(n.elasticOffset.x + n.elasticVel.x * dt, -0.14, 0.14);
      n.elasticOffset.y = clamp(n.elasticOffset.y + n.elasticVel.y * dt, -0.1, 0.1);
      n.elasticOffset.z = clamp(n.elasticOffset.z + n.elasticVel.z * dt, -0.14, 0.14);

      const eSq = n.elasticOffset.lengthSq();
      if (eSq > maxElasticSq) maxElasticSq = eSq;
      totalCrushRatio += clamp(n.plasticOffset.length() / n.maxCrushM, 0, 1);
    }

    this.damageLevel = clamp((totalCrushRatio / this.nodes.length) * 2.2, 0, 1);
    const hasActiveDeform = this.damageLevel > 0.001 || maxElasticSq > 1e-6;

    return {
      anyContact,
      damageLevel: this.damageLevel,
      maxImpactForceN,
      hasActiveDeform,
    };
  }

  getNodeStates(): CrashNodeDeformState[] {
    return this.nodes.map((n) => ({
      id: n.id,
      restLocal: n.restLocal.clone(),
      deformLocal: n.plasticOffset.clone().add(n.elasticOffset),
      crushRatio: clamp(n.plasticOffset.length() / n.maxCrushM, 0, 1),
    }));
  }
}
