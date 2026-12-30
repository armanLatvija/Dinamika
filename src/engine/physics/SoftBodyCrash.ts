import { Vec3, clamp } from './PhysicsMath.ts';
import type {
  BoundaryQueryFn,
  CrashNodeDeformState,
  GroundQueryFn,
  ObstacleQueryFn,
  SoftSurfaceCarveFn,
  SurfaceType,
} from './PhysicsTypes.ts';
import type { RigidBody } from './RigidBody.ts';

interface HullNodeSpec {
  id: string;
  restLocal: [number, number, number];
  maxCrushM: number;
  neighbors: number[];
  /** Skid-block nodes protect the floorpan on heavy drops without visibly distorting body panels */
  isUnderbodySkid?: boolean;
  /** Whether this node represents a side fender/door panel that couples strongly into adjacent IK rails */
  isSidePanel?: boolean;
}

/**
 * 16-node 3D structural crash cage aligned with dinamika_car_2.glb's 30-joint IK rig
 * (+X left, +Y up relative to CoM at cgHeight=0.46m, +Z forward):
 * - 6 primary bumper/rail nodes aligned with CTRL_IK_* tips (frontCenter/Left/Right, rearCenter/Left/Right)
 * - 4 side-fender/door nodes coupling scrapes into adjacent corner IK rails
 * - 4 roof-pillar rollover cage nodes (authentic roof drops & flips)
 * - 2 front/rear floorpan skid-block nodes (authentic heavy drop bottom-out & jump landings)
 */
const HULL_SPECS: readonly HullNodeSpec[] = [
  // Primary front IK rails (aligned with CTRL_IK_FrontLeft / FrontCenter / FrontRight tips)
  { id: 'frontLeft', restLocal: [0.78, 0.16, 2.08], maxCrushM: 0.48, neighbors: [1, 3] },
  { id: 'frontCenter', restLocal: [0.0, 0.16, 2.27], maxCrushM: 0.54, neighbors: [0, 2] },
  { id: 'frontRight', restLocal: [-0.78, 0.16, 2.08], maxCrushM: 0.48, neighbors: [1, 4] },
  // Side fenders / doors
  { id: 'midLeftFront', restLocal: [0.98, 0.12, 0.95], maxCrushM: 0.36, neighbors: [0, 5], isSidePanel: true },
  { id: 'midRightFront', restLocal: [-0.98, 0.12, 0.95], maxCrushM: 0.36, neighbors: [2, 6], isSidePanel: true },
  { id: 'midLeftRear', restLocal: [0.98, 0.12, -0.75], maxCrushM: 0.36, neighbors: [3, 7], isSidePanel: true },
  { id: 'midRightRear', restLocal: [-0.98, 0.12, -0.75], maxCrushM: 0.36, neighbors: [4, 9], isSidePanel: true },
  // Primary rear IK rails (aligned with CTRL_IK_RearLeft / RearCenter / RearRight tips)
  { id: 'rearLeft', restLocal: [0.78, 0.13, -2.20], maxCrushM: 0.46, neighbors: [8, 5] },
  { id: 'rearCenter', restLocal: [0.0, 0.13, -2.23], maxCrushM: 0.50, neighbors: [7, 9] },
  { id: 'rearRight', restLocal: [-0.78, 0.13, -2.20], maxCrushM: 0.46, neighbors: [8, 6] },
  // Roof rollover cage nodes (+0.76 m above CoM = ~1.22 m roof height)
  { id: 'roofFrontLeft', restLocal: [0.62, 0.76, 0.45], maxCrushM: 0.24, neighbors: [11, 12] },
  { id: 'roofFrontRight', restLocal: [-0.62, 0.76, 0.45], maxCrushM: 0.24, neighbors: [10, 13] },
  { id: 'roofRearLeft', restLocal: [0.60, 0.72, -0.82], maxCrushM: 0.24, neighbors: [10, 13] },
  { id: 'roofRearRight', restLocal: [-0.60, 0.72, -0.82], maxCrushM: 0.24, neighbors: [11, 12] },
  // Floorpan front splitter / rear diffuser skid blocks (-0.37 m below CoM = ~9 cm ground clearance)
  { id: 'skidFront', restLocal: [0.0, -0.37, 1.85], maxCrushM: 0.12, neighbors: [], isUnderbodySkid: true },
  { id: 'skidRear', restLocal: [0.0, -0.36, -1.75], maxCrushM: 0.12, neighbors: [], isUnderbodySkid: true },
];

// Indices mapping corners [FL, FR, RL, RR] -> primary IK rail hull nodes
const CORNER_RAIL_INDICES = [0, 2, 7, 9] as const;
const MAX_TOE_DAMAGE_RAD = 0.052; // ~3.0 deg
const MAX_CAMBER_DAMAGE_RAD = 0.038; // ~2.2 deg

interface HullNodeInternal {
  id: string;
  restLocal: Vec3;
  plasticOffset: Vec3;
  elasticOffset: Vec3;
  elasticVel: Vec3;
  poleBiasLocal: Vec3;
  currentLocal: Vec3;
  maxCrushM: number;
  neighbors: number[];
  isUnderbodySkid: boolean;
  isSidePanel: boolean;
}

export interface CornerAlignmentDamage {
  toeRad: number;
  camberRad: number;
}

export interface SoftBodyStepResult {
  anyContact: boolean;
  damageLevel: number;
  maxImpactForceN: number;
  hasActiveDeform: boolean;
}

/**
 * Hybrid Rigid + Soft-Body Crash Solver (360 Hz):
 * - Maintains a 16-node 3D deformable structural cage around the 6-DOF RigidBody.
 * - Uses 3-stage progressive Euler column buckling (elastic pre-buckle -> plastic crumple plateau ->
 *   hardened firewall stack-up) protecting the rigid Cabin_Rigid safety cell.
 * - Outputs per-node target displacement, dynamic IK pole-vector bias, and axial rail compression
 *   to drive CrashIKSolver's 2-bone analytical IK chains.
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
      poleBiasLocal: new Vec3(),
      currentLocal: new Vec3(s.restLocal[0], s.restLocal[1], s.restLocal[2]),
      maxCrushM: s.maxCrushM,
      neighbors: s.neighbors,
      isUnderbodySkid: Boolean(s.isUnderbodySkid),
      isSidePanel: Boolean(s.isSidePanel),
    }));
  }

  reset(): void {
    this.damageLevel = 0;
    for (const n of this.nodes) {
      n.plasticOffset.zero();
      n.elasticOffset.zero();
      n.elasticVel.zero();
      n.poleBiasLocal.zero();
      n.currentLocal.copy(n.restLocal);
    }
  }

  /**
   * 3-stage progressive Euler column buckling stiffness multiplier:
   *  1. Elastic pre-buckle (< 8% crush): crisp 1.0x..1.08x response
   *  2. Crumple-zone buckling plateau (8%..72% crush): softens to ~0.72x then builds smoothly
   *  3. Firewall / bulkhead stack-up (> 72% crush): steep nonlinear hardening protecting Cabin_Rigid
   */
  private computeBucklingStiffness(baseK: number, crushFrac: number): number {
    if (crushFrac < 0.08) {
      return baseK * (1.0 + (crushFrac / 0.08) * 0.08);
    }
    if (crushFrac <= 0.72) {
      const t = (crushFrac - 0.08) / (0.72 - 0.08);
      // Initial Euler rail fold dip (~0.72x) rising smoothly toward 1.35x before bulkhead contact
      const foldCurve = 0.72 + Math.pow(t, 1.5) * 0.63 + Math.sin(t * Math.PI) * -0.06;
      return baseK * foldCurve;
    }
    const s = (crushFrac - 0.72) / 0.28;
    return baseK * 1.35 + 260000 * s * s;
  }

  private clampPoleBias(p: Vec3): void {
    p.x = clamp(p.x, -0.35, 0.35);
    p.y = clamp(p.y, -0.25, 0.25);
    p.z = clamp(p.z, -0.35, 0.35);
  }

  private accumulatePlasticAndPole(
    n: HullNodeInternal,
    localNormal: Vec3,
    yieldStep: number,
    isMainHit: boolean,
  ): void {
    const plasticLen = n.plasticOffset.length();
    const room = n.maxCrushM - plasticLen;
    if (room <= 1e-5 || yieldStep <= 1e-5) return;

    const clampedStep = Math.min(yieldStep, room);
    n.plasticOffset.addScaled(localNormal, clampedStep);
    const newLen = n.plasticOffset.length();
    if (newLen > n.maxCrushM) {
      n.plasticOffset.scale(n.maxCrushM / newLen);
    }

    // Gently shift the IK pole target laterally/vertically along the oblique impact direction
    // so angled corner hits & nose-dives fold the rail crease realistically
    const poleGain = isMainHit ? 0.55 : 0.28;
    n.poleBiasLocal.x += localNormal.x * clampedStep * poleGain;
    n.poleBiasLocal.y += localNormal.y * clampedStep * (poleGain * 0.65);
    n.poleBiasLocal.z += localNormal.z * clampedStep * (poleGain * 0.35);
    this.clampPoleBias(n.poleBiasLocal);
  }

  /**
   * Injects a discrete impact impulse directly into the deformable hull cage
   * (e.g., manual/scripted damage events) so all 6 IK chains react immediately.
   */
  applyManualImpact(localPoint: Vec3, localNormal: Vec3, intensity: number): void {
    const clampedI = clamp(intensity, 0.05, 1.0);
    const pushAmount = clampedI * 0.22;
    const influenceRadius = 1.65;
    for (const n of this.nodes) {
      if (n.isUnderbodySkid) continue;
      const dist = n.restLocal.distanceTo(localPoint);
      if (dist > influenceRadius) continue;
      const falloff = Math.pow(1 - dist / influenceRadius, 1.5);
      this.accumulatePlasticAndPole(n, localNormal, pushAmount * falloff, falloff > 0.45);
    }
  }

  /**
   * Solves soft-body contacts at all 16 3D hull nodes against terrain ground, world boundaries,
   * and editor-placed solid obstacles, applying energy-absorbing buckling impulses & torques
   * to the 6-DOF RigidBody and updating plastic, elastic, and IK pole-vector deformation.
   */
  solve(
    dt: number,
    body: RigidBody,
    damageEnabled: boolean,
    boundaryQuery: BoundaryQueryFn | null,
    obstacleQuery: ObstacleQueryFn | null,
    groundQuery: GroundQueryFn | null = null,
    softSurfaceCarve: SoftSurfaceCarveFn | null = null,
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

      // Query deepest contact (terrain ground, boundary wall, or editor-placed solid obstacle)
      let pen = 0;
      let hasHit = false;
      let isGroundHit = false;
      let groundSurface: SurfaceType = 'asphalt';
      let groundWetness = 0;

      if (groundQuery) {
        const gs = groundQuery(this.sWorldPt.x, this.sWorldPt.z);
        const gPen = gs.height - this.sWorldPt.y;
        if (gPen > 0.002) {
          pen = gPen;
          this.sNormalWorld.copy(gs.normal).normalize();
          hasHit = true;
          isGroundHit = true;
          groundSurface = gs.surface;
          groundWetness = gs.wetness ?? 0;
        }
      }

      if (boundaryQuery) {
        const bc = boundaryQuery(this.sWorldPt.x, this.sWorldPt.z);
        if (bc && bc.collided) {
          const bPen = Math.hypot(bc.pushWorldX, bc.pushWorldZ);
          if (bPen > pen) {
            pen = bPen;
            this.sNormalWorld.set(bc.normalWorldX, 0.08, bc.normalWorldZ).normalize();
            hasHit = true;
            isGroundHit = false;
          }
        }
      }

      if (obstacleQuery) {
        const oc = obstacleQuery(this.sWorldPt);
        if (oc && oc.penetration > pen) {
          pen = oc.penetration;
          this.sNormalWorld.copy(oc.normalWorld).normalize();
          hasHit = true;
          isGroundHit = false;
        }
      }

      if (hasHit && pen > 1e-4) {
        anyContact = true;
        body.getPointVelocity(this.sWorldPt, this.sVel);
        const vn = this.sVel.dot(this.sNormalWorld); // < 0 means crushing inward

        const plasticLen = n.plasticOffset.length();
        const crushFrac = clamp(plasticLen / n.maxCrushM, 0, 1);

        // Surface-dependent chassis contact compliance, damping, plowing friction & cushion
        let surfStiffScale = 1.0;
        let surfDampScale = 1.0;
        let muScrape = 0.36;
        let groundYieldN = 16000;
        if (isGroundHit) {
          if (groundSurface === 'mud') {
            surfStiffScale = 0.44;
            surfDampScale = 1.55;
            muScrape = 0.78 + groundWetness * 0.22; // sticky viscous mud belly-drag
            groundYieldN = 24000;
          } else if (groundSurface === 'sand') {
            surfStiffScale = 0.52;
            surfDampScale = 1.38;
            muScrape = 0.72; // deep sand splitter/floorpan plowing drag
            groundYieldN = 22000;
          } else if (groundSurface === 'gravel') {
            surfStiffScale = 0.74;
            surfDampScale = 1.15;
            muScrape = 0.56;
            groundYieldN = 18500;
          } else if (groundSurface === 'grass') {
            surfStiffScale = 0.78;
            surfDampScale = 1.12;
            muScrape = 0.44;
            groundYieldN = 19000;
          }
        }

        // Skid blocks are stiff carbon/titanium undertray stops; exterior rails follow 3-stage Euler buckling
        const kSoft = n.isUnderbodySkid
          ? 240000 * surfStiffScale
          : this.computeBucklingStiffness(isGroundHit ? 108000 : 82000, crushFrac) * surfStiffScale;
        // High inward damping absorbs kinetic energy in the crumple plateau; low rebound prevents pinballing
        const baseC = n.isUnderbodySkid
          ? (vn < 0 ? 18500 : 2800)
          : (vn < 0 ? (crushFrac <= 0.72 ? 19500 : 21000) : 2600);
        const cDamp = baseC * surfDampScale;

        const rawNormalForce = kSoft * Math.min(pen, 0.75) - cDamp * vn;
        const normalForce = clamp(rawNormalForce, 0, 86000);
        if (normalForce > maxImpactForceN) maxImpactForceN = normalForce;

        // Tangential metal/undertray-on-surface scraping & soft-soil plowing drag
        this.sTangentVel
          .copy(this.sVel)
          .addScaled(this.sNormalWorld, -vn);
        const tSpeed = this.sTangentVel.length();

        this.sForce.copy(this.sNormalWorld).scale(normalForce);
        if (tSpeed > 0.05 && normalForce > 10) {
          const frictionMag = Math.min(normalForce * muScrape, tSpeed * 4200);
          this.sForce.addScaled(this.sTangentVel, -frictionMag / tSpeed);
        }

        // Apply softened crash force at the LIVE DEFORMED hull point (authentic corner spin & dive)
        body.addForceAtWorldPoint(this.sForce, this.sWorldPt);

        // Car body (splitter, side skirts, floorpan, diffuser, bumpers) physically carves/plows deformable surfaces
        if (
          isGroundHit &&
          softSurfaceCarve &&
          normalForce > 350 &&
          (tSpeed > 0.85 || vn < -1.2) &&
          (groundSurface === 'mud' ||
            groundSurface === 'sand' ||
            groundSurface === 'gravel' ||
            groundSurface === 'grass')
        ) {
          const invT = tSpeed > 0.08 ? 1 / tSpeed : 0;
          const fx = invT > 0 ? this.sTangentVel.x * invT : body.basisForward.x;
          const fz = invT > 0 ? this.sTangentVel.z * invT : body.basisForward.z;
          softSurfaceCarve({
            worldX: this.sWorldPt.x,
            worldZ: this.sWorldPt.z,
            forwardX: fx,
            forwardZ: fz,
            surface: groundSurface,
            fz: clamp(normalForce * 0.55, 250, 9500),
            speedMs: tSpeed,
            slipMag: clamp(0.45 + tSpeed * 0.14 + Math.max(0, -vn) * 0.25, 0.35, 1.8),
            tireWidthM: n.isUnderbodySkid ? 0.68 : 0.52,
            dt,
            vxWheel: tSpeed,
            wheelRimVelMs: 0,
            lateralSlipVelMs: 0,
            wheelId: `body:${n.id}`,
          });
        }

        // Drive local elastic flex, permanent plastic rail yield & dynamic IK pole-vector bias
        if (damageEnabled && !n.isUnderbodySkid) {
          body.worldToLocalDir(this.sNormalWorld, this.sLocalNormal).normalize();

          const elasticTargetMag = clamp(pen * 0.42, 0, 0.11);
          n.elasticOffset.addScaled(this.sLocalNormal, elasticTargetMag * Math.min(1, 28 * dt));

          const yieldThreshold = isGroundHit ? groundYieldN : 10500;
          if (normalForce > yieldThreshold && plasticLen < n.maxCrushM) {
            const excessRatio = (normalForce - yieldThreshold) / 52000;
            const yieldStep = clamp(
              Math.min(pen * 0.58, excessRatio * 1.18 * dt + Math.max(0, -vn) * 0.048 * dt),
              0,
              n.maxCrushM - plasticLen,
            );

            if (yieldStep > 1e-5) {
              this.accumulatePlasticAndPole(n, this.sLocalNormal, yieldStep, true);

              // Side fenders/doors couple more strongly (~0.42) into adjacent corner IK rails
              for (const nbIdx of n.neighbors) {
                const nb = this.nodes[nbIdx];
                const coupling = n.isSidePanel && !nb.isSidePanel ? 0.42 : 0.32;
                this.accumulatePlasticAndPole(nb, this.sLocalNormal, yieldStep * coupling, false);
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

      if (!n.isUnderbodySkid) {
        const eSq = n.elasticOffset.lengthSq();
        if (eSq > maxElasticSq) maxElasticSq = eSq;
        totalCrushRatio += clamp(n.plasticOffset.length() / n.maxCrushM, 0, 1);
      }
    }

    const panelCount = 14;
    this.damageLevel = clamp((totalCrushRatio / panelCount) * 2.2, 0, 1);
    const hasActiveDeform = this.damageLevel > 0.001 || maxElasticSq > 1e-6;

    return {
      anyContact,
      damageLevel: this.damageLevel,
      maxImpactForceN,
      hasActiveDeform,
    };
  }

  /**
   * Returns subtle per-wheel [toeRad, camberRad] alignment damage for corners [FL, FR, RL, RR]
   * once their corresponding chassis rail exceeds 22% crush (zero when undamaged or reset).
   */
  getCornerAlignmentDamage(): [
    CornerAlignmentDamage,
    CornerAlignmentDamage,
    CornerAlignmentDamage,
    CornerAlignmentDamage,
  ] {
    const out: CornerAlignmentDamage[] = [];
    for (let i = 0; i < 4; i++) {
      const node = this.nodes[CORNER_RAIL_INDICES[i]];
      const crushRatio = clamp(node.plasticOffset.length() / node.maxCrushM, 0, 1);
      if (crushRatio <= 0.22) {
        out.push({ toeRad: 0, camberRad: 0 });
        continue;
      }
      const sideSign = i % 2 === 0 ? 1 : -1; // +1 left, -1 right
      const t = clamp((crushRatio - 0.22) / 0.78, 0, 1);
      const latSign = Math.abs(node.plasticOffset.x) > 0.02
        ? Math.sign(node.plasticOffset.x)
        : -sideSign;
      const toeRad = clamp(t * (0.042 * latSign - 0.01 * sideSign), -MAX_TOE_DAMAGE_RAD, MAX_TOE_DAMAGE_RAD);
      const camberRad = clamp(-t * MAX_CAMBER_DAMAGE_RAD, -MAX_CAMBER_DAMAGE_RAD, MAX_CAMBER_DAMAGE_RAD);
      out.push({ toeRad, camberRad });
    }
    return out as [
      CornerAlignmentDamage,
      CornerAlignmentDamage,
      CornerAlignmentDamage,
      CornerAlignmentDamage,
    ];
  }

  getNodeStates(): CrashNodeDeformState[] {
    return this.nodes
      .filter((n) => !n.isUnderbodySkid)
      .map((n) => {
        const crushRatio = clamp(n.plasticOffset.length() / n.maxCrushM, 0, 1);
        return {
          id: n.id,
          restLocal: n.restLocal.clone(),
          deformLocal: n.plasticOffset.clone().add(n.elasticOffset),
          crushRatio,
          poleBiasLocal: n.poleBiasLocal.clone(),
          axialCompress: clamp(1.0 - 0.14 * crushRatio, 0.84, 1.0),
        };
      });
  }
}
