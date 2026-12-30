import * as THREE from 'three/webgpu';
import { clamp } from './PhysicsMath.ts';
import type { CrashNodeDeformState } from './PhysicsTypes.ts';

interface IKChainSpec {
  id: string;
  upperName: string;
  lowerName: string;
  ctrlName: string;
  poleName: string;
  fallbackTipLengthM: number;
  maxVisualCrushM: number;
}

/**
 * Exact 6 crumple-zone IK chains exported in dinamika_car_2.glb (18- or 30-joint Chassis rig).
 * Names match Blender export (sanitized dot-stripped names handled automatically during bind).
 * Cabin_Rigid and root structural bones remain untouched so the safety cell stays rigid.
 */
const IK_CHAIN_SPECS: readonly IKChainSpec[] = [
  {
    id: 'frontCenter',
    upperName: 'frontcentre.001',
    lowerName: 'frontcentre.002',
    ctrlName: 'CTRL_IK_FrontCenter',
    poleName: 'POLE_IK_FrontCenter',
    fallbackTipLengthM: 0.463,
    maxVisualCrushM: 0.56,
  },
  {
    id: 'frontLeft',
    upperName: 'leftfront.001',
    lowerName: 'leftfront.002',
    ctrlName: 'CTRL_IK_FrontLeft',
    poleName: 'POLE_IK_FrontLeft',
    fallbackTipLengthM: 0.463,
    maxVisualCrushM: 0.50,
  },
  {
    id: 'frontRight',
    upperName: 'rightfront.001',
    lowerName: 'rightfront.002',
    ctrlName: 'CTRL_IK_FrontRight',
    poleName: 'POLE_IK_FrontRight',
    fallbackTipLengthM: 0.463,
    maxVisualCrushM: 0.50,
  },
  {
    id: 'rearCenter',
    upperName: 'rearcentre',
    lowerName: 'rearcentre.001',
    ctrlName: 'CTRL_IK_RearCenter',
    poleName: 'POLE_IK_RearCenter',
    fallbackTipLengthM: 0.755,
    maxVisualCrushM: 0.52,
  },
  {
    id: 'rearLeft',
    upperName: 'leftrear',
    lowerName: 'leftrear.001',
    ctrlName: 'CTRL_IK_RearLeft',
    poleName: 'POLE_IK_RearLeft',
    fallbackTipLengthM: 0.755,
    maxVisualCrushM: 0.48,
  },
  {
    id: 'rearRight',
    upperName: 'rightrear',
    lowerName: 'rightrear.001',
    ctrlName: 'CTRL_IK_RearRight',
    poleName: 'POLE_IK_RearRight',
    fallbackTipLengthM: 0.755,
    maxVisualCrushM: 0.48,
  },
];

interface BoundIKChain {
  spec: IKChainSpec;
  upperBone: THREE.Bone;
  lowerBone: THREE.Bone;
  ctrlBone: THREE.Bone | null;
  poleBone: THREE.Bone | null;
  // Car-local rest positions & bone geometry
  aRest: THREE.Vector3;
  bRest: THREE.Vector3;
  cRest: THREE.Vector3;
  pRest: THREE.Vector3;
  l1: number;
  l2: number;
  upperRestDir: THREE.Vector3;
  lowerRestDir: THREE.Vector3;
  // Car-local rest orientations (parent frame stays rigid)
  upperParentCarQuatRest: THREE.Quaternion;
  upperParentInvCarQuatRest: THREE.Quaternion;
  upperRestCarQuat: THREE.Quaternion;
  lowerRestCarQuat: THREE.Quaternion;
  // Bone local rest transforms for 0.0000m undamaged restoration
  upperRestLocalQuat: THREE.Quaternion;
  lowerRestLocalQuat: THREE.Quaternion;
  lowerRestLocalPos: THREE.Vector3;
  ctrlRestLocalPos: THREE.Vector3;
  poleRestLocalPos: THREE.Vector3;
  ctrlParentInvCarQuat: THREE.Quaternion;
  poleParentInvCarQuat: THREE.Quaternion;
}

function normalizeBoneName(name: string): string {
  return name.replace(/\./g, '').toLowerCase();
}

/**
 * Pure 2-Bone Analytical Law-of-Cosines Pole-Vector IK Solver for GT3 chassis crumple zones.
 * - Zero heap allocations inside `solve()`.
 * - Uses shear-free axial translation (`lowerBone.position`) instead of non-uniform parent scale.
 * - Guarantees 0.0000 m error at rest (exact restoration when undamaged or reset).
 */
export class CrashIKSolver {
  private readonly chains: BoundIKChain[] = [];
  private readonly nodeById = new Map<string, CrashNodeDeformState>();

  // Scratch math objects (zero per-frame GC churn)
  private readonly sDeform = new THREE.Vector3();
  private readonly sTarget = new THREE.Vector3();
  private readonly sPole = new THREE.Vector3();
  private readonly sAT = new THREE.Vector3();
  private readonly sDirAT = new THREE.Vector3();
  private readonly sToPole = new THREE.Vector3();
  private readonly sBendDir = new THREE.Vector3();
  private readonly sB = new THREE.Vector3();
  private readonly sUDirNew = new THREE.Vector3();
  private readonly sLDirNew = new THREE.Vector3();
  private readonly sFallbackUp = new THREE.Vector3(0, 1, 0);
  private readonly sFallbackRight = new THREE.Vector3(1, 0, 0);
  private readonly sDeltaUpper = new THREE.Quaternion();
  private readonly sDeltaLower = new THREE.Quaternion();
  private readonly sUpperCarQuatNew = new THREE.Quaternion();
  private readonly sLowerCarQuatNew = new THREE.Quaternion();
  private readonly sInvUpperCarQuatNew = new THREE.Quaternion();
  private readonly sCtrlDelta = new THREE.Vector3();
  private readonly sPoleDelta = new THREE.Vector3();

  public get chainCount(): number {
    return this.chains.length;
  }

  /**
   * Binds all available IK crumple-zone chains from the loaded GLB skeleton.
   * Returns the number of bound chains (6 for the full dinamika_car_2.glb rig).
   */
  public bind(bones: THREE.Bone[], modelRoot: THREE.Object3D): number {
    this.chains.length = 0;
    if (bones.length === 0) return 0;

    modelRoot.updateMatrixWorld(true);
    const invModelMat = new THREE.Matrix4().copy(modelRoot.matrixWorld).invert();
    const modelWorldQuat = new THREE.Quaternion();
    modelRoot.getWorldQuaternion(modelWorldQuat);
    const invModelQuat = modelWorldQuat.clone().invert();

    const boneMap = new Map<string, THREE.Bone>();
    for (const b of bones) {
      boneMap.set(b.name, b);
      boneMap.set(normalizeBoneName(b.name), b);
    }

    const findBone = (name: string): THREE.Bone | null => {
      return boneMap.get(name) ?? boneMap.get(normalizeBoneName(name)) ?? null;
    };

    const getCarPos = (obj: THREE.Object3D): THREE.Vector3 => {
      const p = new THREE.Vector3();
      obj.getWorldPosition(p);
      return p.applyMatrix4(invModelMat);
    };

    const getCarQuat = (obj: THREE.Object3D): THREE.Quaternion => {
      const q = new THREE.Quaternion();
      obj.getWorldQuaternion(q);
      return invModelQuat.clone().multiply(q);
    };

    for (const spec of IK_CHAIN_SPECS) {
      const upperBone = findBone(spec.upperName);
      const lowerBone = findBone(spec.lowerName);
      const ctrlBone = findBone(spec.ctrlName);
      const poleBone = findBone(spec.poleName);
      if (!upperBone || !lowerBone) continue;

      const aRest = getCarPos(upperBone);
      const bRest = getCarPos(lowerBone);
      const l1 = aRest.distanceTo(bRest);

      const lowerRestDirFallback = new THREE.Vector3().subVectors(bRest, aRest).normalize();
      const cRest = ctrlBone
        ? getCarPos(ctrlBone)
        : bRest.clone().addScaledVector(lowerRestDirFallback, spec.fallbackTipLengthM);
      const l2 = bRest.distanceTo(cRest);

      if (l1 < 0.05 || l2 < 0.05) continue;

      const pRest = poleBone
        ? getCarPos(poleBone)
        : bRest.clone().add(new THREE.Vector3(0, 0.85, 0));

      const upperRestDir = new THREE.Vector3().subVectors(bRest, aRest).normalize();
      const lowerRestDir = new THREE.Vector3().subVectors(cRest, bRest).normalize();

      const upperParentCarQuatRest = upperBone.parent
        ? getCarQuat(upperBone.parent)
        : new THREE.Quaternion();
      const upperParentInvCarQuatRest = upperParentCarQuatRest.clone().invert();
      const upperRestCarQuat = getCarQuat(upperBone);
      const lowerRestCarQuat = getCarQuat(lowerBone);

      const ctrlParentInvCarQuat = ctrlBone?.parent
        ? getCarQuat(ctrlBone.parent).invert()
        : new THREE.Quaternion();
      const poleParentInvCarQuat = poleBone?.parent
        ? getCarQuat(poleBone.parent).invert()
        : new THREE.Quaternion();

      this.chains.push({
        spec,
        upperBone,
        lowerBone,
        ctrlBone,
        poleBone,
        aRest,
        bRest,
        cRest,
        pRest,
        l1,
        l2,
        upperRestDir,
        lowerRestDir,
        upperParentCarQuatRest,
        upperParentInvCarQuatRest,
        upperRestCarQuat,
        lowerRestCarQuat,
        upperRestLocalQuat: upperBone.quaternion.clone(),
        lowerRestLocalQuat: lowerBone.quaternion.clone(),
        lowerRestLocalPos: lowerBone.position.clone(),
        ctrlRestLocalPos: ctrlBone ? ctrlBone.position.clone() : new THREE.Vector3(),
        poleRestLocalPos: poleBone ? poleBone.position.clone() : new THREE.Vector3(),
        ctrlParentInvCarQuat,
        poleParentInvCarQuat,
      });
    }

    return this.chains.length;
  }

  private restoreChainRest(chain: BoundIKChain): void {
    chain.upperBone.quaternion.copy(chain.upperRestLocalQuat);
    chain.lowerBone.quaternion.copy(chain.lowerRestLocalQuat);
    chain.lowerBone.position.copy(chain.lowerRestLocalPos);
    if (chain.ctrlBone) chain.ctrlBone.position.copy(chain.ctrlRestLocalPos);
    if (chain.poleBone) chain.poleBone.position.copy(chain.poleRestLocalPos);
  }

  /**
   * Solves all bound 2-bone analytical IK chains from the live soft-body crash cage states.
   */
  public solve(crashNodes: readonly CrashNodeDeformState[]): void {
    if (this.chains.length === 0 || crashNodes.length === 0) return;

    this.nodeById.clear();
    for (let i = 0; i < crashNodes.length; i++) {
      const cn = crashNodes[i];
      this.nodeById.set(cn.id, cn);
    }

    for (let i = 0; i < this.chains.length; i++) {
      const ch = this.chains[i];
      const cn = this.nodeById.get(ch.spec.id);
      if (!cn) {
        this.restoreChainRest(ch);
        continue;
      }

      const d = cn.deformLocal;
      const dSq = d.x * d.x + d.y * d.y + d.z * d.z;
      if (dSq < 1e-8) {
        this.restoreChainRest(ch);
        continue;
      }

      this.sDeform.set(d.x, d.y, d.z);
      const dLen = this.sDeform.length();
      if (dLen > ch.spec.maxVisualCrushM) {
        this.sDeform.multiplyScalar(ch.spec.maxVisualCrushM / dLen);
      }

      // Target & pole positions in car-local space
      this.sTarget.copy(ch.cRest).add(this.sDeform);
      this.sPole.copy(ch.pRest);
      if (cn.poleBiasLocal) {
        this.sPole.x += cn.poleBiasLocal.x;
        this.sPole.y += cn.poleBiasLocal.y;
        this.sPole.z += cn.poleBiasLocal.z;
      }

      // Shear-free axial accordion rail compression via lowerBone local translation
      const compress = clamp(cn.axialCompress ?? 1.0, 0.84, 1.0);
      const l1Eff = ch.l1 * compress;
      const l2Eff = ch.l2 * compress;
      ch.lowerBone.position.copy(ch.lowerRestLocalPos).multiplyScalar(compress);

      // 2-bone Law-of-Cosines IK solve
      this.sAT.subVectors(this.sTarget, ch.aRest);
      const rawDist = this.sAT.length();
      const minReach = Math.abs(l1Eff - l2Eff) + 0.03;
      const maxReach = l1Eff + l2Eff - 0.0005;
      const dist = clamp(rawDist, minReach, maxReach);

      if (rawDist > 1e-5) {
        this.sDirAT.copy(this.sAT).multiplyScalar(1 / rawDist);
      } else {
        this.sDirAT.copy(ch.upperRestDir);
      }

      // Project pole direction perpendicular to AT for stable bend plane
      this.sToPole.subVectors(this.sPole, ch.aRest);
      const poleProj = this.sToPole.dot(this.sDirAT);
      this.sBendDir.copy(this.sToPole).addScaledVector(this.sDirAT, -poleProj);
      if (this.sBendDir.lengthSq() < 1e-6) {
        const upProj = this.sFallbackUp.dot(this.sDirAT);
        this.sBendDir.copy(this.sFallbackUp).addScaledVector(this.sDirAT, -upProj);
        if (this.sBendDir.lengthSq() < 1e-6) {
          this.sBendDir.copy(this.sFallbackRight);
        }
      }
      this.sBendDir.normalize();

      const cosAlpha = clamp(
        (l1Eff * l1Eff + dist * dist - l2Eff * l2Eff) / (2 * l1Eff * dist),
        -1,
        1,
      );
      const sinAlpha = Math.sqrt(Math.max(0, 1 - cosAlpha * cosAlpha));

      // Solved knee joint B in car-local space
      this.sB
        .copy(ch.aRest)
        .addScaledVector(this.sDirAT, l1Eff * cosAlpha)
        .addScaledVector(this.sBendDir, l1Eff * sinAlpha);

      // Recompute clamped target on reach sphere so bone lengths stay exact
      this.sTarget.copy(ch.aRest).addScaledVector(this.sDirAT, dist);

      this.sUDirNew.subVectors(this.sB, ch.aRest).normalize();
      this.sLDirNew.subVectors(this.sTarget, this.sB).normalize();

      // Exact rest-relative delta quaternions in car-local space -> bone-local space
      this.sDeltaUpper.setFromUnitVectors(ch.upperRestDir, this.sUDirNew);
      this.sUpperCarQuatNew.copy(this.sDeltaUpper).multiply(ch.upperRestCarQuat);
      ch.upperBone.quaternion
        .copy(ch.upperParentInvCarQuatRest)
        .multiply(this.sUpperCarQuatNew);

      this.sDeltaLower.setFromUnitVectors(ch.lowerRestDir, this.sLDirNew);
      this.sLowerCarQuatNew.copy(this.sDeltaLower).multiply(ch.lowerRestCarQuat);
      this.sInvUpperCarQuatNew.copy(this.sUpperCarQuatNew).invert();
      ch.lowerBone.quaternion
        .copy(this.sInvUpperCarQuatNew)
        .multiply(this.sLowerCarQuatNew);

      // Keep exported CTRL_IK_* / POLE_IK_* bones tracking the solved deformation in Cabin_Rigid space
      if (ch.ctrlBone) {
        this.sCtrlDelta.copy(this.sDeform).applyQuaternion(ch.ctrlParentInvCarQuat);
        ch.ctrlBone.position.copy(ch.ctrlRestLocalPos).add(this.sCtrlDelta);
      }
      if (ch.poleBone) {
        this.sPoleDelta.set(
          cn.poleBiasLocal?.x ?? 0,
          cn.poleBiasLocal?.y ?? 0,
          cn.poleBiasLocal?.z ?? 0,
        );
        this.sPoleDelta.applyQuaternion(ch.poleParentInvCarQuat);
        ch.poleBone.position.copy(ch.poleRestLocalPos).add(this.sPoleDelta);
      }
    }
  }

  /**
   * Restores every bound IK bone to its exact exported rest transform.
   */
  public reset(): void {
    for (let i = 0; i < this.chains.length; i++) {
      this.restoreChainRest(this.chains[i]);
    }
  }
}
