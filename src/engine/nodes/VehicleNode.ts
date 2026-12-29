import * as THREE from 'three/webgpu';
import {
  Fn,
  dot,
  float,
  max,
  positionLocal,
  sign,
  smoothstep,
  uniform,
  vec3,
} from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { SceneNode } from '../core/SceneNode';
import {
  DEFAULT_TERRAIN_PARAMS,
  DEFAULT_VEHICLE_PARAMS,
  NodeType,
  SerializedNode,
  TerrainParams,
  VehiclePhysicsParams,
  VehicleTelemetry,
} from '../core/types';
import { DEFAULT_BMW_M4_GT3_PARAMS, BMW_M4_GT3_SPEC } from '../physics/BMWM4GT3Preset';
import { Quat as PhysQuat, Vec3 as PhysVec3, clamp } from '../physics/PhysicsMath';
import type {
  BoundaryCollisionResult,
  CrashNodeDeformState,
  GroundSample,
  ImpactEvent,
  ObstacleQueryFn,
  SurfaceType,
  VehicleInput,
  WheelRenderState,
} from '../physics/PhysicsTypes';
import { PHYSICS_HZ, VehicleController } from '../physics/VehicleController';
import { PROTOTYPE_TRACK_SPLINE } from '../track/TrackSpline';
import { sampleTerrainHeight } from './TerrainNode';
import { EngineLogger } from '../core/Logger';

interface BoneRestState {
  bone: THREE.Bone;
  restPos: THREE.Vector3;
  restQuat: THREE.Quaternion;
  carLocalPos: THREE.Vector3;
  damageAccum: number;
}

interface TireFlexUniforms {
  mesh: THREE.Mesh;
  material: THREE.MeshStandardNodeMaterial;
  pivot: THREE.Group;
  freeRadius: number;
  sideSign: number; // +1 left, -1 right
  uCenterLocal: THREE.UniformNode<'vec3', THREE.Vector3>;
  uDownLocal: THREE.UniformNode<'vec3', THREE.Vector3>;
  uSideLocal: THREE.UniformNode<'vec3', THREE.Vector3>;
  uLoadedRadiusM: THREE.UniformNode<'float', number>;
  uVertDeflectM: THREE.UniformNode<'float', number>;
  uLatFlexM: THREE.UniformNode<'float', number>;
}

interface WheelRig {
  name: 'FL' | 'FR' | 'RL' | 'RR';
  isFront: boolean;
  pivot: THREE.Group;
  spinPivot: THREE.Group;
  baseY: number;
  freeRadius: number;
  sideSign: number;
  restHubY: number | null;
  tireFlex: TireFlexUniforms | null;
}

interface RpmLedEntry {
  index: number;
  mat: THREE.MeshStandardMaterial;
  baseEmissive: number;
  color: THREE.Color;
}

const INTERIOR_PREFIXES = [
  'INT_',
  'DASH_',
  'STEER_',
  'BTN_',
  'LED_',
  'BELT_',
  'DISPLAY',
  'FUEL_LCD',
  'RACE_LOGIC',
  'AUX_LIGHT',
];

const STEER_NODE_NAMES = new Set([
  'INT_Steer001',
  'INT_Steer_Carbon_Forged001',
  'INT_DECALS002',
  'LED_STEER',
]);

const SURFACE_GRIP_SCALE: Record<SurfaceType, number> = {
  asphalt: 1.0,
  curb: 0.88,
  grass: 0.5,
  gravel: 0.56,
};

const WHEEL_DEFS: ReadonlyArray<{
  name: 'FL' | 'FR' | 'RL' | 'RR';
  isFront: boolean;
  sideSign: number;
  freeRadius: number;
  hub: [number, number, number];
  tyreName: string;
  spinNames: string[];
  caliperNames: string[];
}> = [
  {
    name: 'FL',
    isFront: true,
    sideSign: 1,
    freeRadius: BMW_M4_GT3_SPEC.frontFreeRadius,
    hub: [0.839, 0.343, 1.579],
    tyreName: 'EXT_TYRE_LF',
    spinNames: ['EXT_TYRE_LF', 'EXT_RIM_LF', 'EXT_DISC_LF'],
    caliperNames: ['EXT_CALIPPER_LF', 'EXT_DECALS_CALIPPER_LF'],
  },
  {
    name: 'FR',
    isFront: true,
    sideSign: -1,
    freeRadius: BMW_M4_GT3_SPEC.frontFreeRadius,
    hub: [-0.839, 0.343, 1.578],
    tyreName: 'EXT_TYRE_RF',
    spinNames: ['EXT_TYRE_RF', 'EXT_RIM_RF', 'EXT_DISC_RF'],
    caliperNames: ['EXT_CALIPPER_RF', 'EXT_DECALS_CALIPPER_RF'],
  },
  {
    name: 'RL',
    isFront: false,
    sideSign: 1,
    freeRadius: BMW_M4_GT3_SPEC.rearFreeRadius,
    hub: [0.84, 0.343, -1.338],
    tyreName: 'EXT_TYRE_LR',
    spinNames: ['EXT_TYRE_LR', 'EXT_RIM_LR', 'EXT_DISC_LR'],
    caliperNames: ['EXT_CALIPPER_LR', 'EXT_DECALS_CALIPPER_LR'],
  },
  {
    name: 'RR',
    isFront: false,
    sideSign: -1,
    freeRadius: BMW_M4_GT3_SPEC.rearFreeRadius,
    hub: [-0.84, 0.343, -1.339],
    tyreName: 'EXT_TYRE_RR',
    spinNames: ['EXT_TYRE_RR', 'EXT_RIM_RR', 'EXT_DISC_RR'],
    caliperNames: ['EXT_CALIPPER_RR', 'EXT_DECALS_CALIPPER_RR'],
  },
];

// Shared GLB template cache so PIE Stop/Restart and scene resets are instant
const glbCache = new Map<string, Promise<THREE.Group>>();
const sharedLoader = new GLTFLoader();

function loadGLBTemplate(url: string): Promise<THREE.Group> {
  const existing = glbCache.get(url);
  if (existing) return existing;

  const promise = new Promise<THREE.Group>((resolve, reject) => {
    sharedLoader.load(
      url,
      (gltf) => resolve(gltf.scene),
      undefined,
      (err) => {
        glbCache.delete(url);
        reject(err);
      },
    );
  });
  glbCache.set(url, promise);
  return promise;
}

/**
 * Trues an exported tire mesh's geometry so its spin axis is 0.000° parallel to local +X
 * and its radial center sits at (y=0, z=0), eliminating any baked Blender tilt/runout wobble
 * relative to the concentric rim.
 */
function trueTireGeometry(mesh: THREE.Mesh): void {
  const geo = mesh.geometry;
  if (!geo || geo.userData.__dinamikaTrued) return;
  const pos = geo.attributes.position as THREE.BufferAttribute | undefined;
  if (!pos || pos.count < 16) return;

  // Fit plane x = a*y + b*z + c on the outer tread shoulder ring (x > 0.13, r > 0.32)
  let mx = 0;
  let my = 0;
  let mz = 0;
  let count = 0;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    if (x > 0.13 && Math.hypot(y, z) > 0.32) {
      mx += x;
      my += y;
      mz += z;
      count++;
    }
  }

  if (count >= 12) {
    mx /= count;
    my /= count;
    mz /= count;
    let syy = 0;
    let szz = 0;
    let sxy = 0;
    let sxz = 0;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      if (x > 0.13 && Math.hypot(y, z) > 0.32) {
        const dx = x - mx;
        const dy = y - my;
        const dz = z - mz;
        syy += dy * dy;
        szz += dz * dz;
        sxy += dx * dy;
        sxz += dx * dz;
      }
    }
    if (syy > 1e-6 && szz > 1e-6) {
      const a = sxy / syy;
      const b = sxz / szz;
      const actualAxis = new THREE.Vector3(1, -a, -b).normalize();
      const targetAxis = new THREE.Vector3(1, 0, 0);
      const qTrue = new THREE.Quaternion().setFromUnitVectors(actualAxis, targetAxis);
      geo.applyQuaternion(qTrue);
    }
  }

  // Center radial (Y, Z) midpoint to exact (0, 0) so tire is dead-concentric with rim
  geo.computeBoundingBox();
  if (geo.boundingBox) {
    const c = new THREE.Vector3();
    geo.boundingBox.getCenter(c);
    if (Math.abs(c.y) > 1e-5 || Math.abs(c.z) > 1e-5) {
      geo.translate(0, -c.y, -c.z);
    }
  }

  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  geo.userData.__dinamikaTrued = true;
}

/**
 * Converts a GLTF MeshStandardMaterial into a WebGPU MeshStandardNodeMaterial while
 * preserving all baked PBR textures, scalars, and UV settings.
 */
function createTireFlexNodeMaterial(
  srcMat: THREE.Material,
  freeRadius: number,
): {
  material: THREE.MeshStandardNodeMaterial;
  uCenterLocal: THREE.UniformNode<'vec3', THREE.Vector3>;
  uDownLocal: THREE.UniformNode<'vec3', THREE.Vector3>;
  uSideLocal: THREE.UniformNode<'vec3', THREE.Vector3>;
  uLoadedRadiusM: THREE.UniformNode<'float', number>;
  uVertDeflectM: THREE.UniformNode<'float', number>;
  uLatFlexM: THREE.UniformNode<'float', number>;
} {
  const std = srcMat as THREE.MeshStandardMaterial;
  const mat = new THREE.MeshStandardNodeMaterial();
  mat.name = `${std.name || 'Tire'}_TSLFlex`;

  if (std.color) mat.color.copy(std.color);
  mat.roughness = std.roughness ?? 0.85;
  mat.metalness = std.metalness ?? 0.0;
  mat.envMapIntensity = std.envMapIntensity ?? 1.0;

  if (std.map) mat.map = std.map;
  if (std.normalMap) {
    mat.normalMap = std.normalMap;
    if (std.normalScale) mat.normalScale.copy(std.normalScale);
  }
  if (std.roughnessMap) mat.roughnessMap = std.roughnessMap;
  if (std.metalnessMap) mat.metalnessMap = std.metalnessMap;
  if (std.aoMap) {
    mat.aoMap = std.aoMap;
    mat.aoMapIntensity = std.aoMapIntensity ?? 1.0;
  }
  if (std.emissive) mat.emissive.copy(std.emissive);
  mat.emissiveIntensity = std.emissiveIntensity ?? 0.0;

  const uCenterLocal = uniform(new THREE.Vector3(0, 0, 0));
  const uDownLocal = uniform(new THREE.Vector3(0, -1, 0));
  const uSideLocal = uniform(new THREE.Vector3(1, 0, 0));
  const uLoadedRadiusM = uniform(freeRadius);
  const uVertDeflectM = uniform(0.0);
  const uLatFlexM = uniform(0.0);
  const uFreeR = float(freeRadius);
  // Strict rim-bead minimum radius (EXT_RIM_* lip = 0.2475m + 6.5mm bead-lock margin)
  const uRimR = float(0.254);

  // Physically accurate contact-patch flat-plane compression + volume-conserving sidewall bulge
  // + smooth lower-arc lateral carcass shear. All displacements strictly 0 at/inside rim bead.
  const applyTireFlex = Fn(() => {
    const rel = positionLocal.sub(uCenterLocal);
    const downProj = dot(rel, uDownLocal);
    const sideProj = dot(rel, uSideLocal);

    // Radial distance from wheel axle -> 0.0 at/inside rim bead so tire stays welded to rim
    const radialDist = rel.sub(uSideLocal.mul(sideProj)).length();
    const rimLockMask = smoothstep(uRimR, uFreeR.mul(0.92), radialDist);

    // 1. Flat-plane road contact patch flattening: push rubber reaching past loadedRadius flat onto road
    const roadExcess = max(float(0.0), downProj.sub(uLoadedRadiusM));
    const shoulderBlend = smoothstep(uLoadedRadiusM.sub(0.018), uLoadedRadiusM.add(0.008), downProj);
    const flatSquash = uDownLocal.mul(
      roadExcess.add(uVertDeflectM.mul(0.18).mul(shoulderBlend)).negate().mul(rimLockMask),
    );

    // 2. Volume-conserving outward sidewall belly bulge right above the flattened contact patch
    const sidewallMidMask = smoothstep(uRimR, uRimR.add(0.042), radialDist).mul(
      float(1.0).sub(smoothstep(uFreeR.sub(0.025), uFreeR, radialDist).mul(0.35)),
    );
    const lowerBellyArc = smoothstep(uRimR.mul(0.85), uLoadedRadiusM, downProj);
    const bulgeOutward = uSideLocal.mul(
      sign(sideProj).mul(uVertDeflectM.mul(0.62).mul(sidewallMidMask).mul(lowerBellyArc)),
    );

    // 3. Smooth wide-arc lateral carcass shear under cornering force Fy
    const lateralArc = smoothstep(float(0.05), uFreeR.mul(0.9), downProj).mul(rimLockMask);
    const lateralShear = uSideLocal.mul(uLatFlexM.mul(lateralArc));

    return positionLocal.add(flatSquash).add(bulgeOutward).add(lateralShear);
  });

  mat.positionNode = vec3(applyTireFlex());

  return {
    material: mat,
    uCenterLocal,
    uDownLocal,
    uSideLocal,
    uLoadedRadiusM,
    uVertDeflectM,
    uLatFlexM,
  };
}

/**
 * Playable BMW M4 GT3 VehicleNode powered by dinamika_car_2.glb (17-bone Chassis crash rig,
 * 4 independent double-wishbone wheel hubs, pure-TSL contact-patch tire flex shader,
 * steering wheel, brake/reverse lights, and cockpit RPM shift LEDs) driven by the
 * deterministic 360 Hz headless VehicleController.
 */
export class VehicleNode extends SceneNode {
  public readonly type: NodeType = 'vehicle';
  public params: VehiclePhysicsParams;
  public readonly controller: VehicleController;

  private readonly modelRoot = new THREE.Group();
  private readonly wheels: WheelRig[] = [];
  private steerPivot: THREE.Group | null = null;
  private steerBaseQuat: THREE.Quaternion | null = null;

  private readonly deformBones: BoneRestState[] = [];
  private readonly brakeMaterials: Array<{ mat: THREE.MeshStandardMaterial; baseEmissive: number }> = [];
  private readonly reverseMaterials: Array<{ mat: THREE.MeshStandardMaterial; baseEmissive: number }> = [];
  private readonly rpmLeds: RpmLedEntry[] = [];

  private terrainParamsProvider: () => TerrainParams;
  private loaded = false;
  private disposed = false;
  private ledBlinkPhase = 0;
  private latestTelemetry: VehicleTelemetry;
  private onLoadedCallback?: () => void;

  // Scratch math objects to avoid per-frame allocations
  private readonly sPivotInv = new THREE.Matrix4();
  private readonly sWorldToLocal = new THREE.Matrix4();
  private readonly sNormalMat = new THREE.Matrix3();
  private readonly sDownVec = new THREE.Vector3();
  private readonly sSideVec = new THREE.Vector3();
  private readonly sSteerQuat = new THREE.Quaternion();
  private readonly sCamberQuat = new THREE.Quaternion();
  private readonly sYAxis = new THREE.Vector3(0, 1, 0);
  private readonly sZAxis = new THREE.Vector3(0, 0, 1);

  constructor(
    name = 'Dinamika GT3',
    params: Partial<VehiclePhysicsParams> = {},
    id?: string,
    terrainParamsProvider: () => TerrainParams = () => DEFAULT_TERRAIN_PARAMS,
  ) {
    const root = new THREE.Group();
    root.name = name;
    super(name, root, id);

    this.terrainParamsProvider = terrainParamsProvider;
    this.params = { ...DEFAULT_VEHICLE_PARAMS, ...params };

    this.controller = new VehicleController(
      this.params,
      (wx, wz) => this.queryGround(wx, wz),
      (wx, wz) => this.queryBoundary(wx, wz),
    );

    this.modelRoot.name = 'VehicleModelRoot';
    this.object3D.add(this.modelRoot);

    this.latestTelemetry = this.controller.stepSubstep(0, {
      throttle: 0,
      brake: 0,
      steer: 0,
      handbrake: 0,
    }).telemetry;
    this.latestTelemetry.substepsPerSec = PHYSICS_HZ;

    void this.loadModel(this.params.modelUrl);
  }

  public get isLoaded(): boolean {
    return this.loaded;
  }

  public get telemetry(): VehicleTelemetry {
    return this.latestTelemetry;
  }

  public setOnLoaded(cb: () => void): void {
    this.onLoadedCallback = cb;
    if (this.loaded) cb();
  }

  public setTerrainParamsProvider(provider: () => TerrainParams): void {
    this.terrainParamsProvider = provider;
  }

  public setObstacleQuery(fn: ObstacleQueryFn | null): void {
    this.controller.setObstacleQuery(fn);
  }

  private sampleHeightAndSurface(x: number, z: number): { y: number; surface: SurfaceType } {
    const tParams = this.terrainParamsProvider();
    if (tParams.mode !== 'circuit') {
      const dist = Math.hypot(x, z);
      const surface: SurfaceType =
        dist <= tParams.padRadius ? 'asphalt' : dist <= tParams.padRadius + 12 ? 'gravel' : 'grass';
      return { y: sampleTerrainHeight(x, z, tParams), surface };
    }

    const spline = PROTOTYPE_TRACK_SPLINE;
    const prox = spline.queryTrackProximity(x, z);
    const halfW = spline.trackWidth * 0.5;
    const surface = spline.getSurfaceAt(x, z) as SurfaceType;

    if (prox.distance <= halfW + 0.4) {
      return { y: prox.surfaceY + 0.055, surface };
    }
    if (spline.isInsidePitPaddock(x, z, 0.5)) {
      return { y: 0.03, surface: 'asphalt' };
    }
    return { y: sampleTerrainHeight(x, z, tParams), surface };
  }

  private queryGround(worldX: number, worldZ: number): GroundSample {
    const center = this.sampleHeightAndSurface(worldX, worldZ);
    const eps = 0.35;
    const hPx = this.sampleHeightAndSurface(worldX + eps, worldZ).y;
    const hNx = this.sampleHeightAndSurface(worldX - eps, worldZ).y;
    const hPz = this.sampleHeightAndSurface(worldX, worldZ + eps).y;
    const hNz = this.sampleHeightAndSurface(worldX, worldZ - eps).y;

    const normal = new PhysVec3(hNx - hPx, 2 * eps, hNz - hPz).normalize();
    return {
      height: center.y,
      normal,
      surface: center.surface,
      gripScale: SURFACE_GRIP_SCALE[center.surface],
    };
  }

  private queryBoundary(worldX: number, worldZ: number): BoundaryCollisionResult | null {
    const tParams = this.terrainParamsProvider();
    if (tParams.mode !== 'circuit') {
      const dist = Math.hypot(worldX, worldZ);
      const limit = Math.min(tParams.size * 0.46, tParams.padRadius + 90);
      if (dist > limit && dist > 0.001) {
        const nx = -worldX / dist;
        const nz = -worldZ / dist;
        const pen = dist - limit;
        return {
          collided: true,
          pushWorldX: nx * pen,
          pushWorldZ: nz * pen,
          normalWorldX: nx,
          normalWorldZ: nz,
        };
      }
      return null;
    }

    const spline = PROTOTYPE_TRACK_SPLINE;
    const prox = spline.queryTrackProximity(worldX, worldZ);
    const halfW = spline.trackWidth * 0.5;
    const isOuterCorner =
      prox.signedLateral < 0 ? prox.sample.curvature > 0.0105 : prox.sample.curvature < -0.0105;
    const wallLimit = halfW + (isOuterCorner ? 7.4 : 2.65);

    const inPitZone =
      prox.signedLateral < 0 &&
      Math.abs(prox.sample.position.x) < 10 &&
      prox.sample.position.z > -58 &&
      prox.sample.position.z < 54;

    if (inPitZone) {
      const garageWallX = -21.2;
      if (worldX < garageWallX) {
        return {
          collided: true,
          pushWorldX: garageWallX - worldX,
          pushWorldZ: 0,
          normalWorldX: 1,
          normalWorldZ: 0,
        };
      }
      return null;
    }

    if (prox.distance > wallLimit) {
      const side = Math.sign(prox.signedLateral) || 1;
      const pen = prox.distance - wallLimit;
      const nx = -prox.sample.right.x * side;
      const nz = -prox.sample.right.z * side;
      return {
        collided: true,
        pushWorldX: nx * pen,
        pushWorldZ: nz * pen,
        normalWorldX: nx,
        normalWorldZ: nz,
      };
    }

    return null;
  }

  public syncSpawnFromTransform(): void {
    this.object3D.updateMatrixWorld(true);
    const p = this.object3D.position;
    const q = this.object3D.quaternion;
    this.controller.setSpawn(
      new PhysVec3(p.x, p.y, p.z),
      new PhysQuat(q.x, q.y, q.z, q.w),
    );
    this.controller.reset(
      new PhysVec3(p.x, p.y, p.z),
      new PhysQuat(q.x, q.y, q.z, q.w),
    );
    for (const w of this.wheels) w.restHubY = null;
  }

  private async loadModel(url: string): Promise<void> {
    EngineLogger.info('Vehicle', `Loading GT3 model "${url}"...`);
    try {
      const template = await loadGLBTemplate(url);
      if (this.disposed) return;

      this.modelRoot.clear();
      this.wheels.length = 0;
      this.deformBones.length = 0;
      this.brakeMaterials.length = 0;
      this.reverseMaterials.length = 0;
      this.rpmLeds.length = 0;

      const instance = template.parent ? template.clone(true) : template;
      this.modelRoot.add(instance);
      this.modelRoot.updateMatrixWorld(true);

      this.configureMeshesAndLights(instance);
      this.setupWheelRigs(instance);
      this.setupSteeringWheelRig(instance);
      this.setupDeformationBones(instance);

      this.tagObject3D();
      this.loaded = true;
      EngineLogger.info(
        'Vehicle',
        `Loaded "${url}" — ${this.wheels.length} wheel hubs (TSL flex), ${this.deformBones.length} deform bones, ${this.rpmLeds.length} RPM LEDs, steer rig: ${this.steerPivot ? 'OK' : 'none'}.`,
      );
      this.onLoadedCallback?.();
    } catch (err) {
      EngineLogger.error('Vehicle', `Failed to load "${url}"`, err);
    }
  }

  private configureMeshesAndLights(root: THREE.Object3D): void {
    const seenBrake = new Set<THREE.Material>();
    const seenReverse = new Set<THREE.Material>();

    root.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      const isInterior = INTERIOR_PREFIXES.some((p) => mesh.name.startsWith(p));

      mesh.castShadow = !isInterior;
      mesh.receiveShadow = true;

      if ((mesh as THREE.SkinnedMesh).isSkinnedMesh) {
        mesh.frustumCulled = false;
      }

      // Per-LED independent RPM shift bar material clones (LED_0 .. LED_9)
      const ledMatch = /^LED_(\d)$/.exec(mesh.name);
      if (ledMatch) {
        const idx = Number(ledMatch[1]);
        const srcMat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
        const cloned = (srcMat as THREE.MeshStandardMaterial).clone();
        const color =
          idx < 4 ? new THREE.Color('#22c55e') : idx < 7 ? new THREE.Color('#f59e0b') : new THREE.Color('#ef4444');
        cloned.emissive.copy(color);
        cloned.emissiveIntensity = 0.0;
        mesh.material = cloned;
        this.rpmLeds.push({ index: idx, mat: cloned, baseEmissive: 0, color });
        return;
      }

      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) {
        const std = m as THREE.MeshStandardMaterial;
        if (!std || !std.name) continue;

        if (std.name === 'MAT_TL_LED_RubyBright' || std.name === 'MAT_TL_LED_RubyMain') {
          if (!seenBrake.has(std)) {
            seenBrake.add(std);
            this.brakeMaterials.push({ mat: std, baseEmissive: std.emissiveIntensity ?? 1.0 });
          }
        } else if (std.name === 'MAT_TL_ReverseWhite') {
          if (!seenReverse.has(std)) {
            seenReverse.add(std);
            this.reverseMaterials.push({ mat: std, baseEmissive: std.emissiveIntensity ?? 0.0 });
          }
        }
      }
    });

    this.rpmLeds.sort((a, b) => a.index - b.index);
  }

  private setupWheelRigs(root: THREE.Object3D): void {
    this.modelRoot.updateMatrixWorld(true);

    for (const def of WHEEL_DEFS) {
      const pivot = new THREE.Group();
      pivot.name = `__WheelPivot_${def.name}__`;
      pivot.position.set(def.hub[0], def.hub[1], def.hub[2]);
      this.modelRoot.add(pivot);
      pivot.updateMatrixWorld(true);

      const spinPivot = new THREE.Group();
      spinPivot.name = `__SpinPivot_${def.name}__`;
      pivot.add(spinPivot);
      spinPivot.updateMatrixWorld(true);

      let tireFlex: TireFlexUniforms | null = null;

      for (const sName of def.spinNames) {
        const part = root.getObjectByName(sName);
        if (part) {
          spinPivot.attach(part);

          if (sName === def.tyreName && (part as THREE.Mesh).isMesh) {
            const tyreMesh = part as THREE.Mesh;
            const srcMat = Array.isArray(tyreMesh.material)
              ? tyreMesh.material[0]
              : tyreMesh.material;
            if (srcMat && tyreMesh.geometry) {
              trueTireGeometry(tyreMesh);
              const flex = createTireFlexNodeMaterial(srcMat, def.freeRadius);
              tyreMesh.geometry.computeBoundingBox();
              const center = new THREE.Vector3();
              if (tyreMesh.geometry.boundingBox) {
                tyreMesh.geometry.boundingBox.getCenter(center);
              }
              flex.uCenterLocal.value.copy(center);
              tyreMesh.material = flex.material;

              tireFlex = {
                mesh: tyreMesh,
                material: flex.material,
                pivot,
                freeRadius: def.freeRadius,
                sideSign: def.sideSign,
                uCenterLocal: flex.uCenterLocal,
                uDownLocal: flex.uDownLocal,
                uSideLocal: flex.uSideLocal,
                uLoadedRadiusM: flex.uLoadedRadiusM,
                uVertDeflectM: flex.uVertDeflectM,
                uLatFlexM: flex.uLatFlexM,
              };
            }
          }
        }
      }

      for (const cName of def.caliperNames) {
        const caliper = root.getObjectByName(cName);
        if (caliper) {
          pivot.attach(caliper);
        }
      }

      this.wheels.push({
        name: def.name,
        isFront: def.isFront,
        pivot,
        spinPivot,
        baseY: def.hub[1],
        freeRadius: def.freeRadius,
        sideSign: def.sideSign,
        restHubY: null,
        tireFlex,
      });
    }
  }

  private setupSteeringWheelRig(root: THREE.Object3D): void {
    const steerParts: THREE.Object3D[] = [];
    root.traverse((obj) => {
      if (STEER_NODE_NAMES.has(obj.name) || obj.name.startsWith('STEER_BTN_')) {
        steerParts.push(obj);
      }
    });
    if (steerParts.length === 0) return;

    const mainSteer = root.getObjectByName('INT_Steer001');
    const pivot = new THREE.Group();
    pivot.name = '__SteeringWheelPivot__';

    if (mainSteer) {
      const worldPos = new THREE.Vector3();
      const worldQuat = new THREE.Quaternion();
      const modelWorldQuat = new THREE.Quaternion();
      mainSteer.getWorldPosition(worldPos);
      mainSteer.getWorldQuaternion(worldQuat);
      this.modelRoot.getWorldQuaternion(modelWorldQuat);
      this.modelRoot.worldToLocal(worldPos);
      pivot.position.copy(worldPos);
      pivot.quaternion.copy(modelWorldQuat.invert().multiply(worldQuat));
    } else {
      pivot.position.set(0.309, 0.771, 0.088);
    }

    this.modelRoot.add(pivot);
    pivot.updateMatrixWorld(true);

    for (const part of steerParts) {
      pivot.attach(part);
    }

    this.steerPivot = pivot;
    this.steerBaseQuat = pivot.quaternion.clone();
  }

  private setupDeformationBones(root: THREE.Object3D): void {
    const boneSet = new Set<THREE.Bone>();
    root.traverse((obj) => {
      if ((obj as THREE.SkinnedMesh).isSkinnedMesh) {
        const skinned = obj as THREE.SkinnedMesh;
        if (skinned.skeleton) {
          for (const b of skinned.skeleton.bones) boneSet.add(b);
        }
      }
    });

    this.modelRoot.updateMatrixWorld(true);
    const invModel = new THREE.Matrix4().copy(this.modelRoot.matrixWorld).invert();

    for (const bone of boneSet) {
      const worldPos = new THREE.Vector3();
      bone.getWorldPosition(worldPos);
      const carLocalPos = worldPos.applyMatrix4(invModel);
      this.deformBones.push({
        bone,
        restPos: bone.position.clone(),
        restQuat: bone.quaternion.clone(),
        carLocalPos,
        damageAccum: 0,
      });
    }
  }

  public applyImpactDeformation(impact: ImpactEvent): void {
    if (!this.params.damageEnabled || this.deformBones.length === 0) return;

    const pushAmount = impact.intensity * 0.24;
    const influenceRadius = 1.65;
    const impPt = new THREE.Vector3(impact.localPoint.x, impact.localPoint.y, impact.localPoint.z);
    const impNorm = new THREE.Vector3(impact.localNormal.x, impact.localNormal.y, impact.localNormal.z);

    for (const entry of this.deformBones) {
      const dist = entry.carLocalPos.distanceTo(impPt);
      if (dist > influenceRadius) continue;

      const falloff = Math.pow(1 - dist / influenceRadius, 1.5);
      const step = pushAmount * falloff;
      entry.damageAccum = Math.min(0.42, entry.damageAccum + step);

      const parent = entry.bone.parent;
      if (parent) {
        const localOffset = impNorm.clone().multiplyScalar(step * 0.85);
        const parentQuat = new THREE.Quaternion();
        parent.getWorldQuaternion(parentQuat);
        const nodeQuat = new THREE.Quaternion();
        this.object3D.getWorldQuaternion(nodeQuat);
        const invRel = parentQuat.clone().invert().multiply(nodeQuat);
        localOffset.applyQuaternion(invRel);
        entry.bone.position.add(localOffset);

        const twistAxis = new THREE.Vector3(
          Math.sin(dist * 7.3),
          Math.cos(dist * 5.1),
          0.3,
        ).normalize();
        const twist = new THREE.Quaternion().setFromAxisAngle(twistAxis, step * 0.55);
        entry.bone.quaternion.multiply(twist);
      }
    }
  }

  /**
   * Drives the 17-bone Chassis deformation rig continuously from the 10-node
   * hybrid soft-body crash cage (plastic crush + elastic rebound).
   */
  public syncSoftBodySkeleton(crashNodes: CrashNodeDeformState[]): void {
    if (!this.params.damageEnabled || this.deformBones.length === 0 || crashNodes.length === 0) {
      return;
    }

    let anyDeform = false;
    for (let i = 0; i < crashNodes.length; i++) {
      const d = crashNodes[i].deformLocal;
      if (d.x * d.x + d.y * d.y + d.z * d.z > 1e-6) {
        anyDeform = true;
        break;
      }
    }
    if (!anyDeform) return;

    const cgOffsetY = this.params.cgHeight;
    const boneDisp = new THREE.Vector3();
    const tmpParentQ = new THREE.Quaternion();
    const tmpNodeQ = new THREE.Quaternion();
    this.object3D.getWorldQuaternion(tmpNodeQ);

    for (const entry of this.deformBones) {
      let weightSum = 0;
      boneDisp.set(0, 0, 0);

      for (let i = 0; i < crashNodes.length; i++) {
        const cn = crashNodes[i];
        const dx = entry.carLocalPos.x - cn.restLocal.x;
        const dy = entry.carLocalPos.y - (cn.restLocal.y + cgOffsetY);
        const dz = entry.carLocalPos.z - cn.restLocal.z;
        const distSq = dx * dx + dy * dy + dz * dz;
        const w = 1 / (0.18 + distSq * 1.4);
        boneDisp.x += cn.deformLocal.x * w;
        boneDisp.y += cn.deformLocal.y * w;
        boneDisp.z += cn.deformLocal.z * w;
        weightSum += w;
      }

      if (weightSum > 1e-5) {
        boneDisp.multiplyScalar(1 / weightSum);
      }

      // Clamp visual bone travel to prevent extreme inside-out mesh tearing
      const dispLen = boneDisp.length();
      if (dispLen > 0.42) {
        boneDisp.multiplyScalar(0.42 / dispLen);
      }

      const parent = entry.bone.parent;
      if (parent) {
        parent.getWorldQuaternion(tmpParentQ);
        const invRel = tmpParentQ.invert().multiply(tmpNodeQ);
        boneDisp.applyQuaternion(invRel);
      }

      entry.bone.position.copy(entry.restPos).add(boneDisp);

      if (dispLen > 0.008) {
        const twistAxis = new THREE.Vector3(
          boneDisp.z,
          boneDisp.x * 0.5,
          -boneDisp.x,
        ).normalize();
        const twist = new THREE.Quaternion().setFromAxisAngle(twistAxis, dispLen * 0.65);
        entry.bone.quaternion.copy(entry.restQuat).multiply(twist);
      } else {
        entry.bone.quaternion.copy(entry.restQuat);
      }
    }
  }

  public resetDamage(): void {
    for (const entry of this.deformBones) {
      entry.bone.position.copy(entry.restPos);
      entry.bone.quaternion.copy(entry.restQuat);
      entry.damageAccum = 0;
    }
  }

  public resetPhysicsAndDamage(): void {
    this.controller.reset();
    this.resetDamage();
    this.updateLights(false, false);
    this.updateRpmLeds(BMW_M4_GT3_SPEC.idleRpm, BMW_M4_GT3_SPEC.redlineRpm, 0);
    for (const w of this.wheels) w.restHubY = null;

    const out = this.controller.stepSubstep(0.0001, {
      throttle: 0,
      brake: 0,
      steer: 0,
      handbrake: 0,
    });
    this.object3D.position.set(out.position.x, out.position.y, out.position.z);
    this.object3D.quaternion.set(
      out.orientation.x,
      out.orientation.y,
      out.orientation.z,
      out.orientation.w,
    );
    this.object3D.updateMatrixWorld(true);
    this.applyWheelAndSteerVisuals(out.wheels, 0);
    this.latestTelemetry = out.telemetry;
  }

  /**
   * Drives the deterministic 360 Hz physics accumulator for this rendered frame,
   * interpolates the pose, syncs suspension/camber/steer/TSL tire flex shaders,
   * and fires bone deformation on guardrail/pit-wall impacts.
   */
  public updateFrame(frameDt: number, input: VehicleInput): VehicleTelemetry {
    const out = this.controller.stepFrame(frameDt, input);

    this.object3D.position.set(out.position.x, out.position.y, out.position.z);
    this.object3D.quaternion.set(
      out.orientation.x,
      out.orientation.y,
      out.orientation.z,
      out.orientation.w,
    );
    this.object3D.updateMatrixWorld(true);

    this.applyWheelAndSteerVisuals(out.wheels, out.steerAngleRad);
    this.updateLights(out.brakeLightActive, out.reverseLightActive);
    this.updateRpmLeds(out.telemetry.rpm, out.telemetry.maxRpm, frameDt);

    // Continuously flow the 17-bone Chassis rig with the live soft-body crash cage
    if (out.crashNodes && out.crashNodes.length > 0) {
      this.syncSoftBodySkeleton(out.crashNodes);
    }

    this.latestTelemetry = out.telemetry;
    return out.telemetry;
  }

  private applyWheelAndSteerVisuals(
    wheelStates: [WheelRenderState, WheelRenderState, WheelRenderState, WheelRenderState],
    steerAngleRad: number,
  ): void {
    for (let i = 0; i < this.wheels.length; i++) {
      const w = this.wheels[i];
      const st = wheelStates[i];

      if (w.restHubY === null) {
        w.restHubY = st.hubLocalPos.y;
      }
      const deltaY = clamp(st.hubLocalPos.y - w.restHubY, -0.09, 0.09);
      // Seat wheel hub at live loadedRadius so flattened contact patch kisses the asphalt flush (zero air gap!)
      const loadedR = clamp(st.loadedRadiusM, w.freeRadius - 0.042, w.freeRadius);
      const deflectM = Math.max(0, w.freeRadius - loadedR);
      w.pivot.position.y = loadedR + deltaY;

      // Apply steering + dynamic camber cleanly in wheel hub space
      this.sSteerQuat.setFromAxisAngle(this.sYAxis, w.isFront ? st.steerAngleRad : st.steerAngleRad * 0.5);
      this.sCamberQuat.setFromAxisAngle(this.sZAxis, clamp(st.camberRad, -0.14, 0.14));
      w.pivot.quaternion.copy(this.sSteerQuat).multiply(this.sCamberQuat);

      // Forward +Z, left +X -> positive X rotation rolls the top forward toward +Z
      w.spinPivot.rotation.x = st.spinAngleRad;

      // Update pure-TSL contact-patch tire flex uniforms
      if (w.tireFlex) {
        this.modelRoot.updateMatrixWorld(false);
        w.pivot.updateMatrixWorld(false);
        w.spinPivot.updateMatrixWorld(false);
        w.tireFlex.mesh.updateMatrixWorld(false);

        // Compute true road-vertical down vector from modelRoot (NOT tilted by camber!) so contact patch sits level on asphalt
        this.sPivotInv.copy(this.modelRoot.matrixWorld).invert();
        this.sWorldToLocal
          .copy(w.tireFlex.mesh.matrixWorld)
          .premultiply(this.sPivotInv)
          .invert();
        this.sDownVec.set(0, -1, 0).transformDirection(this.sWorldToLocal).normalize();

        // Compute wheel-axle +X left vector from pivot space for sidewall bulge & lateral shear
        this.sPivotInv.copy(w.pivot.matrixWorld).invert();
        this.sWorldToLocal
          .copy(w.tireFlex.mesh.matrixWorld)
          .premultiply(this.sPivotInv)
          .invert();
        this.sSideVec.set(1, 0, 0).transformDirection(this.sWorldToLocal).normalize();

        w.tireFlex.uDownLocal.value.copy(this.sDownVec);
        w.tireFlex.uSideLocal.value.copy(this.sSideVec);
        w.tireFlex.uLoadedRadiusM.value = loadedR;
        // Light low-pass smoothing on visual flex uniforms prevents high-frequency micro-shimmer
        const targetVert = clamp(deflectM, 0, 0.042);
        const targetLat = clamp(st.lateralFlexNorm, -1, 1) * 0.026;
        w.tireFlex.uVertDeflectM.value += (targetVert - w.tireFlex.uVertDeflectM.value) * 0.35;
        w.tireFlex.uLatFlexM.value += (targetLat - w.tireFlex.uLatFlexM.value) * 0.35;
      }
    }

    if (this.steerPivot && this.steerBaseQuat) {
      // In Blender's +96.4° X exported steering orientation, local +Y points along the column shaft (+Z)
      const qTurn = new THREE.Quaternion().setFromAxisAngle(
        this.sYAxis,
        -steerAngleRad * 11.5,
      );
      this.steerPivot.quaternion.copy(this.steerBaseQuat).multiply(qTurn);
    }
  }

  private updateLights(braking: boolean, reversing: boolean): void {
    for (const b of this.brakeMaterials) {
      b.mat.emissiveIntensity = braking ? Math.max(4.5, b.baseEmissive * 3.6) : b.baseEmissive;
    }
    for (const r of this.reverseMaterials) {
      r.mat.emissiveIntensity = reversing ? 3.5 : 0.0;
    }
  }

  private updateRpmLeds(rpm: number, maxRpm: number, dt: number): void {
    if (this.rpmLeds.length === 0) return;
    const norm = (rpm - maxRpm * 0.72) / (maxRpm * 0.24);
    const flashing = rpm >= maxRpm * 0.945;
    if (flashing) {
      this.ledBlinkPhase += dt * 22;
    } else {
      this.ledBlinkPhase = 0;
    }
    const blinkOn = !flashing || Math.sin(this.ledBlinkPhase) > 0;
    const count = this.rpmLeds.length;
    for (let i = 0; i < count; i++) {
      const threshold = i / Math.max(1, count - 1);
      const lit = norm >= threshold && blinkOn;
      this.rpmLeds[i].mat.emissiveIntensity = lit ? 4.2 : 0.0;
    }
  }

  public updateParams(patch: Partial<VehiclePhysicsParams>): void {
    this.params = { ...this.params, ...patch };
    this.controller.updateParams(patch);
  }

  public resetToFactoryBMWM4GT3(): void {
    this.params = {
      ...DEFAULT_BMW_M4_GT3_PARAMS,
      modelUrl: this.params.modelUrl,
    };
    this.controller.updateParams(this.params);
    this.resetPhysicsAndDamage();
  }

  public override serialize(): SerializedNode {
    const base = this.serializeBase();
    base.vehicle = { ...this.params };
    return base;
  }

  public override dispose(): void {
    this.disposed = true;
    for (const w of this.wheels) {
      w.tireFlex?.material?.dispose();
    }
    for (const led of this.rpmLeds) {
      led.mat.dispose();
    }
    super.dispose();
  }
}
