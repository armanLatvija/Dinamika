import * as THREE from 'three/webgpu';
import {
  Fn,
  abs,
  cameraProjectionMatrix,
  color,
  dot,
  float,
  max,
  mix,
  mrt,
  normalView,
  positionLocal,
  positionView,
  positionViewDirection,
  positionWorld,
  pow,
  sign,
  smoothstep,
  texture,
  uniform,
  uv,
  vec3,
  vec4,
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
import { CrashIKSolver } from '../physics/CrashIKSolver';
import { PROTOTYPE_TRACK_SPLINE } from '../track/TrackSpline';
import { ACTIVE_TRACK_RUBBER_SYSTEM } from '../track/DynamicTrackRubberSystem';
import { sampleTerrainHeight } from './TerrainNode';
import { sampleProvingGroundSurface } from '../terrain/ProvingGroundLayout';
import { ACTIVE_RUT_SYSTEM } from '../terrain/SoftSurfaceRutSystem';
import { sampleSurfaceMicroRoughness } from '../physics/SurfacePhysics';
import { EngineLogger } from '../core/Logger';

interface BoneRestState {
  bone: THREE.Bone;
  restPos: THREE.Vector3;
  restQuat: THREE.Quaternion;
  carLocalPos: THREE.Vector3;
  damageAccum: number;
}

export interface WheelBlurKinematics {
  hubViewPos: THREE.Vector3;
  axisView: THREE.Vector3;
  omegaRadS: number;
  freeRadius: number;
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
  uTempInnerCol: THREE.UniformNode<'color', THREE.Color>;
  uTempMidCol: THREE.UniformNode<'color', THREE.Color>;
  uTempOuterCol: THREE.UniformNode<'color', THREE.Color>;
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
  uPrevClipFromCurrView: THREE.UniformNode<'mat4', THREE.Matrix4>;
  prevPivotInView: THREE.Matrix4;
  hasPrevPivotInView: boolean;
  extraDisposables: Array<{ dispose: () => void }>;
}

interface RpmLedEntry {
  index: number;
  mat: THREE.MeshStandardNodeMaterial;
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

const HEADLIGHT_EMISSIVE_MAT_NAMES = new Set([
  'MAT_HL_LEDCore',
  'MAT_DA_DRL_White',
  'MAT_HL_LaserBlue',
  'MAT_HL_AmberMarker',
  'MAT_DA_Foglight_Endurance',
]);

const TAILLIGHT_EMISSIVE_MAT_NAMES = new Set([
  'MAT_TL_LED_RubyMain',
  'MAT_TL_LED_RubyBright',
]);

const SURFACE_GRIP_SCALE: Record<SurfaceType, number> = {
  asphalt: 1.0,
  curb: 0.88,
  grass: 0.54,
  gravel: 0.64,
  sand: 0.50,
  mud: 0.40,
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
const GLB_CHUNK_BYTES = 8 * 1024 * 1024; // 8 MiB per request (well under 32 MiB proxy limits)

function buildChunkUrl(url: string, start: number, end: number): string {
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}chunkStart=${start}&chunkEnd=${end}`;
}

function parseTotalSizeFromHeaders(res: Response): number | null {
  const totalHeader = res.headers.get('X-Total-Size');
  if (totalHeader) {
    const parsed = Number(totalHeader);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  const contentRange = res.headers.get('Content-Range');
  if (contentRange) {
    const match = /\/(\d+)$/.exec(contentRange);
    if (match) {
      const parsed = Number(match[1]);
      if (Number.isFinite(parsed) && parsed > 0) return parsed;
    }
  }
  return null;
}

async function fetchGLBArrayBuffer(url: string): Promise<ArrayBuffer> {
  const firstEnd = GLB_CHUNK_BYTES - 1;
  const firstRes = await fetch(buildChunkUrl(url, 0, firstEnd), {
    headers: { Range: `bytes=0-${firstEnd}` },
  });
  if (!firstRes.ok) {
    throw new Error(`Failed to fetch "${url}" (HTTP ${firstRes.status})`);
  }

  const totalSize = parseTotalSizeFromHeaders(firstRes);
  const firstBytes = new Uint8Array(await firstRes.arrayBuffer());

  if (!totalSize || firstBytes.byteLength >= totalSize) {
    return firstBytes.buffer.slice(firstBytes.byteOffset, firstBytes.byteOffset + firstBytes.byteLength);
  }

  const full = new Uint8Array(totalSize);
  full.set(firstBytes, 0);

  const ranges: Array<{ start: number; end: number }> = [];
  for (let offset = firstBytes.byteLength; offset < totalSize; offset += GLB_CHUNK_BYTES) {
    ranges.push({
      start: offset,
      end: Math.min(offset + GLB_CHUNK_BYTES - 1, totalSize - 1),
    });
  }

  await Promise.all(
    ranges.map(async ({ start, end }) => {
      const res = await fetch(buildChunkUrl(url, start, end), {
        headers: { Range: `bytes=${start}-${end}` },
      });
      if (!res.ok) {
        throw new Error(`Failed to fetch chunk ${start}-${end} of "${url}" (HTTP ${res.status})`);
      }
      const bytes = new Uint8Array(await res.arrayBuffer());
      full.set(bytes, start);
    }),
  );

  return full.buffer;
}

function loadGLBTemplate(url: string): Promise<THREE.Group> {
  const existing = glbCache.get(url);
  if (existing) return existing;

  const basePath = url.slice(0, url.lastIndexOf('/') + 1);
  const promise = fetchGLBArrayBuffer(url)
    .then(
      (buffer) =>
        new Promise<THREE.Group>((resolve, reject) => {
          sharedLoader.parse(
            buffer,
            basePath,
            (gltf) => resolve(gltf.scene),
            (err) => reject(err),
          );
        }),
    )
    .catch((err) => {
      glbCache.delete(url);
      throw err;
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

// Solid interior/exterior materials that Blender exported with alphaMode=BLEND (depthWrite=false).
// Restoring opaque depthWrite ensures cockpit surfaces write exact close-range depth (0.4..0.9m)
// instead of leaving distant road depth behind them.
const SOLID_OPAQUE_MAT_NAMES = new Set([
  'INT_Alcantra',
  'INT_Banner',
  'BELT_Schroth',
  'MIRROR',
  'RACE_LOGIC',
  'FUEL_LCD',
  'LED_RPM',
  'LED_STEER_0',
  'INT_LED',
  'LUMI',
  'BTN_STTER',
  'INT_Details_2',
  'AUX_LIGHT',
  'EXT_Radiator',
  'EXT_Disc',
  'MAT_DA_Foglight_Endurance',
]);

// Alpha-cutout decal/grille materials: keep alpha edges while writing exact depth on visible texels.
const ALPHA_CUTOUT_MAT_NAMES = new Set([
  'INT_DECALS',
  'EXT_Decals',
  'EXT_Grid',
  'EXT_EXAUTOR',
  'NUMBERPLATE_2018_EMISSIVE_PRO',
]);

// Truly transparent glass materials: keep transparent + depthWrite=false, and emit velocity.w=0
// so WebGPU MaterialBlending on the velocity MRT preserves 100% of the fast road velocity behind glass.
const GLASS_MAT_NAMES = new Set([
  'EXT_Windows',
  'INT_Windows',
  'INT_Windshield',
  'Material.001',
  'Material.002',
  'MAT_HL_ProjectorLens',
  'TRANSPARENTE',
]);

/**
 * Builds an exact per-pixel NDC velocity MRT output directly in Camera View Space:
 *   currClip = cameraProjectionMatrix * vec4(positionView, 1.0)
 *   prevClip = uPrevClipFromCurrView  * vec4(positionView, 1.0)
 * Because (prevView * prevObjWorld) * inv(currView * currObjWorld) is computed on CPU in float64,
 * large world coordinates cancel out completely before hitting the GPU:
 *  - Locked cameras (cockpit/chase/hood/wheel) emit exact 0.000000 velocity at any speed/distance
 *  - Head look, camera shake, steering wheel spin, and trackside flybys emit exact physical velocity
 *  - Spinning wheel meshes write hub translational velocity in .xy + wheel ID (1..4) in .z + 1.0 in .w
 */
function createViewSpaceVelocityMRT(
  uPrevClipFromCurrView: THREE.UniformNode<'mat4', THREE.Matrix4>,
  wheelIdTag: number,
  isSpinningWheel: number,
) {
  const velNode = Fn(() => {
    const vp4 = vec4(positionView, 1.0);
    const currClip = cameraProjectionMatrix.mul(vp4);
    const prevClip = uPrevClipFromCurrView.mul(vp4);
    const currW = currClip.w.lessThan(0.0).select(float(-1.0), float(1.0)).mul(max(abs(currClip.w), float(1e-4)));
    const prevW = prevClip.w.lessThan(0.0).select(float(-1.0), float(1.0)).mul(max(abs(prevClip.w), float(1e-4)));
    const currNdc = currClip.xy.div(currW);
    const prevNdc = prevClip.xy.div(prevW);
    return vec4(currNdc.sub(prevNdc), float(wheelIdTag), float(isSpinningWheel));
  })();
  return mrt({ velocity: velNode });
}

/**
 * Transparent glass MRT: writes .w = 0.0 so MaterialBlending on the velocity attachment
 * multiplies dst by (1 - 0) = 1.0 and leaves the fast-moving road velocity behind the windshield untouched.
 */
function createGlassPassThroughVelocityMRT() {
  return mrt({ velocity: vec4(0.0, 0.0, 0.0, 0.0) });
}

/**
 * Upgrades any GLTF MeshPhysicalMaterial or MeshStandardMaterial to its WebGPU
 * NodeMaterial equivalent while preserving 100% of PBR properties (clearcoat,
 * car-flake normal maps, sheen, specular, anisotropy, IOR, emissive, alpha, maps).
 */
function upgradeToNodeMaterial(srcMat: THREE.Material): THREE.MeshStandardNodeMaterial {
  const isPhysical = (srcMat as THREE.MeshPhysicalMaterial).isMeshPhysicalMaterial;
  const nodeMat = isPhysical
    ? new THREE.MeshPhysicalNodeMaterial()
    : new THREE.MeshStandardNodeMaterial();

  const srcRecord = srcMat as unknown as Record<string, unknown>;
  const dstRecord = nodeMat as unknown as Record<string, unknown>;
  for (const key in srcRecord) {
    if (
      key === 'type' ||
      key === 'uuid' ||
      key === 'version' ||
      key === 'mrtNode' ||
      key === 'positionNode' ||
      key === 'isNodeMaterial' ||
      key === 'isMeshStandardNodeMaterial' ||
      key === 'isMeshPhysicalNodeMaterial'
    ) {
      continue;
    }
    if (Object.prototype.hasOwnProperty.call(srcRecord, key)) {
      dstRecord[key] = srcRecord[key];
    }
  }
  return nodeMat;
}

/**
 * Converts a GLTF tire material into a WebGPU MeshStandardNodeMaterial with live TSL
 * contact-patch flattening/sidewall flex and exact wheel-hub velocity + wheel-ID MRT tagging
 * for true 3D Rodrigues rotational shutter blur.
 */
function tempCToThermalColor(tempC: number, out: THREE.Color): THREE.Color {
  if (tempC < 55) return out.set('#2563eb'); // cold blue
  if (tempC < 72) return out.set('#06b6d4'); // warming cyan
  if (tempC <= 96) return out.set('#22c55e'); // optimal green
  if (tempC <= 108) return out.set('#f59e0b'); // hot amber
  return out.set('#ef4444'); // blistering red
}

function createTireFlexNodeMaterial(
  srcMat: THREE.Material,
  freeRadius: number,
  uPrevClipFromCurrView: THREE.UniformNode<'mat4', THREE.Matrix4>,
  wheelIdTag: number,
  sideSign: number,
): {
  material: THREE.MeshStandardNodeMaterial;
  uCenterLocal: THREE.UniformNode<'vec3', THREE.Vector3>;
  uDownLocal: THREE.UniformNode<'vec3', THREE.Vector3>;
  uSideLocal: THREE.UniformNode<'vec3', THREE.Vector3>;
  uLoadedRadiusM: THREE.UniformNode<'float', number>;
  uVertDeflectM: THREE.UniformNode<'float', number>;
  uLatFlexM: THREE.UniformNode<'float', number>;
  uTempInnerCol: THREE.UniformNode<'color', THREE.Color>;
  uTempMidCol: THREE.UniformNode<'color', THREE.Color>;
  uTempOuterCol: THREE.UniformNode<'color', THREE.Color>;
} {
  const mat = upgradeToNodeMaterial(srcMat);
  mat.name = `${srcMat.name || 'Tire'}_TSLFlex`;
  mat.transparent = false;
  mat.depthWrite = true;
  mat.mrtNode = createViewSpaceVelocityMRT(uPrevClipFromCurrView, wheelIdTag, 1.0);

  const uCenterLocal = uniform(new THREE.Vector3(0, 0, 0));
  const uDownLocal = uniform(new THREE.Vector3(0, -1, 0));
  const uSideLocal = uniform(new THREE.Vector3(1, 0, 0));
  const uLoadedRadiusM = uniform(freeRadius);
  const uVertDeflectM = uniform(0.0);
  const uLatFlexM = uniform(0.0);
  const uTempInnerCol = uniform(new THREE.Color('#22c55e'));
  const uTempMidCol = uniform(new THREE.Color('#22c55e'));
  const uTempOuterCol = uniform(new THREE.Color('#22c55e'));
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

  // Visual-only 3-zone IMO (Inner / Middle / Outer) tire temperature overlay shown when Thermal Map (H) is active.
  // Keeps the original tire PBR texture intact underneath — zero material swap.
  const debugMask = ACTIVE_TRACK_RUBBER_SYSTEM.uDebugOverlay;
  const stdSrc = srcMat as THREE.MeshStandardMaterial;
  const srcCol = stdSrc.color ? stdSrc.color.clone() : new THREE.Color('#1c1f24');
  const baseTireCol = stdSrc.map
    ? texture(stdSrc.map, uv()).rgb.mul(color(srcCol))
    : color(srcCol);
  const relEm = positionLocal.sub(uCenterLocal);
  const sideEm = dot(relEm, uSideLocal).mul(float(sideSign)); // negative = inner shoulder, positive = outer shoulder
  const tInnerToMid = smoothstep(float(-0.11), float(0.0), sideEm);
  const tMidToOuter = smoothstep(float(0.0), float(0.11), sideEm);
  const imoCol = mix(mix(uTempInnerCol, uTempMidCol, tInnerToMid), uTempOuterCol, tMidToOuter);
  mat.colorNode = mix(baseTireCol, baseTireCol.mul(0.42), debugMask);
  mat.emissiveNode = imoCol.mul(debugMask.mul(0.86));
  mat.roughnessNode = mix(float(stdSrc.roughness ?? 0.85), float(0.95), debugMask);
  mat.metalnessNode = mix(float(stdSrc.metalness ?? 0.0), float(0.0), debugMask);

  return {
    material: mat,
    uCenterLocal,
    uDownLocal,
    uSideLocal,
    uLoadedRadiusM,
    uVertDeflectM,
    uLatFlexM,
    uTempInnerCol,
    uTempMidCol,
    uTempOuterCol,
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
  private readonly crashIK = new CrashIKSolver();
  private readonly brakeMaterials: Array<{ mat: THREE.MeshStandardMaterial; baseEmissive: number }> = [];
  private readonly reverseMaterials: Array<{ mat: THREE.MeshStandardMaterial; baseEmissive: number }> = [];
  private readonly headlightSpots: THREE.SpotLight[] = [];
  private readonly uHeadlightEmissive = uniform(1.0);
  private readonly uTailEmissive = uniform(2.4);
  private readonly uReverseEmissive = uniform(0.0);
  private headlightsEnabled = true;
  private rubberDebugActive = false;
  private readonly rpmLeds: RpmLedEntry[] = [];
  private readonly chassisNodeMaterials: THREE.Material[] = [];

  private terrainParamsProvider: () => TerrainParams;
  private loaded = false;
  private disposed = false;
  private ledBlinkPhase = 0;
  private latestTelemetry: VehicleTelemetry;
  private onLoadedCallback?: () => void;

  // Exact camera-relative View-Space previous-frame matrices (float64 CPU -> zero drift)
  private readonly uChassisPrevClipFromCurrView = uniform(new THREE.Matrix4());
  private readonly uSteerPrevClipFromCurrView = uniform(new THREE.Matrix4());
  private readonly prevCamProj = new THREE.Matrix4();
  private readonly prevChassisInView = new THREE.Matrix4();
  private readonly prevSteerInView = new THREE.Matrix4();
  private hasPrevChassisInView = false;
  private hasPrevSteerInView = false;
  private readonly wheelBlurKinematics: WheelBlurKinematics[] = [0, 1, 2, 3].map(() => ({
    hubViewPos: new THREE.Vector3(),
    axisView: new THREE.Vector3(1, 0, 0),
    omegaRadS: 0,
    freeRadius: 0.346,
  }));

  // Scratch math objects to avoid per-frame allocations
  private readonly sPivotInv = new THREE.Matrix4();
  private readonly sWorldToLocal = new THREE.Matrix4();
  private readonly sCurrInView = new THREE.Matrix4();
  private readonly sTmpMat = new THREE.Matrix4();
  private readonly sDownVec = new THREE.Vector3();
  private readonly sSideVec = new THREE.Vector3();
  private readonly sHubWorldPos = new THREE.Vector3();
  private readonly sAxisWorld = new THREE.Vector3();
  private readonly sSteerQuat = new THREE.Quaternion();
  private readonly sCamberQuat = new THREE.Quaternion();
  private readonly sYAxis = new THREE.Vector3(0, 1, 0);
  private readonly sZAxis = new THREE.Vector3(0, 0, 1);
  private lastVelocityCamera: THREE.Camera | null = null;

  private cloudShadowFactory: ((worldPos: ReturnType<typeof vec3>) => ReturnType<typeof float>) | null = null;
  private readonly allVehicleNodeMaterials = new Set<THREE.MeshStandardNodeMaterial>();
  private dynamicReflectionMap: THREE.Texture | null = null;
  private dynamicReflectionIntensity = 1.15;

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
    this.controller.setSoftSurfaceCarve((info) => {
      const mode = this.terrainParamsProvider().mode;
      if (mode !== 'proving_ground' && mode !== 'circuit') return 0;
      if (info.surface === 'asphalt' || info.surface === 'curb') return 0;
      return ACTIVE_RUT_SYSTEM.carveWheel({
        ...info,
        wheelId: info.wheelId
          ? `${this.id}:${info.wheelId}`
          : `${this.id}:${info.cornerIndex ?? 0}`,
      });
    });

    this.modelRoot.name = 'VehicleModelRoot';
    this.modelRoot.castShadow = true;
    this.object3D.castShadow = true;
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

  public attachCloudShadowFactory(
    factory: ((worldPos: ReturnType<typeof vec3>) => ReturnType<typeof float>) | null,
  ): void {
    this.cloudShadowFactory = factory;
    for (const mat of this.allVehicleNodeMaterials) {
      this.applyCloudShadowToMaterial(mat);
    }
  }

  /**
   * Binds (or clears) a live CubeCamera reflection probe texture onto all vehicle PBR materials
   * so clearcoat paint, glass, chrome, and rims reflect the dynamic world around the car.
   */
  public setDynamicReflectionMap(envMap: THREE.Texture | null, intensity = 1.15): void {
    this.dynamicReflectionMap = envMap;
    this.dynamicReflectionIntensity = intensity;
    for (const mat of this.allVehicleNodeMaterials) {
      if (mat.envMap !== envMap) {
        mat.envMap = envMap;
        mat.needsUpdate = true;
      }
      mat.envMapIntensity = envMap ? intensity : 1.0;
    }
  }

  private applyCloudShadowToMaterial(mat: THREE.MeshStandardNodeMaterial): void {
    if (this.cloudShadowFactory) {
      const cloudTrans = this.cloudShadowFactory(positionWorld);
      mat.receivedShadowNode = Fn(([shadow]: [ReturnType<typeof vec3>]) => {
        return shadow.mul(cloudTrans);
      }) as unknown as typeof mat.receivedShadowNode;
    } else {
      mat.receivedShadowNode = null;
    }
    mat.needsUpdate = true;
  }

  /**
   * Computes live world-space footprint & ground clearance for the terrain's deep RT-like
   * under-car OBB contact shadow occlusion.
   */
  public getContactShadowOBB(
    outCenter: THREE.Vector3,
    outRight: THREE.Vector3,
    outForward: THREE.Vector3,
  ): number {
    this.object3D.updateMatrixWorld(false);
    outCenter.copy(this.object3D.position);
    outRight.set(1, 0, 0).applyQuaternion(this.object3D.quaternion).normalize();
    outForward.set(0, 0, 1).applyQuaternion(this.object3D.quaternion).normalize();
    const g = this.sampleHeightAndSurface(outCenter.x, outCenter.z);
    return Math.max(0, outCenter.y - g.y);
  }

  public getEngineWorldPosition(outPos: THREE.Vector3): THREE.Vector3 {
    outPos.set(0, 0.56, 1.35).applyQuaternion(this.object3D.quaternion).add(this.object3D.position);
    return outPos;
  }

  public getExhaustWorldPositions(outLeft: THREE.Vector3, outRight: THREE.Vector3): void {
    // BMW M4 GT3 twin-exit side/rear diffuser exhaust tips
    outLeft.set(0.46, 0.24, -2.18).applyQuaternion(this.object3D.quaternion).add(this.object3D.position);
    outRight.set(-0.46, 0.24, -2.18).applyQuaternion(this.object3D.quaternion).add(this.object3D.position);
  }

  public getVelocityWorld(outVel: THREE.Vector3): THREE.Vector3 {
    const v = this.controller.body.linearVelocity;
    return outVel.set(v.x, v.y, v.z);
  }

  private sampleHeightAndSurface(
    x: number,
    z: number,
  ): { y: number; surface: SurfaceType; gripScale: number; rutDepth: number; wetness: number } {
    const tParams = this.terrainParamsProvider();
    if (tParams.mode !== 'circuit') {
      const info = sampleProvingGroundSurface(x, z, tParams.padRadius);
      const baseY = sampleTerrainHeight(x, z, tParams);
      const rut = ACTIVE_RUT_SYSTEM.sampleAt(x, z);
      const microRough = sampleSurfaceMicroRoughness(x, z, info.surface);
      const wetness = Math.min(1, info.baseWetness + (info.surface === 'mud' ? rut.rutDepthM * 3.5 : 0));
      return {
        y: baseY + rut.heightOffsetM + microRough,
        surface: info.surface,
        gripScale: info.gripScale,
        rutDepth: rut.rutDepthM,
        wetness,
      };
    }

    const spline = PROTOTYPE_TRACK_SPLINE;
    const prox = spline.queryTrackProximity(x, z);
    const halfW = spline.trackWidth * 0.5;
    const surface = spline.getSurfaceAt(x, z) as SurfaceType;
    const gripScale = SURFACE_GRIP_SCALE[surface];

    if (prox.distance <= halfW + 0.4) {
      let adjGrip = gripScale;
      if (surface === 'asphalt' && spline.totalLength > 1) {
        const uLat = clamp((prox.signedLateral + halfW) / spline.trackWidth, 0, 1);
        const vNorm = ((prox.sample.distance / spline.totalLength) % 1 + 1) % 1;
        adjGrip *= ACTIVE_TRACK_RUBBER_SYSTEM.sampleGripMultiplier(uLat, vNorm);
      }
      return { y: prox.surfaceY + 0.075, surface, gripScale: adjGrip, rutDepth: 0, wetness: 0 };
    }
    if (surface === 'curb') {
      return { y: prox.surfaceY + 0.095, surface, gripScale, rutDepth: 0, wetness: 0 };
    }
    if (spline.isInsidePitPaddock(x, z, 0.5)) {
      return { y: spline.startFinishPos.y + 0.03, surface: 'asphalt', gripScale: 1.0, rutDepth: 0, wetness: 0 };
    }
    if (surface === 'sand' || surface === 'gravel') {
      const trapBaseY = prox.surfaceY + 0.085;
      const rut = ACTIVE_RUT_SYSTEM.sampleAt(x, z);
      const microRough = sampleSurfaceMicroRoughness(x, z, surface);
      return {
        y: trapBaseY + rut.heightOffsetM + microRough,
        surface,
        gripScale,
        rutDepth: rut.rutDepthM,
        wetness: 0,
      };
    }
    // Bridge the narrow kerb/paver apron and runoff edge so wheels NEVER drop into the recessed -0.62m base terrain!
    const paddedRunoff = spline.queryRunoffZoneAt(x, z, 0.5, 2.5);
    if (prox.distance <= halfW + 2.4 || paddedRunoff !== null) {
      const edgeSurf: SurfaceType = paddedRunoff ? paddedRunoff.zone.surface : 'grass';
      return {
        y: prox.surfaceY + 0.06,
        surface: edgeSurf,
        gripScale: SURFACE_GRIP_SCALE[edgeSurf],
        rutDepth: 0,
        wetness: 0,
      };
    }
    const baseY = sampleTerrainHeight(x, z, tParams);
    return { y: baseY, surface, gripScale, rutDepth: 0, wetness: 0 };
  }

  private queryGround(worldX: number, worldZ: number): GroundSample {
    const center = this.sampleHeightAndSurface(worldX, worldZ);
    const tParams = this.terrainParamsProvider();

    let rutBermHeight = 0;
    let rutGradX = 0;
    let rutGradZ = 0;
    let normal: PhysVec3;
    const circuitProx = tParams.mode === 'circuit' ? PROTOTYPE_TRACK_SPLINE.queryTrackProximity(worldX, worldZ) : null;
    if (
      circuitProx &&
      (center.surface === 'asphalt' ||
        center.surface === 'curb' ||
        center.surface === 'sand' ||
        center.surface === 'gravel' ||
        circuitProx.distance <= PROTOTYPE_TRACK_SPLINE.trackWidth * 0.5 + 3.0)
    ) {
      const sn = circuitProx.sample.normal;
      normal = new PhysVec3(sn.x, sn.y, sn.z).normalize();
    } else {
      const eps = 0.30;
      const hPx = sampleTerrainHeight(worldX + eps, worldZ, tParams);
      const hNx = sampleTerrainHeight(worldX - eps, worldZ, tParams);
      const hPz = sampleTerrainHeight(worldX, worldZ + eps, tParams);
      const hNz = sampleTerrainHeight(worldX, worldZ - eps, tParams);
      normal = new PhysVec3(hNx - hPx, 2 * eps, hNz - hPz).normalize();
    }
    if (
      tParams.mode === 'proving_ground' ||
      center.surface === 'sand' ||
      center.surface === 'gravel'
    ) {
      const rut = ACTIVE_RUT_SYSTEM.sampleAt(worldX, worldZ);
      ACTIVE_RUT_SYSTEM.applyNormalGradient(normal, rut);
      rutBermHeight = rut.bermHeightM;
      rutGradX = rut.gradX;
      rutGradZ = rut.gradZ;
    }

    return {
      height: center.y,
      normal,
      surface: center.surface,
      gripScale: center.gripScale,
      rutDepth: center.rutDepth,
      rutBermHeight,
      rutGradX,
      rutGradZ,
      wetness: center.wetness,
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
    const sideSign = prox.signedLateral >= 0 ? 1 : -1;

    // Match the exact visible Armco guardrail or outer concrete Jersey wall of every runoff trap!
    let wallLimit = halfW + 2.85;
    const idx = prox.sample.index;
    for (let zi = 0; zi < spline.runoffZones.length; zi++) {
      const zone = spline.runoffZones[zi];
      if (zone.side !== sideSign) continue;
      if (idx < zone.startSample || idx > zone.endSample) continue;
      const u = (idx - zone.startSample) / Math.max(1, zone.endSample - zone.startSample);
      const taper = Math.sin(Math.max(0, Math.min(1, u)) * Math.PI);
      const width = 4.2 + taper * (zone.maxWidth - 4.2);
      // Matches TrackBuilder Jersey wall at (halfW + curbWidth * 0.7 + width + 0.65)
      wallLimit = Math.max(wallLimit, halfW + 0.7 + width + 0.15);
    }

    // Oriented Biķernieki Pit Paddock opening on the RIGHT (+X, Spīdveja Stadions) side
    if (sideSign === 1 && spline.isInsidePitPaddock(worldX, worldZ, 4.0)) {
      wallLimit = Math.max(wallLimit, halfW + 19.0);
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
      this.crashIK.reset();
      this.brakeMaterials.length = 0;
      this.reverseMaterials.length = 0;
      this.clearVehicleSpotlights();
      this.rpmLeds.length = 0;

      const instance = template.parent ? template.clone(true) : template;
      this.modelRoot.add(instance);
      this.modelRoot.updateMatrixWorld(true);

      this.configureMeshesAndLights(instance);
      this.setupWheelRigs(instance);
      this.setupSteeringWheelRig(instance);
      this.setupDeformationBones(instance);
      this.setupVehicleSpotlights(instance);
      this.updateLights(false, false);

      this.tagObject3D();
      this.loaded = true;
      EngineLogger.info(
        'Vehicle',
        `Loaded "${url}" — ${this.wheels.length} wheel hubs (TSL flex), ${this.deformBones.length} deform bones (${this.crashIK.chainCount} IK crumple chains), ${this.rpmLeds.length} RPM LEDs, steer rig: ${this.steerPivot ? 'OK' : 'none'}.`,
      );
      this.onLoadedCallback?.();
    } catch (err) {
      EngineLogger.error('Vehicle', `Failed to load "${url}"`, err);
    }
  }

  private configureMeshesAndLights(root: THREE.Object3D): void {
    const seenBrake = new Set<THREE.Material>();
    const seenReverse = new Set<THREE.Material>();
    const matCache = new Map<THREE.Material, THREE.MeshStandardNodeMaterial>();
    const chassisMRT = createViewSpaceVelocityMRT(this.uChassisPrevClipFromCurrView, 0.0, 0.0);
    const glassMRT = createGlassPassThroughVelocityMRT();

    const upgradeChassisMat = (m: THREE.Material): THREE.MeshStandardNodeMaterial => {
      const existing = matCache.get(m);
      if (existing) return existing;
      const upgraded = upgradeToNodeMaterial(m);
      const matName = upgraded.name || '';

      if (GLASS_MAT_NAMES.has(matName)) {
        upgraded.transparent = true;
        upgraded.depthWrite = false;
        upgraded.mrtNode = glassMRT;
      } else {
        if (SOLID_OPAQUE_MAT_NAMES.has(matName)) {
          upgraded.transparent = false;
          upgraded.depthWrite = true;
        } else if (ALPHA_CUTOUT_MAT_NAMES.has(matName)) {
          upgraded.depthWrite = true;
          upgraded.alphaTest = Math.max(upgraded.alphaTest || 0, 0.08);
        }
        // Double-sided shadow casting prevents holes/acne on single-sided carbon/aero body panels
        upgraded.shadowSide = THREE.DoubleSide;
        upgraded.mrtNode = chassisMRT;
      }

      // Pure-TSL HDR emissive/bloom shaders on existing model light materials (zero new meshes/textures)
      if (TAILLIGHT_EMISSIVE_MAT_NAMES.has(matName)) {
        const ndotv = max(dot(normalView, positionViewDirection), float(0.0));
        const fresnel = pow(float(1.0).sub(ndotv), float(2.2));
        const coreCol = matName === 'MAT_TL_LED_RubyBright' ? color('#ff1a1f') : color('#e60d18');
        const hotCol = color('#ff6b4a');
        upgraded.emissiveNode = mix(coreCol, hotCol, fresnel.mul(0.55)).mul(
          this.uTailEmissive.mul(matName === 'MAT_TL_LED_RubyBright' ? 1.15 : 1.0),
        );
      } else if (matName === 'MAT_TL_ReverseWhite') {
        upgraded.emissiveNode = color('#e8f2ff').mul(this.uReverseEmissive);
      } else if (HEADLIGHT_EMISSIVE_MAT_NAMES.has(matName)) {
        const hlColor =
          matName === 'MAT_HL_LaserBlue'
            ? color('#38b6ff')
            : matName === 'MAT_HL_AmberMarker'
              ? color('#ff8a1e')
              : matName === 'MAT_DA_Foglight_Endurance'
                ? color('#ffd97d')
                : color('#eef6ff');
        const hlGain =
          matName === 'MAT_HL_LEDCore'
            ? float(16.0)
            : matName === 'MAT_DA_DRL_White'
              ? float(10.5)
              : matName === 'MAT_DA_Foglight_Endurance'
                ? float(11.0)
                : matName === 'MAT_HL_LaserBlue'
                  ? float(6.5)
                  : float(4.2);
        upgraded.emissiveNode = hlColor.mul(hlGain).mul(this.uHeadlightEmissive);
      }

      matCache.set(m, upgraded);
      this.chassisNodeMaterials.push(upgraded);
      if (!GLASS_MAT_NAMES.has(matName)) {
        this.allVehicleNodeMaterials.add(upgraded);
        if (this.cloudShadowFactory) this.applyCloudShadowToMaterial(upgraded);
      }
      if (this.dynamicReflectionMap) {
        upgraded.envMap = this.dynamicReflectionMap;
        upgraded.envMapIntensity = this.dynamicReflectionIntensity;
      }
      return upgraded;
    };

    root.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;

      // Hide Blender IK bone widget helpers (e.g. WGT_IK_Ball) so they never render or cast shadows
      if (mesh.name.startsWith('WGT_')) {
        mesh.visible = false;
        mesh.castShadow = false;
        mesh.receiveShadow = false;
        return;
      }

      const isInterior = INTERIOR_PREFIXES.some((p) => mesh.name.startsWith(p));
      const rawMats = Array.isArray(mesh.material) ? mesh.material : mesh.material ? [mesh.material] : [];
      const isGlassOnly =
        rawMats.length > 0 && rawMats.every((rm) => GLASS_MAT_NAMES.has(rm?.name || ''));

      mesh.castShadow = !isInterior && !isGlassOnly;
      mesh.receiveShadow = true;

      if ((mesh as THREE.SkinnedMesh).isSkinnedMesh) {
        mesh.frustumCulled = false;
      }

      // Per-LED independent RPM shift bar material clones (LED_0 .. LED_9)
      const ledMatch = /^LED_(\d)$/.exec(mesh.name);
      if (ledMatch) {
        const idx = Number(ledMatch[1]);
        const srcMat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
        const cloned = upgradeToNodeMaterial(srcMat);
        cloned.transparent = false;
        cloned.depthWrite = true;
        cloned.mrtNode = chassisMRT;
        const color =
          idx < 4 ? new THREE.Color('#22c55e') : idx < 7 ? new THREE.Color('#f59e0b') : new THREE.Color('#ef4444');
        cloned.emissive.copy(color);
        cloned.emissiveIntensity = 0.0;
        mesh.material = cloned;
        this.rpmLeds.push({ index: idx, mat: cloned, baseEmissive: 0, color });
        return;
      }

      // Upgrade every vehicle mesh (skinned exterior + non-skinned cockpit/interior) to
      // exact camera-relative View-Space velocity MRT and clean depthWrite flags
      if (Array.isArray(mesh.material)) {
        mesh.material = mesh.material.map((m) => upgradeChassisMat(m));
      } else if (mesh.material) {
        mesh.material = upgradeChassisMat(mesh.material);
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

    for (let wheelIdx = 0; wheelIdx < WHEEL_DEFS.length; wheelIdx++) {
      const def = WHEEL_DEFS[wheelIdx];
      const wheelIdTag = wheelIdx + 1; // 1..4 stored in velocity.z

      const pivot = new THREE.Group();
      pivot.name = `__WheelPivot_${def.name}__`;
      pivot.position.set(def.hub[0], def.hub[1], def.hub[2]);
      this.modelRoot.add(pivot);
      pivot.updateMatrixWorld(true);

      const spinPivot = new THREE.Group();
      spinPivot.name = `__SpinPivot_${def.name}__`;
      pivot.add(spinPivot);
      spinPivot.updateMatrixWorld(true);

      const uPrevClipFromCurrView = uniform(new THREE.Matrix4());
      const wheelMRT = createViewSpaceVelocityMRT(uPrevClipFromCurrView, wheelIdTag, 1.0);
      const caliperMRT = createViewSpaceVelocityMRT(uPrevClipFromCurrView, 0.0, 0.0);
      const extraDisposables: Array<{ dispose: () => void }> = [];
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
              const flex = createTireFlexNodeMaterial(
                srcMat,
                def.freeRadius,
                uPrevClipFromCurrView,
                wheelIdTag,
                def.sideSign,
              );
              tyreMesh.geometry.computeBoundingBox();
              const center = new THREE.Vector3();
              if (tyreMesh.geometry.boundingBox) {
                tyreMesh.geometry.boundingBox.getCenter(center);
              }
              flex.uCenterLocal.value.copy(center);
              tyreMesh.material = flex.material;
              flex.material.shadowSide = THREE.DoubleSide;
              tyreMesh.castShadow = true;
              tyreMesh.receiveShadow = true;
              this.allVehicleNodeMaterials.add(flex.material);
              if (this.cloudShadowFactory) this.applyCloudShadowToMaterial(flex.material);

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
                uTempInnerCol: flex.uTempInnerCol,
                uTempMidCol: flex.uTempMidCol,
                uTempOuterCol: flex.uTempOuterCol,
              };
            }
          } else if ((part as THREE.Mesh).isMesh) {
            // Keep 100% original solid 3D rim spokes & brake disc geometry intact;
            // tag them in the RGBA16F velocity map for true 3D Rodrigues arc shutter blur
            const mesh = part as THREE.Mesh;
            const srcMat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
            if (srcMat) {
              const upgraded = upgradeToNodeMaterial(srcMat);
              upgraded.transparent = false;
              upgraded.depthWrite = true;
              upgraded.shadowSide = THREE.DoubleSide;
              upgraded.mrtNode = wheelMRT;
              mesh.material = upgraded;
              mesh.castShadow = true;
              mesh.receiveShadow = true;
              extraDisposables.push(upgraded);
              this.allVehicleNodeMaterials.add(upgraded);
              if (this.cloudShadowFactory) this.applyCloudShadowToMaterial(upgraded);
            }
          }
        }
      }

      for (const cName of def.caliperNames) {
        const caliper = root.getObjectByName(cName);
        if (caliper) {
          pivot.attach(caliper);
          caliper.traverse((child) => {
            if (!(child as THREE.Mesh).isMesh) return;
            const cMesh = child as THREE.Mesh;
            const srcMat = Array.isArray(cMesh.material) ? cMesh.material[0] : cMesh.material;
            if (srcMat) {
              const upgraded = upgradeToNodeMaterial(srcMat);
              upgraded.transparent = false;
              upgraded.depthWrite = true;
              upgraded.shadowSide = THREE.DoubleSide;
              upgraded.mrtNode = caliperMRT;
              cMesh.material = upgraded;
              cMesh.castShadow = true;
              cMesh.receiveShadow = true;
              extraDisposables.push(upgraded);
              this.allVehicleNodeMaterials.add(upgraded);
              if (this.cloudShadowFactory) this.applyCloudShadowToMaterial(upgraded);
            }
          });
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
        uPrevClipFromCurrView,
        prevPivotInView: new THREE.Matrix4(),
        hasPrevPivotInView: false,
        extraDisposables,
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

    // Give steering wheel parts their own rotational velocity MRT so rapid counter-steering
    // blurs realistically in cockpit view while the dashboard stays razor sharp
    const steerMRT = createViewSpaceVelocityMRT(this.uSteerPrevClipFromCurrView, 0.0, 0.0);
    const steerMatCache = new Map<THREE.Material, THREE.MeshStandardNodeMaterial>();
    const upgradeSteerMat = (m: THREE.Material): THREE.MeshStandardNodeMaterial => {
      const existing = steerMatCache.get(m);
      if (existing) return existing;
      const upgraded = upgradeToNodeMaterial(m);
      if (SOLID_OPAQUE_MAT_NAMES.has(upgraded.name || '')) {
        upgraded.transparent = false;
        upgraded.depthWrite = true;
      } else if (ALPHA_CUTOUT_MAT_NAMES.has(upgraded.name || '')) {
        upgraded.depthWrite = true;
        upgraded.alphaTest = Math.max(upgraded.alphaTest || 0, 0.08);
      }
      upgraded.mrtNode = steerMRT;
      steerMatCache.set(m, upgraded);
      this.allVehicleNodeMaterials.add(upgraded);
      if (this.cloudShadowFactory) this.applyCloudShadowToMaterial(upgraded);
      this.chassisNodeMaterials.push(upgraded);
      return upgraded;
    };

    for (const part of steerParts) {
      pivot.attach(part);
      part.traverse((child) => {
        if (!(child as THREE.Mesh).isMesh) return;
        const m = child as THREE.Mesh;
        if (Array.isArray(m.material)) {
          m.material = m.material.map((sm) => upgradeSteerMat(sm));
        } else if (m.material) {
          m.material = upgradeSteerMat(m.material);
        }
      });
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
    const boneList = Array.from(boneSet);

    this.crashIK.bind(boneList, this.modelRoot);

    for (const bone of boneList) {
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

    // When the 2-bone IK rig is bound, route manual impacts through SoftBodyCrash so all 6 IK chains solve cleanly
    if (this.crashIK.chainCount > 0) {
      this.controller.softBody.applyManualImpact(
        new PhysVec3(impact.localPoint.x, impact.localPoint.y - this.params.cgHeight, impact.localPoint.z),
        new PhysVec3(impact.localNormal.x, impact.localNormal.y, impact.localNormal.z),
        impact.intensity,
      );
      this.crashIK.solve(this.controller.softBody.getNodeStates());
      return;
    }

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
    if (!this.params.damageEnabled || crashNodes.length === 0) {
      return;
    }

    // Prefer true 2-bone analytical pole-vector IK solver for the 30-joint rig
    if (this.crashIK.chainCount > 0) {
      this.crashIK.solve(crashNodes);
      return;
    }

    if (this.deformBones.length === 0) return;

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
    this.crashIK.reset();
    for (const entry of this.deformBones) {
      entry.bone.position.copy(entry.restPos);
      entry.bone.quaternion.copy(entry.restQuat);
      entry.damageAccum = 0;
    }
  }

  public resetVelocityHistory(): void {
    this.hasPrevChassisInView = false;
    this.hasPrevSteerInView = false;
    for (const w of this.wheels) {
      w.hasPrevPivotInView = false;
    }
    this.lastVelocityCamera = null;
  }

  public resetPhysicsAndDamage(): void {
    this.controller.reset();
    this.resetDamage();
    this.updateLights(false, false);
    this.updateRpmLeds(BMW_M4_GT3_SPEC.idleRpm, BMW_M4_GT3_SPEC.redlineRpm, 0);
    for (const w of this.wheels) {
      w.restHubY = null;
    }
    this.resetVelocityHistory();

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
   * Computes exact camera-relative float64 previous-frame clip transforms:
   *   prevClipFromCurrView = prevProj * (prevCamView * prevObjWorld) * inv(currCamView * currObjWorld)
   * Canceling world coordinates on CPU in float64 guarantees exact 0.000000 cabin & chassis velocity
   * in locked cockpit/chase/hood/wheel views at any speed or track distance, while accurately tracking
   * head-look, steering wheel spin, wheel hub translation, and trackside flyby motion.
   */
  public updateMotionBlurData(camera: THREE.Camera): WheelBlurKinematics[] {
    const cameraChanged = this.lastVelocityCamera !== camera;
    this.lastVelocityCamera = camera;

    camera.updateMatrixWorld(false);
    this.modelRoot.updateMatrixWorld(false);

    const currView = camera.matrixWorldInverse;
    const currProj = camera.projectionMatrix;

    // 1. Rigid chassis + cockpit interior
    this.sCurrInView.multiplyMatrices(currView, this.modelRoot.matrixWorld);
    if (!cameraChanged && this.hasPrevChassisInView) {
      this.sTmpMat.copy(this.sCurrInView).invert();
      this.sTmpMat.premultiply(this.prevChassisInView);
      this.uChassisPrevClipFromCurrView.value.multiplyMatrices(this.prevCamProj, this.sTmpMat);
    } else {
      this.uChassisPrevClipFromCurrView.value.copy(currProj);
    }
    this.prevChassisInView.copy(this.sCurrInView);
    this.hasPrevChassisInView = true;

    // 2. Steering wheel column (tracks rapid steering input in cockpit view)
    if (this.steerPivot) {
      this.steerPivot.updateMatrixWorld(false);
      this.sCurrInView.multiplyMatrices(currView, this.steerPivot.matrixWorld);
      if (!cameraChanged && this.hasPrevSteerInView) {
        this.sTmpMat.copy(this.sCurrInView).invert();
        this.sTmpMat.premultiply(this.prevSteerInView);
        this.uSteerPrevClipFromCurrView.value.multiplyMatrices(this.prevCamProj, this.sTmpMat);
      } else {
        this.uSteerPrevClipFromCurrView.value.copy(currProj);
      }
      this.prevSteerInView.copy(this.sCurrInView);
      this.hasPrevSteerInView = true;
    }

    // 3. All 4 wheel hubs + calipers + exact 3D view-space rotational kinematics
    for (let i = 0; i < this.wheels.length; i++) {
      const w = this.wheels[i];
      w.pivot.updateMatrixWorld(false);

      this.sCurrInView.multiplyMatrices(currView, w.pivot.matrixWorld);
      if (!cameraChanged && w.hasPrevPivotInView) {
        this.sTmpMat.copy(this.sCurrInView).invert();
        this.sTmpMat.premultiply(w.prevPivotInView);
        w.uPrevClipFromCurrView.value.multiplyMatrices(this.prevCamProj, this.sTmpMat);
      } else {
        w.uPrevClipFromCurrView.value.copy(currProj);
      }
      w.prevPivotInView.copy(this.sCurrInView);
      w.hasPrevPivotInView = true;

      // Exact 3D hub center & spin axis (+X local of pivot) in current Camera View Space
      const kin = this.wheelBlurKinematics[i];
      w.pivot.getWorldPosition(this.sHubWorldPos);
      kin.hubViewPos.copy(this.sHubWorldPos).applyMatrix4(currView);

      this.sAxisWorld.set(1, 0, 0).transformDirection(w.pivot.matrixWorld).normalize();
      kin.axisView.copy(this.sAxisWorld).transformDirection(currView).normalize();
      kin.omegaRadS = this.latestTelemetry.wheels[i]?.omegaRadS ?? 0;
      kin.freeRadius = w.freeRadius;
    }

    this.prevCamProj.copy(currProj);
    return this.wheelBlurKinematics;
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
    // Sync live 3-zone IMO tire temperatures into the unlit Rubber Map thermal tire shader
    for (let i = 0; i < this.wheels.length; i++) {
      const tf = this.wheels[i].tireFlex;
      const wt = out.telemetry.wheels[i];
      if (tf && wt) {
        tempCToThermalColor(wt.tempIMO[0], tf.uTempInnerCol.value);
        tempCToThermalColor(wt.tempIMO[1], tf.uTempMidCol.value);
        tempCToThermalColor(wt.tempIMO[2], tf.uTempOuterCol.value);
      }
    }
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

  private clearVehicleSpotlights(): void {
    for (const s of this.headlightSpots) {
      s.shadow?.map?.dispose();
      this.modelRoot.remove(s.target);
      this.modelRoot.remove(s);
    }
    this.headlightSpots.length = 0;
  }

  /**
   * Mounts two WebGPU SpotLights directly at the existing headlight projector mesh centroids
   * (zero new 3D meshes or textures created).
   */
  private setupVehicleSpotlights(root: THREE.Object3D): void {
    this.clearVehicleSpotlights();
    this.modelRoot.updateMatrixWorld(true);

    const emitterObj =
      root.getObjectByName('DA_HL_Projectors') ?? root.getObjectByName('DA_HL_DRL');
    const leftPos = new THREE.Vector3(0.631, 0.576, 2.169);
    const rightPos = new THREE.Vector3(-0.631, 0.576, 2.169);

    if (emitterObj && (emitterObj as THREE.Mesh).isMesh) {
      const mesh = emitterObj as THREE.Mesh;
      const posAttr = mesh.geometry?.attributes?.position as THREE.BufferAttribute | undefined;
      if (posAttr && posAttr.count > 0) {
        const invModel = new THREE.Matrix4().copy(this.modelRoot.matrixWorld).invert();
        const toModel = new THREE.Matrix4().multiplyMatrices(invModel, mesh.matrixWorld);
        const v = new THREE.Vector3();
        const lAcc = new THREE.Vector3();
        const rAcc = new THREE.Vector3();
        let lCount = 0;
        let rCount = 0;
        for (let i = 0; i < posAttr.count; i++) {
          v.fromBufferAttribute(posAttr, i).applyMatrix4(toModel);
          if (v.x >= 0) {
            lAcc.add(v);
            lCount++;
          } else {
            rAcc.add(v);
            rCount++;
          }
        }
        if (lCount > 0) leftPos.copy(lAcc).multiplyScalar(1 / lCount);
        if (rCount > 0) rightPos.copy(rAcc).multiplyScalar(1 / rCount);
      }
    }

    const mountSpot = (origin: THREE.Vector3, targetX: number, name: string) => {
      const spot = new THREE.SpotLight('#eaf3ff', this.headlightsEnabled ? 125 : 0, 120, 0.52, 0.58, 2);
      spot.name = name;
      spot.castShadow = true;
      spot.shadow.mapSize.set(1024, 1024);
      spot.shadow.camera.near = 0.5;
      spot.shadow.camera.far = 120;
      spot.shadow.bias = -0.0004;
      spot.shadow.normalBias = 0.02;
      spot.shadow.radius = 2.0;
      spot.position.set(origin.x, origin.y, origin.z + 0.05);
      spot.target.position.set(targetX, 0.12, 24.0);
      this.modelRoot.add(spot);
      this.modelRoot.add(spot.target);
      this.headlightSpots.push(spot);
    };

    mountSpot(leftPos, 0.65, '__HeadlightSpot_L__');
    mountSpot(rightPos, -0.65, '__HeadlightSpot_R__');
  }

  public setHeadlightsEnabled(enabled: boolean): void {
    this.headlightsEnabled = enabled;
    this.uHeadlightEmissive.value = enabled ? 1.0 : 0.25;
    for (const spot of this.headlightSpots) {
      spot.intensity = enabled ? 125 : 0;
    }
  }

  public toggleHeadlights(): boolean {
    this.setHeadlightsEnabled(!this.headlightsEnabled);
    return this.headlightsEnabled;
  }

  public setRubberDebugMode(enabled: boolean): void {
    // Visual-only thermal overlay is driven directly by ACTIVE_TRACK_RUBBER_SYSTEM.uDebugOverlay
    // inside each tire's original PBR shader — never swap materials or replace textures.
    this.rubberDebugActive = enabled;
  }

  public isRubberDebugActive(): boolean {
    return this.rubberDebugActive;
  }

  public areHeadlightsEnabled(): boolean {
    return this.headlightsEnabled;
  }

  private updateLights(braking: boolean, reversing: boolean): void {
    this.uTailEmissive.value = braking ? 13.5 : this.headlightsEnabled ? 2.4 : 0.65;
    this.uReverseEmissive.value = reversing ? 9.5 : 0.0;
    this.uHeadlightEmissive.value = this.headlightsEnabled ? 1.0 : 0.25;
    for (const spot of this.headlightSpots) {
      spot.intensity = this.headlightsEnabled ? 125 : 0;
    }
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
    this.clearVehicleSpotlights();
    for (const w of this.wheels) {
      w.tireFlex?.material?.dispose();
      for (const d of w.extraDisposables) {
        d.dispose();
      }
    }
    for (const m of this.chassisNodeMaterials) {
      m.dispose();
    }
    for (const led of this.rpmLeds) {
      led.mat.dispose();
    }
    super.dispose();
  }
}
