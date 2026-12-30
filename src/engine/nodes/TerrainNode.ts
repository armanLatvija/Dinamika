import * as THREE from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  abs,
  bumpMap,
  cameraPosition,
  cameraViewMatrix,
  cameraWorldMatrix,
  clamp,
  color,
  cos,
  dot,
  exp,
  float,
  floor,
  fract,
  length,
  max,
  min,
  mix,
  normalWorldGeometry,
  positionLocal,
  positionWorld,
  select,
  sin,
  smoothstep,
  texture,
  transformDirection,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { SceneNode } from '../core/SceneNode';
import {
  DEFAULT_TERRAIN_PARAMS,
  NodeType,
  SerializedNode,
  TerrainParams,
} from '../core/types';
import { PIT_PADDOCK_BOUNDS, PROTOTYPE_TRACK_SPLINE } from '../track/TrackSpline';
import {
  PROVING_GROUND_ZONES,
  sampleProvingGroundFeatureHeight,
} from '../terrain/ProvingGroundLayout';
import {
  ACTIVE_RUT_SYSTEM,
  CLIPMAP_RES,
  CLIPMAP_SIZE_M,
  DeformableSurfaceKey,
  PERSISTENT_MIN_X,
  PERSISTENT_MIN_Z,
  PERSISTENT_SIZE_M,
  SurfaceRutMap,
} from '../terrain/SoftSurfaceRutSystem';
import type { RutSubdivisionQuality } from '../terrain/AdaptiveRutMesh';

// Hybrid AI-generated seamless photorealistic PBR surface maps
import asphaltTexUrl from '../../assets/images/pbr_asphalt_tarmac_1798560041460.jpg';
import mudTexUrl from '../../assets/images/pbr_wet_mud_1798560039320.jpg';
import sandTexUrl from '../../assets/images/pbr_soft_sand_1798560042798.jpg';
import gravelTexUrl from '../../assets/images/pbr_rally_gravel_1798560042785.jpg';
import grassTexUrl from '../../assets/images/pbr_alpine_grass_1798560044634.jpg';

const SUSP_PATCH_SEGS_X = 112;
const SUSP_PATCH_SEGS_Z = 180;
const DEFORM_PAD_SEGS_X = 176;
const DEFORM_PAD_SEGS_Z = 144;
// Static player-following high-density GPU-displaced close-up ring (24m x 24m @ 240x240 = 10.0 cm pure 3D vertices!)
const LOCAL_RING_SIZE_M = 24.0;
const LOCAL_RING_SEGS = 240;
const LOCAL_RING_STEP_M = LOCAL_RING_SIZE_M / LOCAL_RING_SEGS;

interface TerrainTextureSet {
  asphalt: THREE.Texture;
  mud: THREE.Texture;
  sand: THREE.Texture;
  gravel: THREE.Texture;
  grass: THREE.Texture;
}

let cachedTextures: TerrainTextureSet | null = null;

function loadSeamlessPBRTexture(url: string): THREE.Texture {
  const loader = new THREE.TextureLoader();
  const tex = loader.load(url);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 16;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  return tex;
}

function getTerrainTextures(): TerrainTextureSet {
  if (!cachedTextures) {
    cachedTextures = {
      asphalt: loadSeamlessPBRTexture(asphaltTexUrl),
      mud: loadSeamlessPBRTexture(mudTexUrl),
      sand: loadSeamlessPBRTexture(sandTexUrl),
      gravel: loadSeamlessPBRTexture(gravelTexUrl),
      grass: loadSeamlessPBRTexture(grassTexUrl),
    };
  }
  return cachedTextures;
}

function hash2D(x: number, z: number): number {
  const s = Math.sin(x * 127.1 + z * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function noise2D(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2D(ix, iz);
  const b = hash2D(ix + 1, iz);
  const c = hash2D(ix, iz + 1);
  const d = hash2D(ix + 1, iz + 1);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function fbm2D(x: number, z: number): number {
  let value = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < 4; i++) {
    value += amp * noise2D(x * freq, z * freq);
    freq *= 2.04;
    amp *= 0.48;
  }
  return value;
}

function smoothstepJS(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Deterministic base heightfield function shared between CPU mesh generation,
 * high-res proving ground arenas, PCG foliage placement, and 360 Hz vehicle physics.
 * (In `'proving_ground'` mode, live soft-surface rut displacement is added on top via ACTIVE_RUT_SYSTEM.)
 */
export function sampleTerrainHeight(
  x: number,
  z: number,
  params: TerrainParams = DEFAULT_TERRAIN_PARAMS,
): number {
  if (params.mode === 'circuit') {
    const spline = PROTOTYPE_TRACK_SPLINE;
    const prox = spline.queryTrackProximity(x, z);
    const halfW = spline.trackWidth * 0.5;

    // Completely flat race circuit terrain (y = 0 everywhere), recessed cleanly beneath the
    // asphalt ribbon (-0.65m) and deformable runoff traps (-0.62m) so base triangles never poke through.
    const runoff = spline.queryRunoffZoneAt(x, z, 0.5, 13.0);
    if (prox.distance <= halfW + 2.2) {
      return -0.65;
    }
    if (runoff !== null) {
      return -0.62;
    }
    if (prox.distance <= halfW + 14.0) {
      return -0.16;
    }
    if (spline.isInsidePitPaddock(x, z, 18)) {
      return -0.22;
    }

    const shoulderInner = halfW + 14.0;
    const flatBlend = smoothstepJS(shoulderInner, shoulderInner + 32.0, prox.distance);
    return -0.16 * (1.0 - flatBlend);
  }

  // Unified Multi-Discipline Proving Ground inside `padRadius` + natural alpine perimeter hills
  const distFromCenter = Math.hypot(x, z);
  const featureY = sampleProvingGroundFeatureHeight(x, z);
  if (distFromCenter <= params.padRadius) {
    return featureY;
  }

  const h1 = fbm2D(x * 0.0045 + 11.4, z * 0.0045 - 4.7);
  const h2 = fbm2D(x * 0.013 - 3.1, z * 0.013 + 8.9);
  const hillMask = smoothstepJS(params.padRadius, params.padRadius + 150, distFromCenter);
  const ridgeBoost = smoothstepJS(params.padRadius + 40, params.padRadius + 220, distFromCenter);
  const hillProfile = Math.max(0, 0.35 + h1 * 0.72 + (h2 - 0.45) * 0.28 + ridgeBoost * 0.65);

  return featureY + Math.max(0, hillProfile * params.heightScale * hillMask);
}

/**
 * Pure TSL procedural 2D hash & noise for anti-tiling macro breakup and surface micro-detail.
 */
const tslHash2 = Fn(([p]: [ReturnType<typeof vec2>]) => {
  return fract(sin(p.dot(vec2(127.1, 311.7))).mul(43758.5453));
});

const tslNoise2 = Fn(([p]: [ReturnType<typeof vec2>]) => {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));
  const a = tslHash2(i);
  const b = tslHash2(i.add(vec2(1.0, 0.0)));
  const c = tslHash2(i.add(vec2(0.0, 1.0)));
  const d = tslHash2(i.add(vec2(1.0, 1.0)));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
});

/**
 * Signed distance to an axis-aligned 2D rectangle in TSL (negative inside, positive outside).
 */
const tslBoxMask = (
  xz: ReturnType<typeof vec2>,
  minX: number,
  maxX: number,
  minZ: number,
  maxZ: number,
  feather: number,
) => {
  const cx = (minX + maxX) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const hx = (maxX - minX) * 0.5;
  const hz = (maxZ - minZ) * 0.5;
  const d = abs(xz.sub(vec2(cx, cz))).sub(vec2(hx, hz));
  const sd = length(max(d, vec2(0.0))).add(min(max(d.x, d.y), float(0.0)));
  return float(1.0).sub(smoothstep(float(-feather), float(feather), sd));
};

/**
 * Signed distance to rounded rectangle in TSL (exact match to CPU `sdRoundedBox2D`).
 */
const tslSdRoundedBox = (
  xz: ReturnType<typeof vec2>,
  hx: number,
  hz: number,
  r: number,
) => {
  const q = abs(xz).sub(vec2(hx - r, hz - r));
  return length(max(q, vec2(0.0))).add(min(max(q.x, q.y), float(0.0))).sub(float(r));
};

/**
 * Dual-scale rotated UV texture sampler that eliminates visible grid tiling across
 * expansive proving grounds while keeping close-up aggregate/grain razor-sharp.
 */
function sampleAntiTiled(
  tex: THREE.Texture,
  worldXZ: ReturnType<typeof vec2>,
  scale: number,
  blendNoise: ReturnType<typeof float>,
) {
  const uv1 = worldXZ.mul(scale);
  // Rotate secondary octave by ~53° and scale by 0.43x so repeating patterns never align
  const rotX = worldXZ.x.mul(0.6018).sub(worldXZ.y.mul(0.7986));
  const rotY = worldXZ.x.mul(0.7986).add(worldXZ.y.mul(0.6018));
  const uv2 = vec2(rotX, rotY).mul(scale * 0.43).add(vec2(0.37, 0.71));
  const s1 = texture(tex, uv1).rgb;
  const s2 = texture(tex, uv2).rgb;
  return mix(s1, s2, smoothstep(float(0.28), float(0.74), blendNoise).mul(0.45));
}

/**
 * Samples a single surface's unlimited-height RGBA16Float rut map (raw meters in R=depthM, G=bermM)
 * with a 4-tap analytical world-space heightfield gradient (zero 2x2 screen-space blockiness).
 */
function sampleSurfaceRut3K(
  map: SurfaceRutMap,
  xz: ReturnType<typeof vec2>,
  gradStepTexels: number,
  normalScale: number,
  treadDetailBumpM = 0.0,
) {
  const rutUv = clamp(
    vec2(
      xz.x.sub(map.minX).div(map.sizeX),
      xz.y.sub(map.minZ).div(map.sizeZ),
    ),
    vec2(0.0005),
    vec2(0.9995),
  );
  const zoneMask = tslBoxMask(xz, map.minX, map.maxX, map.minZ, map.maxZ, 0.45);
  const center = vec4(texture(map.dataTexture, rutUv).level(float(0)));

  const du = gradStepTexels / map.gridW;
  const dv = gradStepTexels / map.gridH;

  const sampleHeightM = (uvPos: ReturnType<typeof vec2>) => {
    const s = vec4(texture(map.dataTexture, clamp(uvPos, vec2(0.0005), vec2(0.9995))).level(float(0)));
    const baseH = s.g.sub(s.r);
    return treadDetailBumpM > 0 ? baseH.add(s.b.mul(treadDetailBumpM)) : baseH;
  };

  const hR = sampleHeightM(rutUv.add(vec2(du, 0.0)));
  const hL = sampleHeightM(rutUv.sub(vec2(du, 0.0)));
  const hD = sampleHeightM(rutUv.add(vec2(0.0, dv)));
  const hU = sampleHeightM(rutUv.sub(vec2(0.0, dv)));

  const invWorldSpanX = 1.0 / (2.0 * du * map.sizeX);
  const invWorldSpanZ = 1.0 / (2.0 * dv * map.sizeZ);

  const gradX = clamp(hR.sub(hL).mul(invWorldSpanX), -2.8, 2.8).mul(zoneMask).mul(normalScale);
  const gradZ = clamp(hD.sub(hU).mul(invWorldSpanZ), -2.8, 2.8).mul(zoneMask).mul(normalScale);

  const depthM = center.r.mul(zoneMask);
  const bermM = center.g.mul(zoneMask);

  return {
    depthNorm: clamp(depthM.div(0.22), 0.0, 1.0),
    bermNorm: clamp(bermM.div(0.16), 0.0, 1.0),
    detail: center.b.mul(zoneMask),
    gradX,
    gradZ,
  };
}

/**
 * Unified Multi-Discipline Proving Ground & Circuit Terrain Node:
 * - Hybrid AI-authored PBR textures fused with procedural WebGPU TSL anti-tiling,
 *   analytical 3K per-surface rut normals, wet mud puddles & Fresnel sky reflections.
 * - Three independent deformable 3D sub-meshes (Wet Mud Pit, Deep Desert Sand Pad,
 *   Loose Rally Gravel Stage) each backed by its own 3K (`3072 × 2560`) custom rut map.
 * - High-resolution 3D Suspension Test Arena sub-mesh (speed bumps, washboard,
 *   staggered articulation humps, and 1.75 m launch jump ramp).
 * - True 3D volumetric cloud shadow modulation & analytical under-car OBB contact AO.
 */
export class TerrainNode extends SceneNode {
  public readonly type: NodeType = 'terrain';
  public params: TerrainParams;
  public readonly mesh: THREE.Mesh;
  public readonly material: THREE.MeshStandardNodeMaterial;
  private readonly localDetailMaterial: THREE.MeshStandardNodeMaterial;
  private readonly baseMaterial: THREE.MeshStandardNodeMaterial;

  private mudPitMesh: THREE.Mesh | null = null;
  private sandPadMesh: THREE.Mesh | null = null;
  private gravelStageMesh: THREE.Mesh | null = null;
  private localDetailMesh: THREE.Mesh | null = null;
  private suspArenaMesh: THREE.Mesh | null = null;
  private circuitRunoffGroup: THREE.Group | null = null;
  private readonly circuitZoneMaterials: THREE.MeshStandardNodeMaterial[] = [];
  private readonly circuitSandMaterial = new THREE.MeshStandardNodeMaterial({
    metalness: 0.0,
    envMapIntensity: 0.55,
    side: THREE.DoubleSide,
  });
  private readonly circuitGravelMaterial = new THREE.MeshStandardNodeMaterial({
    metalness: 0.0,
    envMapIntensity: 0.58,
    side: THREE.DoubleSide,
  });
  private rutSubdivQuality: RutSubdivisionQuality = 'high';

  private readonly uPadRadius = uniform(DEFAULT_TERRAIN_PARAMS.padRadius);
  private readonly uHeightScale = uniform(DEFAULT_TERRAIN_PARAMS.heightScale);
  private readonly uRoughAsphalt = uniform(DEFAULT_TERRAIN_PARAMS.roughnessAsphalt);
  private readonly uRoughGrass = uniform(DEFAULT_TERRAIN_PARAMS.roughnessGrass);
  private readonly uRoughRock = uniform(DEFAULT_TERRAIN_PARAMS.roughnessRock);
  private readonly uMudWetness = uniform(0.78);

  // Live rolling local rut clipmap world-space bounds (synced around player car)
  private readonly uClipMin = uniform(new THREE.Vector2(-CLIPMAP_SIZE_M * 0.5, -CLIPMAP_SIZE_M * 0.5));
  private readonly uClipSize = uniform(CLIPMAP_SIZE_M);
  private readonly uLocalRingOrigin = uniform(new THREE.Vector2(-80, 0));

  // Live world-space vehicle OBB uniforms for deep RT-like under-car contact shadow occlusion
  private readonly uCarCenter = uniform(new THREE.Vector3(0, -100, 0));
  private readonly uCarRight = uniform(new THREE.Vector3(1, 0, 0));
  private readonly uCarForward = uniform(new THREE.Vector3(0, 0, -1));
  private readonly uCarClearance = uniform(0.06);
  private readonly uContactShadowStrength = uniform(0.88);

  private cloudShadowFactory: ((worldPos: ReturnType<typeof vec3>) => ReturnType<typeof float>) | null = null;

  constructor(name = 'Unified Vehicle Proving Ground', params: Partial<TerrainParams> = {}, id?: string) {
    const resolved: TerrainParams = { ...DEFAULT_TERRAIN_PARAMS, ...params };

    const group = new THREE.Group();
    const geometry = TerrainNode.buildBaseGeometry(resolved);
    const material = new THREE.MeshStandardNodeMaterial({
      metalness: 0.02,
      envMapIntensity: 0.92,
    });
    const localDetailMaterial = new THREE.MeshStandardNodeMaterial({
      metalness: 0.02,
      envMapIntensity: 0.92,
      polygonOffset: true,
      polygonOffsetFactor: -1.5,
      polygonOffsetUnits: -2.0,
    });
    const baseMaterial = new THREE.MeshStandardNodeMaterial({
      metalness: 0.02,
      envMapIntensity: 0.92,
    });

    const mesh = new THREE.Mesh(geometry, baseMaterial);
    mesh.name = `${name}_Base`;
    mesh.receiveShadow = true;
    mesh.castShadow = false;
    group.add(mesh);

    super(name, group, id);
    this.params = resolved;
    this.mesh = mesh;
    this.material = material;
    this.localDetailMaterial = localDetailMaterial;
    this.baseMaterial = baseMaterial;

    this.uPadRadius.value = resolved.padRadius;
    this.uHeightScale.value = resolved.heightScale;
    this.uRoughAsphalt.value = resolved.roughnessAsphalt;
    this.uRoughGrass.value = resolved.roughnessGrass;
    this.uRoughRock.value = resolved.roughnessRock;

    this.rebuildHighResArenas();
    this.buildTSLMaterial();
    this.tagObject3D();
  }

  private static buildBaseGeometry(params: TerrainParams): THREE.BufferGeometry {
    const segs = Math.max(params.segments, params.mode === 'proving_ground' ? 96 : params.segments);
    const geo = new THREE.PlaneGeometry(params.size, params.size, segs, segs);
    geo.rotateX(-Math.PI / 2);

    // Center base terrain on Biķernieki circuit bounds midpoint in circuit mode
    const cx =
      params.mode === 'circuit'
        ? (PROTOTYPE_TRACK_SPLINE.bounds.minX + PROTOTYPE_TRACK_SPLINE.bounds.maxX) * 0.5
        : 0;
    const cz =
      params.mode === 'circuit'
        ? (PROTOTYPE_TRACK_SPLINE.bounds.minZ + PROTOTYPE_TRACK_SPLINE.bounds.maxZ) * 0.5
        : 0;

    const pos = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i) + cx;
      const z = pos.getZ(i) + cz;
      pos.setXYZ(i, x, sampleTerrainHeight(x, z, params), z);
    }
    pos.needsUpdate = true;
    geo.computeVertexNormals();
    return geo;
  }

  private buildDeformableSurfaceMesh(
    key: DeformableSurfaceKey,
    meshName: string,
  ): THREE.Mesh {
    const map = ACTIVE_RUT_SYSTEM.getMap(key);
    const w = map.sizeX;
    const d = map.sizeZ;
    const cx = (map.minX + map.maxX) * 0.5;
    const cz = (map.minZ + map.maxZ) * 0.5;

    // Static high-density mesh displaced 100% on the GPU via positionNode (0.00 ms CPU rebuild cost!)
    const segScale = this.rutSubdivQuality === 'low' ? 0.65 : this.rutSubdivQuality === 'medium' ? 0.85 : 1.0;
    const segX = Math.max(64, Math.round(DEFORM_PAD_SEGS_X * segScale));
    const segZ = Math.max(64, Math.round(DEFORM_PAD_SEGS_Z * segScale));
    const geo = new THREE.PlaneGeometry(w, d, segX, segZ);
    geo.rotateX(-Math.PI / 2);

    const pos = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const wx = pos.getX(i) + cx;
      const wz = pos.getZ(i) + cz;
      pos.setXYZ(i, wx, sampleTerrainHeight(wx, wz, this.params), wz);
    }
    pos.needsUpdate = true;
    geo.computeVertexNormals();
    // Generous vertical bounding box so unlimited-height GPU displacement never frustum-culls!
    geo.boundingBox = new THREE.Box3(
      new THREE.Vector3(map.minX - 1, -20.0, map.minZ - 1),
      new THREE.Vector3(map.maxX + 1, 20.0, map.maxZ + 1),
    );
    geo.boundingSphere = geo.boundingBox.getBoundingSphere(new THREE.Sphere());

    const patchMesh = new THREE.Mesh(geo, this.material);
    patchMesh.name = meshName;
    patchMesh.castShadow = true;
    patchMesh.receiveShadow = true;
    this.object3D.add(patchMesh);
    return patchMesh;
  }

  private rebuildHighResArenas(): void {
    if (this.mudPitMesh) {
      this.object3D.remove(this.mudPitMesh);
      this.mudPitMesh.geometry.dispose();
      this.mudPitMesh = null;
    }
    if (this.sandPadMesh) {
      this.object3D.remove(this.sandPadMesh);
      this.sandPadMesh.geometry.dispose();
      this.sandPadMesh = null;
    }
    if (this.gravelStageMesh) {
      this.object3D.remove(this.gravelStageMesh);
      this.gravelStageMesh.geometry.dispose();
      this.gravelStageMesh = null;
    }
    if (this.localDetailMesh) {
      this.object3D.remove(this.localDetailMesh);
      this.localDetailMesh.geometry.dispose();
      this.localDetailMesh = null;
    }
    if (this.suspArenaMesh) {
      this.object3D.remove(this.suspArenaMesh);
      this.suspArenaMesh.geometry.dispose();
      this.suspArenaMesh = null;
    }

    if (this.circuitRunoffGroup) {
      this.circuitRunoffGroup.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          (obj as THREE.Mesh).geometry?.dispose();
        }
      });
      this.object3D.remove(this.circuitRunoffGroup);
      this.circuitRunoffGroup = null;
    }
    for (const zMat of this.circuitZoneMaterials) {
      zMat.dispose();
    }
    this.circuitZoneMaterials.length = 0;

    if (this.params.mode === 'circuit') {
      // Configure tightly-fitted 512×512 tiled rut maps per active runoff zone,
      // then build high-res curved GPU-displaced meshes with 3×3 Sobel normals!
      ACTIVE_RUT_SYSTEM.configureCircuitRunoffZones(PROTOTYPE_TRACK_SPLINE.runoffZones);
      this.buildCircuitRunoffMeshes();
      return;
    }

    if (this.params.mode !== 'proving_ground') return;

    // 1. Three Static GPU-Displaced Deformable Surface Meshes (0.00 ms CPU rebuild!)
    this.mudPitMesh = this.buildDeformableSurfaceMesh('mud', 'GPUDeformMudPit');
    this.sandPadMesh = this.buildDeformableSurfaceMesh('sand', 'GPUDeformSandPad');
    this.gravelStageMesh = this.buildDeformableSurfaceMesh('gravel', 'GPUDeformGravelStage');

    // 1B. Static Player-Following 10 cm High-Density Close-Up GPU Ring (24m x 24m @ 240x240)
    // Snaps in exact 10 cm grid steps around the car with 0.00 ms CPU rebuild & razor-sharp 3D ruts!
    const ringSegs = this.rutSubdivQuality === 'low' ? 140 : this.rutSubdivQuality === 'medium' ? 192 : LOCAL_RING_SEGS;
    const ringGeo = new THREE.PlaneGeometry(LOCAL_RING_SIZE_M, LOCAL_RING_SIZE_M, ringSegs, ringSegs);
    ringGeo.rotateX(-Math.PI / 2);
    ringGeo.boundingBox = new THREE.Box3(
      new THREE.Vector3(-LOCAL_RING_SIZE_M, -20.0, -LOCAL_RING_SIZE_M),
      new THREE.Vector3(LOCAL_RING_SIZE_M, 20.0, LOCAL_RING_SIZE_M),
    );
    ringGeo.boundingSphere = ringGeo.boundingBox.getBoundingSphere(new THREE.Sphere());
    const ringMesh = new THREE.Mesh(ringGeo, this.localDetailMaterial);
    ringMesh.name = 'LocalCloseUpRutRing10cm';
    ringMesh.castShadow = true;
    ringMesh.receiveShadow = true;
    ringMesh.frustumCulled = false;
    ringMesh.visible = false;
    this.localDetailMesh = ringMesh;
    this.object3D.add(ringMesh);

    // 2. High-Res Suspension Testing Arena
    const susp = PROVING_GROUND_ZONES.suspensionArena;
    const suspW = susp.maxX - susp.minX;
    const suspD = susp.maxZ - susp.minZ;
    const suspCx = (susp.minX + susp.maxX) * 0.5;
    const suspCz = (susp.minZ + susp.maxZ) * 0.5;

    const suspGeo = new THREE.PlaneGeometry(suspW, suspD, SUSP_PATCH_SEGS_X, SUSP_PATCH_SEGS_Z);
    suspGeo.rotateX(-Math.PI / 2);
    const pPos = suspGeo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pPos.count; i++) {
      const wx = pPos.getX(i) + suspCx;
      const wz = pPos.getZ(i) + suspCz;
      const wy = sampleTerrainHeight(wx, wz, this.params);
      pPos.setXYZ(i, wx, wy, wz);
    }
    pPos.needsUpdate = true;
    suspGeo.computeVertexNormals();

    this.suspArenaMesh = new THREE.Mesh(suspGeo, this.material);
    this.suspArenaMesh.name = 'SuspensionTestArena';
    this.suspArenaMesh.castShadow = true;
    this.suspArenaMesh.receiveShadow = true;
    this.object3D.add(this.suspArenaMesh);
  }

  /**
   * Builds curved, terrain-conformed, GPU-displaced deformable Sand & Gravel runoff beds
   * strictly matching each corner's TrackRunoffZone arc (zero giant forest box seams!).
   */
  private buildCircuitRunoffMeshes(): void {
    const spline = PROTOTYPE_TRACK_SPLINE;
    const samples = spline.samples;
    const halfW = spline.trackWidth * 0.5;
    const innerBase = halfW + 1.05;
    const group = new THREE.Group();
    group.name = 'Biķernieki_Deformable_Runoff_Traps';

    const latCols = 38; // ~0.35m–0.50m lateral resolution for silky 3D rut trenches & berms
    const tmpPos = new THREE.Vector3();
    const tmpRight = new THREE.Vector3();

    for (const zone of spline.runoffZones) {
      const spanSamples = zone.endSample - zone.startSample;
      if (spanSamples < 3) continue;

      // Measure zone arc length and interpolate longitudinally at ~0.50 m step
      let arcLen = 0;
      for (let i = zone.startSample; i < zone.endSample; i++) {
        arcLen += samples[i].position.distanceTo(samples[i + 1].position);
      }
      const longRows = Math.max(24, Math.min(220, Math.ceil(arcLen / 0.5)));

      const positions: number[] = [];
      const uvs: number[] = [];
      const indices: number[] = [];

      for (let k = 0; k < longRows; k++) {
        const u = k / (longRows - 1);
        const fIdx = zone.startSample + u * spanSamples;
        const i0 = Math.min(samples.length - 1, Math.floor(fIdx));
        const i1 = Math.min(samples.length - 1, i0 + 1);
        const t = fIdx - i0;
        const s0 = samples[i0];
        const s1 = samples[i1];

        tmpPos.lerpVectors(s0.position, s1.position, t);
        tmpRight.lerpVectors(s0.right, s1.right, t).normalize();
        const distVal = s0.distance + (s1.distance - s0.distance) * t;

        const taper = Math.sin(u * Math.PI);
        const width = 4.2 + taper * (zone.maxWidth - 4.2);

        for (let c = 0; c < latCols; c++) {
          const frac = c / (latCols - 1);
          const lat = zone.side * (innerBase + frac * (width + 1.2));
          const px = tmpPos.x + tmpRight.x * lat;
          const pz = tmpPos.z + tmpRight.z * lat;
          // Elevated cleanly above recessed base mesh (-0.62m); outer skirt drops cleanly into forest floor
          const yOff = c === latCols - 1 ? -0.74 : c === 0 ? 0.045 : 0.085;
          const py = tmpPos.y + tmpRight.y * lat + yOff;
          positions.push(px, py, pz);
          uvs.push(frac, distVal);
        }
      }

      for (let k = 0; k < longRows - 1; k++) {
        const r0 = k * latCols;
        const r1 = (k + 1) * latCols;
        for (let c = 0; c < latCols - 1; c++) {
          const a = r0 + c;
          const b = r0 + c + 1;
          const d = r1 + c;
          const e = r1 + c + 1;
          if (zone.side === 1) {
            indices.push(a, b, d, b, e, d);
          } else {
            indices.push(b, a, d, d, e, b);
          }
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
      geo.setIndex(indices);
      geo.computeVertexNormals();
      // Generous vertical bounds so live GPU rut displacement never frustum-culls
      geo.boundingBox = new THREE.Box3(
        new THREE.Vector3(zone.bounds.minX - 2, -16, zone.bounds.minZ - 2),
        new THREE.Vector3(zone.bounds.maxX + 2, 22, zone.bounds.maxZ + 2),
      );
      geo.boundingSphere = geo.boundingBox.getBoundingSphere(new THREE.Sphere());

      const zoneTile = ACTIVE_RUT_SYSTEM.getCircuitZoneTile(zone.id);
      let mat: THREE.MeshStandardNodeMaterial;
      if (zoneTile) {
        mat = this.createCircuitRunoffZoneMaterial(zone.surface === 'sand', zoneTile);
        this.circuitZoneMaterials.push(mat);
      } else {
        mat = zone.surface === 'sand' ? this.circuitSandMaterial : this.circuitGravelMaterial;
      }

      const mesh = new THREE.Mesh(geo, mat);
      mesh.name = `DeformableRunoff_${zone.id}`;
      mesh.castShadow = false;
      mesh.receiveShadow = true;
      group.add(mesh);
    }

    this.circuitRunoffGroup = group;
    this.object3D.add(group);
  }

  /**
   * Builds a per-zone TSL material backed by its dedicated 512×512 tiled rut map blended
   * with the 7 cm rolling local clipmap, computing smooth 3×3 Sobel recalculated normals.
   */
  private createCircuitRunoffZoneMaterial(
    isSand: boolean,
    zoneTile: SurfaceRutMap,
  ): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial({
      metalness: 0.0,
      envMapIntensity: isSand ? 0.55 : 0.58,
      side: THREE.DoubleSide,
    });

    const textures = getTerrainTextures();
    const xzW = positionWorld.xz;
    const tex = isSand
      ? texture(textures.sand, xzW.mul(0.22)).rgb
      : texture(textures.gravel, xzW.mul(0.32)).rgb;
    const macro = tslNoise2(xzW.mul(0.08));
    const micro = tslNoise2(xzW.mul(2.1));

    // Shared heightfield sampler combining per-zone 512×512 tile with 7 cm rolling clipmap
    const sampleBlendedHeightM = (pXZ: ReturnType<typeof vec2>) => {
      const zUv = clamp(
        vec2(
          pXZ.x.sub(zoneTile.minX).div(zoneTile.sizeX),
          pXZ.y.sub(zoneTile.minZ).div(zoneTile.sizeZ),
        ),
        vec2(0.001),
        vec2(0.999),
      );
      const zMask = tslBoxMask(pXZ, zoneTile.minX, zoneTile.maxX, zoneTile.minZ, zoneTile.maxZ, 0.5);
      const zS = vec4(texture(zoneTile.dataTexture, zUv).level(float(0)));
      const baseH = zS.g.sub(zS.r).mul(zMask);

      const cUvRaw = pXZ.sub(this.uClipMin).div(this.uClipSize);
      const cEdge = min(
        min(cUvRaw.x, float(1.0).sub(cUvRaw.x)),
        min(cUvRaw.y, float(1.0).sub(cUvRaw.y)),
      );
      const cW = smoothstep(float(0.0), float(0.09), cEdge);
      const cS = vec4(
        texture(
          ACTIVE_RUT_SYSTEM.localClipmap.dataTexture,
          clamp(cUvRaw, vec2(0.001), vec2(0.999)),
        ).level(float(0)),
      );
      const clipH = cS.g.sub(cS.r).mul(cW);
      return clamp(mix(baseH, clipH, cW), float(-0.30), float(0.24));
    };

    // Vertex displacement pinned flush at inner retaining curb and outer underground skirt
    mat.positionNode = Fn(() => {
      const disp = sampleBlendedHeightM(positionLocal.xz);
      const edgeU = uv().x;
      const edgePin = smoothstep(float(0.0), float(0.06), edgeU)
        .mul(float(1.0).sub(smoothstep(float(0.92), float(1.0), edgeU)));
      return positionLocal.add(vec3(float(0.0), disp.mul(edgePin), float(0.0)));
    })();

    // Smooth 3×3 Sobel recalculated world normals across the tiled rut heightfield
    const stepX = Math.max(0.12, zoneTile.cellSizeX * 1.15);
    const stepZ = Math.max(0.12, zoneTile.cellSizeZ * 1.15);

    const hTL = sampleBlendedHeightM(xzW.add(vec2(-stepX, -stepZ)));
    const hTC = sampleBlendedHeightM(xzW.add(vec2(0.0, -stepZ)));
    const hTR = sampleBlendedHeightM(xzW.add(vec2(stepX, -stepZ)));
    const hML = sampleBlendedHeightM(xzW.add(vec2(-stepX, 0.0)));
    const hMR = sampleBlendedHeightM(xzW.add(vec2(stepX, 0.0)));
    const hBL = sampleBlendedHeightM(xzW.add(vec2(-stepX, stepZ)));
    const hBC = sampleBlendedHeightM(xzW.add(vec2(0.0, stepZ)));
    const hBR = sampleBlendedHeightM(xzW.add(vec2(stepX, stepZ)));

    const dHdx = hTR.add(hMR.mul(2.0)).add(hBR)
      .sub(hTL.add(hML.mul(2.0)).add(hBL))
      .div(float(8.0 * stepX));
    const dHdz = hBL.add(hBC.mul(2.0)).add(hBR)
      .sub(hTL.add(hTC.mul(2.0)).add(hTR))
      .div(float(8.0 * stepZ));

    const centerH = sampleBlendedHeightM(xzW);
    const depthNorm = clamp(centerH.negate().div(isSand ? 0.22 : 0.14), 0.0, 1.0);
    const bermNorm = clamp(centerH.div(isSand ? 0.18 : 0.11), 0.0, 1.0);

    const rutDark = mix(float(1.0), float(0.56), smoothstep(float(0.02), float(0.32), depthNorm));
    const bermLift = mix(float(1.0), float(1.18), smoothstep(float(0.03), float(0.36), bermNorm));
    const tint = isSand ? vec3(1.24, 1.12, 0.92) : vec3(1.22, 1.18, 1.10);
    const baseCol = tex.mul(mix(float(0.92), float(1.10), macro)).mul(tint).mul(rutDark).mul(bermLift);

    const carContactOcc = this.buildUnderCarContactAO(positionWorld);
    const directOcc = float(1.0).sub(carContactOcc.mul(0.76));
    const bumpH = dot(baseCol, vec3(0.33, 0.5, 0.17)).mul(0.6).add(micro.mul(0.4));
    const microViewN = bumpMap(bumpH, float(0.38));
    const microWorldN = transformDirection(vec3(microViewN), cameraViewMatrix).normalize();

    const sobelWorldN = vec3(
      dHdx.negate().mul(isSand ? 1.0 : 0.92),
      float(1.0),
      dHdz.negate().mul(isSand ? 1.0 : 0.92),
    ).normalize();
    const rutWorldN = mix(microWorldN, sobelWorldN, float(0.72)).normalize();

    const cloudTrans = this.cloudShadowFactory ? this.cloudShadowFactory(positionWorld) : null;
    const cloudIndirectAO = cloudTrans ? mix(float(0.84), float(1.0), cloudTrans) : float(1.0);
    mat.receivedShadowNode = cloudTrans
      ? (Fn(([shadow]: [ReturnType<typeof vec3>]) => shadow.mul(cloudTrans)) as unknown as typeof mat.receivedShadowNode)
      : null;

    mat.colorNode = baseCol.mul(directOcc);
    mat.roughnessNode = clamp(float(isSand ? 0.90 : 0.91).sub(depthNorm.mul(0.16)).add(micro.sub(0.5).mul(0.08)), 0.68, 0.99);
    mat.aoNode = float(1.0).sub(carContactOcc.mul(0.96)).mul(float(1.0).sub(clamp(depthNorm.mul(0.44), 0.0, 0.48))).mul(cloudIndirectAO);
    mat.normalNode = transformDirection(rutWorldN, cameraWorldMatrix).normalize();
    mat.needsUpdate = true;
    return mat;
  }

  private buildCircuitRunoffMaterials(): void {
    const textures = getTerrainTextures();
    const buildTrapMat = (
      mat: THREE.MeshStandardNodeMaterial,
      isSand: boolean,
    ) => {
      const xzW = positionWorld.xz;
      const tex = isSand
        ? texture(textures.sand, xzW.mul(0.22)).rgb
        : texture(textures.gravel, xzW.mul(0.32)).rgb;
      const macro = tslNoise2(xzW.mul(0.08));
      const micro = tslNoise2(xzW.mul(2.1));

      const primaryMap = isSand ? ACTIVE_RUT_SYSTEM.maps.sand : ACTIVE_RUT_SYSTEM.maps.gravel;
      const altMap = ACTIVE_RUT_SYSTEM.maps.mud;

      // Live vertex displacement wrapped safely in Fn() for strict WebGPU/WGSL compatibility!
      mat.positionNode = Fn(() => {
        const xzL = positionLocal.xz;
        const clipUvRaw = xzL.sub(this.uClipMin).div(this.uClipSize);
        const clipEdge = min(
          min(clipUvRaw.x, float(1.0).sub(clipUvRaw.x)),
          min(clipUvRaw.y, float(1.0).sub(clipUvRaw.y)),
        );
        const clipW = smoothstep(float(0.0), float(0.09), clipEdge);
        const clipVert = vec4(
          texture(ACTIVE_RUT_SYSTEM.localClipmap.dataTexture, clamp(clipUvRaw, vec2(0.001), vec2(0.999))).level(float(0)),
        );

        const pUv = clamp(
          vec2(xzL.x.sub(primaryMap.minX).div(primaryMap.sizeX), xzL.y.sub(primaryMap.minZ).div(primaryMap.sizeZ)),
          vec2(0.001),
          vec2(0.999),
        );
        const pMask = tslBoxMask(xzL, primaryMap.minX, primaryMap.maxX, primaryMap.minZ, primaryMap.maxZ, 0.5);
        const pVert = vec4(texture(primaryMap.dataTexture, pUv).level(float(0)));

        const baseDisp = pVert.g.sub(pVert.r).mul(pMask).toVar();
        if (!isSand) {
          const aUv = clamp(
            vec2(xzL.x.sub(altMap.minX).div(altMap.sizeX), xzL.y.sub(altMap.minZ).div(altMap.sizeZ)),
            vec2(0.001),
            vec2(0.999),
          );
          const aMask = tslBoxMask(xzL, altMap.minX, altMap.maxX, altMap.minZ, altMap.maxZ, 0.5);
          const aVert = vec4(texture(altMap.dataTexture, aUv).level(float(0)));
          baseDisp.addAssign(aVert.g.sub(aVert.r).mul(aMask));
        }
        const clipDisp = clipVert.g.sub(clipVert.r).mul(clipW);
        const totalDisp = mix(baseDisp, clipDisp, clipW);
        // Pin inner edge flush with retaining curb & outer skirt sealed underground
        const edgeU = uv().x;
        const edgePin = smoothstep(float(0.0), float(0.06), edgeU)
          .mul(float(1.0).sub(smoothstep(float(0.92), float(1.0), edgeU)));
        return positionLocal.add(
          vec3(float(0.0), clamp(totalDisp, float(-0.30), float(0.24)).mul(edgePin), float(0.0)),
        );
      })();

      // Fragment shading: bright warm Baltic tan sand (Image 4) / light river-pebble gravel (Images 5–6) + live rut normals!
      const sPrimary = sampleSurfaceRut3K(primaryMap, xzW, 1.25, isSand ? 0.95 : 0.90, 0.0);
      const sAlt = isSand ? sPrimary : sampleSurfaceRut3K(altMap, xzW, 1.25, 0.90, 0.0);
      const dNorm = isSand ? sPrimary.depthNorm : max(sPrimary.depthNorm, sAlt.depthNorm);
      const bNorm = isSand ? sPrimary.bermNorm : max(sPrimary.bermNorm, sAlt.bermNorm);
      const gradX = isSand ? sPrimary.gradX : sPrimary.gradX.add(sAlt.gradX);
      const gradZ = isSand ? sPrimary.gradZ : sPrimary.gradZ.add(sAlt.gradZ);

      const rutDark = mix(float(1.0), float(0.56), smoothstep(float(0.02), float(0.32), dNorm));
      const bermLift = mix(float(1.0), float(1.18), smoothstep(float(0.03), float(0.36), bNorm));
      const tint = isSand ? vec3(1.24, 1.12, 0.92) : vec3(1.22, 1.18, 1.10);
      const baseCol = tex.mul(mix(float(0.92), float(1.10), macro)).mul(tint).mul(rutDark).mul(bermLift);

      const carContactOcc = this.buildUnderCarContactAO(positionWorld);
      const directOcc = float(1.0).sub(carContactOcc.mul(0.76));
      const bumpH = dot(baseCol, vec3(0.33, 0.5, 0.17)).mul(0.6).add(micro.mul(0.4));
      const microViewN = bumpMap(bumpH, float(0.45));
      const microWorldN = transformDirection(vec3(microViewN), cameraViewMatrix).normalize();
      const rutWorldN = vec3(
        microWorldN.x.sub(gradX),
        max(float(0.28), microWorldN.y),
        microWorldN.z.sub(gradZ),
      ).normalize();

      const cloudTrans = this.cloudShadowFactory ? this.cloudShadowFactory(positionWorld) : null;
      const cloudIndirectAO = cloudTrans ? mix(float(0.84), float(1.0), cloudTrans) : float(1.0);
      mat.receivedShadowNode = cloudTrans
        ? (Fn(([shadow]: [ReturnType<typeof vec3>]) => shadow.mul(cloudTrans)) as unknown as typeof mat.receivedShadowNode)
        : null;

      mat.colorNode = baseCol.mul(directOcc);
      mat.roughnessNode = clamp(float(isSand ? 0.90 : 0.91).sub(dNorm.mul(0.16)).add(micro.sub(0.5).mul(0.08)), 0.68, 0.99);
      mat.aoNode = float(1.0).sub(carContactOcc.mul(0.96)).mul(float(1.0).sub(clamp(dNorm.mul(0.44), 0.0, 0.48))).mul(cloudIndirectAO);
      mat.normalNode = transformDirection(rutWorldN, cameraWorldMatrix).normalize();
      mat.needsUpdate = true;
    };

    buildTrapMat(this.circuitSandMaterial, true);
    buildTrapMat(this.circuitGravelMaterial, false);
  }

  public setRutSubdivisionQuality(quality: RutSubdivisionQuality): void {
    if (this.rutSubdivQuality === quality) return;
    this.rutSubdivQuality = quality;
    if (this.params.mode === 'proving_ground') {
      this.rebuildHighResArenas();
    }
  }

  /**
   * Streams dirty carved sub-regions into each surface's RGBA16Float GPU rut texture
   * via WebGPU `copyTextureToTexture` (< 0.03 ms/frame) with ZERO CPU mesh rebuilds!
   */
  public syncDynamicRuts(
    renderer?: THREE.WebGPURenderer | null,
    dt = 0.016,
    cameraWorldPos: THREE.Vector3 | null = null,
  ): void {
    const gpu = renderer ?? null;
    const clipAnchorX = this.uCarCenter.value.y > -50 ? this.uCarCenter.value.x : (cameraWorldPos?.x ?? 0);
    const clipAnchorZ = this.uCarCenter.value.y > -50 ? this.uCarCenter.value.z : (cameraWorldPos?.z ?? 0);
    ACTIVE_RUT_SYSTEM.syncClipmapCenter(clipAnchorX, clipAnchorZ);
    this.uClipMin.value.set(ACTIVE_RUT_SYSTEM.localClipmap.minX, ACTIVE_RUT_SYSTEM.localClipmap.minZ);
    ACTIVE_RUT_SYSTEM.flushWorldMaps(gpu);

    if (this.localDetailMesh) {
      const snapX = Math.round(clipAnchorX / LOCAL_RING_STEP_M) * LOCAL_RING_STEP_M;
      const snapZ = Math.round(clipAnchorZ / LOCAL_RING_STEP_M) * LOCAL_RING_STEP_M;
      this.uLocalRingOrigin.value.set(snapX, snapZ);
      this.localDetailMesh.position.set(snapX, 0, snapZ);
      if (this.params.mode === 'proving_ground') {
        const nearDeformPads =
          snapX >= -142 && snapX <= -18 && snapZ >= -132 && snapZ <= 132;
        this.localDetailMesh.visible = nearDeformPads;
      } else {
        // Circuit mode (Biķernieki): show 10 cm displaced ring when inside/near any sand or gravel trap
        const nearRunoff = PROTOTYPE_TRACK_SPLINE.runoffZones.some(
          (z) =>
            snapX >= z.bounds.minX - 18 &&
            snapX <= z.bounds.maxX + 18 &&
            snapZ >= z.bounds.minZ - 18 &&
            snapZ <= z.bounds.maxZ + 18,
        );
        this.localDetailMesh.visible = nearRunoff;
      }
    }

    if (this.params.mode === 'circuit') {
      ACTIVE_RUT_SYSTEM.flushCircuitZoneTiles(gpu, dt);
    }
    for (const key of ['mud', 'sand', 'gravel'] as const) {
      const map = ACTIVE_RUT_SYSTEM.getMap(key);
      if (dt > 0 && map.hasActiveFluidRelax()) {
        map.stepFluidRelaxation(dt);
      }
      ACTIVE_RUT_SYSTEM.flushSurface(key, gpu);
    }
  }

  public clearSoftSurfaceRuts(
    reseedDemoTracks = false,
    renderer?: THREE.WebGPURenderer | null,
  ): void {
    ACTIVE_RUT_SYSTEM.clearRuts(reseedDemoTracks);
    const gpu = renderer ?? null;
    for (const key of ['mud', 'sand', 'gravel'] as const) {
      ACTIVE_RUT_SYSTEM.flushSurface(key, gpu);
    }
    ACTIVE_RUT_SYSTEM.flushWorldMaps(gpu);
  }

  public setMudWetness(wetness: number): void {
    this.uMudWetness.value = Math.max(0, Math.min(1, wetness));
  }

  public setContactShadowStrength(strength: number): void {
    this.uContactShadowStrength.value = Math.max(0, Math.min(1, strength));
  }

  /**
   * Streams the active vehicle's live world-space oriented footprint into the terrain shader
   * so deep RT-like ambient occlusion hugs the floorpan & wheels and lifts smoothly in mid-air.
   */
  public updateVehicleContactShadow(
    worldCenter: THREE.Vector3,
    basisRight: THREE.Vector3,
    basisForward: THREE.Vector3,
    clearanceM: number,
  ): void {
    this.uCarCenter.value.copy(worldCenter);
    this.uCarRight.value.copy(basisRight);
    this.uCarForward.value.copy(basisForward);
    this.uCarClearance.value = Math.max(0, clearanceM);
  }

  private buildUnderCarContactAO(worldPos: ReturnType<typeof vec3>) {
    const rel = worldPos.sub(this.uCarCenter);
    // Horizontal local coordinates in car frame (+X left/right, +Z forward/rear)
    const lx = dot(rel, this.uCarRight);
    const lz = dot(rel, this.uCarForward);

    // Rounded-box SDF of the GT3 floorpan (half-width 0.94m, half-length 2.24m, corner r=0.28m)
    const qBody = abs(vec2(lx, lz)).sub(vec2(0.66, 1.96));
    const sdBody = length(max(qBody, vec2(0.0))).add(min(max(qBody.x, qBody.y), float(0.0))).sub(0.28);

    // Tight dark core right beneath chassis floorpan + feathered ambient penumbra outside skirts
    const clearance = max(this.uCarClearance, float(0.0));
    const penumbra = float(0.38).add(clearance.mul(0.85));
    const bodyOcc = float(1.0).sub(smoothstep(float(-0.22), penumbra, sdBody));

    // Extra pitch-dark tire contact patch shadows right under all 4 wheels
    const wheelOcc = (wx: number, wz: number) => {
      const dx = lx.sub(wx).div(0.28);
      const dz = lz.sub(wz).div(0.42);
      const d = length(vec2(dx, dz));
      return float(1.0).sub(smoothstep(float(0.35), float(1.35).add(clearance.mul(1.8)), d));
    };
    const wheelsOcc = max(
      max(wheelOcc(0.84, 1.58), wheelOcc(-0.84, 1.58)),
      max(wheelOcc(0.84, -1.34), wheelOcc(-0.84, -1.34)),
    );

    // Vertical falloff: lifts cleanly off the ground when car jumps or is lifted in the editor!
    const heightFade = exp(clearance.negate().mul(1.65));
    // Also require terrain fragment to be near/below the car vertically (prevents shadows on bridges above)
    const vertDist = abs(rel.y);
    const vertFade = float(1.0).sub(smoothstep(float(0.6), float(3.2), vertDist));

    const combinedOcc = clamp(max(bodyOcc.mul(0.92), wheelsOcc.mul(0.98)), 0.0, 1.0)
      .mul(heightFade)
      .mul(vertFade)
      .mul(this.uContactShadowStrength);

    return combinedOcc;
  }

  private buildTSLMaterial(): void {
    this.applyTSLToMaterial(this.material, 'pad');
    this.applyTSLToMaterial(this.localDetailMaterial, 'local_ring');
    this.applyTSLToMaterial(this.baseMaterial, this.params.mode === 'proving_ground' ? 'base_cutout' : 'pad');
  }

  private applyTSLToMaterial(
    targetMat: THREE.MeshStandardNodeMaterial,
    role: 'pad' | 'local_ring' | 'base_cutout',
  ): void {
    const cutoutHighResOverlays = role === 'base_cutout';
    const textures = getTerrainTextures();
    const xz = positionWorld.xz;
    const heightY = positionWorld.y;
    const slope = clamp(float(1.0).sub(normalWorldGeometry.y), 0.0, 1.0);

    const macro = tslNoise2(xz.mul(0.028));
    const mid = tslNoise2(xz.mul(0.18));
    const micro = tslNoise2(xz.mul(1.85));

    // Hybrid AI-textured + anti-tiled base PBR materials
    const grassTex = sampleAntiTiled(textures.grass, xz, 0.22, macro);
    const grassTint = mix(color('#8fa078'), color('#b5a97e'), smoothstep(0.42, 0.84, macro.mul(0.65).add(mid.mul(0.35))));
    const grassColor = grassTex.mul(grassTint);
    const grassRough = clamp(this.uRoughGrass.add(mid.sub(0.5).mul(0.12)), 0.76, 0.99);

    // Stratified alpine slate rock on steep slopes and high perimeter ridges
    const strata = sin(heightY.mul(1.25).add(mid.mul(2.4))).mul(0.5).add(0.5);
    const gravelRaw = sampleAntiTiled(textures.gravel, xz, 0.28, mid);
    const rockColor = mix(color('#3d4046'), color('#676057'), strata.mul(0.5).add(macro.mul(0.5)))
      .mul(gravelRaw.mul(0.75).add(0.55));
    const rockRough = clamp(this.uRoughRock.add(micro.sub(0.5).mul(0.16)), 0.62, 0.96);

    const heightRock = smoothstep(this.uHeightScale.mul(0.52), this.uHeightScale.mul(1.05), heightY.add(macro.mul(5.0)));
    const slopeRock = smoothstep(0.14, 0.36, slope.add(mid.sub(0.5).mul(0.08)));
    const rockMask = clamp(slopeRock.max(heightRock.mul(0.82)), 0.0, 1.0);

    const naturalColor = mix(grassColor, rockColor, rockMask);
    const naturalRough = mix(grassRough, rockRough, rockMask);

    // Under-car physical OBB contact shadow occlusion [0..1]
    const carContactOcc = this.buildUnderCarContactAO(positionWorld);
    // Cloud transmittance [0..1] from true 3D raymarched planetary cloud shell
    const cloudTrans = this.cloudShadowFactory ? this.cloudShadowFactory(positionWorld) : null;
    const cloudIndirectAO = cloudTrans ? mix(float(0.84), float(1.0), cloudTrans) : float(1.0);

    // Modulate directional sunlight via receivedShadowNode so wet puddles & specular sky
    // reflections remain alive inside 3D cloud shadows just like real life!
    targetMat.receivedShadowNode = cloudTrans
      ? (Fn(([shadow]: [ReturnType<typeof vec3>]) => shadow.mul(cloudTrans)) as unknown as typeof targetMat.receivedShadowNode)
      : null;

    if (this.params.mode === 'circuit') {
      // Natural Baltic pine-needle forest floor & vibrant meadow grass (NO giant box gravel seams!)
      // Curved deformable Sand & Gravel runoff traps render on dedicated GPU-displaced trap meshes!
      const pineNeedleTint = mix(
        color('#4d4b37'), // dry pine needles & forest duff
        color('#526e3a'), // lush Baltic grass clearing
        smoothstep(float(0.28), float(0.72), macro.mul(0.65).add(mid.mul(0.35))),
      );
      const vergeDirt = float(1.0).sub(smoothstep(float(0.0), float(0.25), slope));
      const forestCol = mix(
        grassTex.mul(pineNeedleTint).mul(1.22),
        color('#5d5442').mul(mix(float(0.88), float(1.12), mid)),
        float(1.0).sub(vergeDirt).mul(0.42),
      );
      const bumpH = dot(forestCol, vec3(0.33, 0.5, 0.17)).mul(0.6).add(micro.mul(0.4));
      const directOcc = float(1.0).sub(carContactOcc.mul(0.76));
      targetMat.colorNode = forestCol.mul(directOcc);
      targetMat.roughnessNode = clamp(float(0.90).add(micro.sub(0.5).mul(0.10)), 0.78, 0.99);
      targetMat.aoNode = float(1.0).sub(carContactOcc.mul(0.96)).mul(cloudIndirectAO);
      targetMat.normalNode = bumpMap(bumpH, float(0.42));
      targetMat.alphaTest = 0;
      targetMat.transparent = false;
      targetMat.opacityNode = null;
      targetMat.needsUpdate = true;
      this.buildCircuitRunoffMaterials();
      return;
    }

    // =========================================================================
    // UNIFIED MULTI-DISCIPLINE PROVING GROUND SHADER (HYBRID AI PBR + LIVE RUTS)
    // =========================================================================
    const padDist = xz.length();

    // 1. Sample Hybrid AI PBR textures (dual-scale anti-tiling on expansive asphalt/grass, single-scale on bounded pits)
    const asphaltTex = sampleAntiTiled(textures.asphalt, xz, 0.34, macro);
    const mudTex = texture(textures.mud, xz.mul(0.28)).rgb;
    const sandTex = texture(textures.sand, xz.mul(0.22)).rgb;
    const gravelTex = texture(textures.gravel, xz.mul(0.34)).rgb;

    // Subtle macro tonal variation so large tarmac areas look authentically weathered
    const asphaltWear = mix(float(0.84), float(1.12), macro.mul(0.65).add(mid.mul(0.35)));
    const asphaltBase = asphaltTex.mul(asphaltWear).mul(vec3(0.92, 0.94, 0.98));
    const asphaltLum = dot(asphaltTex, vec3(0.299, 0.587, 0.114));
    const asphaltRough = clamp(
      this.uRoughAsphalt.add(float(0.5).sub(asphaltLum).mul(0.32)).add(macro.sub(0.5).mul(0.12)),
      0.34,
      0.92,
    );

    // 2. Hybrid 3D-Close / POM-Mid / 2D-Far Shared Rut Heightmap Sampling!
    // Camera-distance LOD morph weights (zero popping):
    //   Near (0–25m): true 3D vertex displacement on AdaptiveRutMesh + crisp analytical normals
    //   Mid (25–60m): vertex displacement smoothly morphs 1 -> 0 while 4-step POM + steep normals take over
    //   Far (> 60m): pure lightweight 2D albedo darkening, roughness shift & 2D normal perturbation
    const rutCamDist = positionWorld.sub(cameraPosition).length();
    const midPomWeight = smoothstep(float(20.0), float(34.0), rutCamDist).mul(
      float(1.0).sub(smoothstep(float(52.0), float(66.0), rutCamDist)),
    );
    const far2DFactor = smoothstep(float(25.0), float(60.0), rutCamDist);

    // Helper: sample shared rolling clipmap feathered seamlessly into persistent world track map
    const sampleWorldRutRaw = (pXZ: ReturnType<typeof vec2>) => {
      const clipUvRaw = pXZ.sub(this.uClipMin).div(this.uClipSize);
      const clipEdge = min(
        min(clipUvRaw.x, float(1.0).sub(clipUvRaw.x)),
        min(clipUvRaw.y, float(1.0).sub(clipUvRaw.y)),
      );
      const clipWeight = smoothstep(float(0.0), float(0.09), clipEdge);
      const clipSample = vec4(
        texture(
          ACTIVE_RUT_SYSTEM.localClipmap.dataTexture,
          clamp(clipUvRaw, vec2(0.001), vec2(0.999)),
        ).level(float(0)),
      );

      const persUv = clamp(
        pXZ.sub(vec2(PERSISTENT_MIN_X, PERSISTENT_MIN_Z)).div(PERSISTENT_SIZE_M),
        vec2(0.0005),
        vec2(0.9995),
      );
      const persSample = vec4(
        texture(ACTIVE_RUT_SYSTEM.persistentMap.dataTexture, persUv).level(float(0)),
      );
      return mix(persSample, clipSample, clipWeight);
    };

    // Mid-range Parallax Occlusion Mapping (25m–60m): shifts XZ along view ray by rut depth so
    // the fade-out of 3D geometric displacement is completely invisible while driving!
    const sampleXZ = Fn(() => {
      const pomXZ = vec2(xz).toVar();
      If(midPomWeight.greaterThan(float(0.01)), () => {
        const toEye = cameraPosition.sub(positionWorld);
        const toEyeLen = max(length(toEye), float(1e-4));
        const viewDir = toEye.div(toEyeLen);
        const viewStepXZ = viewDir.xz.div(max(viewDir.y, float(0.32))).mul(float(0.18).mul(midPomWeight));
        const curOffset = vec2(0.0, 0.0).toVar();
        Loop(4, ({ i }) => {
          const layerFrac = float(i).add(0.5).mul(0.25);
          const s = sampleWorldRutRaw(xz.sub(curOffset));
          const hNorm = clamp(s.r.mul(0.85).sub(s.g.mul(0.35)), float(0.0), float(1.0));
          If(hNorm.greaterThan(layerFrac.mul(0.35)), () => {
            curOffset.addAssign(viewStepXZ.mul(0.25).mul(hNorm));
          });
        });
        pomXZ.assign(xz.sub(curOffset));
      });
      return pomXZ;
    })();

    // Sample the three dedicated 1536x1280 (~6cm/texel) deformable basin maps with crisp 1-texel gradients!
    const mudRut = sampleSurfaceRut3K(ACTIVE_RUT_SYSTEM.maps.mud, sampleXZ, 1.0, 1.85, 0.015);
    const sandRut = sampleSurfaceRut3K(ACTIVE_RUT_SYSTEM.maps.sand, sampleXZ, 1.25, 1.65, 0.0);
    const gravelRut = sampleSurfaceRut3K(ACTIVE_RUT_SYSTEM.maps.gravel, sampleXZ, 1.0, 1.9, 0.0);

    // Sample shared rolling clipmap + persistent world map for grass verges, shoulders, and tarmac wear
    const worldRutC = sampleWorldRutRaw(sampleXZ);
    const wStep = float(CLIPMAP_SIZE_M / CLIPMAP_RES).mul(1.5);
    const worldHCenter = worldRutC.g.sub(worldRutC.r);
    const worldHAt = (pXZ: ReturnType<typeof vec2>) => {
      const s = sampleWorldRutRaw(pXZ);
      return s.g.sub(s.r);
    };
    const worldGradX = clamp(
      worldHAt(sampleXZ.add(vec2(wStep, 0.0))).sub(worldHCenter).div(wStep),
      -2.4,
      2.4,
    );
    const worldGradZ = clamp(
      worldHAt(sampleXZ.add(vec2(0.0, wStep))).sub(worldHCenter).div(wStep),
      -2.4,
      2.4,
    );
    const worldRutDepth = clamp(worldRutC.r.div(0.22), 0.0, 1.0);
    const worldRutBerm = clamp(worldRutC.g.div(0.16), 0.0, 1.0);
    const worldRutWear = worldRutC.b;

    // 3. Zone Masks (exact match to ProvingGroundLayout.ts)
    const mudZ = PROVING_GROUND_ZONES.mudPit;
    const sandZ = PROVING_GROUND_ZONES.sandPad;
    const gravZ = PROVING_GROUND_ZONES.gravelStage;
    const suspZ = PROVING_GROUND_ZONES.suspensionArena;

    const mudMask = tslBoxMask(xz, mudZ.minX, mudZ.maxX, mudZ.minZ, mudZ.maxZ, 1.35);
    const sandMask = tslBoxMask(xz, sandZ.minX, sandZ.maxX, sandZ.minZ, sandZ.maxZ, 1.35);
    const gravelStageMask = tslBoxMask(xz, gravZ.minX, gravZ.maxX, gravZ.minZ, gravZ.maxZ, 1.35);

    // Crisp concrete border curbing around the Mud, Sand, and Gravel testing basins
    const mudBorder = clamp(
      tslBoxMask(xz, mudZ.minX - 1.3, mudZ.maxX + 1.3, mudZ.minZ - 1.3, mudZ.maxZ + 1.3, 0.25).sub(mudMask),
      0.0,
      1.0,
    );
    const sandBorder = clamp(
      tslBoxMask(xz, sandZ.minX - 1.3, sandZ.maxX + 1.3, sandZ.minZ - 1.3, sandZ.maxZ + 1.3, 0.25).sub(sandMask),
      0.0,
      1.0,
    );
    const gravBorder = clamp(
      tslBoxMask(xz, gravZ.minX - 1.3, gravZ.maxX + 1.3, gravZ.minZ - 1.3, gravZ.maxZ + 1.3, 0.25).sub(gravelStageMask),
      0.0,
      1.0,
    );
    const concreteBorderMask = clamp(mudBorder.max(sandBorder).max(gravBorder), 0.0, 1.0);

    // 4. Wet Mud Material (Dedicated 3K Mud Rut Map): Puddles + Deep Clay Walls + Embossed Tread Gloss
    const mudBasinWave = sin(xz.x.mul(0.14).add(0.8)).mul(sin(xz.y.mul(0.16).add(1.07))).mul(0.5).add(0.5);
    const naturalPuddle = smoothstep(
      float(0.68).sub(this.uMudWetness.mul(0.32)),
      float(0.86).sub(this.uMudWetness.mul(0.24)),
      mudBasinWave.mul(0.68).add(mid.mul(0.32)),
    );
    // Standing muddy water pools realistically inside deep carved 3K mud ruts!
    const rutPuddle = smoothstep(float(0.16), float(0.48), mudRut.depthNorm).mul(this.uMudWetness);
    const puddleMask = clamp(max(naturalPuddle.mul(this.uMudWetness), rutPuddle), 0.0, 1.0).mul(mudMask);

    // Wet mud darkens sharply when saturated; displaced mud berms expose lighter upturned clay
    const mudDampness = clamp(
      puddleMask.mul(0.84).add(mudRut.detail.mul(0.58)).add(this.uMudWetness.mul(0.26)),
      0.0,
      1.0,
    );
    const mudDarkened = mudTex.mul(mix(float(0.95), float(0.40), mudDampness));
    const mudWithBerms = mix(mudDarkened, mudTex.mul(1.14), mudRut.bermNorm.mul(0.58));
    // Standing muddy water adds a subtle dark olive-brown reflective tint
    const mudFinalColor = mix(mudWithBerms, vec3(0.055, 0.048, 0.038), puddleMask.mul(0.52));
    // Mirror-like 0.045 roughness in standing puddles & glossier compacted mud trough vs. matte loose berms
    const mudRoughBase = clamp(
      mix(
        float(0.84),
        float(0.20),
        clamp(mudRut.detail.mul(0.86).add(this.uMudWetness.mul(0.22)), 0.0, 1.0),
      ).add(mudRut.bermNorm.mul(0.14)),
      0.16,
      0.98,
    );
    const mudFinalRough = mix(mudRoughBase, float(0.045), puddleMask);

    // 5. Deep Desert Sand Material: Warm Dunes + Shadowed Compacted Troughs + Matte Loose Ridges
    const sandTroughDark = mix(float(1.0), float(0.62), smoothstep(float(0.04), float(0.54), sandRut.depthNorm));
    const sandDisturbTint = mix(float(1.0), float(0.90), sandRut.detail.mul(0.45));
    const sandBermLift = mix(float(1.0), float(1.16), smoothstep(float(0.05), float(0.52), sandRut.bermNorm));
    const sandFinalColor = sandTex
      .mul(sandTroughDark)
      .mul(sandDisturbTint)
      .mul(sandBermLift)
      .mul(vec3(1.04, 0.99, 0.92));
    // Compacted sand bottom is slightly smoother than loose matte displaced berms
    const sandFinalRough = clamp(
      float(0.89)
        .sub(sandRut.depthNorm.mul(0.14))
        .add(sandRut.bermNorm.mul(0.09))
        .add(micro.sub(0.5).mul(0.08)),
      0.70,
      0.99,
    );

    // 6. Loose Rally Gravel Material: Compacted Slightly Glossier Bottom vs. Matte Loose Stone Shoulders
    const gravelBaseColor = gravelTex.mul(mix(float(0.88), float(1.08), macro));
    const gravelSweptDark = mix(
      float(1.0),
      float(0.64),
      clamp(gravelRut.depthNorm.mul(0.95).add(gravelRut.detail.mul(0.35)), 0.0, 1.0),
    );
    const gravelShoulderLift = mix(
      float(1.0),
      float(1.18),
      smoothstep(float(0.05), float(0.55), gravelRut.bermNorm),
    );
    const gravelStageColor = gravelBaseColor.mul(gravelSweptDark).mul(gravelShoulderLift);
    const gravelFinalRough = clamp(
      float(0.90)
        .sub(gravelRut.depthNorm.mul(0.20))
        .sub(gravelRut.detail.mul(0.08))
        .add(gravelRut.bermNorm.mul(0.09))
        .add(micro.sub(0.5).mul(0.08)),
      0.62,
      0.99,
    );

    // 7. Perimeter Flat Race Circuit, Apex Curbs, Skidpad Rings & Suspension Arena Markings
    const rt = PROVING_GROUND_ZONES.raceTrack;
    const dTrack = tslSdRoundedBox(xz, rt.halfWidth, rt.halfLength, rt.cornerRadius);
    const absTrack = abs(dTrack);
    const onRaceTrack = float(1.0).sub(smoothstep(float(rt.trackHalfWidth - 0.35), float(rt.trackHalfWidth + 0.35), absTrack));

    // Slightly fresher, darker high-grip FIA circuit tarmac with subtle rubber racing groove
    const racingGroove = float(1.0).sub(smoothstep(float(1.2), float(4.2), absTrack));
    const trackAsphaltCol = asphaltBase.mul(mix(float(0.86), float(0.74), racingGroove));
    const trackAsphaltRough = mix(asphaltRough.mul(0.92), asphaltRough.mul(0.76), racingGroove);

    // White circuit edge lines
    const trackEdgeLine = float(1.0).sub(
      smoothstep(float(0.08), float(0.22), abs(absTrack.sub(rt.trackHalfWidth - 0.35))),
    );

    // Red & White FIA serrated apex curbs on all 4 sweeping corners
    const cornerZone = smoothstep(float(92.0), float(108.0), abs(xz.x)).mul(
      smoothstep(float(92.0), float(108.0), abs(xz.y)),
    );
    const curbBand = smoothstep(float(rt.trackHalfWidth - 0.05), float(rt.trackHalfWidth + 0.15), absTrack)
      .mul(float(1.0).sub(smoothstep(float(rt.trackHalfWidth + rt.curbWidth - 0.15), float(rt.trackHalfWidth + rt.curbWidth + 0.15), absTrack)))
      .mul(cornerZone);
    const curbStripe = smoothstep(float(0.45), float(0.55), fract(xz.x.add(xz.y).mul(0.32)));
    const curbColor = mix(color('#c62228'), color('#e4e7ec'), curbStripe);

    // Checkered Start/Finish line on the East straight (x ~ 184, z ~ 0)
    const sfMask = tslBoxMask(xz, rt.halfWidth - rt.trackHalfWidth + 0.6, rt.halfWidth + rt.trackHalfWidth - 0.6, -1.6, 1.6, 0.08);
    const checkX = floor(xz.x.mul(1.25));
    const checkZ = floor(xz.y.mul(1.25));
    const checkerVal = fract(checkX.add(checkZ).mul(0.5)).mul(2.0);
    const checkerCol = mix(color('#15171c'), color('#eaedf2'), smoothstep(float(0.4), float(0.6), checkerVal));

    // Central Skidpad & Drag/Braking Lane markings (stay clean outside mud/sand/gravel/suspension zones)
    const clearTarmacMask = float(1.0)
      .sub(clamp(mudMask.add(sandMask).add(gravelStageMask), 0.0, 1.0));
    const ring35 = float(1.0).sub(smoothstep(float(0.12), float(0.24), abs(padDist.sub(35.0))));
    const inLaneZ = float(1.0).sub(smoothstep(float(138.0), float(146.0), abs(xz.y)));
    const laneLeft = float(1.0).sub(smoothstep(float(0.11), float(0.20), abs(xz.x.sub(6.5)))).mul(inLaneZ);
    const laneRight = float(1.0).sub(smoothstep(float(0.11), float(0.20), abs(xz.x.add(6.5)))).mul(inLaneZ);
    const dashPattern = smoothstep(float(0.45), float(0.55), fract(xz.y.mul(0.125)));
    const centerDash = float(1.0).sub(smoothstep(float(0.08), float(0.15), abs(xz.x))).mul(dashPattern).mul(inLaneZ);

    // Suspension Testing Arena hazard markings (yellow/black lane borders & obstacle highlights!)
    const inSuspBox = tslBoxMask(xz, suspZ.minX, suspZ.maxX, suspZ.minZ, suspZ.maxZ, 0.4);
    const suspLaneSep = max(
      max(
        float(1.0).sub(smoothstep(float(0.10), float(0.22), abs(xz.x.sub(44.0)))),
        float(1.0).sub(smoothstep(float(0.10), float(0.22), abs(xz.x.sub(64.0)))),
      ),
      float(1.0).sub(smoothstep(float(0.10), float(0.22), abs(xz.x.sub(88.0)))),
    ).mul(inSuspBox);
    // Highlight raised speed bumps, washboard & jump ramp crest with subtle painted safety stripes
    const bumpPaintMask = smoothstep(float(0.04), float(0.11), heightY).mul(inSuspBox);
    const chevronStripe = smoothstep(float(0.45), float(0.55), fract(xz.x.mul(0.7).add(xz.y.mul(0.7))));
    const hazardColor = mix(color('#d89c1e'), color('#1e2128'), chevronStripe.mul(0.68));

    // Combine Asphalt + Race Track + Markings + Subtle Tarmac Rubber Surface Wear
    const asphaltPadMask = float(1.0).sub(
      smoothstep(this.uPadRadius.sub(1.5), this.uPadRadius.add(1.5), padDist),
    );
    const offPadSoftMask = float(1.0).sub(asphaltPadMask);

    let tarmacCol = mix(asphaltBase, trackAsphaltCol, onRaceTrack);
    let tarmacRough = mix(asphaltRough, trackAsphaltRough, onRaceTrack);

    // Subtle tire rubber wear / skid groove darkening & slight sheen on tarmac from shared rut heightmap
    const tarmacWearMask = worldRutWear.mul(clearTarmacMask);
    tarmacCol = mix(tarmacCol, tarmacCol.mul(vec3(0.42, 0.43, 0.46)), tarmacWearMask.mul(0.72));
    tarmacRough = mix(tarmacRough, max(float(0.28), tarmacRough.mul(0.74)), tarmacWearMask.mul(0.65));

    // Verge / Grass & Outer Gravel Shoulder ruts from shared rolling clipmap + persistent map
    const vergeRutDark = mix(float(1.0), float(0.52), smoothstep(float(0.02), float(0.32), worldRutDepth));
    const vergeSoilCol = mix(naturalColor, color('#463829'), smoothstep(float(0.03), float(0.25), worldRutDepth).mul(0.78));
    const vergeNaturalCol = mix(vergeSoilCol.mul(vergeRutDark), naturalColor.mul(1.12), smoothstep(float(0.03), float(0.30), worldRutBerm).mul(0.5));
    const vergeNaturalRough = clamp(
      naturalRough.sub(worldRutDepth.mul(0.28)).add(worldRutBerm.mul(0.10)),
      0.56,
      0.99,
    );

    const whiteMarkings = clamp(
      max(max(ring35.mul(clearTarmacMask), max(laneLeft, laneRight)), max(centerDash.mul(0.72), trackEdgeLine)),
      0.0,
      1.0,
    );
    tarmacCol = mix(tarmacCol, color('#dce0e8'), whiteMarkings.mul(0.74));
    tarmacCol = mix(tarmacCol, color('#e2aa26'), suspLaneSep.mul(0.72));
    tarmacCol = mix(tarmacCol, hazardColor, bumpPaintMask.mul(0.32));
    tarmacCol = mix(tarmacCol, curbColor, curbBand);
    tarmacCol = mix(tarmacCol, checkerCol, sfMask);
    tarmacRough = mix(tarmacRough, float(0.56), curbBand.max(whiteMarkings.mul(0.4)));

    // 8. Layer outer gravel shoulder & perimeter hills
    const gravelShoulderMask = clamp(
      float(1.0)
        .sub(smoothstep(this.uPadRadius.add(2.0), this.uPadRadius.add(14.0).add(mid.mul(3.0)), padDist))
        .sub(asphaltPadMask),
      0.0,
      1.0,
    );

    let surfaceCol = mix(vergeNaturalCol, gravelBaseColor.mul(vergeRutDark), gravelShoulderMask);
    let surfaceRough = mix(vergeNaturalRough, gravelFinalRough, gravelShoulderMask);

    surfaceCol = mix(surfaceCol, tarmacCol, asphaltPadMask);
    surfaceRough = mix(surfaceRough, tarmacRough, asphaltPadMask);

    // Concrete framing curb around soft-surface basins
    const concreteCol = color('#80848b').mul(mix(float(0.88), float(1.08), micro));
    surfaceCol = mix(surfaceCol, concreteCol, concreteBorderMask);
    surfaceRough = mix(surfaceRough, float(0.82), concreteBorderMask);

    // Blend Multi-Discipline Zones (each using its own 3K custom rut map!)
    surfaceCol = mix(surfaceCol, gravelStageColor, gravelStageMask);
    surfaceRough = mix(surfaceRough, gravelFinalRough, gravelStageMask);

    surfaceCol = mix(surfaceCol, sandFinalColor, sandMask);
    surfaceRough = mix(surfaceRough, sandFinalRough, sandMask);

    surfaceCol = mix(surfaceCol, mudFinalColor, mudMask);
    surfaceRough = mix(surfaceRough, mudFinalRough, mudMask);

    // 9. Hybrid Micro-Bump + Razor-Sharp Analytical 3K Per-Surface Rut Normals!
    const texLum = dot(surfaceCol, vec3(0.299, 0.587, 0.114));
    const microBumpWeight = mix(
      float(0.32),
      float(0.68),
      clamp(gravelStageMask.add(mudMask).add(sandMask).add(gravelShoulderMask), 0.0, 1.0),
    );
    const flatWaterFactor = float(1.0).sub(puddleMask.mul(0.96));
    const microBumpHeight = texLum
      .mul(microBumpWeight)
      .add(micro.mul(0.18))
      .mul(flatWaterFactor);

    // Compute screen-space micro-bump normal, transform to world space via canonical TSL transformDirection,
    // then inject true 3K analytical rut wall & tread-rib gradients (zero 2x2 pixel blockiness!)
    const microViewN = bumpMap(microBumpHeight, float(0.45));
    const microWorldN = transformDirection(vec3(microViewN), cameraViewMatrix).normalize();

    // Analytical height-derived rut wall normals stay crisp at all distances (GPU vertex displacement
    // moves vertices in positionNode without recomputing geometry normals, so keep full 1.0x close-up!)
    const analyticalNormalScale = mix(float(1.05), float(1.12), far2DFactor);

    const mudWallFlatten = float(1.0).sub(puddleMask.mul(0.86));
    const combinedRutGradX = mudRut.gradX
      .mul(mudMask)
      .mul(mudWallFlatten)
      .add(sandRut.gradX.mul(sandMask))
      .add(gravelRut.gradX.mul(gravelStageMask))
      .add(worldGradX.mul(offPadSoftMask))
      .mul(analyticalNormalScale);
    const combinedRutGradZ = mudRut.gradZ
      .mul(mudMask)
      .mul(mudWallFlatten)
      .add(sandRut.gradZ.mul(sandMask))
      .add(gravelRut.gradZ.mul(gravelStageMask))
      .add(worldGradZ.mul(offPadSoftMask))
      .mul(analyticalNormalScale);

    // Close-up: combine true sculpted 3D vertex normals (normalWorldGeometry) with micro texture detail
    // Mid/Far: blend in height-derived analytical rut wall slopes so 25–60m morph and >60m 2D view stay seamless
    const macroBaseN = mix(normalWorldGeometry, microWorldN, float(0.45)).normalize();
    const rutWorldN = vec3(
      macroBaseN.x.sub(combinedRutGradX),
      max(float(0.28), macroBaseN.y),
      macroBaseN.z.sub(combinedRutGradZ),
    ).normalize();
    const puddleFlatWorldN = mix(rutWorldN, normalWorldGeometry, puddleMask.mul(0.92)).normalize();
    const finalViewNormal = transformDirection(puddleFlatWorldN, cameraWorldMatrix).normalize();

    // 10. Combine Carved Rut Crevice AO + Deep Under-Car Contact Shadow + Cloud Indirect AO
    const rutCreviceAO = float(1.0).sub(
      clamp(
        mudRut.depthNorm
          .mul(mudMask)
          .mul(0.52)
          .add(sandRut.depthNorm.mul(sandMask).mul(0.40))
          .add(gravelRut.depthNorm.mul(gravelStageMask).mul(0.32))
          .add(worldRutDepth.mul(offPadSoftMask).mul(0.42)),
        0.0,
        0.60,
      ),
    );
    const directContactMul = float(1.0).sub(carContactOcc.mul(0.78));
    const finalAO = float(1.0)
      .sub(carContactOcc.mul(0.97))
      .mul(rutCreviceAO)
      .mul(cloudIndirectAO);

    targetMat.colorNode = surfaceCol.mul(directContactMul);
    targetMat.roughnessNode = surfaceRough;
    targetMat.aoNode = finalAO;
    targetMat.normalNode = finalViewNormal;

    // 100% GPU Vertex Displacement (0.00 ms CPU rebuild + UNLIMITED height!)
    // - 'pad': static 176x144 deformable pad meshes displaced directly on GPU (25-60m morph -> POM)
    // - 'local_ring': static 240x240 player-following 10cm high-density ring computing exact basin height + rut displacement!
    if (role === 'pad' || role === 'local_ring') {
      targetMat.positionNode = Fn(() => {
        const vXZ = role === 'local_ring'
          ? positionLocal.xz.add(this.uLocalRingOrigin)
          : positionLocal.xz;
        const vCamDist = length(vXZ.sub(cameraPosition.xz));
        const geomMorph = float(1.0).sub(smoothstep(float(25.0), float(60.0), vCamDist));

        const samplePadDisp = (map: SurfaceRutMap) => {
          const u = vXZ.x.sub(map.minX).div(map.sizeX);
          const v = vXZ.y.sub(map.minZ).div(map.sizeZ);
          const edge = min(min(u, float(1.0).sub(u)), min(v, float(1.0).sub(v)));
          const pin = smoothstep(float(0.0), float(0.015), edge);
          const s = vec4(texture(map.dataTexture, clamp(vec2(u, v), vec2(0.001), vec2(0.999))).level(float(0)));
          return s.g.sub(s.r).mul(pin);
        };

        const dispY = samplePadDisp(ACTIVE_RUT_SYSTEM.maps.mud)
          .add(samplePadDisp(ACTIVE_RUT_SYSTEM.maps.sand))
          .add(samplePadDisp(ACTIVE_RUT_SYSTEM.maps.gravel))
          .mul(geomMorph);

        if (role === 'local_ring') {
          // Exact analytical proving-ground basin base height (matches sampleProvingGroundFeatureHeight!)
          const mx = smoothstep(float(mudZ.minX), float(mudZ.minX + 5.5), vXZ.x)
            .mul(float(1.0).sub(smoothstep(float(mudZ.maxX - 5.5), float(mudZ.maxX), vXZ.x)));
          const mz = smoothstep(float(mudZ.minZ), float(mudZ.minZ + 5.5), vXZ.y)
            .mul(float(1.0).sub(smoothstep(float(mudZ.maxZ - 5.5), float(mudZ.maxZ), vXZ.y)));
          const mudMicro = sin(vXZ.x.mul(0.14).add(0.8)).mul(cos(vXZ.y.mul(0.16).sub(0.5))).mul(0.025)
            .add(sin(vXZ.x.mul(0.31).sub(vXZ.y.mul(0.24))).mul(0.012));
          const mudBaseY = float(-0.065).add(mudMicro).mul(mx).mul(mz);

          const sx = smoothstep(float(sandZ.minX), float(sandZ.minX + 5.0), vXZ.x)
            .mul(float(1.0).sub(smoothstep(float(sandZ.maxX - 5.0), float(sandZ.maxX), vXZ.x)));
          const sz = smoothstep(float(sandZ.minZ), float(sandZ.minZ + 5.0), vXZ.y)
            .mul(float(1.0).sub(smoothstep(float(sandZ.maxZ - 5.0), float(sandZ.maxZ), vXZ.y)));
          const sandBaseY = sin(vXZ.x.mul(0.095).add(vXZ.y.mul(0.055))).mul(0.11)
            .add(cos(vXZ.x.mul(0.21).sub(vXZ.y.mul(0.17))).mul(0.045))
            .mul(sx).mul(sz);

          const gx = smoothstep(float(gravZ.minX), float(gravZ.minX + 5.0), vXZ.x)
            .mul(float(1.0).sub(smoothstep(float(gravZ.maxX - 5.0), float(gravZ.maxX), vXZ.x)));
          const gz = smoothstep(float(gravZ.minZ), float(gravZ.minZ + 5.0), vXZ.y)
            .mul(float(1.0).sub(smoothstep(float(gravZ.maxZ - 5.0), float(gravZ.maxZ), vXZ.y)));
          const gravBaseY = sin(vXZ.x.mul(0.08).sub(0.4)).mul(cos(vXZ.y.mul(0.11).add(0.7))).mul(0.15)
            .add(sin(vXZ.x.mul(0.25).add(vXZ.y.mul(0.22))).mul(0.035))
            .mul(gx).mul(gz);

          const baseY = mudBaseY.add(sandBaseY).add(gravBaseY);
          // Slight skirt tuck at outer 2m border so the 10cm ring blends invisibly into the outer pad mesh
          const ringRadial = max(abs(positionLocal.x), abs(positionLocal.z));
          const skirtTuck = smoothstep(float(LOCAL_RING_SIZE_M * 0.5 - 2.2), float(LOCAL_RING_SIZE_M * 0.5), ringRadial).mul(-0.008);
          return vec3(positionLocal.x, baseY.add(dispY).add(skirtTuck), positionLocal.z);
        }

        return vec3(positionLocal.x, positionLocal.y.add(dispY), positionLocal.z);
      })();
    } else {
      targetMat.positionNode = null;
    }

    if (role === 'local_ring') {
      // Clip local 10cm close-up ring cleanly to inside the Mud/Sand/Gravel basins so it never overlaps asphalt curbs
      const insidePad = (minX: number, maxX: number, minZ: number, maxZ: number) => {
        const cond = xz.x
          .greaterThan(float(minX + 0.08))
          .and(xz.x.lessThan(float(maxX - 0.08)))
          .and(xz.y.greaterThan(float(minZ + 0.08)))
          .and(xz.y.lessThan(float(maxZ - 0.08)));
        return select(cond, float(1.0), float(0.0));
      };
      const inMud = insidePad(mudZ.minX, mudZ.maxX, mudZ.minZ, mudZ.maxZ);
      const inSand = insidePad(sandZ.minX, sandZ.maxX, sandZ.minZ, sandZ.maxZ);
      const inGrav = insidePad(gravZ.minX, gravZ.maxX, gravZ.minZ, gravZ.maxZ);
      targetMat.alphaTest = 0.5;
      targetMat.transparent = false;
      targetMat.opacityNode = max(max(inMud, inSand), inGrav);
    } else if (cutoutHighResOverlays) {
      // Exact watertight cutout with 4 cm interior overlap so baseMesh stays flush outside basins
      // with ZERO sunken moat, ZERO floating edges, and ZERO interior Z-fighting!
      const insideRect = (minX: number, maxX: number, minZ: number, maxZ: number) => {
        const cond = xz.x
          .greaterThan(float(minX + 0.04))
          .and(xz.x.lessThan(float(maxX - 0.04)))
          .and(xz.y.greaterThan(float(minZ + 0.04)))
          .and(xz.y.lessThan(float(maxZ - 0.04)));
        return select(cond, float(1.0), float(0.0));
      };
      const inMud = insideRect(mudZ.minX, mudZ.maxX, mudZ.minZ, mudZ.maxZ);
      const inSand = insideRect(sandZ.minX, sandZ.maxX, sandZ.minZ, sandZ.maxZ);
      const inGrav = insideRect(gravZ.minX, gravZ.maxX, gravZ.minZ, gravZ.maxZ);
      const inSusp = insideRect(suspZ.minX, suspZ.maxX, suspZ.minZ, suspZ.maxZ);
      const inAnyOverlay = max(max(inMud, inSand), max(inGrav, inSusp));
      targetMat.alphaTest = 0.5;
      targetMat.transparent = false;
      targetMat.opacityNode = float(1.0).sub(inAnyOverlay);
    } else {
      targetMat.alphaTest = 0;
      targetMat.transparent = false;
      targetMat.opacityNode = null;
    }

    targetMat.needsUpdate = true;
  }

  public attachCloudShadowFactory(
    factory: ((worldPos: ReturnType<typeof vec3>) => ReturnType<typeof float>) | null,
  ): void {
    this.cloudShadowFactory = factory;
    this.buildTSLMaterial();
    if (this.params.mode === 'circuit') {
      this.rebuildHighResArenas();
    }
  }

  public rebuildGeometry(): void {
    const oldGeo = this.mesh.geometry;
    this.mesh.geometry = TerrainNode.buildBaseGeometry(this.params);
    oldGeo.dispose();
    this.rebuildHighResArenas();
  }

  public updateParams(patch: Partial<TerrainParams>): void {
    const modeChanged = patch.mode !== undefined && patch.mode !== this.params.mode;
    const geometryChanged =
      modeChanged ||
      (patch.size !== undefined && patch.size !== this.params.size) ||
      (patch.segments !== undefined && patch.segments !== this.params.segments) ||
      (patch.heightScale !== undefined && patch.heightScale !== this.params.heightScale) ||
      (patch.padRadius !== undefined && patch.padRadius !== this.params.padRadius);

    this.params = { ...this.params, ...patch };
    this.uPadRadius.value = this.params.padRadius;
    this.uHeightScale.value = this.params.heightScale;
    this.uRoughAsphalt.value = this.params.roughnessAsphalt;
    this.uRoughGrass.value = this.params.roughnessGrass;
    this.uRoughRock.value = this.params.roughnessRock;

    if (modeChanged) {
      this.buildTSLMaterial();
    }
    if (geometryChanged) {
      this.rebuildGeometry();
    }
  }

  public getHeightAt(x: number, z: number): number {
    const base = sampleTerrainHeight(x, z, this.params);
    if (this.params.mode === 'proving_ground') {
      return base + ACTIVE_RUT_SYSTEM.sampleAt(x, z).heightOffsetM;
    }
    return base;
  }

  public override serialize(): SerializedNode {
    const base = this.serializeBase();
    base.terrain = { ...this.params };
    return base;
  }

  public override dispose(): void {
    super.dispose();
    this.mesh.geometry.dispose();
    if (this.mudPitMesh) this.mudPitMesh.geometry.dispose();
    if (this.sandPadMesh) this.sandPadMesh.geometry.dispose();
    if (this.gravelStageMesh) this.gravelStageMesh.geometry.dispose();
    if (this.localDetailMesh) this.localDetailMesh.geometry.dispose();
    if (this.suspArenaMesh) {
      this.suspArenaMesh.geometry.dispose();
    }
    if (this.circuitRunoffGroup) {
      this.circuitRunoffGroup.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          (obj as THREE.Mesh).geometry?.dispose();
        }
      });
    }
    this.material.dispose();
    this.localDetailMaterial.dispose();
    this.baseMaterial.dispose();
    this.circuitSandMaterial.dispose();
    this.circuitGravelMaterial.dispose();
    for (const zMat of this.circuitZoneMaterials) {
      zMat.dispose();
    }
    this.circuitZoneMaterials.length = 0;
  }
}
