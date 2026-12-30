import type {
  VehicleCameraMode,
  VehiclePhysicsParams,
  VehicleTelemetry,
  WheelTelemetry,
} from '../physics/PhysicsTypes.ts';
import { DEFAULT_BMW_M4_GT3_PARAMS } from '../physics/BMWM4GT3Preset.ts';

export type {
  VehicleCameraMode,
  VehiclePhysicsParams,
  VehicleTelemetry,
  WheelTelemetry,
};

export type NodeType =
  | 'group'
  | 'mesh'
  | 'light'
  | 'camera'
  | 'terrain'
  | 'track'
  | 'vehicle'
  | 'world_environment';

export type PrimitiveType = 'box' | 'sphere' | 'plane' | 'cylinder' | 'torus' | 'custom';

export type LightType = 'directional' | 'point' | 'spot';

export type ShadingMode = 'lit' | 'wireframe' | 'normals' | 'unlit';

export type TransformMode = 'select' | 'translate' | 'rotate' | 'scale';

export type TransformSpace = 'world' | 'local';

export type PlayState = 'stopped' | 'playing' | 'paused';

export type CloudQuality = 'low' | 'medium' | 'high';
export type SmokeQuality = 'low' | 'medium' | 'high' | 'ultra';

export type ToneMappingMode = 'AgX' | 'ACESFilmic';

export type ShadowMapSize = 512 | 1024 | 2048 | 4096;

export type ShadowTypeMode = 'PCFSoft' | 'PCF' | 'Basic' | 'VSM';

export type AtmospherePresetName =
  | 'Golden Hour'
  | 'Clear Noon'
  | 'Baltic Overcast'
  | 'Dawn Mist'
  | 'Twilight'
  | 'Alpine Noon'
  | 'Rally Storm';

export type Vec3 = [number, number, number];

export interface PBRMaterialParams {
  color: string;
  roughness: number;
  metalness: number;
  clearcoat: number;
  clearcoatRoughness: number;
  emissive: string;
  emissiveIntensity: number;
  wireframe: boolean;
  envMapIntensity: number;
}

export interface GeometryParams {
  // Box
  width?: number;
  height?: number;
  depth?: number;
  // Sphere
  radius?: number;
  widthSegments?: number;
  heightSegments?: number;
  // Cylinder
  radiusTop?: number;
  radiusBottom?: number;
  radialSegments?: number;
  // Torus
  tube?: number;
  tubularSegments?: number;
  // Plane
  planeWidth?: number;
  planeHeight?: number;
}

export interface LightParams {
  lightType: LightType;
  color: string;
  intensity: number;
  distance: number;
  decay: number;
  angle: number;
  penumbra: number;
  castShadow: boolean;
  isSunLight: boolean;
}

export interface CameraParams {
  fov: number;
  near: number;
  far: number;
  isActiveGameCamera: boolean;
}

export type TerrainMode = 'circuit' | 'proving_ground';

export interface TerrainParams {
  mode: TerrainMode;
  size: number;
  segments: number;
  heightScale: number;
  padRadius: number;
  roughnessAsphalt: number;
  roughnessGrass: number;
  roughnessRock: number;
}

export interface TrackParams {
  trackWidth: number;
  bankingScale: number;
  curbWidth: number;
  treeCount: number;
  rockCount: number;
  bushCount: number;
  seed: number;
  showBarriers: boolean;
  showProps: boolean;
  showFoliage: boolean;
}

export interface WorldEnvironmentParams {
  preset: AtmospherePresetName | 'Custom';
  // Sky / Sun
  sunElevation: number; // degrees (-10 to 85)
  sunAzimuth: number; // degrees (0 to 360)
  turbidity: number; // 1 to 12
  rayleigh: number; // 0.1 to 4
  mieCoefficient: number; // 0.0005 to 0.04
  mieDirectionalG: number; // 0.5 to 0.96
  sunIntensityScale: number; // 0.2 to 2.5
  iblIntensity: number; // 0.1 to 2.5
  // Volumetric Clouds
  cloudsEnabled: boolean;
  cloudCoverage: number; // 0 to 1
  cloudDensity: number; // 0.1 to 2.5
  cloudBaseAltitude: number; // meters (800 to 4000)
  cloudThickness: number; // meters (500 to 3500)
  cloudWindSpeed: number; // 0 to 4
  cloudDetailErosion: number; // 0 to 1
  cloudSharpness: number; // 0 to 1 (crisp cumulus edge definition)
  cloudShadowsEnabled: boolean;
  cloudShadowStrength: number; // 0 to 1
  cloudQuality: CloudQuality;
  // Height Fog & Aerial Perspective
  fogEnabled: boolean;
  fogDensity: number; // 0 to 0.02
  fogHeightFalloff: number; // 0.005 to 0.25
  fogBaseHeight: number; // -20 to 40
  aerialHazeStrength: number; // 0 to 1.0 (subtle atmospheric horizon depth)
  // Post-Processing & Photorealistic Grading
  toneMapping: ToneMappingMode;
  exposure: number; // 0.3 to 2.5
  contrast: number; // 0.85 to 1.35
  saturation: number; // 0.7 to 1.35
  bloomEnabled: boolean;
  bloomStrength: number; // 0 to 1.5
  bloomThreshold: number; // 0.3 to 3.0
  bloomRadius: number; // 0 to 1.0
  vignetteStrength: number; // 0 to 0.6
  motionBlurEnabled: boolean;
  motionBlurStrength: number; // 0 to 1.5
  motionBlurSamples: number; // 4 | 8 | 12 | 16
  // RT-Like Shadows, WebGPU GTAO & Under-Car Contact Occlusion
  shadowsEnabled: boolean;
  shadowMapSize: ShadowMapSize;
  shadowType: ShadowTypeMode;
  shadowDistance: number; // 15 to 120m frustum half-extent
  shadowBias: number; // -0.003 to 0.001
  shadowNormalBias: number; // 0 to 0.15
  shadowRadius: number; // 0 to 6
  shadowIntensity: number; // 0 to 1
  gtaoEnabled: boolean;
  gtaoIntensity: number; // 0 to 2.0
  gtaoRadius: number; // 0.15 to 2.5
  contactShadowStrength: number; // 0 to 1.0 (deep under-car floorpan/wheelwell AO)
  // Proving Ground Wetness & Adaptive Rut Subdivision
  mudWetness: number; // 0 to 1.0 (standing puddle reflections in mud pit & ruts)
  rutSubdivisionQuality: CloudQuality; // adaptive quadtree resolution in carved ruts
  // Tire Smoke Particles (Assetto Corsa-style default) + Optional 3D Volumetric Fluid Toggle
  particlesEnabled: boolean;
  volumetricSmokeEnabled: boolean; // default false: lightweight AC-style particles; true: 3D fluid raymarching
  particleQuality: SmokeQuality;
  particleAmount: number; // 0 to 2.5 emission multiplier
  particleDensity: number; // 0.2 to 2.5 opacity & shadow density
  particleCastShadows: boolean;
  // Dynamic Car Reflection Probe & Optional Ray Tracing Reflections
  carReflectionProbeEnabled: boolean;
  carReflectionIntensity: number; // 0 to 2.5
  rayTracedReflectionsEnabled: boolean; // default false
  rayTracedReflectionsStrength: number; // 0 to 1.5
  // Procedural Engine Audio, Exhaust Acoustics & 8D Spatial Audio
  audioEnabled: boolean;
  audioVolume: number; // 0 to 1.5
  audio8DEnabled: boolean;
  audio8DIntensity: number; // 0 to 1.2
  exhaustAcoustics: number; // 0 to 1.5
}

export interface SceneTreeSnapshotItem {
  id: string;
  name: string;
  type: NodeType;
  visible: boolean;
  active: boolean;
  parentId: string | null;
  childrenIds: string[];
  subType?: string; // e.g., 'box', 'directional', 'custom'
  isActiveGameCamera?: boolean;
  isSunLight?: boolean;
}

export interface EngineStats {
  backend: 'WebGPU' | 'WebGL2' | 'Initializing';
  fps: number;
  frameTimeMs: number;
  peakFrameTimeMs: number;
  frameTimeHistory: number[];
  drawCalls: number;
  triangles: number;
  geometries: number;
  textures: number;
  nodeCount: number;
  memoryMB: number | null;
  physicsStepsPerSec: number;
}

export interface SerializedNode {
  id: string;
  name: string;
  type: NodeType;
  active: boolean;
  visible: boolean;
  position: Vec3;
  rotation: Vec3; // radians
  scale: Vec3;
  children: SerializedNode[];
  // Type-specific payloads
  mesh?: {
    primitiveType: PrimitiveType;
    geometryParams: GeometryParams;
    material: PBRMaterialParams;
    castShadow: boolean;
    receiveShadow: boolean;
    assetName?: string;
  };
  light?: LightParams;
  camera?: CameraParams;
  terrain?: TerrainParams;
  track?: TrackParams;
  vehicle?: VehiclePhysicsParams;
  environment?: WorldEnvironmentParams;
}

export interface SerializedScene {
  version: number;
  engine: 'Dinamika Engine';
  name: string;
  savedAt: string;
  selectedNodeId: string | null;
  roots: SerializedNode[];
}

export interface TransformSnapshot {
  position: Vec3;
  rotation: Vec3;
  scale: Vec3;
}

export interface MaterialPreset {
  id: string;
  name: string;
  category: string;
  previewColor: string;
  params: Partial<PBRMaterialParams>;
}

export const MATERIAL_PRESETS: MaterialPreset[] = [
  {
    id: 'obsidian-clearcoat',
    name: 'Obsidian Paint',
    category: 'Automotive',
    previewColor: '#171b22',
    params: { color: '#171b22', metalness: 0.72, roughness: 0.22, clearcoat: 1.0, clearcoatRoughness: 0.04, envMapIntensity: 1.25 },
  },
  {
    id: 'rosso-corsa',
    name: 'Rosso Corsa',
    category: 'Automotive',
    previewColor: '#9e191f',
    params: { color: '#9e191f', metalness: 0.45, roughness: 0.24, clearcoat: 1.0, clearcoatRoughness: 0.03, envMapIntensity: 1.3 },
  },
  {
    id: 'mirror-chrome',
    name: 'Mirror Chrome',
    category: 'Metals',
    previewColor: '#e2e6ed',
    params: { color: '#e2e6ed', metalness: 1.0, roughness: 0.04, clearcoat: 0.0, clearcoatRoughness: 0.1, envMapIntensity: 1.35 },
  },
  {
    id: 'brushed-titanium',
    name: 'Brushed Titanium',
    category: 'Metals',
    previewColor: '#8d939e',
    params: { color: '#8d939e', metalness: 0.94, roughness: 0.34, clearcoat: 0.0, clearcoatRoughness: 0.1, envMapIntensity: 1.1 },
  },
  {
    id: 'satin-carbon',
    name: 'Satin Carbon',
    category: 'Composites',
    previewColor: '#23262c',
    params: { color: '#23262c', metalness: 0.25, roughness: 0.42, clearcoat: 0.55, clearcoatRoughness: 0.22, envMapIntensity: 1.0 },
  },
  {
    id: 'raw-concrete',
    name: 'Architectural Concrete',
    category: 'Surface',
    previewColor: '#767a80',
    params: { color: '#767a80', metalness: 0.0, roughness: 0.88, clearcoat: 0.0, clearcoatRoughness: 0.5, envMapIntensity: 0.7 },
  },
  {
    id: 'amber-emissive',
    name: 'Amber DRL',
    category: 'Emissive',
    previewColor: '#ffaa3b',
    params: { color: '#ffaa3b', metalness: 0.1, roughness: 0.2, clearcoat: 0.8, emissive: '#ff9624', emissiveIntensity: 3.2, envMapIntensity: 1.0 },
  },
  {
    id: 'racing-slick',
    name: 'Tire Rubber',
    category: 'Automotive',
    previewColor: '#1b1d21',
    params: { color: '#1b1d21', metalness: 0.0, roughness: 0.9, clearcoat: 0.0, clearcoatRoughness: 0.5, envMapIntensity: 0.5 },
  },
];

export const DEFAULT_MATERIAL_PARAMS: PBRMaterialParams = {
  color: '#b8c0cc',
  roughness: 0.45,
  metalness: 0.1,
  clearcoat: 0.0,
  clearcoatRoughness: 0.12,
  emissive: '#000000',
  emissiveIntensity: 0.0,
  wireframe: false,
  envMapIntensity: 1.0,
};

export const DEFAULT_TERRAIN_PARAMS: TerrainParams = {
  mode: 'circuit',
  size: 680,
  segments: 112,
  heightScale: 28,
  padRadius: 22,
  roughnessAsphalt: 0.68,
  roughnessGrass: 0.9,
  roughnessRock: 0.8,
};

export const DEFAULT_TRACK_PARAMS: TrackParams = {
  trackWidth: 14,
  bankingScale: 1.0,
  curbWidth: 1.25,
  treeCount: 320,
  rockCount: 110,
  bushCount: 180,
  seed: 42,
  showBarriers: true,
  showProps: true,
  showFoliage: true,
};

export const DEFAULT_VEHICLE_PARAMS: VehiclePhysicsParams = {
  ...DEFAULT_BMW_M4_GT3_PARAMS,
};
