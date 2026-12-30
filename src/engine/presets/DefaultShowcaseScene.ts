import { SceneManager } from '../core/SceneManager';
import { LightNode } from '../nodes/LightNode';
import { CameraNode } from '../nodes/CameraNode';
import { TerrainNode } from '../nodes/TerrainNode';
import { TrackNode } from '../nodes/TrackNode';
import { VehicleNode } from '../nodes/VehicleNode';
import { ATMOSPHERE_PRESETS, WorldEnvironmentNode } from '../nodes/WorldEnvironmentNode';
import { DEFAULT_TERRAIN_PARAMS, DEFAULT_VEHICLE_PARAMS } from '../core/types';
import { PROTOTYPE_TRACK_SPLINE } from '../track/TrackSpline';
import { ACTIVE_RUT_SYSTEM } from '../terrain/SoftSurfaceRutSystem';

/**
 * Builds the default Biķernieku trase ("Ātruma aplis" / Auto trase, ~3.66 km) scene:
 * - Real OpenStreetMap layout + bare-earth smoothed Open-Meteo elevation changes (Riga, Latvia)
 * - Start/Finish pinned at (0, 0, 0) heading straight -Z with Spīdveja Stadions on the right (+X)
 * - Curved GPU-deformable Sand & Gravel runoff traps with live 3D rut carving
 * - Crisp Baltic afternoon daylight, Scots pine forest (Pinus sylvestris), triple-rail Armco & catch fences
 * - Playable Dinamika GT3 centered cleanly on the Start/Finish grid
 */
export function buildDefaultShowcaseScene(sceneManager: SceneManager): void {
  sceneManager.clear(true);

  const spline = PROTOTYPE_TRACK_SPLINE;

  // Bind the 3 high-resolution deformable rut maps tightly over Biķernieki's sand & gravel traps
  const rutBounds = spline.getCircuitRutMapBounds();
  ACTIVE_RUT_SYSTEM.configureCircuitRunoffMaps(
    rutBounds.sand,
    rutBounds.gravelWest,
    rutBounds.gravelEast,
  );

  // 1. Crisp Baltic Afternoon Daylight (matches Images 1–4; clean bright blue sky & subtle haze)
  const envNode = new WorldEnvironmentNode('World Environment', {
    ...ATMOSPHERE_PRESETS['Clear Noon'],
    sunElevation: 34,
    sunAzimuth: 148,
    exposure: 1.04,
    shadowDistance: 68,
    fogDensity: 0.00022,
    fogHeightFalloff: 0.024,
    fogBaseHeight: 2.0,
    cloudCoverage: 0.44,
    cloudDensity: 1.15,
    cloudSharpness: 0.72,
  });
  sceneManager.addNode(envNode, null, true);

  // 2. Primary Sun DirectionalLight (synced dynamically to AtmosphereSky)
  const sunNode = new LightNode('Sun Light', {
    lightType: 'directional',
    color: '#fff4e0',
    intensity: 4.2,
    castShadow: true,
    isSunLight: true,
  });
  sceneManager.addNode(sunNode, null, true);

  // 3. Flat Circuit Terrain + Curved GPU-Deformable Sand & Gravel Runoff Traps
  const terrainNode = new TerrainNode('Flat Circuit Terrain', {
    ...DEFAULT_TERRAIN_PARAMS,
    mode: 'circuit',
    size: 1600,
    segments: 200,
    heightScale: 0,
    padRadius: 260,
  });
  sceneManager.addNode(terrainNode, null, true);

  // 4. Simple Flat Race Circuit geometry + PCG perimeter trees
  const trackNode = new TrackNode(
    'Simple Flat Circuit',
    {
      trackWidth: 12.0,
      bankingScale: 0.0,
      curbWidth: 1.35,
      treeCount: 650,
      rockCount: 35,
      bushCount: 140,
      seed: 1966,
      showBarriers: true,
      showProps: true,
      showFoliage: true,
    },
    undefined,
    () => terrainNode.params,
  );
  sceneManager.addNode(trackNode, null, true);

  // 5. Playable Hero Vehicle: Dinamika GT3 centered at Start/Finish (0, 0, 0) heading straight -Z
  const sfPos = spline.startFinishPos;
  const sfTan = spline.startFinishTangent;
  const yawDeg = (Math.atan2(sfTan.x, sfTan.z) * 180) / Math.PI;

  const gt3 = new VehicleNode(
    'Dinamika GT3',
    { ...DEFAULT_VEHICLE_PARAMS },
    undefined,
    () => terrainNode.params,
  );
  gt3.setPosition(sfPos.x, sfPos.y + 0.06, sfPos.z);
  gt3.setRotationDegrees(0, yawDeg, 0);
  gt3.syncSpawnFromTransform();
  sceneManager.addNode(gt3, null, true);

  // 6. Hero Game Camera (chase view behind the Start/Finish line looking straight down -Z)
  const gameCam = new CameraNode('Main Game Camera', {
    fov: 52,
    near: 0.2,
    far: 3600,
    isActiveGameCamera: true,
  });
  gameCam.setPosition(
    sfPos.x - sfTan.x * 7.8,
    sfPos.y + 2.35,
    sfPos.z - sfTan.z * 7.8,
  );
  gameCam.object3D.lookAt(
    sfPos.x + sfTan.x * 20,
    sfPos.y + 1.0,
    sfPos.z + sfTan.z * 20,
  );
  sceneManager.addNode(gameCam, null, true);

  sceneManager.notifyHierarchyChanged();
  sceneManager.selectNode(gt3.id);
}
