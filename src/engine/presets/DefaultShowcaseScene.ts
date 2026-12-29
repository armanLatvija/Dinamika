import { SceneManager } from '../core/SceneManager';
import { LightNode } from '../nodes/LightNode';
import { CameraNode } from '../nodes/CameraNode';
import { TerrainNode } from '../nodes/TerrainNode';
import { VehicleNode } from '../nodes/VehicleNode';
import { ATMOSPHERE_PRESETS, WorldEnvironmentNode } from '../nodes/WorldEnvironmentNode';
import { DEFAULT_TERRAIN_PARAMS, DEFAULT_VEHICLE_PARAMS } from '../core/types';

/**
 * Builds the default Golden Hour Dinamika Vehicle Testing Ground scene:
 * - Expansive flat proving-ground tarmac (260 m radius, exact y = 0) with TSL painted
 *   50 m & 100 m skidpad rings and central acceleration/braking lane
 * - Smooth gravel shoulder transitioning into rolling perimeter hills forming the world bounds
 * - Playable Dinamika GT3 (BMW M4 GT3 physics @ 360 Hz, dinamika_car_2.glb + 17-bone rig)
 *   centered at origin heading -Z down the test lane
 */
export function buildDefaultShowcaseScene(sceneManager: SceneManager): void {
  sceneManager.clear(true);

  // 1. World Environment (Golden Hour, crisp shadows across proving ground)
  const envNode = new WorldEnvironmentNode('World Environment', {
    ...ATMOSPHERE_PRESETS['Golden Hour'],
    shadowDistance: 85,
    fogDensity: 0.0014,
    fogHeightFalloff: 0.025,
    fogBaseHeight: 6.0,
  });
  sceneManager.addNode(envNode, null, true);

  // 2. Primary Sun DirectionalLight (synced dynamically to AtmosphereSky)
  const sunNode = new LightNode('Sun Light', {
    lightType: 'directional',
    color: '#ffab60',
    intensity: 4.1,
    castShadow: true,
    isSunLight: true,
  });
  sceneManager.addNode(sunNode, null, true);

  // 3. Expansive Flat Vehicle Testing Ground with Perimeter Hills
  const terrainNode = new TerrainNode('Vehicle Testing Ground', {
    ...DEFAULT_TERRAIN_PARAMS,
    mode: 'proving_ground',
    size: 960,
    segments: 128,
    heightScale: 48,
    padRadius: 260,
  });
  sceneManager.addNode(terrainNode, null, true);

  // 4. Playable Hero Vehicle: Dinamika GT3 (dinamika_car_2.glb + 17-bone rig) at origin
  const gt3 = new VehicleNode(
    'Dinamika GT3',
    { ...DEFAULT_VEHICLE_PARAMS },
    undefined,
    () => terrainNode.params,
  );
  gt3.setPosition(0, 0.0, 0);
  gt3.setRotationDegrees(0, 180, 0);
  gt3.syncSpawnFromTransform();
  sceneManager.addNode(gt3, null, true);

  // 5. Hero Game Camera (chase view behind origin looking down the test lane)
  const gameCam = new CameraNode('Main Game Camera', {
    fov: 52,
    near: 0.2,
    far: 3200,
    isActiveGameCamera: true,
  });
  gameCam.setPosition(0, 2.35, 7.3);
  gameCam.object3D.lookAt(0, 1.0, -8.0);
  sceneManager.addNode(gameCam, null, true);

  sceneManager.notifyHierarchyChanged();
  sceneManager.selectNode(gt3.id);
}
