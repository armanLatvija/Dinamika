import { SceneManager } from './SceneManager';
import { SceneNode } from './SceneNode';
import { SerializedNode, SerializedScene } from './types';
import { GroupNode } from '../nodes/GroupNode';
import { MeshNode } from '../nodes/MeshNode';
import { LightNode } from '../nodes/LightNode';
import { CameraNode } from '../nodes/CameraNode';
import { TerrainNode } from '../nodes/TerrainNode';
import { TrackNode } from '../nodes/TrackNode';
import { VehicleNode } from '../nodes/VehicleNode';
import { ATMOSPHERE_PRESETS, WorldEnvironmentNode } from '../nodes/WorldEnvironmentNode';
import { EngineLogger } from './Logger';

const SCHEMA_VERSION = 1;
const AUTOSAVE_KEY = 'dinamika_engine_autosave_v1';

export class Serializer {
  public static serializeScene(sceneManager: SceneManager, sceneName = 'Untitled Scene'): SerializedScene {
    return {
      version: SCHEMA_VERSION,
      engine: 'Dinamika Engine',
      name: sceneName,
      savedAt: new Date().toISOString(),
      selectedNodeId: sceneManager.selectedNodeId,
      roots: sceneManager.rootNodes.map((root) => root.serialize()),
    };
  }

  public static deserializeNode(data: SerializedNode, regenerateIds = false): SceneNode {
    const id = regenerateIds ? undefined : data.id;
    let node: SceneNode;

    switch (data.type) {
      case 'group':
        node = new GroupNode(data.name, id);
        break;
      case 'mesh': {
        const meshData = data.mesh;
        node = new MeshNode(data.name, {
          id,
          primitiveType: meshData?.primitiveType ?? 'box',
          geometryParams: meshData?.geometryParams,
          material: meshData?.material,
          castShadow: meshData?.castShadow ?? true,
          receiveShadow: meshData?.receiveShadow ?? true,
          assetName: meshData?.assetName,
        });
        break;
      }
      case 'light':
        node = new LightNode(data.name, data.light, id);
        break;
      case 'camera':
        node = new CameraNode(data.name, data.camera, id);
        break;
      case 'terrain':
        node = new TerrainNode(data.name, data.terrain, id);
        break;
      case 'track':
        node = new TrackNode(data.name, data.track, id);
        break;
      case 'vehicle':
        node = new VehicleNode(data.name, data.vehicle, id);
        break;
      case 'world_environment':
        node = new WorldEnvironmentNode(
          data.name,
          data.environment ?? ATMOSPHERE_PRESETS['Golden Hour'],
          id,
        );
        break;
      default:
        node = new GroupNode(data.name, id);
        break;
    }

    node.active = data.active ?? true;
    node.visible = data.visible ?? true;
    node.setPosition(data.position[0], data.position[1], data.position[2]);
    node.setRotationRadians(data.rotation[0], data.rotation[1], data.rotation[2]);
    node.setScale(data.scale[0], data.scale[1], data.scale[2]);

    for (const childData of data.children ?? []) {
      const child = Serializer.deserializeNode(childData, regenerateIds);
      node.addChild(child);
    }

    return node;
  }

  public static loadIntoSceneManager(sceneManager: SceneManager, data: SerializedScene): void {
    sceneManager.clear(true);
    for (const rootData of data.roots) {
      const node = Serializer.deserializeNode(rootData, false);
      sceneManager.addNode(node, null, true);
    }
    sceneManager.notifyHierarchyChanged();
    if (data.selectedNodeId && sceneManager.getNodeById(data.selectedNodeId)) {
      sceneManager.selectNode(data.selectedNodeId);
    }
  }

  public static toJSON(sceneManager: SceneManager, sceneName = 'DinamikaScene'): string {
    return JSON.stringify(Serializer.serializeScene(sceneManager, sceneName), null, 2);
  }

  public static parseJSON(json: string): SerializedScene {
    const parsed = JSON.parse(json) as SerializedScene;
    if (!parsed || !Array.isArray(parsed.roots)) {
      throw new Error('Invalid .dinamika.json scene format.');
    }
    return parsed;
  }

  public static downloadSceneJSON(sceneManager: SceneManager, filename = 'scene.dinamika.json'): void {
    const json = Serializer.toJSON(sceneManager, filename.replace(/\.dinamika\.json$/i, ''));
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename.endsWith('.json') ? filename : `${filename}.dinamika.json`;
    a.click();
    URL.revokeObjectURL(url);
    EngineLogger.info('Serializer', `Saved scene to ${a.download}`);
  }

  public static saveToLocalStorage(sceneManager: SceneManager): void {
    try {
      const json = Serializer.toJSON(sceneManager, 'Autosave');
      localStorage.setItem(AUTOSAVE_KEY, json);
    } catch (err) {
      EngineLogger.warn('Serializer', `LocalStorage autosave failed: ${String(err)}`);
    }
  }

  public static loadFromLocalStorage(): SerializedScene | null {
    try {
      const raw = localStorage.getItem(AUTOSAVE_KEY);
      if (!raw) return null;
      return Serializer.parseJSON(raw);
    } catch {
      return null;
    }
  }

  public static clearAutosave(): void {
    try {
      localStorage.removeItem(AUTOSAVE_KEY);
    } catch {
      // ignore
    }
  }
}
