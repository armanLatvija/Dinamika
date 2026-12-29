import * as THREE from 'three/webgpu';
import { EventEmitter } from './EventEmitter';
import { SceneNode } from './SceneNode';
import { SceneTreeSnapshotItem } from './types';
import { CameraNode } from '../nodes/CameraNode';
import { LightNode } from '../nodes/LightNode';
import { WorldEnvironmentNode } from '../nodes/WorldEnvironmentNode';
import { TerrainNode } from '../nodes/TerrainNode';
import { VehicleNode } from '../nodes/VehicleNode';
import { EngineLogger } from './Logger';

interface SceneManagerEvents {
  hierarchyChanged: SceneTreeSnapshotItem[];
  selectionChanged: string | null;
  nodeChanged: SceneNode;
  environmentChanged: WorldEnvironmentNode;
  [key: string]: unknown;
}

/**
 * Owns the Three.js Scene and the Godot-style SceneNode tree.
 */
export class SceneManager extends EventEmitter<SceneManagerEvents> {
  public readonly threeScene: THREE.Scene;
  private roots: SceneNode[] = [];
  private readonly nodeMap = new Map<string, SceneNode>();
  private _selectedNodeId: string | null = null;
  private _environmentNode: WorldEnvironmentNode | null = null;
  private _activeGameCamera: CameraNode | null = null;
  private _sunLightNode: LightNode | null = null;
  private _terrainNode: TerrainNode | null = null;
  private _activeVehicle: VehicleNode | null = null;

  constructor() {
    super();
    this.threeScene = new THREE.Scene();
    this.threeScene.name = 'DinamikaScene';
  }

  public get rootNodes(): readonly SceneNode[] {
    return this.roots;
  }

  public get selectedNodeId(): string | null {
    return this._selectedNodeId;
  }

  public get selectedNode(): SceneNode | null {
    return this._selectedNodeId ? this.nodeMap.get(this._selectedNodeId) ?? null : null;
  }

  public get environmentNode(): WorldEnvironmentNode | null {
    return this._environmentNode;
  }

  public get activeGameCamera(): CameraNode | null {
    return this._activeGameCamera;
  }

  public get sunLightNode(): LightNode | null {
    return this._sunLightNode;
  }

  public get terrainNode(): TerrainNode | null {
    return this._terrainNode;
  }

  public get activeVehicle(): VehicleNode | null {
    return this._activeVehicle;
  }

  public get nodeCount(): number {
    return this.nodeMap.size;
  }

  public getNodeById(id: string): SceneNode | null {
    return this.nodeMap.get(id) ?? null;
  }

  public getAllNodes(): SceneNode[] {
    return Array.from(this.nodeMap.values());
  }

  public addNode(node: SceneNode, parent: SceneNode | null = null, silent = false): SceneNode {
    if (parent) {
      parent.addChild(node);
    } else {
      this.roots.push(node);
      this.threeScene.add(node.object3D);
    }

    node.traverse((n) => {
      this.nodeMap.set(n.id, n);
      this.registerSpecialNode(n);
    });

    if (!silent) {
      this.emitHierarchy();
    }
    return node;
  }

  public removeNode(nodeId: string, silent = false): SceneNode | null {
    const node = this.nodeMap.get(nodeId);
    if (!node) return null;

    if (node.parent) {
      node.parent.removeChild(node);
    } else {
      const idx = this.roots.indexOf(node);
      if (idx !== -1) this.roots.splice(idx, 1);
      this.threeScene.remove(node.object3D);
    }

    node.traverse((n) => {
      this.nodeMap.delete(n.id);
      if (this._environmentNode === n) this._environmentNode = null;
      if (this._activeGameCamera === n) this._activeGameCamera = null;
      if (this._sunLightNode === n) this._sunLightNode = null;
      if (this._terrainNode === n) this._terrainNode = null;
      if (this._activeVehicle === n) this._activeVehicle = null;
      if (this._selectedNodeId === n.id) {
        this._selectedNodeId = null;
        if (!silent) this.emit('selectionChanged', null);
      }
    });

    if (!silent) {
      this.emitHierarchy();
    }
    return node;
  }

  public reparentNode(nodeId: string, newParentId: string | null, keepWorldTransform = true): boolean {
    const node = this.nodeMap.get(nodeId);
    if (!node) return false;
    if (nodeId === newParentId) return false;

    const newParent = newParentId ? this.nodeMap.get(newParentId) ?? null : null;
    if (newParent && (newParent === node || newParent.isDescendantOf(node))) {
      EngineLogger.warn('Scene', 'Cannot reparent a node into one of its own descendants.');
      return false;
    }

    if (node.parent === newParent) return false;

    const worldPos = new THREE.Vector3();
    const worldQuat = new THREE.Quaternion();
    const worldScale = new THREE.Vector3();
    if (keepWorldTransform) {
      node.object3D.updateMatrixWorld(true);
      node.object3D.getWorldPosition(worldPos);
      node.object3D.getWorldQuaternion(worldQuat);
      node.object3D.getWorldScale(worldScale);
    }

    if (node.parent) {
      node.parent.removeChild(node);
    } else {
      const idx = this.roots.indexOf(node);
      if (idx !== -1) this.roots.splice(idx, 1);
      this.threeScene.remove(node.object3D);
    }

    if (newParent) {
      newParent.addChild(node);
    } else {
      this.roots.push(node);
      this.threeScene.add(node.object3D);
    }

    if (keepWorldTransform) {
      if (newParent) {
        newParent.object3D.updateMatrixWorld(true);
        const parentWorldInv = new THREE.Matrix4().copy(newParent.object3D.matrixWorld).invert();
        const worldMat = new THREE.Matrix4().compose(worldPos, worldQuat, worldScale);
        worldMat.premultiply(parentWorldInv);
        worldMat.decompose(node.object3D.position, node.object3D.quaternion, node.object3D.scale);
      } else {
        node.object3D.position.copy(worldPos);
        node.object3D.quaternion.copy(worldQuat);
        node.object3D.scale.copy(worldScale);
      }
      node.object3D.updateMatrixWorld(true);
    }

    this.emitHierarchy();
    return true;
  }

  public selectNode(nodeId: string | null): void {
    const resolved = nodeId && this.nodeMap.has(nodeId) ? nodeId : null;
    if (this._selectedNodeId === resolved) return;
    this._selectedNodeId = resolved;
    this.emit('selectionChanged', resolved);
  }

  public setActiveGameCamera(cameraNode: CameraNode | null): void {
    for (const node of this.nodeMap.values()) {
      if (node instanceof CameraNode) {
        node.params.isActiveGameCamera = node === cameraNode;
      }
    }
    this._activeGameCamera = cameraNode;
    this.emitHierarchy();
  }

  public findNodeByObject3D(obj: THREE.Object3D): SceneNode | null {
    let cursor: THREE.Object3D | null = obj;
    while (cursor) {
      if (cursor.userData?.isEditorHelper) return null;
      const nodeId = cursor.userData?.nodeId as string | undefined;
      if (nodeId) {
        return this.nodeMap.get(nodeId) ?? null;
      }
      cursor = cursor.parent;
    }
    return null;
  }

  public setEditorHelpersVisible(visible: boolean): void {
    for (const node of this.nodeMap.values()) {
      node.setEditorHelpersVisible(visible);
    }
  }

  public notifyNodeChanged(node: SceneNode): void {
    this.emit('nodeChanged', node);
    if (node instanceof WorldEnvironmentNode) {
      this.emit('environmentChanged', node);
    }
  }

  public notifyHierarchyChanged(): void {
    this.emitHierarchy();
  }

  public getTreeSnapshot(): SceneTreeSnapshotItem[] {
    const list: SceneTreeSnapshotItem[] = [];
    const visit = (node: SceneNode) => {
      list.push({
        id: node.id,
        name: node.name,
        type: node.type,
        visible: node.visible,
        active: node.active,
        parentId: node.parent?.id ?? null,
        childrenIds: node.children.map((c) => c.id),
        subType: node.getSubType(),
        isActiveGameCamera: node instanceof CameraNode ? node.params.isActiveGameCamera : undefined,
        isSunLight: node instanceof LightNode ? node.params.isSunLight : undefined,
      });
      for (const child of node.children) {
        visit(child);
      }
    };
    for (const root of this.roots) {
      visit(root);
    }
    return list;
  }

  public clear(disposeNodes = true): void {
    for (const root of this.roots) {
      this.threeScene.remove(root.object3D);
      if (disposeNodes) root.dispose();
    }
    this.roots = [];
    this.nodeMap.clear();
    this._selectedNodeId = null;
    this._environmentNode = null;
    this._activeGameCamera = null;
    this._sunLightNode = null;
    this._terrainNode = null;
    this._activeVehicle = null;
    this.emit('selectionChanged', null);
    this.emitHierarchy();
  }

  private registerSpecialNode(node: SceneNode): void {
    if (node instanceof WorldEnvironmentNode) {
      this._environmentNode = node;
    } else if (node instanceof CameraNode) {
      if (node.params.isActiveGameCamera || !this._activeGameCamera) {
        this._activeGameCamera = node;
      }
    } else if (node instanceof LightNode && node.params.isSunLight) {
      this._sunLightNode = node;
    } else if (node instanceof TerrainNode) {
      this._terrainNode = node;
    } else if (node instanceof VehicleNode) {
      this._activeVehicle = node;
    }
  }

  private emitHierarchy(): void {
    this.emit('hierarchyChanged', this.getTreeSnapshot());
  }
}
