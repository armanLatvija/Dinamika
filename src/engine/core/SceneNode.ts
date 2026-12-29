import * as THREE from 'three/webgpu';
import {
  NodeType,
  SerializedNode,
  TransformSnapshot,
  Vec3,
} from './types';

const RAD2DEG = 180 / Math.PI;
const DEG2RAD = Math.PI / 180;

export function generateUUID(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => {
    const r = (Math.random() * 16) | 0;
    const v = c === 'x' ? r : (r & 0x3) | 0x8;
    return v.toString(16);
  });
}

/**
 * Godot-inspired base scene graph node.
 * Strictly decoupled from React and editor UI concerns.
 */
export abstract class SceneNode {
  public readonly id: string;
  public name: string;
  public abstract readonly type: NodeType;
  public readonly object3D: THREE.Object3D;

  private _active = true;
  private _visible = true;
  private _parent: SceneNode | null = null;
  private _children: SceneNode[] = [];

  constructor(name: string, object3D: THREE.Object3D, id?: string) {
    this.id = id ?? generateUUID();
    this.name = name;
    this.object3D = object3D;
    this.object3D.name = name;
    this.tagObject3D();
  }

  public get parent(): SceneNode | null {
    return this._parent;
  }

  public get children(): readonly SceneNode[] {
    return this._children;
  }

  public get active(): boolean {
    return this._active;
  }

  public set active(value: boolean) {
    this._active = value;
  }

  public get visible(): boolean {
    return this._visible;
  }

  public set visible(value: boolean) {
    this._visible = value;
    this.object3D.visible = value;
  }

  public get position(): THREE.Vector3 {
    return this.object3D.position;
  }

  public get rotation(): THREE.Euler {
    return this.object3D.rotation;
  }

  public get scale(): THREE.Vector3 {
    return this.object3D.scale;
  }

  public setName(newName: string): void {
    this.name = newName;
    this.object3D.name = newName;
  }

  public setPosition(x: number, y: number, z: number): void {
    this.object3D.position.set(x, y, z);
    this.object3D.updateMatrixWorld(true);
  }

  public setRotationRadians(x: number, y: number, z: number): void {
    this.object3D.rotation.set(x, y, z);
    this.object3D.updateMatrixWorld(true);
  }

  public setRotationDegrees(x: number, y: number, z: number): void {
    this.object3D.rotation.set(x * DEG2RAD, y * DEG2RAD, z * DEG2RAD);
    this.object3D.updateMatrixWorld(true);
  }

  public getRotationDegrees(): Vec3 {
    return [
      Number((this.object3D.rotation.x * RAD2DEG).toFixed(3)),
      Number((this.object3D.rotation.y * RAD2DEG).toFixed(3)),
      Number((this.object3D.rotation.z * RAD2DEG).toFixed(3)),
    ];
  }

  public setScale(x: number, y: number, z: number): void {
    this.object3D.scale.set(x, y, z);
    this.object3D.updateMatrixWorld(true);
  }

  public getWorldPosition(target = new THREE.Vector3()): THREE.Vector3 {
    this.object3D.updateMatrixWorld(true);
    return this.object3D.getWorldPosition(target);
  }

  public getWorldQuaternion(target = new THREE.Quaternion()): THREE.Quaternion {
    this.object3D.updateMatrixWorld(true);
    return this.object3D.getWorldQuaternion(target);
  }

  public getWorldScale(target = new THREE.Vector3()): THREE.Vector3 {
    this.object3D.updateMatrixWorld(true);
    return this.object3D.getWorldScale(target);
  }

  public getTransformSnapshot(): TransformSnapshot {
    return {
      position: [this.object3D.position.x, this.object3D.position.y, this.object3D.position.z],
      rotation: [this.object3D.rotation.x, this.object3D.rotation.y, this.object3D.rotation.z],
      scale: [this.object3D.scale.x, this.object3D.scale.y, this.object3D.scale.z],
    };
  }

  public applyTransformSnapshot(snapshot: TransformSnapshot): void {
    this.object3D.position.set(snapshot.position[0], snapshot.position[1], snapshot.position[2]);
    this.object3D.rotation.set(snapshot.rotation[0], snapshot.rotation[1], snapshot.rotation[2]);
    this.object3D.scale.set(snapshot.scale[0], snapshot.scale[1], snapshot.scale[2]);
    this.object3D.updateMatrixWorld(true);
  }

  public addChild(child: SceneNode): void {
    if (child === this) return;
    if (child._parent) {
      child._parent.removeChild(child);
    }
    child._parent = this;
    this._children.push(child);
    this.object3D.add(child.object3D);
    this.object3D.updateMatrixWorld(true);
  }

  public removeChild(child: SceneNode): void {
    const idx = this._children.indexOf(child);
    if (idx === -1) return;
    this._children.splice(idx, 1);
    child._parent = null;
    this.object3D.remove(child.object3D);
  }

  public isDescendantOf(possibleAncestor: SceneNode): boolean {
    let cursor = this._parent;
    while (cursor) {
      if (cursor === possibleAncestor) return true;
      cursor = cursor._parent;
    }
    return false;
  }

  /**
   * Tags this node's Object3D and all non-helper descendants with userData.nodeId
   * so viewport raycasting can resolve hits reliably back to the owning SceneNode.
   */
  public tagObject3D(): void {
    this.object3D.userData.nodeId = this.id;
    this.object3D.traverse((child) => {
      if (!child.userData.isEditorHelper) {
        child.userData.nodeId = this.id;
      }
    });
  }

  public setEditorHelpersVisible(visible: boolean): void {
    this.object3D.traverse((child) => {
      if (child.userData.isEditorHelper) {
        child.visible = visible;
      }
    });
  }

  public traverse(callback: (node: SceneNode) => void): void {
    callback(this);
    for (const child of this._children) {
      child.traverse(callback);
    }
  }

  public serializeBase(): SerializedNode {
    return {
      id: this.id,
      name: this.name,
      type: this.type,
      active: this._active,
      visible: this._visible,
      position: [this.object3D.position.x, this.object3D.position.y, this.object3D.position.z],
      rotation: [this.object3D.rotation.x, this.object3D.rotation.y, this.object3D.rotation.z],
      scale: [this.object3D.scale.x, this.object3D.scale.y, this.object3D.scale.z],
      children: this._children.map((c) => c.serialize()),
    };
  }

  public serialize(): SerializedNode {
    return this.serializeBase();
  }

  public getSubType(): string | undefined {
    return undefined;
  }

  public dispose(): void {
    for (const child of [...this._children]) {
      child.dispose();
    }
    this._children = [];
    this._parent = null;
  }
}
