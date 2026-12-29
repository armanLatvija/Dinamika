import * as THREE from 'three/webgpu';
import { SceneNode } from '../core/SceneNode';
import { NodeType } from '../core/types';

/**
 * Empty scene graph container node, analogous to Godot's Node3D / UE5 SceneComponent.
 */
export class GroupNode extends SceneNode {
  public readonly type: NodeType = 'group';

  constructor(name = 'Group', id?: string) {
    super(name, new THREE.Group(), id);
  }
}
