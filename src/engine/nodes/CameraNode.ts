import * as THREE from 'three/webgpu';
import { SceneNode } from '../core/SceneNode';
import { CameraParams, NodeType, SerializedNode } from '../core/types';

function createCameraHelperGeometry(): THREE.LineSegments {
  const s = 0.5;
  const d = 1.05;
  const w = 0.65;
  const h = 0.38;
  const pts: number[] = [
    // Frustum rays from origin
    0, 0, 0, -w, h, -d,
    0, 0, 0, w, h, -d,
    0, 0, 0, w, -h, -d,
    0, 0, 0, -w, -h, -d,
    // Far frame
    -w, h, -d, w, h, -d,
    w, h, -d, w, -h, -d,
    w, -h, -d, -w, -h, -d,
    -w, -h, -d, -w, h, -d,
    // Up chevron
    -w * s, h * 1.15, -d, 0, h * 1.55, -d,
    w * s, h * 1.15, -d, 0, h * 1.55, -d,
  ];
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  const mat = new THREE.LineBasicNodeMaterial({ color: new THREE.Color('#22d3ee') });
  const segs = new THREE.LineSegments(geo, mat);
  segs.userData.isEditorHelper = true;
  segs.name = '__camera_helper__';
  return segs;
}

/**
 * Perspective game camera node used during Play-in-Editor (PIE) mode.
 */
export class CameraNode extends SceneNode {
  public readonly type: NodeType = 'camera';
  public params: CameraParams;
  public readonly camera: THREE.PerspectiveCamera;
  private readonly helper: THREE.LineSegments;

  constructor(name = 'Camera', params: Partial<CameraParams> = {}, id?: string) {
    const resolved: CameraParams = {
      fov: params.fov ?? 52,
      near: params.near ?? 0.2,
      far: params.far ?? 3200,
      isActiveGameCamera: params.isActiveGameCamera ?? false,
    };

    const camera = new THREE.PerspectiveCamera(resolved.fov, 16 / 9, resolved.near, resolved.far);
    const helper = createCameraHelperGeometry();
    camera.add(helper);

    super(name, camera, id);
    this.params = resolved;
    this.camera = camera;
    this.helper = helper;
    this.tagObject3D();
  }

  public updateParams(patch: Partial<CameraParams>): void {
    this.params = { ...this.params, ...patch };
    if (patch.fov !== undefined) this.camera.fov = patch.fov;
    if (patch.near !== undefined) this.camera.near = patch.near;
    if (patch.far !== undefined) this.camera.far = patch.far;
    this.camera.updateProjectionMatrix();
  }

  public setAspect(aspect: number): void {
    this.camera.aspect = Math.max(0.1, aspect);
    this.camera.updateProjectionMatrix();
  }

  public override setEditorHelpersVisible(visible: boolean): void {
    this.helper.visible = visible;
  }

  public override serialize(): SerializedNode {
    const base = this.serializeBase();
    base.camera = { ...this.params };
    return base;
  }

  public override dispose(): void {
    super.dispose();
    this.helper.geometry.dispose();
    (this.helper.material as THREE.Material).dispose();
  }
}
