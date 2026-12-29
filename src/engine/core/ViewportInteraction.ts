import * as THREE from 'three/webgpu';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { SceneManager } from './SceneManager';
import { SceneNode } from './SceneNode';
import { CommandHistory, LambdaCommand } from './CommandHistory';
import { TransformMode, TransformSnapshot, TransformSpace } from './types';
import { WorldEnvironmentNode } from '../nodes/WorldEnvironmentNode';
import { TerrainNode } from '../nodes/TerrainNode';
import { TrackNode } from '../nodes/TrackNode';

const DEG2RAD = Math.PI / 180;

/**
 * Handles viewport raycast selection, BoxHelper highlight outline,
 * toggleable ground GridHelper, and TransformControls gizmo synced with Undo/Redo.
 */
export class ViewportInteraction {
  public readonly transformControls: TransformControls;
  public readonly gridHelper: THREE.GridHelper;
  private readonly selectionBox: THREE.BoxHelper;

  private readonly sceneManager: SceneManager;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly domElement: HTMLElement;
  private readonly history: CommandHistory;

  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNDC = new THREE.Vector2();

  private mode: TransformMode = 'translate';
  private space: TransformSpace = 'world';
  private snapEnabled = false;
  private gridVisible = true;
  private enabled = true;

  private pointerDownPos = { x: 0, y: 0 };
  private dragStartSnapshot: TransformSnapshot | null = null;
  private draggingNode: SceneNode | null = null;
  private isGizmoDragging = false;

  private readonly onTransformLiveUpdate: (node: SceneNode) => void;
  private readonly onGizmoDraggingChanged: (dragging: boolean) => void;

  constructor(
    sceneManager: SceneManager,
    camera: THREE.PerspectiveCamera,
    domElement: HTMLElement,
    history: CommandHistory,
    callbacks: {
      onTransformLiveUpdate: (node: SceneNode) => void;
      onGizmoDraggingChanged: (dragging: boolean) => void;
    },
  ) {
    this.sceneManager = sceneManager;
    this.camera = camera;
    this.domElement = domElement;
    this.history = history;
    this.onTransformLiveUpdate = callbacks.onTransformLiveUpdate;
    this.onGizmoDraggingChanged = callbacks.onGizmoDraggingChanged;

    // Ground grid helper
    this.gridHelper = new THREE.GridHelper(120, 60, '#475569', '#252c38');
    this.gridHelper.position.y = 0.015;
    this.gridHelper.name = '__editor_grid__';
    this.gridHelper.userData.isEditorHelper = true;
    const gridMat = this.gridHelper.material as THREE.Material;
    gridMat.transparent = true;
    gridMat.opacity = 0.38;
    gridMat.depthWrite = false;
    this.sceneManager.threeScene.add(this.gridHelper);

    // Selection highlight box
    this.selectionBox = new THREE.BoxHelper(new THREE.Object3D(), new THREE.Color('#f59e0b'));
    this.selectionBox.visible = false;
    this.selectionBox.name = '__selection_box__';
    this.selectionBox.userData.isEditorHelper = true;
    this.sceneManager.threeScene.add(this.selectionBox);

    // TransformControls gizmo
    this.transformControls = new TransformControls(camera, domElement);
    this.transformControls.setSize(0.85);
    this.transformControls.setMode('translate');
    this.transformControls.setSpace('world');

    const tcHelper = this.transformControls.getHelper();
    tcHelper.name = '__transform_controls__';
    tcHelper.userData.isEditorHelper = true;
    tcHelper.traverse((child) => {
      child.userData.isEditorHelper = true;
    });
    this.sceneManager.threeScene.add(tcHelper);

    this.transformControls.addEventListener('dragging-changed', (event) => {
      const dragging = Boolean((event as { value: unknown }).value);
      this.isGizmoDragging = dragging;
      this.onGizmoDraggingChanged(dragging);

      if (dragging) {
        const node = this.sceneManager.selectedNode;
        if (node) {
          this.draggingNode = node;
          this.dragStartSnapshot = node.getTransformSnapshot();
        }
      } else if (this.draggingNode && this.dragStartSnapshot) {
        const node = this.draggingNode;
        const before = this.dragStartSnapshot;
        const after = node.getTransformSnapshot();
        this.draggingNode = null;
        this.dragStartSnapshot = null;

        const changed =
          Math.abs(before.position[0] - after.position[0]) > 1e-4 ||
          Math.abs(before.position[1] - after.position[1]) > 1e-4 ||
          Math.abs(before.position[2] - after.position[2]) > 1e-4 ||
          Math.abs(before.rotation[0] - after.rotation[0]) > 1e-4 ||
          Math.abs(before.rotation[1] - after.rotation[1]) > 1e-4 ||
          Math.abs(before.rotation[2] - after.rotation[2]) > 1e-4 ||
          Math.abs(before.scale[0] - after.scale[0]) > 1e-4 ||
          Math.abs(before.scale[1] - after.scale[1]) > 1e-4 ||
          Math.abs(before.scale[2] - after.scale[2]) > 1e-4;

        if (changed) {
          this.history.pushAlreadyExecuted(
            new LambdaCommand(
              `Transform ${node.name}`,
              () => {
                node.applyTransformSnapshot(after);
                this.onTransformLiveUpdate(node);
              },
              () => {
                node.applyTransformSnapshot(before);
                this.onTransformLiveUpdate(node);
              },
            ),
          );
        }
      }
    });

    this.transformControls.addEventListener('objectChange', () => {
      const node = this.sceneManager.selectedNode;
      if (node) {
        this.onTransformLiveUpdate(node);
      }
    });

    this.domElement.addEventListener('pointerdown', this.onPointerDown);
    this.domElement.addEventListener('pointerup', this.onPointerUp);
  }

  public getMode(): TransformMode {
    return this.mode;
  }

  public getSpace(): TransformSpace {
    return this.space;
  }

  public isSnapEnabled(): boolean {
    return this.snapEnabled;
  }

  public isGridVisible(): boolean {
    return this.gridVisible;
  }

  public setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    const helper = this.transformControls.getHelper();
    this.transformControls.enabled = enabled;
    if (!enabled) {
      this.transformControls.detach();
      helper.visible = false;
      this.selectionBox.visible = false;
      this.gridHelper.visible = false;
    } else {
      this.gridHelper.visible = this.gridVisible;
      this.syncSelection(this.sceneManager.selectedNode);
    }
  }

  public setMode(mode: TransformMode): void {
    this.mode = mode;
    if (mode !== 'select') {
      this.transformControls.setMode(mode);
    }
    this.syncSelection(this.sceneManager.selectedNode);
  }

  public setSpace(space: TransformSpace): void {
    this.space = space;
    this.transformControls.setSpace(space);
  }

  public setSnapEnabled(enabled: boolean): void {
    this.snapEnabled = enabled;
    if (enabled) {
      this.transformControls.setTranslationSnap(0.5);
      this.transformControls.setRotationSnap(15 * DEG2RAD);
      this.transformControls.setScaleSnap(0.1);
    } else {
      this.transformControls.setTranslationSnap(null);
      this.transformControls.setRotationSnap(null);
      this.transformControls.setScaleSnap(null);
    }
  }

  public setGridVisible(visible: boolean): void {
    this.gridVisible = visible;
    this.gridHelper.visible = this.enabled && visible;
  }

  public syncSelection(node: SceneNode | null): void {
    const helper = this.transformControls.getHelper();

    if (!this.enabled || !node || node instanceof WorldEnvironmentNode) {
      this.transformControls.detach();
      helper.visible = false;
      this.selectionBox.visible = false;
      return;
    }

    if (this.mode !== 'select') {
      this.transformControls.attach(node.object3D);
      helper.visible = true;
    } else {
      this.transformControls.detach();
      helper.visible = false;
    }

    if (node instanceof TerrainNode || node instanceof TrackNode) {
      this.selectionBox.visible = false;
    } else {
      this.selectionBox.setFromObject(node.object3D);
      this.selectionBox.visible = true;
    }
  }

  public update(): void {
    if (!this.enabled) return;
    const selected = this.sceneManager.selectedNode;
    if (
      selected &&
      !(selected instanceof WorldEnvironmentNode) &&
      !(selected instanceof TerrainNode) &&
      !(selected instanceof TrackNode)
    ) {
      this.selectionBox.setFromObject(selected.object3D);
      this.selectionBox.visible = true;
    } else {
      this.selectionBox.visible = false;
    }
  }

  private onPointerDown = (e: PointerEvent): void => {
    if (!this.enabled || e.button !== 0 || e.altKey) return;
    this.pointerDownPos = { x: e.clientX, y: e.clientY };
  };

  private onPointerUp = (e: PointerEvent): void => {
    if (!this.enabled || e.button !== 0 || e.altKey || this.isGizmoDragging) return;

    const moveDist = Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y);
    if (moveDist > 5) return; // drag, not click

    const rect = this.domElement.getBoundingClientRect();
    this.pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

    this.raycaster.setFromCamera(this.pointerNDC, this.camera);

    const candidates: THREE.Object3D[] = [];
    for (const root of this.sceneManager.rootNodes) {
      root.object3D.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh && !obj.userData.isEditorHelper && obj.visible) {
          candidates.push(obj);
        }
      });
    }

    const hits = this.raycaster.intersectObjects(candidates, false);
    if (hits.length === 0) {
      this.sceneManager.selectNode(null);
      return;
    }

    // Prefer non-terrain / non-track hits over huge ground meshes
    let pickedNode: SceneNode | null = null;
    for (const hit of hits) {
      const node = this.sceneManager.findNodeByObject3D(hit.object);
      if (!node) continue;
      if (!(node instanceof TerrainNode) && !(node instanceof TrackNode)) {
        pickedNode = node;
        break;
      }
      if (!pickedNode) {
        pickedNode = node;
      }
    }

    this.sceneManager.selectNode(pickedNode?.id ?? null);
  };

  public dispose(): void {
    this.domElement.removeEventListener('pointerdown', this.onPointerDown);
    this.domElement.removeEventListener('pointerup', this.onPointerUp);
    this.transformControls.detach();
    this.transformControls.dispose();
    this.sceneManager.threeScene.remove(this.transformControls.getHelper());
    this.sceneManager.threeScene.remove(this.gridHelper);
    this.sceneManager.threeScene.remove(this.selectionBox);
    this.gridHelper.geometry.dispose();
    (this.gridHelper.material as THREE.Material).dispose();
    this.selectionBox.geometry.dispose();
    (this.selectionBox.material as THREE.Material).dispose();
  }
}
