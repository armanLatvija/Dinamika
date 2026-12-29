import * as THREE from 'three/webgpu';
import { EventEmitter } from './EventEmitter';

interface CameraControllerEvents {
  speedChanged: number;
  [key: string]: unknown;
}

const MIN_SPEED = 1.5;
const MAX_SPEED = 120;
const DEG2RAD = Math.PI / 180;

/**
 * Unreal Engine 5-style viewport camera controller.
 * - Hold RMB + Drag: free look
 * - Hold RMB + WASD: fly forward/back/strafe
 * - Hold RMB + Q/E: descend/ascend
 * - Hold RMB + Shift: sprint (3x speed)
 * - Hold RMB + Scroll: adjust fly speed
 * - Alt + LMB + Drag: orbit around focus point
 * - MMB + Drag: pan
 * - Scroll (no RMB): dolly along forward axis
 */
export class EditorCameraController extends EventEmitter<CameraControllerEvents> {
  public readonly camera: THREE.PerspectiveCamera;
  private domElement: HTMLElement;
  private enabled = true;

  private flySpeed = 14;
  private yaw = 0;
  private pitch = 0;
  private readonly target = new THREE.Vector3(0, 1.0, 0);

  private isRightMouseDown = false;
  private isAltOrbit = false;
  private isMiddlePan = false;
  private lastX = 0;
  private lastY = 0;

  private readonly keysDown = new Set<string>();
  private readonly euler = new THREE.Euler(0, 0, 0, 'YXZ');

  // Optional smooth focus transition
  private focusAnim: {
    active: boolean;
    fromPos: THREE.Vector3;
    toPos: THREE.Vector3;
    fromTarget: THREE.Vector3;
    toTarget: THREE.Vector3;
    elapsed: number;
    duration: number;
  } | null = null;

  constructor(camera: THREE.PerspectiveCamera, domElement: HTMLElement) {
    super();
    this.camera = camera;
    this.domElement = domElement;
    this.syncAnglesFromCamera();
    this.bindEvents();
  }

  public get speed(): number {
    return this.flySpeed;
  }

  public get isFlying(): boolean {
    return this.isRightMouseDown;
  }

  public setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    if (!enabled) {
      this.keysDown.clear();
      this.isRightMouseDown = false;
      this.isAltOrbit = false;
      this.isMiddlePan = false;
    }
  }

  public setSpeed(speed: number): void {
    this.flySpeed = Math.max(MIN_SPEED, Math.min(MAX_SPEED, speed));
    this.emit('speedChanged', this.flySpeed);
  }

  public setPose(position: [number, number, number], lookAt: [number, number, number]): void {
    this.camera.position.set(position[0], position[1], position[2]);
    this.target.set(lookAt[0], lookAt[1], lookAt[2]);
    this.camera.lookAt(this.target);
    this.syncAnglesFromCamera();
    this.focusAnim = null;
  }

  public focusObject(object: THREE.Object3D): void {
    const box = new THREE.Box3().setFromObject(object);
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();

    if (box.isEmpty()) {
      object.getWorldPosition(center);
      size.set(2, 2, 2);
    } else {
      box.getCenter(center);
      box.getSize(size);
    }

    const radius = Math.max(1.2, size.length() * 0.5);
    const fovRad = this.camera.fov * DEG2RAD;
    const distance = Math.max(3.5, Math.min(60, (radius / Math.sin(fovRad * 0.5)) * 1.35));

    const forward = new THREE.Vector3();
    this.camera.getWorldDirection(forward);
    const desiredPos = center.clone().addScaledVector(forward, -distance);

    this.focusAnim = {
      active: true,
      fromPos: this.camera.position.clone(),
      toPos: desiredPos,
      fromTarget: this.target.clone(),
      toTarget: center,
      elapsed: 0,
      duration: 0.32,
    };
  }

  public syncAnglesFromCamera(): void {
    this.euler.setFromQuaternion(this.camera.quaternion, 'YXZ');
    this.yaw = this.euler.y;
    this.pitch = this.euler.x;
  }

  public update(dt: number, overrideCamera?: THREE.PerspectiveCamera): void {
    const cam = overrideCamera ?? this.camera;

    if (this.focusAnim && this.focusAnim.active && !overrideCamera) {
      this.focusAnim.elapsed += dt;
      const t = Math.min(1, this.focusAnim.elapsed / this.focusAnim.duration);
      // Cubic ease-out
      const ease = 1 - Math.pow(1 - t, 3);
      this.camera.position.lerpVectors(this.focusAnim.fromPos, this.focusAnim.toPos, ease);
      this.target.lerpVectors(this.focusAnim.fromTarget, this.focusAnim.toTarget, ease);
      this.camera.lookAt(this.target);
      this.syncAnglesFromCamera();
      if (t >= 1) this.focusAnim = null;
      return;
    }

    if (!this.enabled) return;

    // Apply fly movement when RMB is held (or in PIE mode directly with WASD)
    if (this.isRightMouseDown || overrideCamera) {
      const forward = new THREE.Vector3();
      const right = new THREE.Vector3();
      cam.getWorldDirection(forward);
      right.crossVectors(forward, new THREE.Vector3(0, 1, 0)).normalize();

      const move = new THREE.Vector3();
      if (this.keysDown.has('KeyW')) move.add(forward);
      if (this.keysDown.has('KeyS')) move.sub(forward);
      if (this.keysDown.has('KeyD')) move.add(right);
      if (this.keysDown.has('KeyA')) move.sub(right);
      if (this.keysDown.has('KeyE')) move.y += 1;
      if (this.keysDown.has('KeyQ')) move.y -= 1;

      if (move.lengthSq() > 0) {
        move.normalize();
        const boost = this.keysDown.has('ShiftLeft') || this.keysDown.has('ShiftRight') ? 2.8 : 1.0;
        const delta = this.flySpeed * boost * dt;
        cam.position.addScaledVector(move, delta);
        if (!overrideCamera) {
          this.target.addScaledVector(move, delta);
        }
      }
    }
  }

  private bindEvents(): void {
    this.domElement.addEventListener('pointerdown', this.onPointerDown);
    window.addEventListener('pointermove', this.onPointerMove);
    window.addEventListener('pointerup', this.onPointerUp);
    this.domElement.addEventListener('wheel', this.onWheel, { passive: false });
    this.domElement.addEventListener('contextmenu', this.onContextMenu);
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('blur', this.onWindowBlur);
  }

  private onContextMenu = (e: MouseEvent): void => {
    e.preventDefault();
  };

  private onPointerDown = (e: PointerEvent): void => {
    if (!this.enabled) return;
    this.lastX = e.clientX;
    this.lastY = e.clientY;

    if (e.button === 2) {
      this.isRightMouseDown = true;
      this.focusAnim = null;
      this.syncAnglesFromCamera();
      this.domElement.style.cursor = 'grabbing';
    } else if (e.button === 0 && e.altKey) {
      this.isAltOrbit = true;
      this.focusAnim = null;
      this.domElement.style.cursor = 'grabbing';
    } else if (e.button === 1) {
      this.isMiddlePan = true;
      this.focusAnim = null;
      this.domElement.style.cursor = 'move';
      e.preventDefault();
    }
  };

  private onPointerMove = (e: PointerEvent): void => {
    if (!this.enabled) return;
    const dx = e.clientX - this.lastX;
    const dy = e.clientY - this.lastY;
    this.lastX = e.clientX;
    this.lastY = e.clientY;

    if (this.isRightMouseDown) {
      const sensitivity = 0.0028;
      this.yaw -= dx * sensitivity;
      this.pitch = Math.max(
        -Math.PI * 0.495,
        Math.min(Math.PI * 0.495, this.pitch - dy * sensitivity),
      );
      this.euler.set(this.pitch, this.yaw, 0, 'YXZ');
      this.camera.quaternion.setFromEuler(this.euler);

      const forward = new THREE.Vector3();
      this.camera.getWorldDirection(forward);
      const dist = Math.max(4, this.camera.position.distanceTo(this.target));
      this.target.copy(this.camera.position).addScaledVector(forward, dist);
    } else if (this.isAltOrbit) {
      const offset = this.camera.position.clone().sub(this.target);
      const spherical = new THREE.Spherical().setFromVector3(offset);
      spherical.theta -= dx * 0.0055;
      spherical.phi = Math.max(0.08, Math.min(Math.PI - 0.08, spherical.phi - dy * 0.0055));
      offset.setFromSpherical(spherical);
      this.camera.position.copy(this.target).add(offset);
      this.camera.lookAt(this.target);
      this.syncAnglesFromCamera();
    } else if (this.isMiddlePan) {
      const dist = this.camera.position.distanceTo(this.target);
      const panScale = Math.max(0.005, dist * 0.0012);
      const right = new THREE.Vector3();
      const up = new THREE.Vector3();
      this.camera.matrix.extractBasis(right, up, new THREE.Vector3());
      const panDelta = right.multiplyScalar(-dx * panScale).add(up.multiplyScalar(dy * panScale));
      this.camera.position.add(panDelta);
      this.target.add(panDelta);
    }
  };

  private onPointerUp = (e: PointerEvent): void => {
    if (e.button === 2) {
      this.isRightMouseDown = false;
    } else if (e.button === 0) {
      this.isAltOrbit = false;
    } else if (e.button === 1) {
      this.isMiddlePan = false;
    }
    if (!this.isRightMouseDown && !this.isAltOrbit && !this.isMiddlePan) {
      this.domElement.style.cursor = 'default';
    }
  };

  private onWheel = (e: WheelEvent): void => {
    if (!this.enabled) return;
    e.preventDefault();
    if (this.isRightMouseDown) {
      const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
      this.setSpeed(this.flySpeed * factor);
    } else {
      const forward = new THREE.Vector3();
      this.camera.getWorldDirection(forward);
      const step = Math.max(0.6, this.camera.position.distanceTo(this.target) * 0.12);
      const dir = e.deltaY < 0 ? 1 : -1;
      this.camera.position.addScaledVector(forward, dir * step);
      this.focusAnim = null;
    }
  };

  private onKeyDown = (e: KeyboardEvent): void => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    this.keysDown.add(e.code);
  };

  private onKeyUp = (e: KeyboardEvent): void => {
    this.keysDown.delete(e.code);
  };

  private onWindowBlur = (): void => {
    this.keysDown.clear();
    this.isRightMouseDown = false;
    this.isAltOrbit = false;
    this.isMiddlePan = false;
  };

  public dispose(): void {
    this.domElement.removeEventListener('pointerdown', this.onPointerDown);
    window.removeEventListener('pointermove', this.onPointerMove);
    window.removeEventListener('pointerup', this.onPointerUp);
    this.domElement.removeEventListener('wheel', this.onWheel);
    this.domElement.removeEventListener('contextmenu', this.onContextMenu);
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
    window.removeEventListener('blur', this.onWindowBlur);
  }
}
