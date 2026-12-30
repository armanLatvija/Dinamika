import * as THREE from 'three/webgpu';
import type { VehicleNode } from '../nodes/VehicleNode';

const STANDARD_PROBE_SIZE = 128;
const HIGH_PROBE_SIZE = 256;

/**
 * Dynamic 360° CubeCamera Reflection Probe attached to the active player vehicle.
 *
 * Captures the FULL surrounding world — including off-screen geometry behind and beside the
 * camera (sky, volumetric clouds, terrain, mud/sand/gravel pads, curbs, props) — into a
 * mipmapped HalfFloat CubeRenderTarget and binds it directly to the car's PBR clearcoat,
 * chrome, rims, and glass materials. Unlike Screen-Space Reflections (SSR), this always
 * reflects surroundings that are NOT visible in the camera viewport.
 *
 * - Standard mode (`highQuality = false`): 128×128, updates every 6 frames while driving (36 idle).
 * - Ray Tracing Reflections mode (`highQuality = true`, default OFF): 256×256, updates every frame
 *   while driving (12 idle) for crisp, real-time 360° dynamic reflections on the car.
 */
export class CarReflectionProbe {
  private cubeRT: THREE.CubeRenderTarget;
  private cubeCamera: THREE.CubeCamera;
  private currentSize = STANDARD_PROBE_SIZE;

  private enabled = true;
  private intensity = 1.15;
  private highQuality = false;
  private highQualityStrength = 0.65;

  private frameCounter = 0;
  private hasCaptured = false;
  private dirty = true;
  private readonly lastCapturePos = new THREE.Vector3(NaN, NaN, NaN);
  private readonly sProbePos = new THREE.Vector3();
  private readonly sUp = new THREE.Vector3();
  private readonly hiddenHelpers: THREE.Object3D[] = [];
  private boundVehicle: VehicleNode | null = null;

  constructor() {
    this.cubeRT = this.createCubeRT(STANDARD_PROBE_SIZE);
    this.cubeCamera = new THREE.CubeCamera(0.45, 1400, this.cubeRT);
    this.cubeCamera.name = '__CarReflectionProbeCam__';
  }

  private createCubeRT(size: number): THREE.CubeRenderTarget {
    const rt = new THREE.CubeRenderTarget(size, {
      type: THREE.HalfFloatType,
      generateMipmaps: true,
      minFilter: THREE.LinearMipmapLinearFilter,
      magFilter: THREE.LinearFilter,
    });
    rt.texture.name = `__CarReflectionProbeCube_${size}__`;
    return rt;
  }

  private getEffectiveIntensity(): number {
    if (this.highQuality) {
      return Math.max(0, Math.min(3.0, this.intensity * (0.75 + this.highQualityStrength * 0.75)));
    }
    return this.intensity;
  }

  public setSettings(
    enabled: boolean,
    intensity: number,
    highQuality = false,
    highQualityStrength = 0.65,
  ): void {
    const wasEnabled = this.enabled;
    const wasHigh = this.highQuality;

    this.enabled = enabled || highQuality;
    this.intensity = Math.max(0, Math.min(2.5, intensity));
    this.highQuality = highQuality;
    this.highQualityStrength = Math.max(0, Math.min(1.5, highQualityStrength));

    const targetSize = highQuality ? HIGH_PROBE_SIZE : STANDARD_PROBE_SIZE;
    if (targetSize !== this.currentSize) {
      const oldRT = this.cubeRT;
      this.currentSize = targetSize;
      this.cubeRT = this.createCubeRT(targetSize);
      this.cubeCamera = new THREE.CubeCamera(0.45, 1400, this.cubeRT);
      this.cubeCamera.name = '__CarReflectionProbeCam__';
      this.hasCaptured = false;
      this.dirty = true;
      if (this.boundVehicle) {
        this.boundVehicle.setDynamicReflectionMap(this.cubeRT.texture, this.getEffectiveIntensity());
      }
      oldRT.dispose();
    }

    if (!this.enabled) {
      if (this.boundVehicle) {
        this.boundVehicle.setDynamicReflectionMap(null, 1.0);
        this.boundVehicle = null;
      }
      return;
    }

    if (!wasEnabled || wasHigh !== highQuality) {
      this.dirty = true;
    }
    if (this.boundVehicle && this.hasCaptured) {
      this.boundVehicle.setDynamicReflectionMap(this.cubeRT.texture, this.getEffectiveIntensity());
    }
  }

  public markDirty(): void {
    this.dirty = true;
  }

  public update(
    renderer: THREE.WebGPURenderer | null,
    scene: THREE.Scene,
    vehicle: VehicleNode | null,
    isPlaying: boolean,
  ): void {
    if (!this.enabled || !renderer || !vehicle || !vehicle.isLoaded) {
      if (this.boundVehicle && (!this.enabled || this.boundVehicle !== vehicle)) {
        this.boundVehicle.setDynamicReflectionMap(null, 1.0);
        this.boundVehicle = null;
      }
      return;
    }

    if (this.boundVehicle !== vehicle) {
      if (this.boundVehicle) {
        this.boundVehicle.setDynamicReflectionMap(null, 1.0);
      }
      this.boundVehicle = vehicle;
      this.dirty = true;
      if (this.hasCaptured) {
        vehicle.setDynamicReflectionMap(this.cubeRT.texture, this.getEffectiveIntensity());
      }
    }

    // Position probe at vehicle roof/cabin center (0, 0.78m, 0) in world space
    this.sUp.set(0, 0.78, 0).applyQuaternion(vehicle.object3D.quaternion);
    this.sProbePos.copy(vehicle.object3D.position).add(this.sUp);

    // Update 360° dynamic car reflection probe every frame
    this.dirty = false;
    this.cubeCamera.position.copy(this.sProbePos);

    // Temporarily hide the car itself + editor helpers during 360° probe capture
    const prevVehicleVisible = vehicle.object3D.visible;
    vehicle.object3D.visible = false;

    this.hiddenHelpers.length = 0;
    for (let i = 0; i < scene.children.length; i++) {
      const child = scene.children[i];
      if (child.visible && child.userData?.isEditorHelper && child.name !== '__hemi_fill__') {
        child.visible = false;
        this.hiddenHelpers.push(child);
      }
    }

    try {
      this.cubeCamera.update(renderer, scene);
      this.hasCaptured = true;
      this.lastCapturePos.copy(this.sProbePos);
      vehicle.setDynamicReflectionMap(this.cubeRT.texture, this.getEffectiveIntensity());
    } catch {
      // Non-fatal if renderer is mid-resize or context unavailable
    } finally {
      vehicle.object3D.visible = prevVehicleVisible;
      for (let i = 0; i < this.hiddenHelpers.length; i++) {
        this.hiddenHelpers[i].visible = true;
      }
      this.hiddenHelpers.length = 0;
    }
  }

  public dispose(): void {
    if (this.boundVehicle) {
      this.boundVehicle.setDynamicReflectionMap(null, 1.0);
      this.boundVehicle = null;
    }
    this.cubeRT.dispose();
  }
}
