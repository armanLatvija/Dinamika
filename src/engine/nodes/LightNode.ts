import * as THREE from 'three/webgpu';
import { CSMShadowNode } from 'three/addons/csm/CSMShadowNode.js';
import { SceneNode } from '../core/SceneNode';
import { LightParams, LightType, NodeType, SerializedNode, WorldEnvironmentParams } from '../core/types';

export const DEFAULT_LIGHT_PARAMS: Record<LightType, LightParams> = {
  directional: {
    lightType: 'directional',
    color: '#ffebd0',
    intensity: 3.4,
    distance: 0,
    decay: 2,
    angle: Math.PI / 5,
    penumbra: 0.35,
    castShadow: true,
    isSunLight: false,
  },
  point: {
    lightType: 'point',
    color: '#fff1dc',
    intensity: 18,
    distance: 28,
    decay: 2,
    angle: Math.PI / 5,
    penumbra: 0.35,
    castShadow: true,
    isSunLight: false,
  },
  spot: {
    lightType: 'spot',
    color: '#ffe8c2',
    intensity: 45,
    distance: 45,
    decay: 2,
    angle: Math.PI / 6,
    penumbra: 0.4,
    castShadow: true,
    isSunLight: false,
  },
};

function createLightIndicator(type: LightType, colorHex: string): THREE.Group {
  const helper = new THREE.Group();
  helper.userData.isEditorHelper = true;
  helper.name = '__light_helper__';

  const mat = new THREE.MeshBasicNodeMaterial({
    color: new THREE.Color(colorHex),
    wireframe: true,
  });

  const bulbGeo = new THREE.OctahedronGeometry(type === 'directional' ? 0.55 : 0.3, 0);
  const bulb = new THREE.Mesh(bulbGeo, mat);
  bulb.userData.isEditorHelper = true;
  helper.add(bulb);

  if (type === 'directional' || type === 'spot') {
    const dirGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, -1.8, 0),
    ]);
    const lineMat = new THREE.LineBasicNodeMaterial({ color: new THREE.Color(colorHex) });
    const ray = new THREE.Line(dirGeo, lineMat);
    ray.userData.isEditorHelper = true;
    helper.add(ray);
  }

  return helper;
}

/**
 * Scene light node supporting Directional, Point, and Spot lights with shadows
 * and an editor-only gizmo icon hidden during Play Mode.
 */
export class LightNode extends SceneNode {
  public readonly type: NodeType = 'light';
  public params: LightParams;
  public readonly light: THREE.DirectionalLight | THREE.PointLight | THREE.SpotLight;
  private readonly helperGroup: THREE.Group;
  private csmNode: CSMShadowNode | null = null;
  private lastCsmCamera: THREE.Camera | null = null;
  private lastCsmAspect = 0;
  private lastCsmFov = 0;
  private lastCsmNear = 0;

  // Player-following directional shadow tracking state (zero per-frame allocations)
  private readonly sunDir = new THREE.Vector3(0.4, 0.8, 0.4).normalize();
  private readonly shadowAnchor = new THREE.Vector3();
  private readonly sSnappedAnchor = new THREE.Vector3();
  private readonly sLightRight = new THREE.Vector3();
  private readonly sLightUp = new THREE.Vector3();
  private readonly sWorldUp = new THREE.Vector3(0, 1, 0);
  private readonly sAltUp = new THREE.Vector3(0, 0, 1);

  constructor(name: string, params: Partial<LightParams> & { lightType?: LightType } = {}, id?: string) {
    const lightType = params.lightType ?? 'point';
    const resolved: LightParams = {
      ...DEFAULT_LIGHT_PARAMS[lightType],
      ...params,
      lightType,
    };

    const container = new THREE.Group();
    let light: THREE.DirectionalLight | THREE.PointLight | THREE.SpotLight;
    let csmNode: CSMShadowNode | null = null;

    if (lightType === 'directional') {
      const dirLight = new THREE.DirectionalLight(resolved.color, resolved.intensity);
      dirLight.castShadow = resolved.castShadow;
      dirLight.shadow.mapSize.set(2048, 2048);
      dirLight.shadow.camera.near = 1;
      dirLight.shadow.camera.far = 650;
      const extent = 65;
      dirLight.shadow.camera.left = -extent;
      dirLight.shadow.camera.right = extent;
      dirLight.shadow.camera.top = extent;
      dirLight.shadow.camera.bottom = -extent;
      dirLight.shadow.bias = -0.00022;
      dirLight.shadow.normalBias = 0.018;
      dirLight.shadow.radius = 2.0;
      dirLight.target.position.set(0, 0, 0);

      if (resolved.isSunLight) {
        csmNode = new CSMShadowNode(dirLight, {
          cascades: 4,
          maxFar: 260,
          mode: 'practical',
          lightMargin: 120,
        });
        // Keep fade=false: CSMShadowNode._setupFade() computes margin=0.25*pow(cascade.x,2)=0 on Cascade 0,
        // causing 0/0 NaN that wipes out near-camera car shadows in WebGPU!
        csmNode.fade = false;
        (dirLight.shadow as unknown as { shadowNode?: CSMShadowNode }).shadowNode = csmNode;
      }

      container.add(dirLight);
      container.add(dirLight.target);
      light = dirLight;
    } else if (lightType === 'spot') {
      const spotLight = new THREE.SpotLight(
        resolved.color,
        resolved.intensity,
        resolved.distance,
        resolved.angle,
        resolved.penumbra,
        resolved.decay,
      );
      spotLight.castShadow = resolved.castShadow;
      spotLight.shadow.mapSize.set(1024, 1024);
      spotLight.shadow.bias = -0.0005;
      spotLight.target.position.set(0, -5, 0);
      container.add(spotLight);
      container.add(spotLight.target);
      light = spotLight;
    } else {
      const pointLight = new THREE.PointLight(
        resolved.color,
        resolved.intensity,
        resolved.distance,
        resolved.decay,
      );
      pointLight.castShadow = resolved.castShadow;
      pointLight.shadow.bias = -0.001;
      container.add(pointLight);
      light = pointLight;
    }

    const helperGroup = createLightIndicator(lightType, resolved.color);
    // Keep sun light helper hidden in viewport so it doesn't clutter the distant sky
    helperGroup.visible = !resolved.isSunLight;
    container.add(helperGroup);

    super(name, container, id);
    this.params = resolved;
    this.light = light;
    this.helperGroup = helperGroup;
    this.csmNode = csmNode;
    this.tagObject3D();
  }

  public updateParams(patch: Partial<LightParams>): void {
    this.params = { ...this.params, ...patch };
    if (patch.color !== undefined) {
      this.light.color.set(patch.color);
      this.helperGroup.traverse((child) => {
        if ((child as THREE.Mesh).isMesh) {
          const mat = (child as THREE.Mesh).material as THREE.MeshBasicNodeMaterial;
          mat.color.set(patch.color!);
        }
      });
    }
    if (patch.intensity !== undefined) this.light.intensity = patch.intensity;
    if (patch.castShadow !== undefined) this.light.castShadow = patch.castShadow;

    if (this.light instanceof THREE.PointLight) {
      if (patch.distance !== undefined) this.light.distance = patch.distance;
      if (patch.decay !== undefined) this.light.decay = patch.decay;
    } else if (this.light instanceof THREE.SpotLight) {
      if (patch.distance !== undefined) this.light.distance = patch.distance;
      if (patch.decay !== undefined) this.light.decay = patch.decay;
      if (patch.angle !== undefined) this.light.angle = patch.angle;
      if (patch.penumbra !== undefined) this.light.penumbra = patch.penumbra;
    }

    if (patch.isSunLight !== undefined) {
      this.helperGroup.visible = !patch.isSunLight;
    }
  }

  /**
   * Aligns this directional light from a unit vector pointing TOWARDS the sun,
   * anchored around the currently tracked player/camera position instead of world origin.
   */
  public syncSunDirection(sunDir: THREE.Vector3, color: THREE.Color, intensity: number): void {
    if (!(this.light instanceof THREE.DirectionalLight)) return;
    this.sunDir.copy(sunDir).normalize();
    this.applyAnchoredShadowTransform(this.shadowAnchor);
    this.light.color.copy(color);
    this.light.intensity = intensity;
    this.params.color = '#' + color.getHexString();
    this.params.intensity = Number(intensity.toFixed(2));
  }

  /**
   * Moves the sun directional shadow frustum to follow the player (or active camera)
   * with light-space texel snapping so shadows stay sharp everywhere on the map
   * without shimmering or clipping out past world origin.
   */
  public followShadowTarget(worldPos: THREE.Vector3): void {
    if (!(this.light instanceof THREE.DirectionalLight) || !this.params.isSunLight) return;
    this.shadowAnchor.copy(worldPos);
    this.applyAnchoredShadowTransform(this.shadowAnchor);
  }

  private applyAnchoredShadowTransform(targetPos: THREE.Vector3): void {
    if (!(this.light instanceof THREE.DirectionalLight)) return;
    const shadow = this.light.shadow;
    const cam = shadow.camera;
    const extent = Math.max(1, cam.right);
    const mapSize = Math.max(256, shadow.mapSize.x);
    const texelSize = (extent * 2) / mapSize;

    // Build orthonormal light-space basis and snap anchor to whole shadow texels
    const upRef = Math.abs(this.sunDir.y) > 0.98 ? this.sAltUp : this.sWorldUp;
    this.sLightRight.crossVectors(upRef, this.sunDir).normalize();
    this.sLightUp.crossVectors(this.sunDir, this.sLightRight).normalize();

    const snapU = Math.round(targetPos.dot(this.sLightRight) / texelSize) * texelSize;
    const snapV = Math.round(targetPos.dot(this.sLightUp) / texelSize) * texelSize;
    const snapD = Math.round(targetPos.dot(this.sunDir) / texelSize) * texelSize;

    this.sSnappedAnchor
      .copy(this.sLightRight)
      .multiplyScalar(snapU)
      .addScaledVector(this.sLightUp, snapV)
      .addScaledVector(this.sunDir, snapD);

    const pullBackDist = Math.max(85, extent * 1.8);
    this.object3D.position.set(0, 0, 0);
    this.light.position.copy(this.sSnappedAnchor).addScaledVector(this.sunDir, pullBackDist);
    this.light.target.position.copy(this.sSnappedAnchor);
    this.object3D.updateMatrixWorld(true);
  }

  /**
   * Fits all 4 CSM cascades tightly to the currently active camera (Editor or Play Mode)
   * with built-in light-space texel snapping whenever camera or lens parameters change.
   */
  public syncCSMCamera(camera: THREE.Camera): void {
    if (!this.csmNode || this.csmNode.mainFrustum === null) return;
    const persp = camera as THREE.PerspectiveCamera;
    const aspect = typeof persp.aspect === 'number' ? persp.aspect : 0;
    const fov = typeof persp.fov === 'number' ? persp.fov : 0;
    const near = typeof persp.near === 'number' ? persp.near : 0;

    if (
      camera !== this.lastCsmCamera ||
      Math.abs(aspect - this.lastCsmAspect) > 1e-4 ||
      Math.abs(fov - this.lastCsmFov) > 1e-3 ||
      Math.abs(near - this.lastCsmNear) > 1e-4
    ) {
      this.csmNode.camera = camera;
      this.csmNode.updateFrustums();
      this.lastCsmCamera = camera;
      this.lastCsmAspect = aspect;
      this.lastCsmFov = fov;
      this.lastCsmNear = near;
    }
  }

  /**
   * Applies live WorldEnvironment shadow configuration to the sun DirectionalLight
   * and all 4 CSM cascade shadow cameras (with per-cascade tuned depth/normal bias).
   */
  public applyShadowConfig(params: WorldEnvironmentParams): void {
    if (!(this.light instanceof THREE.DirectionalLight)) return;
    const shadow = this.light.shadow;
    const nextCast = params.shadowsEnabled && this.params.castShadow;
    if (this.light.castShadow !== nextCast) {
      this.light.castShadow = nextCast;
    }

    // Live uniform-backed shadow properties (zero recompile, zero allocation)
    shadow.bias = params.shadowBias;
    shadow.normalBias = params.shadowNormalBias;
    shadow.radius = params.shadowRadius;
    shadow.intensity = params.shadowIntensity;

    const targetMaxFar = Math.max(120, params.shadowDistance * 4.0);
    const size = params.shadowMapSize;

    // Sync all 4 CSM cascade lights when initialized
    if (this.csmNode) {
      let frustumDirty = false;
      if (Math.abs(this.csmNode.maxFar - targetMaxFar) > 0.5) {
        this.csmNode.maxFar = targetMaxFar;
        frustumDirty = true;
      }

      const cascadeFar = Math.max(650, targetMaxFar + this.csmNode.lightMargin * 2);
      for (let i = 0; i < this.csmNode.lights.length; i++) {
        const lShadow = this.csmNode.lights[i].shadow;
        if (!lShadow) continue;
        // Scale bias gently across deeper cascades to eliminate both acne and peter-panning
        lShadow.bias = params.shadowBias * (i + 1);
        lShadow.normalBias = params.shadowNormalBias * (1 + i * 0.35);
        lShadow.radius = params.shadowRadius;
        lShadow.intensity = params.shadowIntensity;
        if (lShadow.camera.far !== cascadeFar) {
          lShadow.camera.far = cascadeFar;
          lShadow.camera.updateProjectionMatrix();
        }
        if (lShadow.mapSize.x !== size || lShadow.mapSize.y !== size) {
          if (lShadow.map) {
            lShadow.map.dispose();
            lShadow.map = null;
          }
          lShadow.mapSize.set(size, size);
        }
      }

      if (frustumDirty && this.csmNode.mainFrustum !== null) {
        this.csmNode.updateFrustums();
      }
    }

    // Keep base directional shadow camera frustum in sync as fallback
    const extent = params.shadowDistance;
    const pullBackDist = Math.max(85, extent * 1.8);
    const targetFar = Math.max(240, pullBackDist * 2.5 + extent);
    const cam = shadow.camera;
    if (
      cam.right !== extent ||
      cam.left !== -extent ||
      cam.top !== extent ||
      cam.bottom !== -extent ||
      cam.far !== targetFar
    ) {
      cam.left = -extent;
      cam.right = extent;
      cam.top = extent;
      cam.bottom = -extent;
      cam.near = 1;
      cam.far = targetFar;
      cam.updateProjectionMatrix();
      this.applyAnchoredShadowTransform(this.shadowAnchor);
    }

    // Only reallocate base shadow map GPU texture when resolution actually changes
    if (shadow.mapSize.x !== size || shadow.mapSize.y !== size) {
      if (shadow.map) {
        shadow.map.dispose();
        shadow.map = null;
      }
      shadow.mapSize.set(size, size);
      this.applyAnchoredShadowTransform(this.shadowAnchor);
    }
  }

  public override setEditorHelpersVisible(visible: boolean): void {
    this.helperGroup.visible = visible && !this.params.isSunLight;
  }

  public override getSubType(): string {
    return this.params.lightType;
  }

  public override serialize(): SerializedNode {
    const base = this.serializeBase();
    base.light = { ...this.params };
    return base;
  }

  public override dispose(): void {
    if (this.csmNode) {
      this.csmNode.dispose();
      this.csmNode = null;
    }
    super.dispose();
    this.helperGroup.traverse((child) => {
      if ((child as THREE.Mesh).isMesh || (child as THREE.Line).isLine) {
        (child as THREE.Mesh).geometry?.dispose();
        const mat = (child as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else mat?.dispose();
      }
    });
  }
}
