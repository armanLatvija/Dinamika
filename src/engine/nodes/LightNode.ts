import * as THREE from 'three/webgpu';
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
    castShadow: false,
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

  constructor(name: string, params: Partial<LightParams> & { lightType?: LightType } = {}, id?: string) {
    const lightType = params.lightType ?? 'point';
    const resolved: LightParams = {
      ...DEFAULT_LIGHT_PARAMS[lightType],
      ...params,
      lightType,
    };

    const container = new THREE.Group();
    let light: THREE.DirectionalLight | THREE.PointLight | THREE.SpotLight;

    if (lightType === 'directional') {
      const dirLight = new THREE.DirectionalLight(resolved.color, resolved.intensity);
      dirLight.castShadow = resolved.castShadow;
      dirLight.shadow.mapSize.set(2048, 2048);
      dirLight.shadow.camera.near = 1;
      dirLight.shadow.camera.far = 160;
      const extent = 38;
      dirLight.shadow.camera.left = -extent;
      dirLight.shadow.camera.right = extent;
      dirLight.shadow.camera.top = extent;
      dirLight.shadow.camera.bottom = -extent;
      dirLight.shadow.bias = -0.0004;
      dirLight.shadow.normalBias = 0.035;
      dirLight.target.position.set(0, 0, 0);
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
   * Aligns this directional light from a unit vector pointing TOWARDS the sun.
   * Keeps the light positioned at a fixed shadow-frustum radius around origin.
   */
  public syncSunDirection(sunDir: THREE.Vector3, color: THREE.Color, intensity: number): void {
    if (!(this.light instanceof THREE.DirectionalLight)) return;
    const dist = 68;
    this.object3D.position.copy(sunDir).multiplyScalar(dist);
    this.light.position.set(0, 0, 0);
    // Target sits in world origin relative to this container
    this.light.target.position.set(
      -this.object3D.position.x,
      -this.object3D.position.y,
      -this.object3D.position.z,
    );
    this.light.target.updateMatrixWorld(true);
    this.light.color.copy(color);
    this.light.intensity = intensity;
    this.params.color = '#' + color.getHexString();
    this.params.intensity = Number(intensity.toFixed(2));
  }

  /**
   * Applies live WorldEnvironment shadow configuration to the sun DirectionalLight.
   * Only updates camera projection matrix or reallocates shadow map when size/distance actually change.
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

    // Only rebuild orthographic shadow camera frustum when distance actually changes
    const extent = params.shadowDistance;
    const cam = shadow.camera;
    if (
      cam.right !== extent ||
      cam.left !== -extent ||
      cam.top !== extent ||
      cam.bottom !== -extent
    ) {
      cam.left = -extent;
      cam.right = extent;
      cam.top = extent;
      cam.bottom = -extent;
      cam.far = Math.max(160, extent * 3.5);
      cam.updateProjectionMatrix();
    }

    // Only reallocate shadow map GPU texture when resolution actually changes
    const size = params.shadowMapSize;
    if (shadow.mapSize.x !== size || shadow.mapSize.y !== size) {
      if (shadow.map) {
        shadow.map.dispose();
        shadow.map = null;
      }
      shadow.mapSize.set(size, size);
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
