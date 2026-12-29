import * as THREE from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  clamp,
  float,
  max,
  mix,
  mrt,
  normalWorld,
  output,
  pass,
  screenUV,
  uniform,
  uv,
  vec2,
  vec4,
  velocity,
} from 'three/tsl';
import { bloom, type default as BloomNodeType } from 'three/addons/tsl/display/BloomNode.js';
import { ShadingMode, WorldEnvironmentParams } from '../core/types';
import { EngineLogger } from '../core/Logger';

interface SavedMaterialState {
  material: THREE.Material | THREE.Material[];
}

/**
 * Manages the Three.js r183+ native WebGPU node-based RenderPipeline.
 * Provides thresholded TSL Bloom, tone mapping (AgX / ACES Filmic), exposure,
 * subtle cinematic vignette, camera swapping (Edit <-> PIE), and viewport shading modes.
 */
export class RenderPipelineManager {
  private readonly renderer: THREE.WebGPURenderer;
  private readonly scene: THREE.Scene;
  private pipeline: THREE.RenderPipeline;
  private bloomNode: BloomNodeType | null = null;
  private activeCamera: THREE.Camera;

  private readonly uBloomEnabled = uniform(1.0);
  private readonly uVignetteStrength = uniform(0.16);
  private readonly uMotionBlurEnabled = uniform(1.0);
  private readonly uMotionBlurStrength = uniform(0.45);
  private readonly uMotionBlurSamples = uniform(8);

  private shadingMode: ShadingMode = 'lit';
  private readonly savedMaterials = new Map<THREE.Mesh, SavedMaterialState>();
  private readonly wireframeDebugMaterial: THREE.MeshBasicNodeMaterial;
  private readonly normalDebugMaterial: THREE.MeshBasicNodeMaterial;
  private readonly unlitCache = new Map<THREE.Mesh, THREE.MeshBasicNodeMaterial>();

  constructor(renderer: THREE.WebGPURenderer, scene: THREE.Scene, camera: THREE.Camera) {
    this.renderer = renderer;
    this.scene = scene;
    this.activeCamera = camera;

    this.pipeline = new THREE.RenderPipeline(renderer);

    this.wireframeDebugMaterial = new THREE.MeshBasicNodeMaterial({
      color: '#c8d4e6',
      wireframe: true,
    });

    this.normalDebugMaterial = new THREE.MeshBasicNodeMaterial();
    this.normalDebugMaterial.colorNode = vec4(normalWorld.mul(0.5).add(0.5), 1.0);

    this.rebuildPipeline(camera);
  }

  public rebuildPipeline(camera: THREE.Camera): void {
    this.activeCamera = camera;

    const scenePass = pass(this.scene, camera);
    scenePass.setMRT(mrt({ output, velocity }));
    const scenePassColor = scenePass.getTextureNode('output');
    const scenePassVelocity = scenePass.getTextureNode('velocity');

    // Zero-recompile per-pixel velocity Motion Blur wrapped in Fn() for a valid TSL Stack
    const applyMotionBlur = Fn(() => {
      const baseUv = uv();
      const rawVel = scenePassVelocity.xy.mul(this.uMotionBlurStrength).mul(this.uMotionBlurEnabled);
      const clampedVel = clamp(rawVel, vec2(-0.055, -0.055), vec2(0.055, 0.055));
      const speedSq = clampedVel.dot(clampedVel);
      const result = vec4(scenePassColor.sample(baseUv)).toVar();

      If(speedSq.greaterThan(1e-7).and(this.uMotionBlurEnabled.greaterThan(0.5)), () => {
        const accum = vec4(scenePassColor.sample(baseUv)).toVar();
        const denom = max(this.uMotionBlurSamples.sub(1.0), 1.0);
        Loop(16, ({ i }) => {
          If(i.toFloat().greaterThanEqual(this.uMotionBlurSamples.sub(1.0)), () => {
            Break();
          });
          const t = i.toFloat().add(1.0).div(denom).sub(0.5);
          const sampleUv = clamp(baseUv.add(clampedVel.mul(t)), vec2(0.001, 0.001), vec2(0.999, 0.999));
          accum.addAssign(scenePassColor.sample(sampleUv));
        });
        result.assign(accum.div(max(this.uMotionBlurSamples, 1.0)));
      });

      return result;
    });
    const blurredColor = applyMotionBlur();

    const bloomPass = bloom(blurredColor, 0.28, 0.48, 1.15);
    this.bloomNode = bloomPass;

    // Subtle cinematic radial vignette in TSL
    const centered = screenUV.sub(vec2(0.5, 0.5)).mul(vec2(1.0, 0.92));
    const distSq = centered.dot(centered);
    const vig = clamp(float(1.0).sub(distSq.mul(this.uVignetteStrength).mul(1.85)), 0.35, 1.0);

    // Note: keep bloom purely additive on HDR scene before tone mapping
    const combined = blurredColor.rgb.add(bloomPass.rgb.mul(this.uBloomEnabled)).mul(vig);
    this.pipeline.outputNode = vec4(combined, blurredColor.a);
    this.pipeline.needsUpdate = true;
  }

  public setCamera(camera: THREE.Camera): void {
    if (this.activeCamera === camera) return;
    this.rebuildPipeline(camera);
  }

  public applyEnvironment(params: WorldEnvironmentParams): void {
    // Tone mapping (only reassign when changed to avoid shader/pipeline invalidation)
    const nextToneMapping =
      params.toneMapping === 'ACESFilmic'
        ? THREE.ACESFilmicToneMapping
        : THREE.AgXToneMapping;
    if (this.renderer.toneMapping !== nextToneMapping) {
      this.renderer.toneMapping = nextToneMapping;
    }
    this.renderer.toneMappingExposure = params.exposure;

    // Shadow map global toggle & filter type (only reassign when changed)
    if (this.renderer.shadowMap.enabled !== params.shadowsEnabled) {
      this.renderer.shadowMap.enabled = params.shadowsEnabled;
    }
    const nextShadowType =
      params.shadowType === 'PCF'
        ? THREE.PCFShadowMap
        : params.shadowType === 'Basic'
          ? THREE.BasicShadowMap
          : params.shadowType === 'VSM'
            ? THREE.VSMShadowMap
            : THREE.PCFSoftShadowMap;
    if (this.renderer.shadowMap.type !== nextShadowType) {
      this.renderer.shadowMap.type = nextShadowType;
    }

    // Bloom controls (persistent uniform nodes)
    this.uBloomEnabled.value = params.bloomEnabled ? 1.0 : 0.0;
    if (this.bloomNode) {
      this.bloomNode.strength.value = params.bloomStrength;
      this.bloomNode.radius.value = params.bloomRadius;
      this.bloomNode.threshold.value = params.bloomThreshold;
    }

    this.uVignetteStrength.value = params.vignetteStrength;
    this.uMotionBlurEnabled.value = params.motionBlurEnabled ? 1.0 : 0.0;
    this.uMotionBlurStrength.value = params.motionBlurStrength;
    this.uMotionBlurSamples.value = Math.max(4, Math.min(16, Math.round(params.motionBlurSamples)));
  }

  public getShadingMode(): ShadingMode {
    return this.shadingMode;
  }

  public setShadingMode(mode: ShadingMode): void {
    if (this.shadingMode === mode) return;
    this.restoreOriginalMaterials();
    this.shadingMode = mode;

    if (mode === 'lit') {
      EngineLogger.info('Viewport', 'Shading mode: Lit');
      return;
    }

    this.scene.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      if (mesh.userData.isEditorHelper || !mesh.material) return;
      // Also ignore transform controls helper internals
      if (this.isInsideHelper(mesh)) return;

      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      this.savedMaterials.set(mesh, {
        material: mesh.material,
      });

      if (mode === 'wireframe') {
        mesh.material = this.wireframeDebugMaterial;
      } else if (mode === 'normals') {
        mesh.material = this.normalDebugMaterial;
      } else if (mode === 'unlit') {
        let unlitMat = this.unlitCache.get(mesh);
        if (!unlitMat) {
          const first = mats[0] as THREE.MeshStandardMaterial;
          const baseColor = first?.color ? first.color.clone() : new THREE.Color('#777c85');
          unlitMat = new THREE.MeshBasicNodeMaterial({ color: baseColor });
          this.unlitCache.set(mesh, unlitMat);
        }
        mesh.material = unlitMat;
      }
    });

    EngineLogger.info('Viewport', `Shading mode: ${mode[0].toUpperCase() + mode.slice(1)}`);
  }

  private isInsideHelper(obj: THREE.Object3D): boolean {
    let cursor: THREE.Object3D | null = obj;
    while (cursor) {
      if (cursor.userData?.isEditorHelper) return true;
      cursor = cursor.parent;
    }
    return false;
  }

  public restoreOriginalMaterials(): void {
    for (const [mesh, saved] of this.savedMaterials.entries()) {
      mesh.material = saved.material;
    }
    this.savedMaterials.clear();
  }

  /**
   * Re-applies current shading mode if new meshes were added while in Wireframe/Normals/Unlit.
   */
  public refreshShadingMode(): void {
    if (this.shadingMode === 'lit') return;
    const mode = this.shadingMode;
    this.shadingMode = 'lit';
    this.setShadingMode(mode);
  }

  public render(): void {
    this.pipeline.render();
  }

  public dispose(): void {
    this.restoreOriginalMaterials();
    this.wireframeDebugMaterial.dispose();
    this.normalDebugMaterial.dispose();
    for (const mat of this.unlitCache.values()) {
      mat.dispose();
    }
    this.unlitCache.clear();
    // Dispose pipeline if supported
    const p = this.pipeline as unknown as { dispose?: () => void };
    p.dispose?.();
  }
}

// Keep unused import check satisfied if needed
void mix;
