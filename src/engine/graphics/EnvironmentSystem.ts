import * as THREE from 'three/webgpu';
import { WorldEnvironmentParams } from '../core/types';
import { AtmosphereSky, computeAtmosphereLighting } from './AtmosphereSky';
import { VolumetricClouds } from './VolumetricClouds';
import { HeightFog } from './HeightFog';
import { RenderPipelineManager } from './RenderPipelineManager';
import { LightNode } from '../nodes/LightNode';
import { EngineLogger } from '../core/Logger';

export type IBLUpdateMode = 'immediate' | 'debounced' | 'defer';

const IBL_DEBOUNCE_MS = 320;
const IBL_MAP_SIZE = 64;

function getSkyIBLSignature(params: WorldEnvironmentParams): string {
  return [
    params.sunElevation.toFixed(2),
    params.sunAzimuth.toFixed(2),
    params.turbidity.toFixed(2),
    params.rayleigh.toFixed(2),
    params.mieCoefficient.toFixed(4),
    params.mieDirectionalG.toFixed(2),
  ].join('|');
}

/**
 * Coordinates physically-based sky, volumetric clouds, height fog, shadows,
 * hemisphere fill, sun directional light sync, reused-target PMREM IBL generation,
 * and post-processing.
 */
export class EnvironmentSystem {
  public readonly sky: AtmosphereSky;
  public readonly clouds: VolumetricClouds;
  public readonly heightFog: HeightFog;
  public readonly hemiLight: THREE.HemisphereLight;

  private readonly renderer: THREE.WebGPURenderer;
  private readonly scene: THREE.Scene;
  private readonly pipeline: RenderPipelineManager;
  private readonly pmremGenerator: THREE.PMREMGenerator;
  private readonly pmremScene: THREE.Scene;

  private currentEnvRT: THREE.RenderTarget | null = null;
  private iblTimer: number | null = null;
  private lastParams: WorldEnvironmentParams | null = null;
  private lastBakedSkySig = '';
  private pendingSkySig = '';
  private iblDirty = false;

  constructor(
    renderer: THREE.WebGPURenderer,
    scene: THREE.Scene,
    pipeline: RenderPipelineManager,
  ) {
    this.renderer = renderer;
    this.scene = scene;
    this.pipeline = pipeline;

    this.sky = new AtmosphereSky();
    this.clouds = new VolumetricClouds();
    this.heightFog = new HeightFog();

    this.hemiLight = new THREE.HemisphereLight('#88a8cc', '#3b372f', 0.65);
    this.hemiLight.name = '__hemi_fill__';
    this.hemiLight.userData.isEditorHelper = true;

    this.scene.add(this.sky.mesh);
    this.scene.add(this.clouds.mesh);
    this.scene.add(this.hemiLight);
    this.scene.fogNode = this.heightFog.fogNode;

    this.pmremGenerator = new THREE.PMREMGenerator(this.renderer);
    this.pmremScene = new THREE.Scene();
    this.pmremScene.add(this.sky.pmremMesh);
  }

  public apply(
    params: WorldEnvironmentParams,
    sunLightNode: LightNode | null,
    iblMode: IBLUpdateMode = 'debounced',
  ): void {
    this.lastParams = params;
    const lighting = computeAtmosphereLighting(params);

    // Pure uniform updates (zero shader recompiles)
    this.sky.sync(params, lighting);
    this.clouds.sync(params, lighting);
    this.heightFog.sync(params, lighting);
    this.pipeline.setHorizonColor(lighting.horizonColor);
    this.pipeline.applyEnvironment(params);

    // Sync ambient hemisphere fill (balanced so direct sun vs shadow contrast feels RT-like)
    this.hemiLight.color.copy(lighting.hemiSkyColor);
    this.hemiLight.groundColor.copy(lighting.hemiGroundColor).multiplyScalar(0.82);
    this.hemiLight.intensity = 0.42 * params.iblIntensity;

    // Sync primary sun DirectionalLight & shadow configuration
    if (sunLightNode) {
      sunLightNode.syncSunDirection(
        lighting.sunDirection,
        lighting.sunColor,
        lighting.sunIntensity,
      );
      sunLightNode.applyShadowConfig(params);
    }

    // Update scene environment intensity
    const envTarget = this.scene as unknown as { environmentIntensity?: number };
    if ('environmentIntensity' in envTarget) {
      envTarget.environmentIntensity = params.iblIntensity;
    }

    // Only rebuild PMREM when sky-affecting parameters actually changed
    const skySig = getSkyIBLSignature(params);
    if (skySig !== this.lastBakedSkySig) {
      this.iblDirty = true;
      this.pendingSkySig = skySig;
    } else if (iblMode !== 'immediate') {
      return;
    }

    if (iblMode === 'defer') {
      // Cancel any pending timer while actively dragging a slider so frame time stays flat
      if (this.iblTimer !== null) {
        window.clearTimeout(this.iblTimer);
        this.iblTimer = null;
      }
      return;
    }

    if (iblMode === 'immediate') {
      if (this.iblTimer !== null) {
        window.clearTimeout(this.iblTimer);
        this.iblTimer = null;
      }
      this.bakeIBL(skySig);
      return;
    }

    // Debounced bake after user pauses or releases slider
    if (this.iblDirty) {
      this.scheduleIBLBake(IBL_DEBOUNCE_MS);
    }
  }

  public scheduleIBLBake(delayMs = IBL_DEBOUNCE_MS): void {
    if (this.iblTimer !== null) {
      window.clearTimeout(this.iblTimer);
    }
    this.iblTimer = window.setTimeout(() => {
      this.iblTimer = null;
      if (this.iblDirty) {
        this.bakeIBL(this.pendingSkySig);
      }
    }, delayMs);
  }

  public flushPendingIBL(): void {
    if (!this.iblDirty) return;
    if (this.iblTimer !== null) {
      window.clearTimeout(this.iblTimer);
      this.iblTimer = null;
    }
    this.bakeIBL(this.pendingSkySig);
  }

  public bakeIBL(skySig?: string): void {
    try {
      // Reuse existing RenderTarget to eliminate per-bake GPU texture allocation/disposal spikes
      const options: { size: number; renderTarget?: THREE.RenderTarget } = {
        size: IBL_MAP_SIZE,
      };
      if (this.currentEnvRT) {
        options.renderTarget = this.currentEnvRT;
      }

      const rt = this.pmremGenerator.fromScene(this.pmremScene, 0.02, 0.1, 100, options);
      if (!this.currentEnvRT) {
        this.currentEnvRT = rt;
        this.scene.environment = rt.texture;
      }

      this.iblDirty = false;
      this.lastBakedSkySig = skySig ?? (this.lastParams ? getSkyIBLSignature(this.lastParams) : '');
    } catch (err) {
      EngineLogger.warn('Environment', `PMREM IBL bake skipped: ${String(err)}`);
    }
  }

  public update(dt: number, camera: THREE.Camera): void {
    this.sky.followCamera(camera);
    this.clouds.update(dt, camera);
  }

  public computeCloudsFrame(camera: THREE.Camera): void {
    this.clouds.computeFrame(this.renderer, camera);
  }

  public resize(width: number, height: number): void {
    this.clouds.resize(width, height);
  }

  public renderCloudShadowMap(anchorPos: THREE.Vector3, force = false): void {
    this.clouds.renderShadowMap(this.renderer, anchorPos, force);
  }

  public getLastParams(): WorldEnvironmentParams | null {
    return this.lastParams;
  }

  public dispose(): void {
    if (this.iblTimer !== null) {
      window.clearTimeout(this.iblTimer);
      this.iblTimer = null;
    }
    if (this.currentEnvRT) {
      this.currentEnvRT.dispose();
      this.currentEnvRT = null;
    }
    this.scene.environment = null;
    this.scene.fogNode = null;
    this.pmremGenerator.dispose();
    this.sky.dispose();
    this.clouds.dispose();
    this.scene.remove(this.sky.mesh);
    this.scene.remove(this.clouds.mesh);
    this.scene.remove(this.hemiLight);
  }
}
