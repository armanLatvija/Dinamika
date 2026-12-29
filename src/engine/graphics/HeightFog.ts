import * as THREE from 'three/webgpu';
import {
  cameraPosition,
  clamp,
  dot,
  exp,
  float,
  fog,
  max,
  mix,
  normalize,
  positionWorld,
  pow,
  uniform,
} from 'three/tsl';
import { WorldEnvironmentParams } from '../core/types';
import { ComputedAtmosphereLighting } from './AtmosphereSky';

/**
 * Pure TSL Aerial Perspective & Exponential Height Fog assigned to scene.fogNode.
 * Automatically tints to match live atmospheric horizon color plus subtle
 * directional sun in-scattering for realistic golden hour / dawn depth.
 */
export class HeightFog {
  public readonly fogNode: ReturnType<typeof fog>;

  private readonly uFogColor = uniform(new THREE.Color('#f0a868'));
  private readonly uSunColor = uniform(new THREE.Color('#ffaa55'));
  private readonly uSunDir = uniform(new THREE.Vector3(0.5, 0.2, 0.8).normalize());
  private readonly uDensity = uniform(0.0034);
  private readonly uHeightFalloff = uniform(0.055);
  private readonly uBaseHeight = uniform(2.0);
  private readonly uEnabled = uniform(1.0);

  constructor() {
    const viewVec = positionWorld.sub(cameraPosition);
    const dist = viewVec.length();
    const viewDir = normalize(viewVec);

    // Height-based attenuation above base fog plane
    const heightAboveBase = max(positionWorld.y.sub(this.uBaseHeight), 0.0);
    const heightFactor = exp(heightAboveBase.mul(this.uHeightFalloff).negate());

    // Exponential squared aerial distance haze weighted by altitude density
    const effectiveDist = dist.mul(this.uDensity).mul(heightFactor.mul(0.75).add(0.25));
    const fogFactor = clamp(float(1.0).sub(exp(effectiveDist.mul(effectiveDist).negate())), 0.0, 1.0)
      .mul(this.uEnabled);

    // Subtle Mie sun in-scattering through atmospheric haze
    const sunAmount = pow(max(dot(viewDir, normalize(this.uSunDir)), 0.0), float(5.5));
    const scatterColor = mix(this.uFogColor, this.uSunColor, sunAmount.mul(0.42));

    this.fogNode = fog(scatterColor, fogFactor);
  }

  public sync(params: WorldEnvironmentParams, lighting: ComputedAtmosphereLighting): void {
    this.uEnabled.value = params.fogEnabled ? 1.0 : 0.0;
    this.uFogColor.value.copy(lighting.fogColor);
    this.uSunColor.value.copy(lighting.sunColor);
    this.uSunDir.value.copy(lighting.sunDirection);
    this.uDensity.value = params.fogDensity;
    this.uHeightFalloff.value = params.fogHeightFalloff;
    this.uBaseHeight.value = params.fogBaseHeight;
  }
}
