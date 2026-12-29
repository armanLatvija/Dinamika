import * as THREE from 'three/webgpu';
import {
  Fn,
  clamp,
  dot,
  exp,
  float,
  max,
  mix,
  normalize,
  positionLocal,
  pow,
  smoothstep,
  uniform,
  vec3,
  vec4,
} from 'three/tsl';
import { WorldEnvironmentParams } from '../core/types';
import { skyStars } from './TSLNoise';

export interface ComputedAtmosphereLighting {
  sunDirection: THREE.Vector3; // Unit vector pointing TO the sun
  sunColor: THREE.Color;
  sunIntensity: number;
  horizonColor: THREE.Color;
  zenithColor: THREE.Color;
  hemiSkyColor: THREE.Color;
  hemiGroundColor: THREE.Color;
  fogColor: THREE.Color;
}

const DEG2RAD = Math.PI / 180;

function smoothstepJS(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/**
 * Computes physically grounded sun, horizon, zenith, and hemisphere lighting colors
 * from live WorldEnvironmentParams so Sky, Volumetric Clouds, Height Fog, and
 * DirectionalLight/HemisphereLight stay perfectly synchronized.
 */
export function computeAtmosphereLighting(params: WorldEnvironmentParams): ComputedAtmosphereLighting {
  const elevRad = params.sunElevation * DEG2RAD;
  const azimRad = params.sunAzimuth * DEG2RAD;

  const cosElev = Math.cos(elevRad);
  const sunDirection = new THREE.Vector3(
    Math.sin(azimRad) * cosElev,
    Math.sin(elevRad),
    Math.cos(azimRad) * cosElev,
  ).normalize();

  // Elevation factors
  const dayFactor = smoothstepJS(-2, 28, params.sunElevation);
  const goldenFactor = Math.exp(-Math.pow((params.sunElevation - 7.5) / 11.5, 2));
  const twilightFactor = smoothstepJS(8, -6, params.sunElevation);
  const overcastFactor = smoothstepJS(0.58, 0.88, params.cloudCoverage) * smoothstepJS(4.5, 8.5, params.turbidity);

  // Sun tint: warm amber near horizon -> crisp white-warm at zenith
  const sunNoon = new THREE.Color('#fff5e8');
  const sunGold = new THREE.Color('#ff8c38');
  const sunDusk = new THREE.Color('#ff5524');
  const sunColor = sunGold
    .clone()
    .lerp(sunNoon, smoothstepJS(6, 38, params.sunElevation))
    .lerp(sunDusk, smoothstepJS(4, -3, params.sunElevation));

  // Direct sun intensity falls off cleanly past horizon
  const visibleSun = smoothstepJS(-3.5, 7.5, params.sunElevation);
  const baseIntensity = (0.35 + dayFactor * 3.85 + goldenFactor * 1.15) * visibleSun;
  const sunIntensity = Math.max(0.08, baseIntensity * params.sunIntensityScale * (1 - overcastFactor * 0.45));

  // Zenith color: deep cobalt blue at noon, indigo/violet at twilight, slate when overcast
  const zenithDay = new THREE.Color('#275fa8');
  const zenithGold = new THREE.Color('#1f3b6e');
  const zenithNight = new THREE.Color('#090d1b');
  const zenithOvercast = new THREE.Color('#4a5666');

  const zenithColor = zenithGold
    .clone()
    .lerp(zenithDay, smoothstepJS(10, 45, params.sunElevation))
    .lerp(zenithNight, twilightFactor)
    .lerp(zenithOvercast, overcastFactor * 0.72);

  // Horizon color: warm apricot/amber during golden hour, crisp pale blue at noon
  const horizonDay = new THREE.Color('#b6cce2');
  const horizonGold = new THREE.Color('#f0a868');
  const horizonDusk = new THREE.Color('#b5594c');
  const horizonNight = new THREE.Color('#161f38');
  const horizonOvercast = new THREE.Color('#838e9b');

  const turbidityWarmth = Math.min(1, (params.turbidity - 1.5) / 8.0);
  const horizonColor = horizonGold
    .clone()
    .lerp(horizonDay, smoothstepJS(10, 42, params.sunElevation))
    .lerp(horizonDusk, smoothstepJS(3, -3.5, params.sunElevation) * 0.85)
    .lerp(horizonNight, smoothstepJS(-2, -10, params.sunElevation))
    .lerp(new THREE.Color('#d8b48e'), turbidityWarmth * 0.25 * dayFactor)
    .lerp(horizonOvercast, overcastFactor * 0.78);

  const hemiSkyColor = zenithColor.clone().lerp(horizonColor, 0.58);
  const hemiGroundColor = new THREE.Color('#2a2824').lerp(horizonColor, 0.14);

  const fogColor = horizonColor.clone().lerp(new THREE.Color('#c8bfb4'), 0.08 * (1 - twilightFactor));

  return {
    sunDirection,
    sunColor,
    sunIntensity,
    horizonColor,
    zenithColor,
    hemiSkyColor,
    hemiGroundColor,
    fogColor,
  };
}

/**
 * Pure TSL physically-based atmospheric sky dome featuring Rayleigh scattering,
 * ozone zenith-to-horizon tinting, Mie solar aureole, crisp HDR sun disc,
 * twilight glow, and faint stars when the sun dips below the horizon.
 */
export class AtmosphereSky {
  public readonly mesh: THREE.Mesh;
  public readonly material: THREE.MeshBasicNodeMaterial;
  public readonly pmremMesh: THREE.Mesh;

  private readonly uSunDir = uniform(new THREE.Vector3(0.5, 0.2, 0.8).normalize());
  private readonly uSunColor = uniform(new THREE.Color('#ffab60'));
  private readonly uHorizonColor = uniform(new THREE.Color('#f0a868'));
  private readonly uZenithColor = uniform(new THREE.Color('#1f3b6e'));
  private readonly uTurbidity = uniform(4.8);
  private readonly uRayleigh = uniform(1.65);
  private readonly uMieCoefficient = uniform(0.0085);
  private readonly uMieDirectionalG = uniform(0.84);
  private readonly uSunElevation = uniform(11.5);

  constructor() {
    const skyGeo = new THREE.SphereGeometry(1800, 48, 32);
    this.material = this.createSkyMaterial();

    this.mesh = new THREE.Mesh(skyGeo, this.material);
    this.mesh.name = '__atmosphere_sky__';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = -100;
    this.mesh.userData.isEditorHelper = true; // exclude from scene raycasts

    // Compact dome sharing identical TSL material for crisp PMREM IBL capture
    const pmremGeo = new THREE.SphereGeometry(50, 32, 20);
    this.pmremMesh = new THREE.Mesh(pmremGeo, this.material);
    this.pmremMesh.frustumCulled = false;
  }

  private createSkyMaterial(): THREE.MeshBasicNodeMaterial {
    const mat = new THREE.MeshBasicNodeMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
    });

    const skyColorFn = Fn(() => {
      const dir = normalize(positionLocal);
      const sunDir = normalize(this.uSunDir);

      const elev = dir.y;
      const horizonMask = clamp(elev, 0.0, 1.0);
      const sunCos = clamp(dot(dir, sunDir), -1.0, 1.0);

      // Optical airmass approximation near horizon (Rayleigh thickening)
      const rayleighCurve = pow(float(1.0).sub(horizonMask), float(2.8).mul(clamp(this.uRayleigh.mul(0.55), 0.5, 2.2)));

      // Base Rayleigh + Ozone vertical sky gradient
      const skyBase = mix(this.uZenithColor, this.uHorizonColor, rayleighCurve).toVar();

      // Subtle ozone belt blush near upper horizon during golden hour / twilight
      const ozoneBand = exp(elev.sub(0.08).abs().negate().mul(7.5));
      const goldenBlend = smoothstep(float(28.0), float(4.0), this.uSunElevation)
        .mul(smoothstep(float(-9.0), float(1.0), this.uSunElevation));
      skyBase.addAssign(vec3(0.18, 0.07, 0.14).mul(ozoneBand).mul(goldenBlend).mul(0.42));

      // Solar azimuth warm horizon glow (Mie forward scatter band)
      const sunAzimGlow = pow(max(sunCos, 0.0), float(3.2)).mul(pow(float(1.0).sub(horizonMask), float(2.4)));
      const turbidityBoost = clamp(this.uTurbidity.mul(0.14), 0.2, 1.5);
      skyBase.addAssign(this.uSunColor.mul(sunAzimGlow).mul(turbidityBoost).mul(0.72));

      // Henyey-Greenstein Mie forward scattering aureole around sun disc
      const g = clamp(this.uMieDirectionalG, 0.5, 0.96);
      const g2 = g.mul(g);
      const denom = float(1.0).add(g2).sub(g.mul(2.0).mul(sunCos)).max(0.002);
      const hgPhase = float(1.0).sub(g2).div(pow(denom, float(1.5)));
      const mieGlow = hgPhase.mul(this.uMieCoefficient).mul(1.8);
      const sunAboveHorizon = smoothstep(float(-6.0), float(2.0), this.uSunElevation);
      skyBase.addAssign(this.uSunColor.mul(clamp(mieGlow, 0.0, 2.6)).mul(sunAboveHorizon));

      // Crisp physical sun disc (HDR peak > 1.2 so subtle bloom reacts naturally)
      const sunDisc = smoothstep(float(0.99935), float(0.99982), sunCos);
      const sunCorona = smoothstep(float(0.9955), float(0.99985), sunCos);
      const sunVisible = smoothstep(float(-0.02), float(0.03), elev).mul(smoothstep(float(-2.0), float(2.5), this.uSunElevation));
      skyBase.addAssign(this.uSunColor.mul(sunDisc.mul(9.5).add(sunCorona.mul(1.2))).mul(sunVisible));

      // Faint starfield emerging during twilight and night
      const starFade = smoothstep(float(4.0), float(-5.0), this.uSunElevation)
        .mul(smoothstep(float(0.04), float(0.28), elev));
      const stars = skyStars(dir).mul(starFade).mul(1.1);
      skyBase.addAssign(vec3(0.86, 0.91, 1.0).mul(stars));

      // Smooth ground-bounce darkening below horizon
      const groundColor = mix(this.uHorizonColor.mul(0.32), vec3(0.06, 0.065, 0.075), smoothstep(float(0.0), float(-0.35), elev));
      const finalCol = mix(groundColor, skyBase, smoothstep(float(-0.05), float(0.02), elev));

      return vec4(finalCol, 1.0);
    });

    mat.colorNode = skyColorFn();
    mat.needsUpdate = true;
    return mat;
  }

  public sync(params: WorldEnvironmentParams, lighting: ComputedAtmosphereLighting): void {
    this.uSunDir.value.copy(lighting.sunDirection);
    this.uSunColor.value.copy(lighting.sunColor);
    this.uHorizonColor.value.copy(lighting.horizonColor);
    this.uZenithColor.value.copy(lighting.zenithColor);
    this.uTurbidity.value = params.turbidity;
    this.uRayleigh.value = params.rayleigh;
    this.uMieCoefficient.value = params.mieCoefficient;
    this.uMieDirectionalG.value = params.mieDirectionalG;
    this.uSunElevation.value = params.sunElevation;
  }

  public followCamera(camera: THREE.Camera): void {
    this.mesh.position.copy(camera.position);
  }

  public dispose(): void {
    this.mesh.geometry.dispose();
    this.pmremMesh.geometry.dispose();
    this.material.dispose();
  }
}
