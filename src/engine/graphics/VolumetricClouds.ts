import * as THREE from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  clamp,
  dot,
  exp,
  float,
  max,
  mix,
  normalize,
  positionLocal,
  positionView,
  smoothstep,
  sqrt,
  uniform,
  vec3,
  vec4,
} from 'three/tsl';
import { CloudQuality, WorldEnvironmentParams } from '../core/types';
import { ComputedAtmosphereLighting } from './AtmosphereSky';
import {
  billowErosion3D,
  dualLobeHG,
  fbmCloudBase3D,
  interleavedGradientNoise,
} from './TSLNoise';

const QUALITY_STEPS: Record<CloudQuality, number> = {
  low: 16,
  medium: 28,
  high: 44,
};

/**
 * Pure TSL Real-Time Raymarched Volumetric Cloud Layer.
 *
 * Features:
 * - Curved planetary atmospheric shell intersection
 * - Multi-octave 3D procedural FBM base shape + conditional billow detail erosion
 * - Animated wind advection
 * - Beer-Lambert transmittance / extinction
 * - 3-step sun-march self-shadowing + powder/multi-scattering approximation
 * - Dual-lobe Henyey-Greenstein phase function (crisp silver lining toward the sun)
 * - Interleaved Gradient Noise ray jittering to eliminate step banding
 * - Tunable quality tier (Low=16 / Medium=28 / High=44 steps) with early-exit transmittance break
 */
export class VolumetricClouds {
  public readonly mesh: THREE.Mesh;
  public readonly material: THREE.MeshBasicNodeMaterial;

  private readonly uTime = uniform(0.0);
  private readonly uSunDir = uniform(new THREE.Vector3(0.5, 0.2, 0.8).normalize());
  private readonly uSunColor = uniform(new THREE.Color('#ffab60'));
  private readonly uHorizonColor = uniform(new THREE.Color('#f0a868'));
  private readonly uZenithColor = uniform(new THREE.Color('#1f3b6e'));
  private readonly uCoverage = uniform(0.48);
  private readonly uDensity = uniform(1.15);
  private readonly uBaseAlt = uniform(1850.0);
  private readonly uThickness = uniform(1650.0);
  private readonly uWindSpeed = uniform(0.55);
  private readonly uDetailErosion = uniform(0.72);
  private readonly uSharpness = uniform(0.76);
  private readonly uCloudShadowsEnabled = uniform(1.0);
  private readonly uCloudShadowStrength = uniform(0.65);
  private readonly uSteps = uniform(28);

  private windOffset = 0;

  constructor() {
    const geo = new THREE.SphereGeometry(1650, 48, 24);
    this.material = this.createCloudMaterial();

    this.mesh = new THREE.Mesh(geo, this.material);
    this.mesh.name = '__volumetric_clouds__';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = -90;
    this.mesh.userData.isEditorHelper = true; // exclude from scene raycasts
  }

  private createCloudMaterial(): THREE.MeshBasicNodeMaterial {
    const mat = new THREE.MeshBasicNodeMaterial({
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
      fog: false,
    });

    const earthRadius = float(60000.0);

    // Samples normalized cloud density [0..1] at a world-space point within the shell.
    const sampleCloudDensity = Fn(
      ([worldPos, useDetail]: [ReturnType<typeof vec3>, ReturnType<typeof float>]) => {
        const innerR = earthRadius.add(this.uBaseAlt);
        const alt = worldPos.length().sub(innerR);
        const hNorm = clamp(alt.div(max(this.uThickness, 100.0)), 0.0, 1.0);

        // Cumulus vertical height gradient: flat bottom, puffy rounded top
        const bottomGrad = smoothstep(float(0.0), float(0.18), hNorm);
        const topGrad = smoothstep(float(1.0), float(0.58), hNorm);
        const heightProfile = bottomGrad.mul(topGrad);

        const wind = vec3(this.uTime.mul(145.0), float(0.0), this.uTime.mul(62.0));
        const baseCoord = worldPos.add(wind).mul(0.00038);

        const baseFbm = fbmCloudBase3D(baseCoord);
        // Remap base noise by coverage + crisp cumulus sharpness
        const coverageThresh = float(1.0).sub(clamp(this.uCoverage, 0.05, 0.96)).mul(0.68).add(0.14);
        const shaped = clamp(
          baseFbm.mul(heightProfile).sub(coverageThresh.mul(0.72)).div(max(float(1.0).sub(coverageThresh), 0.16)),
          0.0,
          1.0,
        );
        // Sharpness tightens transition from wispy haze to defined, sculptural cumulus walls
        const edgeSoft = mix(float(0.36), float(0.06), clamp(this.uSharpness, 0.0, 1.0));
        const baseDensity = smoothstep(float(0.0), edgeSoft, shaped).toVar();

        // Only evaluate high-frequency billow erosion when inside a cloud voxel (big FPS win)
        If(useDetail.greaterThan(0.5).and(baseDensity.greaterThan(0.002)), () => {
          const detailCoord = worldPos.add(wind.mul(1.35)).mul(0.00175);
          const erosion = billowErosion3D(detailCoord);
          const erosionAmt = this.uDetailErosion.mul(0.62).mul(mix(float(1.0), float(0.45), hNorm));
          const eroded = clamp(baseDensity.sub(float(1.0).sub(erosion).mul(erosionAmt)), 0.0, 1.0);
          baseDensity.assign(smoothstep(float(0.0), mix(float(0.28), float(0.06), this.uSharpness), eroded));
        });

        return baseDensity.mul(this.uDensity);
      },
    );

    const cloudShader = Fn(() => {
      const rayDir = normalize(positionLocal);
      const sunDir = normalize(this.uSunDir);

      const finalColor = vec3(0.0).toVar();
      const finalAlpha = float(0.0).toVar();

      // Skip lower hemisphere and extreme horizon pixels where shell extends to infinity
      If(rayDir.y.greaterThan(0.018), () => {
        const innerR = earthRadius.add(this.uBaseAlt);
        const outerR = innerR.add(max(this.uThickness, 200.0));
        const rayOrigin = vec3(0.0, earthRadius, 0.0);

        // Ray-sphere intersection from inside planet atmosphere shell
        const b = dot(rayOrigin, rayDir);
        const cIn = dot(rayOrigin, rayOrigin).sub(innerR.mul(innerR));
        const cOut = dot(rayOrigin, rayOrigin).sub(outerR.mul(outerR));
        const tEnter = b.negate().add(sqrt(max(b.mul(b).sub(cIn), 0.0)));
        const tExit = b.negate().add(sqrt(max(b.mul(b).sub(cOut), 0.0)));

        // Clamp march distance near the horizon to keep step density crisp
        const marchLen = clamp(tExit.sub(tEnter), 400.0, 19000.0);
        const stepCountF = this.uSteps;
        const stepSize = marchLen.div(stepCountF);

        // Jitter starting offset using Interleaved Gradient Noise to avoid banding
        const jitter = interleavedGradientNoise(positionView.xy.mul(120.0));
        const currentT = tEnter.add(stepSize.mul(jitter)).toVar();

        const cosTheta = dot(rayDir, sunDir);
        const phase = dualLobeHG(cosTheta, float(0.74), float(-0.28));

        const transmittance = float(1.0).toVar();
        const scatteredLight = vec3(0.0).toVar();

        // Ambient sky fill: crisp sunlit tops vs deeper cool-slate shadowed bases
        const ambientTop = mix(this.uZenithColor, this.uHorizonColor, float(0.32)).mul(1.18);
        const ambientBottom = mix(this.uZenithColor, vec3(0.08, 0.1, 0.16), float(0.55)).mul(0.32);

        // Fixed max loop ceiling with early runtime Break() for WebGPU/WGSL safety
        Loop(44, ({ i }) => {
          If(i.toFloat().greaterThanEqual(this.uSteps), () => {
            Break();
          });

          const p = rayOrigin.add(rayDir.mul(currentT));
          const density = sampleCloudDensity(p, float(1.0));

          If(density.greaterThan(0.002), () => {
            // 3-step light march toward the sun for strong self-shadowing contrast
            const sunOpticalDepth = float(0.0).toVar();
            const sunStep = max(this.uThickness.mul(0.28), 260.0);

            sunOpticalDepth.addAssign(sampleCloudDensity(p.add(sunDir.mul(sunStep.mul(0.55))), float(0.0)).mul(0.5));
            sunOpticalDepth.addAssign(sampleCloudDensity(p.add(sunDir.mul(sunStep.mul(1.5))), float(0.0)).mul(0.85));
            sunOpticalDepth.addAssign(sampleCloudDensity(p.add(sunDir.mul(sunStep.mul(2.9))), float(0.0)).mul(1.1));

            const shadowDist = sunOpticalDepth.mul(2.45);
            // Multi-scattering approximation: crisp dark shadows + glowing sunlit silver linings
            const beerDirect = exp(shadowDist.negate());
            const beerMulti = exp(shadowDist.mul(-0.36)).mul(0.45);
            const powder = float(1.0).sub(exp(density.mul(-3.0))).mul(0.75).add(0.28);

            const directEnergy = beerDirect.mul(phase.mul(3.2).add(0.65)).add(beerMulti.mul(0.35)).mul(powder);

            const hNorm = clamp(p.length().sub(innerR).div(max(this.uThickness, 100.0)), 0.0, 1.0);
            const ambient = mix(ambientBottom, ambientTop, smoothstep(float(0.05), float(0.82), hNorm));

            const sunContribution = this.uSunColor.mul(directEnergy).mul(3.15);
            const sampleLuminance = sunContribution.add(ambient);

            // Analytic Beer-Lambert integration step — higher extinction yields solid, sculptural clouds
            const extinction = density.mul(stepSize).mul(0.0052);
            const stepTransmittance = exp(extinction.negate());
            const energyIn = sampleLuminance.mul(float(1.0).sub(stepTransmittance));

            scatteredLight.addAssign(energyIn.mul(transmittance));
            transmittance.mulAssign(stepTransmittance);

            If(transmittance.lessThan(0.02), () => {
              transmittance.assign(0.0);
              Break();
            });
          });

          currentT.addAssign(stepSize);
        });

        const rawAlpha = clamp(float(1.0).sub(transmittance), 0.0, 1.0);

        // Tight horizon fade so clouds stay crisp & vivid against the sky gradient
        const horizonFade = smoothstep(float(0.012), float(0.068), rayDir.y);
        const cloudColor = scatteredLight.div(max(rawAlpha, 0.001));
        const aerialMix = mix(this.uHorizonColor, cloudColor, smoothstep(float(0.015), float(0.08), rayDir.y));

        finalColor.assign(aerialMix);
        finalAlpha.assign(rawAlpha.mul(horizonFade));
      });

      return vec4(finalColor, finalAlpha);
    });

    mat.colorNode = cloudShader();
    mat.needsUpdate = true;
    return mat;
  }

  /**
   * Builds a pure-TSL world-space cloud shadow factor node `[1 - shadowStrength .. 1.0]`
   * projected along the live sun direction using the exact same FBM noise, coverage,
   * sharpness, and wind uniforms as the sky volumetric clouds.
   */
  public createCloudShadowNode(worldPosNode: ReturnType<typeof vec3>) {
    const sunDir = normalize(this.uSunDir);
    const tProj = max(float(0.0), this.uBaseAlt.mul(0.45).div(max(sunDir.y, float(0.18))));
    const cloudHitXZ = worldPosNode.xz.add(sunDir.xz.mul(tProj));

    const windXZ = vec3(this.uTime.mul(145.0), float(0.0), this.uTime.mul(62.0));
    // Project onto the mid-cloud height plane scaled so multiple crisp cloud shadows
    // sweep visibly across the testing ground and perimeter hills
    const samplePt = vec3(
      cloudHitXZ.x.mul(5.8),
      float(60000.0).add(this.uBaseAlt).add(this.uThickness.mul(0.32)),
      cloudHitXZ.y.mul(5.8),
    )
      .add(windXZ.mul(1.8))
      .mul(0.00055);

    const n = fbmCloudBase3D(samplePt);
    const coverageThresh = float(1.0).sub(clamp(this.uCoverage, 0.05, 0.96)).mul(0.55).add(0.24);
    const shaped = clamp(
      n.sub(coverageThresh.mul(0.78)).div(max(float(1.0).sub(coverageThresh), 0.16)),
      0.0,
      1.0,
    );
    const edgeSoft = mix(float(0.38), float(0.10), clamp(this.uSharpness, 0.0, 1.0));
    const shadowMask = smoothstep(float(0.10), edgeSoft.add(0.22), shaped).mul(
      clamp(this.uDensity, 0.0, 2.0).mul(0.85),
    );
    const strength = clamp(shadowMask, 0.0, 1.0)
      .mul(this.uCloudShadowStrength)
      .mul(this.uCloudShadowsEnabled)
      .mul(smoothstep(float(0.02), float(0.14), sunDir.y));

    return float(1.0).sub(strength);
  }

  public sync(params: WorldEnvironmentParams, lighting: ComputedAtmosphereLighting): void {
    this.mesh.visible = params.cloudsEnabled;
    this.uCoverage.value = params.cloudCoverage;
    this.uDensity.value = params.cloudDensity;
    this.uBaseAlt.value = params.cloudBaseAltitude;
    this.uThickness.value = params.cloudThickness;
    this.uWindSpeed.value = params.cloudWindSpeed;
    this.uDetailErosion.value = params.cloudDetailErosion;
    this.uSharpness.value = params.cloudSharpness;
    this.uCloudShadowsEnabled.value = params.cloudsEnabled && params.cloudShadowsEnabled ? 1.0 : 0.0;
    this.uCloudShadowStrength.value = params.cloudShadowStrength;
    this.uSteps.value = QUALITY_STEPS[params.cloudQuality] ?? 28;
    this.uSunDir.value.copy(lighting.sunDirection);
    this.uSunColor.value.copy(lighting.sunColor);
    this.uHorizonColor.value.copy(lighting.horizonColor);
    this.uZenithColor.value.copy(lighting.zenithColor);
  }

  public update(dt: number, camera: THREE.Camera): void {
    this.mesh.position.copy(camera.position);
    this.windOffset += dt * this.uWindSpeed.value;
    this.uTime.value = this.windOffset;
  }

  public dispose(): void {
    this.mesh.geometry.dispose();
    this.material.dispose();
  }
}
