import * as THREE from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  abs,
  clamp,
  compute,
  dot,
  exp,
  float,
  floor,
  fract,
  instanceIndex,
  max,
  mix,
  normalize,
  screenUV,
  smoothstep,
  sqrt,
  texture,
  textureStore,
  uniform,
  uv,
  uvec2,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { CloudQuality, WorldEnvironmentParams } from '../core/types';
import { ComputedAtmosphereLighting } from './AtmosphereSky';
import { billowErosion3D, dualLobeHG, fbmCloudBase3D } from './TSLNoise';

const QUALITY_STEPS: Record<CloudQuality, number> = {
  low: 16,
  medium: 24,
  high: 36,
};

/**
 * Generates a tileable 64x64 procedural Blue-Noise DataTexture (zero external assets)
 * using R2 quasirandom low-discrepancy sequence with high-pass void-and-cluster perturbation
 * so temporal raymarch dithering converges silently with minimal banding.
 */
function createBlueNoiseTexture(size = 64): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  const g = 1.324717957244746;
  const a1 = 1 / g;
  const a2 = 1 / (g * g);

  const raw = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      // Interleaved R2 quasirandom + Cranley-Patterson spatial phase scatter
      const r2 = ((0.5 + a1 * x + a2 * y) % 1 + 1) % 1;
      const hash =
        ((Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1 + 1) % 1;
      raw[y * size + x] = (r2 * 0.65 + hash * 0.35) % 1;
    }
  }

  // Single torus high-pass pass shifts spectrum energy into high frequencies (blue-noise profile)
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const c = raw[y * size + x];
      const avg =
        (raw[y * size + ((x + 1) % size)] +
          raw[y * size + ((x - 1 + size) % size)] +
          raw[((y + 1) % size) * size + x] +
          raw[((y - 1 + size) % size) * size + x]) *
        0.25;
      const hp = Math.max(0, Math.min(1, 0.5 + (c - avg) * 1.65));
      const v = Math.round(hp * 255);
      const o = (y * size + x) * 4;
      data[o] = v;
      data[o + 1] = v;
      data[o + 2] = v;
      data[o + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.name = 'CloudBlueNoise64';
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Half-Resolution rgba16float WebGPU Compute Volumetric Cloud Layer
 * with Blue-Noise Dithering & Motion-Warped Temporal Reprojection.
 *
 * - Executes raymarching once per frame into ping-pong half-res StorageTextures (RGBA16Float).
 * - Uses procedural 64x64 blue-noise temporal jitter + wind-compensated motion-warped
 *   history reprojection for smooth convergence at a fraction of full-res cost.
 * - Fullscreen sky dome composite simply samples the converged half-res cloud texture.
 * - Retains the shared 256x256 world-space 3D cloud shadow baker for terrain & vehicles.
 */
export class VolumetricClouds {
  public readonly mesh: THREE.Mesh;
  public readonly material: THREE.MeshBasicNodeMaterial;

  private readonly uTime = uniform(0.0);
  private readonly uCameraPos = uniform(new THREE.Vector3());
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
  private readonly uCloudShadowStrength = uniform(0.72);
  private readonly uSteps = uniform(24);
  private readonly uShadowCenterXZ = uniform(new THREE.Vector2(0, 0));
  private readonly uShadowExtent = uniform(720.0);

  // Compute & temporal reprojection uniforms
  private readonly uTexSize = uniform(new THREE.Vector2(640, 360));
  private readonly uInvViewProj = uniform(new THREE.Matrix4());
  private readonly uPrevViewProj = uniform(new THREE.Matrix4());
  private readonly uWindDelta = uniform(new THREE.Vector3());
  private readonly uNoisePhase = uniform(new THREE.Vector2(0, 0));
  private readonly uHistoryValid = uniform(0.0);
  private readonly uActiveTexIndex = uniform(0.0);

  private readonly earthRadius = float(60000.0);
  private readonly blueNoiseTex: THREE.DataTexture;
  private texA: THREE.StorageTexture;
  private texB: THREE.StorageTexture;
  private computePassA: ReturnType<typeof compute>;
  private computePassB: ReturnType<typeof compute>;
  private texW = 640;
  private texH = 360;
  private pingPong = 0;
  private frameCounter = 0;
  private hasPrevCamera = false;
  private prevWindOffset = 0;
  private windOffset = 0;
  private readonly prevViewProjMat = new THREE.Matrix4();
  private readonly currViewProjMat = new THREE.Matrix4();

  // Live 256x256 world-space 3D volumetric cloud shadow map (1 GPU pass shared by terrain + all vehicle materials)
  private readonly cloudShadowRT: THREE.RenderTarget;
  private readonly shadowBakeScene: THREE.Scene;
  private readonly shadowBakeCamera: THREE.OrthographicCamera;
  private readonly shadowBakeMesh: THREE.Mesh;
  private readonly shadowBakeMaterial: THREE.MeshBasicNodeMaterial;
  private shadowFrameCounter = 0;
  private shadowDirty = true;

  constructor() {
    this.blueNoiseTex = createBlueNoiseTexture(64);
    this.texA = this.createCloudStorageTexture(this.texW, this.texH, 'VolumetricCloudsHalfA');
    this.texB = this.createCloudStorageTexture(this.texW, this.texH, 'VolumetricCloudsHalfB');
    this.uTexSize.value.set(this.texW, this.texH);

    this.computePassA = this.buildComputePass(this.texB, this.texA, this.texW, this.texH);
    this.computePassB = this.buildComputePass(this.texA, this.texB, this.texW, this.texH);

    const geo = new THREE.SphereGeometry(1650, 32, 16);
    this.material = this.createCompositeMaterial();
    this.mesh = new THREE.Mesh(geo, this.material);
    this.mesh.name = '__volumetric_clouds__';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = -90;
    this.mesh.userData.isEditorHelper = true; // exclude from scene raycasts

    this.cloudShadowRT = new THREE.RenderTarget(256, 256, {
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      wrapS: THREE.ClampToEdgeWrapping,
      wrapT: THREE.ClampToEdgeWrapping,
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
    });
    this.cloudShadowRT.texture.name = 'VolumetricCloudShadowMap';

    this.shadowBakeMaterial = this.createShadowBakeMaterial();
    this.shadowBakeMesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.shadowBakeMaterial);
    this.shadowBakeMesh.frustumCulled = false;
    this.shadowBakeScene = new THREE.Scene();
    this.shadowBakeScene.add(this.shadowBakeMesh);
    this.shadowBakeCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  }

  private createCloudStorageTexture(w: number, h: number, name: string): THREE.StorageTexture {
    const tex = new THREE.StorageTexture(w, h);
    tex.name = name;
    tex.type = THREE.HalfFloatType;
    tex.format = THREE.RGBAFormat;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    return tex;
  }

  /**
   * Builds a pure-TSL 3D cloud density sampler anchored in planetary shell coordinates.
   * Shared identically between the half-res compute pass and the 256x256 shadow baker.
   */
  private createDensitySampler() {
    const earthRadius = this.earthRadius;
    return Fn(
      ([worldPos, useDetail]: [ReturnType<typeof vec3>, ReturnType<typeof float>]) => {
        const innerR = earthRadius.add(this.uBaseAlt);
        const alt = worldPos.length().sub(innerR);
        const hNorm = clamp(alt.div(max(this.uThickness, 100.0)), 0.0, 1.0);

        // Cumulus vertical height gradient: flat condensation base, puffy rounded top
        const bottomGrad = smoothstep(float(0.0), float(0.18), hNorm);
        const topGrad = smoothstep(float(1.0), float(0.58), hNorm);
        const heightProfile = bottomGrad.mul(topGrad);

        const wind = vec3(this.uTime.mul(145.0), float(0.0), this.uTime.mul(62.0));
        const baseCoord = worldPos.add(wind).mul(0.00038);

        const baseFbm = fbmCloudBase3D(baseCoord);
        const coverageThresh = float(1.0).sub(clamp(this.uCoverage, 0.05, 0.96)).mul(0.68).add(0.14);
        const shaped = clamp(
          baseFbm.mul(heightProfile).sub(coverageThresh.mul(0.72)).div(max(float(1.0).sub(coverageThresh), 0.16)),
          0.0,
          1.0,
        );
        const edgeSoft = mix(float(0.36), float(0.06), clamp(this.uSharpness, 0.0, 1.0));
        const baseDensity = smoothstep(float(0.0), edgeSoft, shaped).toVar();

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
  }

  private buildComputePass(
    readHistTex: THREE.StorageTexture,
    writeTex: THREE.StorageTexture,
    w: number,
    h: number,
  ) {
    const earthRadius = this.earthRadius;
    const sampleCloudDensity = this.createDensitySampler();

    const node = Fn(() => {
      const idx = instanceIndex.toFloat();
      const px = idx.mod(this.uTexSize.x);
      const py = floor(idx.div(this.uTexSize.x));
      const pixelCoord = uvec2(px.toUint(), py.toUint());

      // Half-res UV & NDC reconstruction (WebGPU top-down UV -> Y-up NDC)
      const screenUv = vec2(
        px.add(0.5).div(this.uTexSize.x),
        py.add(0.5).div(this.uTexSize.y),
      );
      const ndc = vec2(
        screenUv.x.mul(2.0).sub(1.0),
        float(1.0).sub(screenUv.y.mul(2.0)),
      );
      const farWorld4 = this.uInvViewProj.mul(vec4(ndc, float(1.0), float(1.0)));
      const farWorld = farWorld4.xyz.div(max(farWorld4.w, float(1e-4)));
      const rayDir = normalize(farWorld.sub(this.uCameraPos));
      const sunDir = normalize(this.uSunDir);

      const finalColor = vec3(0.0).toVar();
      const finalAlpha = float(0.0).toVar();
      const tWeighted = float(0.0).toVar();
      const tWeightSum = float(0.0).toVar();
      const tMidFallback = float(6000.0).toVar();

      If(rayDir.y.greaterThan(0.018), () => {
        const innerR = earthRadius.add(this.uBaseAlt);
        const outerR = innerR.add(max(this.uThickness, 200.0));
        const rayOrigin = vec3(this.uCameraPos.x, earthRadius.add(this.uCameraPos.y), this.uCameraPos.z);

        const b = dot(rayOrigin, rayDir);
        const cIn = dot(rayOrigin, rayOrigin).sub(innerR.mul(innerR));
        const cOut = dot(rayOrigin, rayOrigin).sub(outerR.mul(outerR));
        const tEnter = b.negate().add(sqrt(max(b.mul(b).sub(cIn), 0.0)));
        const tExit = b.negate().add(sqrt(max(b.mul(b).sub(cOut), 0.0)));

        const marchLen = clamp(tExit.sub(tEnter), 400.0, 19000.0);
        tMidFallback.assign(tEnter.add(marchLen.mul(0.35)));
        const stepSize = marchLen.div(this.uSteps);

        // Tileable 64x64 Blue-Noise temporal dithering (zero step banding)
        const bnUv = fract(vec2(px, py).div(64.0).add(this.uNoisePhase));
        const jitter = vec4(texture(this.blueNoiseTex, bnUv).level(float(0))).r;
        const currentT = tEnter.add(stepSize.mul(jitter)).toVar();

        const cosTheta = dot(rayDir, sunDir);
        const phase = dualLobeHG(cosTheta, float(0.74), float(-0.28));

        const transmittance = float(1.0).toVar();
        const scatteredLight = vec3(0.0).toVar();

        const ambientTop = mix(this.uZenithColor, this.uHorizonColor, float(0.32)).mul(1.18);
        const ambientBottom = mix(this.uZenithColor, vec3(0.08, 0.1, 0.16), float(0.55)).mul(0.32);

        Loop(36, ({ i }) => {
          If(i.toFloat().greaterThanEqual(this.uSteps), () => {
            Break();
          });

          const p = rayOrigin.add(rayDir.mul(currentT));
          const density = sampleCloudDensity(p, float(1.0));

          If(density.greaterThan(0.002), () => {
            const sunOpticalDepth = float(0.0).toVar();
            const sunStep = max(this.uThickness.mul(0.28), 260.0);

            sunOpticalDepth.addAssign(sampleCloudDensity(p.add(sunDir.mul(sunStep.mul(0.55))), float(0.0)).mul(0.5));
            sunOpticalDepth.addAssign(sampleCloudDensity(p.add(sunDir.mul(sunStep.mul(1.5))), float(0.0)).mul(0.85));
            sunOpticalDepth.addAssign(sampleCloudDensity(p.add(sunDir.mul(sunStep.mul(2.9))), float(0.0)).mul(1.1));

            const shadowDist = sunOpticalDepth.mul(2.45);
            const beerDirect = exp(shadowDist.negate());
            const beerMulti = exp(shadowDist.mul(-0.36)).mul(0.45);
            const powder = float(1.0).sub(exp(density.mul(-3.0))).mul(0.75).add(0.28);

            const directEnergy = beerDirect.mul(phase.mul(3.2).add(0.65)).add(beerMulti.mul(0.35)).mul(powder);
            const hNorm = clamp(p.length().sub(innerR).div(max(this.uThickness, 100.0)), 0.0, 1.0);
            const ambient = mix(ambientBottom, ambientTop, smoothstep(float(0.05), float(0.82), hNorm));

            const sampleLuminance = this.uSunColor.mul(directEnergy).mul(3.15).add(ambient);
            const extinction = density.mul(stepSize).mul(0.0052);
            const stepTransmittance = exp(extinction.negate());
            const sampleWeight = transmittance.mul(float(1.0).sub(stepTransmittance));

            scatteredLight.addAssign(sampleLuminance.mul(sampleWeight));
            tWeighted.addAssign(currentT.mul(sampleWeight));
            tWeightSum.addAssign(sampleWeight);
            transmittance.mulAssign(stepTransmittance);

            If(transmittance.lessThan(0.02), () => {
              transmittance.assign(0.0);
              Break();
            });
          });

          currentT.addAssign(stepSize);
        });

        const rawAlpha = clamp(float(1.0).sub(transmittance), 0.0, 1.0);
        const horizonFade = smoothstep(float(0.012), float(0.068), rayDir.y);
        const cloudColor = scatteredLight.div(max(rawAlpha, 0.001));
        const aerialMix = mix(this.uHorizonColor, cloudColor, smoothstep(float(0.015), float(0.08), rayDir.y));

        finalColor.assign(aerialMix);
        finalAlpha.assign(rawAlpha.mul(horizonFade));
      });

      const currRGBA = vec4(finalColor, finalAlpha);
      const outRGBA = currRGBA.toVar();

      // Motion-warped temporal reprojection (compensates for both camera turn AND wind drift)
      If(this.uHistoryValid.greaterThan(0.5).and(rayDir.y.greaterThan(0.012)), () => {
        const hitDist = tWeightSum.greaterThan(0.001).select(tWeighted.div(max(tWeightSum, 0.001)), tMidFallback);
        const hitPos = this.uCameraPos.add(rayDir.mul(hitDist));
        const prevPos = hitPos.sub(this.uWindDelta);
        const prevClip = this.uPrevViewProj.mul(vec4(prevPos, float(1.0)));

        If(prevClip.w.greaterThan(0.001), () => {
          const prevNdc = prevClip.xy.div(prevClip.w);
          const prevUv = vec2(
            prevNdc.x.mul(0.5).add(0.5),
            float(0.5).sub(prevNdc.y.mul(0.5)),
          );
          const inBounds = prevUv.x.greaterThan(0.002)
            .and(prevUv.x.lessThan(0.998))
            .and(prevUv.y.greaterThan(0.002))
            .and(prevUv.y.lessThan(0.998));

          If(inBounds, () => {
            const hist = vec4(texture(readHistTex, prevUv).level(float(0)));
            const disocc = abs(currRGBA.a.sub(hist.a));
            const histWeight = clamp(float(0.86).sub(disocc.mul(1.1)), 0.2, 0.86);
            outRGBA.assign(mix(currRGBA, hist, histWeight));
          });
        });
      });

      textureStore(writeTex, pixelCoord, outRGBA).toWriteOnly();
    });

    const cn = compute(node(), w * h, [64]);
    cn.name = 'VolumetricCloudsHalfResCompute';
    return cn;
  }

  private createCompositeMaterial(): THREE.MeshBasicNodeMaterial {
    const mat = new THREE.MeshBasicNodeMaterial({
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
      fog: false,
    });

    mat.colorNode = Fn(() => {
      const sA = vec4(texture(this.texA, screenUV));
      const sB = vec4(texture(this.texB, screenUV));
      return mix(sA, sB, this.uActiveTexIndex);
    })();
    mat.needsUpdate = true;
    return mat;
  }

  /**
   * Builds the dedicated 256x256 GPU baker material that marches 4 Beer-Lambert steps through
   * the exact 3D planetary cloud shell once per update.
   */
  private createShadowBakeMaterial(): THREE.MeshBasicNodeMaterial {
    const mat = new THREE.MeshBasicNodeMaterial({
      depthTest: false,
      depthWrite: false,
      fog: false,
    });

    const earthRadius = this.earthRadius;
    const sampleCloudDensity = this.createDensitySampler();

    const bakeShader = Fn(() => {
      const sunDir = normalize(this.uSunDir);
      const trans = float(1.0).toVar();

      If(
        this.uCloudShadowsEnabled.greaterThan(0.5).and(sunDir.y.greaterThan(0.015)),
        () => {
          const worldXZ = this.uShadowCenterXZ.add(uv().sub(0.5).mul(this.uShadowExtent));
          const innerR = earthRadius.add(this.uBaseAlt);
          const outerR = innerR.add(max(this.uThickness, 200.0));
          const shadowOrigin = vec3(worldXZ.x, earthRadius, worldXZ.y);

          const b = dot(shadowOrigin, sunDir);
          const cIn = dot(shadowOrigin, shadowOrigin).sub(innerR.mul(innerR));
          const cOut = dot(shadowOrigin, shadowOrigin).sub(outerR.mul(outerR));
          const tEnter = b.negate().add(sqrt(max(b.mul(b).sub(cIn), 0.0)));
          const tExit = b.negate().add(sqrt(max(b.mul(b).sub(cOut), 0.0)));

          const marchLen = clamp(tExit.sub(tEnter), 250.0, 9500.0);
          const stepLen = marchLen.mul(0.25);

          const p0 = shadowOrigin.add(sunDir.mul(tEnter.add(marchLen.mul(0.14))));
          const p1 = shadowOrigin.add(sunDir.mul(tEnter.add(marchLen.mul(0.38))));
          const p2 = shadowOrigin.add(sunDir.mul(tEnter.add(marchLen.mul(0.62))));
          const p3 = shadowOrigin.add(sunDir.mul(tEnter.add(marchLen.mul(0.84))));

          const dSum = sampleCloudDensity(p0, float(0.0))
            .add(sampleCloudDensity(p1, float(0.0)))
            .add(sampleCloudDensity(p2, float(0.0)))
            .add(sampleCloudDensity(p3, float(0.0)));

          const opticalDepth = dSum.mul(stepLen).mul(0.0042);
          const beer = exp(opticalDepth.negate());
          const sunFade = smoothstep(float(0.02), float(0.14), sunDir.y);
          const shadowWeight = clamp(this.uCloudShadowStrength, 0.0, 1.0).mul(sunFade);

          trans.assign(mix(float(1.0), beer, shadowWeight));
        },
      );

      return vec4(trans, trans, trans, 1.0);
    });

    mat.colorNode = bakeShader();
    mat.needsUpdate = true;
    return mat;
  }

  /**
   * Resizes the half-resolution rgba16float compute cloud targets cleanly.
   */
  public resize(viewportWidth: number, viewportHeight: number): void {
    const nextW = Math.max(128, Math.floor(viewportWidth * 0.5));
    const nextH = Math.max(72, Math.floor(viewportHeight * 0.5));
    if (nextW === this.texW && nextH === this.texH) return;

    this.texW = nextW;
    this.texH = nextH;
    this.uTexSize.value.set(nextW, nextH);

    this.texA.dispose();
    this.texB.dispose();
    this.texA = this.createCloudStorageTexture(nextW, nextH, 'VolumetricCloudsHalfA');
    this.texB = this.createCloudStorageTexture(nextW, nextH, 'VolumetricCloudsHalfB');
    this.computePassA = this.buildComputePass(this.texB, this.texA, nextW, nextH);
    this.computePassB = this.buildComputePass(this.texA, this.texB, nextW, nextH);
    this.material.colorNode = Fn(() => {
      const sA = vec4(texture(this.texA, screenUV));
      const sB = vec4(texture(this.texB, screenUV));
      return mix(sA, sB, this.uActiveTexIndex);
    })();
    this.material.needsUpdate = true;
    this.hasPrevCamera = false;
    this.uHistoryValid.value = 0.0;
  }

  /**
   * Dispatches one half-resolution rgba16float WebGPU compute frame with blue-noise
   * dithering and wind-compensated motion-warped temporal reprojection.
   */
  public computeFrame(renderer: THREE.WebGPURenderer, camera: THREE.Camera): void {
    if (!this.mesh.visible) return;
    const backendObj = renderer.backend as { isWebGPUBackend?: boolean };
    if (!backendObj?.isWebGPUBackend) return;

    camera.updateMatrixWorld(false);
    this.currViewProjMat.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.uInvViewProj.value.copy(this.currViewProjMat).invert();

    // Golden-ratio R2 temporal phase across frames for blue-noise dithering
    this.frameCounter = (this.frameCounter + 1) % 64;
    this.uNoisePhase.value.set(
      (this.frameCounter * 0.7548776662) % 1,
      (this.frameCounter * 0.569840291) % 1,
    );

    const dWind = this.windOffset - this.prevWindOffset;
    this.uWindDelta.value.set(dWind * 145.0, 0.0, dWind * 62.0);
    this.prevWindOffset = this.windOffset;

    if (this.hasPrevCamera) {
      this.uPrevViewProj.value.copy(this.prevViewProjMat);
      this.uHistoryValid.value = 1.0;
    } else {
      this.uPrevViewProj.value.copy(this.currViewProjMat);
      this.uHistoryValid.value = 0.0;
    }

    const passNode = this.pingPong === 0 ? this.computePassA : this.computePassB;
    try {
      renderer.compute(passNode);
      this.uActiveTexIndex.value = this.pingPong === 0 ? 0.0 : 1.0;
      this.pingPong = 1 - this.pingPong;
      this.prevViewProjMat.copy(this.currViewProjMat);
      this.hasPrevCamera = true;
    } catch {
      // Safe guard while GPU compute pipelines finish warm-up
    }
  }

  /**
   * Renders the shared 256x256 3D volumetric cloud shadow map centered on the active
   * player/camera (texel-snapped to eliminate shimmer).
   */
  public renderShadowMap(
    renderer: THREE.WebGPURenderer,
    anchorPos: THREE.Vector3,
    force = false,
  ): void {
    const texelWorld = this.uShadowExtent.value / 256.0;
    const snapX = Math.round(anchorPos.x / texelWorld) * texelWorld;
    const snapZ = Math.round(anchorPos.z / texelWorld) * texelWorld;
    if (
      Math.abs(snapX - this.uShadowCenterXZ.value.x) > 0.01 ||
      Math.abs(snapZ - this.uShadowCenterXZ.value.y) > 0.01
    ) {
      this.uShadowCenterXZ.value.set(snapX, snapZ);
      this.shadowDirty = true;
    }

    this.shadowFrameCounter++;
    if (!force && !this.shadowDirty && this.shadowFrameCounter % 2 !== 0) {
      return;
    }
    this.shadowDirty = false;

    const prevTarget = renderer.getRenderTarget();
    renderer.setRenderTarget(this.cloudShadowRT);
    renderer.render(this.shadowBakeScene, this.shadowBakeCamera);
    renderer.setRenderTarget(prevTarget);
  }

  public createCloudShadowNode(worldPosNode: ReturnType<typeof vec3>) {
    const shadowUv = worldPosNode.xz
      .sub(this.uShadowCenterXZ)
      .div(this.uShadowExtent)
      .add(0.5);
    const edgeFadeX = smoothstep(float(0.0), float(0.06), shadowUv.x).mul(
      smoothstep(float(0.0), float(0.06), float(1.0).sub(shadowUv.x)),
    );
    const edgeFadeY = smoothstep(float(0.0), float(0.06), shadowUv.y).mul(
      smoothstep(float(0.0), float(0.06), float(1.0).sub(shadowUv.y)),
    );
    const inBounds = edgeFadeX.mul(edgeFadeY);
    const sampled = texture(
      this.cloudShadowRT.texture,
      clamp(shadowUv, vec2(0.002), vec2(0.998)),
    ).r;
    return mix(float(1.0), sampled, inBounds.mul(this.uCloudShadowsEnabled));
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
    this.uSteps.value = QUALITY_STEPS[params.cloudQuality] ?? 24;
    this.uSunDir.value.copy(lighting.sunDirection);
    this.uSunColor.value.copy(lighting.sunColor);
    this.uHorizonColor.value.copy(lighting.horizonColor);
    this.uZenithColor.value.copy(lighting.zenithColor);
    this.shadowDirty = true;
  }

  public update(dt: number, camera: THREE.Camera): void {
    this.mesh.position.copy(camera.position);
    this.uCameraPos.value.copy(camera.position);
    this.windOffset += dt * this.uWindSpeed.value;
    this.uTime.value = this.windOffset;
  }

  public dispose(): void {
    this.mesh.geometry.dispose();
    this.material.dispose();
    this.texA.dispose();
    this.texB.dispose();
    this.blueNoiseTex.dispose();
    this.cloudShadowRT.dispose();
    this.shadowBakeMesh.geometry.dispose();
    this.shadowBakeMaterial.dispose();
  }
}
