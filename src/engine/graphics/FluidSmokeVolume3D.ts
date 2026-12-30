import * as THREE from 'three/webgpu';
import {
  Break,
  Discard,
  Fn,
  If,
  Loop,
  cameraFar,
  cameraNear,
  cameraPosition,
  clamp as tslClamp,
  cos,
  dot,
  exp,
  float,
  interleavedGradientNoise,
  max,
  min,
  mix,
  mrt,
  perspectiveDepthToViewZ,
  positionView,
  positionWorld,
  pow,
  screenCoordinate,
  select,
  sin,
  smoothstep,
  texture3D,
  uniform,
  vec3,
  vec4,
  viewportDepthTexture,
} from 'three/tsl';
import { clamp } from '../physics/PhysicsMath';
import type { SmokeQuality } from '../core/types';

export interface FluidObstacleOBB {
  centerX: number;
  centerY: number;
  centerZ: number;
  rightX: number;
  rightY: number;
  rightZ: number;
  upX: number;
  upY: number;
  upZ: number;
  fwdX: number;
  fwdY: number;
  fwdZ: number;
  halfX: number;
  halfY: number;
  halfZ: number;
  velX: number;
  velY: number;
  velZ: number;
  /** True for vehicles so trailing aero diffuser/wing wake vortices are injected */
  isVehicle?: boolean;
}

export interface FluidWheelVortex {
  worldX: number;
  worldY: number;
  worldZ: number;
  rightX: number;
  rightY: number;
  rightZ: number;
  upX: number;
  upY: number;
  upZ: number;
  fwdX: number;
  fwdY: number;
  fwdZ: number;
  omegaRadS: number;
  radiusM: number;
  slipSpeedMs: number;
  sideSign: number; // +1 left, -1 right
  velX: number;
  velY: number;
  velZ: number;
}

interface FluidVolumePreset {
  nx: number;
  ny: number;
  nz: number;
  marchSteps: number;
  lightSteps: number;
  pressureIters: number;
  simHz: number;
  detailOctaves: 1 | 2 | 3;
}

// 4-tier graphics scaling (Low -> Ultra), balanced for smooth real-time WebGPU drift smoke
const FLUID_VOLUME_PRESETS: Record<SmokeQuality, FluidVolumePreset> = {
  low: {
    nx: 36,
    ny: 16,
    nz: 36,
    marchSteps: 28,
    lightSteps: 3,
    pressureIters: 2,
    simHz: 24,
    detailOctaves: 1,
  },
  medium: {
    nx: 44,
    ny: 18,
    nz: 44,
    marchSteps: 32,
    lightSteps: 3,
    pressureIters: 3,
    simHz: 30,
    detailOctaves: 2,
  },
  high: {
    nx: 56,
    ny: 22,
    nz: 56,
    marchSteps: 56,
    lightSteps: 5,
    pressureIters: 4,
    simHz: 32,
    detailOctaves: 3,
  },
  ultra: {
    nx: 64,
    ny: 26,
    nz: 64,
    marchSteps: 72,
    lightSteps: 6,
    pressureIters: 5,
    simHz: 36,
    detailOctaves: 3,
  },
};

const DOMAIN_W = 20.0; // meters (X)
const DOMAIN_H = 5.4; // meters (Y)
const DOMAIN_D = 20.0; // meters (Z)

/**
 * True 3D Eulerian Navier-Stokes Volumetric Fluid Smoke Simulation + WebGPU 3D Volume Raymarcher.
 *
 * - Zero 2D smoke billboards or overlapping spheres: renders a single continuous 3D fluid domain
 *   (`THREE.Data3DTexture`, hardware trilinearly interpolated) that snaps in integer world voxels
 *   around the car so smoke trails remain 100% locked in 3D world space.
 * - Real 3D fluid physics: Semi-Lagrangian trilinear advection, 3D Vorticity Confinement (curl eddies),
 *   Gauss-Seidel incompressible pressure projection (∇·u = 0), thermal buoyancy, ground boundary roll,
 *   live 3D car body OBB obstacle deflection, and GT3 rear-wing/diffuser trailing wake vortices.
 * - Pixel-accurate 3D scene occlusion via WebGPU `viewportDepthTexture()` so smoke wraps around the
 *   car, fenders, wheels, and wing without clipping or sorting artifacts.
 * - Casts real soft 3D volumetric shadows onto terrain and car via sun-column optical depth integration.
 * - Automatically sleeps at 0.00 ms CPU & GPU whenever no active smoke exists.
 */
export class FluidSmokeVolume3D {
  public readonly group = new THREE.Group();

  private quality: SmokeQuality = 'medium';
  private spec: FluidVolumePreset = FLUID_VOLUME_PRESETS.medium;
  private enabled = true;
  private castShadows = true;

  // Grid dimensions & cell sizes
  private nx = 36;
  private ny = 16;
  private nz = 36;
  private strideY = 36;
  private strideZ = 36 * 16;
  private totalCells = 36 * 16 * 36;
  private dx = DOMAIN_W / 36;
  private dy = DOMAIN_H / 16;
  private dz = DOMAIN_D / 36;
  private invDx = 36 / DOMAIN_W;
  private invDy = 16 / DOMAIN_H;
  private invDz = 36 / DOMAIN_D;

  // Integer world-voxel anchor so fluid stays 100% world-locked while following the car
  private originIx = 0;
  private originIz = 0;
  private originMinY = -0.15;
  private hasAnchored = false;

  // 3D Eulerian Fluid Field Buffers (zero per-frame GC)
  private vx!: Float32Array;
  private vy!: Float32Array;
  private vz!: Float32Array;
  private vx2!: Float32Array;
  private vy2!: Float32Array;
  private vz2!: Float32Array;

  private dens!: Float32Array;
  private dens2!: Float32Array;
  private temp!: Float32Array;
  private temp2!: Float32Array;

  // Density-weighted premultiplied RGB color so tire smoke, sand dust, mud mist & exhaust mix in 3D
  private colR!: Float32Array;
  private colG!: Float32Array;
  private colB!: Float32Array;
  private colR2!: Float32Array;
  private colG2!: Float32Array;
  private colB2!: Float32Array;

  private div!: Float32Array;
  private pres!: Float32Array;
  private curlX!: Float32Array;
  private curlY!: Float32Array;
  private curlZ!: Float32Array;
  private curlMag!: Float32Array;
  private solid!: Uint8Array;

  // Tight active 3D bounding box for fast sparse updates & 0.00 ms sleep when empty
  private activeMinX = 0;
  private activeMaxX = -1;
  private activeMinY = 0;
  private activeMaxY = -1;
  private activeMinZ = 0;
  private activeMaxZ = -1;
  private prevMinX = 0;
  private prevMaxX = -1;
  private prevMinY = 0;
  private prevMaxY = -1;
  private prevMinZ = 0;
  private prevMaxZ = -1;

  private maxActiveDensity = 0;
  private hasFreshInjection = false;
  private simAccumulator = 0;
  private elapsedTime = 0;

  // GPU 3D Texture & Volume Raymarch Mesh
  private texBytes!: Uint8Array;
  private volumeTex!: THREE.Data3DTexture;
  private boxGeo: THREE.BoxGeometry | null = null;
  private volumeMat: THREE.MeshBasicNodeMaterial | null = null;
  private volumeMesh: THREE.Mesh | null = null;

  // TSL Uniforms
  private readonly uTime = uniform(0.0);
  private readonly uSunDir = uniform(new THREE.Vector3(0.4, 0.7, 0.4).normalize());
  private readonly uBoxMin = uniform(new THREE.Vector3(-DOMAIN_W * 0.5, -0.15, -DOMAIN_D * 0.5));
  private readonly uBoxMax = uniform(
    new THREE.Vector3(DOMAIN_W * 0.5, DOMAIN_H - 0.15, DOMAIN_D * 0.5),
  );
  private readonly uInvBoxSize = uniform(
    new THREE.Vector3(1 / DOMAIN_W, 1 / DOMAIN_H, 1 / DOMAIN_D),
  );
  private readonly uDensityScale = uniform(1.0);
  private readonly uShadowDensityScale = uniform(1.0);

  constructor(initialQuality: SmokeQuality = 'medium') {
    this.group.name = '__FluidSmokeVolume3D__';
    this.rebuildGrid(initialQuality);
  }

  public setSettings(
    enabled: boolean,
    quality: SmokeQuality,
    density: number,
    castShadows: boolean,
  ): void {
    this.enabled = enabled;
    this.castShadows = castShadows;
    const dens = clamp(density, 0.2, 2.5);
    this.uDensityScale.value = dens;
    this.uShadowDensityScale.value = dens * (castShadows ? 1.0 : 0.0);

    if (quality !== this.quality) {
      this.rebuildGrid(quality);
    }

    if (this.volumeMesh) {
      this.volumeMesh.castShadow = castShadows;
      this.volumeMesh.visible = this.enabled && this.isAwake();
    }
    this.group.visible = this.enabled;
  }

  public isAwake(): boolean {
    return this.maxActiveDensity > 0.0025 || this.hasFreshInjection;
  }

  public clear(): void {
    this.vx.fill(0);
    this.vy.fill(0);
    this.vz.fill(0);
    this.dens.fill(0);
    this.temp.fill(0);
    this.colR.fill(0);
    this.colG.fill(0);
    this.colB.fill(0);
    this.pres.fill(0);
    this.solid.fill(0);
    this.texBytes.fill(0);
    this.volumeTex.needsUpdate = true;
    this.maxActiveDensity = 0;
    this.hasFreshInjection = false;
    this.activeMaxX = -1;
    this.prevMaxX = -1;
    if (this.volumeMesh) this.volumeMesh.visible = false;
  }

  private rebuildGrid(quality: SmokeQuality): void {
    this.disposeGpu();
    this.quality = quality;
    const spec = FLUID_VOLUME_PRESETS[quality] ?? FLUID_VOLUME_PRESETS.medium;
    this.spec = spec;

    this.nx = spec.nx;
    this.ny = spec.ny;
    this.nz = spec.nz;
    this.strideY = this.nx;
    this.strideZ = this.nx * this.ny;
    this.totalCells = this.nx * this.ny * this.nz;

    this.dx = DOMAIN_W / this.nx;
    this.dy = DOMAIN_H / this.ny;
    this.dz = DOMAIN_D / this.nz;
    this.invDx = this.nx / DOMAIN_W;
    this.invDy = this.ny / DOMAIN_H;
    this.invDz = this.nz / DOMAIN_D;
    this.hasAnchored = false;

    const N = this.totalCells;
    this.vx = new Float32Array(N);
    this.vy = new Float32Array(N);
    this.vz = new Float32Array(N);
    this.vx2 = new Float32Array(N);
    this.vy2 = new Float32Array(N);
    this.vz2 = new Float32Array(N);

    this.dens = new Float32Array(N);
    this.dens2 = new Float32Array(N);
    this.temp = new Float32Array(N);
    this.temp2 = new Float32Array(N);

    this.colR = new Float32Array(N);
    this.colG = new Float32Array(N);
    this.colB = new Float32Array(N);
    this.colR2 = new Float32Array(N);
    this.colG2 = new Float32Array(N);
    this.colB2 = new Float32Array(N);

    this.div = new Float32Array(N);
    this.pres = new Float32Array(N);
    this.curlX = new Float32Array(N);
    this.curlY = new Float32Array(N);
    this.curlZ = new Float32Array(N);
    this.curlMag = new Float32Array(N);
    this.solid = new Uint8Array(N);

    this.maxActiveDensity = 0;
    this.hasFreshInjection = false;
    this.activeMaxX = -1;
    this.prevMaxX = -1;

    // Hardware trilinear-interpolated 3D RGBA8 Fluid Density + Albedo Volume Texture
    this.texBytes = new Uint8Array(N * 4);
    const volTex = new THREE.Data3DTexture(this.texBytes, this.nx, this.ny, this.nz);
    volTex.format = THREE.RGBAFormat;
    volTex.type = THREE.UnsignedByteType;
    volTex.minFilter = THREE.LinearFilter;
    volTex.magFilter = THREE.LinearFilter;
    volTex.wrapS = THREE.ClampToEdgeWrapping;
    volTex.wrapT = THREE.ClampToEdgeWrapping;
    volTex.wrapR = THREE.ClampToEdgeWrapping;
    volTex.generateMipmaps = false;
    volTex.unpackAlignment = 1;
    volTex.needsUpdate = true;
    this.volumeTex = volTex;

    this.buildVolumeMesh(volTex, spec);
  }

  private buildVolumeMesh(volTex: THREE.Data3DTexture, spec: FluidVolumePreset): void {
    const boxGeo = new THREE.BoxGeometry(1, 1, 1);

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = `FluidSmokeVolume3D_${this.quality}`;
    mat.transparent = true;
    mat.depthTest = false; // Manual scene-depth clipping via viewportDepthTexture() for seamless inside/outside volume rendering!
    mat.depthWrite = false;
    mat.side = THREE.BackSide;

    const marchSteps = spec.marchSteps;
    const lightSteps = spec.lightSteps;
    const twoOctaves = spec.detailOctaves >= 2;
    const threeOctaves = spec.detailOctaves >= 3;

    // 3D world-space multi-octave domain-warped billow turbulence with camera-distance LOD (<20m / 20-70m / >70m)
    const sampleFluidDetail = (
      worldP: ReturnType<typeof vec3>,
      baseDens: ReturnType<typeof float>,
      wOct2: ReturnType<typeof float>,
      wOct3: ReturnType<typeof float>,
    ) => {
      const t = this.uTime.mul(0.68);
      const p1 = worldP.mul(1.22);
      const warpA = vec3(
        sin(p1.y.mul(1.45).add(t)).mul(0.42),
        cos(p1.z.mul(1.38).sub(t.mul(0.75))).mul(0.42),
        sin(p1.x.mul(1.52).add(t.mul(0.85))).mul(0.42),
      );
      const q = p1.add(warpA);
      // Billowy abs/rounded waves prevent regular sine striping
      const n1 = sin(q.x.mul(2.1).add(q.z.mul(0.65)).add(t.mul(0.35)))
        .mul(cos(q.y.mul(1.95).sub(q.x.mul(0.55)).sub(t.mul(0.30))))
        .mul(sin(q.z.mul(2.2).add(q.y.mul(0.48)).add(t.mul(0.28))));

      const turb = n1.mul(0.32).toVar();
      if (twoOctaves) {
        If(wOct2.greaterThan(float(0.01)), () => {
          const q2 = q.mul(2.15).add(vec3(n1.mul(0.65), n1.mul(-0.52), n1.mul(0.48)));
          const n2 = cos(q2.x.mul(2.3).sub(t.mul(0.85)))
            .mul(sin(q2.y.mul(2.2).add(t.mul(0.72))))
            .mul(cos(q2.z.mul(2.4).sub(t.mul(0.78))));
          turb.addAssign(n2.mul(0.22).mul(wOct2));
          if (threeOctaves) {
            If(wOct3.greaterThan(float(0.01)), () => {
              const n3 = sin(q2.x.mul(4.7).add(t.mul(1.1)))
                .mul(cos(q2.y.mul(4.5).sub(t.mul(0.95))))
                .mul(sin(q2.z.mul(4.9).add(t.mul(1.05))));
              turb.addAssign(n3.mul(0.11).mul(wOct3));
            });
          }
        });
      }

      // Erode gently at cloud fringes while preserving thick creamy core volume
      const edgeWeight = tslClamp(float(1.0).sub(baseDens.mul(0.36)), float(0.16), float(0.92));
      const detailFactor = tslClamp(float(1.0).add(turb.mul(edgeWeight).mul(1.55)), float(0.10), float(1.48));
      return max(float(0.0), baseDens.mul(detailFactor).sub(float(0.010)));
    };

    // Full WebGPU 3D Volumetric Raymarcher with Scene-Depth Occlusion & Multi-Tap Sun Self-Shadowing
    const raymarchVolume = Fn(() => {
      // CRITICAL: Sample viewportDepthTexture in uniform control flow BEFORE any If/Discard!
      const sceneDepthRaw = viewportDepthTexture().r;
      const sceneViewDist = perspectiveDepthToViewZ(sceneDepthRaw, cameraNear, cameraFar).negate();

      const ro = cameraPosition;
      const toFrag = positionWorld.sub(ro);
      const fragRayDist = toFrag.length();
      const rd = toFrag.div(max(fragRayDist, float(1e-4)));
      const fragViewDist = max(positionView.z.negate(), float(1e-4));
      const sceneRayDist = sceneViewDist.mul(fragRayDist.div(fragViewDist));

      // Safe world-space Ray-AABB intersection against [uBoxMin, uBoxMax]
      const safeRd = vec3(
        select(rd.x.abs().lessThan(float(1e-5)), float(1e-5), rd.x),
        select(rd.y.abs().lessThan(float(1e-5)), float(1e-5), rd.y),
        select(rd.z.abs().lessThan(float(1e-5)), float(1e-5), rd.z),
      );
      const invRd = vec3(1.0, 1.0, 1.0).div(safeRd);
      const t0 = this.uBoxMin.sub(ro).mul(invRd);
      const t1 = this.uBoxMax.sub(ro).mul(invRd);
      const tSmall = min(t0, t1);
      const tLarge = max(t0, t1);

      const tBoxEnter = max(max(tSmall.x, tSmall.y), tSmall.z);
      const tBoxExit = min(min(tLarge.x, tLarge.y), tLarge.z);

      const tEnter = max(float(0.0), tBoxEnter);
      const tExit = min(tBoxExit, sceneRayDist);
      const marchLen = tExit.sub(tEnter);

      If(marchLen.lessThanEqual(float(0.005)), () => {
        Discard();
      });

      // Camera-distance LOD (< 20m full detail, 20-70m smoothstep reduction, > 70m fast coarse march)
      const boxCenter = this.uBoxMin.add(this.uBoxMax).mul(0.5);
      const camToVolDist = boxCenter.sub(ro).length();
      const lodOct3 = float(1.0).sub(smoothstep(float(20.0), float(45.0), camToVolDist));
      const lodOct2 = float(1.0).sub(smoothstep(float(35.0), float(70.0), camToVolDist));
      const lodStepScale = mix(float(1.0), float(0.45), smoothstep(float(25.0), float(80.0), camToVolDist));
      const activeSteps = max(float(14.0), float(marchSteps).mul(lodStepScale));
      const stepLen = marchLen.div(activeSteps);
      const jitter = interleavedGradientNoise(screenCoordinate.xy);

      // Dual-lobe Henyey-Greenstein phase (crisp backlit silver lining + soft forward-scatter wrap)
      const cosTheta = dot(rd, this.uSunDir);
      const g1 = float(0.62);
      const g1Sq = g1.mul(g1);
      const denom1 = pow(
        max(float(0.14), float(1.0).add(g1Sq).sub(g1.mul(2.0).mul(cosTheta))),
        float(1.5),
      );
      const phaseFwd = float(1.0).sub(g1Sq).div(denom1.mul(4.0));

      const g2 = float(-0.25);
      const g2Sq = g2.mul(g2);
      const denom2 = pow(
        max(float(0.14), float(1.0).add(g2Sq).sub(g2.mul(2.0).mul(cosTheta))),
        float(1.5),
      );
      const phaseBack = float(1.0).sub(g2Sq).div(denom2.mul(4.0));
      const phaseHG = mix(phaseBack, phaseFwd, float(0.68)).add(0.72);

      const sunLightCol = vec3(1.32, 1.24, 1.12).mul(phaseHG);
      const skyFillCol = vec3(0.58, 0.68, 0.82);
      const groundBounceCol = vec3(0.28, 0.25, 0.23);
      const lightStepWorld = float(0.48);

      const accumLight = vec3(0.0, 0.0, 0.0).toVar();
      const transmittance = float(1.0).toVar();

      Loop(marchSteps, ({ i }) => {
        If(float(i).greaterThanEqual(activeSteps), () => {
          Break();
        });
        const tCur = tEnter.add(stepLen.mul(float(i).add(jitter)));
        const samplePos = ro.add(rd.mul(tCur));
        const uvw = samplePos.sub(this.uBoxMin).mul(this.uInvBoxSize);

        // Explicit LOD 0 (`textureSampleLevel`) keeps hardware trilinear filtering 100% WGSL uniform-safe inside Loop/If!
        const voxel = vec4(texture3D(volTex, uvw).level(float(0)));
        // Decode square-root-encoded density for ultra-smooth low-density wispy smoke tails
        const rawDens = voxel.w.mul(voxel.w).mul(2.85).mul(this.uDensityScale);

        If(rawDens.greaterThan(float(0.004)), () => {
          // Soft edge fade near domain boundaries so smoke never clips flat on the box sides
          const bx = min(uvw.x, float(1.0).sub(uvw.x));
          const by = min(float(1.0).sub(uvw.y), float(0.25)); // Keep ground contact crisp!
          const bz = min(uvw.z, float(1.0).sub(uvw.z));
          const boxEdgeFade = tslClamp(min(min(bx, bz).mul(11.0), by.mul(6.5)), float(0.0), float(1.0));

          // Soft contact feathering right against opaque car/terrain surfaces (zero hard depth seams!)
          const depthFeather = tslClamp(tExit.sub(tCur).mul(5.5), float(0.0), float(1.0));

          const localDens = sampleFluidDetail(samplePos, rawDens, lodOct2, lodOct3)
            .mul(boxEdgeFade)
            .mul(depthFeather);

          If(localDens.greaterThan(float(0.003)), () => {
            // Multi-tap 3D volumetric sun light-march through the actual fluid grid!
            const sunTau = float(0.0).toVar();
            Loop(lightSteps, ({ i: li }) => {
              const lDist = lightStepWorld.mul(float(li).add(0.65));
              const lPos = samplePos.add(this.uSunDir.mul(lDist));
              const lUvw = lPos.sub(this.uBoxMin).mul(this.uInvBoxSize);
              const inBox = lUvw.x
                .greaterThan(float(0.0))
                .and(lUvw.x.lessThan(float(1.0)))
                .and(lUvw.y.greaterThan(float(0.0)))
                .and(lUvw.y.lessThan(float(1.0)))
                .and(lUvw.z.greaterThan(float(0.0)))
                .and(lUvw.z.lessThan(float(1.0)));
              If(inBox, () => {
                const lVox = vec4(texture3D(volTex, lUvw).level(float(0)));
                const lDens = lVox.w.mul(lVox.w).mul(2.85).mul(this.uDensityScale);
                sunTau.addAssign(lDens.mul(lightStepWorld));
              });
            });

            // Dual-lobe Beer-Lambert + Beer-Powder multiple scattering for bright creamy sunlit tire smoke!
            const directTrans = exp(sunTau.mul(-1.65));
            const multiScatter = exp(sunTau.mul(-0.36));
            const powder = float(1.0).sub(exp(sunTau.mul(-2.1))).mul(0.55).add(0.45);
            const sunEnergy = mix(directTrans, multiScatter, float(0.42)).mul(mix(float(1.0), powder, float(0.52)));

            const heightFrac = tslClamp(uvw.y, float(0.0), float(1.0));
            const ambient = mix(groundBounceCol, skyFillCol, heightFrac.mul(0.85).add(0.15));
            const smokeAlbedo = voxel.xyz;
            const stepLit = smokeAlbedo.mul(ambient.add(sunLightCol.mul(sunEnergy)));

            const opticalDepth = localDens.mul(stepLen).mul(1.85);
            const stepTrans = exp(opticalDepth.negate());
            const stepAlpha = float(1.0).sub(stepTrans);

            accumLight.addAssign(stepLit.mul(transmittance).mul(stepAlpha));
            transmittance.mulAssign(stepTrans);

            If(transmittance.lessThan(float(0.015)), () => {
              Break();
            });
          });
        });
      });

      const finalAlpha = tslClamp(float(1.0).sub(transmittance), float(0.0), float(0.95));
      If(finalAlpha.lessThan(float(0.006)), () => {
        Discard();
      });

      const finalRgb = accumLight.div(max(finalAlpha, float(0.008)));
      return vec4(finalRgb, finalAlpha);
    })();

    // Assign to outputNode (NOT colorNode) so RenderPipeline MRT gets full RGBA while the shadow pass
    // ONLY executes the fast 4-tap maskShadowNode and never evaluates viewportDepthTexture()!
    mat.outputNode = raymarchVolume;

    // True 3D Volumetric Shadow Casting: exact ray-AABB slab intersection across [uBoxMin, uBoxMax]
    // along uSunDir so EVERY shadow-map texel integrates the FULL chord through the smoke core!
    mat.maskShadowNode = Fn(() => {
      const rd = this.uSunDir;
      const safeRd = vec3(
        select(rd.x.abs().lessThan(float(1e-5)), float(1e-5), rd.x),
        select(rd.y.abs().lessThan(float(1e-5)), float(1e-5), rd.y),
        select(rd.z.abs().lessThan(float(1e-5)), float(1e-5), rd.z),
      );
      const invRd = vec3(1.0, 1.0, 1.0).div(safeRd);
      const t0 = this.uBoxMin.sub(positionWorld).mul(invRd);
      const t1 = this.uBoxMax.sub(positionWorld).mul(invRd);
      const tSmall = min(t0, t1);
      const tLarge = max(t0, t1);
      const tMin = max(max(tSmall.x, tSmall.y), tSmall.z);
      const tMax = min(min(tLarge.x, tLarge.y), tLarge.z);
      const chordLen = max(float(0.0), tMax.sub(tMin));
      const shadowStep = chordLen.div(float(6.0));
      const dither = interleavedGradientNoise(screenCoordinate.xy);

      const sunTau = float(0.0).toVar();
      If(chordLen.greaterThan(float(0.02)), () => {
        Loop(6, ({ i }) => {
          const sDist = tMin.add(shadowStep.mul(float(i).add(dither)));
          const sPos = positionWorld.add(rd.mul(sDist));
          const sUvw = sPos.sub(this.uBoxMin).mul(this.uInvBoxSize);
          const sVox = vec4(texture3D(volTex, sUvw).level(float(0)));
          const sDens = sVox.w.mul(sVox.w).mul(2.85).mul(this.uShadowDensityScale);
          sunTau.addAssign(sDens.mul(shadowStep));
        });
      });

      const shadowOpacity = tslClamp(
        float(1.0).sub(exp(sunTau.mul(-1.65))),
        float(0.0),
        float(0.84),
      );
      return dither.lessThanEqual(shadowOpacity);
    })();

    // Clean zero-velocity MRT so motion blur doesn't smear volumetric smoke
    mat.mrtNode = mrt({ velocity: vec4(0.0, 0.0, 0.0, 0.0) });

    const mesh = new THREE.Mesh(boxGeo, mat);
    mesh.name = '__FluidSmokeVolumeBox__';
    mesh.frustumCulled = false;
    mesh.castShadow = this.castShadows;
    mesh.receiveShadow = false;
    mesh.renderOrder = 6;
    mesh.visible = false;
    mesh.scale.set(DOMAIN_W, DOMAIN_H, DOMAIN_D);

    this.boxGeo = boxGeo;
    this.volumeMat = mat;
    this.volumeMesh = mesh;
    this.group.add(mesh);
  }

  /**
   * Repositions the 3D fluid domain in exact integer voxel steps around the vehicle
   * so existing smoke trails stay 100% locked in 3D world space!
   */
  public syncDomainCenter(carX: number, groundY: number, carZ: number): void {
    const targetIx = Math.round((carX - DOMAIN_W * 0.5) * this.invDx);
    const targetIz = Math.round((carZ - DOMAIN_D * 0.5) * this.invDz);
    const targetMinY = Math.round((groundY - 0.14) * this.invDy) * this.dy;

    if (!this.hasAnchored) {
      this.originIx = targetIx;
      this.originIz = targetIz;
      this.originMinY = targetMinY;
      this.hasAnchored = true;
      this.updateBoxTransform();
      return;
    }

    const shiftX = targetIx - this.originIx;
    const shiftZ = targetIz - this.originIz;

    if (shiftX !== 0 || shiftZ !== 0) {
      if (this.isAwake()) {
        this.shiftGridHorizontal(shiftX, shiftZ);
      }
      this.originIx = targetIx;
      this.originIz = targetIz;
    }

    if (Math.abs(targetMinY - this.originMinY) > this.dy * 1.5) {
      this.originMinY = targetMinY;
    }

    this.updateBoxTransform();
  }

  private updateBoxTransform(): void {
    const minX = this.originIx * this.dx;
    const minY = this.originMinY;
    const minZ = this.originIz * this.dz;
    this.uBoxMin.value.set(minX, minY, minZ);
    this.uBoxMax.value.set(minX + DOMAIN_W, minY + DOMAIN_H, minZ + DOMAIN_D);
    if (this.volumeMesh) {
      this.volumeMesh.position.set(
        minX + DOMAIN_W * 0.5,
        minY + DOMAIN_H * 0.5,
        minZ + DOMAIN_D * 0.5,
      );
    }
  }

  private shiftGridHorizontal(shiftX: number, shiftZ: number): void {
    const { nx, ny, nz, strideY, strideZ } = this;
    const vx = this.vx;
    const vy = this.vy;
    const vz = this.vz;
    const dens = this.dens;
    const temp = this.temp;
    const colR = this.colR;
    const colG = this.colG;
    const colB = this.colB;

    const vx2 = this.vx2;
    const vy2 = this.vy2;
    const vz2 = this.vz2;
    const dens2 = this.dens2;
    const temp2 = this.temp2;
    const colR2 = this.colR2;
    const colG2 = this.colG2;
    const colB2 = this.colB2;

    vx2.fill(0);
    vy2.fill(0);
    vz2.fill(0);
    dens2.fill(0);
    temp2.fill(0);
    colR2.fill(0);
    colG2.fill(0);
    colB2.fill(0);

    for (let z = 0; z < nz; z++) {
      const srcZ = z + shiftZ;
      if (srcZ < 0 || srcZ >= nz) continue;
      const dstZOff = z * strideZ;
      const srcZOff = srcZ * strideZ;
      for (let y = 0; y < ny; y++) {
        const dstYZ = dstZOff + y * strideY;
        const srcYZ = srcZOff + y * strideY;
        for (let x = 0; x < nx; x++) {
          const srcX = x + shiftX;
          if (srcX < 0 || srcX >= nx) continue;
          const di = dstYZ + x;
          const si = srcYZ + srcX;
          vx2[di] = vx[si];
          vy2[di] = vy[si];
          vz2[di] = vz[si];
          dens2[di] = dens[si];
          temp2[di] = temp[si];
          colR2[di] = colR[si];
          colG2[di] = colG[si];
          colB2[di] = colB[si];
        }
      }
    }

    this.vx = vx2;
    this.vx2 = vx;
    this.vy = vy2;
    this.vy2 = vy;
    this.vz = vz2;
    this.vz2 = vz;
    this.dens = dens2;
    this.dens2 = dens;
    this.temp = temp2;
    this.temp2 = temp;
    this.colR = colR2;
    this.colR2 = colR;
    this.colG = colG2;
    this.colG2 = colG;
    this.colB = colB2;
    this.colB2 = colB;

    // Shift active bounds too
    if (this.activeMaxX >= this.activeMinX) {
      this.activeMinX = clamp(this.activeMinX - shiftX, 1, nx - 2);
      this.activeMaxX = clamp(this.activeMaxX - shiftX, 1, nx - 2);
      this.activeMinZ = clamp(this.activeMinZ - shiftZ, 1, nz - 2);
      this.activeMaxZ = clamp(this.activeMaxZ - shiftZ, 1, nz - 2);
    }
    this.prevMinX = 0;
    this.prevMaxX = nx - 1;
    this.prevMinY = 0;
    this.prevMaxY = ny - 1;
    this.prevMinZ = 0;
    this.prevMaxZ = nz - 1;
  }

  /**
   * Injects real 3D volumetric fluid smoke density, momentum, temperature & color into the 3D Eulerian grid!
   */
  public injectSphere(
    worldX: number,
    worldY: number,
    worldZ: number,
    radiusM: number,
    densityAdd: number,
    velX: number,
    velY: number,
    velZ: number,
    temperature: number,
    r: number,
    g: number,
    b: number,
  ): void {
    if (!this.enabled || densityAdd <= 0.0005) return;

    const minX = this.originIx * this.dx;
    const minY = this.originMinY;
    const minZ = this.originIz * this.dz;

    const gx = (worldX - minX) * this.invDx;
    const gy = (worldY - minY) * this.invDy;
    const gz = (worldZ - minZ) * this.invDz;

    const rx = Math.max(1.2, radiusM * this.invDx);
    const ry = Math.max(1.2, radiusM * this.invDy);
    const rz = Math.max(1.2, radiusM * this.invDz);

    const x0 = Math.max(1, Math.floor(gx - rx));
    const x1 = Math.min(this.nx - 2, Math.ceil(gx + rx));
    const y0 = Math.max(0, Math.floor(gy - ry));
    const y1 = Math.min(this.ny - 2, Math.ceil(gy + ry));
    const z0 = Math.max(1, Math.floor(gz - rz));
    const z1 = Math.min(this.nz - 2, Math.ceil(gz + rz));
    if (x0 > x1 || y0 > y1 || z0 > z1) return;

    const invRx2 = 1 / (rx * rx);
    const invRy2 = 1 / (ry * ry);
    const invRz2 = 1 / (rz * rz);

    const { strideY, strideZ } = this;
    const dens = this.dens;
    const temp = this.temp;
    const vx = this.vx;
    const vy = this.vy;
    const vz = this.vz;
    const colR = this.colR;
    const colG = this.colG;
    const colB = this.colB;

    let injectedAny = false;
    for (let z = z0; z <= z1; z++) {
      const dz2 = (z + 0.5 - gz) * (z + 0.5 - gz) * invRz2;
      const zOff = z * strideZ;
      for (let y = y0; y <= y1; y++) {
        const dy2 = (y + 0.5 - gy) * (y + 0.5 - gy) * invRy2;
        if (dz2 + dy2 >= 1.0) continue;
        const yzOff = zOff + y * strideY;
        for (let x = x0; x <= x1; x++) {
          const dx2 = (x + 0.5 - gx) * (x + 0.5 - gx) * invRx2;
          const d2 = dx2 + dy2 + dz2;
          if (d2 >= 1.0) continue;

          const w = (1.0 - d2) * (1.0 - d2);
          const idx = yzOff + x;
          const addD = densityAdd * w;
          const nextD = Math.min(3.2, dens[idx] + addD);
          const actualAdd = nextD - dens[idx];

          if (actualAdd > 0.0001) {
            dens[idx] = nextD;
            colR[idx] += actualAdd * r;
            colG[idx] += actualAdd * g;
            colB[idx] += actualAdd * b;
          }
          // Smoothly blend velocity & temperature so fast wheelspin creates dramatic 3D jets!
          const vBlend = Math.min(0.68, w * 0.65);
          vx[idx] += (velX - vx[idx]) * vBlend;
          vy[idx] += (velY - vy[idx]) * vBlend;
          vz[idx] += (velZ - vz[idx]) * vBlend;
          temp[idx] += (temperature - temp[idx]) * Math.min(0.6, w * 0.55);

          if (nextD > this.maxActiveDensity) this.maxActiveDensity = nextD;
          injectedAny = true;
        }
      }
    }

    if (injectedAny) {
      this.hasFreshInjection = true;
      if (this.activeMaxX < this.activeMinX) {
        this.activeMinX = x0;
        this.activeMaxX = x1;
        this.activeMinY = y0;
        this.activeMaxY = y1;
        this.activeMinZ = z0;
        this.activeMaxZ = z1;
      } else {
        if (x0 < this.activeMinX) this.activeMinX = x0;
        if (x1 > this.activeMaxX) this.activeMaxX = x1;
        if (y0 < this.activeMinY) this.activeMinY = y0;
        if (y1 > this.activeMaxY) this.activeMaxY = y1;
        if (z0 < this.activeMinZ) this.activeMinZ = z0;
        if (z1 > this.activeMaxZ) this.activeMaxZ = z1;
      }
    }
  }

  /**
   * Advances the 3D Navier-Stokes fluid solver at its quality-tuned fixed tick rate,
   * automatically sleeping at 0.00 ms when empty!
   */
  public step(
    dt: number,
    sunDirection: THREE.Vector3,
    obstacles: readonly FluidObstacleOBB[],
    wheels: readonly FluidWheelVortex[],
  ): void {
    this.elapsedTime += dt;
    this.uTime.value = this.elapsedTime;
    this.uSunDir.value.copy(sunDirection).normalize();

    if (!this.enabled || !this.isAwake()) {
      if (this.volumeMesh) this.volumeMesh.visible = false;
      this.simAccumulator = 0;
      return;
    }

    if (this.volumeMesh) this.volumeMesh.visible = true;

    const fixedDt = 1.0 / this.spec.simHz;
    this.simAccumulator = Math.min(this.simAccumulator + dt, fixedDt * 1.5);
    if (this.simAccumulator < fixedDt && !this.hasFreshInjection) {
      return;
    }

    const stepDt = this.simAccumulator >= fixedDt ? fixedDt : Math.max(dt, 0.012);
    if (this.simAccumulator >= fixedDt) {
      this.simAccumulator -= fixedDt;
    }
    this.hasFreshInjection = false;

    // 1. Rasterize ALL 3D objects & vehicles + trailing wake vortices + tire-sticking wheel vortices
    this.applyObstaclesAndWheelVortices(obstacles, wheels, stepDt);

    // 2. Compute tight active 3D sub-box with 2-voxel margin
    const x0 = Math.max(1, this.activeMinX - 2);
    const x1 = Math.min(this.nx - 2, this.activeMaxX + 2);
    const y0 = Math.max(0, this.activeMinY - 1);
    const y1 = Math.min(this.ny - 2, this.activeMaxY + 2);
    const z0 = Math.max(1, this.activeMinZ - 2);
    const z1 = Math.min(this.nz - 2, this.activeMaxZ + 2);

    if (x0 <= x1 && y0 <= y1 && z0 <= z1) {
      // 3. Buoyancy, subtle cross-breeze & ground boundary
      this.applyForces(x0, x1, y0, y1, z0, z1, stepDt);

      // 4. 3D Vorticity Confinement (curl rolling smoke eddies!)
      this.applyVorticityConfinement(x0, x1, y0, y1, z0, z1, stepDt);

      // 5. Incompressible 3D Pressure Projection (∇·u = 0)
      this.projectIncompressible(x0, x1, y0, y1, z0, z1);

      // 6. Semi-Lagrangian 3D Trilinear Advection of velocity, density, temperature & RGB color
      this.advectAllFields(x0, x1, y0, y1, z0, z1, stepDt);

      // 7. Pack active 3D sub-volume into RGBA8 Data3DTexture for WebGPU raymarching
      this.packVolumeTexture();
    } else {
      this.maxActiveDensity = 0;
      if (this.volumeMesh) this.volumeMesh.visible = false;
    }
  }

  private applyObstaclesAndWheelVortices(
    obstacles: readonly FluidObstacleOBB[],
    wheels: readonly FluidWheelVortex[],
    dt: number,
  ): void {
    this.solid.fill(0);

    const minX = this.originIx * this.dx;
    const minY = this.originMinY;
    const minZ = this.originIz * this.dz;
    const { strideY, strideZ, dx, dy, dz, nx, ny, nz } = this;
    const solid = this.solid;
    const vx = this.vx;
    const vy = this.vy;
    const vz = this.vz;

    // 1. Rasterize every 3D Obstacle OBB (any vehicle, box, pillar, wall, custom GLB) into solid mask
    for (let oi = 0; oi < obstacles.length; oi++) {
      const obs = obstacles[oi];
      const maxExtent =
        Math.hypot(obs.halfX, obs.halfY, obs.halfZ) + (obs.isVehicle ? 2.4 : 0.65);

      const x0 = Math.max(1, Math.floor((obs.centerX - maxExtent - minX) * this.invDx));
      const x1 = Math.min(nx - 2, Math.ceil((obs.centerX + maxExtent - minX) * this.invDx));
      const y0 = Math.max(0, Math.floor((obs.centerY - obs.halfY - 0.5 - minY) * this.invDy));
      const y1 = Math.min(ny - 2, Math.ceil((obs.centerY + obs.halfY + 0.85 - minY) * this.invDy));
      const z0 = Math.max(1, Math.floor((obs.centerZ - maxExtent - minZ) * this.invDz));
      const z1 = Math.min(nz - 2, Math.ceil((obs.centerZ + maxExtent - minZ) * this.invDz));
      if (x0 > x1 || y0 > y1 || z0 > z1) continue;

      const obsSpeed = Math.hypot(obs.velX, obs.velY, obs.velZ);
      const wakeStrength =
        obs.isVehicle && obsSpeed > 2.2 ? clamp((obsSpeed - 2.2) * 0.48, 0, 6.0) * dt : 0;
      const hx = obs.halfX;
      const hy = obs.halfY;
      const hz = obs.halfZ;
      const pad = 0.08;
      const shellPad = 0.48;

      for (let z = z0; z <= z1; z++) {
        const wz = minZ + (z + 0.5) * dz - obs.centerZ;
        const zOff = z * strideZ;
        for (let y = y0; y <= y1; y++) {
          const wy = minY + (y + 0.5) * dy - obs.centerY;
          const yzOff = zOff + y * strideY;
          for (let x = x0; x <= x1; x++) {
            const wx = minX + (x + 0.5) * dx - obs.centerX;
            const lx = wx * obs.rightX + wy * obs.rightY + wz * obs.rightZ;
            const ly = wx * obs.upX + wy * obs.upY + wz * obs.upZ;
            const lz = wx * obs.fwdX + wy * obs.fwdY + wz * obs.fwdZ;

            const idx = yzOff + x;
            const ax = Math.abs(lx);
            const ay = Math.abs(ly);
            const az = Math.abs(lz);

            if (ax < hx + pad && ay < hy + pad && az < hz + pad) {
              solid[idx] = 1;
              vx[idx] = obs.velX * 0.72;
              vy[idx] = obs.velY * 0.45 + (obs.isVehicle ? 0.28 : 0);
              vz[idx] = obs.velZ * 0.72;
            } else if (
              obsSpeed > 0.6 &&
              ax < hx + shellPad &&
              ay < hy + shellPad &&
              az < hz + shellPad
            ) {
              // Boundary-layer air push / deflection around moving 3D objects & fenders
              const blend = 0.24;
              vx[idx] += (obs.velX * 0.55 - vx[idx]) * blend;
              vy[idx] += (obs.velY * 0.35 - vy[idx]) * blend;
              vz[idx] += (obs.velZ * 0.55 - vz[idx]) * blend;
            } else if (
              wakeStrength > 0.001 &&
              lz < -hz + 0.3 &&
              lz > -hz - 2.35 &&
              ly > -hy - 0.1 &&
              ly < hy + 0.95 &&
              ax < hx + 0.85
            ) {
              // Vehicle rear-wing & diffuser counter-rotating trailing wake vortices
              const side = lx >= 0 ? 1 : -1;
              const ox = lx - side * (hx * 0.82);
              const oy = ly - hy * 0.32;
              const r2 = ox * ox + oy * oy + 0.14;
              const swirl = (wakeStrength * 1.65) / r2;
              const localVx = -oy * side * swirl;
              const localVy = ox * side * swirl + wakeStrength * 0.58;
              const localVz = wakeStrength * 0.48;

              vx[idx] += obs.rightX * localVx + obs.upX * localVy + obs.fwdX * localVz;
              vy[idx] += obs.rightY * localVx + obs.upY * localVy + obs.fwdY * localVz;
              vz[idx] += obs.rightZ * localVx + obs.upZ * localVy + obs.fwdZ * localVz;
            }
          }
        }
      }
    }

    // 2. Tire-Sticking Coandă Boundary Layer + Spinning Wheel-Arch Wrap + Fender Wake Vortex
    for (let wi = 0; wi < wheels.length; wi++) {
      const w = wheels[wi];
      const absOmega = Math.abs(w.omegaRadS);
      if (absOmega < 6.0 && w.slipSpeedMs < 1.5) continue;

      const reach = 1.18;
      const x0 = Math.max(1, Math.floor((w.worldX - reach - minX) * this.invDx));
      const x1 = Math.min(nx - 2, Math.ceil((w.worldX + reach - minX) * this.invDx));
      const y0 = Math.max(0, Math.floor((w.worldY - 0.55 - minY) * this.invDy));
      const y1 = Math.min(ny - 2, Math.ceil((w.worldY + 1.18 - minY) * this.invDy));
      const z0 = Math.max(1, Math.floor((w.worldZ - reach - minZ) * this.invDz));
      const z1 = Math.min(nz - 2, Math.ceil((w.worldZ + reach - minZ) * this.invDz));
      if (x0 > x1 || y0 > y1 || z0 > z1) continue;

      const spinSign = w.omegaRadS >= 0 ? 1 : -1;
      const rimSpeed = clamp(absOmega * w.radiusM, 0, 12.5);
      const stickFactor = clamp(0.22 + w.slipSpeedMs * 0.06, 0.22, 0.78);
      const wakeCurl = clamp(0.8 + w.slipSpeedMs * 0.28 + rimSpeed * 0.14, 0.8, 6.2) * dt;

      for (let z = z0; z <= z1; z++) {
        const wz = minZ + (z + 0.5) * dz - w.worldZ;
        const zOff = z * strideZ;
        for (let y = y0; y <= y1; y++) {
          const wy = minY + (y + 0.5) * dy - w.worldY;
          const yzOff = zOff + y * strideY;
          for (let x = x0; x <= x1; x++) {
            const wx = minX + (x + 0.5) * dx - w.worldX;
            const idx = yzOff + x;
            if (solid[idx]) continue;

            // Project into wheel-local coordinates (right = axle, up, fwd)
            const ax = wx * w.rightX + wy * w.rightY + wz * w.rightZ;
            const absAx = Math.abs(ax);
            if (absAx > 0.86) continue;

            const ry = wx * w.upX + wy * w.upY + wz * w.upZ;
            const rz = wx * w.fwdX + wy * w.fwdY + wz * w.fwdZ;
            const rad = Math.hypot(ry, rz);

            if (rad > 0.20 && rad < 1.06 && absAx < 0.74) {
              const invR = 1 / rad;
              const radialY = ry * invR;
              const radialZ = rz * invR;
              // Tangential spin direction (omega × r): pulls smoke UP rear of tire & OVER wheel arch!
              const tanY = -radialZ * spinSign;
              const tanZ = radialY * spinSign;

              const shellFalloff = clamp(1.0 - Math.max(0, rad - 0.34) / 0.72, 0, 1);
              const axialFalloff = clamp(1.0 - absAx / 0.74, 0, 1);
              const wgt = shellFalloff * axialFalloff;

              // Tire-sticking Coandă radial suction keeps smoke clinging around the tire/arch shoulder
              const stickPull = rad > 0.34 && rad < 0.90 ? -stickFactor * wgt * 3.8 * dt : 0;
              const tangSpeed = rimSpeed * 0.58 * wgt;

              const lVx = w.sideSign * wgt * 0.55; // Slight outboard curl from wheel well
              const lVy = tanY * tangSpeed + radialY * stickPull;
              const lVz = tanZ * tangSpeed + radialZ * stickPull;

              // Blend gently with wheel translation velocity so drifting smoke follows the tire
              const followBlend = wgt * 0.22;
              const tgtVx = w.velX * 0.65 + w.rightX * lVx + w.upX * lVy + w.fwdX * lVz;
              const tgtVy = w.velY * 0.45 + w.rightY * lVx + w.upY * lVy + w.fwdY * lVz;
              const tgtVz = w.velZ * 0.65 + w.rightZ * lVx + w.upZ * lVy + w.fwdZ * lVz;

              vx[idx] += (tgtVx - vx[idx]) * followBlend;
              vy[idx] += (tgtVy - vy[idx]) * followBlend;
              vz[idx] += (tgtVz - vz[idx]) * followBlend;
            }

            // Fender-lip helical trailing wake vortex rolling out behind rear quarter panel!
            if (rz < -0.15 && rz > -1.15 && rad < 1.12) {
              const coreAx = w.sideSign * 0.24;
              const coreY = 0.08;
              const ox = ax - coreAx;
              const oy = ry - coreY;
              const r2 = ox * ox + oy * oy + 0.12;
              const swirl = (wakeCurl * 1.15) / r2;
              const sVx = -oy * w.sideSign * swirl;
              const sVy = ox * w.sideSign * swirl;

              vx[idx] += w.rightX * sVx + w.upX * sVy;
              vy[idx] += w.rightY * sVx + w.upY * sVy;
              vz[idx] += w.rightZ * sVx + w.upZ * sVy;
            }
          }
        }
      }
    }
  }

  private applyForces(
    x0: number,
    x1: number,
    y0: number,
    y1: number,
    z0: number,
    z1: number,
    dt: number,
  ): void {
    const { strideY, strideZ } = this;
    const vx = this.vx;
    const vy = this.vy;
    const vz = this.vz;
    const dens = this.dens;
    const temp = this.temp;
    const solid = this.solid;

    const windX = 0.28 * dt;
    const windZ = 0.16 * dt;
    const buoyScale = 2.35 * dt;

    for (let z = z0; z <= z1; z++) {
      const zOff = z * strideZ;
      for (let y = y0; y <= y1; y++) {
        const yzOff = zOff + y * strideY;
        const isGround = y === 0;
        for (let x = x0; x <= x1; x++) {
          const i = yzOff + x;
          if (solid[i]) continue;
          const d = dens[i];
          if (d < 0.001) continue;

          // Thermal buoyancy (hot tire/exhaust smoke rises; heavy mud mist settles!) + gentle wind
          vy[i] += temp[i] * buoyScale - d * 0.08 * dt;
          vx[i] += windX;
          vz[i] += windZ;

          if (isGround && vy[i] < 0) {
            vy[i] = 0;
          }
        }
      }
    }
  }

  private applyVorticityConfinement(
    x0: number,
    x1: number,
    y0: number,
    y1: number,
    z0: number,
    z1: number,
    dt: number,
  ): void {
    const { strideY, strideZ } = this;
    const vx = this.vx;
    const vy = this.vy;
    const vz = this.vz;
    const curlX = this.curlX;
    const curlY = this.curlY;
    const curlZ = this.curlZ;
    const curlMag = this.curlMag;
    const solid = this.solid;

    const hInvX = 0.5 * this.invDx;
    const hInvY = 0.5 * this.invDy;
    const hInvZ = 0.5 * this.invDz;

    const cy0 = Math.max(1, y0);
    // 1. Compute 3D curl ω = ∇ × u
    for (let z = z0; z <= z1; z++) {
      const zOff = z * strideZ;
      for (let y = cy0; y <= y1; y++) {
        const yzOff = zOff + y * strideY;
        for (let x = x0; x <= x1; x++) {
          const i = yzOff + x;
          if (solid[i]) {
            curlMag[i] = 0;
            continue;
          }
          const dw_dy = (vz[i + strideY] - vz[i - strideY]) * hInvY;
          const dv_dz = (vy[i + strideZ] - vy[i - strideZ]) * hInvZ;
          const du_dz = (vx[i + strideZ] - vx[i - strideZ]) * hInvZ;
          const dw_dx = (vz[i + 1] - vz[i - 1]) * hInvX;
          const dv_dx = (vy[i + 1] - vy[i - 1]) * hInvX;
          const du_dy = (vx[i + strideY] - vx[i - strideY]) * hInvY;

          const cx = dw_dy - dv_dz;
          const cy = du_dz - dw_dx;
          const cz = dv_dx - du_dy;
          curlX[i] = cx;
          curlY[i] = cy;
          curlZ[i] = cz;
          curlMag[i] = Math.sqrt(cx * cx + cy * cy + cz * cz);
        }
      }
    }

    // 2. Inject confinement force f = ε · (N × ω) to maintain rich rolling 3D smoke curls
    const eps = 2.65 * Math.min(this.dx, this.dy) * dt;
    const bx0 = Math.max(2, x0);
    const bx1 = Math.min(this.nx - 3, x1);
    const by0 = Math.max(2, cy0);
    const by1 = Math.min(this.ny - 3, y1);
    const bz0 = Math.max(2, z0);
    const bz1 = Math.min(this.nz - 3, z1);

    for (let z = bz0; z <= bz1; z++) {
      const zOff = z * strideZ;
      for (let y = by0; y <= by1; y++) {
        const yzOff = zOff + y * strideY;
        for (let x = bx0; x <= bx1; x++) {
          const i = yzOff + x;
          if (solid[i] || curlMag[i] < 0.02) continue;

          const gx = (curlMag[i + 1] - curlMag[i - 1]) * hInvX;
          const gy = (curlMag[i + strideY] - curlMag[i - strideY]) * hInvY;
          const gz = (curlMag[i + strideZ] - curlMag[i - strideZ]) * hInvZ;
          const gLen = Math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-4;
          const nxV = gx / gLen;
          const nyV = gy / gLen;
          const nzV = gz / gLen;

          const cx = curlX[i];
          const cy = curlY[i];
          const cz = curlZ[i];

          vx[i] += (nyV * cz - nzV * cy) * eps;
          vy[i] += (nzV * cx - nxV * cz) * eps;
          vz[i] += (nxV * cy - nyV * cx) * eps;
        }
      }
    }
  }

  private projectIncompressible(
    x0: number,
    x1: number,
    y0: number,
    y1: number,
    z0: number,
    z1: number,
  ): void {
    const { strideY, strideZ } = this;
    const vx = this.vx;
    const vy = this.vy;
    const vz = this.vz;
    const div = this.div;
    const pres = this.pres;
    const solid = this.solid;

    const hInvX = 0.5 * this.invDx;
    const hInvY = 0.5 * this.invDy;
    const hInvZ = 0.5 * this.invDz;

    const py0 = Math.max(1, y0);
    // 1. Divergence & warm-start pressure decay
    for (let z = z0; z <= z1; z++) {
      const zOff = z * strideZ;
      for (let y = py0; y <= y1; y++) {
        const yzOff = zOff + y * strideY;
        for (let x = x0; x <= x1; x++) {
          const i = yzOff + x;
          if (solid[i]) {
            div[i] = 0;
            pres[i] = 0;
            continue;
          }
          div[i] = -(
            (vx[i + 1] - vx[i - 1]) * hInvX +
            (vy[i + strideY] - vy[i - strideY]) * hInvY +
            (vz[i + strideZ] - vz[i - strideZ]) * hInvZ
          );
          pres[i] *= 0.55; // Warm-start from previous tick for faster convergence!
        }
      }
    }

    // 2. Gauss-Seidel Poisson solve (∇²p = div)
    const invCoeff = 1 / (2 * (this.invDx * this.invDx + this.invDy * this.invDy + this.invDz * this.invDz));
    const wx2 = this.invDx * this.invDx;
    const wy2 = this.invDy * this.invDy;
    const wz2 = this.invDz * this.invDz;
    const iters = this.spec.pressureIters;

    for (let iter = 0; iter < iters; iter++) {
      for (let z = z0; z <= z1; z++) {
        const zOff = z * strideZ;
        for (let y = py0; y <= y1; y++) {
          const yzOff = zOff + y * strideY;
          for (let x = x0; x <= x1; x++) {
            const i = yzOff + x;
            if (solid[i]) continue;
            pres[i] =
              (div[i] +
                (pres[i - 1] + pres[i + 1]) * wx2 +
                (pres[i - strideY] + pres[i + strideY]) * wy2 +
                (pres[i - strideZ] + pres[i + strideZ]) * wz2) *
              invCoeff;
          }
        }
      }
    }

    // 3. Subtract pressure gradient -> divergence-free 3D flow!
    for (let z = z0; z <= z1; z++) {
      const zOff = z * strideZ;
      for (let y = py0; y <= y1; y++) {
        const yzOff = zOff + y * strideY;
        for (let x = x0; x <= x1; x++) {
          const i = yzOff + x;
          if (solid[i]) continue;
          vx[i] -= (pres[i + 1] - pres[i - 1]) * hInvX;
          vy[i] -= (pres[i + strideY] - pres[i - strideY]) * hInvY;
          vz[i] -= (pres[i + strideZ] - pres[i - strideZ]) * hInvZ;
        }
      }
    }
  }

  private advectAllFields(
    x0: number,
    x1: number,
    y0: number,
    y1: number,
    z0: number,
    z1: number,
    dt: number,
  ): void {
    const { nx, ny, nz, strideY, strideZ, invDx, invDy, invDz } = this;
    const vx = this.vx;
    const vy = this.vy;
    const vz = this.vz;
    const dens = this.dens;
    const temp = this.temp;
    const colR = this.colR;
    const colG = this.colG;
    const colB = this.colB;
    const solid = this.solid;

    const vx2 = this.vx2;
    const vy2 = this.vy2;
    const vz2 = this.vz2;
    const dens2 = this.dens2;
    const temp2 = this.temp2;
    const colR2 = this.colR2;
    const colG2 = this.colG2;
    const colB2 = this.colB2;

    // Clear only the previous + current active window in scratch buffers
    const clrX0 = Math.max(0, Math.min(x0, this.prevMinX) - 1);
    const clrX1 = Math.min(nx - 1, Math.max(x1, this.prevMaxX) + 1);
    const clrY0 = Math.max(0, Math.min(y0, this.prevMinY) - 1);
    const clrY1 = Math.min(ny - 1, Math.max(y1, this.prevMaxY) + 1);
    const clrZ0 = Math.max(0, Math.min(z0, this.prevMinZ) - 1);
    const clrZ1 = Math.min(nz - 1, Math.max(z1, this.prevMaxZ) + 1);

    for (let z = clrZ0; z <= clrZ1; z++) {
      const zOff = z * strideZ;
      for (let y = clrY0; y <= clrY1; y++) {
        const yzOff = zOff + y * strideY;
        for (let x = clrX0; x <= clrX1; x++) {
          const i = yzOff + x;
          vx2[i] = 0;
          vy2[i] = 0;
          vz2[i] = 0;
          dens2[i] = 0;
          temp2[i] = 0;
          colR2[i] = 0;
          colG2[i] = 0;
          colB2[i] = 0;
        }
      }
    }

    const dtInvDx = dt * invDx;
    const dtInvDy = dt * invDy;
    const dtInvDz = dt * invDz;
    const maxGx = nx - 1.001;
    const maxGy = ny - 1.001;
    const maxGz = nz - 1.001;

    const velDamp = Math.exp(-0.30 * dt);
    const densDamp = Math.exp(-0.20 * dt);
    const tempDamp = Math.exp(-0.48 * dt);

    let nextMinX = nx;
    let nextMaxX = -1;
    let nextMinY = ny;
    let nextMaxY = -1;
    let nextMinZ = nz;
    let nextMaxZ = -1;
    let maxD = 0;

    for (let z = z0; z <= z1; z++) {
      const zOff = z * strideZ;
      for (let y = y0; y <= y1; y++) {
        const yzOff = zOff + y * strideY;
        for (let x = x0; x <= x1; x++) {
          const i = yzOff + x;
          if (solid[i]) {
            vx2[i] = vx[i];
            vy2[i] = vy[i];
            vz2[i] = vz[i];
            continue;
          }

          let sx = x - vx[i] * dtInvDx;
          let sy = y - vy[i] * dtInvDy;
          let sz = z - vz[i] * dtInvDz;

          if (sx < 0.001) sx = 0.001;
          else if (sx > maxGx) sx = maxGx;
          if (sy < 0.001) sy = 0.001;
          else if (sy > maxGy) sy = maxGy;
          if (sz < 0.001) sz = 0.001;
          else if (sz > maxGz) sz = maxGz;

          const ix0 = sx | 0;
          const iy0 = sy | 0;
          const iz0 = sz | 0;
          const tx = sx - ix0;
          const ty = sy - iy0;
          const tz = sz - iz0;
          const otx = 1 - tx;
          const oty = 1 - ty;
          const otz = 1 - tz;

          const base = iz0 * strideZ + iy0 * strideY + ix0;
          const i000 = base;
          const i100 = base + 1;
          const i010 = base + strideY;
          const i110 = i010 + 1;
          const i001 = base + strideZ;
          const i101 = i001 + 1;
          const i011 = i001 + strideY;
          const i111 = i011 + 1;

          const w000 = otx * oty * otz;
          const w100 = tx * oty * otz;
          const w010 = otx * ty * otz;
          const w110 = tx * ty * otz;
          const w001 = otx * oty * tz;
          const w101 = tx * oty * tz;
          const w011 = otx * ty * tz;
          const w111 = tx * ty * tz;

          const dAdv =
            (dens[i000] * w000 +
              dens[i100] * w100 +
              dens[i010] * w010 +
              dens[i110] * w110 +
              dens[i001] * w001 +
              dens[i101] * w101 +
              dens[i011] * w011 +
              dens[i111] * w111) *
            densDamp;

          // Cleanly threshold micro-traces so smoke settles to 0 and enters 0.00ms sleep!
          if (dAdv > 0.0022) {
            dens2[i] = dAdv;
            colR2[i] =
              (colR[i000] * w000 +
                colR[i100] * w100 +
                colR[i010] * w010 +
                colR[i110] * w110 +
                colR[i001] * w001 +
                colR[i101] * w101 +
                colR[i011] * w011 +
                colR[i111] * w111) *
              densDamp;
            colG2[i] =
              (colG[i000] * w000 +
                colG[i100] * w100 +
                colG[i010] * w010 +
                colG[i110] * w110 +
                colG[i001] * w001 +
                colG[i101] * w101 +
                colG[i011] * w011 +
                colG[i111] * w111) *
              densDamp;
            colB2[i] =
              (colB[i000] * w000 +
                colB[i100] * w100 +
                colB[i010] * w010 +
                colB[i110] * w110 +
                colB[i001] * w001 +
                colB[i101] * w101 +
                colB[i011] * w011 +
                colB[i111] * w111) *
              densDamp;

            if (dAdv > maxD) maxD = dAdv;
            if (x < nextMinX) nextMinX = x;
            if (x > nextMaxX) nextMaxX = x;
            if (y < nextMinY) nextMinY = y;
            if (y > nextMaxY) nextMaxY = y;
            if (z < nextMinZ) nextMinZ = z;
            if (z > nextMaxZ) nextMaxZ = z;
          }

          vx2[i] = clamp(
            (vx[i000] * w000 +
              vx[i100] * w100 +
              vx[i010] * w010 +
              vx[i110] * w110 +
              vx[i001] * w001 +
              vx[i101] * w101 +
              vx[i011] * w011 +
              vx[i111] * w111) *
            velDamp,
            -22,
            22,
          );
          vy2[i] = clamp(
            (vy[i000] * w000 +
              vy[i100] * w100 +
              vy[i010] * w010 +
              vy[i110] * w110 +
              vy[i001] * w001 +
              vy[i101] * w101 +
              vy[i011] * w011 +
              vy[i111] * w111) *
            velDamp,
            -22,
            22,
          );
          vz2[i] = clamp(
            (vz[i000] * w000 +
              vz[i100] * w100 +
              vz[i010] * w010 +
              vz[i110] * w110 +
              vz[i001] * w001 +
              vz[i101] * w101 +
              vz[i011] * w011 +
              vz[i111] * w111) *
            velDamp,
            -22,
            22,
          );
          temp2[i] =
            (temp[i000] * w000 +
              temp[i100] * w100 +
              temp[i010] * w010 +
              temp[i110] * w110 +
              temp[i001] * w001 +
              temp[i101] * w101 +
              temp[i011] * w011 +
              temp[i111] * w111) *
            tempDamp;
        }
      }
    }

    // Swap double buffers
    this.vx = vx2;
    this.vx2 = vx;
    this.vy = vy2;
    this.vy2 = vy;
    this.vz = vz2;
    this.vz2 = vz;
    this.dens = dens2;
    this.dens2 = dens;
    this.temp = temp2;
    this.temp2 = temp;
    this.colR = colR2;
    this.colR2 = colR;
    this.colG = colG2;
    this.colG2 = colG;
    this.colB = colB2;
    this.colB2 = colB;

    this.prevMinX = x0;
    this.prevMaxX = x1;
    this.prevMinY = y0;
    this.prevMaxY = y1;
    this.prevMinZ = z0;
    this.prevMaxZ = z1;

    this.activeMinX = nextMinX;
    this.activeMaxX = nextMaxX;
    this.activeMinY = nextMinY;
    this.activeMaxY = nextMaxY;
    this.activeMinZ = nextMinZ;
    this.activeMaxZ = nextMaxZ;
    this.maxActiveDensity = maxD;
  }

  private packVolumeTexture(): void {
    const { nx, ny, nz, strideY, strideZ } = this;
    const dens = this.dens;
    const colR = this.colR;
    const colG = this.colG;
    const colB = this.colB;
    const out = this.texBytes;

    // Pack union of previous & current active bounds so faded cells cleanly zero out in GPU memory
    const x0 = Math.max(0, Math.min(this.prevMinX, this.activeMinX) - 1);
    const x1 = Math.min(nx - 1, Math.max(this.prevMaxX, this.activeMaxX) + 1);
    const y0 = Math.max(0, Math.min(this.prevMinY, this.activeMinY) - 1);
    const y1 = Math.min(ny - 1, Math.max(this.prevMaxY, this.activeMaxY) + 1);
    const z0 = Math.max(0, Math.min(this.prevMinZ, this.activeMinZ) - 1);
    const z1 = Math.min(nz - 1, Math.max(this.prevMaxZ, this.activeMaxZ) + 1);

    const invMaxD = 1.0 / 2.85;
    for (let z = z0; z <= z1; z++) {
      const zOff = z * strideZ;
      for (let y = y0; y <= y1; y++) {
        const yzOff = zOff + y * strideY;
        for (let x = x0; x <= x1; x++) {
          const i = yzOff + x;
          const o = i * 4;
          const d = dens[i];
          if (d <= 0.0022) {
            out[o + 3] = 0;
            continue;
          }
          const invD = 1.0 / d;
          const r = clamp(colR[i] * invD, 0, 1);
          const g = clamp(colG[i] * invD, 0, 1);
          const b = clamp(colB[i] * invD, 0, 1);
          const dNorm = Math.min(1.0, d * invMaxD);
          // Square-root encode density into 8-bit alpha for silky-smooth wispy gradients
          out[o] = (r * 255) | 0;
          out[o + 1] = (g * 255) | 0;
          out[o + 2] = (b * 255) | 0;
          out[o + 3] = Math.min(255, (Math.sqrt(dNorm) * 255) | 0);
        }
      }
    }

    this.volumeTex.needsUpdate = true;
  }

  private disposeGpu(): void {
    if (this.volumeMesh) {
      this.group.remove(this.volumeMesh);
      this.volumeMesh = null;
    }
    this.boxGeo?.dispose();
    this.boxGeo = null;
    this.volumeMat?.dispose();
    this.volumeMat = null;
    this.volumeTex?.dispose();
  }

  public dispose(): void {
    this.disposeGpu();
  }
}
