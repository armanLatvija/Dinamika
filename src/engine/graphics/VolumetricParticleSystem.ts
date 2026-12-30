import * as THREE from 'three/webgpu';
import {
  Discard,
  Fn,
  If,
  abs,
  atan,
  attribute,
  cameraWorldMatrix,
  clamp as tslClamp,
  cos,
  dot,
  float,
  max,
  mrt,
  normalize,
  positionLocal,
  select,
  sin,
  smoothstep,
  sqrt,
  transformDirection,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { clamp, smoothstep as mathSmoothstep } from '../physics/PhysicsMath';
import type { SmokeQuality } from '../core/types';
import type { SurfaceType } from '../physics/PhysicsTypes';
import type { VehicleNode } from '../nodes/VehicleNode';
import {
  FluidObstacleOBB,
  FluidSmokeVolume3D,
  FluidWheelVortex,
} from './FluidSmokeVolume3D';
import { VolumetricSmokeGPU, type VehicleWakeParams } from './VolumetricSmokeGPU';

export type ParticleQualityPreset = SmokeQuality;

export interface VolumetricParticleSettings {
  particlesEnabled: boolean;
  volumetricSmokeEnabled: boolean; // default false -> Assetto Corsa-style GPU particles; true -> 3D fluid raymarching
  particleQuality: ParticleQualityPreset;
  particleAmount: number; // 0..2.5 emission rate multiplier
  particleDensity: number; // 0.2..2.5 optical & shadow density multiplier
  particleCastShadows: boolean;
}

const DEFAULT_PARTICLE_SETTINGS: VolumetricParticleSettings = {
  particlesEnabled: true,
  volumetricSmokeEnabled: false,
  particleQuality: 'medium',
  particleAmount: 1.0,
  particleDensity: 1.0,
  particleCastShadows: true,
};

interface KickupQualitySpec {
  maxKickupSprites: number;
  smokeEmissionScale: number;
  kickupEmissionScale: number;
}

// 4-tier graphics presets (Low -> Ultra) tuned for 60+ FPS WebGPU
const QUALITY_SPECS: Record<ParticleQualityPreset, KickupQualitySpec> = {
  low: { maxKickupSprites: 180, smokeEmissionScale: 0.72, kickupEmissionScale: 0.65 },
  medium: { maxKickupSprites: 320, smokeEmissionScale: 1.0, kickupEmissionScale: 1.0 },
  high: { maxKickupSprites: 520, smokeEmissionScale: 1.25, kickupEmissionScale: 1.35 },
  ultra: { maxKickupSprites: 760, smokeEmissionScale: 1.5, kickupEmissionScale: 1.7 },
};

// Surface sprite shape IDs for 2D kickup particles ONLY:
// 0 = gravel angular stone chips, 1 = sand grain clusters, 2 = mud wet splatters, 3 = grass blades/turf, 4 = asphalt rubber/sparks
interface SurfaceFXStyle {
  smokeColor: [number, number, number];
  smokeColorAlt: [number, number, number];
  smokeDensityGain: number;
  smokeRadiusM: number;
  smokeTemp: number; // >0 rises (hot tire burnout/dust), <0 heavy wet settling mist
  kickupColor: [number, number, number];
  kickupColorAlt: [number, number, number];
  kickupShapeId: number;
  kickupSizeM: number;
  kickupStretch: number;
  kickupBounce: number;
}

const SURFACE_FX_STYLES: Record<SurfaceType, SurfaceFXStyle> = {
  asphalt: {
    // Assetto Corsa-style billowing cool blue-grey -> dense creamy white tire smoke
    smokeColor: [0.80, 0.84, 0.90],
    smokeColorAlt: [0.98, 0.99, 1.0],
    smokeDensityGain: 1.48,
    smokeRadiusM: 0.44,
    smokeTemp: 1.05,
    kickupColor: [0.09, 0.09, 0.1],
    kickupColorAlt: [0.16, 0.16, 0.18],
    kickupShapeId: 4,
    kickupSizeM: 0.018,
    kickupStretch: 1.3,
    kickupBounce: 0.38,
  },
  curb: {
    smokeColor: [0.82, 0.81, 0.80],
    smokeColorAlt: [0.94, 0.94, 0.95],
    smokeDensityGain: 0.85,
    smokeRadiusM: 0.30,
    smokeTemp: 0.85,
    kickupColor: [0.46, 0.43, 0.4],
    kickupColorAlt: [0.62, 0.58, 0.54],
    kickupShapeId: 0,
    kickupSizeM: 0.022,
    kickupStretch: 1.2,
    kickupBounce: 0.34,
  },
  gravel: {
    smokeColor: [0.74, 0.65, 0.52],
    smokeColorAlt: [0.6, 0.52, 0.41],
    smokeDensityGain: 1.15,
    smokeRadiusM: 0.42,
    smokeTemp: 0.45,
    kickupColor: [0.42, 0.38, 0.33],
    kickupColorAlt: [0.28, 0.25, 0.22],
    kickupShapeId: 0,
    kickupSizeM: 0.032,
    kickupStretch: 1.45,
    kickupBounce: 0.44,
  },
  sand: {
    smokeColor: [0.87, 0.73, 0.48],
    smokeColorAlt: [0.74, 0.59, 0.38],
    smokeDensityGain: 1.18,
    smokeRadiusM: 0.46,
    smokeTemp: 0.35,
    kickupColor: [0.76, 0.61, 0.38],
    kickupColorAlt: [0.62, 0.48, 0.28],
    kickupShapeId: 1,
    kickupSizeM: 0.034,
    kickupStretch: 2.15,
    kickupBounce: 0.16,
  },
  mud: {
    smokeColor: [0.38, 0.30, 0.23],
    smokeColorAlt: [0.54, 0.48, 0.40],
    smokeDensityGain: 1.0,
    smokeRadiusM: 0.38,
    smokeTemp: -0.30, // Heavy wet mist hangs lower and settles
    kickupColor: [0.18, 0.12, 0.08],
    kickupColorAlt: [0.28, 0.2, 0.13],
    kickupShapeId: 2,
    kickupSizeM: 0.044,
    kickupStretch: 2.95,
    kickupBounce: 0.06,
  },
  grass: {
    smokeColor: [0.58, 0.54, 0.39],
    smokeColorAlt: [0.45, 0.48, 0.31],
    smokeDensityGain: 0.82,
    smokeRadiusM: 0.36,
    smokeTemp: 0.38,
    kickupColor: [0.24, 0.4, 0.15],
    kickupColorAlt: [0.34, 0.28, 0.16],
    kickupShapeId: 3,
    kickupSizeM: 0.042,
    kickupStretch: 2.35,
    kickupBounce: 0.18,
  },
};

/**
 * Unified WebGPU Volumetric Smoke & 2D Off-Road Kickup Particle System.
 *
 * - **WebGPU Compute Volumetric Smoke (`VolumetricSmokeGPU`)**:
 *   Physics-driven per-wheel emission (longitudinal + lateral slip velocity, tire surface
 *   temperature, vertical load, tangential contact-patch ejection, rear bodywork/diffuser wake),
 *   simulated on the GPU via WGSL compute shaders with 3D curl-noise turbulence, aerodynamic drag,
 *   thermal buoyancy, depth-buffer soft-particle fading, Henyey-Greenstein volumetric lighting,
 *   and 3-tier camera-distance LOD (<20m / 20-70m / >70m).
 * - **2D Off-Road Kickup Sprites (Gravel, Grass, Mud, Sand + Exhaust Backfire Sparks)**:
 *   Camera-facing instanced 2D billboard quads with velocity elongation and procedural shapes.
 * - **Strict Zero-Idle Gate**: When stationary, emits zero smoke and zero kickup particles,
 *   allowing the GPU compute & render passes to sleep at 0.00 ms.
 */
export class VolumetricParticleSystem {
  public readonly group = new THREE.Group();
  private settings: VolumetricParticleSettings = { ...DEFAULT_PARTICLE_SETTINGS };
  private currentQuality: ParticleQualityPreset = 'medium';

  // Pool 1A: True 3D Eulerian Navier-Stokes Volumetric Fluid Smoke (continuous near-car 3D volume)
  private readonly fluidVolume: FluidSmokeVolume3D;

  // Pool 1B: WebGPU Compute Volumetric Trailing Smoke with 3-Tier Camera-Distance LOD
  private readonly smokeGPU: VolumetricSmokeGPU;

  // Pool 2: 2D Camera-Facing Instanced Kickup Sprites (off-road debris + exhaust sparks)
  private maxSprites = 320;
  private sActive!: Uint8Array;
  private sAge!: Float32Array;
  private sLife!: Float32Array;
  private sPos!: Float32Array; // 3 * N
  private sVel!: Float32Array; // 3 * N
  private sSize!: Float32Array;
  private sStretch!: Float32Array;
  private sBounce!: Float32Array;
  private sGroundY!: Float32Array;
  private sColor!: Float32Array; // 3 * N
  private sEmissive!: Float32Array;
  private sShapeId!: Float32Array;
  private sAngle!: Float32Array;
  private sSpin!: Float32Array;
  private sSeed!: Float32Array;
  private sCursor = 0;

  private spriteGeo: THREE.InstancedBufferGeometry | null = null;
  private spriteMat: THREE.MeshBasicNodeMaterial | null = null;
  private spriteMesh: THREE.Mesh | null = null;
  private spritePosSizeAttr!: THREE.InstancedBufferAttribute;
  private spriteVelStretchAttr!: THREE.InstancedBufferAttribute;
  private spriteColEmissiveAttr!: THREE.InstancedBufferAttribute;
  private spriteShapeSeedAttr!: THREE.InstancedBufferAttribute;

  private readonly uSunDir = uniform(new THREE.Vector3(0.4, 0.7, 0.4).normalize());

  // Fractional emission accumulators per wheel (smoke + kickup + exhaust)
  private readonly wheelSmokeAcc = new Float32Array(16); // up to 4 vehicles * 4 wheels
  private readonly wheelKickupAcc = new Float32Array(4);
  private exhaustAcc = 0;
  private prevBackfireTimer = 0;

  // Scratch vectors & wake descriptor (zero GC in render loop)
  private readonly sCarVel = new THREE.Vector3();
  private readonly sCarPos = new THREE.Vector3();
  private readonly sCarFwd = new THREE.Vector3();
  private readonly sCarRight = new THREE.Vector3();
  private readonly sCarUp = new THREE.Vector3();
  private readonly sWakeParams: VehicleWakeParams = {
    active: false,
    posX: 0,
    posY: 0,
    posZ: 0,
    fwdX: 0,
    fwdY: 0,
    fwdZ: 1,
    rightX: 1,
    rightY: 0,
    rightZ: 0,
    upX: 0,
    upY: 1,
    upZ: 0,
    velX: 0,
    velY: 0,
    velZ: 0,
    speedMs: 0,
  };

  constructor(initial?: Partial<VolumetricParticleSettings>) {
    this.group.name = '__VolumetricFXGroup__';
    if (initial) {
      this.settings = { ...DEFAULT_PARTICLE_SETTINGS, ...initial };
    }
    this.currentQuality = this.settings.particleQuality;
    this.fluidVolume = new FluidSmokeVolume3D(this.currentQuality);
    this.group.add(this.fluidVolume.group);
    this.smokeGPU = new VolumetricSmokeGPU(this.currentQuality);
    this.group.add(this.smokeGPU.group);
    this.rebuildKickupSprites(this.currentQuality);
    this.applySettings(this.settings);
  }

  public applySettings(next: Partial<VolumetricParticleSettings>): void {
    const prevQuality = this.settings.particleQuality;
    this.settings = { ...this.settings, ...next };

    if (this.settings.particleQuality !== prevQuality) {
      this.currentQuality = this.settings.particleQuality;
      this.rebuildKickupSprites(this.currentQuality);
    }

    const useVolumetric = this.settings.particlesEnabled && this.settings.volumetricSmokeEnabled;
    if (!useVolumetric) {
      this.fluidVolume.clear();
    }
    this.fluidVolume.setSettings(
      useVolumetric,
      this.settings.particleQuality,
      this.settings.particleDensity,
      this.settings.particleCastShadows,
    );
    this.smokeGPU.setSettings(
      this.settings.particlesEnabled,
      this.settings.particleQuality,
      this.settings.particleDensity,
      this.settings.particleCastShadows,
    );

    if (this.spriteMesh) {
      this.spriteMesh.castShadow = this.settings.particleCastShadows;
    }
    this.group.visible = this.settings.particlesEnabled;
  }

  public getSettings(): VolumetricParticleSettings {
    return { ...this.settings };
  }

  public clear(): void {
    this.fluidVolume.clear();
    this.smokeGPU.clear();
    if (this.sActive) this.sActive.fill(0);
    if (this.spriteGeo) this.spriteGeo.instanceCount = 0;
    if (this.spriteMesh) this.spriteMesh.visible = false;
    this.wheelSmokeAcc.fill(0);
    this.wheelKickupAcc.fill(0);
    this.exhaustAcc = 0;
  }

  private rebuildKickupSprites(quality: ParticleQualityPreset): void {
    this.disposeSprites();
    const spec = QUALITY_SPECS[quality] ?? QUALITY_SPECS.medium;
    this.maxSprites = spec.maxKickupSprites;
    const n = this.maxSprites;

    this.sActive = new Uint8Array(n);
    this.sAge = new Float32Array(n);
    this.sLife = new Float32Array(n);
    this.sPos = new Float32Array(n * 3);
    this.sVel = new Float32Array(n * 3);
    this.sSize = new Float32Array(n);
    this.sStretch = new Float32Array(n);
    this.sBounce = new Float32Array(n);
    this.sGroundY = new Float32Array(n);
    this.sColor = new Float32Array(n * 3);
    this.sEmissive = new Float32Array(n);
    this.sShapeId = new Float32Array(n);
    this.sAngle = new Float32Array(n);
    this.sSpin = new Float32Array(n);
    this.sSeed = new Float32Array(n);
    this.sCursor = 0;

    // 2D camera-facing quad (2 triangles per kickup particle)
    const baseQuad = new THREE.PlaneGeometry(1, 1);
    const geo = new THREE.InstancedBufferGeometry();
    geo.index = baseQuad.index;
    geo.attributes.position = baseQuad.attributes.position;
    geo.attributes.uv = baseQuad.attributes.uv;
    geo.instanceCount = 0;

    this.spritePosSizeAttr = new THREE.InstancedBufferAttribute(new Float32Array(n * 4), 4);
    this.spritePosSizeAttr.setUsage(THREE.DynamicDrawUsage);
    this.spriteVelStretchAttr = new THREE.InstancedBufferAttribute(new Float32Array(n * 4), 4);
    this.spriteVelStretchAttr.setUsage(THREE.DynamicDrawUsage);
    this.spriteColEmissiveAttr = new THREE.InstancedBufferAttribute(new Float32Array(n * 4), 4);
    this.spriteColEmissiveAttr.setUsage(THREE.DynamicDrawUsage);
    this.spriteShapeSeedAttr = new THREE.InstancedBufferAttribute(new Float32Array(n * 4), 4);
    this.spriteShapeSeedAttr.setUsage(THREE.DynamicDrawUsage);

    geo.setAttribute('aPosSize', this.spritePosSizeAttr);
    geo.setAttribute('aVelStretch', this.spriteVelStretchAttr);
    geo.setAttribute('aColEmissive', this.spriteColEmissiveAttr);
    geo.setAttribute('aShapeSeed', this.spriteShapeSeedAttr);

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = `Kickup2DSpritesMat_${quality}`;
    mat.transparent = true;
    mat.depthWrite = false;
    mat.depthTest = true;
    mat.side = THREE.DoubleSide;

    const aPosSize = vec4(attribute('aPosSize', 'vec4'));
    const aVelStretch = vec4(attribute('aVelStretch', 'vec4'));
    const aColEmissive = vec4(attribute('aColEmissive', 'vec4'));
    const aShapeSeed = vec4(attribute('aShapeSeed', 'vec4'));

    // Vertex Shader: Camera-facing 2D billboard with screen-space velocity elongation
    mat.positionNode = Fn(() => {
      const center = aPosSize.xyz;
      const baseSize = aPosSize.w;
      const vel = aVelStretch.xyz;
      const stretchMult = aVelStretch.w;
      const rotAngle = aShapeSeed.y;

      const camRight = normalize(transformDirection(vec3(1.0, 0.0, 0.0), cameraWorldMatrix));
      const camUp = normalize(transformDirection(vec3(0.0, 1.0, 0.0), cameraWorldMatrix));

      // Project particle velocity onto the camera billboard plane
      const vr = dot(vel, camRight);
      const vu = dot(vel, camUp);
      const vPlaneLen = sqrt(vr.mul(vr).add(vu.mul(vu)));

      const useVelAlign = vPlaneLen.greaterThan(float(0.65)).and(stretchMult.greaterThan(float(1.15)));
      const invLen = float(1.0).div(max(vPlaneLen, float(1e-4)));

      const cosA = cos(rotAngle);
      const sinA = sin(rotAngle);

      // Local Y axis = velocity direction (when moving fast) or spin angle
      const upDirR = select(useVelAlign, vr.mul(invLen), sinA.negate());
      const upDirU = select(useVelAlign, vu.mul(invLen), cosA);
      // Local X axis = perpendicular in billboard plane
      const rightDirR = upDirU;
      const rightDirU = upDirR.negate();

      const stretchFactor = select(
        useVelAlign,
        tslClamp(float(1.0).add(vPlaneLen.mul(0.11).mul(stretchMult)), float(1.0), float(3.8)),
        float(1.0),
      );
      const widthScale = baseSize.div(sqrt(stretchFactor));
      const heightScale = baseSize.mul(stretchFactor);

      const lx = positionLocal.x.mul(widthScale);
      const ly = positionLocal.y.mul(heightScale);

      const worldAxisX = camRight.mul(rightDirR).add(camUp.mul(rightDirU));
      const worldAxisY = camRight.mul(upDirR).add(camUp.mul(upDirU));

      return center.add(worldAxisX.mul(lx)).add(worldAxisY.mul(ly));
    })();

    // Shared procedural 2D kickup sprite mask (0=gravel chip, 1=sand cluster, 2=mud splatter, 3=grass blade, 4=rubber/spark)
    const evalKickupAlpha = Fn(() => {
      const p = uv().sub(vec2(0.5, 0.5)).mul(2.0); // [-1, 1]^2
      const r = sqrt(dot(p, p));
      const ang = atan(p.y, p.x);
      const shapeId = aShapeSeed.x;
      const fade = aShapeSeed.z;
      const seed = aShapeSeed.w.mul(19.7);

      // 0: Gravel — jagged angular crushed rock chip
      const gravelEdge = float(0.76)
        .add(sin(ang.mul(5.0).add(seed)).mul(0.14))
        .add(cos(ang.mul(3.0).sub(seed.mul(1.3))).mul(0.1));
      const maskGravel = float(1.0).sub(smoothstep(gravelEdge.sub(0.14), gravelEdge, r));

      // 1: Sand — multi-grain fine sand cluster + spray halo
      const d1 = p.sub(vec2(0.28, 0.18)).length();
      const d2 = p.sub(vec2(-0.3, -0.14)).length();
      const d3 = p.sub(vec2(0.05, -0.34)).length();
      const grainMin = min3(d1, d2, d3);
      const maskSand = max(
        float(1.0).sub(smoothstep(float(0.16), float(0.42), grainMin)),
        float(1.0).sub(smoothstep(float(0.35), float(0.88), r)).mul(0.55),
      );

      // 2: Mud — wet elongated irregular splatter droplet
      const mudR = sqrt(p.x.mul(p.x).mul(1.65).add(p.y.mul(p.y).mul(0.85)));
      const mudWobble = sin(ang.mul(4.0).add(seed)).mul(0.13);
      const maskMud = float(1.0).sub(smoothstep(float(0.62).add(mudWobble), float(0.88).add(mudWobble), mudR));

      // 3: Grass — slender curved blade / turf ribbon
      const curveX = p.x.sub(p.y.mul(p.y).mul(0.28));
      const bladeW = float(0.26).mul(tslClamp(float(1.0).sub(abs(p.y).mul(0.75)), float(0.05), float(1.0)));
      const maskGrass = float(1.0)
        .sub(smoothstep(bladeW.sub(0.08), bladeW.add(0.06), abs(curveX)))
        .mul(float(1.0).sub(smoothstep(float(0.78), float(0.98), abs(p.y))));

      // 4: Asphalt rubber speck / glowing spark
      const maskSpark = float(1.0).sub(smoothstep(float(0.28), float(0.88), r));

      const m01 = select(shapeId.lessThan(float(0.5)), maskGravel, maskSand);
      const m23 = select(shapeId.lessThan(float(2.5)), maskMud, maskGrass);
      const m0123 = select(shapeId.lessThan(float(1.5)), m01, m23);
      const shapeMask = select(shapeId.lessThan(float(3.5)), m0123, maskSpark);

      return tslClamp(shapeMask.mul(fade), float(0.0), float(1.0));
    });

    // Fragment Color + Sun/Sky Lighting for crisp 2D kickup sprites
    mat.outputNode = Fn(() => {
      const alpha = evalKickupAlpha();
      If(alpha.lessThan(float(0.06)), () => {
        Discard();
      });

      const p = uv().sub(vec2(0.5, 0.5)).mul(2.0);
      const nz = sqrt(max(float(0.08), float(1.0).sub(tslClamp(dot(p, p), float(0.0), float(0.92)))));
      const fakeN = normalize(vec3(p.x.mul(0.65), p.y.mul(0.65).add(0.35), nz));
      const sunNdotL = tslClamp(dot(fakeN, this.uSunDir), float(0.0), float(1.0));

      const lit = vec3(0.42, 0.46, 0.52).add(vec3(1.18, 1.08, 0.94).mul(sunNdotL));
      const baseCol = aColEmissive.xyz.mul(lit);
      const sparkGlow = vec3(1.6, 0.72, 0.14).mul(aColEmissive.w);

      return vec4(baseCol.add(sparkGlow), alpha);
    })();

    mat.maskShadowNode = Fn(() => {
      const alpha = evalKickupAlpha();
      return alpha.greaterThan(float(0.35));
    })();

    mat.mrtNode = mrt({ velocity: vec4(0.0, 0.0, 0.0, 0.0) });

    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = '__Kickup2DSprites__';
    mesh.frustumCulled = false;
    mesh.castShadow = this.settings.particleCastShadows;
    mesh.receiveShadow = false;
    mesh.renderOrder = 7;
    mesh.visible = false;

    this.spriteGeo = geo;
    this.spriteMat = mat;
    this.spriteMesh = mesh;
    this.group.add(mesh);
  }

  private spawnKickupSprite(
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    sizeM: number,
    stretch: number,
    bounce: number,
    lifeSec: number,
    groundY: number,
    r: number,
    g: number,
    b: number,
    emissive: number,
    shapeId: number,
  ): void {
    const i = this.sCursor;
    this.sCursor = (this.sCursor + 1) % this.maxSprites;
    const i3 = i * 3;
    this.sActive[i] = 1;
    this.sAge[i] = 0;
    this.sLife[i] = lifeSec * (0.72 + Math.random() * 0.56);
    this.sPos[i3] = x;
    this.sPos[i3 + 1] = y;
    this.sPos[i3 + 2] = z;
    this.sVel[i3] = vx;
    this.sVel[i3 + 1] = vy;
    this.sVel[i3 + 2] = vz;
    this.sSize[i] = sizeM * (0.68 + Math.random() * 0.72);
    this.sStretch[i] = stretch;
    this.sBounce[i] = bounce;
    this.sGroundY[i] = groundY;
    this.sColor[i3] = r;
    this.sColor[i3 + 1] = g;
    this.sColor[i3 + 2] = b;
    this.sEmissive[i] = emissive;
    this.sShapeId[i] = shapeId;
    this.sAngle[i] = Math.random() * Math.PI * 2;
    this.sSpin[i] = (Math.random() - 0.5) * 14.0;
    this.sSeed[i] = Math.random();
  }

  public update(
    dt: number,
    vehicles: readonly VehicleNode[],
    obstacles: readonly FluidObstacleOBB[],
    wheels: readonly FluidWheelVortex[],
    sunDirection: THREE.Vector3,
    isPlaying: boolean,
    renderer: THREE.WebGPURenderer | null = null,
  ): void {
    if (!this.settings.particlesEnabled) return;
    const safeDt = clamp(dt, 0, 0.05);
    this.uSunDir.value.copy(sunDirection).normalize();

    const spec = QUALITY_SPECS[this.currentQuality] ?? QUALITY_SPECS.medium;
    const amountMult = clamp(this.settings.particleAmount, 0, 2.5);

    // Anchor 3D fluid domain & update primary vehicle aerodynamic wake field
    if (isPlaying && vehicles.length > 0 && vehicles[0].isLoaded) {
      const primary = vehicles[0];
      const pTelem = primary.telemetry;
      primary.getVelocityWorld(this.sCarVel);
      this.sCarPos.copy(primary.object3D.position);
      this.sCarFwd.set(0, 0, 1).applyQuaternion(primary.object3D.quaternion).normalize();
      this.sCarRight.set(1, 0, 0).applyQuaternion(primary.object3D.quaternion).normalize();
      this.sCarUp.set(0, 1, 0).applyQuaternion(primary.object3D.quaternion).normalize();

      if (this.settings.volumetricSmokeEnabled) {
        let minWheelY = this.sCarPos.y - 0.45;
        for (let wi = 0; wi < pTelem.wheels.length; wi++) {
          const wy = pTelem.wheels[wi].worldPos[1];
          if (pTelem.wheels[wi].inContact && wy < minWheelY) minWheelY = wy;
        }
        this.fluidVolume.syncDomainCenter(this.sCarPos.x, minWheelY, this.sCarPos.z);
      }

      const w = this.sWakeParams;
      w.active = true;
      w.posX = this.sCarPos.x;
      w.posY = this.sCarPos.y;
      w.posZ = this.sCarPos.z;
      w.fwdX = this.sCarFwd.x;
      w.fwdY = this.sCarFwd.y;
      w.fwdZ = this.sCarFwd.z;
      w.rightX = this.sCarRight.x;
      w.rightY = this.sCarRight.y;
      w.rightZ = this.sCarRight.z;
      w.upX = this.sCarUp.x;
      w.upY = this.sCarUp.y;
      w.upZ = this.sCarUp.z;
      w.velX = this.sCarVel.x;
      w.velY = this.sCarVel.y;
      w.velZ = this.sCarVel.z;
      w.speedMs = primary.telemetry.speedMs;
      this.smokeGPU.updateVehicleWake(w);
    } else {
      this.sWakeParams.active = false;
      this.smokeGPU.updateVehicleWake(null);
    }

    // --- 1. Physics-Driven Per-Wheel Emission (Slip Velocity, Surface Temp, Vertical Load, Wake Blend) ---
    if (isPlaying && vehicles.length > 0 && amountMult > 0.01) {
      for (let vi = 0; vi < vehicles.length; vi++) {
        const vehicle = vehicles[vi];
        if (!vehicle.isLoaded) continue;
        const telem = vehicle.telemetry;
        vehicle.getVelocityWorld(this.sCarVel);
        this.sCarPos.copy(vehicle.object3D.position);
        this.sCarFwd.set(0, 0, 1).applyQuaternion(vehicle.object3D.quaternion).normalize();
        this.sCarRight.set(1, 0, 0).applyQuaternion(vehicle.object3D.quaternion).normalize();
        this.sCarUp.set(0, 1, 0).applyQuaternion(vehicle.object3D.quaternion).normalize();
        const carSpeed = telem.speedMs;

        for (let wIdx = 0; wIdx < telem.wheels.length; wIdx++) {
          const w = telem.wheels[wIdx];
          const accIdx = Math.min(this.wheelSmokeAcc.length - 1, vi * 4 + wIdx);

          if (!w.inContact || w.fz < 150) {
            this.wheelSmokeAcc[accIdx] = 0;
            if (vi === 0) this.wheelKickupAcc[wIdx] = 0;
            continue;
          }

          // Real per-wheel longitudinal + lateral slip velocity from physics telemetry
          const longSlipMs = Math.abs(w.slipLongMs);
          const latSlipMs = Math.abs(w.slipLatMs);
          const combinedSlipMs = Math.hypot(longSlipMs, latSlipMs);
          const wheelRimSpeed = Math.abs(w.omegaRadS) * w.loadedRadiusM;
          const wheelMotion = Math.max(carSpeed, wheelRimSpeed, combinedSlipMs);

          // Strict zero-idle gate: parked car emits ZERO smoke and ZERO kickup
          if (wheelMotion < 0.55 && telem.landingImpactG < 0.35) {
            this.wheelSmokeAcc[accIdx] = 0;
            if (vi === 0) this.wheelKickupAcc[wIdx] = 0;
            continue;
          }

          const surf = w.surface;
          const style = SURFACE_FX_STYLES[surf];
          const motionRamp = clamp((wheelMotion - 0.45) / 3.2, 0, 1);

          // Vertical load weighting: unloaded wheel emits nothing; heavily loaded sliding wheel billows
          const loadGate = mathSmoothstep(180, 2600, w.fz);
          const loadBoost = 0.72 + 0.58 * clamp(w.fz / 4800, 0, 1.35);
          const loadFactor = loadGate * loadBoost;

          // Tire surface temperature weighting (3-zone IMO average + hot shoulder peak)
          const avgSurfTempC = (w.tempIMO[0] + w.tempIMO[1] + w.tempIMO[2]) / 3;
          const peakSurfTempC = Math.max(w.tempIMO[0], w.tempIMO[1], w.tempIMO[2]);
          const effectiveTempC = avgSurfTempC * 0.65 + peakSurfTempC * 0.35;

          const coldToWarm = mathSmoothstep(35, 95, effectiveTempC);
          const warmToHot = mathSmoothstep(95, 175, effectiveTempC);
          // Minimal wispy smoke when cold (~0.14), dense billowing plumes when hot (~1.50)
          const tempFactor = 0.14 + coldToWarm * 0.58 + warmToHot * 0.78;
          const heatTint = clamp((effectiveTempC - 55) / 115, 0, 1);

          let smokeRateHz = 0; // particles/sec per wheel (trailing GPU compute plumes)
          let fluidIntensity = 0; // 3D Eulerian fluid smoke injection intensity
          let baseOpacity = 0;
          let baseRadius = style.smokeRadiusM;
          let kickupRate = 0;

          if (surf === 'asphalt' || surf === 'curb') {
            // Assetto Corsa-style responsive slip-driven smoke (burnouts, lockups & high-angle drifts)
            const slipEnergy = Math.max(0, combinedSlipMs - 0.85) + Math.max(0, latSlipMs - 1.0) * 0.45;
            const slipNorm = clamp(slipEnergy / 4.2, 0, 2.6);
            const curbScale = surf === 'curb' ? 0.72 : 1.0;

            if (slipNorm > 0.01) {
              const thermalDrive = slipNorm * tempFactor * loadFactor * curbScale;
              fluidIntensity = clamp(thermalDrive * 1.45, 0, 2.8);
              smokeRateHz = clamp(thermalDrive * 48.0, 0, 72.0);
              baseOpacity = clamp(
                (0.28 + 0.42 * clamp(thermalDrive, 0, 1.4)) * style.smokeDensityGain,
                0.16,
                0.82,
              );
              baseRadius = style.smokeRadiusM * (0.9 + 0.52 * clamp(thermalDrive, 0, 1.25));
            }
            if (surf === 'curb') {
              const act = Math.max(0, carSpeed - 4.2) * 0.32 + Math.max(0, combinedSlipMs - 1.1) * 1.9;
              kickupRate = clamp(act * 2.2, 0, 20);
            }
          } else if (surf === 'gravel') {
            const act = Math.max(0, wheelMotion - 1.0) * 0.85 + combinedSlipMs * 2.1 + w.rutDepthM * 12 * motionRamp;
            const drive = clamp(act * 0.14 * motionRamp * loadGate, 0, 2.1);
            fluidIntensity = drive;
            smokeRateHz = clamp(drive * 22.0, 0, 42.0);
            baseOpacity = clamp(0.2 + drive * 0.24, 0.12, 0.56);
            baseRadius = style.smokeRadiusM * (0.85 + drive * 0.25);
            kickupRate = clamp(act * 4.2 * motionRamp, 0, 58);
          } else if (surf === 'sand') {
            const act = Math.max(0, wheelMotion - 0.85) * 0.95 + combinedSlipMs * 2.3 + w.rutDepthM * 14 * motionRamp;
            const drive = clamp(act * 0.15 * motionRamp * loadGate, 0, 2.2);
            fluidIntensity = drive;
            smokeRateHz = clamp(drive * 24.0, 0, 44.0);
            baseOpacity = clamp(0.22 + drive * 0.25, 0.12, 0.58);
            baseRadius = style.smokeRadiusM * (0.88 + drive * 0.26);
            kickupRate = clamp(act * 4.0 * motionRamp, 0, 54);
          } else if (surf === 'mud') {
            const act =
              (Math.max(0, wheelMotion - 0.7) * 0.82 + combinedSlipMs * 2.4 + w.rutDepthM * 15 + w.wetness * 2.0) *
              motionRamp;
            const drive = clamp(act * 0.12 * loadGate, 0, 1.8);
            fluidIntensity = drive;
            smokeRateHz = clamp(drive * 18.0, 0, 34.0);
            baseOpacity = clamp(0.2 + drive * 0.22, 0.1, 0.5);
            baseRadius = style.smokeRadiusM * (0.85 + drive * 0.22);
            kickupRate = clamp(act * 4.8, 0, 66);
          } else if (surf === 'grass') {
            const act = Math.max(0, wheelMotion - 1.6) * 0.55 + combinedSlipMs * 1.7;
            const drive = clamp(act * 0.09 * motionRamp * loadGate, 0, 1.3);
            fluidIntensity = drive;
            smokeRateHz = clamp(drive * 15.0, 0, 28.0);
            baseOpacity = clamp(0.16 + drive * 0.2, 0.08, 0.44);
            baseRadius = style.smokeRadiusM * (0.82 + drive * 0.2);
            kickupRate = clamp(act * 3.2 * motionRamp, 0, 42);
          }

          if (telem.landingImpactG > 0.35 && surf !== 'asphalt') {
            fluidIntensity += telem.landingImpactG * 0.9;
            smokeRateHz += telem.landingImpactG * 28.0;
            baseOpacity = Math.max(baseOpacity, 0.34);
            kickupRate += telem.landingImpactG * 26;
          }

          const wx = w.worldPos[0];
          const wy = w.worldPos[1];
          const wz = w.worldPos[2];
          const sideSign = wIdx % 2 === 0 ? 1 : -1;

          // Tangential ejection direction behind the contact patch driven by wheel angular velocity
          // Forward spin (omega > 0) flings tangentially backward (-carFwd); reverse spin flings forward (+carFwd)
          // Under locked brakes (|omega| < 1), smoke trails behind the sliding contact patch (-carFwd)
          const spinSign = Math.abs(w.omegaRadS) > 1.0 ? (w.omegaRadS >= 0 ? -1 : 1) : -1;
          const kickSpeed = clamp(wheelRimSpeed * 0.38 + combinedSlipMs * 0.46, 1.4, 15.5);

          // A0. Optional 3D Volumetric Fluid Smoke (only when Volumetric toggle is enabled)
          if (this.settings.volumetricSmokeEnabled && fluidIntensity > 0.02) {
            const colorMix =
              surf === 'asphalt' || surf === 'curb'
                ? clamp(heatTint * 0.82 + Math.random() * 0.18, 0, 1)
                : Math.random();
            const wetMix = surf === 'mud' ? w.wetness * 0.42 : 0;
            const fcr =
              (style.smokeColor[0] + (style.smokeColorAlt[0] - style.smokeColor[0]) * colorMix) * (1 - wetMix) +
              0.58 * wetMix;
            const fcg =
              (style.smokeColor[1] + (style.smokeColorAlt[1] - style.smokeColor[1]) * colorMix) * (1 - wetMix) +
              0.54 * wetMix;
            const fcb =
              (style.smokeColor[2] + (style.smokeColorAlt[2] - style.smokeColor[2]) * colorMix) * (1 - wetMix) +
              0.48 * wetMix;

            const jetVx =
              this.sCarVel.x * 0.28 +
              this.sCarFwd.x * spinSign * kickSpeed * 0.46 +
              this.sCarRight.x * (sideSign * (0.95 + combinedSlipMs * 0.15) - clamp(w.slipLatMs * 0.18, -2.5, 2.5));
            const jetVy = 0.85 + clamp(kickSpeed * 0.16, 0, 2.0);
            const jetVz =
              this.sCarVel.z * 0.28 +
              this.sCarFwd.z * spinSign * kickSpeed * 0.46 +
              this.sCarRight.z * (sideSign * (0.95 + combinedSlipMs * 0.15) - clamp(w.slipLatMs * 0.18, -2.5, 2.5));

            const densityAdd =
              fluidIntensity * style.smokeDensityGain * amountMult * spec.smokeEmissionScale * safeDt * 14.5;
            const fluidRad = (surf === 'asphalt' ? 0.64 : 0.66) * (0.88 + Math.min(0.45, combinedSlipMs * 0.04));

            this.fluidVolume.injectSphere(
              wx + this.sCarFwd.x * spinSign * 0.24,
              wy + 0.22,
              wz + this.sCarFwd.z * spinSign * 0.24,
              fluidRad,
              densityAdd,
              jetVx,
              jetVy,
              jetVz,
              surf === 'asphalt' ? style.smokeTemp * (0.55 + heatTint * 0.85) : style.smokeTemp,
              fcr,
              fcg,
              fcb,
            );

            // Secondary wheel-arch wrap injection during strong burnouts/drifts so 3D smoke clings over the fender
            if (surf === 'asphalt' && combinedSlipMs > 1.8) {
              this.fluidVolume.injectSphere(
                wx + this.sCarFwd.x * spinSign * 0.36 + this.sCarRight.x * sideSign * 0.14,
                wy + 0.54,
                wz + this.sCarFwd.z * spinSign * 0.36 + this.sCarRight.z * sideSign * 0.14,
                0.5,
                densityAdd * 0.52,
                this.sCarVel.x * 0.45 + this.sCarFwd.x * spinSign * 1.4 + this.sCarRight.x * sideSign * 1.3,
                1.45,
                this.sCarVel.z * 0.45 + this.sCarFwd.z * spinSign * 1.4 + this.sCarRight.z * sideSign * 1.3,
                style.smokeTemp * (0.5 + heatTint * 0.7),
                fcr,
                fcg,
                fcb,
              );
            }
          }

          // A1. Emit WebGPU Compute Volumetric Trailing Smoke Particles (long-range wake & LOD plumes)
          if (smokeRateHz > 0.25) {
            this.wheelSmokeAcc[accIdx] += smokeRateHz * amountMult * spec.smokeEmissionScale * safeDt;
            // Cap per-wheel burst per frame to keep ring buffer balanced across all 4 wheels
            let spawnedThisWheel = 0;
            while (this.wheelSmokeAcc[accIdx] >= 1.0 && spawnedThisWheel < 6) {
              this.wheelSmokeAcc[accIdx] -= 1.0;
              spawnedThisWheel++;

              // Color: on asphalt/curb, blend cool blue-grey -> dense creamy white based on tire heat
              const colorMix =
                surf === 'asphalt' || surf === 'curb'
                  ? clamp(heatTint * 0.82 + Math.random() * 0.18, 0, 1)
                  : Math.random();
              const wetMix = surf === 'mud' ? w.wetness * 0.4 : 0;
              const cr =
                (style.smokeColor[0] + (style.smokeColorAlt[0] - style.smokeColor[0]) * colorMix) * (1 - wetMix) +
                0.56 * wetMix;
              const cg =
                (style.smokeColor[1] + (style.smokeColorAlt[1] - style.smokeColor[1]) * colorMix) * (1 - wetMix) +
                0.53 * wetMix;
              const cb =
                (style.smokeColor[2] + (style.smokeColorAlt[2] - style.smokeColor[2]) * colorMix) * (1 - wetMix) +
                0.48 * wetMix;

              // Tangential ejection offset right behind the contact patch
              const backOffset = w.loadedRadiusM * (0.58 + Math.random() * 0.38) * spinSign;
              const sideJitter = (Math.random() - 0.5) * 0.24 + sideSign * 0.06;
              const px = wx + this.sCarFwd.x * backOffset + this.sCarRight.x * sideJitter;
              const py = wy + 0.09 + Math.random() * 0.16;
              const pz = wz + this.sCarFwd.z * backOffset + this.sCarRight.z * sideJitter;

              // Tangential contact-patch velocity blended into car velocity & wake (low vertical launch so wake wraps it!)
              const tangSpeed = kickSpeed * (0.34 + Math.random() * 0.24);
              const latEject =
                clamp(-w.slipLatMs * 0.22, -3.5, 3.5) +
                sideSign * (0.42 + Math.random() * 0.55);
              const wakeCarry = clamp(0.28 + carSpeed * 0.012, 0.28, 0.55);

              const vx =
                this.sCarVel.x * wakeCarry +
                this.sCarFwd.x * spinSign * tangSpeed +
                this.sCarRight.x * latEject;
              const vy = 0.24 + Math.random() * 0.48 + clamp(tangSpeed * 0.05, 0, 0.65);
              const vz =
                this.sCarVel.z * wakeCarry +
                this.sCarFwd.z * spinSign * tangSpeed +
                this.sCarRight.z * latEject;

              // Hotter tires produce warmer, longer-lived billowing plumes
              const lifeSec =
                (surf === 'asphalt' ? 2.2 + heatTint * 1.45 : 1.7 + Math.random() * 0.9) *
                (0.82 + Math.random() * 0.38);
              const particleTemp =
                surf === 'asphalt'
                  ? style.smokeTemp * (0.45 + heatTint * 0.95)
                  : style.smokeTemp;

              this.smokeGPU.queueSpawn({
                x: px,
                y: py,
                z: pz,
                radius: baseRadius * (0.82 + Math.random() * 0.38),
                vx,
                vy,
                vz,
                life: lifeSec,
                temp: particleTemp,
                opacity: baseOpacity * (0.85 + Math.random() * 0.3),
                r: cr,
                g: cg,
                b: cb,
                heatTint: surf === 'asphalt' ? heatTint : 0.15,
                groundY: wy,
                spinRate: (Math.random() - 0.5) * 3.2 + sideSign * (0.6 + carSpeed * 0.04),
              });
            }
          }

          // B. Spawn ONLY off-road 2D debris/kickup sprites (never on asphalt)
          if (kickupRate > 0 && vi === 0) {
            this.wheelKickupAcc[wIdx] += kickupRate * amountMult * spec.kickupEmissionScale * safeDt;
            while (this.wheelKickupAcc[wIdx] >= 1.0) {
              this.wheelKickupAcc[wIdx] -= 1.0;
              const dSpeed = kickSpeed * (0.52 + Math.random() * 0.72);
              const spreadR = (Math.random() - 0.5) * 2.4 + sideSign * (0.55 + Math.random() * 1.15);
              const dvx = this.sCarVel.x * 0.26 + this.sCarFwd.x * spinSign * dSpeed + this.sCarRight.x * spreadR;
              const dvy = 1.65 + Math.random() * 3.1 + clamp(dSpeed * 0.24, 0, 2.8);
              const dvz = this.sCarVel.z * 0.26 + this.sCarFwd.z * spinSign * dSpeed + this.sCarRight.z * spreadR;

              const cMix = Math.random();
              const shade = 0.8 + Math.random() * 0.4;
              const kr = (style.kickupColor[0] + (style.kickupColorAlt[0] - style.kickupColor[0]) * cMix) * shade;
              const kg = (style.kickupColor[1] + (style.kickupColorAlt[1] - style.kickupColor[1]) * cMix) * shade;
              const kb = (style.kickupColor[2] + (style.kickupColorAlt[2] - style.kickupColor[2]) * cMix) * shade;

              this.spawnKickupSprite(
                wx + this.sCarFwd.x * spinSign * 0.14 + (Math.random() - 0.5) * 0.22,
                wy + 0.05 + Math.random() * 0.11,
                wz + this.sCarFwd.z * spinSign * 0.14 + (Math.random() - 0.5) * 0.22,
                dvx,
                dvy,
                dvz,
                style.kickupSizeM,
                style.kickupStretch,
                style.kickupBounce,
                0.42 + Math.random() * 0.45,
                wy + 0.012,
                kr,
                kg,
                kb,
                0,
                style.kickupShapeId,
              );
            }
          }
        }

        // C. Twin Exhaust Plume & Overrun Backfire Pop Sparks (ZERO idle emission when parked)
        const rpmNorm = clamp((telem.rpm - 1400) / 6800, 0, 1);
        const exhaustActive = telem.throttle > 0.22 || telem.backfireIntensity > 0.05 || carSpeed > 5.0;
        if (vi === 0 && exhaustActive) {
          const isPop = telem.backfireIntensity > 0.05;
          const exhaustRate =
            (telem.throttle * 7.5 * rpmNorm + (isPop ? 24.0 : 0)) * amountMult * spec.smokeEmissionScale;
          this.exhaustAcc += exhaustRate * safeDt;
          while (this.exhaustAcc >= 1.0) {
            this.exhaustAcc -= 1.0;
            const side = Math.random() < 0.5 ? -1 : 1;
            const ex = this.sCarPos.x - this.sCarFwd.x * 2.24 + this.sCarRight.x * (side * 0.34);
            const ey = this.sCarPos.y + 0.31;
            const ez = this.sCarPos.z - this.sCarFwd.z * 2.24 + this.sCarRight.z * (side * 0.34);
            const jetSpeed = 3.8 + rpmNorm * 5.2 + (isPop ? 3.5 : 0);

            this.smokeGPU.queueSpawn({
              x: ex,
              y: ey,
              z: ez,
              radius: isPop ? 0.24 : 0.17,
              vx: this.sCarVel.x * 0.35 - this.sCarFwd.x * jetSpeed,
              vy: 0.28 + Math.random() * 0.35,
              vz: this.sCarVel.z * 0.35 - this.sCarFwd.z * jetSpeed,
              life: isPop ? 0.95 : 0.72,
              temp: isPop ? 1.8 : 0.95,
              opacity: isPop ? 0.38 : 0.16,
              r: isPop ? 0.72 : 0.52,
              g: isPop ? 0.52 : 0.54,
              b: isPop ? 0.34 : 0.59,
              heatTint: isPop ? 0.7 : 0.15,
              groundY: this.sCarPos.y - 0.35,
            });
          }
        }

        // Crisp glowing 2D sparks on exhaust overrun backfire pops (primary vehicle)
        if (vi === 0) {
          if (telem.backfireIntensity > 0.25 && this.prevBackfireTimer <= 0.25) {
            for (let k = 0; k < Math.round(7 * amountMult); k++) {
              const side = k % 2 === 0 ? -1 : 1;
              const ex = this.sCarPos.x - this.sCarFwd.x * 2.25 + this.sCarRight.x * (side * 0.34);
              const ey = this.sCarPos.y + 0.31;
              const ez = this.sCarPos.z - this.sCarFwd.z * 2.25 + this.sCarRight.z * (side * 0.34);
              const sp = 6.5 + Math.random() * 6.5;
              this.spawnKickupSprite(
                ex,
                ey,
                ez,
                this.sCarVel.x * 0.3 - this.sCarFwd.x * sp + (Math.random() - 0.5) * 1.4,
                0.35 + Math.random() * 1.1,
                this.sCarVel.z * 0.3 - this.sCarFwd.z * sp + (Math.random() - 0.5) * 1.4,
                0.016,
                3.2,
                0.5,
                0.16 + Math.random() * 0.14,
                this.sCarPos.y - 0.35,
                1.0,
                0.68,
                0.24,
                2.6,
                4,
              );
            }
          }
          this.prevBackfireTimer = telem.backfireIntensity;
        }
      }
    }

    // --- 2A. Optional 3D Volumetric Fluid Smoke (0.00 ms when toggle is OFF) ---
    if (this.settings.volumetricSmokeEnabled) {
      this.fluidVolume.step(safeDt, sunDirection, obstacles, wheels);
    }

    // --- 2B. Dispatch Assetto Corsa-style GPU Compute Smoke Particles (sleeps at 0.00 ms when empty) ---
    this.smokeGPU.step(safeDt, sunDirection, renderer);

    // --- 3. Simulate & Pack 2D Camera-Facing Kickup Sprites (sleeps at 0 instances when idle) ---
    if (this.spriteGeo && this.spriteMesh) {
      const posSizeArr = this.spritePosSizeAttr.array as Float32Array;
      const velStretchArr = this.spriteVelStretchAttr.array as Float32Array;
      const colEmissiveArr = this.spriteColEmissiveAttr.array as Float32Array;
      const shapeSeedArr = this.spriteShapeSeedAttr.array as Float32Array;

      let activeSprites = 0;
      const n = this.maxSprites;
      for (let i = 0; i < n; i++) {
        if (!this.sActive[i]) continue;
        const age = this.sAge[i] + safeDt;
        const life = this.sLife[i];
        if (age >= life) {
          this.sActive[i] = 0;
          continue;
        }
        this.sAge[i] = age;

        const i3 = i * 3;
        let vx = this.sVel[i3];
        let vy = this.sVel[i3 + 1] - 9.81 * safeDt;
        let vz = this.sVel[i3 + 2];
        const dragF = Math.exp(-0.62 * safeDt);
        vx *= dragF;
        vz *= dragF;

        let px = this.sPos[i3] + vx * safeDt;
        let py = this.sPos[i3 + 1] + vy * safeDt;
        let pz = this.sPos[i3 + 2] + vz * safeDt;

        const gy = this.sGroundY[i];
        if (py < gy) {
          py = gy;
          if (vy < -0.5) {
            vy = -vy * this.sBounce[i];
            vx *= 0.62;
            vz *= 0.62;
          } else {
            vy = 0;
            vx *= 0.72;
            vz *= 0.72;
          }
        }

        this.sPos[i3] = px;
        this.sPos[i3 + 1] = py;
        this.sPos[i3 + 2] = pz;
        this.sVel[i3] = vx;
        this.sVel[i3 + 1] = vy;
        this.sVel[i3 + 2] = vz;
        this.sAngle[i] += this.sSpin[i] * safeDt;

        const t = age / life;
        const fade = t < 0.08 ? t / 0.08 : t > 0.72 ? (1 - t) / 0.28 : 1.0;

        const o4 = activeSprites * 4;
        posSizeArr[o4] = px;
        posSizeArr[o4 + 1] = py;
        posSizeArr[o4 + 2] = pz;
        posSizeArr[o4 + 3] = this.sSize[i];

        velStretchArr[o4] = vx;
        velStretchArr[o4 + 1] = vy;
        velStretchArr[o4 + 2] = vz;
        velStretchArr[o4 + 3] = this.sStretch[i];

        colEmissiveArr[o4] = this.sColor[i3];
        colEmissiveArr[o4 + 1] = this.sColor[i3 + 1];
        colEmissiveArr[o4 + 2] = this.sColor[i3 + 2];
        colEmissiveArr[o4 + 3] = this.sEmissive[i] * (1 - t);

        shapeSeedArr[o4] = this.sShapeId[i];
        shapeSeedArr[o4 + 1] = this.sAngle[i];
        shapeSeedArr[o4 + 2] = clamp(fade, 0, 1);
        shapeSeedArr[o4 + 3] = this.sSeed[i];

        activeSprites++;
      }

      this.spriteGeo.instanceCount = activeSprites;
      this.spriteMesh.visible = activeSprites > 0;
      if (activeSprites > 0) {
        this.spritePosSizeAttr.needsUpdate = true;
        this.spriteVelStretchAttr.needsUpdate = true;
        this.spriteColEmissiveAttr.needsUpdate = true;
        this.spriteShapeSeedAttr.needsUpdate = true;
      }
    }
  }

  private disposeSprites(): void {
    if (this.spriteMesh) {
      this.group.remove(this.spriteMesh);
      this.spriteMesh = null;
    }
    this.spriteGeo?.dispose();
    this.spriteGeo = null;
    this.spriteMat?.dispose();
    this.spriteMat = null;
  }

  public dispose(): void {
    this.fluidVolume.dispose();
    this.smokeGPU.dispose();
    this.disposeSprites();
  }
}

function min3(
  a: ReturnType<typeof float>,
  b: ReturnType<typeof float>,
  c: ReturnType<typeof float>,
) {
  return select(a.lessThan(b), select(a.lessThan(c), a, c), select(b.lessThan(c), b, c));
}
