import * as THREE from 'three/webgpu';
import {
  Fn,
  clamp,
  color,
  float,
  floor,
  fract,
  mix,
  normalWorld,
  positionWorld,
  sin,
  smoothstep,
  uniform,
  vec2,
  vec3,
} from 'three/tsl';
import { SceneNode } from '../core/SceneNode';
import {
  DEFAULT_TERRAIN_PARAMS,
  NodeType,
  SerializedNode,
  TerrainParams,
} from '../core/types';
import { PIT_PADDOCK_BOUNDS, PROTOTYPE_TRACK_SPLINE } from '../track/TrackSpline';

function hash2D(x: number, z: number): number {
  const s = Math.sin(x * 127.1 + z * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function noise2D(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2D(ix, iz);
  const b = hash2D(ix + 1, iz);
  const c = hash2D(ix, iz + 1);
  const d = hash2D(ix + 1, iz + 1);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function fbm2D(x: number, z: number): number {
  let value = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < 4; i++) {
    value += amp * noise2D(x * freq, z * freq);
    freq *= 2.04;
    amp *= 0.48;
  }
  return value;
}

function smoothstepJS(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Deterministic heightfield function shared between CPU mesh generation,
 * PCG foliage placement, and future 120Hz vehicle physics.
 *
 * In `'circuit'` mode, conforms seamlessly to `PROTOTYPE_TRACK_SPLINE` (recessed -0.04m
 * under the asphalt ribbon to eliminate z-fighting) and keeps the pit paddock flat at y=0,
 * while sculpting dramatic rolling alpine hills and distant ridges around the loop.
 */
export function sampleTerrainHeight(
  x: number,
  z: number,
  params: TerrainParams = DEFAULT_TERRAIN_PARAMS,
): number {
  if (params.mode === 'circuit') {
    const prox = PROTOTYPE_TRACK_SPLINE.queryTrackProximity(x, z);
    const halfW = PROTOTYPE_TRACK_SPLINE.trackWidth * 0.5;

    // Natural rolling alpine terrain centered roughly around the circuit
    const cx = x - 35;
    const cz = z - 12;
    const distFromCenter = Math.hypot(cx, cz);

    const h1 = fbm2D(x * 0.0055 + 7.2, z * 0.0055 - 3.8);
    const h2 = fbm2D(x * 0.017 - 2.4, z * 0.017 + 11.1);
    const ridgeRing = smoothstepJS(135, 315, distFromCenter);
    const naturalY =
      ((h1 - 0.34) * 0.82 + (h2 - 0.46) * 0.25 + ridgeRing * 1.45) * params.heightScale;

    // Smooth blend from exact track surface (-0.04m recess under tarmac) to natural hills
    const trackEdge = halfW + 5.8;
    const trackBlend = smoothstepJS(trackEdge, trackEdge + 36, prox.distance);
    const conformedTrackY = prox.surfaceY - 0.05;

    let finalY = conformedTrackY + (naturalY - conformedTrackY) * trackBlend;

    // Keep Pit Paddock box completely flat at y = 0 for garage & apron
    const padDx = Math.max(
      0,
      PIT_PADDOCK_BOUNDS.minX - x,
      x - PIT_PADDOCK_BOUNDS.maxX,
    );
    const padDz = Math.max(
      0,
      PIT_PADDOCK_BOUNDS.minZ - z,
      z - PIT_PADDOCK_BOUNDS.maxZ,
    );
    const padDist = Math.hypot(padDx, padDz);
    if (padDist < 22) {
      const pitBlend = smoothstepJS(2, 22, padDist);
      finalY = finalY * pitBlend;
    }

    return finalY;
  }

  // Flat vehicle testing ground (proving ground) with rolling perimeter hills as world bounds
  const distFromCenter = Math.hypot(x, z);
  if (distFromCenter <= params.padRadius) {
    return 0;
  }

  const h1 = fbm2D(x * 0.0045 + 11.4, z * 0.0045 - 4.7);
  const h2 = fbm2D(x * 0.013 - 3.1, z * 0.013 + 8.9);
  const hillMask = smoothstepJS(params.padRadius, params.padRadius + 150, distFromCenter);
  const ridgeBoost = smoothstepJS(params.padRadius + 40, params.padRadius + 220, distFromCenter);
  const hillProfile = Math.max(0, 0.35 + h1 * 0.72 + (h2 - 0.45) * 0.28 + ridgeBoost * 0.65);

  return Math.max(0, hillProfile * params.heightScale * hillMask);
}

/**
 * Pure TSL procedural 2D hash & noise for terrain micro-detail and layer breakup.
 */
const tslHash2 = Fn(([p]: [ReturnType<typeof vec2>]) => {
  return fract(sin(p.dot(vec2(127.1, 311.7))).mul(43758.5453));
});

const tslNoise2 = Fn(([p]: [ReturnType<typeof vec2>]) => {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));
  const a = tslHash2(i);
  const b = tslHash2(i.add(vec2(1.0, 0.0)));
  const c = tslHash2(i.add(vec2(0.0, 1.0)));
  const d = tslHash2(i.add(vec2(1.0, 1.0)));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
});

/**
 * Procedural undulating terrain mesh with pure TSL multi-layer PBR blending.
 * In `'circuit'` mode blends alpine grass, golden dry meadow, and stratified rock;
 * in `'proving_ground'` mode blends weathered asphalt pad, grass, and rock.
 */
export class TerrainNode extends SceneNode {
  public readonly type: NodeType = 'terrain';
  public params: TerrainParams;
  public readonly mesh: THREE.Mesh;
  public readonly material: THREE.MeshStandardNodeMaterial;

  private readonly uPadRadius = uniform(DEFAULT_TERRAIN_PARAMS.padRadius);
  private readonly uHeightScale = uniform(DEFAULT_TERRAIN_PARAMS.heightScale);
  private readonly uRoughAsphalt = uniform(DEFAULT_TERRAIN_PARAMS.roughnessAsphalt);
  private readonly uRoughGrass = uniform(DEFAULT_TERRAIN_PARAMS.roughnessGrass);
  private readonly uRoughRock = uniform(DEFAULT_TERRAIN_PARAMS.roughnessRock);
  private cloudShadowFactory: ((worldPos: ReturnType<typeof vec3>) => ReturnType<typeof float>) | null = null;

  constructor(name = 'Alpine Circuit Terrain', params: Partial<TerrainParams> = {}, id?: string) {
    const resolved: TerrainParams = { ...DEFAULT_TERRAIN_PARAMS, ...params };

    const geometry = TerrainNode.buildGeometry(resolved);
    const material = new THREE.MeshStandardNodeMaterial({
      metalness: 0.02,
      envMapIntensity: 0.72,
    });

    const mesh = new THREE.Mesh(geometry, material);
    mesh.receiveShadow = true;
    mesh.castShadow = false;

    super(name, mesh, id);
    this.params = resolved;
    this.mesh = mesh;
    this.material = material;

    this.uPadRadius.value = resolved.padRadius;
    this.uHeightScale.value = resolved.heightScale;
    this.uRoughAsphalt.value = resolved.roughnessAsphalt;
    this.uRoughGrass.value = resolved.roughnessGrass;
    this.uRoughRock.value = resolved.roughnessRock;

    this.buildTSLMaterial();
    this.tagObject3D();
  }

  private static buildGeometry(params: TerrainParams): THREE.BufferGeometry {
    const geo = new THREE.PlaneGeometry(params.size, params.size, params.segments, params.segments);
    geo.rotateX(-Math.PI / 2);

    const pos = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const z = pos.getZ(i);
      pos.setY(i, sampleTerrainHeight(x, z, params));
    }
    pos.needsUpdate = true;
    geo.computeVertexNormals();
    return geo;
  }

  private buildTSLMaterial(): void {
    const xz = positionWorld.xz;
    const heightY = positionWorld.y;
    const slope = clamp(float(1.0).sub(normalWorld.y), 0.0, 1.0);

    const macro = tslNoise2(xz.mul(0.035));
    const mid = tslNoise2(xz.mul(0.24));
    const micro = tslNoise2(xz.mul(2.1));

    // Layer A: Alpine meadow grass + warm golden dry grass patches
    const grassLush = color('#334725');
    const grassWarm = color('#57582e');
    const grassDry = color('#6c6139');
    const grassMix = mix(grassLush, grassWarm, macro.mul(0.7).add(micro.mul(0.3)));
    const grassColor = mix(grassMix, grassDry, smoothstep(0.56, 0.85, mid.mul(0.6).add(macro.mul(0.4))).mul(0.55));
    const grassRough = clamp(this.uRoughGrass.add(mid.sub(0.5).mul(0.1)), 0.72, 0.99);

    // Layer B: Stratified slate / basalt rock on steep slopes and high ridges
    const strata = sin(heightY.mul(1.25).add(mid.mul(2.4))).mul(0.5).add(0.5);
    const rockA = color('#383a3f');
    const rockB = color('#645d54');
    const rockColor = mix(rockA, rockB, strata.mul(0.55).add(macro.mul(0.45)));
    const rockRough = clamp(this.uRoughRock.add(micro.sub(0.5).mul(0.16)), 0.56, 0.96);

    const heightRock = smoothstep(this.uHeightScale.mul(0.52), this.uHeightScale.mul(1.05), heightY.add(macro.mul(5.0)));
    const slopeRock = smoothstep(0.14, 0.36, slope.add(mid.sub(0.5).mul(0.08)));
    const rockMask = clamp(slopeRock.max(heightRock.mul(0.82)), 0.0, 1.0);

    const naturalColor = mix(grassColor, rockColor, rockMask);
    const naturalRough = mix(grassRough, rockRough, rockMask);

    if (this.params.mode === 'circuit') {
      // Subtle gravel/soil scree flecks at mid-slope transition
      const dirtTransition = smoothstep(0.08, 0.19, slope).mul(float(1.0).sub(smoothstep(0.22, 0.34, slope)));
      const circuitCol = mix(naturalColor, color('#5c5243'), dirtTransition.mul(mid).mul(0.45));
      const shadowMul = this.cloudShadowFactory ? this.cloudShadowFactory(positionWorld) : float(1.0);
      this.material.colorNode = circuitCol.mul(shadowMul);
      this.material.roughnessNode = naturalRough;
      this.material.needsUpdate = true;
      return;
    }

    // Proving ground: expansive flat tarmac with skidpad/lane markings, gravel shoulder, and hill bounds
    const aggregate = tslNoise2(xz.mul(9.5));
    const padDist = xz.length();

    // Smooth asphalt -> gravel shoulder -> grass/rock hills transition
    const asphaltMask = float(1.0).sub(
      smoothstep(this.uPadRadius.sub(1.5), this.uPadRadius.add(1.5), padDist),
    );
    const gravelOuterMask = float(1.0).sub(
      smoothstep(this.uPadRadius.add(2.0), this.uPadRadius.add(13.0).add(mid.mul(3.0)), padDist),
    );
    const gravelMask = clamp(gravelOuterMask.sub(asphaltMask), 0.0, 1.0);

    const asphaltBase = mix(color('#1a1d24'), color('#252a34'), macro.mul(0.55).add(aggregate.mul(0.45)));
    const asphaltRough = clamp(this.uRoughAsphalt.add(aggregate.sub(0.5).mul(0.14)), 0.3, 0.92);

    // Crisp painted testing-ground markings (50m & 100m skidpad rings + central accel/brake lane)
    const ring50 = float(1.0).sub(smoothstep(0.12, 0.24, padDist.sub(50.0).abs()));
    const ring100 = float(1.0).sub(smoothstep(0.14, 0.28, padDist.sub(100.0).abs()));
    const inLaneZ = float(1.0).sub(smoothstep(this.uPadRadius.sub(16.0), this.uPadRadius.sub(6.0), xz.y.abs()));
    const laneLeft = float(1.0).sub(smoothstep(0.11, 0.2, xz.x.sub(6.0).abs())).mul(inLaneZ);
    const laneRight = float(1.0).sub(smoothstep(0.11, 0.2, xz.x.add(6.0).abs())).mul(inLaneZ);
    const dashPattern = smoothstep(0.45, 0.55, fract(xz.y.mul(0.125)));
    const centerDash = float(1.0).sub(smoothstep(0.08, 0.15, xz.x.abs())).mul(dashPattern).mul(inLaneZ);
    const markings = clamp(
      ring50.max(ring100).max(laneLeft).max(laneRight).max(centerDash.mul(0.75)),
      0.0,
      1.0,
    ).mul(asphaltMask);

    const asphaltMarked = mix(asphaltBase, color('#d4d8df'), markings.mul(0.68));
    const gravelColor = mix(color('#4e473d'), color('#665c4e'), mid.mul(0.6).add(micro.mul(0.4)));
    const gravelRough = float(0.92);

    const groundWithGravel = mix(naturalColor, gravelColor, gravelMask);
    const roughWithGravel = mix(naturalRough, gravelRough, gravelMask);
    const shadowMul = this.cloudShadowFactory ? this.cloudShadowFactory(positionWorld) : float(1.0);

    this.material.colorNode = mix(groundWithGravel, asphaltMarked, asphaltMask).mul(shadowMul);
    this.material.roughnessNode = mix(roughWithGravel, asphaltRough, asphaltMask);
    this.material.needsUpdate = true;
  }

  public attachCloudShadowFactory(
    factory: ((worldPos: ReturnType<typeof vec3>) => ReturnType<typeof float>) | null,
  ): void {
    this.cloudShadowFactory = factory;
    this.buildTSLMaterial();
  }

  public rebuildGeometry(): void {
    const oldGeo = this.mesh.geometry;
    this.mesh.geometry = TerrainNode.buildGeometry(this.params);
    oldGeo.dispose();
  }

  public updateParams(patch: Partial<TerrainParams>): void {
    const modeChanged = patch.mode !== undefined && patch.mode !== this.params.mode;
    const geometryChanged =
      modeChanged ||
      (patch.size !== undefined && patch.size !== this.params.size) ||
      (patch.segments !== undefined && patch.segments !== this.params.segments) ||
      (patch.heightScale !== undefined && patch.heightScale !== this.params.heightScale) ||
      (patch.padRadius !== undefined && patch.padRadius !== this.params.padRadius);

    this.params = { ...this.params, ...patch };
    this.uPadRadius.value = this.params.padRadius;
    this.uHeightScale.value = this.params.heightScale;
    this.uRoughAsphalt.value = this.params.roughnessAsphalt;
    this.uRoughGrass.value = this.params.roughnessGrass;
    this.uRoughRock.value = this.params.roughnessRock;

    if (modeChanged) {
      this.buildTSLMaterial();
    }
    if (geometryChanged) {
      this.rebuildGeometry();
    }
  }

  public getHeightAt(x: number, z: number): number {
    return sampleTerrainHeight(x, z, this.params);
  }

  public override serialize(): SerializedNode {
    const base = this.serializeBase();
    base.terrain = { ...this.params };
    return base;
  }

  public override dispose(): void {
    super.dispose();
    this.mesh.geometry.dispose();
    this.material.dispose();
  }
}
