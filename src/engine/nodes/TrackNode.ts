import * as THREE from 'three/webgpu';
import { SceneNode } from '../core/SceneNode';
import {
  DEFAULT_TERRAIN_PARAMS,
  DEFAULT_TRACK_PARAMS,
  NodeType,
  SerializedNode,
  TerrainParams,
  TrackParams,
} from '../core/types';
import { updateSharedTrackSpline } from '../track/TrackSpline';
import { buildTrackGeometry } from '../track/TrackBuilder';
import { buildPCGFoliage } from '../track/PCGFoliage';
import { sampleTerrainHeight } from './TerrainNode';

/**
 * First-class SceneNode wrapping the procedural banked prototype racing circuit
 * (TrackBuilder) and instanced PCG alpine foliage/boulders (PCGFoliage).
 */
export class TrackNode extends SceneNode {
  public readonly type: NodeType = 'track';
  public params: TrackParams;

  private readonly contentGroup: THREE.Group;
  private terrainParamsProvider: () => TerrainParams;
  private rubberDebugActive = false;

  constructor(
    name = 'Dinamika Prototype Circuit',
    params: Partial<TrackParams> = {},
    id?: string,
    terrainParamsProvider: () => TerrainParams = () => DEFAULT_TERRAIN_PARAMS,
  ) {
    const resolved: TrackParams = { ...DEFAULT_TRACK_PARAMS, ...params };
    const contentGroup = new THREE.Group();
    contentGroup.name = 'TrackContent';

    super(name, contentGroup, id);
    this.params = resolved;
    this.contentGroup = contentGroup;
    this.terrainParamsProvider = terrainParamsProvider;

    this.regenerate();
  }

  public setTerrainParamsProvider(provider: () => TerrainParams): void {
    this.terrainParamsProvider = provider;
  }

  public regenerate(): void {
    this.clearContent();

    const spline = updateSharedTrackSpline(this.params.trackWidth, this.params.bankingScale);
    const trackGroup = buildTrackGeometry(spline, this.params);
    this.contentGroup.add(trackGroup);

    const tParams = this.terrainParamsProvider();
    const foliageGroup = buildPCGFoliage(
      spline,
      this.params,
      (x, z) => sampleTerrainHeight(x, z, tParams),
    );
    this.contentGroup.add(foliageGroup);

    this.tagObject3D();
  }

  public setRubberDebugMode(enabled: boolean): void {
    // Visual-only overlay is driven directly by ACTIVE_TRACK_RUBBER_SYSTEM.uDebugOverlay inside
    // the original asphalt PBR material — never swap materials or replace textures.
    this.rubberDebugActive = enabled;
  }

  public isRubberDebugActive(): boolean {
    return this.rubberDebugActive;
  }

  public updateParams(patch: Partial<TrackParams>, rebuild = true): void {
    this.params = { ...this.params, ...patch };
    if (rebuild) {
      this.regenerate();
    }
  }

  private clearContent(): void {
    const disposedGeos = new Set<THREE.BufferGeometry>();
    const disposedMats = new Set<THREE.Material>();

    while (this.contentGroup.children.length > 0) {
      const child = this.contentGroup.children[0];
      child.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const mesh = obj as THREE.Mesh;
          if (mesh.geometry && !disposedGeos.has(mesh.geometry)) {
            mesh.geometry.dispose();
            disposedGeos.add(mesh.geometry);
          }
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const m of mats) {
            if (m && !disposedMats.has(m)) {
              m.dispose();
              disposedMats.add(m);
            }
          }
        }
      });
      this.contentGroup.remove(child);
    }
  }

  public override serialize(): SerializedNode {
    const base = this.serializeBase();
    base.track = { ...this.params };
    return base;
  }

  public override dispose(): void {
    this.clearContent();
    super.dispose();
  }
}
