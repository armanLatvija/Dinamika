import * as THREE from 'three/webgpu';
import { uniform } from 'three/tsl';
import { SceneNode } from '../core/SceneNode';
import {
  DEFAULT_MATERIAL_PARAMS,
  GeometryParams,
  NodeType,
  PBRMaterialParams,
  PrimitiveType,
  SerializedNode,
} from '../core/types';

function createPrimitiveGeometry(type: PrimitiveType, params: GeometryParams): THREE.BufferGeometry {
  switch (type) {
    case 'box':
      return new THREE.BoxGeometry(params.width ?? 1, params.height ?? 1, params.depth ?? 1);
    case 'sphere':
      return new THREE.SphereGeometry(
        params.radius ?? 0.65,
        params.widthSegments ?? 40,
        params.heightSegments ?? 28,
      );
    case 'plane': {
      const geo = new THREE.PlaneGeometry(params.planeWidth ?? 4, params.planeHeight ?? 4, 1, 1);
      geo.rotateX(-Math.PI / 2);
      return geo;
    }
    case 'cylinder':
      return new THREE.CylinderGeometry(
        params.radiusTop ?? 0.5,
        params.radiusBottom ?? 0.5,
        params.height ?? 1.4,
        params.radialSegments ?? 36,
      );
    case 'torus':
      return new THREE.TorusGeometry(
        params.radius ?? 0.65,
        params.tube ?? 0.22,
        24,
        params.tubularSegments ?? 56,
      );
    case 'custom':
    default:
      return new THREE.BoxGeometry(1, 1, 1);
  }
}

export interface MeshNodeOptions {
  id?: string;
  primitiveType?: PrimitiveType;
  geometryParams?: GeometryParams;
  material?: Partial<PBRMaterialParams>;
  castShadow?: boolean;
  receiveShadow?: boolean;
  customObject?: THREE.Object3D;
  assetName?: string;
}

/**
 * Renderable mesh node using Three.js WebGPU MeshPhysicalNodeMaterial.
 * Supports built-in primitives and custom imported GLTF/GLB hierarchies.
 */
export class MeshNode extends SceneNode {
  public readonly type: NodeType = 'mesh';
  public readonly primitiveType: PrimitiveType;
  public geometryParams: GeometryParams;
  public materialParams: PBRMaterialParams;
  public castShadow: boolean;
  public receiveShadow: boolean;
  public assetName?: string;

  private readonly primaryMesh?: THREE.Mesh;
  private readonly primaryMaterial?: THREE.MeshPhysicalNodeMaterial;
  private readonly customMaterials: THREE.MeshPhysicalNodeMaterial[] = [];
  private readonly materialUniforms = new WeakMap<
    THREE.MeshPhysicalNodeMaterial,
    {
      clearcoat: THREE.UniformNode<'float', number>;
      clearcoatRoughness: THREE.UniformNode<'float', number>;
    }
  >();

  constructor(name: string, options: MeshNodeOptions = {}) {
    const primitiveType = options.primitiveType ?? 'box';
    const geometryParams: GeometryParams = { ...(options.geometryParams ?? {}) };
    const materialParams: PBRMaterialParams = {
      ...DEFAULT_MATERIAL_PARAMS,
      ...(options.material ?? {}),
    };

    const castShadow = options.castShadow ?? true;
    const receiveShadow = options.receiveShadow ?? true;

    let rootObject: THREE.Object3D;
    let primaryMesh: THREE.Mesh | undefined;
    let primaryMaterial: THREE.MeshPhysicalNodeMaterial | undefined;

    if (primitiveType === 'custom' && options.customObject) {
      rootObject = options.customObject;
    } else {
      const geo = createPrimitiveGeometry(primitiveType, geometryParams);
      primaryMaterial = new THREE.MeshPhysicalNodeMaterial({
        color: new THREE.Color(materialParams.color),
        roughness: materialParams.roughness,
        metalness: materialParams.metalness,
        clearcoat: materialParams.clearcoat,
        clearcoatRoughness: materialParams.clearcoatRoughness,
        emissive: new THREE.Color(materialParams.emissive),
        emissiveIntensity: materialParams.emissiveIntensity,
        wireframe: materialParams.wireframe,
        envMapIntensity: materialParams.envMapIntensity,
      });
      primaryMesh = new THREE.Mesh(geo, primaryMaterial);
      primaryMesh.castShadow = castShadow;
      primaryMesh.receiveShadow = receiveShadow;
      rootObject = primaryMesh;
    }

    super(name, rootObject, options.id);

    this.primitiveType = primitiveType;
    this.geometryParams = geometryParams;
    this.materialParams = materialParams;
    this.castShadow = castShadow;
    this.receiveShadow = receiveShadow;
    this.assetName = options.assetName;
    this.primaryMesh = primaryMesh;
    this.primaryMaterial = primaryMaterial;

    if (primitiveType === 'custom' && options.customObject) {
      this.collectAndConfigureCustomMeshes(options.customObject);
    }

    if (this.primaryMaterial) {
      this.attachPersistentClearcoatUniforms(
        this.primaryMaterial,
        materialParams.clearcoat,
        materialParams.clearcoatRoughness,
      );
    }

    this.tagObject3D();
  }

  /**
   * Attaches persistent TSL uniform nodes to clearcoatNode / clearcoatRoughnessNode
   * so MeshPhysicalNodeMaterial.useClearcoat stays permanently true and dragging
   * clearcoat across 0 <-> >0 never triggers a WGSL shader recompile.
   */
  private attachPersistentClearcoatUniforms(
    mat: THREE.MeshPhysicalNodeMaterial,
    clearcoat: number,
    clearcoatRoughness: number,
  ): void {
    if (this.materialUniforms.has(mat)) return;
    const uClearcoat = uniform(clearcoat);
    const uClearcoatRoughness = uniform(clearcoatRoughness);
    mat.clearcoatNode = uClearcoat;
    mat.clearcoatRoughnessNode = uClearcoatRoughness;
    this.materialUniforms.set(mat, {
      clearcoat: uClearcoat,
      clearcoatRoughness: uClearcoatRoughness,
    });
  }

  private collectAndConfigureCustomMeshes(root: THREE.Object3D): void {
    root.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.castShadow = this.castShadow;
        mesh.receiveShadow = this.receiveShadow;
        if (Array.isArray(mesh.material)) {
          for (const mat of mesh.material) {
            if (mat instanceof THREE.MeshPhysicalNodeMaterial) {
              this.attachPersistentClearcoatUniforms(mat, mat.clearcoat ?? 0, mat.clearcoatRoughness ?? 0.12);
              this.customMaterials.push(mat);
            }
          }
        } else if (mesh.material instanceof THREE.MeshPhysicalNodeMaterial) {
          this.attachPersistentClearcoatUniforms(
            mesh.material,
            mesh.material.clearcoat ?? 0,
            mesh.material.clearcoatRoughness ?? 0.12,
          );
          this.customMaterials.push(mesh.material);
        }
      }
    });
  }

  public getMaterial(): THREE.MeshPhysicalNodeMaterial | undefined {
    return this.primaryMaterial ?? this.customMaterials[0];
  }

  public updateMaterial(patch: Partial<PBRMaterialParams>): void {
    this.materialParams = {
      ...this.materialParams,
      ...patch,
    };

    const targets: THREE.MeshPhysicalNodeMaterial[] = this.primaryMaterial
      ? [this.primaryMaterial]
      : this.customMaterials;

    for (const mat of targets) {
      if (patch.color !== undefined) mat.color.set(patch.color);
      if (patch.roughness !== undefined) mat.roughness = patch.roughness;
      if (patch.metalness !== undefined) mat.metalness = patch.metalness;
      const uniforms = this.materialUniforms.get(mat);
      if (patch.clearcoat !== undefined) {
        mat.clearcoat = patch.clearcoat;
        if (uniforms) uniforms.clearcoat.value = patch.clearcoat;
      }
      if (patch.clearcoatRoughness !== undefined) {
        mat.clearcoatRoughness = patch.clearcoatRoughness;
        if (uniforms) uniforms.clearcoatRoughness.value = patch.clearcoatRoughness;
      }
      if (patch.emissive !== undefined) mat.emissive.set(patch.emissive);
      if (patch.emissiveIntensity !== undefined) mat.emissiveIntensity = patch.emissiveIntensity;
      if (patch.envMapIntensity !== undefined) mat.envMapIntensity = patch.envMapIntensity;
      if (patch.wireframe !== undefined && patch.wireframe !== mat.wireframe) {
        mat.wireframe = patch.wireframe;
        mat.needsUpdate = true;
      }
    }
  }

  public setShadows(castShadow: boolean, receiveShadow: boolean): void {
    this.castShadow = castShadow;
    this.receiveShadow = receiveShadow;
    if (this.primaryMesh) {
      this.primaryMesh.castShadow = castShadow;
      this.primaryMesh.receiveShadow = receiveShadow;
    } else {
      this.object3D.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh && !obj.userData.isEditorHelper) {
          obj.castShadow = castShadow;
          obj.receiveShadow = receiveShadow;
        }
      });
    }
  }

  public override getSubType(): string {
    return this.primitiveType;
  }

  public override serialize(): SerializedNode {
    const base = this.serializeBase();
    base.mesh = {
      primitiveType: this.primitiveType,
      geometryParams: { ...this.geometryParams },
      material: { ...this.materialParams },
      castShadow: this.castShadow,
      receiveShadow: this.receiveShadow,
      assetName: this.assetName,
    };
    return base;
  }

  public override dispose(): void {
    super.dispose();
    if (this.primaryMesh) {
      this.primaryMesh.geometry.dispose();
    } else {
      this.object3D.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          (obj as THREE.Mesh).geometry?.dispose();
        }
      });
    }
    this.primaryMaterial?.dispose();
    for (const mat of this.customMaterials) {
      mat.dispose();
    }
  }
}
