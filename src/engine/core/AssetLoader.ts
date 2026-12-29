import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshNode } from '../nodes/MeshNode';
import { EngineLogger } from './Logger';

/**
 * Converts a legacy Three.js PBR material (e.g., from GLTFLoader) into a WebGPU-native
 * MeshPhysicalNodeMaterial while preserving color, maps, and PBR factors.
 */
function convertToNodeMaterial(source: THREE.Material): THREE.MeshPhysicalNodeMaterial {
  const mat = new THREE.MeshPhysicalNodeMaterial();

  const std = source as THREE.MeshStandardMaterial & THREE.MeshPhysicalMaterial;
  if (std.color) mat.color.copy(std.color);
  if (typeof std.roughness === 'number') mat.roughness = std.roughness;
  if (typeof std.metalness === 'number') mat.metalness = std.metalness;
  if (typeof std.clearcoat === 'number') mat.clearcoat = std.clearcoat;
  if (typeof std.clearcoatRoughness === 'number') mat.clearcoatRoughness = std.clearcoatRoughness;
  if (std.emissive) mat.emissive.copy(std.emissive);
  if (typeof std.emissiveIntensity === 'number') mat.emissiveIntensity = std.emissiveIntensity;
  if (typeof std.opacity === 'number') mat.opacity = std.opacity;
  if (typeof std.transparent === 'boolean') mat.transparent = std.transparent;
  if (std.side !== undefined) mat.side = std.side;

  if (std.map) mat.map = std.map;
  if (std.normalMap) mat.normalMap = std.normalMap;
  if (std.roughnessMap) mat.roughnessMap = std.roughnessMap;
  if (std.metalnessMap) mat.metalnessMap = std.metalnessMap;
  if (std.emissiveMap) mat.emissiveMap = std.emissiveMap;
  if (std.aoMap) mat.aoMap = std.aoMap;

  mat.envMapIntensity = 1.0;
  mat.needsUpdate = true;
  return mat;
}

/**
 * Loads local .glb / .gltf files directly into WebGPU-compatible MeshNodes.
 */
export class AssetLoader {
  private readonly gltfLoader = new GLTFLoader();

  public async loadGLTFFromFile(file: File): Promise<MeshNode> {
    EngineLogger.info('AssetLoader', `Importing "${file.name}"...`);
    const buffer = await file.arrayBuffer();

    const gltf = await this.gltfLoader.parseAsync(buffer, '');
    const root = gltf.scene || new THREE.Group();

    // Normalize materials to MeshPhysicalNodeMaterial for WebGPU compatibility
    root.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.castShadow = true;
        mesh.receiveShadow = true;

        if (Array.isArray(mesh.material)) {
          mesh.material = mesh.material.map((m) => convertToNodeMaterial(m));
        } else if (mesh.material) {
          mesh.material = convertToNodeMaterial(mesh.material);
        }
      }
    });

    // Center XZ and sit bottom on Y=0 for predictable viewport placement
    const box = new THREE.Box3().setFromObject(root);
    if (!box.isEmpty()) {
      const center = new THREE.Vector3();
      const size = new THREE.Vector3();
      box.getCenter(center);
      box.getSize(size);
      root.position.set(-center.x, -box.min.y, -center.z);

      const wrapper = new THREE.Group();
      wrapper.add(root);

      const maxDim = Math.max(size.x, size.y, size.z);
      if (maxDim > 20) {
        const scale = 6 / maxDim;
        wrapper.scale.setScalar(scale);
        EngineLogger.warn('AssetLoader', `Scaled oversized asset "${file.name}" by ${scale.toFixed(3)}x to fit viewport.`);
      }

      const cleanName = file.name.replace(/\.(glb|gltf)$/i, '');
      const node = new MeshNode(cleanName, {
        primitiveType: 'custom',
        customObject: wrapper,
        assetName: file.name,
        castShadow: true,
        receiveShadow: true,
      });
      EngineLogger.info('AssetLoader', `Imported "${file.name}" (${size.x.toFixed(1)}×${size.y.toFixed(1)}×${size.z.toFixed(1)}m)`);
      return node;
    }

    const cleanName = file.name.replace(/\.(glb|gltf)$/i, '');
    return new MeshNode(cleanName, {
      primitiveType: 'custom',
      customObject: root,
      assetName: file.name,
    });
  }
}
