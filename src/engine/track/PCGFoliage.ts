import * as THREE from 'three/webgpu';
import { TrackParams } from '../core/types';
import { TrackSpline } from './TrackSpline';
import {
  createBarkMaterial,
  createBoulderMaterial,
  createBroadleafFoliageMaterial,
  createPineFoliageMaterial,
} from './TrackMaterials';

/**
 * Deterministic fast PRNG (Mulberry32) so PCG foliage placement is 100% repeatable per seed.
 */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function mergeSimpleGeometries(geos: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const nonIndexed = geos.map((g) => (g.index ? g.toNonIndexed() : g.clone()));
  let totalVerts = 0;
  for (const g of nonIndexed) {
    totalVerts += g.attributes.position.count;
  }

  const posArr = new Float32Array(totalVerts * 3);
  const normArr = new Float32Array(totalVerts * 3);
  let offset = 0;

  for (const g of nonIndexed) {
    if (!g.attributes.normal) g.computeVertexNormals();
    const pos = g.attributes.position as THREE.BufferAttribute;
    const norm = g.attributes.normal as THREE.BufferAttribute;
    posArr.set(pos.array as Float32Array, offset);
    normArr.set(norm.array as Float32Array, offset);
    offset += pos.count * 3;
    g.dispose();
  }

  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  merged.setAttribute('normal', new THREE.BufferAttribute(normArr, 3));
  return merged;
}

/**
 * Authentic tall slender Latvian Baltic Scots Pine (Pinus sylvestris, Images 5 & 6):
 * Bare tall straight slender trunk (~10–14 m clear height) topped by 5 overlapping,
 * organically flattened irregular needle bough clusters (zero floating gaps, zero sharp cones!).
 */
function createScotsPineCrownGeometry(): THREE.BufferGeometry {
  const lobes: THREE.BufferGeometry[] = [];
  const specs: Array<[number, number, number, number, number, number]> = [
    [0.0, 14.6, 0.0, 2.75, 1.55, 2.55],
    [-1.45, 13.4, 0.75, 2.25, 1.35, 2.05],
    [1.55, 13.1, -0.65, 2.15, 1.3, 2.0],
    [0.45, 11.9, 1.15, 2.1, 1.15, 1.95],
    [-0.65, 11.2, -0.95, 2.0, 1.1, 1.85],
  ];
  for (let i = 0; i < specs.length; i++) {
    const [tx, ty, tz, sx, sy, sz] = specs[i];
    const g = new THREE.IcosahedronGeometry(1.0, 0);
    const pos = g.attributes.position as THREE.BufferAttribute;
    for (let v = 0; v < pos.count; v++) {
      const px = pos.getX(v);
      const py = pos.getY(v);
      const pz = pos.getZ(v);
      const wob = 0.88 + 0.18 * Math.sin(px * 3.3 + pz * 2.7 + i * 1.4) * Math.cos(py * 2.9);
      pos.setXYZ(v, px * sx * wob, py * sy * wob, pz * sz * wob);
    }
    g.translate(tx, ty, tz);
    g.computeVertexNormals();
    lobes.push(g);
  }
  const merged = mergeSimpleGeometries(lobes);
  lobes.forEach((l) => l.dispose());
  return merged;
}

function createBroadleafCrownGeometry(): THREE.BufferGeometry {
  const lobes: THREE.BufferGeometry[] = [];
  const l1 = new THREE.IcosahedronGeometry(2.45, 0);
  l1.scale(1.15, 0.92, 1.05);
  l1.translate(0, 6.2, 0);
  const l2 = new THREE.IcosahedronGeometry(1.75, 0);
  l2.translate(1.4, 5.4, 0.75);
  const l3 = new THREE.IcosahedronGeometry(1.65, 0);
  l3.translate(-1.25, 5.5, -0.65);
  lobes.push(l1, l2, l3);
  const merged = mergeSimpleGeometries(lobes);
  lobes.forEach((l) => l.dispose());
  return merged;
}

function createBoulderGeometry(): THREE.BufferGeometry {
  const geo = new THREE.IcosahedronGeometry(1.0, 0);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const disp = 0.8 + 0.25 * Math.sin(x * 3.1 + z * 2.4) * Math.cos(y * 2.7);
    pos.setXYZ(i, x * disp * 1.18, y * disp * 0.72, z * disp);
  }
  pos.needsUpdate = true;
  geo.computeVertexNormals();
  return geo;
}

/**
 * Generates instanced Biķernieki Baltic Scots pine forest (Pinus sylvestris), mixed broadleaf
 * birch groves near the paddock/stadium, boulders, and understory bushes across the full
 * ~3.66 km circuit bounding box — strictly clearing the asphalt ribbon, ALL sand & gravel
 * runoff traps, the pit paddock, and Spīdveja Stadions!
 */
export function buildPCGFoliage(
  spline: TrackSpline,
  params: TrackParams,
  sampleHeight: (x: number, z: number) => number,
): THREE.Group {
  const root = new THREE.Group();
  root.name = 'PCG_Foliage_Bikernieki';

  if (!params.showFoliage) return root;

  const rng = mulberry32(params.seed);
  const halfW = spline.trackWidth * 0.5;
  const b = spline.bounds;
  const minX = b.minX - 180;
  const maxX = b.maxX + 180;
  const minZ = b.minZ - 180;
  const maxZ = b.maxZ + 180;
  const spanX = maxX - minX;
  const spanZ = maxZ - minZ;

  const isValidPlacement = (x: number, z: number, extraMargin: number): boolean => {
    if (spline.isInsidePitPaddock(x, z, 18 + extraMargin)) return false;
    if (spline.isInsideSpeedway(x, z, 12 + extraMargin)) return false;
    if (spline.queryRunoffZoneAt(x, z, params.curbWidth + extraMargin + 4.5)) return false;
    const prox = spline.queryTrackProximity(x, z);
    const clearance = halfW + 7.2 + extraMargin;
    return prox.distance > clearance;
  };

  const pineCount = Math.floor(params.treeCount * 0.80);
  const broadleafCount = Math.max(0, params.treeCount - pineCount);

  const barkMat = createBarkMaterial();
  const pineMat = createPineFoliageMaterial();
  const leafMat = createBroadleafFoliageMaterial();
  const boulderMat = createBoulderMaterial();

  const dummy = new THREE.Object3D();
  const tempColor = new THREE.Color();

  // ---- 1. Tall Slender Baltic Scots Pines (Pinus sylvestris, 14–22 m tall) ----
  if (pineCount > 0) {
    const trunkGeo = new THREE.CylinderGeometry(0.11, 0.25, 13.8, 6);
    trunkGeo.translate(0, 6.9, 0);
    const crownGeo = createScotsPineCrownGeometry();

    const pineTrunks = new THREE.InstancedMesh(trunkGeo, barkMat, pineCount);
    const pineCrowns = new THREE.InstancedMesh(crownGeo, pineMat, pineCount);
    pineTrunks.castShadow = false;
    pineCrowns.castShadow = true;
    pineCrowns.receiveShadow = true;

    const pinePalette = ['#28462a', '#335432', '#213a24', '#3d5f38', '#2b492c'];
    let placed = 0;
    let attempts = 0;

    while (placed < pineCount && attempts < pineCount * 24) {
      attempts++;
      let x: number;
      let z: number;

      // Bias 55% tightly along the track forest tunnel edges (Images 5 & 6) and 45% across forest
      if (rng() < 0.65) {
        const s = spline.samples[Math.floor(rng() * spline.samples.length)];
        const side = rng() < 0.5 ? -1 : 1;
        const dist = halfW + 10.5 + Math.pow(rng(), 1.35) * 68;
        x = s.position.x + s.right.x * side * dist;
        z = s.position.z + s.right.z * side * dist;
      } else {
        x = minX + rng() * spanX;
        z = minZ + rng() * spanZ;
      }

      if (!isValidPlacement(x, z, 2.8)) continue;

      const y = sampleHeight(x, z);
      const heightScale = 0.85 + rng() * 0.52;
      const girthScale = 0.78 + rng() * 0.36;
      const leanX = (rng() - 0.5) * 0.045;
      const leanZ = (rng() - 0.5) * 0.045;

      dummy.position.set(x, y - 0.45, z);
      dummy.rotation.set(leanX, rng() * Math.PI * 2, leanZ);
      dummy.scale.set(girthScale, heightScale, girthScale);
      dummy.updateMatrix();

      pineTrunks.setMatrixAt(placed, dummy.matrix);
      pineCrowns.setMatrixAt(placed, dummy.matrix);
      tempColor.set(pinePalette[Math.floor(rng() * pinePalette.length)]);
      tempColor.offsetHSL((rng() - 0.5) * 0.025, (rng() - 0.5) * 0.07, (rng() - 0.5) * 0.05);
      pineCrowns.setColorAt(placed, tempColor);
      placed++;
    }

    pineTrunks.count = placed;
    pineCrowns.count = placed;
    pineTrunks.instanceMatrix.needsUpdate = true;
    pineCrowns.instanceMatrix.needsUpdate = true;
    if (pineCrowns.instanceColor) pineCrowns.instanceColor.needsUpdate = true;
    root.add(pineTrunks);
    root.add(pineCrowns);
  }

  // ---- 2. Broadleaf / Birch Mixed Forest (concentrated near Start/Finish & Speedway, Images 1–3) ----
  if (broadleafCount > 0) {
    const trunkGeo = new THREE.CylinderGeometry(0.16, 0.28, 4.8, 5);
    trunkGeo.translate(0, 2.4, 0);
    const crownGeo = createBroadleafCrownGeometry();

    const leafTrunks = new THREE.InstancedMesh(trunkGeo, barkMat, broadleafCount);
    const leafCrowns = new THREE.InstancedMesh(crownGeo, leafMat, broadleafCount);
    leafTrunks.castShadow = false;
    leafCrowns.castShadow = true;
    leafCrowns.receiveShadow = true;

    const leafPalette = ['#3f552b', '#4d6431', '#5d6b34', '#374c27', '#6c6832'];
    let placed = 0;
    let attempts = 0;

    while (placed < broadleafCount && attempts < broadleafCount * 24) {
      attempts++;
      const x = minX + rng() * spanX;
      const z = minZ + rng() * spanZ;
      if (!isValidPlacement(x, z, 2.4)) continue;

      const y = sampleHeight(x, z);
      const scale = 0.76 + rng() * 0.72;

      dummy.position.set(x, y - 0.3, z);
      dummy.rotation.set((rng() - 0.5) * 0.05, rng() * Math.PI * 2, (rng() - 0.5) * 0.05);
      dummy.scale.set(scale, scale * (0.9 + rng() * 0.25), scale);
      dummy.updateMatrix();

      leafTrunks.setMatrixAt(placed, dummy.matrix);
      leafCrowns.setMatrixAt(placed, dummy.matrix);
      tempColor.set(leafPalette[Math.floor(rng() * leafPalette.length)]);
      tempColor.offsetHSL((rng() - 0.5) * 0.03, (rng() - 0.5) * 0.06, (rng() - 0.5) * 0.05);
      leafCrowns.setColorAt(placed, tempColor);
      placed++;
    }

    leafTrunks.count = placed;
    leafCrowns.count = placed;
    leafTrunks.instanceMatrix.needsUpdate = true;
    leafCrowns.instanceMatrix.needsUpdate = true;
    if (leafCrowns.instanceColor) leafCrowns.instanceColor.needsUpdate = true;
    root.add(leafTrunks);
    root.add(leafCrowns);
  }

  // ---- 3. Forest Boulders ----
  if (params.rockCount > 0) {
    const boulderGeo = createBoulderGeometry();
    const boulders = new THREE.InstancedMesh(boulderGeo, boulderMat, params.rockCount);
    boulders.receiveShadow = true;

    const rockPalette = ['#605c55', '#746e64', '#4f4d48', '#837c70'];
    let placed = 0;
    let attempts = 0;

    while (placed < params.rockCount && attempts < params.rockCount * 20) {
      attempts++;
      const s = spline.samples[Math.floor(rng() * spline.samples.length)];
      const side = rng() < 0.5 ? -1 : 1;
      const dist = halfW + 10 + rng() * 55;
      const x = s.position.x + s.right.x * side * dist;
      const z = s.position.z + s.right.z * side * dist;
      if (!isValidPlacement(x, z, 2.0)) continue;

      const y = sampleHeight(x, z);
      const scale = 0.6 + rng() * 1.6;
      dummy.position.set(x, y - scale * 0.25, z);
      dummy.rotation.set(rng() * Math.PI, rng() * Math.PI, rng() * Math.PI);
      dummy.scale.set(scale * (0.8 + rng() * 0.5), scale * (0.5 + rng() * 0.5), scale * (0.8 + rng() * 0.5));
      dummy.updateMatrix();
      boulders.setMatrixAt(placed, dummy.matrix);
      tempColor.set(rockPalette[Math.floor(rng() * rockPalette.length)]);
      boulders.setColorAt(placed, tempColor);
      placed++;
    }

    boulders.count = placed;
    boulders.instanceMatrix.needsUpdate = true;
    if (boulders.instanceColor) boulders.instanceColor.needsUpdate = true;
    root.add(boulders);
  }

  // ---- 4. Understory Pine Forest Scrub / Bushes ----
  if (params.bushCount > 0) {
    const bushGeo = new THREE.IcosahedronGeometry(0.95, 0);
    bushGeo.scale(1.25, 0.72, 1.1);
    const bushes = new THREE.InstancedMesh(bushGeo, pineMat, params.bushCount);
    bushes.receiveShadow = true;

    const bushPalette = ['#364827', '#44532b', '#4d582e', '#2d3f22'];
    let placed = 0;
    let attempts = 0;

    while (placed < params.bushCount && attempts < params.bushCount * 20) {
      attempts++;
      const s = spline.samples[Math.floor(rng() * spline.samples.length)];
      const side = rng() < 0.5 ? -1 : 1;
      const dist = halfW + 7.5 + rng() * 45;
      const x = s.position.x + s.right.x * side * dist;
      const z = s.position.z + s.right.z * side * dist;
      if (!isValidPlacement(x, z, 0.8)) continue;

      const y = sampleHeight(x, z);
      const scale = 0.55 + rng() * 0.9;
      dummy.position.set(x, y + scale * 0.12, z);
      dummy.rotation.set(0, rng() * Math.PI * 2, 0);
      dummy.scale.set(scale, scale * (0.7 + rng() * 0.5), scale);
      dummy.updateMatrix();
      bushes.setMatrixAt(placed, dummy.matrix);
      tempColor.set(bushPalette[Math.floor(rng() * bushPalette.length)]);
      bushes.setColorAt(placed, tempColor);
      placed++;
    }

    bushes.count = placed;
    bushes.instanceMatrix.needsUpdate = true;
    if (bushes.instanceColor) bushes.instanceColor.needsUpdate = true;
    root.add(bushes);
  }

  return root;
}
