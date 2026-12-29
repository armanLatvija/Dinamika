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

/**
 * Merges an array of non-indexed or indexed BufferGeometries into one single BufferGeometry
 * (lightweight zero-dependency helper for multi-tier pine & broadleaf crowns).
 */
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

function createPineCrownGeometry(): THREE.BufferGeometry {
  const tiers: THREE.BufferGeometry[] = [];
  const c1 = new THREE.ConeGeometry(2.35, 4.4, 5);
  c1.translate(0, 4.3, 0);
  const c2 = new THREE.ConeGeometry(1.85, 3.8, 5);
  c2.translate(0, 6.4, 0);
  const c3 = new THREE.ConeGeometry(1.2, 3.1, 5);
  c3.translate(0, 8.3, 0);
  tiers.push(c1, c2, c3);
  const merged = mergeSimpleGeometries(tiers);
  tiers.forEach((t) => t.dispose());
  return merged;
}

function createBroadleafCrownGeometry(): THREE.BufferGeometry {
  const lobes: THREE.BufferGeometry[] = [];
  const l1 = new THREE.IcosahedronGeometry(2.05, 0);
  l1.scale(1.15, 0.9, 1.05);
  l1.translate(0, 5.2, 0);
  const l2 = new THREE.IcosahedronGeometry(1.45, 0);
  l2.translate(1.15, 4.5, 0.65);
  const l3 = new THREE.IcosahedronGeometry(1.35, 0);
  l3.translate(-1.05, 4.6, -0.55);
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
 * Generates instanced PCG alpine trees (conifers + broadleaf), basalt boulders,
 * and embankment bushes strictly outside the track, gravel traps, and pit paddock.
 * Renders ~900+ instances in just ~6 draw calls for smooth 60–100 FPS WebGPU performance.
 */
export function buildPCGFoliage(
  spline: TrackSpline,
  params: TrackParams,
  sampleHeight: (x: number, z: number) => number,
): THREE.Group {
  const root = new THREE.Group();
  root.name = 'PCG_Foliage';

  if (!params.showFoliage) return root;

  const rng = mulberry32(params.seed);
  const halfW = spline.trackWidth * 0.5;
  const maxSpread = 290;

  const isValidPlacement = (x: number, z: number, extraMargin: number): boolean => {
    if (spline.isInsidePitPaddock(x, z, 6 + extraMargin)) return false;
    const prox = spline.queryTrackProximity(x, z);
    const clearance = halfW + (Math.abs(prox.sample.curvature) > 0.01 ? 11.5 : 6.5) + extraMargin;
    return prox.distance > clearance;
  };

  const pineCount = Math.floor(params.treeCount * 0.72);
  const broadleafCount = Math.max(0, params.treeCount - pineCount);

  const barkMat = createBarkMaterial();
  const pineMat = createPineFoliageMaterial();
  const leafMat = createBroadleafFoliageMaterial();
  const boulderMat = createBoulderMaterial();

  const dummy = new THREE.Object3D();
  const tempColor = new THREE.Color();

  // ---- 1. Alpine Conifers (Pines) ----
  if (pineCount > 0) {
    const trunkGeo = new THREE.CylinderGeometry(0.18, 0.34, 4.2, 5);
    trunkGeo.translate(0, 2.1, 0);
    const crownGeo = createPineCrownGeometry();

    const pineTrunks = new THREE.InstancedMesh(trunkGeo, barkMat, pineCount);
    const pineCrowns = new THREE.InstancedMesh(crownGeo, pineMat, pineCount);
    pineTrunks.castShadow = false;
    pineCrowns.castShadow = true;
    pineCrowns.receiveShadow = true;

    const pinePalette = ['#233d24', '#2c4a2b', '#1e3521', '#355432', '#2b4228'];
    let placed = 0;
    let attempts = 0;

    while (placed < pineCount && attempts < pineCount * 16) {
      attempts++;
      // Bias slightly toward natural groves around circuit perimeter
      const angle = rng() * Math.PI * 2;
      const radius = 18 + Math.pow(rng(), 0.72) * maxSpread;
      const x = Math.cos(angle) * radius + 35;
      const z = Math.sin(angle) * radius + 12;

      if (!isValidPlacement(x, z, 2.5)) continue;
      // Keep distant front camera sightline clear of trees right behind P1
      if (Math.abs(x - 6) < 16 && z > 10 && z < 48) continue;

      const y = sampleHeight(x, z);
      const scale = 0.78 + rng() * 0.95;
      const leanX = (rng() - 0.5) * 0.06;
      const leanZ = (rng() - 0.5) * 0.06;

      dummy.position.set(x, y - 0.35, z);
      dummy.rotation.set(leanX, rng() * Math.PI * 2, leanZ);
      dummy.scale.set(scale * (0.9 + rng() * 0.22), scale, scale * (0.9 + rng() * 0.22));
      dummy.updateMatrix();

      pineTrunks.setMatrixAt(placed, dummy.matrix);
      pineCrowns.setMatrixAt(placed, dummy.matrix);
      tempColor.set(pinePalette[Math.floor(rng() * pinePalette.length)]);
      tempColor.offsetHSL((rng() - 0.5) * 0.03, (rng() - 0.5) * 0.08, (rng() - 0.5) * 0.06);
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

  // ---- 2. Broadleaf / Warm Autumn-Sage Alpine Trees ----
  if (broadleafCount > 0) {
    const trunkGeo = new THREE.CylinderGeometry(0.18, 0.32, 3.6, 5);
    trunkGeo.translate(0, 1.8, 0);
    const crownGeo = createBroadleafCrownGeometry();

    const leafTrunks = new THREE.InstancedMesh(trunkGeo, barkMat, broadleafCount);
    const leafCrowns = new THREE.InstancedMesh(crownGeo, leafMat, broadleafCount);
    leafTrunks.castShadow = false;
    leafCrowns.castShadow = true;
    leafCrowns.receiveShadow = true;

    const leafPalette = ['#4b5e2e', '#657034', '#7a6c2e', '#3e532b', '#87622d'];
    let placed = 0;
    let attempts = 0;

    while (placed < broadleafCount && attempts < broadleafCount * 16) {
      attempts++;
      const angle = rng() * Math.PI * 2;
      const radius = 20 + Math.pow(rng(), 0.78) * (maxSpread * 0.78);
      const x = Math.cos(angle) * radius + 30;
      const z = Math.sin(angle) * radius + 5;

      if (!isValidPlacement(x, z, 3.0)) continue;
      if (Math.abs(x - 6) < 18 && z > 8 && z < 52) continue;

      const y = sampleHeight(x, z);
      const scale = 0.72 + rng() * 0.68;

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

  // ---- 3. Basalt Boulders & Rock Outcrops ----
  if (params.rockCount > 0) {
    const boulderGeo = createBoulderGeometry();
    const boulders = new THREE.InstancedMesh(boulderGeo, boulderMat, params.rockCount);
    boulders.castShadow = false;
    boulders.receiveShadow = true;

    const rockPalette = ['#605c55', '#746e64', '#4f4d48', '#837c70'];
    let placed = 0;
    let attempts = 0;

    while (placed < params.rockCount && attempts < params.rockCount * 16) {
      attempts++;
      const angle = rng() * Math.PI * 2;
      const radius = 16 + rng() * maxSpread * 0.9;
      const x = Math.cos(angle) * radius + 35;
      const z = Math.sin(angle) * radius + 12;

      if (!isValidPlacement(x, z, 1.5)) continue;

      const y = sampleHeight(x, z);
      const scale = 0.65 + rng() * 2.1;

      dummy.position.set(x, y - scale * 0.25, z);
      dummy.rotation.set(rng() * Math.PI, rng() * Math.PI, rng() * Math.PI);
      dummy.scale.set(scale * (0.8 + rng() * 0.6), scale * (0.5 + rng() * 0.55), scale * (0.8 + rng() * 0.5));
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

  // ---- 4. Embankment Scrub / Meadow Bushes ----
  if (params.bushCount > 0) {
    const bushGeo = new THREE.IcosahedronGeometry(0.95, 0);
    bushGeo.scale(1.25, 0.72, 1.1);
    const bushes = new THREE.InstancedMesh(bushGeo, pineMat, params.bushCount);
    bushes.receiveShadow = true;

    const bushPalette = ['#3b5026', '#4a5c2c', '#5a6331', '#2f4522'];
    let placed = 0;
    let attempts = 0;

    while (placed < params.bushCount && attempts < params.bushCount * 16) {
      attempts++;
      const angle = rng() * Math.PI * 2;
      const radius = 14 + rng() * (maxSpread * 0.7);
      const x = Math.cos(angle) * radius + 30;
      const z = Math.sin(angle) * radius + 10;

      if (!isValidPlacement(x, z, 0.8)) continue;

      const y = sampleHeight(x, z);
      const scale = 0.55 + rng() * 0.95;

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
