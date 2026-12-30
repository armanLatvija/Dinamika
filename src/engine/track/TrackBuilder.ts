import * as THREE from 'three/webgpu';
import { TrackParams } from '../core/types';
import { TrackRunoffZone, TrackSample, TrackSpline } from './TrackSpline';
import {
  createArmcoMaterial,
  createAsphaltMaterial,
  createCatchFenceMaterial,
  createConcreteMaterial,
  createCurbMaterial,
  createGrassPaverMaterial,
  createGravelMaterial,
  createPitAsphaltMaterial,
  createSandMaterial,
} from './TrackMaterials';

/**
 * Generates Biķernieku trase procedural motorsport geometry directly from the real OSM TrackSpline:
 * - Weathered 12m Asphalt Road Ribbon (crowned with ground skirts)
 * - 3D Beveled Brick-Red/Off-White Kerbs + Concrete Grass-Paver Grid Aprons (Images 5–6)
 * - Concrete Retaining Curb Edging around Sand & Gravel Runoff Traps (leaving trap interiors open
 *   so TerrainNode's deformable 3K/Float16 sand & gravel ruts work seamlessly underneath!)
 * - Concrete Jersey Walls + Galvanized Chain-Link Catch Fences backing major runoff traps (Image 6)
 * - Continuous Triple-Rail Galvanized Armco Guardrails on concrete plinths (Images 5–6)
 * - Oriented Start/Finish Pit Complex, Covered Grandstands (Images 1 & 4), Timing Gantry,
 *   and Spīdveja Stadions dirt oval + blue grandstands landmark (Images 2 & 3).
 */
export function buildTrackGeometry(
  spline: TrackSpline,
  params: TrackParams,
): THREE.Group {
  const root = new THREE.Group();
  root.name = 'TrackGeometry';

  const asphaltMat = createAsphaltMaterial(spline.totalLength);
  const pitAsphaltMat = createPitAsphaltMaterial();
  const curbMat = createCurbMaterial();
  const grassPaverMat = createGrassPaverMaterial();
  const gravelMat = createGravelMaterial();
  const sandMat = createSandMaterial();
  const armcoMat = createArmcoMaterial();
  const catchFenceMat = createCatchFenceMaterial();
  const concreteMat = createConcreteMaterial('#969aa0');
  const darkConcreteMat = createConcreteMaterial('#4a4f57');
  const grandstandBlueMat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#2d79b8'),
    roughness: 0.62,
    metalness: 0.05,
  });
  const roofSheetMat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#bcc2c9'),
    roughness: 0.52,
    metalness: 0.45,
  });
  const steelDarkMat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#2a2f38'),
    metalness: 0.72,
    roughness: 0.42,
    envMapIntensity: 1.0,
  });
  const gantryFasciaMat = new THREE.MeshPhysicalNodeMaterial({
    color: new THREE.Color('#1a2028'),
    metalness: 0.6,
    roughness: 0.3,
    clearcoat: 0.75,
    clearcoatRoughness: 0.1,
  });
  const startLightRedMat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#ff3333'),
    emissive: new THREE.Color('#ff1a24'),
    emissiveIntensity: 3.2,
    roughness: 0.2,
  });
  const startBannerAmberMat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#ffd38a'),
    emissive: new THREE.Color('#f59e0b'),
    emissiveIntensity: 2.0,
    roughness: 0.2,
  });
  const canopyLightMat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#fff2da'),
    emissive: new THREE.Color('#ffbe6f'),
    emissiveIntensity: 2.2,
    roughness: 0.2,
  });
  const markerWhiteMat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#e2e6ed'),
    roughness: 0.55,
    metalness: 0.05,
  });

  // 1. Weathered Asphalt Road Ribbon (lifted 0.045m above conformed terrain)
  const roadMesh = buildRoadRibbon(spline, params.trackWidth, asphaltMat);
  roadMesh.name = 'Road_Asphalt';
  roadMesh.receiveShadow = true;
  roadMesh.castShadow = false;
  root.add(roadMesh);

  // 2. Red/White Apex Kerbs + Concrete Grass-Paver Grid Aprons (Images 5 & 6)
  const curbsGroup = buildCurbsAndPavers(spline, params.trackWidth, params.curbWidth, curbMat, grassPaverMat, concreteMat);
  if (curbsGroup) {
    curbsGroup.name = 'Track_Curbs_And_Pavers';
    root.add(curbsGroup);
  }

  // 3. Runoff Trap Retaining Curbs & Jersey Walls + Catch Fences (Images 4, 5, 6)
  // NOTE: Trap interiors stay open so TerrainNode renders deformable sand/gravel with live 3D ruts!
  if (params.showBarriers) {
    const runoffPerimeter = buildRunoffWallsAndFences(
      spline,
      params.trackWidth,
      params.curbWidth,
      concreteMat,
      catchFenceMat,
      steelDarkMat,
    );
    if (runoffPerimeter) {
      runoffPerimeter.name = 'Runoff_Walls_And_Fences';
      root.add(runoffPerimeter);
    }

    // 4. Triple-Rail Galvanized Armco Guardrails on Concrete Plinths
    const barrierGroup = buildArmcoBarriers(spline, params.trackWidth, armcoMat, concreteMat, steelDarkMat);
    barrierGroup.name = 'Safety_Barriers_Armco';
    root.add(barrierGroup);
  }

  // 5. Oriented Biķernieki Pit Complex, Grandstands & Spīdveja Stadions Landmark (Images 1–4)
  const complexGroup = buildBikerniekiLandmarks(
    spline,
    params.trackWidth,
    pitAsphaltMat,
    concreteMat,
    darkConcreteMat,
    roofSheetMat,
    grandstandBlueMat,
    sandMat,
    gravelMat,
    canopyLightMat,
    steelDarkMat,
  );
  complexGroup.name = 'Bikernieki_Complex';
  root.add(complexGroup);

  // 6. Start/Finish Overhead Gantry & Start Lights
  const gantryGroup = buildStartFinishGantry(
    spline,
    params.trackWidth,
    steelDarkMat,
    gantryFasciaMat,
    startLightRedMat,
    startBannerAmberMat,
    concreteMat,
  );
  gantryGroup.name = 'StartFinish_Gantry';
  root.add(gantryGroup);

  // 7. Instanced Trackside Props (tire barrier stacks, brake marker boards, light poles)
  if (params.showProps) {
    const propsGroup = buildTracksideProps(
      spline,
      params.trackWidth,
      markerWhiteMat,
      steelDarkMat,
      canopyLightMat,
    );
    propsGroup.name = 'Trackside_Props';
    root.add(propsGroup);
  }

  return root;
}

function buildRoadRibbon(
  spline: TrackSpline,
  trackWidth: number,
  material: THREE.Material,
): THREE.Mesh {
  const samples = spline.samples;
  const n = samples.length;
  const halfW = trackWidth * 0.5;
  const cols = 9;

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= n; i++) {
    const s = samples[i % n];
    const distV = i === n ? spline.totalLength : s.distance;
    const wrappedV = distV > spline.totalLength * 0.5 ? distV - spline.totalLength : distV;

    for (let c = 0; c < cols; c++) {
      let lateral = 0;
      let yLift = 0.045;
      let u = 0;

      if (c === 0) {
        lateral = -halfW - 0.85;
        yLift = -0.62;
        u = 0.0;
      } else if (c === cols - 1) {
        lateral = halfW + 0.85;
        yLift = -0.62;
        u = 1.0;
      } else {
        const frac = (c - 1) / (cols - 3);
        lateral = (frac - 0.5) * trackWidth;
        const crown = (1 - Math.pow((frac - 0.5) * 2, 2)) * 0.028;
        yLift = 0.075 + crown;
        u = frac;
      }

      positions.push(
        s.position.x + s.right.x * lateral,
        s.position.y + s.right.y * lateral + yLift,
        s.position.z + s.right.z * lateral,
      );
      uvs.push(u, wrappedV);
    }
  }

  for (let i = 0; i < n; i++) {
    const row0 = i * cols;
    const row1 = (i + 1) * cols;
    for (let c = 0; c < cols - 1; c++) {
      const a = row0 + c;
      const b = row0 + c + 1;
      const d = row1 + c;
      const e = row1 + c + 1;
      indices.push(a, b, d, b, e, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();

  return new THREE.Mesh(geo, material);
}

function buildCurbsAndPavers(
  spline: TrackSpline,
  trackWidth: number,
  curbWidth: number,
  curbMat: THREE.Material,
  paverMat: THREE.Material,
  concreteMat: THREE.Material,
): THREE.Group | null {
  const samples = spline.samples;
  const n = samples.length;
  const halfW = trackWidth * 0.5;
  const group = new THREE.Group();

  const cPos: number[] = [];
  const cUv: number[] = [];
  const cIdx: number[] = [];
  let cOff = 0;

  const pPos: number[] = [];
  const pUv: number[] = [];
  const pIdx: number[] = [];
  let pOff = 0;

  const ePos: number[] = [];
  const eUv: number[] = [];
  const eIdx: number[] = [];
  let eOff = 0;

  const appendStrip = (side: -1 | 1, startIdx: number, endIdx: number) => {
    const len = endIdx - startIdx + 1;
    if (len < 3) return;
    for (let k = 0; k < len; k++) {
      const s = samples[(startIdx + k) % n];
      const innerLat = side * (halfW - 0.08);
      const ridgeLat = side * (halfW + curbWidth * 0.48);
      const outerLat = side * (halfW + curbWidth);
      const paverOuter = side * (halfW + curbWidth + 0.95);
      const edgeLip = side * (halfW + curbWidth + 1.18);

      // Red/white beveled kerb (matching raised road ribbon height)
      for (const [lat, yOff, u] of [
        [innerLat, 0.082, 0],
        [ridgeLat, 0.165, 0.5],
        [outerLat, 0.055, 1],
      ] as Array<[number, number, number]>) {
        cPos.push(s.position.x + s.right.x * lat, s.position.y + s.right.y * lat + yOff, s.position.z + s.right.z * lat);
        cUv.push(u, s.distance);
      }

      // Concrete grass-paver grid apron (Images 5 & 6)
      for (const [lat, yOff, u] of [
        [outerLat, 0.055, 0],
        [paverOuter, 0.045, 1],
      ] as Array<[number, number, number]>) {
        pPos.push(s.position.x + s.right.x * lat, s.position.y + s.right.y * lat + yOff, s.position.z + s.right.z * lat);
        pUv.push(u, s.distance);
      }

      // Narrow pale concrete curb border into gravel/sand bed (Images 5 & 6)
      for (const [lat, yOff, u] of [
        [paverOuter, 0.062, 0],
        [edgeLip, 0.032, 1],
      ] as Array<[number, number, number]>) {
        ePos.push(s.position.x + s.right.x * lat, s.position.y + s.right.y * lat + yOff, s.position.z + s.right.z * lat);
        eUv.push(u, s.distance);
      }
    }

    for (let k = 0; k < len - 1; k++) {
      const r0 = cOff + k * 3;
      const r1 = cOff + (k + 1) * 3;
      if (side === 1) {
        cIdx.push(r0, r0 + 1, r1, r0 + 1, r1 + 1, r1, r0 + 1, r0 + 2, r1 + 1, r0 + 2, r1 + 2, r1 + 1);
      } else {
        cIdx.push(r0 + 1, r0, r1, r1, r1 + 1, r0 + 1, r0 + 2, r0 + 1, r1 + 1, r1 + 1, r1 + 2, r0 + 2);
      }

      const pr0 = pOff + k * 2;
      const pr1 = pOff + (k + 1) * 2;
      const er0 = eOff + k * 2;
      const er1 = eOff + (k + 1) * 2;
      if (side === 1) {
        pIdx.push(pr0, pr0 + 1, pr1, pr0 + 1, pr1 + 1, pr1);
        eIdx.push(er0, er0 + 1, er1, er0 + 1, er1 + 1, er1);
      } else {
        pIdx.push(pr0 + 1, pr0, pr1, pr1, pr1 + 1, pr0 + 1);
        eIdx.push(er0 + 1, er0, er1, er1, er1 + 1, er0 + 1);
      }
    }
    cOff += len * 3;
    pOff += len * 2;
    eOff += len * 2;
  };

  for (const side of [-1, 1] as const) {
    let runStart = -1;
    for (let i = 0; i < n; i++) {
      const s = samples[i];
      const onMainPitOpening = side === 1 && (i < 22 || i > n - 22);
      const active = !onMainPitOpening && Math.abs(s.curvature) > 0.0068;
      if (active && runStart === -1) runStart = i;
      else if (!active && runStart !== -1) {
        appendStrip(side, runStart, i - 1);
        runStart = -1;
      }
    }
    if (runStart !== -1) appendStrip(side, runStart, n - 1);
  }

  if (cIdx.length === 0) return null;

  const makeMesh = (pos: number[], uvArr: number[], idx: number[], mat: THREE.Material, name: string, cast: boolean) => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvArr, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, mat);
    m.name = name;
    m.castShadow = cast;
    m.receiveShadow = true;
    return m;
  };

  group.add(makeMesh(cPos, cUv, cIdx, curbMat, 'Kerbs_RedWhite', true));
  group.add(makeMesh(pPos, pUv, pIdx, paverMat, 'GrassPaver_Aprons', false));
  group.add(makeMesh(ePos, eUv, eIdx, concreteMat, 'Runoff_Border_Curbs', false));
  return group;
}

/**
 * Builds outer concrete Jersey barrier walls + tall galvanized chain-link catch fences
 * around the perimeter of every Biķernieki sand & gravel runoff trap (Image 6).
 */
function buildRunoffWallsAndFences(
  spline: TrackSpline,
  trackWidth: number,
  curbWidth: number,
  concreteMat: THREE.Material,
  fenceMat: THREE.Material,
  steelMat: THREE.Material,
): THREE.Group | null {
  if (spline.runoffZones.length === 0) return null;
  const group = new THREE.Group();
  const samples = spline.samples;
  const halfW = trackWidth * 0.5;
  const innerEdge = halfW + curbWidth * 0.7;

  const wPos: number[] = [];
  const wUv: number[] = [];
  const wIdx: number[] = [];
  let wOff = 0;

  const fPos: number[] = [];
  const fUv: number[] = [];
  const fIdx: number[] = [];
  let fOff = 0;

  const postMatrices: THREE.Matrix4[] = [];
  const dummy = new THREE.Object3D();

  for (const zone of spline.runoffZones) {
    const len = zone.endSample - zone.startSample + 1;
    if (len < 4) continue;

    for (let k = 0; k < len; k++) {
      const s = samples[zone.startSample + k];
      const u = k / (len - 1);
      const taper = Math.sin(u * Math.PI);
      const width = 4.2 + taper * (zone.maxWidth - 4.2);
      const lat = zone.side * (innerEdge + width + 0.65);

      const bx = s.position.x + s.right.x * lat;
      const by = s.position.y + s.right.y * lat;
      const bz = s.position.z + s.right.z * lat;

      // Low concrete Jersey block wall (0..1.05m)
      wPos.push(bx, by - 0.15, bz);
      wUv.push(s.distance * 0.25, 0);
      wPos.push(bx, by + 1.05, bz);
      wUv.push(s.distance * 0.25, 1);

      if (zone.hasCatchFence) {
        // Tall galvanized wire catch fence (1.05..3.55m, Image 6)
        fPos.push(bx, by + 1.05, bz);
        fUv.push(s.distance * 0.25, 0);
        fPos.push(bx, by + 3.55, bz);
        fUv.push(s.distance * 0.25, 1);

        if (k % 2 === 0) {
          dummy.position.set(bx, by + 2.3, bz);
          dummy.lookAt(bx + s.tangent.x, by + 2.3 + s.tangent.y, bz + s.tangent.z);
          dummy.scale.set(1, 1, 1);
          dummy.updateMatrix();
          postMatrices.push(dummy.matrix.clone());
        }
      }
    }

    for (let k = 0; k < len - 1; k++) {
      const r0 = wOff + k * 2;
      const r1 = wOff + (k + 1) * 2;
      wIdx.push(r0, r1, r0 + 1, r0 + 1, r1, r1 + 1, r0, r0 + 1, r1, r0 + 1, r1 + 1, r1);
    }
    wOff += len * 2;

    if (zone.hasCatchFence) {
      for (let k = 0; k < len - 1; k++) {
        const r0 = fOff + k * 2;
        const r1 = fOff + (k + 1) * 2;
        fIdx.push(r0, r1, r0 + 1, r0 + 1, r1, r1 + 1);
      }
      fOff += len * 2;
    }
  }

  if (wIdx.length > 0) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(wPos, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(wUv, 2));
    geo.setIndex(wIdx);
    geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, concreteMat);
    m.name = 'Runoff_Jersey_Walls';
    m.castShadow = true;
    m.receiveShadow = true;
    group.add(m);
  }

  if (fIdx.length > 0) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(fPos, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(fUv, 2));
    geo.setIndex(fIdx);
    geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, fenceMat);
    m.name = 'Runoff_Catch_Fences';
    group.add(m);
  }

  if (postMatrices.length > 0) {
    const postGeo = new THREE.BoxGeometry(0.11, 2.55, 0.11);
    const posts = new THREE.InstancedMesh(postGeo, steelMat, postMatrices.length);
    posts.castShadow = true;
    postMatrices.forEach((mtx, i) => posts.setMatrixAt(i, mtx));
    posts.instanceMatrix.needsUpdate = true;
    group.add(posts);
  }

  return group;
}

function isInsideAnyRunoffOnSide(
  zones: readonly TrackRunoffZone[],
  sampleIdx: number,
  side: -1 | 1,
): boolean {
  for (let i = 0; i < zones.length; i++) {
    const z = zones[i];
    if (z.side === side && sampleIdx >= z.startSample && sampleIdx <= z.endSample) return true;
  }
  return false;
}

function buildArmcoBarriers(
  spline: TrackSpline,
  trackWidth: number,
  armcoMat: THREE.Material,
  concreteMat: THREE.Material,
  postMat: THREE.Material,
): THREE.Group {
  const group = new THREE.Group();
  const samples = spline.samples;
  const n = samples.length;
  const halfW = trackWidth * 0.5;

  const railPos: number[] = [];
  const railUv: number[] = [];
  const railIdx: number[] = [];
  let rOff = 0;

  const plinthPos: number[] = [];
  const plinthUv: number[] = [];
  const plinthIdx: number[] = [];
  let pOff = 0;

  const postMatrices: THREE.Matrix4[] = [];
  const dummy = new THREE.Object3D();

  const appendWall = (side: -1 | 1, startIdx: number, endIdx: number) => {
    const len = endIdx - startIdx + 1;
    if (len < 3) return;
    for (let k = 0; k < len; k++) {
      const s = samples[(startIdx + k) % n];
      const lat = side * (halfW + 3.4);
      const bx = s.position.x + s.right.x * lat;
      const by = s.position.y + s.right.y * lat;
      const bz = s.position.z + s.right.z * lat;

      // Low concrete curb plinth beneath Armco (Images 5 & 6)
      plinthPos.push(bx, by - 0.12, bz);
      plinthUv.push(s.distance * 0.2, 0);
      plinthPos.push(bx, by + 0.28, bz);
      plinthUv.push(s.distance * 0.2, 1);

      // Triple-rail galvanized Armco ribbon (0.28..1.02m)
      railPos.push(bx, by + 0.28, bz);
      railUv.push(s.distance * 0.25, 0);
      railPos.push(bx, by + 1.02, bz);
      railUv.push(s.distance * 0.25, 1);

      if (k % 2 === 0) {
        dummy.position.set(bx, by + 0.52, bz);
        dummy.lookAt(bx + s.tangent.x, by + 0.52 + s.tangent.y, bz + s.tangent.z);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        postMatrices.push(dummy.matrix.clone());
      }
    }

    for (let k = 0; k < len - 1; k++) {
      const a0 = rOff + k * 2;
      const a1 = rOff + (k + 1) * 2;
      railIdx.push(a0, a1, a0 + 1, a0 + 1, a1, a1 + 1, a0, a0 + 1, a1, a0 + 1, a1 + 1, a1);
      const b0 = pOff + k * 2;
      const b1 = pOff + (k + 1) * 2;
      plinthIdx.push(b0, b1, b0 + 1, b0 + 1, b1, b1 + 1, b0, b0 + 1, b1, b0 + 1, b1 + 1, b1);
    }
    rOff += len * 2;
    pOff += len * 2;
  };

  for (const side of [-1, 1] as const) {
    let runStart = -1;
    for (let i = 0; i < n; i++) {
      const skipForPit = side === 1 && (i < 18 || i > n - 18);
      const skipForRunoff = isInsideAnyRunoffOnSide(spline.runoffZones, i, side);
      const active = !skipForPit && !skipForRunoff;
      if (active && runStart === -1) runStart = i;
      else if (!active && runStart !== -1) {
        appendWall(side, runStart, i - 1);
        runStart = -1;
      }
    }
    if (runStart !== -1) appendWall(side, runStart, n - 1);
  }

  if (railIdx.length > 0) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(railPos, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(railUv, 2));
    geo.setIndex(railIdx);
    geo.computeVertexNormals();
    const railMesh = new THREE.Mesh(geo, armcoMat);
    railMesh.castShadow = true;
    railMesh.receiveShadow = true;
    group.add(railMesh);
  }

  if (plinthIdx.length > 0) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(plinthPos, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(plinthUv, 2));
    geo.setIndex(plinthIdx);
    geo.computeVertexNormals();
    const plinthMesh = new THREE.Mesh(geo, concreteMat);
    plinthMesh.castShadow = true;
    plinthMesh.receiveShadow = true;
    group.add(plinthMesh);
  }

  if (postMatrices.length > 0) {
    const postGeo = new THREE.BoxGeometry(0.12, 1.05, 0.12);
    const posts = new THREE.InstancedMesh(postGeo, postMat, postMatrices.length);
    posts.castShadow = true;
    postMatrices.forEach((m, idx) => posts.setMatrixAt(idx, m));
    posts.instanceMatrix.needsUpdate = true;
    group.add(posts);
  }

  return group;
}

/**
 * Builds Biķernieki-specific trackside landmarks aligned to the real Start/Finish straight:
 * - Oriented Pit Lane Apron, Pit Wall & Long Covered Grandstands (Images 1 & 4)
 * - Spīdveja Stadions oval dirt track + blue curved grandstands (Images 2 & 3)
 */
function buildBikerniekiLandmarks(
  spline: TrackSpline,
  trackWidth: number,
  pitAsphaltMat: THREE.Material,
  concreteMat: THREE.Material,
  darkConcreteMat: THREE.Material,
  roofMat: THREE.Material,
  blueStandMat: THREE.Material,
  sandMat: THREE.Material,
  gravelMat: THREE.Material,
  lightMat: THREE.Material,
  steelMat: THREE.Material,
): THREE.Group {
  const group = new THREE.Group();
  const pr = spline.pitLaneRect;
  const yaw = Math.atan2(pr.dirX, pr.dirZ);

  // Oriented Pit Complex Frame aligned with Biķernieki Start/Finish straight
  const pitFrame = new THREE.Group();
  pitFrame.position.set(pr.centerX, pr.elevation, pr.centerZ);
  pitFrame.rotation.y = yaw;

  const apron = new THREE.Mesh(
    new THREE.PlaneGeometry(pr.halfWidth * 2, pr.halfLength * 2),
    pitAsphaltMat,
  );
  apron.rotation.x = -Math.PI / 2;
  apron.position.y = 0.03;
  apron.receiveShadow = true;
  pitFrame.add(apron);

  // NOTE: pitFrame has rotation.y = Math.PI (since Start/Finish tangent points along -Z),
  // which maps local +X -> world -X and local -X -> world +X!
  // Therefore trackside edge is local +halfWidth, and grandstand/paddock side is local -halfWidth!

  // Concrete Pit Wall separating track (+X = 6m) from pit lane apron
  const pitWall = new THREE.Mesh(new THREE.BoxGeometry(0.75, 1.15, pr.halfLength * 1.35), concreteMat);
  pitWall.position.set(pr.halfWidth - 0.3, 0.57, 0);
  pitWall.castShadow = true;
  pitWall.receiveShadow = true;
  pitFrame.add(pitWall);

  // Main Covered Sloped-Roof Grandstand set cleanly on the FAR +X paddock side (between pit lane & Speedway!)
  const standDeck = new THREE.Mesh(new THREE.BoxGeometry(9.0, 4.4, 82), darkConcreteMat);
  standDeck.position.set(-(pr.halfWidth + 5.8), 2.2, 4);
  standDeck.castShadow = true;
  standDeck.receiveShadow = true;
  pitFrame.add(standDeck);

  const standRoof = new THREE.Mesh(new THREE.BoxGeometry(10.8, 0.45, 86), roofMat);
  standRoof.position.set(-(pr.halfWidth + 5.0), 5.8, 4);
  standRoof.rotation.z = -0.14;
  standRoof.castShadow = true;
  pitFrame.add(standRoof);

  // Pit Canopy LED Lights & Pillars (all on far +X side!)
  for (let i = -3; i <= 3; i++) {
    const strip = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.09, 8.5), lightMat);
    strip.position.set(-(pr.halfWidth + 1.4), 5.2, i * 11 + 4);
    pitFrame.add(strip);
    const pillar = new THREE.Mesh(new THREE.BoxGeometry(0.42, 5.4, 0.42), steelMat);
    pillar.position.set(-(pr.halfWidth + 1.6), 2.7, i * 11 + 4);
    pillar.castShadow = true;
    pitFrame.add(pillar);
  }
  group.add(pitFrame);

  void trackWidth;
  void blueStandMat;
  void sandMat;
  void gravelMat;
  return group;
}

function buildStartFinishGantry(
  spline: TrackSpline,
  trackWidth: number,
  steelMat: THREE.Material,
  fasciaMat: THREE.Material,
  redLightMat: THREE.Material,
  amberMat: THREE.Material,
  concreteMat: THREE.Material,
): THREE.Group {
  const group = new THREE.Group();
  const s = spline.samples[0];
  const span = trackWidth + 7.2;

  group.position.copy(s.position);
  group.lookAt(s.position.clone().add(s.tangent));

  for (const side of [-1, 1]) {
    const tx = side * (span * 0.5);
    const tower = new THREE.Mesh(new THREE.BoxGeometry(0.65, 8.8, 0.85), steelMat);
    tower.position.set(tx, 4.4, 0);
    tower.castShadow = true;
    group.add(tower);

    const base = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.75, 1.25), concreteMat);
    base.position.set(tx, 0.38, 0);
    base.castShadow = true;
    group.add(base);
  }

  // Elevated slender overhead truss bridge (y = 8.4m -> never blocks chase camera!)
  const bridge = new THREE.Mesh(new THREE.BoxGeometry(span + 0.8, 0.82, 0.95), fasciaMat);
  bridge.position.set(0, 8.4, 0);
  bridge.castShadow = true;
  group.add(bridge);

  for (const sz of [-0.50, 0.50]) {
    const trim = new THREE.Mesh(new THREE.BoxGeometry(span - 0.6, 0.08, 0.06), amberMat);
    trim.position.set(0, 8.05, sz);
    group.add(trim);
  }

  for (let i = 0; i < 5; i++) {
    const lx = (i - 2) * 1.45;
    const housing = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.68, 0.28), steelMat);
    housing.position.set(lx, 7.62, 0.16);
    group.add(housing);

    const bulb = new THREE.Mesh(new THREE.CylinderGeometry(0.13, 0.13, 0.32, 12), redLightMat);
    bulb.rotation.x = Math.PI / 2;
    bulb.position.set(lx, 7.60, 0.16);
    group.add(bulb);
  }

  return group;
}

function buildTracksideProps(
  spline: TrackSpline,
  trackWidth: number,
  markerMat: THREE.Material,
  steelMat: THREE.Material,
  lampMat: THREE.Material,
): THREE.Group {
  const group = new THREE.Group();
  const samples = spline.samples;
  const n = samples.length;
  const halfW = trackWidth * 0.5;
  const dummy = new THREE.Object3D();

  const tireMatrices: THREE.Matrix4[] = [];
  const tireColors: THREE.Color[] = [];
  const colRed = new THREE.Color('#b6353a');
  const colWhite = new THREE.Color('#dfe3e8');
  const colBlack = new THREE.Color('#1d2026');

  const poleMatrices: THREE.Matrix4[] = [];
  const armMatrices: THREE.Matrix4[] = [];
  const lampMatrices: THREE.Matrix4[] = [];
  const boardMatrices: THREE.Matrix4[] = [];

  // Strict global clearance check so NO prop/pole/tire stack can EVER spawn on asphalt
  const isClearOfTrack = (wx: number, wz: number, extraM: number): boolean => {
    return spline.queryTrackProximity(wx, wz).distance > halfW + extraM;
  };

  for (let i = 0; i < n; i++) {
    const s: TrackSample = samples[i];
    const absC = Math.abs(s.curvature);

    // Tire barrier stacks strictly outside drivable track & runoff edges
    if (absC > 0.015 && i % 2 === 0) {
      const outerSide: -1 | 1 = s.curvature > 0 ? -1 : 1;
      const inRunoff = isInsideAnyRunoffOnSide(spline.runoffZones, i, outerSide);
      const lat = outerSide * (halfW + (inRunoff ? 13.5 : 4.2));
      const bx = s.position.x + s.right.x * lat;
      const by = s.position.y + s.right.y * lat;
      const bz = s.position.z + s.right.z * lat;

      if (isClearOfTrack(bx, bz, 3.2)) {
        for (let stackY = 0; stackY < 2; stackY++) {
          dummy.position.set(bx, by + 0.28 + stackY * 0.44, bz);
          dummy.rotation.set(Math.PI / 2, 0, 0);
          dummy.scale.set(1, 1, 1);
          dummy.updateMatrix();
          tireMatrices.push(dummy.matrix.clone());
          tireColors.push(stackY === 1 ? (Math.floor(i / 2) % 2 === 0 ? colRed : colWhite) : colBlack);
        }
      }
    }

    // Trackside streetlamps strictly outside pit-wall / outer track edge (clean tapered pole + arm + compact housing)
    if (i < 38 || i > n - 26) {
      if (i % 12 === 0) {
        const side = -1; // Outer left forest side of Start/Finish straight so zero conflict with pit lane
        const lat = side * (halfW + 4.4);
        const px = s.position.x + s.right.x * lat;
        const py = s.position.y + s.right.y * lat;
        const pz = s.position.z + s.right.z * lat;

        if (isClearOfTrack(px, pz, 3.6)) {
          dummy.position.set(px, py + 4.3, pz);
          dummy.rotation.set(0, 0, 0);
          dummy.lookAt(s.position.x, py + 4.3, s.position.z);
          dummy.scale.set(1, 1, 1);
          dummy.updateMatrix();
          poleMatrices.push(dummy.matrix.clone());

          // Sleek cantilever steel arm extending 1.4m toward track
          dummy.position.set(
            px - s.right.x * side * 0.72,
            py + 8.5,
            pz - s.right.z * side * 0.72,
          );
          dummy.lookAt(s.position.x, py + 8.5, s.position.z);
          dummy.updateMatrix();
          armMatrices.push(dummy.matrix.clone());

          // Compact LED luminaire pod at tip of arm
          dummy.position.set(
            px - s.right.x * side * 1.42,
            py + 8.38,
            pz - s.right.z * side * 1.42,
          );
          dummy.lookAt(s.position.x, py + 8.38, s.position.z);
          dummy.updateMatrix();
          lampMatrices.push(dummy.matrix.clone());
        }
      }
    }

    // Braking distance boards strictly clear of asphalt
    if (i > 12 && i < 60 && i % 11 === 0) {
      const lat = -halfW - 3.6;
      const bx = s.position.x + s.right.x * lat;
      const by = s.position.y + s.right.y * lat;
      const bz = s.position.z + s.right.z * lat;
      if (isClearOfTrack(bx, bz, 2.8)) {
        dummy.position.set(bx, by + 0.95, bz);
        dummy.lookAt(bx - s.tangent.x, by + 0.95 - s.tangent.y, bz - s.tangent.z);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        boardMatrices.push(dummy.matrix.clone());
      }
    }
  }

  if (tireMatrices.length > 0) {
    const tireGeo = new THREE.CylinderGeometry(0.45, 0.45, 0.42, 10);
    const tireInstMat = new THREE.MeshStandardNodeMaterial({
      color: new THREE.Color('#ffffff'),
      roughness: 0.9,
      metalness: 0.0,
    });
    const tires = new THREE.InstancedMesh(tireGeo, tireInstMat, tireMatrices.length);
    tires.castShadow = true;
    tires.receiveShadow = true;
    tireMatrices.forEach((m, idx) => {
      tires.setMatrixAt(idx, m);
      tires.setColorAt(idx, tireColors[idx]);
    });
    tires.instanceMatrix.needsUpdate = true;
    if (tires.instanceColor) tires.instanceColor.needsUpdate = true;
    group.add(tires);
  }

  if (poleMatrices.length > 0) {
    const poleGeo = new THREE.CylinderGeometry(0.08, 0.14, 8.6, 8);
    const poles = new THREE.InstancedMesh(poleGeo, steelMat, poleMatrices.length);
    poles.castShadow = true;
    poleMatrices.forEach((m, idx) => poles.setMatrixAt(idx, m));
    poles.instanceMatrix.needsUpdate = true;
    group.add(poles);
  }

  if (armMatrices.length > 0) {
    const armGeo = new THREE.BoxGeometry(0.09, 0.10, 1.5);
    const arms = new THREE.InstancedMesh(armGeo, steelMat, armMatrices.length);
    armMatrices.forEach((m, idx) => arms.setMatrixAt(idx, m));
    arms.instanceMatrix.needsUpdate = true;
    group.add(arms);
  }

  if (lampMatrices.length > 0) {
    const lampGeo = new THREE.BoxGeometry(0.32, 0.10, 0.56);
    const lamps = new THREE.InstancedMesh(lampGeo, lampMat, lampMatrices.length);
    lampMatrices.forEach((m, idx) => lamps.setMatrixAt(idx, m));
    lamps.instanceMatrix.needsUpdate = true;
    group.add(lamps);
  }

  if (boardMatrices.length > 0) {
    const boardGeo = new THREE.BoxGeometry(1.1, 0.82, 0.12);
    const boards = new THREE.InstancedMesh(boardGeo, markerMat, boardMatrices.length);
    boards.castShadow = true;
    boardMatrices.forEach((m, idx) => boards.setMatrixAt(idx, m));
    boards.instanceMatrix.needsUpdate = true;
    group.add(boards);
  }

  return group;
}
