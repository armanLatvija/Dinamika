import * as THREE from 'three/webgpu';
import { TrackParams } from '../core/types';
import { PIT_PADDOCK_BOUNDS, TrackSample, TrackSpline } from './TrackSpline';
import {
  createArmcoMaterial,
  createAsphaltMaterial,
  createConcreteMaterial,
  createCurbMaterial,
  createGravelMaterial,
  createPitAsphaltMaterial,
} from './TrackMaterials';

/**
 * Generates all procedural motorsport geometry from a closed TrackSpline:
 * - Banked Asphalt Road Ribbon (with tapered shoulder skirts)
 * - 3D Beveled FIA Red/White Apex Rumble Curbs
 * - Outer Corner Gravel Runoff Traps
 * - Continuous Armco Steel Guardrails + Instanced Support Posts
 * - Pit Lane Apron, Concrete Pit Wall & Cantilevered Pit Garage Complex
 * - Start/Finish Overhead Steel Truss Gantry with Glowing Start-Light Pods
 * - Instanced Tire Barrier Stacks, Brake Marker Boards & Trackside Light Poles
 */
export function buildTrackGeometry(
  spline: TrackSpline,
  params: TrackParams,
): THREE.Group {
  const root = new THREE.Group();
  root.name = 'TrackGeometry';

  const asphaltMat = createAsphaltMaterial();
  const pitAsphaltMat = createPitAsphaltMaterial();
  const curbMat = createCurbMaterial();
  const gravelMat = createGravelMaterial();
  const armcoMat = createArmcoMaterial();
  const concreteMat = createConcreteMaterial('#6f747d');
  const darkConcreteMat = createConcreteMaterial('#393f48');
  const steelDarkMat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#232831'),
    metalness: 0.72,
    roughness: 0.42,
    envMapIntensity: 1.0,
  });
  const gantryFasciaMat = new THREE.MeshPhysicalNodeMaterial({
    color: new THREE.Color('#13171e'),
    metalness: 0.65,
    roughness: 0.28,
    clearcoat: 0.85,
    clearcoatRoughness: 0.08,
  });
  const startLightRedMat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#ff3333'),
    emissive: new THREE.Color('#ff1a24'),
    emissiveIntensity: 3.4,
    roughness: 0.2,
  });
  const startBannerAmberMat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#ffd38a'),
    emissive: new THREE.Color('#f59e0b'),
    emissiveIntensity: 2.2,
    roughness: 0.2,
  });
  const canopyLightMat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#fff2da'),
    emissive: new THREE.Color('#ffbe6f'),
    emissiveIntensity: 2.5,
    roughness: 0.2,
  });
  const tireMat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#1b1d22'),
    metalness: 0.0,
    roughness: 0.9,
    envMapIntensity: 0.45,
  });
  const markerWhiteMat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#e2e6ed'),
    roughness: 0.55,
    metalness: 0.05,
  });

  // 1. Banked Asphalt Road Ribbon (lifted 0.04m above conformed terrain to prevent z-fighting)
  const roadMesh = buildRoadRibbon(spline, params.trackWidth, asphaltMat);
  roadMesh.name = 'Road_Asphalt';
  roadMesh.receiveShadow = true;
  roadMesh.castShadow = false;
  root.add(roadMesh);

  // 2. FIA Red/White Apex Curbs along high-curvature corners
  const curbsMesh = buildCurbs(spline, params.trackWidth, params.curbWidth, curbMat);
  if (curbsMesh) {
    curbsMesh.name = 'Track_Curbs';
    curbsMesh.castShadow = true;
    curbsMesh.receiveShadow = true;
    root.add(curbsMesh);
  }

  // 3. Gravel Runoff Traps on outer sides of braking/corner zones
  const gravelMesh = buildGravelTraps(spline, params.trackWidth, gravelMat);
  if (gravelMesh) {
    gravelMesh.name = 'Gravel_Runoffs';
    gravelMesh.receiveShadow = true;
    gravelMesh.castShadow = false;
    root.add(gravelMesh);
  }

  // 4. Armco Safety Barriers & Instanced Support Posts
  if (params.showBarriers) {
    const barrierGroup = buildArmcoBarriers(spline, params.trackWidth, armcoMat, steelDarkMat);
    barrierGroup.name = 'Safety_Barriers';
    root.add(barrierGroup);
  }

  // 5. Pit Lane, Pit Wall & Cantilevered Pit Garage Complex
  const pitGroup = buildPitComplex(
    params.trackWidth,
    pitAsphaltMat,
    concreteMat,
    darkConcreteMat,
    canopyLightMat,
    steelDarkMat,
  );
  pitGroup.name = 'Pit_Complex';
  root.add(pitGroup);

  // 6. Start/Finish Overhead Steel Truss Gantry
  const gantryGroup = buildStartFinishGantry(
    spline,
    params.trackWidth,
    steelDarkMat,
    gantryFasciaMat,
    startLightRedMat,
    startBannerAmberMat,
  );
  gantryGroup.name = 'StartFinish_Gantry';
  root.add(gantryGroup);

  // 7. Instanced Trackside Props (tire barrier stacks, brake marker boards, light poles)
  if (params.showProps) {
    const propsGroup = buildTracksideProps(
      spline,
      params.trackWidth,
      tireMat,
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
  const cols = 9; // 8 lateral segments across road + subtle skirt edges

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= n; i++) {
    const s = samples[i % n];
    // Signed distance centered on 0 so Start/Finish line is at v = 0
    const distV = i === n ? spline.totalLength : s.distance;
    const wrappedV = distV > spline.totalLength * 0.5 ? distV - spline.totalLength : distV;

    for (let c = 0; c < cols; c++) {
      let lateral = 0;
      let yLift = 0.05;
      let u = 0;

      if (c === 0) {
        // Left tapered ground skirt to hide tiny terrain seams
        lateral = -halfW - 0.55;
        yLift = -0.22;
        u = 0.0;
      } else if (c === cols - 1) {
        // Right tapered ground skirt
        lateral = halfW + 0.55;
        yLift = -0.22;
        u = 1.0;
      } else {
        const frac = (c - 1) / (cols - 3);
        lateral = (frac - 0.5) * trackWidth;
        // Subtle crown for realism (2.5cm higher at center than edge)
        const crown = (1 - Math.pow((frac - 0.5) * 2, 2)) * 0.025;
        yLift = 0.045 + crown;
        u = frac;
      }

      const px = s.position.x + s.right.x * lateral;
      const py = s.position.y + s.right.y * lateral + yLift;
      const pz = s.position.z + s.right.z * lateral;

      positions.push(px, py, pz);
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
      indices.push(a, b, d);
      indices.push(b, e, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();

  return new THREE.Mesh(geo, material);
}

function buildCurbs(
  spline: TrackSpline,
  trackWidth: number,
  curbWidth: number,
  material: THREE.Material,
): THREE.Mesh | null {
  const samples = spline.samples;
  const n = samples.length;
  const halfW = trackWidth * 0.5;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  let vertOffset = 0;

  const appendStrip = (side: -1 | 1, startIdx: number, endIdx: number) => {
    const len = endIdx - startIdx + 1;
    if (len < 3) return;
    for (let k = 0; k < len; k++) {
      const s = samples[(startIdx + k) % n];
      const innerLat = side * (halfW - 0.08);
      const outerLat = side * (halfW + curbWidth);
      const ridgeLat = side * (halfW + curbWidth * 0.48);

      const pts: Array<[number, number, number]> = [
        [innerLat, 0.055, 0],
        [ridgeLat, 0.145, 0.5],
        [outerLat, 0.02, 1],
      ];
      for (const [lat, yOff, u] of pts) {
        positions.push(
          s.position.x + s.right.x * lat,
          s.position.y + s.right.y * lat + yOff,
          s.position.z + s.right.z * lat,
        );
        uvs.push(u, s.distance);
      }
    }

    for (let k = 0; k < len - 1; k++) {
      const r0 = vertOffset + k * 3;
      const r1 = vertOffset + (k + 1) * 3;
      if (side === 1) {
        indices.push(r0, r0 + 1, r1, r0 + 1, r1 + 1, r1);
        indices.push(r0 + 1, r0 + 2, r1 + 1, r0 + 2, r1 + 2, r1 + 1);
      } else {
        indices.push(r0 + 1, r0, r1, r1, r1 + 1, r0 + 1);
        indices.push(r0 + 2, r0 + 1, r1 + 1, r1 + 1, r1 + 2, r0 + 2);
      }
    }
    vertOffset += len * 3;
  };

  for (const side of [-1, 1] as const) {
    let runStart = -1;
    for (let i = 0; i < n; i++) {
      const s = samples[i];
      // Place curbs on apexes (inner) and corner exits (outer) where curvature is notable
      const absC = Math.abs(s.curvature);
      const onMainPitOpening = side === -1 && Math.abs(s.position.x) < 6 && s.position.z > -62 && s.position.z < 58;
      const active = !onMainPitOpening && absC > 0.0072;

      if (active && runStart === -1) {
        runStart = i;
      } else if (!active && runStart !== -1) {
        appendStrip(side, runStart, i - 1);
        runStart = -1;
      }
    }
    if (runStart !== -1) {
      appendStrip(side, runStart, n - 1);
    }
  }

  if (indices.length === 0) return null;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return new THREE.Mesh(geo, material);
}

function buildGravelTraps(
  spline: TrackSpline,
  trackWidth: number,
  material: THREE.Material,
): THREE.Mesh | null {
  const samples = spline.samples;
  const n = samples.length;
  const halfW = trackWidth * 0.5;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  let vertOffset = 0;

  const appendGravel = (side: -1 | 1, startIdx: number, endIdx: number) => {
    const len = endIdx - startIdx + 1;
    if (len < 4) return;
    for (let k = 0; k < len; k++) {
      const s = samples[(startIdx + k) % n];
      const t = k / (len - 1);
      // Taper width smoothly at start and end of runoff zone
      const taper = Math.sin(t * Math.PI);
      const width = 4.5 + taper * 5.2;
      const innerLat = side * (halfW + 0.8);
      const outerLat = side * (halfW + 0.8 + width);

      positions.push(
        s.position.x + s.right.x * innerLat,
        s.position.y + s.right.y * innerLat + 0.015,
        s.position.z + s.right.z * innerLat,
      );
      uvs.push(0, s.distance);

      positions.push(
        s.position.x + s.right.x * outerLat,
        s.position.y + s.right.y * outerLat + 0.0,
        s.position.z + s.right.z * outerLat,
      );
      uvs.push(1, s.distance);
    }

    for (let k = 0; k < len - 1; k++) {
      const r0 = vertOffset + k * 2;
      const r1 = vertOffset + (k + 1) * 2;
      if (side === 1) {
        indices.push(r0, r0 + 1, r1, r0 + 1, r1 + 1, r1);
      } else {
        indices.push(r0 + 1, r0, r1, r1, r1 + 1, r0 + 1);
      }
    }
    vertOffset += len * 2;
  };

  // Outer corner gravel beds (when turning right curvature > 0 -> left side is outer)
  for (const side of [-1, 1] as const) {
    let runStart = -1;
    for (let i = 0; i < n; i++) {
      const s = samples[i];
      const isOuter = side === -1 ? s.curvature > 0.0105 : s.curvature < -0.0105;
      const nearPit = side === -1 && Math.abs(s.position.x) < 10 && s.position.z > -65 && s.position.z < 65;
      const active = isOuter && !nearPit;
      if (active && runStart === -1) runStart = i;
      else if (!active && runStart !== -1) {
        appendGravel(side, Math.max(0, runStart - 2), Math.min(n - 1, i + 2));
        runStart = -1;
      }
    }
    if (runStart !== -1) appendGravel(side, Math.max(0, runStart - 2), n - 1);
  }

  if (indices.length === 0) return null;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return new THREE.Mesh(geo, material);
}

function buildArmcoBarriers(
  spline: TrackSpline,
  trackWidth: number,
  armcoMat: THREE.Material,
  postMat: THREE.Material,
): THREE.Group {
  const group = new THREE.Group();
  const samples = spline.samples;
  const n = samples.length;
  const halfW = trackWidth * 0.5;
  const barrierPositions: number[] = [];
  const barrierUVs: number[] = [];
  const barrierIndices: number[] = [];
  let vertOffset = 0;

  const postMatrices: THREE.Matrix4[] = [];
  const dummy = new THREE.Object3D();

  const appendWall = (side: -1 | 1, startIdx: number, endIdx: number) => {
    const len = endIdx - startIdx + 1;
    if (len < 3) return;
    for (let k = 0; k < len; k++) {
      const s = samples[(startIdx + k) % n];
      // Push Armco outward where there's a gravel runoff trap
      const isOuterCorner = side === -1 ? s.curvature > 0.0105 : s.curvature < -0.0105;
      const offsetDist = halfW + (isOuterCorner ? 8.2 : 3.2);
      const lat = side * offsetDist;

      const bx = s.position.x + s.right.x * lat;
      const by = s.position.y + s.right.y * lat;
      const bz = s.position.z + s.right.z * lat;

      // Double-sided thin vertical ribbon (bottom y=0.35, top y=0.98)
      barrierPositions.push(bx, by + 0.34, bz);
      barrierUVs.push(s.distance * 0.25, 0);
      barrierPositions.push(bx, by + 0.96, bz);
      barrierUVs.push(s.distance * 0.25, 1);

      // Support post every 2 samples (~6.5m)
      if (k % 2 === 0) {
        dummy.position.set(bx, by + 0.48, bz);
        dummy.lookAt(bx + s.tangent.x, by + 0.48 + s.tangent.y, bz + s.tangent.z);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        postMatrices.push(dummy.matrix.clone());
      }
    }

    for (let k = 0; k < len - 1; k++) {
      const r0 = vertOffset + k * 2;
      const r1 = vertOffset + (k + 1) * 2;
      // Front & back faces so guardrail is visible from both track and hills
      barrierIndices.push(r0, r1, r0 + 1, r0 + 1, r1, r1 + 1);
      barrierIndices.push(r0, r0 + 1, r1, r0 + 1, r1 + 1, r1);
    }
    vertOffset += len * 2;
  };

  for (const side of [-1, 1] as const) {
    let runStart = -1;
    for (let i = 0; i < n; i++) {
      const s = samples[i];
      // Leave opening on left side of Start/Finish straight for the Pit Wall & Pit Lane
      const skipForPit = side === -1 && Math.abs(s.position.x) < 10 && s.position.z > -58 && s.position.z < 54;
      if (!skipForPit && runStart === -1) runStart = i;
      else if (skipForPit && runStart !== -1) {
        appendWall(side, runStart, i - 1);
        runStart = -1;
      }
    }
    if (runStart !== -1) appendWall(side, runStart, n - 1);
  }

  if (barrierIndices.length > 0) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(barrierPositions, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(barrierUVs, 2));
    geo.setIndex(barrierIndices);
    geo.computeVertexNormals();
    const railMesh = new THREE.Mesh(geo, armcoMat);
    railMesh.castShadow = true;
    railMesh.receiveShadow = true;
    group.add(railMesh);
  }

  if (postMatrices.length > 0) {
    const postGeo = new THREE.BoxGeometry(0.14, 1.02, 0.14);
    const posts = new THREE.InstancedMesh(postGeo, postMat, postMatrices.length);
    posts.castShadow = true;
    posts.receiveShadow = true;
    postMatrices.forEach((m, idx) => posts.setMatrixAt(idx, m));
    posts.instanceMatrix.needsUpdate = true;
    group.add(posts);
  }

  return group;
}

function buildPitComplex(
  trackWidth: number,
  asphaltMat: THREE.Material,
  concreteMat: THREE.Material,
  darkConcreteMat: THREE.Material,
  lightMat: THREE.Material,
  steelMat: THREE.Material,
): THREE.Group {
  const group = new THREE.Group();
  const halfW = trackWidth * 0.5;
  const wallX = -halfW - 1.1;

  // Flat pit-lane tarmac apron on the left of the main straight
  const apronW = Math.abs(PIT_PADDOCK_BOUNDS.minX) - halfW + 1.5;
  const apronGeo = new THREE.PlaneGeometry(apronW, 108);
  apronGeo.rotateX(-Math.PI / 2);
  const apron = new THREE.Mesh(apronGeo, asphaltMat);
  apron.position.set(-halfW - apronW * 0.5 + 0.8, 0.03, -2);
  apron.receiveShadow = true;
  group.add(apron);

  // Concrete Pit Wall separating track from pit lane (with pit entry/exit openings)
  const pitWall = new THREE.Mesh(new THREE.BoxGeometry(0.75, 1.12, 74), concreteMat);
  pitWall.position.set(wallX, 0.56, -2);
  pitWall.castShadow = true;
  pitWall.receiveShadow = true;
  group.add(pitWall);

  // Pit wall debris catch-fence rail posts
  const fenceBar = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.12, 74), steelMat);
  fenceBar.position.set(wallX, 1.75, -2);
  fenceBar.castShadow = true;
  group.add(fenceBar);

  // Main Pit Garage Building & Cantilevered Canopy
  const garageX = -26.5;
  const garageBackWall = new THREE.Mesh(new THREE.BoxGeometry(10.5, 5.4, 72), darkConcreteMat);
  garageBackWall.position.set(garageX - 5.2, 2.7, -2);
  garageBackWall.castShadow = true;
  garageBackWall.receiveShadow = true;
  group.add(garageBackWall);

  // Cantilevered canopy overhang facing the pit lane
  const canopyRoof = new THREE.Mesh(new THREE.BoxGeometry(9.2, 0.6, 76), concreteMat);
  canopyRoof.position.set(garageX + 2.2, 4.95, -2);
  canopyRoof.castShadow = true;
  canopyRoof.receiveShadow = true;
  group.add(canopyRoof);

  // Subtle Race Control upper terrace
  const controlBox = new THREE.Mesh(new THREE.BoxGeometry(6.8, 3.2, 18), darkConcreteMat);
  controlBox.position.set(garageX - 1.5, 7.0, 4);
  controlBox.castShadow = true;
  controlBox.receiveShadow = true;
  group.add(controlBox);

  const controlGlass = new THREE.Mesh(
    new THREE.BoxGeometry(0.18, 1.8, 16.5),
    new THREE.MeshPhysicalNodeMaterial({
      color: new THREE.Color('#0c1522'),
      metalness: 0.9,
      roughness: 0.06,
      clearcoat: 1.0,
      envMapIntensity: 1.4,
    }),
  );
  controlGlass.position.set(garageX + 1.9, 7.1, 4);
  group.add(controlGlass);

  // Bay divider pillars & glowing overhead LED strips
  for (let i = 0; i < 6; i++) {
    const pz = -32 + i * 12;
    const pillar = new THREE.Mesh(new THREE.BoxGeometry(0.65, 4.7, 0.65), steelMat);
    pillar.position.set(garageX + 4.4, 2.35, pz);
    pillar.castShadow = true;
    group.add(pillar);

    if (i < 5) {
      const strip = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.09, 9.2), lightMat);
      strip.position.set(garageX + 3.2, 4.6, pz + 6);
      group.add(strip);
    }
  }

  return group;
}

function buildStartFinishGantry(
  spline: TrackSpline,
  trackWidth: number,
  steelMat: THREE.Material,
  fasciaMat: THREE.Material,
  redLightMat: THREE.Material,
  amberMat: THREE.Material,
): THREE.Group {
  const group = new THREE.Group();
  const s = spline.samples[0]; // right at Start/Finish line (z ≈ 0)
  const span = trackWidth + 5.2;

  group.position.copy(s.position);
  const lookTarget = s.position.clone().add(s.tangent);
  group.lookAt(lookTarget);

  // Left & Right steel lattice towers
  for (const side of [-1, 1]) {
    const tx = side * (span * 0.5);
    const tower = new THREE.Mesh(new THREE.BoxGeometry(1.15, 7.8, 1.45), steelMat);
    tower.position.set(tx, 3.9, 0);
    tower.castShadow = true;
    tower.receiveShadow = true;
    group.add(tower);

    // Concrete plinth base
    const base = new THREE.Mesh(new THREE.BoxGeometry(1.65, 1.0, 1.95), createConcreteMaterial('#585e68'));
    base.position.set(tx, 0.5, 0);
    base.castShadow = true;
    group.add(base);
  }

  // Main overhead truss bridge & glossy dark fascia
  const bridge = new THREE.Mesh(new THREE.BoxGeometry(span + 1.2, 1.55, 1.85), fasciaMat);
  bridge.position.set(0, 7.1, 0);
  bridge.castShadow = true;
  bridge.receiveShadow = true;
  group.add(bridge);

  // Glowing amber Dinamika accent trim strips (front & back)
  for (const sz of [-0.96, 0.96]) {
    const trim = new THREE.Mesh(new THREE.BoxGeometry(span - 0.8, 0.12, 0.08), amberMat);
    trim.position.set(0, 6.52, sz);
    group.add(trim);
  }

  // 5 FIA Red Start-Light Pods hanging under the gantry facing the grid
  for (let i = 0; i < 5; i++) {
    const lx = (i - 2) * 1.45;
    const housing = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.85, 0.36), steelMat);
    housing.position.set(lx, 5.95, 0.2);
    housing.castShadow = true;
    group.add(housing);

    const bulb = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.16, 0.4, 16), redLightMat);
    bulb.rotation.x = Math.PI / 2;
    bulb.position.set(lx, 5.92, 0.2);
    group.add(bulb);
  }

  return group;
}

function buildTracksideProps(
  spline: TrackSpline,
  trackWidth: number,
  tireMat: THREE.Material,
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
  const colRed = new THREE.Color('#c82329');
  const colWhite = new THREE.Color('#e2e6ed');
  const colBlack = new THREE.Color('#1f2228');

  const poleMatrices: THREE.Matrix4[] = [];
  const lampMatrices: THREE.Matrix4[] = [];
  const boardMatrices: THREE.Matrix4[] = [];

  for (let i = 0; i < n; i++) {
    const s: TrackSample = samples[i];

    // Tire barrier stacks in sharp outer corner zones
    const absC = Math.abs(s.curvature);
    if (absC > 0.014 && i % 2 === 0) {
      const outerSide = s.curvature > 0 ? -1 : 1;
      const lat = outerSide * (halfW + 7.4);
      const bx = s.position.x + s.right.x * lat;
      const by = s.position.y + s.right.y * lat;
      const bz = s.position.z + s.right.z * lat;

      for (let stackY = 0; stackY < 2; stackY++) {
        dummy.position.set(bx, by + 0.3 + stackY * 0.48, bz);
        dummy.rotation.set(Math.PI / 2, 0, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        tireMatrices.push(dummy.matrix.clone());
        tireColors.push(
          stackY === 1
            ? (Math.floor(i / 2) % 2 === 0 ? colRed : colWhite)
            : colBlack,
        );
      }
    }

    // Trackside light poles around main straight & pit paddock + Turn 1
    if (i % 16 === 0) {
      const side = (i < 40 || i > n - 30) ? 1 : -1;
      const lat = side * (halfW + 5.8);
      const px = s.position.x + s.right.x * lat;
      const py = s.position.y + s.right.y * lat;
      const pz = s.position.z + s.right.z * lat;

      dummy.position.set(px, py + 4.2, pz);
      dummy.rotation.set(0, 0, 0);
      dummy.lookAt(s.position.x, py + 4.2, s.position.z);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      poleMatrices.push(dummy.matrix.clone());

      // Glowing LED fixture head extending toward the track
      dummy.position.set(
        px - s.right.x * side * 1.1,
        py + 8.3,
        pz - s.right.z * side * 1.1,
      );
      dummy.updateMatrix();
      lampMatrices.push(dummy.matrix.clone());
    }

    // Braking distance boards on Turn 1 entry (left side approaching Turn 1)
    if (i > 12 && i < 42 && i % 9 === 0) {
      const lat = -halfW - 2.6;
      const bx = s.position.x + s.right.x * lat;
      const by = s.position.y + s.right.y * lat;
      const bz = s.position.z + s.right.z * lat;
      dummy.position.set(bx, by + 0.95, bz);
      dummy.lookAt(bx - s.tangent.x, by + 0.95 - s.tangent.y, bz - s.tangent.z);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      boardMatrices.push(dummy.matrix.clone());
    }
  }

  if (tireMatrices.length > 0) {
    const tireGeo = new THREE.CylinderGeometry(0.46, 0.46, 0.42, 12);
    const tireInstMat = new THREE.MeshStandardNodeMaterial({
      color: new THREE.Color('#ffffff'),
      roughness: 0.88,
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
  void tireMat;

  if (poleMatrices.length > 0) {
    const poleGeo = new THREE.CylinderGeometry(0.11, 0.17, 8.4, 8);
    const poles = new THREE.InstancedMesh(poleGeo, steelMat, poleMatrices.length);
    poles.castShadow = true;
    poleMatrices.forEach((m, idx) => poles.setMatrixAt(idx, m));
    poles.instanceMatrix.needsUpdate = true;
    group.add(poles);
  }

  if (lampMatrices.length > 0) {
    const lampGeo = new THREE.BoxGeometry(0.75, 0.16, 1.85);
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
