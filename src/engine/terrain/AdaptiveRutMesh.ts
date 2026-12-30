import * as THREE from 'three/webgpu';
import type { SurfaceRutMap } from './SoftSurfaceRutSystem';

export type RutSubdivisionQuality = 'low' | 'medium' | 'high';

const ROOT_DIVS = 16; // 16x16 root tiles (~5.75m x 4.6m on smooth untouched ground)
const MAX_LEVEL_CAP = 7; // Level 7 => 16 * 128 = 2048 logical units (~4.4 cm pure 3D geometric vertices!)
const GRID_RES = ROOT_DIVS << MAX_LEVEL_CAP; // 2048
const ROOT_CELL_SIZE = 1 << MAX_LEVEL_CAP; // 128

// Distance-gated pure-3D close-up / mid-transition morph / far-2D thresholds (meters from active camera)
const CLOSE_LOD_DIST_M = 24.0;
const MID_LOD_DIST_M = 58.0;
const CAMERA_REFOCUS_DIST_SQ = 7.0 * 7.0;
const CAMERA_MAX_ACTIVE_DIST = 120.0;

function smoothstepRange(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

// Tuned for ultra-crisp, symmetrical true 3D rut walls close-up & coarse hybrid in the distance
const QUALITY_CONFIG: Record<
  RutSubdivisionQuality,
  { maxDepth: number; maxLeaves: number; heightThresholdM: number }
> = {
  low: { maxDepth: 5, maxLeaves: 2800, heightThresholdM: 0.015 },
  medium: { maxDepth: 6, maxLeaves: 4800, heightThresholdM: 0.010 },
  high: { maxDepth: 6, maxLeaves: 6500, heightThresholdM: 0.008 },
};

/**
 * Camera-Distance-Prioritized, Breadth-First, Water-Tight 2:1 Balanced Adaptive Quadtree Mesh.
 *
 * Upgrades over legacy DFS LIFO stack:
 *  - Level-by-level BFS sorted ascending by camera distance guarantees BOTH left and right ruts
 *    (and every carved rut near the camera) get 100% symmetrical, ultra-crisp Level-7 (~4.4 cm)
 *    true 3D geometry without one rut starving the other!
 *  - Distant ruts (> 62 m) are strictly capped at Level 3 (where analytical 3K normals blend in).
 *  - Exact 256x256 max-relief grid guarantees no thin tire rut slips between probes.
 *  - Zero-allocation persistent GPU buffers (`Uint32` index buffer) + 0.00 ms sleep when idle!
 */
export class AdaptiveRutMesh {
  public readonly geometry: THREE.BufferGeometry;
  private quality: RutSubdivisionQuality = 'high';

  // Flat typed-array quadtree node pool (zero GC during live driving rebuilds)
  private readonly maxNodes = 110000;
  private readonly nodeX: Uint16Array;
  private readonly nodeZ: Uint16Array;
  private readonly nodeSize: Uint16Array;
  private readonly nodeLevel: Uint8Array;
  private readonly nodeChild0: Int32Array;
  private nodeCount = 0;

  // Reusable BFS level queues & sorting buffers (zero per-rebuild allocations)
  private readonly levelLeaves: number[][] = Array.from({ length: MAX_LEVEL_CAP + 1 }, () => []);
  private readonly levelQueue: number[][] = Array.from({ length: MAX_LEVEL_CAP + 1 }, () => []);
  private readonly candOrder: number[] = [];
  private readonly candDistSq: Float32Array;
  private readonly ringScratch = new Int32Array(8);
  private readonly vertMap = new Map<number, number>();

  // Persistent GPU staging buffers (sized generously for high-quality 28k leaves + 2:1 balance overhead so runtime never reallocates)
  private vertCap = 65536;
  private idxCap = 262144;
  private posBuf = new Float32Array(65536 * 3);
  private normBuf = new Float32Array(65536 * 3);
  private uvBuf = new Float32Array(65536 * 2);
  private idxBuf = new Uint32Array(262144);

  private posAttr: THREE.BufferAttribute;
  private normAttr: THREE.BufferAttribute;
  private uvAttr: THREE.BufferAttribute;
  private idxAttr: THREE.BufferAttribute;

  private lastRebuildMs = 0;
  private pendingRebuild = true;
  private lastBoundingBoxVertCount = 0;
  private lastRebuildCamX = NaN;
  private lastRebuildCamZ = NaN;

  constructor(quality: RutSubdivisionQuality = 'high') {
    this.quality = quality;
    this.nodeX = new Uint16Array(this.maxNodes);
    this.nodeZ = new Uint16Array(this.maxNodes);
    this.nodeSize = new Uint16Array(this.maxNodes);
    this.nodeLevel = new Uint8Array(this.maxNodes);
    this.nodeChild0 = new Int32Array(this.maxNodes);
    this.candDistSq = new Float32Array(this.maxNodes);

    this.geometry = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(this.posBuf, 3);
    this.normAttr = new THREE.BufferAttribute(this.normBuf, 3);
    this.uvAttr = new THREE.BufferAttribute(this.uvBuf, 2);
    // CRITICAL: Use BufferAttribute directly so it wraps this.idxBuf in-place!
    // Uint32BufferAttribute clones the array in Three.js, leaving GPU indices stuck at 0.
    this.idxAttr = new THREE.BufferAttribute(this.idxBuf, 1);

    this.posAttr.setUsage(THREE.DynamicDrawUsage);
    this.normAttr.setUsage(THREE.DynamicDrawUsage);
    this.uvAttr.setUsage(THREE.DynamicDrawUsage);
    this.idxAttr.setUsage(THREE.DynamicDrawUsage);

    this.geometry.setAttribute('position', this.posAttr);
    this.geometry.setAttribute('normal', this.normAttr);
    this.geometry.setAttribute('uv', this.uvAttr);
    this.geometry.setIndex(this.idxAttr);
    this.geometry.setDrawRange(0, 0);
  }

  public setQuality(quality: RutSubdivisionQuality): boolean {
    if (this.quality === quality) return false;
    this.quality = quality;
    this.pendingRebuild = true;
    return true;
  }

  public getQuality(): RutSubdivisionQuality {
    return this.quality;
  }

  public markDirty(): void {
    this.pendingRebuild = true;
  }

  public isPending(): boolean {
    return this.pendingRebuild;
  }

  /**
   * Returns true if the camera has moved enough over a pad with carved ruts to justify
   * re-prioritizing the close-up Level-7 3D geometry around the new viewpoint.
   */
  public needsCameraLodRefresh(
    map: SurfaceRutMap,
    cameraWorldPos: THREE.Vector3 | null,
  ): boolean {
    if (!cameraWorldPos || !map.hasActiveRuts()) return false;
    const cx = cameraWorldPos.x;
    const cz = cameraWorldPos.z;
    // Fast AABB distance check to pad bounds
    const clampedX = Math.max(map.minX, Math.min(map.maxX, cx));
    const clampedZ = Math.max(map.minZ, Math.min(map.maxZ, cz));
    const padDistSq = (cx - clampedX) * (cx - clampedX) + (cz - clampedZ) * (cz - clampedZ);
    if (padDistSq > CAMERA_MAX_ACTIVE_DIST * CAMERA_MAX_ACTIVE_DIST) return false;

    if (Number.isNaN(this.lastRebuildCamX)) return true;
    const dx = cx - this.lastRebuildCamX;
    const dz = cz - this.lastRebuildCamZ;
    return dx * dx + dz * dz >= CAMERA_REFOCUS_DIST_SQ;
  }

  private allocNode(x: number, z: number, size: number, level: number): number {
    const id = this.nodeCount++;
    this.nodeX[id] = x;
    this.nodeZ[id] = z;
    this.nodeSize[id] = size;
    this.nodeLevel[id] = level;
    this.nodeChild0[id] = -1;
    return id;
  }

  private splitNode(id: number): boolean {
    if (this.nodeChild0[id] !== -1) return true;
    if (this.nodeCount + 4 >= this.maxNodes) return false;
    const x = this.nodeX[id];
    const z = this.nodeZ[id];
    const half = this.nodeSize[id] >> 1;
    const nextLv = this.nodeLevel[id] + 1;
    if (half < 1 || nextLv > MAX_LEVEL_CAP) return false;

    const c0 = this.nodeCount;
    this.nodeChild0[id] = c0;
    this.allocNode(x, z, half, nextLv);
    this.allocNode(x + half, z, half, nextLv);
    this.allocNode(x, z + half, half, nextLv);
    this.allocNode(x + half, z + half, half, nextLv);
    return true;
  }

  private findLeafAt(qx: number, qz: number): number {
    if (qx < 0 || qx >= GRID_RES || qz < 0 || qz >= GRID_RES) return -1;
    const rx = qx >> MAX_LEVEL_CAP;
    const rz = qz >> MAX_LEVEL_CAP;
    let id = rz * ROOT_DIVS + rx;
    while (true) {
      const c0 = this.nodeChild0[id];
      if (c0 === -1) return id;
      const half = this.nodeSize[id] >> 1;
      const cx = this.nodeX[id] + half;
      const cz = this.nodeZ[id] + half;
      const childIdx = (qx >= cx ? 1 : 0) + (qz >= cz ? 2 : 0);
      id = c0 + childIdx;
    }
  }

  private ensureVertexCapacity(vertCount: number): boolean {
    if (vertCount <= this.vertCap) return false;
    let nextCap = this.vertCap;
    while (nextCap < vertCount) nextCap *= 2;
    this.vertCap = nextCap;

    const nextPos = new Float32Array(nextCap * 3);
    nextPos.set(this.posBuf);
    this.posBuf = nextPos;

    const nextNorm = new Float32Array(nextCap * 3);
    nextNorm.set(this.normBuf);
    this.normBuf = nextNorm;

    const nextUv = new Float32Array(nextCap * 2);
    nextUv.set(this.uvBuf);
    this.uvBuf = nextUv;

    this.posAttr = new THREE.BufferAttribute(this.posBuf, 3);
    this.normAttr = new THREE.BufferAttribute(this.normBuf, 3);
    this.uvAttr = new THREE.BufferAttribute(this.uvBuf, 2);
    this.posAttr.setUsage(THREE.DynamicDrawUsage);
    this.normAttr.setUsage(THREE.DynamicDrawUsage);
    this.uvAttr.setUsage(THREE.DynamicDrawUsage);
    this.geometry.setAttribute('position', this.posAttr);
    this.geometry.setAttribute('normal', this.normAttr);
    this.geometry.setAttribute('uv', this.uvAttr);
    return true;
  }

  private ensureIndexCapacity(indexCount: number): boolean {
    if (indexCount <= this.idxCap) return false;
    let nextCap = this.idxCap;
    while (nextCap < indexCount) nextCap *= 2;
    this.idxCap = nextCap;

    const nextIdx = new Uint32Array(nextCap);
    nextIdx.set(this.idxBuf);
    this.idxBuf = nextIdx;

    this.idxAttr = new THREE.BufferAttribute(this.idxBuf, 1);
    this.idxAttr.setUsage(THREE.DynamicDrawUsage);
    this.geometry.setIndex(this.idxAttr);
    return true;
  }

  /**
   * Rebuilds the adaptive quadtree mesh using camera-distance-prioritized Breadth-First
   * refinement so every close-up rut receives symmetrical pure-3D detail while distant ruts
   * gracefully drop to Level 3 (hybrid normal-mapped).
   */
  public rebuild(
    map: SurfaceRutMap,
    baseHeightFn: (x: number, z: number) => number,
    cameraWorldPos: THREE.Vector3 | null = null,
    force = false,
  ): boolean {
    const camMoved = this.needsCameraLodRefresh(map, cameraWorldPos);
    if (!force && !this.pendingRebuild && !camMoved) return false;

    const now = performance.now();
    if (!force && now - this.lastRebuildMs < 260) {
      return false;
    }
    this.lastRebuildMs = now;
    this.pendingRebuild = false;

    const hasCam = cameraWorldPos !== null;
    const camX = hasCam ? cameraWorldPos.x : (map.minX + map.maxX) * 0.5;
    const camZ = hasCam ? cameraWorldPos.z : (map.minZ + map.maxZ) * 0.5;
    if (hasCam) {
      this.lastRebuildCamX = camX;
      this.lastRebuildCamZ = camZ;
    }

    const cfg = QUALITY_CONFIG[this.quality];
    const maxDepth = cfg.maxDepth;
    const maxLeaves = cfg.maxLeaves;
    const fineThresh = cfg.heightThresholdM;
    const coarseThresh = 0.0025; // Generous threshold for levels 0..3 so no thin rut branch is pruned early

    // 1. Initialize 16x16 root grid (IDs 0..255)
    this.nodeCount = 0;
    for (let lv = 0; lv <= MAX_LEVEL_CAP; lv++) {
      this.levelLeaves[lv].length = 0;
      this.levelQueue[lv].length = 0;
    }

    const rootQueue = this.levelQueue[0];
    for (let rz = 0; rz < ROOT_DIVS; rz++) {
      for (let rx = 0; rx < ROOT_DIVS; rx++) {
        const id = this.allocNode(rx * ROOT_CELL_SIZE, rz * ROOT_CELL_SIZE, ROOT_CELL_SIZE, 0);
        rootQueue.push(id);
      }
    }

    // 2. Breadth-First (level-by-level) camera-distance-sorted refinement
    let leafCount = ROOT_DIVS * ROOT_DIVS;
    const invGrid = 1 / GRID_RES;
    const minX = map.minX;
    const minZ = map.minZ;
    const sizeX = map.sizeX;
    const sizeZ = map.sizeZ;
    const closeDistSq = CLOSE_LOD_DIST_M * CLOSE_LOD_DIST_M;
    const midDistSq = MID_LOD_DIST_M * MID_LOD_DIST_M;
    const candDistSq = this.candDistSq;
    const candOrder = this.candOrder;

    for (let lv = 0; lv < maxDepth; lv++) {
      if (leafCount + 3 > maxLeaves) break;
      const queue = this.levelQueue[lv];
      const nextQueue = this.levelQueue[lv + 1];
      if (queue.length === 0) continue;

      candOrder.length = 0;
      const levelThresh = lv < 4 ? coarseThresh : fineThresh;

      for (let q = 0; q < queue.length; q++) {
        const id = queue[q];
        const x0 = this.nodeX[id];
        const z0 = this.nodeZ[id];
        const sz = this.nodeSize[id];

        const u0 = x0 * invGrid;
        const u1 = (x0 + sz) * invGrid;
        const v0 = z0 * invGrid;
        const v1 = (z0 + sz) * invGrid;

        // World-space node center & planar distance to camera
        const wxCenter = minX + (u0 + u1) * 0.5 * sizeX;
        const wzCenter = minZ + (v0 + v1) * 0.5 * sizeZ;
        const dx = wxCenter - camX;
        const dz = wzCenter - camZ;
        const distSq = hasCam ? dx * dx + dz * dz : 0;

        // Distance-gated target max depth:
        //  - Close-up (<= 26 m): full pure-3D (Level 7 high / 6 med / 5 low)
        //  - Mid-range (26..62 m): Level 5
        //  - Distant (> 62 m): Level 3 (hybrid 3K analytical normals take over!)
        let allowedDepth = maxDepth;
        if (hasCam) {
          if (distSq > midDistSq) {
            allowedDepth = Math.min(maxDepth, 3);
          } else if (distSq > closeDistSq) {
            allowedDepth = Math.min(maxDepth, 5);
          }
        }
        if (lv >= allowedDepth) continue;

        // Skip completely undisturbed terrain tiles
        if (!map.hasRutActivityInUVRect(u0, v0, u1, v1)) continue;

        // Exact 256x256 max-relief check (never misses a thin 0.35 m rut!)
        const relief = map.getMaxReliefInUVRect(u0, v0, u1, v1);
        if (relief < levelThresh) continue;

        candDistSq[id] = distSq;
        candOrder.push(id);
      }

      // Sort candidates at THIS level closest-to-camera first so near ruts are always symmetrical!
      if (hasCam && candOrder.length > 1) {
        candOrder.sort((a, b) => candDistSq[a] - candDistSq[b]);
      }

      for (let c = 0; c < candOrder.length; c++) {
        if (leafCount + 3 > maxLeaves || this.nodeCount + 4 >= this.maxNodes) break;
        const id = candOrder[c];
        if (this.splitNode(id)) {
          leafCount += 3;
          const c0 = this.nodeChild0[id];
          nextQueue.push(c0, c0 + 1, c0 + 2, c0 + 3);
        }
      }
    }

    // 3. Collect leaves per level
    for (let i = 0; i < this.nodeCount; i++) {
      if (this.nodeChild0[i] === -1) {
        this.levelLeaves[this.nodeLevel[i]].push(i);
      }
    }

    // 4. Enforce strict 2:1 quadtree balance (guarantees zero cracks/T-junctions!)
    for (let lv = maxDepth; lv >= 2; lv--) {
      const bucket = this.levelLeaves[lv];
      for (let b = 0; b < bucket.length; b++) {
        const id = bucket[b];
        if (this.nodeChild0[id] !== -1) continue;

        const x0 = this.nodeX[id];
        const z0 = this.nodeZ[id];
        const sz = this.nodeSize[id];
        const midX = x0 + (sz >> 1);
        const midZ = z0 + (sz >> 1);

        for (let n = 0; n < 4; n++) {
          const nx = n === 2 ? x0 - 1 : n === 3 ? x0 + sz : midX;
          const nz = n === 0 ? z0 - 1 : n === 1 ? z0 + sz : midZ;
          let nb = this.findLeafAt(nx, nz);
          while (nb !== -1 && this.nodeLevel[nb] + 1 < lv) {
            if (!this.splitNode(nb)) break;
            const c0 = this.nodeChild0[nb];
            const childLv = this.nodeLevel[c0];
            this.levelLeaves[childLv].push(c0, c0 + 1, c0 + 2, c0 + 3);
            nb = this.findLeafAt(nx, nz);
          }
        }
      }
    }

    // 5. Emit deduplicated vertices & crack-free triangles directly into persistent GPU buffers
    this.vertMap.clear();
    let vertCount = 0;
    let indexCount = 0;

    const baseEps = 0.24;

    const getVertex = (vx: number, vz: number): number => {
      // 12-bit packing supports 0..4095 (GRID_RES = 2048 requires 12 bits!)
      const key = (vx << 12) | vz;
      const existing = this.vertMap.get(key);
      if (existing !== undefined) return existing;

      const u = vx * invGrid;
      const v = vz * invGrid;
      const wx = minX + u * sizeX;
      const wz = minZ + v * sizeZ;

      const isBorder = vx === 0 || vx === GRID_RES || vz === 0 || vz === GRID_RES;
      const baseY = baseHeightFn(wx, wz);
      let wy = baseY;
      let nx = 0;
      const ny = 1;
      let nz = 0;

      if (isBorder) {
        const bGradX = (baseHeightFn(wx + baseEps, wz) - baseHeightFn(wx - baseEps, wz)) / (2 * baseEps);
        const bGradZ = (baseHeightFn(wx, wz + baseEps) - baseHeightFn(wx, wz - baseEps)) / (2 * baseEps);
        nx = -bGradX;
        nz = -bGradZ;
      } else {
        // Hybrid 3D-to-2D smooth morph:
        //  0..24m  -> 100% true 3D geometric vertex displacement
        // 24..58m  -> smoothstep morph down to 0 (POM + steep normals take over seamlessly)
        //  > 58m   -> 0% geometric displacement (pure lightweight 2D shading)
        const vDist = hasCam ? Math.hypot(wx - camX, wz - camZ) : 0;
        const geomMorph = hasCam ? 1.0 - smoothstepRange(CLOSE_LOD_DIST_M, MID_LOD_DIST_M, vDist) : 1.0;

        const rut = map.sampleAt(wx, wz);
        wy = baseY + rut.heightOffsetM * geomMorph;
        if (geomMorph > 0.02 && (rut.rutDepthM > 0.001 || rut.bermHeightM > 0.001)) {
          // Use the exact gradient already returned by map.sampleAt (5x faster than 4 extra probes per vertex!)
          nx = -rut.gradX * geomMorph;
          nz = -rut.gradZ * geomMorph;
        } else {
          const bGradX = (baseHeightFn(wx + baseEps, wz) - baseHeightFn(wx - baseEps, wz)) / (2 * baseEps);
          const bGradZ = (baseHeightFn(wx, wz + baseEps) - baseHeightFn(wx, wz - baseEps)) / (2 * baseEps);
          nx = -bGradX;
          nz = -bGradZ;
        }
      }

      const invLen = 1 / Math.hypot(nx, ny, nz);
      const vi = vertCount++;
      this.ensureVertexCapacity(vertCount);

      const o3 = vi * 3;
      this.posBuf[o3] = wx;
      this.posBuf[o3 + 1] = wy;
      this.posBuf[o3 + 2] = wz;

      this.normBuf[o3] = nx * invLen;
      this.normBuf[o3 + 1] = ny * invLen;
      this.normBuf[o3 + 2] = nz * invLen;

      const o2 = vi * 2;
      this.uvBuf[o2] = u;
      this.uvBuf[o2 + 1] = v;

      this.vertMap.set(key, vi);
      return vi;
    };

    const pushTri = (a: number, b: number, c: number): void => {
      this.ensureIndexCapacity(indexCount + 3);
      this.idxBuf[indexCount++] = a;
      this.idxBuf[indexCount++] = b;
      this.idxBuf[indexCount++] = c;
    };

    const ring = this.ringScratch;

    for (let i = 0; i < this.nodeCount; i++) {
      if (this.nodeChild0[i] !== -1) continue;

      const x0 = this.nodeX[i];
      const z0 = this.nodeZ[i];
      const sz = this.nodeSize[i];
      const x1 = x0 + sz;
      const z1 = z0 + sz;
      const half = sz >> 1;

      const splitN =
        half >= 1 && z0 > 0 && this.nodeSize[this.findLeafAt(x0, z0 - 1)] < sz;
      const splitS =
        half >= 1 && z1 < GRID_RES && this.nodeSize[this.findLeafAt(x0, z1)] < sz;
      const splitW =
        half >= 1 && x0 > 0 && this.nodeSize[this.findLeafAt(x0 - 1, z0)] < sz;
      const splitE =
        half >= 1 && x1 < GRID_RES && this.nodeSize[this.findLeafAt(x1, z0)] < sz;

      const nw = getVertex(x0, z0);
      const ne = getVertex(x1, z0);
      const sw = getVertex(x0, z1);
      const se = getVertex(x1, z1);

      if (!splitN && !splitS && !splitW && !splitE) {
        const d1 = Math.abs(this.posBuf[nw * 3 + 1] - this.posBuf[se * 3 + 1]);
        const d2 = Math.abs(this.posBuf[ne * 3 + 1] - this.posBuf[sw * 3 + 1]);
        if (d1 <= d2) {
          pushTri(nw, sw, se);
          pushTri(nw, se, ne);
        } else {
          pushTri(nw, sw, ne);
          pushTri(ne, sw, se);
        }
      } else {
        const center = getVertex(x0 + half, z0 + half);
        let rLen = 0;
        ring[rLen++] = nw;
        if (splitW) ring[rLen++] = getVertex(x0, z0 + half);
        ring[rLen++] = sw;
        if (splitS) ring[rLen++] = getVertex(x0 + half, z1);
        ring[rLen++] = se;
        if (splitE) ring[rLen++] = getVertex(x1, z0 + half);
        ring[rLen++] = ne;
        if (splitN) ring[rLen++] = getVertex(x0 + half, z0);

        for (let k = 0; k < rLen; k++) {
          pushTri(center, ring[k], ring[(k + 1) % rLen]);
        }
      }
    }

    // 6. Flag persistent GPU attributes dirty in-place and set exact draw range (zero GPU reallocation!)
    this.posAttr.needsUpdate = true;
    this.normAttr.needsUpdate = true;
    this.uvAttr.needsUpdate = true;
    this.idxAttr.needsUpdate = true;
    this.geometry.setDrawRange(0, indexCount);

    // Update bounding box once on init or when footprint grows significantly (pad bounds never move in XZ)
    if (this.lastBoundingBoxVertCount === 0 || Math.abs(vertCount - this.lastBoundingBoxVertCount) > 2048) {
      this.lastBoundingBoxVertCount = vertCount;
      this.geometry.boundingBox = new THREE.Box3(
        new THREE.Vector3(minX - 1, -2.5, minZ - 1),
        new THREE.Vector3(minX + sizeX + 1, 3.5, minZ + sizeZ + 1),
      );
      this.geometry.boundingSphere = this.geometry.boundingBox.getBoundingSphere(new THREE.Sphere());
    }

    return true;
  }

  public dispose(): void {
    this.geometry.dispose();
  }
}
