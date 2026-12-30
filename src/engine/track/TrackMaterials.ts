import * as THREE from 'three/webgpu';
import {
  Fn,
  clamp,
  color,
  float,
  floor,
  fract,
  mix,
  positionWorld,
  sin,
  smoothstep,
  uv,
  vec2,
} from 'three/tsl';
import { ACTIVE_TRACK_RUBBER_SYSTEM } from './DynamicTrackRubberSystem';

/**
 * Shared pure-TSL 2D hash & value noise helpers for procedural Biķernieki track & PCG materials.
 */
const hash2 = Fn(([p]: [ReturnType<typeof vec2>]) => {
  return fract(sin(p.dot(vec2(127.1, 311.7))).mul(43758.5453));
});

const noise2 = Fn(([p]: [ReturnType<typeof vec2>]) => {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));
  const a = hash2(i);
  const b = hash2(i.add(vec2(1.0, 0.0)));
  const c = hash2(i.add(vec2(0.0, 1.0)));
  const d = hash2(i.add(vec2(1.0, 1.0)));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
});

/**
 * Pure TSL weathered Biķernieki Baltic asphalt (matched to Images 1, 2, 5, 6):
 * - Medium weathered gray-charcoal tarmac (#3f434a..#555961)
 * - Heavy twin rubber/drift tire streaks & braking groove darkening
 * - Crisp weathered white track-limit edge lines & staggered grid boxes near v = 0
 */
export function createAsphaltMaterial(trackLengthM = 3656): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.03,
    envMapIntensity: 0.88,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });

  const roadUV = uv();
  const u = roadUV.x; // 0 (left edge) .. 1 (right edge)
  const v = roadUV.y; // longitudinal meters from Start/Finish line
  const vNorm = fract(v.div(float(Math.max(1, trackLengthM))));
  const wxz = positionWorld.xz;

  const macro = noise2(wxz.mul(0.075));
  const mid = noise2(wxz.mul(0.58));
  const fine = noise2(wxz.mul(8.0));
  const grain = noise2(wxz.mul(22.0));

  // Dynamic GPU ping-pong racing-line rubber state (R=rubber, G=marbles, B=fresh heat)
  const dynState = ACTIVE_TRACK_RUBBER_SYSTEM.createTrackSampleNode(u, vNorm);
  const dynRubber = clamp(dynState.r, 0.0, 1.0);
  const dynMarbles = clamp(dynState.g, 0.0, 1.0);

  // Weathered Baltic gray-charcoal asphalt (Images 1, 2, 5, 6)
  const tarmacBase = mix(
    color('#383c43'),
    color('#52565e'),
    macro.mul(0.42).add(fine.mul(0.36)).add(grain.mul(0.22)),
  );

  // Dynamic rubber buildup darkens the actual asphalt and increases roughness slightly.
  // iRacing-style micro-detail: rubber fills asphalt aggregate valleys + subtle longitudinal scrub streaks,
  // while off-line marbles appear as scattered dark rubber crumbs.
  const scrubStreaks = noise2(vec2(u.mul(145.0), v.mul(0.45)));
  const aggregateMask = smoothstep(float(0.18), float(0.88), fine.mul(0.55).add(grain.mul(0.45)));
  const rubberMask = clamp(dynRubber.mul(mix(float(0.65), float(1.18), aggregateMask.mul(0.65).add(scrubStreaks.mul(0.35)))), 0.0, 1.0);
  const tarmacGrooved = mix(tarmacBase, color('#101216'), rubberMask.mul(0.74));
  const marbleSpeckle = smoothstep(float(0.56), float(0.88), grain.mul(0.7).add(fine.mul(0.3))).mul(dynMarbles);
  const tarmacWithMarbles = mix(tarmacGrooved, color('#0d0e12'), marbleSpeckle.mul(0.82));

  // Subtle dusty sandy shoulder bleed at outer tarmac edges
  const edgeDist = u.min(float(1.0).sub(u));
  const shoulderDust = float(1.0).sub(smoothstep(0.0, 0.06, edgeDist));
  const tarmac = mix(tarmacWithMarbles, color('#7b705c'), shoulderDust.mul(mid.mul(0.48).add(0.18)));

  // Weathered white track-limit boundary lines
  const lineDist = edgeDist.sub(0.038).abs();
  const edgeLine = float(1.0).sub(smoothstep(0.005, 0.013, lineDist)).mul(mid.mul(0.22).add(0.78));

  // Biķernieki white Start/Finish line near v in [-0.7, 0.7] (Image 1)
  const inStartBand = float(1.0).sub(smoothstep(0.65, 0.80, v.abs()));
  const checkU = floor(u.mul(22.0));
  const checkV = floor(v.add(0.8).mul(1.8));
  const isWhiteSquare = fract(checkU.add(checkV).mul(0.5)).mul(2.0).round();
  const startLineMask = inStartBand.mul(isWhiteSquare).mul(smoothstep(0.03, 0.05, edgeDist));

  // Starting grid box brackets behind Start/Finish (v in [-40..-6]m)
  const inGridRows = float(1.0).sub(smoothstep(16.0, 17.5, v.add(23.0).abs()));
  const rowLocal = fract(v.div(8.0));
  const gridFrontBar = float(1.0).sub(smoothstep(0.02, 0.045, rowLocal));
  const isLeftBox = float(1.0).sub(smoothstep(0.09, 0.11, u.sub(0.32).abs()));
  const isRightBox = float(1.0).sub(smoothstep(0.09, 0.11, u.sub(0.68).abs()));
  const staggeredRow = floor(v.div(8.0)).mul(0.5).fract().mul(2.0).round();
  const activeBox = mix(isRightBox, isLeftBox, staggeredRow);
  const gridPaint = inGridRows.mul(gridFrontBar).mul(activeBox).mul(0.78);

  const whitePaintMask = clamp(edgeLine.max(startLineMask).max(gridPaint), 0.0, 1.0);
  const paintColor = mix(color('#d8dce2'), color('#a9b0b9'), grain.mul(0.28));
  const finalCol = mix(tarmac, paintColor, whitePaintMask);

  const blackSquareMask = inStartBand.mul(float(1.0).sub(isWhiteSquare)).mul(smoothstep(0.03, 0.05, edgeDist));
  const litAsphaltCol = mix(finalCol, color('#14171c'), blackSquareMask.mul(0.58));

  // Visual-only Thermal Map overlay (smoothly blended via uDebugOverlay):
  // - Keeps the actual track asphalt texture, white lines, and grain visible underneath!
  // - Untouched track gets only a subtle cool tint; rubbered/heated trails glow crisply on top.
  // - Zero geometry changes; rubbered areas are darker and rougher on the actual track surface.
  const debugMask = ACTIVE_TRACK_RUBBER_SYSTEM.uDebugOverlay;
  const dynHeat = clamp(dynState.b, 0.0, 1.0);
  const debugCol = ACTIVE_TRACK_RUBBER_SYSTEM.createDebugHeatmapColor(dynRubber, dynMarbles, dynHeat);
  const overlayStrength = clamp(
    float(0.16).add(dynRubber.mul(0.68)).add(dynHeat.mul(0.58)),
    0.0,
    0.92,
  ).mul(debugMask);
  mat.colorNode = mix(litAsphaltCol, litAsphaltCol.mul(0.58), overlayStrength);
  mat.emissiveNode = debugCol.mul(overlayStrength.mul(0.95));

  const baseRough = float(0.70)
    .add(dynRubber.mul(0.14))
    .add(dynMarbles.mul(0.08))
    .add(fine.sub(0.5).mul(0.14))
    .add(macro.sub(0.5).mul(0.10));
  const litRough = clamp(mix(baseRough, float(0.80), whitePaintMask.mul(0.45)), 0.36, 0.96);
  mat.roughnessNode = mix(litRough, float(0.94), overlayStrength.mul(0.6));
  mat.metalnessNode = mix(float(0.03), float(0.0), overlayStrength.mul(0.6));
  mat.needsUpdate = true;
  return mat;
}

/**
 * True unlit Rubber Map material (`MeshBasicNodeMaterial`, zero lights/shadows/specular/tone-mapping)
 * matching the crisp flat emerald-green -> lime -> bright yellow heatmap format.
 */
export function createAsphaltRubberDebugMaterial(trackLengthM = 3656): THREE.MeshBasicNodeMaterial {
  const mat = new THREE.MeshBasicNodeMaterial({
    toneMapped: false,
    fog: false,
  });

  const roadUV = uv();
  const u = roadUV.x;
  const v = roadUV.y;
  const vNorm = fract(v.div(float(Math.max(1, trackLengthM))));

  const dynState = ACTIVE_TRACK_RUBBER_SYSTEM.createTrackSampleNode(u, vNorm);
  const dynRubber = clamp(dynState.r, 0.0, 1.0);
  const dynMarbles = clamp(dynState.g, 0.0, 1.0);
  const dynHeat = clamp(dynState.b, 0.0, 1.0);

  mat.colorNode = ACTIVE_TRACK_RUBBER_SYSTEM.createDebugHeatmapColor(dynRubber, dynMarbles, dynHeat);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Weathered gray asphalt for the pit lane & paddock apron (Images 1–3).
 */
export function createPitAsphaltMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.02,
    envMapIntensity: 0.8,
  });
  const wxz = positionWorld.xz;
  const macro = noise2(wxz.mul(0.085));
  const fine = noise2(wxz.mul(7.0));
  mat.colorNode = mix(color('#3d4148'), color('#545860'), macro.mul(0.55).add(fine.mul(0.45)));
  mat.roughnessNode = clamp(float(0.76).add(fine.sub(0.5).mul(0.14)), 0.52, 0.92);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Weathered Biķernieki brick-red & off-white concrete kerbs (Images 4, 5, 6).
 */
export function createCurbMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.03,
    envMapIntensity: 0.78,
  });

  const v = uv().y;
  const scuffed = noise2(positionWorld.xz.mul(3.4));
  const joint = float(1.0).sub(smoothstep(0.0, 0.05, fract(v.mul(0.62)).min(float(1.0).sub(fract(v.mul(0.62))))));

  // Alternating ~1.6m faded brick-red and weathered concrete white slabs
  const stripe = floor(v.mul(0.62)).mul(0.5).fract().mul(2.0).round();
  const red = color('#ae363a');
  const white = color('#d7dbe0');
  let base = mix(red, white, stripe);
  base = mix(base, color('#3b3d3e'), joint.mul(0.55));
  mat.colorNode = mix(base, color('#252424'), smoothstep(0.58, 0.92, scuffed).mul(0.36));
  mat.roughnessNode = clamp(float(0.72).add(scuffed.sub(0.5).mul(0.20)), 0.46, 0.94);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Concrete grass-paver grid apron directly behind the red/white kerbs (Images 5 & 6).
 */
export function createGrassPaverMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.01,
    envMapIntensity: 0.65,
  });
  const wxz = positionWorld.xz;
  const cell = fract(wxz.mul(2.6));
  const holeX = smoothstep(0.18, 0.28, cell.x).mul(float(1.0).sub(smoothstep(0.72, 0.82, cell.x)));
  const holeZ = smoothstep(0.18, 0.28, cell.y).mul(float(1.0).sub(smoothstep(0.72, 0.82, cell.y)));
  const isGrass = holeX.mul(holeZ);
  const grime = noise2(wxz.mul(4.5));

  const concrete = mix(color('#7b7d79'), color('#93948d'), grime);
  const mossGrass = mix(color('#485132'), color('#5b643b'), grime);
  mat.colorNode = mix(concrete, mossGrass, isGrass.mul(0.85));
  mat.roughnessNode = mix(float(0.86), float(0.95), isGrass);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Light-gray/tan crushed river-pebble gravel runoff material (Images 5 & 6).
 */
export function createGravelMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.0,
    envMapIntensity: 0.55,
  });
  const wxz = positionWorld.xz;
  const macro = noise2(wxz.mul(0.24));
  const pebbles = noise2(wxz.mul(16.0));
  const raked = sin(uv().x.mul(36.0)).mul(0.5).add(0.5);

  mat.colorNode = mix(color('#989184'), color('#c1b9ab'), macro.mul(0.42).add(pebbles.mul(0.40)).add(raked.mul(0.18)));
  mat.roughnessNode = clamp(float(0.92).add(pebbles.sub(0.5).mul(0.08)), 0.82, 0.99);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Warm bright tan Baltic sand runoff trap material (Image 4 Eizenšteina hairpin).
 */
export function createSandMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.0,
    envMapIntensity: 0.5,
  });
  const wxz = positionWorld.xz;
  const macro = noise2(wxz.mul(0.2));
  const grain = noise2(wxz.mul(14.0));
  mat.colorNode = mix(color('#c6b38f'), color('#dccba8'), macro.mul(0.55).add(grain.mul(0.45)));
  mat.roughnessNode = clamp(float(0.93).add(grain.sub(0.5).mul(0.06)), 0.85, 0.99);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Bright weathered triple-rail galvanized Armco guardrail material (Images 5 & 6).
 */
export function createArmcoMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.76,
    roughness: 0.38,
    envMapIntensity: 1.0,
  });
  // Triple W-beam corrugation ribs across guardrail height
  const corrugation = sin(uv().y.mul(18.85)).mul(0.5).add(0.5);
  const grime = noise2(positionWorld.xz.mul(0.42));
  mat.colorNode = mix(color('#8c918e'), color('#c9ced0'), corrugation.mul(0.72).add(grime.mul(0.28)));
  mat.roughnessNode = clamp(float(0.36).add(grime.mul(0.24)), 0.26, 0.68);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Galvanized steel chain-link catch fence material above concrete Jersey walls (Image 6).
 */
export function createCatchFenceMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#9ea4ab'),
    metalness: 0.75,
    roughness: 0.44,
    alphaTest: 0.42,
    side: THREE.DoubleSide,
    envMapIntensity: 0.9,
  });
  const fuv = uv();
  const yCell = fract(fuv.y.mul(6.0));
  const xCell = fract(fuv.x.mul(1.8));
  const dCell = fract(fuv.x.mul(10.0).add(fuv.y.mul(10.0)));
  const hBars = float(1.0).sub(smoothstep(0.06, 0.14, yCell.min(float(1.0).sub(yCell))));
  const vBars = float(1.0).sub(smoothstep(0.04, 0.10, xCell.min(float(1.0).sub(xCell))));
  const diag = float(1.0).sub(smoothstep(0.08, 0.16, dCell.min(float(1.0).sub(dCell))));
  mat.opacityNode = clamp(hBars.max(vBars).max(diag.mul(0.75)), 0.0, 1.0);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Architectural concrete material (Jersey walls, curbing, grandstands, pit wall).
 */
export function createConcreteMaterial(tint = '#90949a'): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.02,
    envMapIntensity: 0.68,
  });
  const w = positionWorld.xz.add(positionWorld.y.mul(0.35));
  const macro = noise2(w.mul(0.22));
  const fine = noise2(w.mul(2.8));
  const base = color(tint);
  mat.colorNode = mix(base.mul(0.84), base.mul(1.10), macro.mul(0.6).add(fine.mul(0.4)));
  mat.roughnessNode = clamp(float(0.86).add(fine.sub(0.5).mul(0.12)), 0.70, 0.97);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Authentic Latvian Baltic Scots Pine bark (Pinus sylvestris, Images 5 & 6):
 * dark furrowed gray-brown lower trunk transitioning to warm reddish-orange upper bark!
 */
export function createBarkMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.0,
    roughness: 0.94,
    envMapIntensity: 0.42,
  });
  const n = noise2(positionWorld.xy.mul(3.2));
  const heightBlend = smoothstep(float(4.5), float(12.5), positionWorld.y);
  const lowerBark = mix(color('#39312a'), color('#514438'), n);
  const upperScotsBark = mix(color('#8c5334'), color('#b06c42'), n);
  mat.colorNode = mix(lowerBark, upperScotsBark, heightBlend.mul(0.75));
  mat.needsUpdate = true;
  return mat;
}

/**
 * Deep Baltic Scots pine foliage material (tints cleanly with InstancedMesh instanceColor).
 */
export function createPineFoliageMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#ffffff'),
    metalness: 0.0,
    roughness: 0.90,
    envMapIntensity: 0.55,
  });
  const n = noise2(positionWorld.xz.mul(1.1).add(positionWorld.y.mul(0.8)));
  mat.roughnessNode = clamp(float(0.86).add(n.sub(0.5).mul(0.12)), 0.74, 0.98);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Broadleaf birch / mixed forest canopy material (tints cleanly with InstancedMesh instanceColor).
 */
export function createBroadleafFoliageMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#ffffff'),
    metalness: 0.0,
    roughness: 0.87,
    envMapIntensity: 0.62,
  });
  const n = noise2(positionWorld.xz.mul(1.5).add(positionWorld.y.mul(1.1)));
  mat.roughnessNode = clamp(float(0.83).add(n.sub(0.5).mul(0.14)), 0.70, 0.96);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Basalt boulder material.
 */
export function createBoulderMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#7f7c75'),
    metalness: 0.02,
    envMapIntensity: 0.60,
  });
  const strata = sin(positionWorld.y.mul(2.4).add(noise2(positionWorld.xz.mul(0.6)).mul(2.0))).mul(0.5).add(0.5);
  mat.roughnessNode = clamp(float(0.82).add(strata.sub(0.5).mul(0.16)), 0.64, 0.96);
  mat.needsUpdate = true;
  return mat;
}
