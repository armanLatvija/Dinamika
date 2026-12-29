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

/**
 * Shared pure-TSL 2D hash & value noise helpers for procedural track & PCG materials.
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
 * Pure TSL weathered racing asphalt with:
 * - Multi-scale tarmac aggregate grain
 * - Darker/smoother rubbered racing line near track centerline
 * - Crisp white track-limit edge lines with wear breakup
 * - Checkered Start/Finish line & grid box markings near v = 0
 */
export function createAsphaltMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.04,
    envMapIntensity: 0.9,
  });

  const roadUV = uv();
  const u = roadUV.x; // 0 (left edge) .. 1 (right edge)
  const v = roadUV.y; // longitudinal meters from Start/Finish line
  const wxz = positionWorld.xz;

  const macro = noise2(wxz.mul(0.08));
  const mid = noise2(wxz.mul(0.65));
  const fine = noise2(wxz.mul(8.5));
  const grain = noise2(wxz.mul(24.0));

  // Base weathered dark tarmac
  const tarmacBase = mix(
    color('#181b21'),
    color('#252a32'),
    macro.mul(0.45).add(fine.mul(0.35)).add(grain.mul(0.2)),
  );

  // Rubbered-in darker racing groove near centerline with slight organic wander
  const grooveCenter = float(0.5).add(sin(v.mul(0.035)).mul(0.1));
  const grooveMask = float(1.0).sub(smoothstep(0.06, 0.24, u.sub(grooveCenter).abs()));
  const tarmacGrooved = mix(tarmacBase, color('#111318'), grooveMask.mul(0.42));

  // Subtle shoulder dust near very outer edges
  const edgeDist = u.min(float(1.0).sub(u));
  const shoulderDust = float(1.0).sub(smoothstep(0.0, 0.065, edgeDist));
  const tarmac = mix(tarmacGrooved, color('#423d35'), shoulderDust.mul(mid.mul(0.5).add(0.2)));

  // Crisp white track-limit boundary lines (slightly worn by mid noise)
  const lineDist = edgeDist.sub(0.038).abs();
  const edgeLine = float(1.0).sub(smoothstep(0.005, 0.013, lineDist)).mul(mid.mul(0.22).add(0.78));

  // Checkered Start/Finish line across the track near v in [-1.2, 1.2]
  const inStartBand = float(1.0).sub(smoothstep(1.05, 1.22, v.abs()));
  const checkU = floor(u.mul(20.0));
  const checkV = floor(v.add(1.2).mul(1.65));
  const isWhiteSquare = fract(checkU.add(checkV).mul(0.5)).mul(2.0).round();
  const startLineMask = inStartBand.mul(isWhiteSquare).mul(smoothstep(0.03, 0.05, edgeDist));

  // Starting grid box brackets behind Start/Finish (v in [8..34]m)
  const inGridRows = float(1.0).sub(smoothstep(13.0, 14.0, v.sub(22.0).abs()));
  const rowLocal = fract(v.div(8.0));
  const gridFrontBar = float(1.0).sub(smoothstep(0.02, 0.045, rowLocal));
  const isLeftBox = float(1.0).sub(smoothstep(0.09, 0.11, u.sub(0.32).abs()));
  const isRightBox = float(1.0).sub(smoothstep(0.09, 0.11, u.sub(0.68).abs()));
  const staggeredRow = floor(v.div(8.0)).mul(0.5).fract().mul(2.0).round();
  const activeBox = mix(isRightBox, isLeftBox, staggeredRow);
  const gridPaint = inGridRows.mul(gridFrontBar).mul(activeBox).mul(0.75);

  const whitePaintMask = clamp(edgeLine.max(startLineMask).max(gridPaint), 0.0, 1.0);
  const paintColor = mix(color('#d9dde3'), color('#aeb5c0'), grain.mul(0.25));
  const finalCol = mix(tarmac, paintColor, whitePaintMask);

  // Checkered black squares darken slightly
  const blackSquareMask = inStartBand.mul(float(1.0).sub(isWhiteSquare)).mul(smoothstep(0.03, 0.05, edgeDist));
  mat.colorNode = mix(finalCol, color('#0b0d11'), blackSquareMask.mul(0.65));

  // Roughness: rubber groove is slightly glossier; aggregate & paint have crisp response
  const baseRough = float(0.68)
    .sub(grooveMask.mul(0.18))
    .add(fine.sub(0.5).mul(0.14))
    .add(macro.sub(0.5).mul(0.1));
  mat.roughnessNode = clamp(mix(baseRough, float(0.78), whitePaintMask.mul(0.45)), 0.34, 0.92);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Clean weathered dark asphalt for the pit lane apron (no road lines or checkered markings).
 */
export function createPitAsphaltMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.03,
    envMapIntensity: 0.85,
  });
  const wxz = positionWorld.xz;
  const macro = noise2(wxz.mul(0.09));
  const fine = noise2(wxz.mul(7.5));
  mat.colorNode = mix(color('#1a1d23'), color('#262b33'), macro.mul(0.55).add(fine.mul(0.45)));
  mat.roughnessNode = clamp(float(0.7).add(fine.sub(0.5).mul(0.14)), 0.48, 0.9);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Pure TSL FIA red-and-white rumble curb material.
 */
export function createCurbMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.05,
    envMapIntensity: 0.85,
  });

  const roadUV = uv();
  const v = roadUV.y;
  const scuffed = noise2(positionWorld.xz.mul(3.2));

  // Alternating 1.6m red/white blocks
  const stripe = floor(v.mul(0.62)).mul(0.5).fract().mul(2.0).round();
  const red = color('#c81e26');
  const white = color('#e6e8ec');
  const base = mix(red, white, stripe);
  // Subtle rubber scuffs on curbs
  mat.colorNode = mix(base, color('#1f2024'), smoothstep(0.62, 0.9, scuffed).mul(0.32));
  mat.roughnessNode = clamp(float(0.64).add(scuffed.sub(0.5).mul(0.2)), 0.42, 0.9);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Pure TSL raked alpine gravel runoff trap material.
 */
export function createGravelMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.0,
    envMapIntensity: 0.55,
  });
  const wxz = positionWorld.xz;
  const macro = noise2(wxz.mul(0.28));
  const pebbles = noise2(wxz.mul(14.0));
  const raked = sin(uv().x.mul(42.0)).mul(0.5).add(0.5);

  const gA = color('#786e60');
  const gB = color('#9d9280');
  mat.colorNode = mix(gA, gB, macro.mul(0.45).add(pebbles.mul(0.35)).add(raked.mul(0.2)));
  mat.roughnessNode = clamp(float(0.92).add(pebbles.sub(0.5).mul(0.08)), 0.8, 0.99);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Galvanized Armco W-beam steel guardrail material.
 */
export function createArmcoMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.78,
    roughness: 0.36,
    envMapIntensity: 1.05,
  });
  const corrugation = sin(uv().y.mul(12.56)).mul(0.5).add(0.5);
  const grime = noise2(positionWorld.xz.mul(0.45));
  mat.colorNode = mix(color('#7b838f'), color('#b6beca'), corrugation.mul(0.7).add(grime.mul(0.3)));
  mat.roughnessNode = clamp(float(0.34).add(grime.mul(0.22)), 0.24, 0.65);
  mat.needsUpdate = true;
  return mat;
}

/**
 * Architectural pit-wall / garage concrete material.
 */
export function createConcreteMaterial(tint = '#6d7178'): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.02,
    envMapIntensity: 0.7,
  });
  const w = positionWorld.xz.add(positionWorld.y.mul(0.35));
  const macro = noise2(w.mul(0.22));
  const fine = noise2(w.mul(2.8));
  const base = color(tint);
  mat.colorNode = mix(base.mul(0.84), base.mul(1.12), macro.mul(0.6).add(fine.mul(0.4)));
  mat.roughnessNode = clamp(float(0.86).add(fine.sub(0.5).mul(0.12)), 0.68, 0.97);
  mat.needsUpdate = true;
  return mat;
}

/**
 * PCG tree bark material.
 */
export function createBarkMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    metalness: 0.0,
    roughness: 0.94,
    envMapIntensity: 0.45,
  });
  const n = noise2(positionWorld.xy.mul(3.5));
  mat.colorNode = mix(color('#3b2c20'), color('#574332'), n);
  mat.needsUpdate = true;
  return mat;
}

/**
 * PCG alpine conifer foliage material (tints cleanly with InstancedMesh instanceColor).
 */
export function createPineFoliageMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#ffffff'),
    metalness: 0.0,
    roughness: 0.88,
    envMapIntensity: 0.6,
  });
  const n = noise2(positionWorld.xz.mul(1.1).add(positionWorld.y.mul(0.8)));
  mat.roughnessNode = clamp(float(0.84).add(n.sub(0.5).mul(0.14)), 0.72, 0.98);
  mat.needsUpdate = true;
  return mat;
}

/**
 * PCG broadleaf / autumn-sage canopy material (tints cleanly with InstancedMesh instanceColor).
 */
export function createBroadleafFoliageMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#ffffff'),
    metalness: 0.0,
    roughness: 0.86,
    envMapIntensity: 0.65,
  });
  const n = noise2(positionWorld.xz.mul(1.6).add(positionWorld.y.mul(1.2)));
  mat.roughnessNode = clamp(float(0.82).add(n.sub(0.5).mul(0.16)), 0.68, 0.96);
  mat.needsUpdate = true;
  return mat;
}

/**
 * PCG basalt boulder material (tints cleanly with InstancedMesh instanceColor).
 */
export function createBoulderMaterial(): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: new THREE.Color('#827d75'),
    metalness: 0.03,
    envMapIntensity: 0.65,
  });
  const strata = sin(positionWorld.y.mul(2.4).add(noise2(positionWorld.xz.mul(0.6)).mul(2.0))).mul(0.5).add(0.5);
  mat.roughnessNode = clamp(float(0.8).add(strata.sub(0.5).mul(0.18)), 0.6, 0.96);
  mat.needsUpdate = true;
  return mat;
}
