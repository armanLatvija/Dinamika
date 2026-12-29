import {
  Fn,
  dot,
  float,
  floor,
  fract,
  mix,
  sin,
  vec2,
  vec3,
} from 'three/tsl';

/**
 * Pure TSL procedural noise library for volumetric clouds, atmospheric scattering,
 * and terrain detail. Compiles natively to WGSL (WebGPU) and GLSL (WebGL2 fallback).
 */

/**
 * Fast, artifact-free 3D hash returning [0, 1).
 */
export const hash31 = Fn(([p]: [ReturnType<typeof vec3>]) => {
  const p3 = fract(p.mul(0.1031)).toVar();
  p3.addAssign(dot(p3, p3.yzx.add(33.33)));
  return fract(p3.x.add(p3.y).mul(p3.z));
});

/**
 * Fast 2D hash returning [0, 1).
 */
export const hash21 = Fn(([p]: [ReturnType<typeof vec2>]) => {
  const p3 = fract(vec3(p.x, p.y, p.x).mul(0.1031)).toVar();
  p3.addAssign(dot(p3, p3.yzx.add(33.33)));
  return fract(p3.x.add(p3.y).mul(p3.z));
});

/**
 * Smooth trilinear value noise in 3D returning [0, 1].
 */
export const valueNoise3D = Fn(([p]: [ReturnType<typeof vec3>]) => {
  const i = floor(p);
  const f = fract(p);
  // Quintic-like cubic Hermite smoothing
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));

  const n000 = hash31(i);
  const n100 = hash31(i.add(vec3(1.0, 0.0, 0.0)));
  const n010 = hash31(i.add(vec3(0.0, 1.0, 0.0)));
  const n110 = hash31(i.add(vec3(1.0, 1.0, 0.0)));
  const n001 = hash31(i.add(vec3(0.0, 0.0, 1.0)));
  const n101 = hash31(i.add(vec3(1.0, 0.0, 1.0)));
  const n011 = hash31(i.add(vec3(0.0, 1.0, 1.0)));
  const n111 = hash31(i.add(vec3(1.0, 1.0, 1.0)));

  const nx00 = mix(n000, n100, u.x);
  const nx10 = mix(n010, n110, u.x);
  const nx01 = mix(n001, n101, u.x);
  const nx11 = mix(n011, n111, u.x);

  const nxy0 = mix(nx00, nx10, u.y);
  const nxy1 = mix(nx01, nx11, u.y);

  return mix(nxy0, nxy1, u.z);
});

/**
 * 4-octave 3D FBM tailored for fluffy cumulus cloud base structure.
 * Slightly billowy weighting for natural rounded cloud tops.
 */
export const fbmCloudBase3D = Fn(([p]: [ReturnType<typeof vec3>]) => {
  const q = p.toVar();
  const sum = float(0.0).toVar();
  const amp = float(0.52).toVar();

  const n1 = valueNoise3D(q);
  sum.addAssign(n1.mul(amp));
  q.assign(q.mul(2.03).add(vec3(17.1, 31.7, 11.3)));
  amp.mulAssign(0.5);

  const n2 = valueNoise3D(q);
  sum.addAssign(n2.mul(amp));
  q.assign(q.mul(2.07).add(vec3(-9.4, 21.3, 19.8)));
  amp.mulAssign(0.5);

  const n3 = valueNoise3D(q);
  sum.addAssign(n3.mul(amp));
  q.assign(q.mul(2.05).add(vec3(13.2, -15.7, 7.6)));
  amp.mulAssign(0.5);

  const n4 = valueNoise3D(q);
  sum.addAssign(n4.mul(amp));

  return sum;
});

/**
 * 2-octave high-frequency Worley-inspired billow erosion noise.
 * Only evaluated inside non-empty cloud voxels to preserve 60 FPS.
 */
export const billowErosion3D = Fn(([p]: [ReturnType<typeof vec3>]) => {
  const n1 = float(1.0).sub(valueNoise3D(p).mul(2.0).sub(1.0).abs());
  const n2 = float(1.0).sub(valueNoise3D(p.mul(2.19).add(vec3(5.2, 9.1, 3.7))).mul(2.0).sub(1.0).abs());
  return n1.mul(0.65).add(n2.mul(0.35));
});

/**
 * Interleaved Gradient Noise (Jimenez 2014) for temporally crisp, low-banding
 * raymarch start jittering.
 */
export const interleavedGradientNoise = Fn(([pixelPos]: [ReturnType<typeof vec2>]) => {
  return fract(float(52.9829189).mul(fract(dot(pixelPos, vec2(0.06711056, 0.00583715)))));
});

/**
 * Dual-lobe Henyey-Greenstein phase function (realistic silver lining + soft back-scatter).
 */
export const dualLobeHG = Fn(([cosTheta, gForward, gBack]: [ReturnType<typeof float>, ReturnType<typeof float>, ReturnType<typeof float>]) => {
  const pi4 = float(1.0 / (4.0 * Math.PI));

  const gF2 = gForward.mul(gForward);
  const denomF = float(1.0).add(gF2).sub(gForward.mul(2.0).mul(cosTheta)).max(0.001);
  const lobeF = float(1.0).sub(gF2).div(denomF.pow(1.5)).mul(pi4);

  const gB2 = gBack.mul(gBack);
  const denomB = float(1.0).add(gB2).sub(gBack.mul(2.0).mul(cosTheta)).max(0.001);
  const lobeB = float(1.0).sub(gB2).div(denomB.pow(1.5)).mul(pi4);

  return mix(lobeB, lobeF, float(0.72));
});

/**
 * Soft trigonometric starfield for twilight / night skies.
 */
export const skyStars = Fn(([dir]: [ReturnType<typeof vec3>]) => {
  const cell = floor(dir.mul(160.0));
  const h = hash31(cell);
  const twinkle = sin(h.mul(123.4)).mul(0.5).add(0.5);
  return h.sub(0.992).max(0.0).div(0.008).mul(twinkle.mul(0.6).add(0.4));
});
