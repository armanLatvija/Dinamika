import * as THREE from 'three/webgpu';
import { clamp } from '../physics/PhysicsMath';
import type { VehicleNode } from '../nodes/VehicleNode';
import {
  P58_WORKLET_PROCESSOR_CODE,
  P58_WORKLET_PROCESSOR_NAME,
} from './P58WorkletProcessor';

export interface VehicleAudioSettings {
  audioEnabled: boolean;
  audioVolume: number; // 0..1.5
  audio8DEnabled: boolean;
  audio8DIntensity: number; // 0..1.2
  exhaustAcoustics: number; // 0..1.5
}

const DEFAULT_AUDIO_SETTINGS: VehicleAudioSettings = {
  audioEnabled: true,
  audioVolume: 0.78,
  audio8DEnabled: true,
  audio8DIntensity: 0.72,
  exhaustAcoustics: 0.92,
};

function makeAsymmetricExhaustCurve(samples = 1024): Float32Array<ArrayBuffer> {
  const curve = new Float32Array(new ArrayBuffer(samples * 4));
  for (let i = 0; i < samples; i++) {
    const x = (i * 2) / (samples - 1) - 1;
    // Asymmetric soft-clip saturation: adds rich 2nd & 3rd order titanium race-exhaust grit
    const pos = Math.tanh(x * 2.85 + 0.14);
    const neg = Math.tanh(x * 2.15 - 0.08);
    curve[i] = x >= 0 ? pos : neg;
  }
  return curve;
}

function createNoiseBuffer(ctx: AudioContext, seconds = 2.5): AudioBuffer {
  const length = Math.floor(ctx.sampleRate * seconds);
  const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
  const data = buffer.getChannelData(0);
  let last = 0;
  for (let i = 0; i < length; i++) {
    const white = Math.random() * 2 - 1;
    // Slight pink-tilted spectral balance for natural aerodynamic / surface noise
    last = last * 0.35 + white * 0.65;
    data[i] = last;
  }
  return buffer;
}

function createOutdoorAcousticsIR(ctx: AudioContext, seconds = 0.82): AudioBuffer {
  const length = Math.floor(ctx.sampleRate * seconds);
  const buffer = ctx.createBuffer(2, length, ctx.sampleRate);
  const left = buffer.getChannelData(0);
  const right = buffer.getChannelData(1);

  // Early discrete reflections (track tarmac bounce + pitwall / valley echoes) + smooth diffuse tail
  const earlyTaps: ReadonlyArray<{ t: number; gL: number; gR: number }> = [
    { t: 0.008, gL: 0.42, gR: 0.36 },
    { t: 0.017, gL: 0.28, gR: 0.40 },
    { t: 0.031, gL: 0.34, gR: 0.22 },
    { t: 0.049, gL: 0.20, gR: 0.31 },
    { t: 0.074, gL: 0.24, gR: 0.18 },
    { t: 0.112, gL: 0.15, gR: 0.21 },
    { t: 0.165, gL: 0.12, gR: 0.10 },
  ];

  for (const tap of earlyTaps) {
    const idx = Math.min(length - 1, Math.floor(tap.t * ctx.sampleRate));
    left[idx] += tap.gL;
    right[idx] += tap.gR;
  }

  let lpL = 0;
  let lpR = 0;
  for (let i = 0; i < length; i++) {
    const tNorm = i / length;
    const decay = Math.pow(1 - tNorm, 3.2) * 0.18;
    const nL = (Math.random() * 2 - 1) * decay;
    const nR = (Math.random() * 2 - 1) * decay;
    // Air-absorption low-pass damping over time
    const alpha = 0.28 * (1 - tNorm * 0.72);
    lpL += (nL - lpL) * alpha;
    lpR += (nR - lpR) * alpha;
    left[i] += lpL;
    right[i] += lpR;
  }

  return buffer;
}

/**
 * Procedural BMW P58 3.0L Twin-Turbo Inline-6 Engine, Exhaust Acoustics & 8D Spatial Audio Engine.
 * Synthesizes:
 *  - Multi-harmonic Inline-6 firing order (0.5x crank, 1x firing, 1.5x collector, 2x/3x race harmonics)
 *  - Asymmetric exhaust saturation + Helmholtz tailpipe comb-delay resonator + intake formants
 *  - Procedural overrun pops/crackles, upshift ignition-cut thumps, downshift blips
 *  - Twin-turbo spool whistle + lift-off compressor surge BOV flutter
 *  - Xtrac straight-cut sequential gearbox whine
 *  - Surface-specific tire & road layers (asphalt squeal, gravel stone rattle, mud squelch/splash, sand rush)
 *  - Live 3D HRTF spatialization synced to active camera + directional rear exhaust cone + 8D binaural surround field
 */
export class VehicleAudioEngine {
  private ctx: AudioContext | null = null;
  private initialized = false;
  private disposed = false;
  private settings: VehicleAudioSettings = { ...DEFAULT_AUDIO_SETTINGS };

  // Master & 8D Spatial Bus
  private masterGain: GainNode | null = null;
  private dryBus: GainNode | null = null;
  private reverbSend: GainNode | null = null;
  private reverbWet: GainNode | null = null;
  private stereo8DLeftDelay: DelayNode | null = null;
  private stereo8DRightDelay: DelayNode | null = null;
  private stereo8DSend: GainNode | null = null;
  private stereo8DWet: GainNode | null = null;
  private stereo8DPannerL: StereoPannerNode | null = null;
  private stereo8DPannerR: StereoPannerNode | null = null;

  // 3D HRTF Panners
  private enginePanner: PannerNode | null = null;
  private exhaustPanner: PannerNode | null = null;
  private tirePanner: PannerNode | null = null;

  // Engine Core Oscillators (Inline-6 legacy fallback when AudioWorklet unavailable)
  private workletNode: AudioWorkletNode | null = null;
  private workletBlobUrl: string | null = null;
  private workletReady = false;
  private workletEngineGain: GainNode | null = null;
  private workletExhaustGain: GainNode | null = null;
  private legacyEngineBus: GainNode | null = null;

  private subOsc: OscillatorNode | null = null;
  private fireOsc: OscillatorNode | null = null;
  private collectorOsc: OscillatorNode | null = null;
  private harm2Osc: OscillatorNode | null = null;
  private harm3Osc: OscillatorNode | null = null;

  private subGain: GainNode | null = null;
  private fireGain: GainNode | null = null;
  private collectorGain: GainNode | null = null;
  private harm2Gain: GainNode | null = null;
  private harm3Gain: GainNode | null = null;

  // Intake & Exhaust Acoustics Shapers
  private intakeFilter1: BiquadFilterNode | null = null;
  private intakeFilter2: BiquadFilterNode | null = null;
  private intakeGain: GainNode | null = null;

  private exhaustLowShelf: BiquadFilterNode | null = null;
  private exhaustRaspPeak: BiquadFilterNode | null = null;
  private exhaustLowpass: BiquadFilterNode | null = null;
  private helmholtzDelay: DelayNode | null = null;
  private helmholtzFeedback: GainNode | null = null;
  private exhaustOutGain: GainNode | null = null;

  // Twin-Turbo & Xtrac Gearbox Whine
  private turboSineOsc: OscillatorNode | null = null;
  private turboSineGain: GainNode | null = null;
  private turboNoiseFilter: BiquadFilterNode | null = null;
  private turboNoiseGain: GainNode | null = null;
  private gearWhineOsc: OscillatorNode | null = null;
  private gearWhineFilter: BiquadFilterNode | null = null;
  private gearWhineGain: GainNode | null = null;

  // Surface-Specific Tire & Road Channels
  private squealOsc: OscillatorNode | null = null;
  private squealFilter: BiquadFilterNode | null = null;
  private squealGain: GainNode | null = null;
  private gravelFilter: BiquadFilterNode | null = null;
  private gravelGain: GainNode | null = null;
  private mudSprayFilter: BiquadFilterNode | null = null;
  private mudSprayGain: GainNode | null = null;
  private mudBubbleFilter: BiquadFilterNode | null = null;
  private mudBubbleGain: GainNode | null = null;
  private sandFilter: BiquadFilterNode | null = null;
  private sandGain: GainNode | null = null;

  private noiseBuffer: AudioBuffer | null = null;

  // One-shot trigger tracking
  private prevBoostBar = 0;
  private prevShiftCut = false;
  private prevDownshiftBlip = false;
  private popCooldown = 0;
  private bovCooldown = 0;
  private landingCooldown = 0;
  private surroundPhase = 0;

  // Scratch vectors (zero GC per frame)
  private readonly sCamPos = new THREE.Vector3();
  private readonly sCamFwd = new THREE.Vector3();
  private readonly sCamUp = new THREE.Vector3();
  private readonly sEnginePos = new THREE.Vector3();
  private readonly sExhL = new THREE.Vector3();
  private readonly sExhR = new THREE.Vector3();
  private readonly sExhMid = new THREE.Vector3();
  private readonly sCarBack = new THREE.Vector3();
  private readonly sCarCenter = new THREE.Vector3();

  public applySettings(patch: Partial<VehicleAudioSettings>): void {
    this.settings = { ...this.settings, ...patch };
    if (this.initialized && this.ctx) {
      const now = this.ctx.currentTime;
      if (this.exhaustPanner && this.enginePanner && this.tirePanner) {
        const mode: PanningModelType = this.settings.audio8DEnabled ? 'HRTF' : 'equalpower';
        this.enginePanner.panningModel = mode;
        this.exhaustPanner.panningModel = mode;
        this.tirePanner.panningModel = mode;
      }
      if (!this.settings.audioEnabled && this.masterGain) {
        this.masterGain.gain.setTargetAtTime(0, now, 0.04);
      }
    }
  }

  /**
   * Unlocks / lazily builds the Web Audio synthesis graph on the first user gesture.
   */
  public unlock(): void {
    if (this.disposed) return;
    if (!this.initialized) {
      this.initGraph();
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      void this.ctx.resume().catch(() => {});
    }
  }

  private initGraph(): void {
    if (this.initialized || typeof window === 'undefined') return;
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;

    try {
      const ctx = new AudioCtx();
      this.ctx = ctx;
      this.noiseBuffer = createNoiseBuffer(ctx, 2.5);

      // Master compressor + gain
      const limiter = ctx.createDynamicsCompressor();
      limiter.threshold.value = -6;
      limiter.knee.value = 12;
      limiter.ratio.value = 6;
      limiter.attack.value = 0.004;
      limiter.release.value = 0.14;

      this.masterGain = ctx.createGain();
      this.masterGain.gain.value = 0;
      limiter.connect(this.masterGain);
      this.masterGain.connect(ctx.destination);

      this.dryBus = ctx.createGain();
      this.dryBus.gain.value = 1.0;
      this.dryBus.connect(limiter);

      // Outdoor track / valley early-reflections convolver
      const convolver = ctx.createConvolver();
      convolver.buffer = createOutdoorAcousticsIR(ctx, 0.85);
      this.reverbSend = ctx.createGain();
      this.reverbSend.gain.value = 0.34;
      this.reverbWet = ctx.createGain();
      this.reverbWet.gain.value = 0.42;
      this.reverbSend.connect(convolver);
      convolver.connect(this.reverbWet);
      this.reverbWet.connect(limiter);

      // 8D Binaural Haas Acoustic Surround Field (subtle ear-to-ear spatial wrap + elevation air)
      this.stereo8DSend = ctx.createGain();
      this.stereo8DSend.gain.value = 0.28;
      this.stereo8DLeftDelay = ctx.createDelay(0.05);
      this.stereo8DRightDelay = ctx.createDelay(0.05);
      this.stereo8DLeftDelay.delayTime.value = 0.008;
      this.stereo8DRightDelay.delayTime.value = 0.015;
      const airBand = ctx.createBiquadFilter();
      airBand.type = 'bandpass';
      airBand.frequency.value = 1650;
      airBand.Q.value = 0.7;
      this.stereo8DPannerL = ctx.createStereoPanner();
      this.stereo8DPannerR = ctx.createStereoPanner();
      this.stereo8DPannerL.pan.value = -0.88;
      this.stereo8DPannerR.pan.value = 0.88;
      this.stereo8DWet = ctx.createGain();
      this.stereo8DWet.gain.value = 0.35;

      this.stereo8DSend.connect(airBand);
      airBand.connect(this.stereo8DLeftDelay);
      airBand.connect(this.stereo8DRightDelay);
      this.stereo8DLeftDelay.connect(this.stereo8DPannerL);
      this.stereo8DRightDelay.connect(this.stereo8DPannerR);
      this.stereo8DPannerL.connect(this.stereo8DWet);
      this.stereo8DPannerR.connect(this.stereo8DWet);
      this.stereo8DWet.connect(limiter);

      // 3D HRTF Spatial Panners
      const panMode: PanningModelType = this.settings.audio8DEnabled ? 'HRTF' : 'equalpower';

      this.enginePanner = ctx.createPanner();
      this.enginePanner.panningModel = panMode;
      this.enginePanner.distanceModel = 'inverse';
      this.enginePanner.refDistance = 2.6;
      this.enginePanner.maxDistance = 240;
      this.enginePanner.rolloffFactor = 0.85;
      this.enginePanner.connect(this.dryBus);
      this.enginePanner.connect(this.reverbSend);
      this.enginePanner.connect(this.stereo8DSend);

      this.exhaustPanner = ctx.createPanner();
      this.exhaustPanner.panningModel = panMode;
      this.exhaustPanner.distanceModel = 'inverse';
      this.exhaustPanner.refDistance = 3.0;
      this.exhaustPanner.maxDistance = 280;
      this.exhaustPanner.rolloffFactor = 0.78;
      // Directional rear exhaust cone: orbiting behind tailpipes increases roar & rasp!
      this.exhaustPanner.coneInnerAngle = 100;
      this.exhaustPanner.coneOuterAngle = 225;
      this.exhaustPanner.coneOuterGain = 0.56;
      this.exhaustPanner.connect(this.dryBus);
      this.exhaustPanner.connect(this.reverbSend);
      this.exhaustPanner.connect(this.stereo8DSend);

      this.tirePanner = ctx.createPanner();
      this.tirePanner.panningModel = panMode;
      this.tirePanner.distanceModel = 'inverse';
      this.tirePanner.refDistance = 2.4;
      this.tirePanner.maxDistance = 180;
      this.tirePanner.rolloffFactor = 1.05;
      this.tirePanner.connect(this.dryBus);
      this.tirePanner.connect(this.reverbSend);

      // --- 1. BMW P58 Inline-6 Core Harmonics (fallback muted smoothly once AudioWorklet loads) ---
      const engineRawBus = ctx.createGain();
      engineRawBus.gain.value = 0.55;
      this.legacyEngineBus = engineRawBus;

      this.subOsc = ctx.createOscillator();
      this.subOsc.type = 'sine';
      this.subGain = ctx.createGain();
      this.subOsc.connect(this.subGain);
      this.subGain.connect(engineRawBus);

      this.fireOsc = ctx.createOscillator();
      this.fireOsc.type = 'sawtooth';
      this.fireGain = ctx.createGain();
      this.fireOsc.connect(this.fireGain);
      this.fireGain.connect(engineRawBus);

      this.collectorOsc = ctx.createOscillator();
      this.collectorOsc.type = 'triangle';
      this.collectorGain = ctx.createGain();
      this.collectorOsc.connect(this.collectorGain);
      this.collectorGain.connect(engineRawBus);

      this.harm2Osc = ctx.createOscillator();
      this.harm2Osc.type = 'triangle';
      this.harm2Gain = ctx.createGain();
      this.harm2Osc.connect(this.harm2Gain);
      this.harm2Gain.connect(engineRawBus);

      this.harm3Osc = ctx.createOscillator();
      this.harm3Osc.type = 'sawtooth';
      this.harm3Gain = ctx.createGain();
      this.harm3Osc.connect(this.harm3Gain);
      this.harm3Gain.connect(engineRawBus);

      // --- 2. Front Engine Bay / Carbon Airbox Intake Formants ---
      this.intakeFilter1 = ctx.createBiquadFilter();
      this.intakeFilter1.type = 'bandpass';
      this.intakeFilter1.frequency.value = 540;
      this.intakeFilter1.Q.value = 1.8;

      this.intakeFilter2 = ctx.createBiquadFilter();
      this.intakeFilter2.type = 'bandpass';
      this.intakeFilter2.frequency.value = 1480;
      this.intakeFilter2.Q.value = 2.4;

      this.intakeGain = ctx.createGain();
      this.intakeGain.gain.value = 0.42;

      engineRawBus.connect(this.intakeFilter1);
      engineRawBus.connect(this.intakeFilter2);
      this.intakeFilter1.connect(this.intakeGain);
      this.intakeFilter2.connect(this.intakeGain);
      this.intakeGain.connect(this.enginePanner);

      // --- 3. Detailed Exhaust Acoustics (Saturation + Helmholtz Titanium Pipe Resonator) ---
      const shaper = ctx.createWaveShaper();
      shaper.curve = makeAsymmetricExhaustCurve(1024);
      shaper.oversample = '2x';

      this.exhaustLowShelf = ctx.createBiquadFilter();
      this.exhaustLowShelf.type = 'lowshelf';
      this.exhaustLowShelf.frequency.value = 125;
      this.exhaustLowShelf.gain.value = 5.5;

      this.exhaustRaspPeak = ctx.createBiquadFilter();
      this.exhaustRaspPeak.type = 'peaking';
      this.exhaustRaspPeak.frequency.value = 1650;
      this.exhaustRaspPeak.Q.value = 2.1;
      this.exhaustRaspPeak.gain.value = 4.5;

      this.exhaustLowpass = ctx.createBiquadFilter();
      this.exhaustLowpass.type = 'lowpass';
      this.exhaustLowpass.frequency.value = 2600;
      this.exhaustLowpass.Q.value = 1.2;

      // Helmholtz standing-wave comb resonator (4.2ms ~ 238 Hz race pipe resonance)
      this.helmholtzDelay = ctx.createDelay(0.05);
      this.helmholtzDelay.delayTime.value = 0.0042;
      const helmholtzDamp = ctx.createBiquadFilter();
      helmholtzDamp.type = 'lowpass';
      helmholtzDamp.frequency.value = 1900;
      this.helmholtzFeedback = ctx.createGain();
      this.helmholtzFeedback.gain.value = 0.36;

      this.exhaustOutGain = ctx.createGain();
      this.exhaustOutGain.gain.value = 0.65;

      engineRawBus.connect(shaper);
      shaper.connect(this.exhaustLowShelf);
      this.exhaustLowShelf.connect(this.exhaustRaspPeak);
      this.exhaustRaspPeak.connect(this.exhaustLowpass);
      this.exhaustLowpass.connect(this.exhaustOutGain);
      // Comb resonance loop
      this.exhaustLowpass.connect(this.helmholtzDelay);
      this.helmholtzDelay.connect(helmholtzDamp);
      helmholtzDamp.connect(this.helmholtzFeedback);
      this.helmholtzFeedback.connect(this.helmholtzDelay);
      helmholtzDamp.connect(this.exhaustOutGain);

      this.exhaustOutGain.connect(this.exhaustPanner);

      // --- 4. Twin-Turbo Spool Whistle + Xtrac Straight-Cut Gearbox Whine ---
      this.turboSineOsc = ctx.createOscillator();
      this.turboSineOsc.type = 'sine';
      this.turboSineOsc.frequency.value = 2600;
      this.turboSineGain = ctx.createGain();
      this.turboSineGain.gain.value = 0;
      this.turboSineOsc.connect(this.turboSineGain);
      this.turboSineGain.connect(this.enginePanner);

      const turboNoise = ctx.createBufferSource();
      turboNoise.buffer = this.noiseBuffer;
      turboNoise.loop = true;
      this.turboNoiseFilter = ctx.createBiquadFilter();
      this.turboNoiseFilter.type = 'bandpass';
      this.turboNoiseFilter.frequency.value = 3400;
      this.turboNoiseFilter.Q.value = 5.5;
      this.turboNoiseGain = ctx.createGain();
      this.turboNoiseGain.gain.value = 0;
      turboNoise.connect(this.turboNoiseFilter);
      this.turboNoiseFilter.connect(this.turboNoiseGain);
      this.turboNoiseGain.connect(this.enginePanner);

      this.gearWhineOsc = ctx.createOscillator();
      this.gearWhineOsc.type = 'sawtooth';
      this.gearWhineOsc.frequency.value = 600;
      this.gearWhineFilter = ctx.createBiquadFilter();
      this.gearWhineFilter.type = 'bandpass';
      this.gearWhineFilter.frequency.value = 1100;
      this.gearWhineFilter.Q.value = 7.5;
      this.gearWhineGain = ctx.createGain();
      this.gearWhineGain.gain.value = 0;
      this.gearWhineOsc.connect(this.gearWhineFilter);
      this.gearWhineFilter.connect(this.gearWhineGain);
      this.gearWhineGain.connect(this.enginePanner);

      // --- 5. Multi-Surface Tire & Road Acoustics ---
      this.squealOsc = ctx.createOscillator();
      this.squealOsc.type = 'triangle';
      this.squealOsc.frequency.value = 920;
      this.squealFilter = ctx.createBiquadFilter();
      this.squealFilter.type = 'bandpass';
      this.squealFilter.frequency.value = 960;
      this.squealFilter.Q.value = 8.0;
      this.squealGain = ctx.createGain();
      this.squealGain.gain.value = 0;
      this.squealOsc.connect(this.squealFilter);
      this.squealFilter.connect(this.squealGain);
      this.squealGain.connect(this.tirePanner);

      const surfaceNoise = ctx.createBufferSource();
      surfaceNoise.buffer = this.noiseBuffer;
      surfaceNoise.loop = true;

      // Gravel stone rattle
      this.gravelFilter = ctx.createBiquadFilter();
      this.gravelFilter.type = 'bandpass';
      this.gravelFilter.frequency.value = 2600;
      this.gravelFilter.Q.value = 1.6;
      this.gravelGain = ctx.createGain();
      this.gravelGain.gain.value = 0;
      surfaceNoise.connect(this.gravelFilter);
      this.gravelFilter.connect(this.gravelGain);
      this.gravelGain.connect(this.tirePanner);

      // Wet mud spray hiss + sticky low-mid squelch
      this.mudSprayFilter = ctx.createBiquadFilter();
      this.mudSprayFilter.type = 'bandpass';
      this.mudSprayFilter.frequency.value = 950;
      this.mudSprayFilter.Q.value = 1.2;
      this.mudSprayGain = ctx.createGain();
      this.mudSprayGain.gain.value = 0;
      surfaceNoise.connect(this.mudSprayFilter);
      this.mudSprayFilter.connect(this.mudSprayGain);
      this.mudSprayGain.connect(this.tirePanner);

      this.mudBubbleFilter = ctx.createBiquadFilter();
      this.mudBubbleFilter.type = 'bandpass';
      this.mudBubbleFilter.frequency.value = 220;
      this.mudBubbleFilter.Q.value = 3.2;
      this.mudBubbleGain = ctx.createGain();
      this.mudBubbleGain.gain.value = 0;
      surfaceNoise.connect(this.mudBubbleFilter);
      this.mudBubbleFilter.connect(this.mudBubbleGain);
      this.mudBubbleGain.connect(this.tirePanner);

      // Deep sand granular rush
      this.sandFilter = ctx.createBiquadFilter();
      this.sandFilter.type = 'bandpass';
      this.sandFilter.frequency.value = 1450;
      this.sandFilter.Q.value = 0.9;
      this.sandGain = ctx.createGain();
      this.sandGain.gain.value = 0;
      surfaceNoise.connect(this.sandFilter);
      this.sandFilter.connect(this.sandGain);
      this.sandGain.connect(this.tirePanner);

      // Start continuous sources
      this.subOsc.start();
      this.fireOsc.start();
      this.collectorOsc.start();
      this.harm2Osc.start();
      this.harm3Osc.start();
      this.turboSineOsc.start();
      turboNoise.start();
      this.gearWhineOsc.start();
      this.squealOsc.start();
      surfaceNoise.start();

      this.initialized = true;
      void this.initP58Worklet(ctx);
    } catch {
      this.initialized = false;
    }
  }

  /**
   * Lazily registers and mounts the physical firing-order BMW P58 AudioWorkletProcessor
   * (1-5-3-6-2-4 twin-turbo inline-6, turbo surge flutter, Xtrac gearbox whine).
   * Loads from an inline Blob URL so Vite dev & production builds require zero extra assets.
   */
  private async initP58Worklet(ctx: AudioContext): Promise<void> {
    if (!ctx.audioWorklet || !this.enginePanner || !this.exhaustPanner) return;
    try {
      const blob = new Blob([P58_WORKLET_PROCESSOR_CODE], { type: 'application/javascript' });
      const url = URL.createObjectURL(blob);
      this.workletBlobUrl = url;
      await ctx.audioWorklet.addModule(url);
      if (this.disposed || this.ctx !== ctx) return;

      const node = new AudioWorkletNode(ctx, P58_WORKLET_PROCESSOR_NAME, {
        numberOfInputs: 0,
        numberOfOutputs: 2,
        outputChannelCount: [1, 1],
      });

      this.workletEngineGain = ctx.createGain();
      this.workletEngineGain.gain.value = 0.0;
      this.workletExhaustGain = ctx.createGain();
      this.workletExhaustGain.gain.value = 0.0;

      node.connect(this.workletEngineGain, 0, 0);
      node.connect(this.workletExhaustGain, 1, 0);
      this.workletEngineGain.connect(this.enginePanner);
      this.workletExhaustGain.connect(this.exhaustPanner);

      this.workletNode = node;
      this.workletReady = true;

      // Crossfade out legacy oscillators smoothly now that the physical P58 worklet is live
      const now = ctx.currentTime;
      this.workletEngineGain.gain.setTargetAtTime(0.88, now, 0.05);
      this.workletExhaustGain.gain.setTargetAtTime(1.05, now, 0.05);
      this.legacyEngineBus?.gain.setTargetAtTime(0.0, now, 0.05);
      this.turboSineGain?.gain.setTargetAtTime(0.0, now, 0.05);
      this.turboNoiseGain?.gain.setTargetAtTime(0.0, now, 0.05);
      this.gearWhineGain?.gain.setTargetAtTime(0.0, now, 0.05);
    } catch {
      // Safe fallback to legacy oscillator graph if AudioWorklet is unavailable
      this.workletReady = false;
    }
  }

  /**
   * Fires a sharp procedural exhaust backfire pop/crackle or shift-cut bang routed through the 3D exhaust panner.
   */
  private triggerExhaustPop(intensity: number, isShiftBang: boolean): void {
    if (!this.ctx || !this.exhaustPanner || !this.noiseBuffer) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const amp = clamp(intensity * (0.45 + 0.55 * this.settings.exhaustAcoustics), 0.1, 1.35);

    // 1. Low-frequency tailpipe concussion thump (80-165 Hz pitch drop)
    const thumpOsc = ctx.createOscillator();
    thumpOsc.type = 'triangle';
    const startHz = isShiftBang ? 165 : 125 + Math.random() * 45;
    thumpOsc.frequency.setValueAtTime(startHz, now);
    thumpOsc.frequency.exponentialRampToValueAtTime(42, now + (isShiftBang ? 0.095 : 0.07));

    const thumpGain = ctx.createGain();
    thumpGain.gain.setValueAtTime(0.001, now);
    thumpGain.gain.linearRampToValueAtTime(amp * (isShiftBang ? 0.72 : 0.48), now + 0.004);
    thumpGain.gain.exponentialRampToValueAtTime(0.001, now + (isShiftBang ? 0.11 : 0.08));

    thumpOsc.connect(thumpGain);
    thumpGain.connect(this.exhaustPanner);
    thumpOsc.start(now);
    thumpOsc.stop(now + 0.13);

    // 2. Sharp titanium crackle snap
    const snapSrc = ctx.createBufferSource();
    snapSrc.buffer = this.noiseBuffer;
    const snapFilter = ctx.createBiquadFilter();
    snapFilter.type = 'bandpass';
    snapFilter.frequency.setValueAtTime(isShiftBang ? 1350 : 1750 + Math.random() * 900, now);
    snapFilter.Q.value = 1.4;

    const snapGain = ctx.createGain();
    snapGain.gain.setValueAtTime(0.001, now);
    snapGain.gain.linearRampToValueAtTime(amp * 0.52, now + 0.003);
    snapGain.gain.exponentialRampToValueAtTime(0.001, now + (isShiftBang ? 0.085 : 0.055));

    snapSrc.connect(snapFilter);
    snapFilter.connect(snapGain);
    snapGain.connect(this.exhaustPanner);
    snapSrc.start(now, Math.random() * 1.4, 0.11);
  }

  /**
   * Fires a twin-turbo compressor surge / BOV flutter burst ("stututu") on lift-off from boost.
   */
  private triggerTurboFlutter(boostDrop: number): void {
    if (!this.ctx || !this.enginePanner || !this.noiseBuffer) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const amp = clamp(boostDrop * 0.55, 0.1, 0.55);

    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(2900, now);
    bp.frequency.exponentialRampToValueAtTime(1450, now + 0.24);
    bp.Q.value = 5.2;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.001, now);
    // 3 quick compressor surge flutter pulses
    const pulses = [0.0, 0.065, 0.13];
    for (let i = 0; i < pulses.length; i++) {
      const t0 = now + pulses[i];
      const peak = amp * (1 - i * 0.28);
      gain.gain.linearRampToValueAtTime(peak, t0 + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.005, t0 + 0.056);
    }
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.25);

    src.connect(bp);
    bp.connect(gain);
    gain.connect(this.enginePanner);
    src.start(now, Math.random() * 1.2, 0.27);
  }

  /**
   * Fires a heavy chassis touchdown suspension thump on jump landing.
   */
  private triggerLandingThump(impactG: number): void {
    if (!this.ctx || !this.tirePanner) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const amp = clamp(impactG * 0.38, 0.1, 0.72);

    const osc = ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(98, now);
    osc.frequency.exponentialRampToValueAtTime(34, now + 0.14);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.linearRampToValueAtTime(amp, now + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.16);

    osc.connect(gain);
    gain.connect(this.tirePanner);
    osc.start(now);
    osc.stop(now + 0.18);
  }

  public update(
    dt: number,
    vehicle: VehicleNode | null,
    camera: THREE.Camera,
    isPlaying: boolean,
  ): void {
    if (!this.initialized || !this.ctx || !this.masterGain) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;

    if (!isPlaying || !this.settings.audioEnabled || !vehicle || ctx.state !== 'running') {
      this.masterGain.gain.setTargetAtTime(0, now, 0.06);
      return;
    }

    const telem = vehicle.telemetry;
    const masterVol = clamp(this.settings.audioVolume, 0, 1.5) * 0.52;
    this.masterGain.gain.setTargetAtTime(masterVol, now, 0.045);

    // --- 1. Sync 3D AudioListener & HRTF Panners ---
    camera.getWorldPosition(this.sCamPos);
    camera.getWorldDirection(this.sCamFwd);
    this.sCamUp.set(0, 1, 0).applyQuaternion(camera.quaternion).normalize();

    const listener = ctx.listener;
    if (listener.positionX) {
      listener.positionX.setTargetAtTime(this.sCamPos.x, now, 0.015);
      listener.positionY.setTargetAtTime(this.sCamPos.y, now, 0.015);
      listener.positionZ.setTargetAtTime(this.sCamPos.z, now, 0.015);
      listener.forwardX.setTargetAtTime(this.sCamFwd.x, now, 0.015);
      listener.forwardY.setTargetAtTime(this.sCamFwd.y, now, 0.015);
      listener.forwardZ.setTargetAtTime(this.sCamFwd.z, now, 0.015);
      listener.upX.setTargetAtTime(this.sCamUp.x, now, 0.015);
      listener.upY.setTargetAtTime(this.sCamUp.y, now, 0.015);
      listener.upZ.setTargetAtTime(this.sCamUp.z, now, 0.015);
    }

    vehicle.getEngineWorldPosition(this.sEnginePos);
    vehicle.getExhaustWorldPositions(this.sExhL, this.sExhR);
    this.sExhMid.copy(this.sExhL).add(this.sExhR).multiplyScalar(0.5);
    this.sCarCenter.copy(vehicle.object3D.position);
    this.sCarBack.set(0, 0, -1).applyQuaternion(vehicle.object3D.quaternion).normalize();

    if (this.enginePanner && this.enginePanner.positionX) {
      this.enginePanner.positionX.setTargetAtTime(this.sEnginePos.x, now, 0.015);
      this.enginePanner.positionY.setTargetAtTime(this.sEnginePos.y, now, 0.015);
      this.enginePanner.positionZ.setTargetAtTime(this.sEnginePos.z, now, 0.015);
    }
    if (this.exhaustPanner && this.exhaustPanner.positionX) {
      this.exhaustPanner.positionX.setTargetAtTime(this.sExhMid.x, now, 0.015);
      this.exhaustPanner.positionY.setTargetAtTime(this.sExhMid.y, now, 0.015);
      this.exhaustPanner.positionZ.setTargetAtTime(this.sExhMid.z, now, 0.015);
      this.exhaustPanner.orientationX.setTargetAtTime(this.sCarBack.x, now, 0.02);
      this.exhaustPanner.orientationY.setTargetAtTime(this.sCarBack.y, now, 0.02);
      this.exhaustPanner.orientationZ.setTargetAtTime(this.sCarBack.z, now, 0.02);
    }
    if (this.tirePanner && this.tirePanner.positionX) {
      this.tirePanner.positionX.setTargetAtTime(this.sCarCenter.x, now, 0.015);
      this.tirePanner.positionY.setTargetAtTime(this.sCarCenter.y, now, 0.015);
      this.tirePanner.positionZ.setTargetAtTime(this.sCarCenter.z, now, 0.015);
    }

    // --- 2. 8D Binaural Acoustic Surround Modulation ---
    const is8D = this.settings.audio8DEnabled;
    const inten8D = is8D ? clamp(this.settings.audio8DIntensity, 0, 1.2) : 0;
    this.surroundPhase += dt * (0.65 + clamp(telem.speedMs / 38, 0, 1.6) + Math.abs(telem.lateralG) * 0.6);
    if (this.stereo8DWet && this.stereo8DLeftDelay && this.stereo8DRightDelay && this.reverbWet) {
      this.stereo8DWet.gain.setTargetAtTime(0.42 * inten8D, now, 0.04);
      this.reverbWet.gain.setTargetAtTime(0.22 + 0.36 * inten8D, now, 0.05);
      // Dynamic Haas interaural time difference shifts subtly with steering/lateral G + orbital breath
      const orbitPan = Math.sin(this.surroundPhase) * 0.5 + clamp(telem.lateralG * 0.35, -0.5, 0.5);
      const baseDelay = 0.011;
      const itd = 0.0055 * inten8D * orbitPan;
      this.stereo8DLeftDelay.delayTime.setTargetAtTime(clamp(baseDelay - itd, 0.002, 0.032), now, 0.04);
      this.stereo8DRightDelay.delayTime.setTargetAtTime(clamp(baseDelay + itd, 0.002, 0.032), now, 0.04);
      if (this.stereo8DPannerL && this.stereo8DPannerR) {
        this.stereo8DPannerL.pan.setTargetAtTime(-0.92 * Math.min(1, inten8D), now, 0.04);
        this.stereo8DPannerR.pan.setTargetAtTime(0.92 * Math.min(1, inten8D), now, 0.04);
      }
    }

    // --- 3. BMW P58 Inline-6 Harmonics & Exhaust Acoustics ---
    const rpm = clamp(telem.rpm, 850, 7600);
    const rpmNorm = clamp((rpm - 1100) / 6150, 0, 1);
    const load = clamp(telem.throttle * 0.78 + (telem.downshiftBlipActive ? 0.55 : 0), 0, 1);
    const cutMul = telem.shiftCutActive ? 0.32 : 1.0;
    const exhAcoustics = clamp(this.settings.exhaustAcoustics, 0, 1.5);

    // Stream live telemetry to physical firing-order BMW P58 AudioWorkletProcessor
    if (this.workletReady && this.workletNode) {
      const params = this.workletNode.parameters as Map<string, AudioParam>;
      params.get('rpm')?.setTargetAtTime(rpm, now, 0.015);
      params.get('load')?.setTargetAtTime(load, now, 0.018);
      params.get('throttle')?.setTargetAtTime(clamp(telem.throttle, 0, 1), now, 0.015);
      params.get('boostBar')?.setTargetAtTime(Math.max(0, telem.boostBar), now, 0.02);
      params.get('speedMs')?.setTargetAtTime(Math.max(0, telem.speedMs), now, 0.02);
      params.get('gear')?.setValueAtTime(telem.gear, now);
      params.get('shiftCut')?.setValueAtTime(telem.shiftCutActive ? 1 : 0, now);
      params.get('downshiftBlip')?.setValueAtTime(telem.downshiftBlipActive ? 1 : 0, now);
      params.get('backfire')?.setValueAtTime(clamp(telem.backfireIntensity, 0, 1), now);
      params.get('exhaustAcoustics')?.setTargetAtTime(exhAcoustics, now, 0.03);

      this.workletEngineGain?.gain.setTargetAtTime(0.88, now, 0.04);
      this.workletExhaustGain?.gain.setTargetAtTime(0.82 + 0.32 * exhAcoustics, now, 0.04);
    } else {
      // Legacy oscillator fallback path (only active if AudioWorklet is unavailable)
      const fireHz = rpm / 20;
      this.subOsc?.frequency.setTargetAtTime(fireHz * 0.5, now, 0.02);
      this.fireOsc?.frequency.setTargetAtTime(fireHz, now, 0.02);
      this.collectorOsc?.frequency.setTargetAtTime(fireHz * 1.5, now, 0.02);
      this.harm2Osc?.frequency.setTargetAtTime(fireHz * 2.0, now, 0.02);
      this.harm3Osc?.frequency.setTargetAtTime(fireHz * 3.0, now, 0.02);

      this.subGain?.gain.setTargetAtTime((0.36 + 0.24 * load) * cutMul, now, 0.03);
      this.fireGain?.gain.setTargetAtTime((0.30 + 0.42 * load) * cutMul, now, 0.025);
      this.collectorGain?.gain.setTargetAtTime((0.12 + 0.22 * rpmNorm * (0.4 + 0.6 * load)) * cutMul, now, 0.03);
      this.harm2Gain?.gain.setTargetAtTime((0.14 + 0.34 * rpmNorm * (0.35 + 0.65 * load)) * cutMul, now, 0.03);
      this.harm3Gain?.gain.setTargetAtTime((0.06 + 0.28 * rpmNorm * load * (0.6 + 0.4 * exhAcoustics)) * cutMul, now, 0.03);

      this.intakeFilter1?.frequency.setTargetAtTime(380 + rpmNorm * 580 + load * 160, now, 0.03);
      this.intakeFilter2?.frequency.setTargetAtTime(1080 + rpmNorm * 1350 + load * 260, now, 0.03);
      this.intakeGain?.gain.setTargetAtTime((0.22 + 0.46 * load) * cutMul, now, 0.03);

      const pipeDelay = clamp(0.0048 - rpmNorm * 0.0012, 0.0028, 0.006);
      this.helmholtzDelay?.delayTime.setTargetAtTime(pipeDelay, now, 0.04);
      this.helmholtzFeedback?.gain.setTargetAtTime(clamp(0.18 + 0.28 * exhAcoustics, 0, 0.58), now, 0.04);
      this.exhaustLowShelf?.gain.setTargetAtTime(3.0 + 4.5 * exhAcoustics, now, 0.04);
      this.exhaustRaspPeak?.frequency.setTargetAtTime(1250 + rpmNorm * 1450, now, 0.03);
      this.exhaustRaspPeak?.gain.setTargetAtTime(2.0 + 6.5 * exhAcoustics * (0.35 + 0.65 * load), now, 0.03);
      this.exhaustLowpass?.frequency.setTargetAtTime(1450 + rpmNorm * 3200 + load * 1500, now, 0.03);
      this.exhaustOutGain?.gain.setTargetAtTime((0.36 + 0.44 * exhAcoustics) * (0.52 + 0.48 * load) * cutMul, now, 0.03);

      const boostNorm = clamp(telem.boostBar / 2.25, 0, 1);
      this.turboSineOsc?.frequency.setTargetAtTime(2150 + boostNorm * 4900, now, 0.035);
      this.turboSineGain?.gain.setTargetAtTime(boostNorm * boostNorm * 0.045, now, 0.04);
      this.turboNoiseFilter?.frequency.setTargetAtTime(2400 + boostNorm * 4400, now, 0.035);
      this.turboNoiseGain?.gain.setTargetAtTime(boostNorm * 0.14, now, 0.04);

      const gearMult = telem.gear === -1 ? 2.4 : Math.max(1, 7 - telem.gear) * 0.34 + 0.72;
      const whineHz = clamp(320 + telem.speedMs * 26 * gearMult, 320, 3450);
      const whineAmp = clamp((telem.speedMs / 36) * (0.025 + 0.055 * (load + (telem.brake > 0.1 ? 0.35 : 0))), 0, 0.085);
      this.gearWhineOsc?.frequency.setTargetAtTime(whineHz, now, 0.025);
      this.gearWhineFilter?.frequency.setTargetAtTime(whineHz * 1.15, now, 0.025);
      this.gearWhineGain?.gain.setTargetAtTime(telem.speedMs > 1.5 ? whineAmp : 0, now, 0.04);
    }

    // --- 5. Procedural Exhaust Overrun Pops, Shift Bangs, BOV Flutter & Landing Thump ---
    this.popCooldown = Math.max(0, this.popCooldown - dt);
    this.bovCooldown = Math.max(0, this.bovCooldown - dt);
    this.landingCooldown = Math.max(0, this.landingCooldown - dt);

    if (!this.workletReady) {
      if (telem.shiftCutActive && !this.prevShiftCut && rpm > 4600 && exhAcoustics > 0.1) {
        this.triggerExhaustPop(0.95, true);
        this.popCooldown = 0.09;
      } else if (telem.downshiftBlipActive && !this.prevDownshiftBlip && rpm > 3200 && exhAcoustics > 0.1) {
        this.triggerExhaustPop(0.75, false);
        this.popCooldown = 0.075;
      } else if (telem.backfireIntensity > 0.34 && this.popCooldown <= 0 && exhAcoustics > 0.1) {
        this.triggerExhaustPop(telem.backfireIntensity, false);
        this.popCooldown = 0.055 + Math.random() * 0.075;
      }

      const boostDrop = this.prevBoostBar - telem.boostBar;
      if (boostDrop > 0.18 && this.prevBoostBar > 0.65 && this.bovCooldown <= 0) {
        this.triggerTurboFlutter(boostDrop * 2.2);
        this.bovCooldown = 0.36;
      }
    }
    if (telem.landingImpactG > 0.35 && this.landingCooldown <= 0) {
      this.triggerLandingThump(telem.landingImpactG);
      this.landingCooldown = 0.28;
    }

    this.prevBoostBar = telem.boostBar;
    this.prevShiftCut = telem.shiftCutActive;
    this.prevDownshiftBlip = telem.downshiftBlipActive;

    // --- 6. Surface-Specific Tire & Road Acoustics ---
    let asphaltSlip = 0;
    let gravelEnergy = 0;
    let mudEnergy = 0;
    let mudWetness = 0;
    let sandEnergy = 0;

    for (let i = 0; i < telem.wheels.length; i++) {
      const w = telem.wheels[i];
      if (!w.inContact) continue;
      const spd = telem.speedMs;
      const slip = w.slipSpeedMs;
      if (w.surface === 'asphalt' || w.surface === 'curb') {
        asphaltSlip = Math.max(asphaltSlip, Math.max(0, slip - 1.6));
      } else if (w.surface === 'gravel') {
        gravelEnergy += clamp((spd * 0.045 + slip * 0.14) * 0.25, 0, 0.35);
      } else if (w.surface === 'mud') {
        mudEnergy += clamp((spd * 0.05 + slip * 0.15 + w.rutDepthM * 3.5) * 0.25, 0, 0.38);
        mudWetness = Math.max(mudWetness, w.wetness);
      } else if (w.surface === 'sand' || w.surface === 'grass') {
        sandEnergy += clamp((spd * 0.04 + slip * 0.12) * 0.25, 0, 0.35);
      }
    }

    const squealVol = clamp(asphaltSlip / 11, 0, 1) * 0.16;
    this.squealOsc?.frequency.setTargetAtTime(840 + clamp(asphaltSlip * 28, 0, 380), now, 0.03);
    this.squealFilter?.frequency.setTargetAtTime(900 + clamp(asphaltSlip * 30, 0, 420), now, 0.03);
    this.squealGain?.gain.setTargetAtTime(squealVol, now, 0.04);

    this.gravelFilter?.frequency.setTargetAtTime(1900 + clamp(telem.speedMs * 65, 0, 2200), now, 0.04);
    this.gravelGain?.gain.setTargetAtTime(clamp(gravelEnergy * 0.55, 0, 0.32), now, 0.04);

    this.mudSprayFilter?.frequency.setTargetAtTime(750 + mudWetness * 650 + clamp(telem.speedMs * 35, 0, 900), now, 0.04);
    this.mudSprayGain?.gain.setTargetAtTime(clamp(mudEnergy * (0.35 + mudWetness * 0.55), 0, 0.34), now, 0.04);
    this.mudBubbleFilter?.frequency.setTargetAtTime(160 + clamp(telem.speedMs * 10, 0, 180), now, 0.05);
    this.mudBubbleGain?.gain.setTargetAtTime(clamp(mudEnergy * 0.42, 0, 0.26), now, 0.05);

    this.sandFilter?.frequency.setTargetAtTime(1050 + clamp(telem.speedMs * 45, 0, 1300), now, 0.04);
    this.sandGain?.gain.setTargetAtTime(clamp(sandEnergy * 0.42, 0, 0.24), now, 0.04);
  }

  public silence(): void {
    if (!this.ctx || !this.masterGain) return;
    this.masterGain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.04);
  }

  public dispose(): void {
    this.disposed = true;
    this.workletNode?.disconnect();
    this.workletNode = null;
    this.workletReady = false;
    if (this.workletBlobUrl) {
      URL.revokeObjectURL(this.workletBlobUrl);
      this.workletBlobUrl = null;
    }
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }
    this.initialized = false;
  }
}
