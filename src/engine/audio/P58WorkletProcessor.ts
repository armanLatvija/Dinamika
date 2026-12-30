/**
 * Physical Firing-Order Web Audio AudioWorklet Synthesizer
 * Models the BMW M4 GT3 EVO's P58 3.0L Twin-Turbo Inline-6:
 *  - True 720° 4-stroke crank phase with 1-5-3-6-2-4 firing order (120° even spacing)
 *  - Twin-scroll banks (cylinders 1-2-3 front / 4-5-6 rear) with unequal runner micro-timing
 *  - Waveguide collector comb delays + asymmetric tanh titanium exhaust saturation
 *  - Deep throaty lower-mid harmonics + ~6,750 RPM shift-cut bang & overrun crackles
 *  - Twin-turbo spool whistle + lift-off compressor surge flutter ("stututu")
 *  - Xtrac straight-cut 6-speed sequential gearbox whine
 *
 * Outputs:
 *  - Output 0 (mono): Front engine bay / carbon intake + twin-turbo + Xtrac gearbox
 *  - Output 1 (mono): Rear titanium exhaust collector + combustion + pops/shift bangs
 */
export const P58_WORKLET_PROCESSOR_NAME = 'p58-gt3-engine-processor';

export const P58_WORKLET_PROCESSOR_CODE = `
class P58GT3EngineProcessor extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [
      { name: 'rpm', defaultValue: 1250, minValue: 600, maxValue: 8200, automationRate: 'k-rate' },
      { name: 'load', defaultValue: 0.1, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
      { name: 'throttle', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
      { name: 'boostBar', defaultValue: 0, minValue: 0, maxValue: 2.6, automationRate: 'k-rate' },
      { name: 'speedMs', defaultValue: 0, minValue: 0, maxValue: 120, automationRate: 'k-rate' },
      { name: 'gear', defaultValue: 1, minValue: -1, maxValue: 6, automationRate: 'k-rate' },
      { name: 'shiftCut', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
      { name: 'downshiftBlip', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
      { name: 'backfire', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
      { name: 'exhaustAcoustics', defaultValue: 0.92, minValue: 0, maxValue: 1.5, automationRate: 'k-rate' },
    ];
  }

  constructor() {
    super();
    this.sr = sampleRate;
    this.crankPhase = 0; // 0..1 across full 720° 4-stroke cycle

    // Smooth internal states (zipper-free audio-rate transitions)
    this.sRpm = 1250;
    this.sLoad = 0.1;
    this.sThrottle = 0;
    this.sBoost = 0;
    this.sSpeed = 0;
    this.sExh = 0.92;
    this.prevBoost = 0;

    // 1-5-3-6-2-4 firing order mapped to cylinder index 0..5 (720° cycle):
    // Cyl 1=0°, Cyl 5=120°, Cyl 3=240°, Cyl 6=360°, Cyl 2=480°, Cyl 4=600°
    this.firingOffsets = [
      0.0 / 6.0, // Cyl 1 (Bank A)
      4.0 / 6.0, // Cyl 2 (Bank A)
      2.0 / 6.0, // Cyl 3 (Bank A)
      5.0 / 6.0, // Cyl 4 (Bank B)
      1.0 / 6.0, // Cyl 5 (Bank B)
      3.0 / 6.0, // Cyl 6 (Bank B)
    ];
    // Subtle unequal-length manifold timing offsets & per-cylinder amplitude variation
    this.cylJitter = [0.000, -0.004, 0.003, -0.002, 0.004, -0.001];
    this.cylGain = [1.02, 0.96, 1.01, 0.98, 1.03, 0.95];
    this.cylBank = [0, 0, 0, 1, 1, 1]; // 0 = front twin-scroll (1-2-3), 1 = rear (4-5-6)

    // Waveguide exhaust collector comb buffers (Bank A, Bank B, Main Titanium Tailpipe)
    const maxDelay = Math.max(256, Math.ceil(this.sr * 0.02));
    this.bankABuf = new Float32Array(maxDelay);
    this.bankBBuf = new Float32Array(maxDelay);
    this.pipeBuf = new Float32Array(maxDelay);
    this.bufSize = maxDelay;
    this.bankIdx = 0;
    this.pipeIdx = 0;
    this.bankALp = 0;
    this.bankBLp = 0;
    this.pipeLp = 0;

    // Resonator / tonal filter states (throaty lower-mid chest + metallic rasp)
    this.chestLp = 0;
    this.chestHp = 0;
    this.raspLp = 0;
    this.raspHp = 0;
    this.intakeLp1 = 0;
    this.intakeHp1 = 0;
    this.intakeLp2 = 0;
    this.intakeHp2 = 0;

    // Turbo spool + lift-off compressor surge flutter ("stututu")
    this.turboPhase = 0;
    this.turboNoiseLp = 0;
    this.turboNoiseHp = 0;
    this.flutterEnv = 0;
    this.flutterPhase = 0;
    this.flutterCooldown = 0;

    // Xtrac straight-cut 6-speed gearbox whine phase
    this.gearPhase = 0;
    this.gearLp = 0;
    this.gearHp = 0;

    // Overrun crackle / shift-cut bang state
    this.popEnv = 0;
    this.popPitchPhase = 0;
    this.popPitchHz = 135;
    this.popCooldown = 0;
    this.prevShiftCut = 0;
    this.prevBlip = 0;

    // Deterministic fast LCG PRNG (zero Math.random GC overhead)
    this.rng = 0x1a2b3c4d;
  }

  nextNoise() {
    this.rng = (this.rng * 1664525 + 1013904223) >>> 0;
    return (this.rng / 2147483648) - 1.0;
  }

  softTanh(x) {
    const c = x > 4 ? 4 : (x < -4 ? -4 : x);
    const x2 = c * c;
    return c * (27 + x2) / (27 + 9 * x2);
  }

  readDelay(buf, writeIdx, delaySamples) {
    const d = delaySamples < 2 ? 2 : (delaySamples >= this.bufSize - 1 ? this.bufSize - 2 : delaySamples);
    const readPos = writeIdx - d;
    const base = readPos < 0 ? readPos + this.bufSize : readPos;
    const i0 = base | 0;
    const i1 = (i0 + 1) % this.bufSize;
    const frac = base - i0;
    return buf[i0] * (1 - frac) + buf[i1] * frac;
  }

  process(inputs, outputs, parameters) {
    const outEng = outputs[0] && outputs[0][0];
    const outExh = outputs[1] && outputs[1][0];
    if (!outEng && !outExh) return true;

    const len = (outEng || outExh).length;
    const sr = this.sr;
    const invSr = 1 / sr;

    const tRpm = parameters.rpm[0];
    const tLoad = parameters.load[0];
    const tThrottle = parameters.throttle[0];
    const tBoost = parameters.boostBar[0];
    const tSpeed = parameters.speedMs[0];
    const gear = Math.round(parameters.gear[0]);
    const shiftCut = parameters.shiftCut[0];
    const downshiftBlip = parameters.downshiftBlip[0];
    const backfire = parameters.backfire[0];
    const tExh = parameters.exhaustAcoustics[0];

    // Trigger shift-cut ignition bang (~6,750 RPM upshift) & overrun crackles
    if (shiftCut > 0.5 && this.prevShiftCut <= 0.5 && tRpm > 4200) {
      this.popEnv = Math.min(1.25, 0.85 + 0.3 * tExh);
      this.popPitchHz = 165;
      this.popPitchPhase = 0;
      this.popCooldown = sr * 0.08;
    } else if (downshiftBlip > 0.5 && this.prevBlip <= 0.5 && tRpm > 3000) {
      this.popEnv = Math.min(1.0, 0.58 + 0.25 * tExh);
      this.popPitchHz = 138;
      this.popPitchPhase = 0;
      this.popCooldown = sr * 0.07;
    } else if (backfire > 0.36 && this.popCooldown <= 0 && tExh > 0.1) {
      this.popEnv = Math.min(0.95, backfire * (0.55 + 0.45 * tExh));
      this.popPitchHz = 110 + (this.nextNoise() * 0.5 + 0.5) * 55;
      this.popPitchPhase = 0;
      this.popCooldown = sr * (0.048 + (this.nextNoise() * 0.5 + 0.5) * 0.072);
    }
    this.prevShiftCut = shiftCut;
    this.prevBlip = downshiftBlip;

    // Trigger twin-turbo compressor surge flutter ("stututu") on lift-off from boost
    const boostDrop = this.prevBoost - tBoost;
    if (boostDrop > 0.11 && this.prevBoost > 0.48 && tThrottle < 0.28 && this.flutterCooldown <= 0) {
      this.flutterEnv = Math.min(1.0, boostDrop * 3.8 + this.prevBoost * 0.35);
      this.flutterPhase = 0;
      this.flutterCooldown = sr * 0.32;
    }
    this.prevBoost = tBoost;

    // Xtrac straight-cut gear whine multiplier (lower gears whine louder & sharper)
    const gearMult = gear === -1 ? 2.45 : (Math.max(1, 7 - gear) * 0.32 + 0.78);
    const shiftMute = shiftCut > 0.5 ? 0.28 : 1.0;

    // Per-sample smoothing factors
    const kSlow = 1 - Math.exp(-32 * invSr);
    const kFast = 1 - Math.exp(-95 * invSr);

    for (let i = 0; i < len; i++) {
      this.sRpm += (tRpm - this.sRpm) * kSlow;
      this.sLoad += (tLoad - this.sLoad) * kFast;
      this.sThrottle += (tThrottle - this.sThrottle) * kFast;
      this.sBoost += (tBoost - this.sBoost) * kSlow;
      this.sSpeed += (tSpeed - this.sSpeed) * kSlow;
      this.sExh += (tExh - this.sExh) * kSlow;

      if (this.popCooldown > 0) this.popCooldown--;
      if (this.flutterCooldown > 0) this.flutterCooldown--;

      const rpmNorm = Math.max(0, Math.min(1, (this.sRpm - 1050) / 6200));
      const load = this.sLoad;
      const noise = this.nextNoise();

      // Advance 720° 4-stroke crank phase (1 cycle per 2 crank revolutions)
      this.crankPhase += (this.sRpm / 120.0) * invSr;
      if (this.crankPhase >= 1.0) this.crankPhase -= 1.0;

      // 1. Physical 6-cylinder firing-order combustion pulses (1-5-3-6-2-4)
      let bankA = 0;
      let bankB = 0;
      const pulseSharpness = 0.052 - rpmNorm * 0.015; // sharper combustion pressure spike at high RPM

      for (let c = 0; c < 6; c++) {
        let p = this.crankPhase - this.firingOffsets[c] - this.cylJitter[c];
        if (p < 0) p += 1.0;
        if (p >= 1.0) p -= 1.0;

        // Pressure wave: fast combustion rise + rich expansion stroke decay + subtle harmonic bark
        let cyl = 0;
        if (p < 0.24) {
          const rise = Math.min(1.0, p / (pulseSharpness * 0.24));
          const env = rise * rise * Math.exp(-p * (14.5 - load * 4.5));
          const harmonic =
            Math.sin(p * 37.699) * 0.58 + // primary pressure lobe
            Math.sin(p * 75.398 + 0.45) * (0.28 + load * 0.18) + // throaty 2nd harmonic
            Math.sin(p * 113.097) * (0.12 + rpmNorm * 0.16); // metallic race bite
          const flameNoise = noise * (0.09 + load * 0.14);
          cyl = (env * (0.85 + harmonic + flameNoise)) * this.cylGain[c];
        }
        // Subtle exhaust valve blowdown rumble tail
        if (p >= 0.18 && p < 0.42) {
          const bp = p - 0.18;
          cyl += Math.sin(bp * 26.2) * Math.exp(-bp * 16.0) * 0.16 * (0.5 + load * 0.5);
        }

        if (this.cylBank[c] === 0) bankA += cyl;
        else bankB += cyl;
      }

      // Twin-scroll manifold subtle asymmetry + deep inline-6 crankshaft half-order growl
      const crankSub = Math.sin(this.crankPhase * 12.56637) * (0.24 + 0.18 * load)
        + Math.sin(this.crankPhase * 6.28318) * (0.10 + 0.08 * load);
      const fireOrderFundamental = Math.sin(this.crankPhase * 37.69911) * (0.16 + 0.18 * load);

      // Bank A & B unequal collector waveguide comb delays (~3.4ms & ~3.95ms)
      const dA = sr * (0.0034 - rpmNorm * 0.0005);
      const dB = sr * (0.00395 - rpmNorm * 0.0006);
      const readA = this.readDelay(this.bankABuf, this.bankIdx, dA);
      const readB = this.readDelay(this.bankBBuf, this.bankIdx, dB);
      this.bankALp += (readA - this.bankALp) * 0.36;
      this.bankBLp += (readB - this.bankBLp) * 0.34;
      this.bankABuf[this.bankIdx] = bankA * shiftMute + this.bankALp * 0.28;
      this.bankBBuf[this.bankIdx] = bankB * shiftMute + this.bankBLp * 0.28;
      this.bankIdx++;
      if (this.bankIdx >= this.bufSize) this.bankIdx = 0;

      const collectorSum = (bankA + bankB) * 0.52 * shiftMute
        + (this.bankALp + this.bankBLp) * 0.26
        + (crankSub + fireOrderFundamental) * shiftMute;

      // 2. Rear Titanium Exhaust: Helmholtz standing-wave pipe + asymmetric saturation
      const pipeDelay = sr * (0.0046 - rpmNorm * 0.0012);
      const pipeRead = this.readDelay(this.pipeBuf, this.pipeIdx, pipeDelay);
      this.pipeLp += (pipeRead - this.pipeLp) * (0.28 + rpmNorm * 0.14);

      const drive = 1.65 + load * 1.45 + this.sExh * 0.65;
      const satExh = this.softTanh(collectorSum * drive + 0.11 * load) - 0.07 * load;
      this.pipeBuf[this.pipeIdx] = satExh + this.pipeLp * (0.24 + 0.20 * Math.min(1.2, this.sExh));
      this.pipeIdx++;
      if (this.pipeIdx >= this.bufSize) this.pipeIdx = 0;

      // Deep throaty lower-mid chest (~135 Hz) & titanium rasp (~1.5 kHz)
      const chestCut = Math.min(0.45, (145 + rpmNorm * 95) * 6.28318 * invSr);
      this.chestLp += (satExh - this.chestLp) * chestCut;
      this.chestHp += (this.chestLp - this.chestHp) * (chestCut * 0.35);
      const chest = this.chestLp - this.chestHp;

      const raspCut = Math.min(0.75, (1250 + rpmNorm * 1300) * 6.28318 * invSr);
      this.raspLp += (satExh - this.raspLp) * raspCut;
      this.raspHp += (this.raspLp - this.raspHp) * (raspCut * 0.45);
      const rasp = this.raspLp - this.raspHp;

      // Overrun crackle / shift-cut bang
      let popOut = 0;
      if (this.popEnv > 0.001) {
        this.popPitchPhase += this.popPitchHz * invSr;
        this.popPitchHz = Math.max(42, this.popPitchHz * (1 - 22 * invSr));
        const thump = Math.sin(this.popPitchPhase * 6.28318) * 0.72;
        const crack = noise * 0.62;
        popOut = (thump + crack) * this.popEnv;
        this.popEnv *= 1 - 28 * invSr;
      }

      const exhaustSignal = this.softTanh(
        (satExh * 0.48 + this.pipeLp * 0.28 + chest * (0.55 + 0.35 * this.sExh) + rasp * (0.28 + 0.42 * load * this.sExh))
        * (0.48 + 0.44 * load)
        + popOut * 0.92
      );

      // 3. Front Carbon Airbox Intake Formants
      const rawIntake = (collectorSum * 0.72 + noise * (0.14 * this.sThrottle));
      const inCut1 = Math.min(0.65, (390 + rpmNorm * 560 + load * 150) * 6.28318 * invSr);
      this.intakeLp1 += (rawIntake - this.intakeLp1) * inCut1;
      this.intakeHp1 += (this.intakeLp1 - this.intakeHp1) * (inCut1 * 0.45);
      const f1 = this.intakeLp1 - this.intakeHp1;

      const inCut2 = Math.min(0.75, (1120 + rpmNorm * 1350 + load * 280) * 6.28318 * invSr);
      this.intakeLp2 += (rawIntake - this.intakeLp2) * inCut2;
      this.intakeHp2 += (this.intakeLp2 - this.intakeHp2) * (inCut2 * 0.5);
      const f2 = this.intakeLp2 - this.intakeHp2;

      const intakeSignal = (f1 * 0.52 + f2 * 0.34) * (0.34 + 0.52 * load);

      // 4. Twin-Turbo Spool Whistle + Lift-Off Compressor Surge Flutter ("stututu")
      const boostNorm = Math.max(0, Math.min(1, this.sBoost / 2.25));
      const turboHz = 2150 + boostNorm * 4950;
      this.turboPhase += turboHz * invSr;
      if (this.turboPhase >= 1.0) this.turboPhase -= 1.0;
      const turboWhistle = Math.sin(this.turboPhase * 6.28318) * boostNorm * boostNorm * 0.055;

      const tbCut = Math.min(0.82, (2400 + boostNorm * 4100) * 6.28318 * invSr);
      this.turboNoiseLp += (noise - this.turboNoiseLp) * tbCut;
      this.turboNoiseHp += (this.turboNoiseLp - this.turboNoiseHp) * (tbCut * 0.65);
      const turboHiss = (this.turboNoiseLp - this.turboNoiseHp) * boostNorm * 0.22;

      let flutterOut = 0;
      if (this.flutterEnv > 0.002) {
        this.flutterPhase += 15.5 * invSr; // ~15.5 Hz classic turbo surge chop
        const chop = Math.pow(Math.max(0, Math.sin(this.flutterPhase * 6.28318)), 1.6);
        flutterOut = (this.turboNoiseLp - this.turboNoiseHp) * chop * this.flutterEnv * 0.85;
        this.flutterEnv *= 1 - 5.2 * invSr;
      }

      // 5. Xtrac Straight-Cut 6-Speed Sequential Gearbox Whine
      const whineHz = Math.max(280, Math.min(3500, 310 + this.sSpeed * 27 * gearMult));
      this.gearPhase += whineHz * invSr;
      if (this.gearPhase >= 1.0) this.gearPhase -= 1.0;
      const sawTooth = this.gearPhase * 2 - 1;
      const gearCut = Math.min(0.82, whineHz * 1.15 * 6.28318 * invSr);
      this.gearLp += (sawTooth - this.gearLp) * gearCut;
      this.gearHp += (this.gearLp - this.gearHp) * (gearCut * 0.72);
      const whineDrive = this.sSpeed > 1.2 ? Math.min(1, this.sSpeed / 32) : 0;
      const gearWhine = (this.gearLp - this.gearHp) * whineDrive * (0.045 + 0.095 * load);

      const engineSignal = this.softTanh(
        intakeSignal * 0.82 + turboWhistle + turboHiss + flutterOut + gearWhine
      );

      if (outEng) outEng[i] = engineSignal;
      if (outExh) outExh[i] = exhaustSignal;
    }

    return true;
  }
}

registerProcessor('${P58_WORKLET_PROCESSOR_NAME}', P58GT3EngineProcessor);
`;
