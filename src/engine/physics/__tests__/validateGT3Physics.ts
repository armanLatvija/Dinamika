/**
 * Headless Automated GT3 Vehicle Physics Validation Suite (BMW M4 GT3 Spec)
 * Runs natively in Node.js 24 at 360 Hz fixed sub-stepping.
 *
 * Tests:
 *  1. Static settle test (10s @ 360 Hz): sum(Fz) === m*g, 51/49 F/R balance, zero drift/jitter
 *  2. Load sensitivity test: mu(Fz) collapses near Fz_min and strictly decreases from Fz_min -> Fz0 -> Fz_max -> overload
 *  3. Combined slip test: simultaneous ~80% braking sharply reduces lateral force along friction ellipse
 *  4. Multi-layer thermal & ideal-gas PSI test: lock-up spike, sustained cornering heat/PSI rise, coasting cooling
 *  5. Steady-state skidpad test: realistic GT3 lateral G (low speed 1.4-1.65G, high speed w/ aero 1.8-2.25G)
 */

import { GRAVITY, DEG2RAD, Vec3 } from '../PhysicsMath.ts';
import { DEFAULT_BMW_M4_GT3_PARAMS, BMW_M4_GT3_SPEC } from '../BMWM4GT3Preset.ts';
import { VehicleController, PHYSICS_FIXED_DT } from '../VehicleController.ts';
import { evaluateSteadyStateTire } from '../TireModel.ts';
import { TireThermo } from '../TireThermo.ts';

let passed = 0;
let failed = 0;

function assert(condition: boolean, label: string, detail: string): void {
  if (condition) {
    console.log(`  PASS  ${label} (${detail})`);
    passed++;
  } else {
    console.error(`  FAIL  ${label} (${detail})`);
    failed++;
  }
}

console.log('\n================================================================');
console.log('  DINAMIKA ENGINE — HEADLESS GT3 PHYSICS VALIDATION (360 Hz)');
console.log('================================================================\n');

// ------------------------------------------------------------------
// TEST 1: Static Settle Test (10 seconds @ 360 Hz = 3,600 substeps)
// ------------------------------------------------------------------
console.log('1. Static Settle Test (10s @ 360 Hz, BMW M4 GT3 1300 kg, 51/49 F/R)');
{
  const ctrl = new VehicleController({ ...DEFAULT_BMW_M4_GT3_PARAMS });
  ctrl.reset(new Vec3(0, 0, 0), 0);

  let posAt2s = new Vec3();
  let finalOut = ctrl.stepSubstep(PHYSICS_FIXED_DT, { throttle: 0, brake: 0, steer: 0, handbrake: 0 });
  let maxSpeedAfter2s = 0;

  const totalSteps = 3600;
  for (let i = 0; i < totalSteps; i++) {
    finalOut = ctrl.stepSubstep(PHYSICS_FIXED_DT, { throttle: 0, brake: 0, steer: 0, handbrake: 0 });
    if (i === 720) {
      posAt2s = ctrl.body.position.clone();
    }
    if (i > 720) {
      const spd = ctrl.body.linearVelocity.length();
      if (spd > maxSpeedAfter2s) maxSpeedAfter2s = spd;
    }
  }

  const w = finalOut.telemetry.wheels;
  const sumFz = w[0].fz + w[1].fz + w[2].fz + w[3].fz;
  const expectedW = DEFAULT_BMW_M4_GT3_PARAMS.mass * GRAVITY;
  const errPct = (Math.abs(sumFz - expectedW) / expectedW) * 100;
  const frontShare = (w[0].fz + w[1].fz) / sumFz;
  const driftM = Math.hypot(
    ctrl.body.position.x - posAt2s.x,
    ctrl.body.position.z - posAt2s.z,
  );

  assert(errPct < 0.25, 'Sum(Fz) equals mass * g', `sumFz=${sumFz.toFixed(1)} N vs ${expectedW.toFixed(1)} N (err=${errPct.toFixed(3)}%)`);
  assert(Math.abs(frontShare - 0.51) < 0.005, 'Front/Rear weight distribution 51/49', `front=${(frontShare * 100).toFixed(2)}% rear=${((1 - frontShare) * 100).toFixed(2)}%`);
  assert(driftM < 0.001, 'Zero horizontal drift over 8s', `drift=${driftM.toExponential(2)} m`);
  assert(maxSpeedAfter2s < 0.005, 'Zero bounce/jitter after settling', `maxSpeed=${maxSpeedAfter2s.toFixed(4)} m/s`);
  console.log(`   Corner loads: FL=${w[0].fz}N FR=${w[1].fz}N RL=${w[2].fz}N RR=${w[3].fz}N | Defl=${w[0].verticalDeflectionMm}mm`);
}

// ------------------------------------------------------------------
// TEST 2: Load Sensitivity & Fz_min / Fz_max Windows
// ------------------------------------------------------------------
console.log('\n2. Nonlinear Load Sensitivity Test (TireModel MF-Tyre)');
{
  const loads = [80, 450, 2000, 3600, 6000, 8500, 10500];
  const peakMus: number[] = [];

  for (const fz of loads) {
    let maxFy = 0;
    for (let deg = 0.5; deg <= 16; deg += 0.25) {
      const r = evaluateSteadyStateTire(fz, 0, deg * DEG2RAD, 1.44, 0.14);
      if (Math.abs(r.fy) > maxFy) maxFy = Math.abs(r.fy);
    }
    const mu = maxFy / fz;
    peakMus.push(mu);
    console.log(`   Fz=${String(fz).padStart(5)} N -> peak mu=${mu.toFixed(3)} (maxFy=${maxFy.toFixed(0)} N)`);
  }

  assert(peakMus[0] < 0.45 * peakMus[3], 'Grip collapses below Fz_min (80 N)', `mu(80N)=${peakMus[0].toFixed(3)} vs 0.45*mu(Fz0)=${(0.45 * peakMus[3]).toFixed(3)}`);
  let monotonic = true;
  for (let i = 1; i < peakMus.length - 1; i++) {
    if (!(peakMus[i] > peakMus[i + 1])) monotonic = false;
  }
  assert(monotonic, 'Peak mu strictly decreases from Fz_min -> Fz0 -> Fz_max -> overload', peakMus.slice(1).map((m) => m.toFixed(3)).join(' > '));
}

// ------------------------------------------------------------------
// TEST 3: Combined Slip (Friction Ellipse)
// ------------------------------------------------------------------
console.log('\n3. Combined Slip Test (Fz=3600 N, alpha=6.0° + ~80% braking)');
{
  const fz = 3600;
  const alpha = 6.0 * DEG2RAD;
  const pureLat = evaluateSteadyStateTire(fz, 0, alpha);
  // Find pure peak longitudinal braking force
  let fxPeak = 0;
  for (let k = 0; k <= 0.2; k += 0.002) {
    const r = evaluateSteadyStateTire(fz, -k, 0);
    if (Math.abs(r.fx) > fxPeak) fxPeak = Math.abs(r.fx);
  }
  const combined = evaluateSteadyStateTire(fz, -0.076, alpha);
  const fyPure = Math.abs(pureLat.fy);
  const fyComb = Math.abs(combined.fy);
  const fxComb = Math.abs(combined.fx);
  const fyRetention = fyComb / fyPure;
  const fxFraction = fxComb / fxPeak;

  assert(fxFraction >= 0.60, 'Simultaneous braking delivers high longitudinal force', `|Fx|=${fxComb.toFixed(0)} N (${(fxFraction * 100).toFixed(1)}% of peak ${fxPeak.toFixed(0)} N)`);
  assert(fyRetention < 0.85, 'Heavy braking steals lateral grip via friction ellipse', `|Fy|=${fyComb.toFixed(0)} N (${(fyRetention * 100).toFixed(1)}% of pure ${fyPure.toFixed(0)} N)`);
  const ellipseNorm = Math.hypot(fxComb / fxPeak, fyComb / (fz * pureLat.muPeak));
  assert(ellipseNorm <= 1.05, 'Combined vector stays inside friction ellipse', `ellipseNorm=${ellipseNorm.toFixed(3)}`);
}

// ------------------------------------------------------------------
// TEST 4: Multi-Layer Tire Thermodynamics & Ideal Gas Law PSI
// ------------------------------------------------------------------
console.log('\n4. Multi-Layer Tire Thermodynamics & Dynamic PSI Test');
{
  // A) Cold lock-up flash heat spike
  const lockThermo = new TireThermo(22.6, 24, false);
  const startSurf = (lockThermo.tempInnerC + lockThermo.tempMiddleC + lockThermo.tempOuterC) / 3;
  const startCarcass = lockThermo.tempCarcassC;

  for (let i = 0; i < Math.round(1.5 / PHYSICS_FIXED_DT); i++) {
    lockThermo.step(PHYSICS_FIXED_DT, {
      fz: 4800,
      fx: -6200,
      fy: 0,
      vsx: -36, // heavy wheel lock-up at ~130 km/h
      vsy: 0,
      wheelSpeedMs: 36,
      verticalDeflectionM: 0.017,
      lateralFlexM: 0,
      camberRad: -3.5 * DEG2RAD,
      sideSign: 1,
      brakePowerWatts: 45000,
      ambientTempC: 24,
      trackTempC: 32,
      coldPressurePsi: 22.6,
    });
  }
  const endSurfLock = (lockThermo.tempInnerC + lockThermo.tempMiddleC + lockThermo.tempOuterC) / 3;
  const dSurfLock = endSurfLock - startSurf;
  const dCarcLock = lockThermo.tempCarcassC - startCarcass;

  assert(dSurfLock > 25, 'Lock-up spikes Surface flash temp (> +25°C in 1.5s)', `dSurf=+${dSurfLock.toFixed(1)}°C`);
  assert(dCarcLock < 15, 'Bulk Carcass lags behind Surface during brief lock-up', `dCarcass=+${dCarcLock.toFixed(1)}°C`);

  // B) Sustained loaded cornering warms Carcass & raises Ideal Gas Law hot PSI
  const cornThermo = new TireThermo(22.6, 24, false);
  const startPsi = cornThermo.psiHot;
  for (let i = 0; i < Math.round(25 / PHYSICS_FIXED_DT); i++) {
    cornThermo.step(PHYSICS_FIXED_DT, {
      fz: 4900,
      fx: -800,
      fy: -6100,
      vsx: -0.9,
      vsy: 4.8,
      wheelSpeedMs: 42,
      verticalDeflectionM: 0.018,
      lateralFlexM: -0.025,
      camberRad: -3.5 * DEG2RAD,
      sideSign: 1,
      brakePowerWatts: 18000,
      ambientTempC: 24,
      trackTempC: 32,
      coldPressurePsi: 22.6,
    });
  }
  const expectedPsi = 22.6 * ((cornThermo.tempCoreC + 273.15) / (24 + 273.15));
  const dPsi = cornThermo.psiHot - startPsi;
  assert(cornThermo.tempCarcassC > 48, 'Sustained cornering warms Bulk Carcass', `carcass=${cornThermo.tempCarcassC.toFixed(1)}°C, core=${cornThermo.tempCoreC.toFixed(1)}°C`);
  assert(dPsi > 1.2 && Math.abs(cornThermo.psiHot - expectedPsi) < 0.05, 'Hot PSI follows Ideal Gas Law (+>1.2 PSI)', `psi=${cornThermo.psiHot.toFixed(2)} (dPsi=+${dPsi.toFixed(2)}, expected=${expectedPsi.toFixed(2)})`);

  // C) Coasting cools hot Surface back toward ambient/track temp
  const hotBeforeCoast = (cornThermo.tempInnerC + cornThermo.tempMiddleC + cornThermo.tempOuterC) / 3;
  for (let i = 0; i < Math.round(10 / PHYSICS_FIXED_DT); i++) {
    cornThermo.step(PHYSICS_FIXED_DT, {
      fz: 3600,
      fx: 0,
      fy: 0,
      vsx: 0,
      vsy: 0,
      wheelSpeedMs: 50,
      verticalDeflectionM: 0.013,
      lateralFlexM: 0,
      camberRad: -3.5 * DEG2RAD,
      sideSign: 1,
      brakePowerWatts: 0,
      ambientTempC: 24,
      trackTempC: 32,
      coldPressurePsi: 22.6,
    });
  }
  const afterCoastSurf = (cornThermo.tempInnerC + cornThermo.tempMiddleC + cornThermo.tempOuterC) / 3;
  assert(afterCoastSurf < hotBeforeCoast - 10, 'Coasting cools hot Surface temp toward ambient/track', `${hotBeforeCoast.toFixed(1)}°C -> ${afterCoastSurf.toFixed(1)}°C`);
}

// ------------------------------------------------------------------
// TEST 5: Steady-State Skidpad (Low-Speed vs High-Speed Aero)
// ------------------------------------------------------------------
console.log('\n5. Steady-State Skidpad Test (BMW M4 GT3 @ 360 Hz, warm Pirelli DHF)');
{
  const runSkidpad = (targetSpeedMs: number): { peakLatG: number; downforceN: number } => {
    const ctrl = new VehicleController({
      ...DEFAULT_BMW_M4_GT3_PARAMS,
      tireWarmers: true,
      tcEnabled: true,
      tcLevel: 2,
    });
    ctrl.reset(new Vec3(0, 0, 0), 0);

    // Initialize directly at target forward speed so we test pure steady-state cornering
    ctrl.body.linearVelocity.set(0, 0, targetSpeedMs);
    for (let i = 0; i < 4; i++) {
      const r = i < 2 ? BMW_M4_GT3_SPEC.frontFreeRadius : BMW_M4_GT3_SPEC.rearFreeRadius;
      ctrl.drivetrain.wheelOmegas[i] = targetSpeedMs / (r - 0.014);
    }
    // Select sensible gear for target speed
    ctrl.drivetrain.gear = targetSpeedMs > 50 ? 5 : 2;

    let bestSteadyG = 0;
    let bestDownforce = 0;

    // Sweep steering gently to find true steady-state lateral acceleration peak
    for (let deg = 1.0; deg <= 11.0; deg += 0.5) {
      ctrl.body.linearVelocity.set(0, 0, targetSpeedMs);
      ctrl.body.angularVelocity.zero();
      ctrl.body.orientation.identity();
      ctrl.body.updateDerived();
      const rawSteerRad = deg * DEG2RAD;
      let sumLatG = 0;
      let count = 0;
      let lastDf = 0;

      for (let s = 0; s < 540; s++) {
        // Gentle speed-maintaining throttle P-controller
        const vFwd = ctrl.body.linearVelocity.dot(ctrl.body.basisForward);
        const thr = Math.max(0, Math.min(1, 0.25 + (targetSpeedMs - vFwd) * 0.15));
        const out = ctrl.stepSubstep(PHYSICS_FIXED_DT, {
          throttle: thr,
          brake: 0,
          steer: 0,
          rawSteerRad,
          handbrake: 0,
        });
        if (s > 320 && s < 500) {
          // True centripetal acceleration magnitude = |v_fwd * omega_yaw| / g
          const centripG = Math.abs(vFwd * ctrl.body.angularVelocity.y) / GRAVITY;
          if (Math.abs(out.telemetry.lateralG) < 3.5) {
            sumLatG += centripG;
            count++;
            lastDf = out.telemetry.aeroDownforceN;
          }
        }
      }
      const avgG = count > 0 ? sumLatG / count : 0;
      if (avgG > bestSteadyG) {
        bestSteadyG = avgG;
        bestDownforce = lastDf;
      }
    }
    return { peakLatG: bestSteadyG, downforceN: bestDownforce };
  };

  const lowSpeed = runSkidpad(25); // 90 km/h
  const highSpeed = runSkidpad(62); // 223 km/h

  assert(
    lowSpeed.peakLatG >= 1.38 && lowSpeed.peakLatG <= 1.72,
    'Low-speed (90 km/h) skidpad peak G in GT3 range (~1.4–1.65G)',
    `peak=${lowSpeed.peakLatG.toFixed(2)}G, downforce=${lowSpeed.downforceN} N`,
  );
  assert(
    highSpeed.peakLatG >= 1.78 && highSpeed.peakLatG <= 2.30,
    'High-speed (223 km/h) aero skidpad peak G in GT3 range (~1.8–2.25G)',
    `peak=${highSpeed.peakLatG.toFixed(2)}G, downforce=${highSpeed.downforceN} N`,
  );
  assert(
    highSpeed.peakLatG > lowSpeed.peakLatG + 0.25,
    'GT3 aero downforce meaningfully raises high-speed cornering G',
    `delta=+${(highSpeed.peakLatG - lowSpeed.peakLatG).toFixed(2)}G`,
  );
}

// ------------------------------------------------------------------
// TEST 6: Steep Hill + Boundary Wall Bounce + Reverse Rollback Stress Test
// ------------------------------------------------------------------
console.log('\n6. Steep Hill Climb + Boundary Wall Bounce + Rollback Stress Test (360 Hz)');
{
  // Synthetic flat pad (r <= 40m) rising into steep 30° hill with circular wall at r = 80m
  const hillGround = (x: number, z: number) => {
    const r = Math.hypot(x, z);
    const slope = 0.55; // ~29° steep perimeter hill
    const h = r <= 40 ? 0 : (r - 40) * slope;
    const nx = r <= 40 ? 0 : -(x / r) * slope;
    const nz = r <= 40 ? 0 : -(z / r) * slope;
    const normal = new Vec3(nx, 1, nz).normalize();
    return { height: h, normal, surface: (r <= 40 ? 'asphalt' : 'grass') as 'asphalt' | 'grass', gripScale: r <= 40 ? 1 : 0.5 };
  };
  const hillBoundary = (x: number, z: number) => {
    const r = Math.hypot(x, z);
    const limit = 62;
    if (r > limit && r > 0.001) {
      const nx = -x / r;
      const nz = -z / r;
      return { collided: true, pushWorldX: nx * (r - limit), pushWorldZ: nz * (r - limit), normalWorldX: nx, normalWorldZ: nz };
    }
    return null;
  };

  const ctrl = new VehicleController({ ...DEFAULT_BMW_M4_GT3_PARAMS }, hillGround, hillBoundary);
  ctrl.reset(new Vec3(0, 0, 0), 0);
  // Launch straight up the hill at 55 m/s (~200 km/h) into the wall, then release throttle to roll backward
  ctrl.body.linearVelocity.set(0, 0, 55);

  let anyNonFinite = false;
  let maxSpeed = 0;
  let maxAngSpeed = 0;
  let hitWall = false;

  for (let i = 0; i < 360 * 6; i++) {
    const throttle = i < 360 * 1.4 ? 1 : 0;
    const out = ctrl.stepSubstep(PHYSICS_FIXED_DT, { throttle, brake: 0, steer: 0, handbrake: 0 });
    if (out.impact || out.telemetry.damageLevel > 0.05) hitWall = true;
    const p = ctrl.body.position;
    const v = ctrl.body.linearVelocity;
    const w = ctrl.body.angularVelocity;
    const q = ctrl.body.orientation;
    if (
      !Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z) ||
      !Number.isFinite(v.x) || !Number.isFinite(v.y) || !Number.isFinite(v.z) ||
      !Number.isFinite(w.x) || !Number.isFinite(w.y) || !Number.isFinite(w.z) ||
      !Number.isFinite(q.w)
    ) {
      anyNonFinite = true;
      break;
    }
    const spd = v.length();
    const ang = w.length();
    if (spd > maxSpeed) maxSpeed = spd;
    if (ang > maxAngSpeed) maxAngSpeed = ang;
  }

  assert(!anyNonFinite && hitWall, 'Zero NaN/Infinity during high-speed hill wall bounce & rollback', `anyNonFinite=${anyNonFinite}, hitWall=${hitWall}`);
  assert(maxSpeed <= 125.1, 'Linear speed stays strictly bounded during hill crash', `maxSpeed=${maxSpeed.toFixed(1)} m/s`);
  assert(maxAngSpeed <= 8.1, 'Angular velocity stays strictly bounded (no gyro blow-up)', `maxAngSpeed=${maxAngSpeed.toFixed(2)} rad/s`);
}

// ------------------------------------------------------------------
// TEST 7: Hybrid Soft-Body Crash & Deforming Collision Hull Test
// ------------------------------------------------------------------
console.log('\n7. Hybrid Soft-Body Crash & Deforming Collision Hull Test (100 km/h -> Box)');
{
  // Place a solid rigid concrete wall block directly ahead at z = 6..10, x = -4..4, y = 0..3
  const wallObstacle = (pt: Vec3) => {
    const px = 4 - Math.abs(pt.x);
    if (px <= 0) return null;
    const py = 1.5 - Math.abs(pt.y - 1.5);
    if (py <= 0) return null;
    const pz = 2 - Math.abs(pt.z - 8);
    if (pz <= 0) return null;
    const pen = Math.min(px, py, pz);
    const nx = pen === px ? (pt.x >= 0 ? 1 : -1) : 0;
    const ny = pen === py ? (pt.y >= 1.5 ? 1 : -1) : 0;
    const nz = pen === pz ? (pt.z >= 8 ? 1 : -1) : 0;
    return { penetration: pen, normalWorld: new Vec3(nx, ny, nz) };
  };

  const ctrl = new VehicleController({ ...DEFAULT_BMW_M4_GT3_PARAMS });
  ctrl.setObstacleQuery(wallObstacle);
  ctrl.reset(new Vec3(0, 0, 0), 0);
  // Launch straight at the wall at 28 m/s (~100 km/h)
  ctrl.body.linearVelocity.set(0, 0, 28);

  let finalOut = ctrl.stepSubstep(PHYSICS_FIXED_DT, { throttle: 0, brake: 0, steer: 0, handbrake: 0 });
  let anyNonFinite = false;
  let maxReboundZ = 0;

  for (let i = 0; i < 360 * 2.0; i++) {
    finalOut = ctrl.stepSubstep(PHYSICS_FIXED_DT, { throttle: 0, brake: 0, steer: 0, handbrake: 0 });
    if (
      !Number.isFinite(ctrl.body.position.x) ||
      !Number.isFinite(ctrl.body.position.z) ||
      !Number.isFinite(ctrl.body.orientation.w)
    ) {
      anyNonFinite = true;
      break;
    }
    if (ctrl.body.linearVelocity.z < maxReboundZ) {
      maxReboundZ = ctrl.body.linearVelocity.z;
    }
  }

  const frontNode = finalOut.crashNodes.find((n) => n.id === 'frontCenter');
  const frontLeftNode = finalOut.crashNodes.find((n) => n.id === 'frontLeft');
  const frontRightNode = finalOut.crashNodes.find((n) => n.id === 'frontRight');
  const rearCenterNode = finalOut.crashNodes.find((n) => n.id === 'rearCenter');
  const frontDeformM = frontNode ? frontNode.deformLocal.length() : 0;
  const frontCompress = frontNode?.axialCompress ?? 1.0;
  const poleFinite = Boolean(
    frontNode?.poleBiasLocal &&
      Number.isFinite(frontNode.poleBiasLocal.x) &&
      Number.isFinite(frontNode.poleBiasLocal.y) &&
      Number.isFinite(frontNode.poleBiasLocal.z),
  );

  assert(
    !anyNonFinite && finalOut.telemetry.damageLevel > 0.1,
    'Soft-body crash absorbs impact into plastic damage',
    `damage=${finalOut.telemetry.damageLevel.toFixed(2)}, anyNonFinite=${anyNonFinite}`,
  );
  assert(
    frontDeformM > 0.08 && Boolean(frontNode && frontNode.deformLocal.z < -0.05),
    'Collision hull shrinks inward following deformation',
    `frontCenter deform=${frontDeformM.toFixed(3)} m (dz=${frontNode?.deformLocal.z.toFixed(3) ?? '0'} m)`,
  );
  assert(
    Math.abs(maxReboundZ) < 12.0,
    'Energy-absorbing crush prevents hard elastic rebound',
    `maxRebound=${Math.abs(maxReboundZ).toFixed(2)} m/s (vs 28.0 m/s impact)`,
  );
  assert(
    Boolean(
      frontNode &&
        frontLeftNode &&
        frontRightNode &&
        rearCenterNode &&
        frontLeftNode.crushRatio > 0.05 &&
        frontRightNode.crushRatio > 0.05 &&
        rearCenterNode.crushRatio < 0.001 &&
        frontCompress < 1.0 &&
        poleFinite,
    ),
    'Head-on crash buckles all 3 front IK rails & outputs valid IK state while rear stays clean',
    `FL=${frontLeftNode?.crushRatio.toFixed(2)}, FC=${frontNode?.crushRatio.toFixed(2)}, FR=${frontRightNode?.crushRatio.toFixed(2)}, RC=${rearCenterNode?.crushRatio.toFixed(2)}, compress=${frontCompress.toFixed(3)}`,
  );
}

// =========================================================================
// TEST 8: Oblique Front-Left Corner Crash & Asymmetric Alignment Damage
// =========================================================================
console.log('\n[TEST 8] Oblique Front-Left IK Corner Crash & Alignment Reset');
{
  const cornerObstacle = (pt: Vec3) => {
    // Angled rigid barrier positioned ahead of the front-left corner (+X, +Z)
    const minX = 0.25;
    const maxX = 4.0;
    const minZ = 6.5;
    const maxZ = 10.0;
    if (pt.x < minX || pt.x > maxX || pt.z < minZ || pt.z > maxZ || pt.y < 0 || pt.y > 3.0) {
      return null;
    }
    const px = Math.min(pt.x - minX, maxX - pt.x);
    const pz = Math.min(pt.z - minZ, maxZ - pt.z);
    const pen = Math.min(px, pz);
    return {
      penetration: pen,
      normalWorld: pz <= px ? new Vec3(0, 0, -1) : new Vec3(-1, 0, 0),
    };
  };

  const ctrl = new VehicleController({ ...DEFAULT_BMW_M4_GT3_PARAMS });
  ctrl.setObstacleQuery(cornerObstacle);
  ctrl.reset(new Vec3(0, 0, 0), 0);
  ctrl.body.linearVelocity.set(0, 0, 24);

  let out = ctrl.stepSubstep(PHYSICS_FIXED_DT, { throttle: 0, brake: 0, steer: 0, handbrake: 0 });
  for (let i = 0; i < 360 * 1.5; i++) {
    out = ctrl.stepSubstep(PHYSICS_FIXED_DT, { throttle: 0, brake: 0, steer: 0, handbrake: 0 });
  }

  const fl = out.crashNodes.find((n) => n.id === 'frontLeft');
  const fr = out.crashNodes.find((n) => n.id === 'frontRight');
  const alignAfter = ctrl.softBody.getCornerAlignmentDamage();

  assert(
    Boolean(fl && fr && fl.crushRatio > fr.crushRatio + 0.05),
    'Oblique FL corner crash crushes frontLeft more than frontRight',
    `FL=${fl?.crushRatio.toFixed(2) ?? '0'}, FR=${fr?.crushRatio.toFixed(2) ?? '0'}`,
  );
  assert(
    Math.abs(alignAfter[0].toeRad) > 0.001 || Math.abs(alignAfter[0].camberRad) > 0.001,
    'Damaged front-left rail bends FL wheel alignment',
    `FL toe=${((alignAfter[0].toeRad * 180) / Math.PI).toFixed(2)}°, camber=${((alignAfter[0].camberRad * 180) / Math.PI).toFixed(2)}°`,
  );

  ctrl.reset(new Vec3(0, 0, 0), 0);
  const alignReset = ctrl.softBody.getCornerAlignmentDamage();
  assert(
    alignReset.every((a) => a.toeRad === 0 && a.camberRad === 0),
    'Reset clears all corner alignment damage back to zero',
    `maxToe=${Math.max(...alignReset.map((a) => Math.abs(a.toeRad)))}`,
  );
}

console.log('\n================================================================');
console.log(`  RESULT: ${passed} passed, ${failed} failed`);
console.log('================================================================\n');

if (failed > 0) {
  throw new Error(`GT3 physics validation failed: ${failed} assertion(s) failed.`);
}
