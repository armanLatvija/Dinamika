import React, { useEffect, useState } from 'react';
import { Eye, Grid3X3, Gauge, Layers, Thermometer, UploadCloud } from 'lucide-react';
import { Engine, EngineStats, PlayState, ShadingMode, VehicleTelemetry, WheelTelemetry } from '@/engine';

interface ViewportPanelProps {
  canvasContainerRef: React.RefObject<HTMLDivElement | null>;
  engineRef: React.RefObject<Engine | null>;
  ready: boolean;
  error: string | null;
  backend: 'WebGPU' | 'WebGL2' | 'Initializing';
  playState: PlayState;
  shadingMode: ShadingMode;
  gridVisible: boolean;
  rubberOverlayEnabled: boolean;
  flySpeed: number;
  stats: EngineStats;
  vehicleTelemetry: VehicleTelemetry | null;
}

const SHADING_MODES: Array<{ mode: ShadingMode; label: string }> = [
  { mode: 'lit', label: 'Lit' },
  { mode: 'wireframe', label: 'Wireframe' },
  { mode: 'normals', label: 'Normals' },
  { mode: 'unlit', label: 'Unlit' },
];

function getTempColor(tempC: number): string {
  if (tempC < 55) return '#38bdf8'; // cold blue
  if (tempC < 72) return '#22d3ee'; // warming cyan
  if (tempC <= 96) return '#22c55e'; // optimal green (72–96°C)
  if (tempC <= 108) return '#f59e0b'; // hot amber
  return '#f43f5e'; // blistering red
}

function getBrakeColor(tempC: number): string {
  if (tempC < 260) return '#7dd3fc';
  if (tempC <= 720) return '#22c55e';
  if (tempC <= 800) return '#f59e0b';
  return '#f43f5e';
}

function getThermalBadge(tempC: number): { label: string; color: string; bg: string } {
  if (tempC < 68) return { label: 'COLD', color: '#38bdf8', bg: 'rgba(56,189,248,0.18)' };
  if (tempC <= 96) return { label: 'OPT', color: '#22c55e', bg: 'rgba(34,197,94,0.18)' };
  return { label: 'HOT', color: '#f43f5e', bg: 'rgba(244,63,94,0.22)' };
}

const TireCard: React.FC<{ w: WheelTelemetry }> = ({ w }) => {
  const effectiveTemp = 0.62 * ((w.tempIMO[0] + w.tempIMO[1] + w.tempIMO[2]) / 3) + 0.38 * w.tempCarcassC;
  const badge = getThermalBadge(effectiveTemp);
  return (
    <div className="bg-[#0b0e14]/88 border border-white/10 rounded-[5px] p-1.5 w-[150px] font-mono-num text-[9px] leading-tight">
      <div className="flex items-center justify-between mb-1">
        <div className="flex items-center gap-1">
          <span className="font-bold text-white text-[9.5px]">{w.id}</span>
          <span
            className="px-1 rounded-[2px] text-[7px] font-bold tracking-wider"
            style={{ color: badge.color, backgroundColor: badge.bg }}
          >
            {badge.label}
          </span>
        </div>
        <span
          className="font-semibold"
          style={{
            color:
              w.psiHot >= 26.3 && w.psiHot <= 27.7
                ? '#22c55e'
                : w.psiHot < 25.5 || w.psiHot > 28.5
                  ? '#f43f5e'
                  : '#f59e0b',
          }}
        >
          {w.psiHot.toFixed(1)} psi
        </span>
      </div>
      {/* IMO Surface Temp Bar (°C) */}
      <div className="grid grid-cols-3 gap-0.5 mb-1">
        {w.tempIMO.map((t, i) => (
          <div
            key={i}
            className="rounded-[2px] text-center py-[1px] font-semibold text-[#0b0e14] text-[7.8px] whitespace-nowrap"
            style={{ backgroundColor: getTempColor(t) }}
          >
            {Math.round(t)}°C
          </div>
        ))}
      </div>
      <div className="grid grid-cols-2 gap-x-1.5 text-[8.2px] text-[#9aa3b2]">
        <span>
          Carc <strong style={{ color: getTempColor(w.tempCarcassC) }}>{Math.round(w.tempCarcassC)}°C</strong>
        </span>
        <span className="text-right">
          Core <strong style={{ color: getTempColor(w.tempCoreC) }}>{Math.round(w.tempCoreC)}°C</strong>
        </span>
        <span>
          Fz <strong className="text-[#e4e7ec]">{w.fz}N</strong>
        </span>
        <span className="text-right">
          Brk <strong style={{ color: getBrakeColor(w.brakeTempC) }}>{w.brakeTempC}°C</strong>
        </span>
        <span>
          κ <strong className="text-[#e4e7ec]">{(w.slipRatio * 100).toFixed(1)}%</strong>
        </span>
        <span className="text-right">
          α <strong className="text-[#e4e7ec]">{w.slipAngleDeg.toFixed(1)}°</strong>
        </span>
        <span>
          Flx <strong className="text-cyan-300">{w.verticalDeflectionMm.toFixed(1)}/{w.lateralFlexMm.toFixed(1)}</strong>
        </span>
        <span className="text-right">
          Grn <strong className="text-amber-300">{(w.graining * 100).toFixed(0)}%</strong>
        </span>
        <span className="col-span-2 flex items-center justify-between pt-0.5 border-t border-white/5 mt-0.5">
          <span>μ {w.muEffective.toFixed(2)}</span>
          <span>W {(100 - w.wear * 100).toFixed(0)}%</span>
        </span>
      </div>
    </div>
  );
};

export const ViewportPanel: React.FC<ViewportPanelProps> = ({
  canvasContainerRef,
  engineRef,
  ready,
  error,
  backend,
  playState,
  shadingMode,
  gridVisible,
  rubberOverlayEnabled,
  flySpeed,
  stats,
  vehicleTelemetry,
}) => {
  const [dragActive, setDragActive] = useState(false);
  const [showTireHud, setShowTireHud] = useState(true);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.code === 'KeyT' && !e.repeat) {
        setShowTireHud((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    if (e.currentTarget.contains(e.relatedTarget as Node)) return;
    setDragActive(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);

    // Handle primitive dragged from Content Browser
    const primitiveKind = e.dataTransfer.getData('text/dinamika-primitive');
    if (primitiveKind) {
      engineRef.current?.createNode(
        primitiveKind as 'box' | 'sphere' | 'cylinder' | 'torus' | 'plane',
      );
      return;
    }

    // Handle dropped .glb / .gltf / .dinamika.json files
    const files = Array.from(e.dataTransfer.files);
    for (const file of files) {
      void engineRef.current?.importAssetFile(file);
    }
  };

  const isPlaying = playState === 'playing';
  const isPaused = playState === 'paused';

  return (
    <main
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className={`relative flex-1 min-w-0 min-h-0 bg-[#080a0d] overflow-hidden ${
        isPlaying
          ? 'ring-2 ring-inset ring-emerald-500/80'
          : isPaused
            ? 'ring-2 ring-inset ring-amber-500/80'
            : ''
      }`}
    >
      {/* WebGPU Canvas Host */}
      <div ref={canvasContainerRef} className="w-full h-full" />

      {/* Loading / Init Overlay */}
      {!ready && !error && (
        <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#0c0e12]/90 z-30 pointer-events-none">
          <div className="w-8 h-8 rounded-full border-2 border-amber-500/30 border-t-amber-400 animate-spin mb-3" />
          <div className="text-[12px] font-semibold tracking-wider uppercase text-[#e4e7ec]">
            Compiling TSL Shaders &amp; Initializing WebGPU
          </div>
          <div className="text-[10.5px] text-[#758094] mt-1 font-mono-num">
            Atmosphere • Volumetric Clouds • PMREM IBL • RenderPipeline
          </div>
        </div>
      )}

      {error && (
        <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#0c0e12]/95 z-30 p-6 text-center">
          <div className="text-rose-400 text-sm font-semibold mb-2">Renderer Initialization Failed</div>
          <div className="text-xs text-[#9aa3b2] max-w-md font-mono-num">{error}</div>
        </div>
      )}

      {/* Top Viewport Overlay HUD (Responsive flex bar prevents overlap) */}
      <div className="absolute top-2 left-2 right-2 flex flex-wrap items-center justify-between gap-1.5 z-20 pointer-events-none">
        {/* Left: Shading Modes + Grid + Camera Speed */}
        <div className="flex items-center gap-1.5 pointer-events-auto">
          <div className="hud-glass rounded-[5px] p-0.5 flex items-center gap-0.5">
            <span className="px-1.5 text-[#758094]">
              <Layers className="w-3 h-3" />
            </span>
            {SHADING_MODES.map((s) => (
              <button
                key={s.mode}
                onClick={() => engineRef.current?.setShadingMode(s.mode)}
                className={`h-5 px-2 rounded-[3px] text-[10px] font-medium transition-colors ${
                  shadingMode === s.mode
                    ? 'bg-amber-500 text-[#0c0e12]'
                    : 'text-[#b5becc] hover:bg-white/10 hover:text-white'
                }`}
              >
                {s.label}
              </button>
            ))}
          </div>

          <button
            onClick={() => engineRef.current?.setGridVisible(!gridVisible)}
            title="Toggle Viewport Grid"
            className={`hud-glass h-6 px-2 rounded-[5px] text-[10px] font-medium flex items-center gap-1 transition-colors ${
              gridVisible ? 'text-amber-300 border-amber-500/40' : 'text-[#9aa3b2] hover:text-white'
            }`}
          >
            <Grid3X3 className="w-3 h-3" />
            Grid
          </button>

          <button
            onClick={() => engineRef.current?.toggleRubberOverlay()}
            title="Toggle 8K Unlit Thermal Map & IMO Tire Temp Overlay (H)"
            className={`hud-glass h-6 px-2 rounded-[5px] text-[10px] font-medium flex items-center gap-1 transition-colors ${
              rubberOverlayEnabled
                ? 'text-cyan-300 border-cyan-500/50 bg-cyan-500/15'
                : 'text-[#9aa3b2] hover:text-white'
            }`}
          >
            Thermal Map (H)
          </button>

          <div
            className="hud-glass h-6 px-2 rounded-[5px] text-[10px] font-mono-num text-[#c8cfd9] flex items-center gap-1"
            title="Camera Fly Speed (hold RMB + Scroll to adjust)"
          >
            <Gauge className="w-3 h-3 text-cyan-400" />
            {flySpeed.toFixed(0)} m/s
          </div>
        </div>

        {/* Right: Backend Badge + Telemetry */}
        <div className="flex items-center gap-1.5 pointer-events-none">
          <div
            className={`hud-glass h-6 px-2 rounded-[5px] text-[10px] font-mono-num font-semibold flex items-center gap-1.5 ${
              backend === 'WebGPU'
                ? 'text-emerald-300 border-emerald-500/40'
                : backend === 'WebGL2'
                  ? 'text-amber-300 border-amber-500/40'
                  : 'text-[#9aa3b2]'
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                backend === 'WebGPU'
                  ? 'bg-emerald-400 shadow-[0_0_6px_#34d399]'
                  : backend === 'WebGL2'
                    ? 'bg-amber-400'
                    : 'bg-slate-400'
              }`}
            />
            {backend}
          </div>
          <div className="hud-glass h-6 px-2.5 rounded-[5px] text-[10px] font-mono-num text-[#d8dce3] flex items-center gap-2.5">
            <span>
              <strong className={stats.fps >= 50 ? 'text-emerald-400' : stats.fps >= 30 ? 'text-amber-400' : 'text-rose-400'}>
                {stats.fps}
              </strong>{' '}
              <span className="text-[#7e889b]">FPS</span>
            </span>
            <span className="text-[#3a4252]">|</span>
            <span>
              {stats.frameTimeMs.toFixed(1)} <span className="text-[#7e889b]">ms</span>
            </span>
            <span className="text-[#3a4252] hidden md:inline">|</span>
            <span className="hidden md:inline">
              {stats.drawCalls} <span className="text-[#7e889b]">DC</span>
            </span>
            <span className="text-[#3a4252] hidden lg:inline">|</span>
            <span className="hidden lg:inline">
              {(stats.triangles / 1000).toFixed(1)}k <span className="text-[#7e889b]">tris</span>
            </span>
          </div>
        </div>
      </div>

      {/* Play Mode Motorsport Telemetry HUD or Banner */}
      {(isPlaying || isPaused) && vehicleTelemetry ? (
        <>
          {/* Center Motorsport Dash */}
          <div className="absolute bottom-3 left-1/2 -translate-x-1/2 flex flex-col items-center gap-1.5 z-20 pointer-events-none">
            <div className="hud-glass rounded-lg px-4 py-2 flex items-center gap-3.5 border border-white/15 shadow-2xl">
              {/* Gear & Speed */}
              <div className="flex items-center gap-2.5">
                <div className="w-9 h-9 rounded-md bg-amber-500 text-[#0c0e12] flex items-center justify-center font-mono-num text-xl font-black leading-none shadow-md">
                  {vehicleTelemetry.gear === -1 ? 'R' : vehicleTelemetry.gear === 0 ? 'N' : vehicleTelemetry.gear}
                </div>
                <div className="leading-none">
                  <div className="text-2xl font-black font-mono-num text-white tracking-tight">
                    {vehicleTelemetry.speedKmh}
                  </div>
                  <div className="text-[8.5px] uppercase tracking-widest text-[#8e98aa]">km/h</div>
                </div>
              </div>

              <div className="w-px h-9 bg-white/10" />

              {/* RPM Shift Bar + Aids / Electronics */}
              <div className="w-44 space-y-1">
                <div className="flex items-center justify-between text-[9px] font-mono-num">
                  <span className="text-[#c8cfd9]">{vehicleTelemetry.rpm.toLocaleString()} RPM</span>
                  <div className="flex items-center gap-1">
                    <span
                      className={`px-1 rounded text-[8px] font-bold ${
                        vehicleTelemetry.absActive ? 'bg-amber-400 text-[#0c0e12]' : 'bg-white/10 text-[#9aa3b2]'
                      }`}
                    >
                      ABS {vehicleTelemetry.absLevel}
                    </span>
                    <span
                      className={`px-1 rounded text-[8px] font-bold ${
                        vehicleTelemetry.tcActive ? 'bg-cyan-400 text-[#0c0e12]' : 'bg-white/10 text-[#9aa3b2]'
                      }`}
                    >
                      TC {vehicleTelemetry.tcLevel}
                    </span>
                  </div>
                </div>
                <div className="h-2 rounded-full bg-white/10 overflow-hidden">
                  <div
                    className="h-full transition-[width] duration-75"
                    style={{
                      width: `${Math.min(100, (vehicleTelemetry.rpm / Math.max(1, vehicleTelemetry.maxRpm)) * 100)}%`,
                      background:
                        vehicleTelemetry.rpm > vehicleTelemetry.maxRpm * 0.9
                          ? '#f43f5e'
                          : vehicleTelemetry.rpm > vehicleTelemetry.maxRpm * 0.78
                            ? '#f59e0b'
                            : '#10b981',
                    }}
                  />
                </div>
                <div className="flex items-center justify-between text-[8px] font-mono-num uppercase text-[#9aa3b2]">
                  <span>M{vehicleTelemetry.engineMap} • BB {(vehicleTelemetry.brakeBiasFront * 100).toFixed(1)}%</span>
                  <span
                    className={`font-bold ${
                      vehicleTelemetry.surface === 'mud'
                        ? 'text-amber-500'
                        : vehicleTelemetry.surface === 'sand'
                          ? 'text-yellow-300'
                          : vehicleTelemetry.surface === 'gravel'
                            ? 'text-stone-300'
                            : vehicleTelemetry.surface === 'grass'
                              ? 'text-emerald-400'
                              : vehicleTelemetry.surface === 'curb'
                                ? 'text-rose-400'
                                : 'text-[#c8cfd9]'
                    }`}
                  >
                    {vehicleTelemetry.surface}
                  </span>
                </div>
              </div>

              <div className="w-px h-9 bg-white/10" />

              {/* G-Force & Aero Readout */}
              <div className="hidden sm:flex flex-col gap-0.5 text-[8.5px] font-mono-num text-[#9aa3b2] min-w-[78px]">
                <div className="flex justify-between gap-2">
                  <span>G Lat</span>
                  <strong className="text-white">{vehicleTelemetry.lateralG.toFixed(2)}</strong>
                </div>
                <div className="flex justify-between gap-2">
                  <span>G Lng</span>
                  <strong className="text-white">{vehicleTelemetry.longitudinalG.toFixed(2)}</strong>
                </div>
                <div className="flex justify-between gap-2">
                  <span>DF</span>
                  <strong className="text-amber-300">{vehicleTelemetry.aeroDownforceN}N</strong>
                </div>
                <div className="flex justify-between gap-2">
                  <span>Bal</span>
                  <strong className="text-cyan-300">{vehicleTelemetry.aeroBalanceFrontPct.toFixed(0)}%F</strong>
                </div>
              </div>

              <div className="w-px h-9 bg-white/10 hidden sm:block" />

              {/* Throttle / Brake Pedals */}
              <div className="flex items-end gap-1.5 h-9">
                <div className="flex flex-col items-center gap-0.5">
                  <div className="w-2.5 h-7 rounded-sm bg-white/10 overflow-hidden flex flex-col justify-end">
                    <div
                      className="w-full bg-rose-500 transition-[height] duration-75"
                      style={{ height: `${Math.round(vehicleTelemetry.brake * 100)}%` }}
                    />
                  </div>
                  <span className="text-[7.5px] text-[#7e889b] font-mono-num">B</span>
                </div>
                <div className="flex flex-col items-center gap-0.5">
                  <div className="w-2.5 h-7 rounded-sm bg-white/10 overflow-hidden flex flex-col justify-end">
                    <div
                      className="w-full bg-emerald-400 transition-[height] duration-75"
                      style={{ height: `${Math.round(vehicleTelemetry.throttle * 100)}%` }}
                    />
                  </div>
                  <span className="text-[7.5px] text-[#7e889b] font-mono-num">T</span>
                </div>
              </div>
            </div>

            <div className="hud-glass rounded-full px-3 py-0.5 text-[9.5px] font-mono-num text-[#c8cfd9] flex items-center gap-2 opacity-90 whitespace-nowrap">
              <span>WASD Drive</span>
              <span className="text-[#4a5568]">•</span>
              <span>C Cam ({vehicleTelemetry.cameraMode})</span>
              {vehicleTelemetry.cameraMode === 'wheel' && (
                <>
                  <span className="text-[#4a5568]">•</span>
                  <span>X Wheel ({vehicleTelemetry.wheelCamCorner ?? 'FL'})</span>
                </>
              )}
              <span className="text-[#4a5568]">•</span>
              <span>Drag Look</span>
              <span className="text-[#4a5568]">•</span>
              <span>V Center</span>
              <span className="text-[#4a5568]">•</span>
              <span>T Tires</span>
              <span className="text-[#4a5568]">•</span>
              <span>L Lights</span>
              <span className="text-[#4a5568]">•</span>
              <span>H Thermal Map</span>
              <span className="text-[#4a5568]">•</span>
              <span>R Reset</span>
            </div>
          </div>

          {/* Toggleable 4-Corner GT3 Tire & Aero Telemetry Overlay */}
          <div className="absolute top-10 right-2 z-20 flex flex-col items-end gap-1.5">
            <button
              onClick={() => setShowTireHud((prev) => !prev)}
              className={`hud-glass h-6 px-2 rounded-[5px] text-[9.5px] font-mono-num flex items-center gap-1 pointer-events-auto transition-colors ${
                showTireHud ? 'text-emerald-300 border-emerald-500/40' : 'text-[#9aa3b2] hover:text-white'
              }`}
              title="Toggle 4-Corner GT3 Tire Telemetry (T)"
            >
              <Thermometer className="w-3 h-3" />
              {showTireHud ? 'Tires ON (T)' : 'Tires OFF (T)'}
            </button>

            {showTireHud && vehicleTelemetry.wheels && vehicleTelemetry.wheels.length === 4 && (
              <div className="hud-glass rounded-lg p-1.5 border border-white/10 pointer-events-none space-y-1">
                <div className="flex items-center justify-between px-1 text-[8px] font-mono-num text-[#8e98aa] uppercase">
                  <span>{vehicleTelemetry.substepsPerSec} Hz • M4 GT3</span>
                  <span>°C • PSI • RH {vehicleTelemetry.frontRideHeightMm.toFixed(0)}/{vehicleTelemetry.rearRideHeightMm.toFixed(0)}mm</span>
                </div>
                <div className="grid grid-cols-2 gap-1">
                  <TireCard w={vehicleTelemetry.wheels[0]} />
                  <TireCard w={vehicleTelemetry.wheels[1]} />
                  <TireCard w={vehicleTelemetry.wheels[2]} />
                  <TireCard w={vehicleTelemetry.wheels[3]} />
                </div>
              </div>
            )}
          </div>
        </>
      ) : (isPlaying || isPaused) ? (
        <div
          className={`absolute bottom-3 left-1/2 -translate-x-1/2 h-6 px-3 rounded-full text-[10px] font-semibold tracking-wider uppercase flex items-center gap-1.5 z-20 pointer-events-none ${
            isPlaying
              ? 'bg-emerald-500/20 border border-emerald-400/50 text-emerald-300'
              : 'bg-amber-500/20 border border-amber-400/50 text-amber-300'
          }`}
        >
          <Eye className="w-3 h-3" />
          {isPlaying ? 'Play in Editor — WASD to Fly Camera' : 'PIE Paused'}
        </div>
      ) : null}

      {/* Subtle Controls Hint (Edit Mode) */}
      {!isPlaying && !isPaused && ready && (
        <div className="absolute bottom-2 left-2.5 hud-glass rounded-[4px] px-2 py-0.5 text-[9.5px] text-[#9aa3b2] font-mono-num pointer-events-none hidden md:flex items-center gap-2 opacity-80">
          <span>RMB+WASD Fly</span>
          <span className="text-[#3d4658]">•</span>
          <span>Alt+LMB Orbit</span>
          <span className="text-[#3d4658]">•</span>
          <span>F Focus</span>
          <span className="text-[#3d4658]">•</span>
          <span>Q/W/E/R Gizmo</span>
        </div>
      )}

      {/* Drag & Drop Asset Overlay */}
      {dragActive && (
        <div className="absolute inset-2 rounded-lg border-2 border-dashed border-amber-400 bg-amber-500/10 backdrop-blur-[2px] flex flex-col items-center justify-center z-30 pointer-events-none">
          <UploadCloud className="w-10 h-10 text-amber-400 mb-2" />
          <div className="text-sm font-semibold text-amber-200">Drop to Instantiate in Scene</div>
          <div className="text-[11px] text-amber-200/70 mt-0.5">
            Supports .glb / .gltf models, .dinamika.json scenes &amp; primitives
          </div>
        </div>
      )}
    </main>
  );
};
