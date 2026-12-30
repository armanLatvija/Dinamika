import React, { useRef, useState } from 'react';
import {
  ChevronDown,
  FilePlus2,
  FolderOpen,
  Globe,
  Grid,
  Magnet,
  MousePointer2,
  Move,
  Pause,
  Play,
  Redo2,
  RotateCw,
  Save,
  Scale,
  Sparkles,
  Square,
  Sun,
  Undo2,
} from 'lucide-react';
import {
  AtmospherePresetName,
  Engine,
  PlayState,
  TransformMode,
  TransformSpace,
  WorldEnvironmentParams,
} from '@/engine';

interface TopToolbarProps {
  engineRef: React.RefObject<Engine | null>;
  playState: PlayState;
  transformMode: TransformMode;
  transformSpace: TransformSpace;
  snapEnabled: boolean;
  canUndo: boolean;
  canRedo: boolean;
  undoLabel: string | null;
  redoLabel: string | null;
  environment: WorldEnvironmentParams | null;
}

const PRESET_LIST: AtmospherePresetName[] = [
  'Golden Hour',
  'Alpine Noon',
  'Clear Noon',
  'Rally Storm',
  'Baltic Overcast',
  'Dawn Mist',
  'Twilight',
];

export const TopToolbar: React.FC<TopToolbarProps> = ({
  engineRef,
  playState,
  transformMode,
  transformSpace,
  snapEnabled,
  canUndo,
  canRedo,
  undoLabel,
  redoLabel,
  environment,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [fileMenuOpen, setFileMenuOpen] = useState(false);
  const [presetOpen, setPresetOpen] = useState(false);

  const transformButtons: Array<{ mode: TransformMode; label: string; key: string; icon: React.ReactNode }> = [
    { mode: 'select', label: 'Select', key: 'Q', icon: <MousePointer2 className="w-3.5 h-3.5" /> },
    { mode: 'translate', label: 'Move', key: 'W', icon: <Move className="w-3.5 h-3.5" /> },
    { mode: 'rotate', label: 'Rotate', key: 'E', icon: <RotateCw className="w-3.5 h-3.5" /> },
    { mode: 'scale', label: 'Scale', key: 'R', icon: <Scale className="w-3.5 h-3.5" /> },
  ];

  return (
    <header className="h-11 px-2.5 bg-[#101319] border-b border-[#252b37] flex items-center justify-between gap-2 shrink-0 relative z-40">
      {/* Hidden JSON loader */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".json,.dinamika.json"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void engineRef.current?.loadSceneFile(file);
          e.target.value = '';
        }}
      />

      {/* Left: Brand + File + Undo/Redo + Transform Tools */}
      <div className="flex items-center gap-2 min-w-0">
        {/* Branding */}
        <div className="flex items-center gap-2 pr-2.5 border-r border-[#252b37] shrink-0">
          <div className="w-5 h-5 rounded-[4px] bg-gradient-to-br from-amber-400 to-orange-600 flex items-center justify-center shadow-[0_0_12px_rgba(245,158,11,0.35)]">
            <span className="text-[11px] font-black text-[#0c0e12] leading-none">D</span>
          </div>
          <div className="leading-none hidden sm:block">
            <div className="text-[11px] font-bold tracking-[0.12em] text-[#f0f3f7]">
              DINAMIKA <span className="text-amber-400">ENGINE</span>
            </div>
            <div className="text-[9px] font-mono-num tracking-wider text-[#6e798c] mt-[1px]">
              // WEBGPU CORE
            </div>
          </div>
        </div>

        {/* File Menu */}
        <div className="relative">
          <button
            onClick={() => {
              setFileMenuOpen((o) => !o);
              setPresetOpen(false);
            }}
            className="h-7 px-2 rounded-[4px] text-[11px] font-medium text-[#c8cfd9] hover:bg-[#1e2430] flex items-center gap-1 transition-colors"
          >
            File
            <ChevronDown className="w-3 h-3 text-[#778296]" />
          </button>
          {fileMenuOpen && (
            <>
              <div className="fixed inset-0 z-40" onClick={() => setFileMenuOpen(false)} />
              <div className="absolute left-0 top-8 w-48 rounded-[5px] bg-[#161a22] border border-[#2f3747] shadow-2xl py-1 z-50">
                <button
                  onClick={() => {
                    engineRef.current?.newEmptyScene();
                    setFileMenuOpen(false);
                  }}
                  className="w-full px-3 py-1.5 text-left text-[11px] text-[#d5dbe5] hover:bg-amber-500/15 hover:text-amber-300 flex items-center gap-2"
                >
                  <FilePlus2 className="w-3.5 h-3.5" />
                  New Empty Scene
                </button>
                <button
                  onClick={() => {
                    engineRef.current?.loadShowcaseScene();
                    setFileMenuOpen(false);
                  }}
                  className="w-full px-3 py-1.5 text-left text-[11px] text-[#d5dbe5] hover:bg-amber-500/15 hover:text-amber-300 flex items-center gap-2"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  Load Golden Hour Showcase
                </button>
                <div className="my-1 border-t border-[#252b37]" />
                <button
                  onClick={() => {
                    engineRef.current?.saveSceneJSON();
                    setFileMenuOpen(false);
                  }}
                  className="w-full px-3 py-1.5 text-left text-[11px] text-[#d5dbe5] hover:bg-amber-500/15 hover:text-amber-300 flex items-center justify-between"
                >
                  <span className="flex items-center gap-2">
                    <Save className="w-3.5 h-3.5" />
                    Save .dinamika.json
                  </span>
                  <span className="text-[9.5px] font-mono-num text-[#687385]">Ctrl+S</span>
                </button>
                <button
                  onClick={() => {
                    fileInputRef.current?.click();
                    setFileMenuOpen(false);
                  }}
                  className="w-full px-3 py-1.5 text-left text-[11px] text-[#d5dbe5] hover:bg-amber-500/15 hover:text-amber-300 flex items-center gap-2"
                >
                  <FolderOpen className="w-3.5 h-3.5" />
                  Load Scene JSON...
                </button>
              </div>
            </>
          )}
        </div>

        {/* Undo / Redo */}
        <div className="flex items-center gap-0.5 pl-1 border-l border-[#252b37]">
          <button
            disabled={!canUndo}
            onClick={() => engineRef.current?.history.undo()}
            title={undoLabel ? `Undo: ${undoLabel} (Ctrl+Z)` : 'Undo (Ctrl+Z)'}
            className="h-7 w-7 rounded-[4px] flex items-center justify-center text-[#c5ccd7] hover:bg-[#1e2430] disabled:opacity-30 disabled:pointer-events-none transition-colors"
          >
            <Undo2 className="w-3.5 h-3.5" />
          </button>
          <button
            disabled={!canRedo}
            onClick={() => engineRef.current?.history.redo()}
            title={redoLabel ? `Redo: ${redoLabel} (Ctrl+Y)` : 'Redo (Ctrl+Y)'}
            className="h-7 w-7 rounded-[4px] flex items-center justify-center text-[#c5ccd7] hover:bg-[#1e2430] disabled:opacity-30 disabled:pointer-events-none transition-colors"
          >
            <Redo2 className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Transform Mode Buttons */}
        <div className="flex items-center gap-0.5 bg-[#0c0e12] p-0.5 rounded-[5px] border border-[#222834]">
          {transformButtons.map((btn) => {
            const active = transformMode === btn.mode;
            return (
              <button
                key={btn.mode}
                onClick={() => engineRef.current?.setTransformMode(btn.mode)}
                title={`${btn.label} (${btn.key})`}
                className={`h-6 px-2 rounded-[3px] flex items-center gap-1 text-[11px] font-medium transition-all ${
                  active
                    ? 'bg-amber-500 text-[#0c0e12] shadow-sm'
                    : 'text-[#a2abb9] hover:text-[#eef1f5] hover:bg-[#1b202b]'
                }`}
              >
                {btn.icon}
                <span className="hidden lg:inline">{btn.key}</span>
              </button>
            );
          })}
        </div>

        {/* World / Local + Grid Snap */}
        <div className="hidden md:flex items-center gap-1">
          <button
            onClick={() => engineRef.current?.toggleTransformSpace()}
            title="Toggle World / Local transform space"
            className="h-7 px-2 rounded-[4px] border border-[#252b37] bg-[#141820] hover:bg-[#1c222e] text-[10.5px] font-medium text-[#c8cfd9] flex items-center gap-1 transition-colors"
          >
            {transformSpace === 'world' ? (
              <Globe className="w-3 h-3 text-cyan-400" />
            ) : (
              <Grid className="w-3 h-3 text-amber-400" />
            )}
            <span className="uppercase">{transformSpace}</span>
          </button>
          <button
            onClick={() => engineRef.current?.toggleSnap()}
            title="Toggle Grid Snap (0.5m / 15° / 0.1)"
            className={`h-7 px-2 rounded-[4px] border text-[10.5px] font-medium flex items-center gap-1 transition-colors ${
              snapEnabled
                ? 'border-amber-500/70 bg-amber-500/15 text-amber-300'
                : 'border-[#252b37] bg-[#141820] text-[#9aa3b2] hover:bg-[#1c222e]'
            }`}
          >
            <Magnet className="w-3 h-3" />
            Snap
          </button>
        </div>
      </div>

      {/* Center: Play-in-Editor (PIE) Controls */}
      <div className="flex items-center gap-1 bg-[#0c0e12] px-1 py-0.5 rounded-[6px] border border-[#262d3b] shrink-0">
        <button
          onClick={() => engineRef.current?.play()}
          disabled={playState === 'playing'}
          title="Play in Editor (Active CameraNode)"
          className={`h-6 px-2.5 rounded-[4px] flex items-center gap-1.5 text-[11px] font-semibold transition-all ${
            playState === 'playing'
              ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/40'
              : 'text-emerald-400 hover:bg-emerald-500/15'
          }`}
        >
          <Play className="w-3.5 h-3.5 fill-current" />
          <span className="hidden sm:inline">Play</span>
        </button>
        <button
          onClick={() => engineRef.current?.pause()}
          disabled={playState !== 'playing'}
          title="Pause"
          className="h-6 w-7 rounded-[4px] flex items-center justify-center text-amber-400 hover:bg-amber-500/15 disabled:opacity-30 disabled:pointer-events-none transition-colors"
        >
          <Pause className="w-3.5 h-3.5" />
        </button>
        <button
          onClick={() => engineRef.current?.stop()}
          disabled={playState === 'stopped'}
          title="Stop & Restore Snapshot"
          className="h-6 w-7 rounded-[4px] flex items-center justify-center text-rose-400 hover:bg-rose-500/15 disabled:opacity-30 disabled:pointer-events-none transition-colors"
        >
          <Square className="w-3 h-3 fill-current" />
        </button>
      </div>

      {/* Right: Atmosphere Presets Dropdown */}
      <div className="relative flex items-center gap-1.5 shrink-0">
        <button
          onClick={() => engineRef.current?.selectEnvironmentNode()}
          title="Inspect World Environment"
          className="h-7 px-2 rounded-[4px] border border-[#252b37] bg-[#141820] hover:bg-[#1d2330] text-[#b8c1d1] text-[10.5px] font-medium hidden xl:flex items-center gap-1 transition-colors"
        >
          <Sun className="w-3 h-3 text-amber-400" />
          Env
        </button>
        <button
          onClick={() => {
            setPresetOpen((o) => !o);
            setFileMenuOpen(false);
          }}
          className="h-7 px-2.5 rounded-[4px] border border-amber-500/35 bg-amber-500/10 hover:bg-amber-500/20 text-amber-200 text-[11px] font-medium flex items-center gap-1.5 transition-colors"
        >
          <Sparkles className="w-3 h-3 text-amber-400" />
          <span>{environment?.preset ?? 'Golden Hour'}</span>
          <ChevronDown className="w-3 h-3 text-amber-400/70" />
        </button>
        {presetOpen && (
          <>
            <div className="fixed inset-0 z-40" onClick={() => setPresetOpen(false)} />
            <div className="absolute right-0 top-8 w-44 rounded-[5px] bg-[#161a22] border border-[#2f3747] shadow-2xl py-1 z-50">
              <div className="px-2.5 py-1 text-[9.5px] font-semibold uppercase tracking-wider text-[#6e798c]">
                Atmosphere Presets
              </div>
              {PRESET_LIST.map((preset) => {
                const active = environment?.preset === preset;
                return (
                  <button
                    key={preset}
                    onClick={() => {
                      engineRef.current?.applyAtmospherePreset(preset);
                      setPresetOpen(false);
                    }}
                    className={`w-full px-3 py-1.5 text-left text-[11px] flex items-center justify-between transition-colors ${
                      active
                        ? 'bg-amber-500/20 text-amber-300 font-medium'
                        : 'text-[#d5dbe5] hover:bg-[#222836]'
                    }`}
                  >
                    <span>{preset}</span>
                    {active && <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />}
                  </button>
                );
              })}
            </div>
          </>
        )}
      </div>
    </header>
  );
};
