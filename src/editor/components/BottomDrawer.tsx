import React, { useMemo, useRef, useState } from 'react';
import {
  Activity,
  Box,
  ChevronDown,
  ChevronUp,
  Circle,
  Cylinder,
  FolderOpen,
  Square,
  Terminal,
  Torus,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  Engine,
  EngineLogger,
  EngineStats,
  LogEntry,
  LogLevel,
  MATERIAL_PRESETS,
  MeshNode,
} from '@/engine';

type DrawerTab = 'content' | 'console' | 'profiler';

interface BottomDrawerProps {
  engineRef: React.RefObject<Engine | null>;
  logs: LogEntry[];
  stats: EngineStats;
  collapsed: boolean;
  onToggleCollapse: () => void;
}

const PRIMITIVE_SPAWNERS: Array<{
  kind: 'box' | 'sphere' | 'cylinder' | 'torus' | 'plane';
  label: string;
  icon: React.ReactNode;
}> = [
  { kind: 'box', label: 'Box', icon: <Box className="w-5 h-5" /> },
  { kind: 'sphere', label: 'Sphere', icon: <Circle className="w-5 h-5" /> },
  { kind: 'cylinder', label: 'Cylinder', icon: <Cylinder className="w-5 h-5" /> },
  { kind: 'torus', label: 'Torus', icon: <Torus className="w-5 h-5" /> },
  { kind: 'plane', label: 'Plane', icon: <Square className="w-5 h-5" /> },
];

export const BottomDrawer: React.FC<BottomDrawerProps> = ({
  engineRef,
  logs,
  stats,
  collapsed,
  onToggleCollapse,
}) => {
  const [activeTab, setActiveTab] = useState<DrawerTab>('content');
  const [logFilter, setLogFilter] = useState<LogLevel | 'all'>('all');
  const fileInputRef = useRef<HTMLInputElement>(null);

  const filteredLogs = useMemo(() => {
    if (logFilter === 'all') return logs;
    return logs.filter((l) => l.level === logFilter);
  }, [logs, logFilter]);

  const errorCount = logs.filter((l) => l.level === 'error').length;
  const warnCount = logs.filter((l) => l.level === 'warn').length;

  const sparklinePoints = useMemo(() => {
    const history = stats.frameTimeHistory;
    if (history.length < 2) return '';
    const w = 420;
    const h = 76;
    const maxMs = Math.max(25, ...history);
    return history
      .map((ms, idx) => {
        const x = (idx / Math.max(1, history.length - 1)) * w;
        const y = h - Math.min(h - 2, (ms / maxMs) * (h - 6)) - 2;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  }, [stats.frameTimeHistory]);

  const line60FpsY = useMemo(() => {
    const h = 76;
    const maxMs = Math.max(25, ...stats.frameTimeHistory);
    return h - Math.min(h - 2, (16.67 / maxMs) * (h - 6)) - 2;
  }, [stats.frameTimeHistory]);

  return (
    <section className="h-full flex flex-col bg-[#11141b] border-t border-[#252b37] overflow-hidden">
      <input
        ref={fileInputRef}
        type="file"
        accept=".glb,.gltf,.json"
        multiple
        className="hidden"
        onChange={(e) => {
          const files = Array.from(e.target.files ?? []);
          for (const file of files) void engineRef.current?.importAssetFile(file);
          e.target.value = '';
        }}
      />

      {/* Tab Header */}
      <div className="h-8 px-2 bg-[#171b23] border-b border-[#222834] flex items-center justify-between shrink-0">
        <div className="flex items-center gap-0.5 h-full">
          <button
            onClick={() => {
              setActiveTab('content');
              if (collapsed) onToggleCollapse();
            }}
            className={`h-full px-2.5 text-[10.5px] font-medium flex items-center gap-1.5 border-b-2 transition-colors ${
              activeTab === 'content' && !collapsed
                ? 'border-amber-400 text-[#f0f3f7] bg-[#13161d]'
                : 'border-transparent text-[#8b95a7] hover:text-white'
            }`}
          >
            <FolderOpen className="w-3.5 h-3.5" />
            Content Browser
          </button>

          <button
            onClick={() => {
              setActiveTab('console');
              if (collapsed) onToggleCollapse();
            }}
            className={`h-full px-2.5 text-[10.5px] font-medium flex items-center gap-1.5 border-b-2 transition-colors ${
              activeTab === 'console' && !collapsed
                ? 'border-amber-400 text-[#f0f3f7] bg-[#13161d]'
                : 'border-transparent text-[#8b95a7] hover:text-white'
            }`}
          >
            <Terminal className="w-3.5 h-3.5" />
            Console
            {errorCount > 0 && (
              <span className="px-1 rounded bg-rose-500/25 text-rose-300 text-[9px] font-mono-num">
                {errorCount}
              </span>
            )}
            {warnCount > 0 && (
              <span className="px-1 rounded bg-amber-500/25 text-amber-300 text-[9px] font-mono-num">
                {warnCount}
              </span>
            )}
          </button>

          <button
            onClick={() => {
              setActiveTab('profiler');
              if (collapsed) onToggleCollapse();
            }}
            className={`h-full px-2.5 text-[10.5px] font-medium flex items-center gap-1.5 border-b-2 transition-colors ${
              activeTab === 'profiler' && !collapsed
                ? 'border-amber-400 text-[#f0f3f7] bg-[#13161d]'
                : 'border-transparent text-[#8b95a7] hover:text-white'
            }`}
          >
            <Activity className="w-3.5 h-3.5" />
            Profiler
          </button>
        </div>

        <button
          onClick={onToggleCollapse}
          title={collapsed ? 'Expand Drawer' : 'Collapse Drawer'}
          className="w-6 h-6 rounded flex items-center justify-center text-[#8893a6] hover:text-white hover:bg-[#222836]"
        >
          {collapsed ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>
      </div>

      {/* Body */}
      {!collapsed && (
        <div className="flex-1 min-h-0 overflow-hidden bg-[#11141b]">
          {/* CONTENT BROWSER */}
          {activeTab === 'content' && (
            <div className="h-full p-2.5 flex gap-3 overflow-x-auto">
              {/* Primitives */}
              <div className="shrink-0">
                <div className="text-[9.5px] font-semibold uppercase tracking-wider text-[#6e798c] mb-1.5">
                  Primitives (Click or Drag)
                </div>
                <div className="flex gap-1.5">
                  {PRIMITIVE_SPAWNERS.map((p) => (
                    <button
                      key={p.kind}
                      draggable
                      onDragStart={(e) => e.dataTransfer.setData('text/dinamika-primitive', p.kind)}
                      onClick={() => engineRef.current?.createNode(p.kind)}
                      className="w-[68px] h-[68px] rounded-[5px] bg-[#171b24] border border-[#262d3b] hover:border-amber-400/70 hover:bg-[#1e2330] flex flex-col items-center justify-center gap-1.5 text-[#c8cfd9] hover:text-amber-200 cursor-pointer transition-all"
                    >
                      <span className="text-indigo-300">{p.icon}</span>
                      <span className="text-[10px] font-medium">{p.label}</span>
                    </button>
                  ))}
                </div>
              </div>

              <div className="w-px bg-[#222834] shrink-0" />

              {/* Preset Materials */}
              <div className="shrink-0">
                <div className="text-[9.5px] font-semibold uppercase tracking-wider text-[#6e798c] mb-1.5">
                  PBR Material Library
                </div>
                <div className="flex gap-1.5">
                  {MATERIAL_PRESETS.map((preset) => (
                    <button
                      key={preset.id}
                      onClick={() => {
                        const selected = engineRef.current?.sceneManager.selectedNode;
                        if (selected instanceof MeshNode) {
                          engineRef.current?.updateMeshMaterial(selected.id, preset.params);
                        } else {
                          engineRef.current?.createNode('sphere', preset.params);
                        }
                      }}
                      title="Apply to selected MeshNode, or spawn a Sphere with this material"
                      className="w-[74px] h-[68px] rounded-[5px] bg-[#171b24] border border-[#262d3b] hover:border-amber-400/70 p-1.5 flex flex-col items-center justify-between transition-all"
                    >
                      <div
                        className="w-8 h-8 rounded-full border border-white/15 shadow-inner"
                        style={{
                          background: `radial-gradient(circle at 30% 30%, rgba(255,255,255,0.45), ${preset.previewColor} 58%, #07080b 100%)`,
                        }}
                      />
                      <span className="text-[9.5px] text-[#c8cfd9] truncate w-full text-center">
                        {preset.name}
                      </span>
                    </button>
                  ))}
                </div>
              </div>

              <div className="w-px bg-[#222834] shrink-0" />

              {/* GLB/GLTF Dropzone */}
              <div className="flex-1 min-w-[180px] flex flex-col">
                <div className="text-[9.5px] font-semibold uppercase tracking-wider text-[#6e798c] mb-1.5">
                  Asset Import
                </div>
                <button
                  onClick={() => fileInputRef.current?.click()}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    for (const f of Array.from(e.dataTransfer.files)) {
                      void engineRef.current?.importAssetFile(f);
                    }
                  }}
                  className="flex-1 min-h-[68px] rounded-[5px] border border-dashed border-[#343d4f] hover:border-amber-400 bg-[#141820] hover:bg-amber-500/5 px-3 flex flex-col items-center justify-center gap-1 text-[#9aa3b2] hover:text-amber-200 transition-colors"
                >
                  <Upload className="w-4 h-4" />
                  <span className="text-[10.5px] font-medium">Import .GLB / .GLTF</span>
                  <span className="text-[9px] text-[#687385]">Click or drop files here</span>
                </button>
              </div>
            </div>
          )}

          {/* CONSOLE */}
          {activeTab === 'console' && (
            <div className="h-full flex flex-col">
              <div className="h-7 px-2 border-b border-[#222834] bg-[#14171f] flex items-center justify-between shrink-0">
                <div className="flex items-center gap-1">
                  {(['all', 'info', 'warn', 'error'] as const).map((lvl) => (
                    <button
                      key={lvl}
                      onClick={() => setLogFilter(lvl)}
                      className={`px-2 py-0.5 rounded-[3px] text-[10px] uppercase font-medium transition-colors ${
                        logFilter === lvl
                          ? 'bg-amber-500/20 text-amber-200'
                          : 'text-[#848fa3] hover:text-white'
                      }`}
                    >
                      {lvl}
                    </button>
                  ))}
                </div>
                <button
                  onClick={() => EngineLogger.clear()}
                  className="px-2 py-0.5 rounded-[3px] text-[10px] text-[#9aa3b2] hover:text-rose-300 hover:bg-rose-500/10 flex items-center gap-1"
                >
                  <Trash2 className="w-3 h-3" />
                  Clear
                </button>
              </div>
              <div className="flex-1 overflow-y-auto px-2 py-1 font-mono-num text-[10.5px] space-y-[2px]">
                {filteredLogs.length === 0 ? (
                  <div className="text-[#5e687a] italic py-2 px-1">No log messages.</div>
                ) : (
                  filteredLogs.map((entry) => (
                    <div
                      key={entry.id}
                      className={`flex items-start gap-2 px-1.5 py-[2px] rounded-[2px] ${
                        entry.level === 'error'
                          ? 'bg-rose-500/10 text-rose-300'
                          : entry.level === 'warn'
                            ? 'bg-amber-500/10 text-amber-300'
                            : 'text-[#c4cbd6]'
                      }`}
                    >
                      <span className="text-[#5f697c] shrink-0">{entry.timestamp}</span>
                      <span className="text-cyan-400/80 shrink-0">[{entry.category}]</span>
                      <span className="break-all">{entry.message}</span>
                    </div>
                  ))
                )}
              </div>
            </div>
          )}

          {/* PROFILER */}
          {activeTab === 'profiler' && (
            <div className="h-full p-2.5 flex items-center gap-4 overflow-x-auto">
              <div className="bg-[#0d1016] border border-[#222834] rounded-[5px] p-2 shrink-0">
                <div className="flex items-center justify-between text-[9.5px] text-[#7a8599] mb-1 font-mono-num">
                  <span>FRAME TIME (ms)</span>
                  <span className="text-emerald-400/80">16.6ms = 60 FPS</span>
                </div>
                <svg width="420" height="76" className="overflow-visible">
                  <line
                    x1="0"
                    y1={line60FpsY}
                    x2="420"
                    y2={line60FpsY}
                    stroke="#10b981"
                    strokeWidth="1"
                    strokeDasharray="4 4"
                    opacity="0.45"
                  />
                  {sparklinePoints && (
                    <polyline
                      fill="none"
                      stroke="#f59e0b"
                      strokeWidth="1.6"
                      points={sparklinePoints}
                    />
                  )}
                </svg>
              </div>

              <div className="grid grid-cols-3 gap-x-5 gap-y-2 text-[11px] font-mono-num shrink-0">
                <div>
                  <div className="text-[9.5px] text-[#6e798c] uppercase">Backend</div>
                  <div className="text-emerald-300 font-semibold">{stats.backend}</div>
                </div>
                <div>
                  <div className="text-[9.5px] text-[#6e798c] uppercase">FPS / Avg</div>
                  <div className="text-[#eef1f5]">
                    {stats.fps} / {stats.frameTimeMs.toFixed(2)}ms
                  </div>
                </div>
                <div>
                  <div className="text-[9.5px] text-[#6e798c] uppercase">Peak Frame</div>
                  <div
                    className={
                      stats.peakFrameTimeMs > 33
                        ? 'text-rose-400 font-semibold'
                        : stats.peakFrameTimeMs > 20
                          ? 'text-amber-300'
                          : 'text-emerald-300'
                    }
                  >
                    {stats.peakFrameTimeMs.toFixed(1)} ms
                  </div>
                </div>
                <div>
                  <div className="text-[9.5px] text-[#6e798c] uppercase">Physics Rate</div>
                  <div className="text-cyan-300">{stats.physicsStepsPerSec} Hz</div>
                </div>
                <div>
                  <div className="text-[9.5px] text-[#6e798c] uppercase">Draw Calls</div>
                  <div className="text-[#eef1f5]">{stats.drawCalls}</div>
                </div>
                <div>
                  <div className="text-[9.5px] text-[#6e798c] uppercase">Triangles</div>
                  <div className="text-[#eef1f5]">{stats.triangles.toLocaleString()}</div>
                </div>
                <div>
                  <div className="text-[9.5px] text-[#6e798c] uppercase">Geoms / Tex</div>
                  <div className="text-[#eef1f5]">
                    {stats.geometries} / {stats.textures}
                  </div>
                </div>
                <div>
                  <div className="text-[9.5px] text-[#6e798c] uppercase">Nodes</div>
                  <div className="text-[#eef1f5]">{stats.nodeCount}</div>
                </div>
                <div>
                  <div className="text-[9.5px] text-[#6e798c] uppercase">JS Heap</div>
                  <div className="text-[#eef1f5]">
                    {stats.memoryMB !== null ? `${stats.memoryMB} MB` : 'N/A'}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
};
