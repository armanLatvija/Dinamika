import { useEffect, useRef, useState } from 'react';
import {
  Engine,
  EngineLogger,
  EngineStats,
  LogEntry,
  PlayState,
  SceneNode,
  SceneTreeSnapshotItem,
  ShadingMode,
  TransformMode,
  TransformSpace,
  VehicleTelemetry,
  WorldEnvironmentParams,
} from '@/engine';

export interface EditorState {
  ready: boolean;
  error: string | null;
  backend: 'WebGPU' | 'WebGL2' | 'Initializing';
  tree: SceneTreeSnapshotItem[];
  selectedNodeId: string | null;
  selectedVersion: number;
  playState: PlayState;
  transformMode: TransformMode;
  transformSpace: TransformSpace;
  snapEnabled: boolean;
  shadingMode: ShadingMode;
  gridVisible: boolean;
  rubberOverlayEnabled: boolean;
  flySpeed: number;
  canUndo: boolean;
  canRedo: boolean;
  undoLabel: string | null;
  redoLabel: string | null;
  environment: WorldEnvironmentParams | null;
  vehicleTelemetry: VehicleTelemetry | null;
  stats: EngineStats;
  logs: LogEntry[];
}

const INITIAL_STATS: EngineStats = {
  backend: 'Initializing',
  fps: 0,
  frameTimeMs: 0,
  peakFrameTimeMs: 0,
  frameTimeHistory: [],
  drawCalls: 0,
  triangles: 0,
  geometries: 0,
  textures: 0,
  nodeCount: 0,
  memoryMB: null,
  physicsStepsPerSec: 0,
};

export function useEngine(containerRef: React.RefObject<HTMLDivElement | null>) {
  const engineRef = useRef<Engine | null>(null);
  const [state, setState] = useState<EditorState>({
    ready: false,
    error: null,
    backend: 'Initializing',
    tree: [],
    selectedNodeId: null,
    selectedVersion: 0,
    playState: 'stopped',
    transformMode: 'translate',
    transformSpace: 'world',
    snapEnabled: false,
    shadingMode: 'lit',
    gridVisible: true,
    rubberOverlayEnabled: false,
    flySpeed: 14,
    canUndo: false,
    canRedo: false,
    undoLabel: null,
    redoLabel: null,
    environment: null,
    vehicleTelemetry: null,
    stats: INITIAL_STATS,
    logs: [...EngineLogger.getEntries()],
  });

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const engine = new Engine();
    engineRef.current = engine;

    const unsubs: Array<() => void> = [];

    unsubs.push(
      engine.on('ready', ({ backend }) => {
        setState((s) => ({ ...s, ready: true, backend, error: null }));
      }),
      engine.on('error', (error) => {
        setState((s) => ({ ...s, error }));
      }),
      engine.on('hierarchyChanged', (tree) => {
        setState((s) => ({ ...s, tree }));
      }),
      engine.on('selectionChanged', (selectedNodeId) => {
        setState((s) => ({ ...s, selectedNodeId, selectedVersion: s.selectedVersion + 1 }));
      }),
      engine.on('nodeChanged', (node: SceneNode) => {
        setState((s) => {
          if (node.id === s.selectedNodeId) {
            return { ...s, selectedVersion: s.selectedVersion + 1 };
          }
          return s;
        });
      }),
      engine.on('playStateChanged', (playState) => {
        setState((s) => ({ ...s, playState }));
      }),
      engine.on('transformStateChanged', ({ mode, space, snap }) => {
        setState((s) => ({ ...s, transformMode: mode, transformSpace: space, snapEnabled: snap }));
      }),
      engine.on('shadingModeChanged', (shadingMode) => {
        setState((s) => ({ ...s, shadingMode }));
      }),
      engine.on('gridVisibleChanged', (gridVisible) => {
        setState((s) => ({ ...s, gridVisible }));
      }),
      engine.on('rubberOverlayChanged', (rubberOverlayEnabled) => {
        setState((s) => ({ ...s, rubberOverlayEnabled }));
      }),
      engine.on('flySpeedChanged', (flySpeed) => {
        setState((s) => ({ ...s, flySpeed }));
      }),
      engine.on('historyChanged', (h) => {
        setState((s) => ({
          ...s,
          canUndo: h.canUndo,
          canRedo: h.canRedo,
          undoLabel: h.undoLabel,
          redoLabel: h.redoLabel,
        }));
      }),
      engine.on('environmentChanged', (environment) => {
        setState((s) => ({ ...s, environment }));
      }),
      engine.on('vehicleTelemetry', (vehicleTelemetry) => {
        setState((s) => ({ ...s, vehicleTelemetry }));
      }),
      engine.on('stats', (stats) => {
        setState((s) => ({ ...s, stats, backend: stats.backend }));
      }),
      EngineLogger.on('log', (entry) => {
        setState((s) => ({ ...s, logs: [...s.logs.slice(-249), entry] }));
      }),
      EngineLogger.on('clear', () => {
        setState((s) => ({ ...s, logs: [] }));
      }),
    );

    void engine.mount(container);

    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const { width, height } = entry.contentRect;
      engine.resize(width, height);
    });
    resizeObserver.observe(container);

    return () => {
      resizeObserver.disconnect();
      unsubs.forEach((u) => u());
      engine.dispose();
      engineRef.current = null;
    };
  }, [containerRef]);

  const selectedNode = state.selectedNodeId
    ? engineRef.current?.sceneManager.getNodeById(state.selectedNodeId) ?? null
    : null;

  return { engineRef, state, selectedNode };
}
