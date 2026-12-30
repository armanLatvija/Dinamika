import React, { useCallback, useRef, useState } from 'react';
import { useEngine } from '../hooks/useEngine';
import { useEditorShortcuts } from '../hooks/useEditorShortcuts';
import { TopToolbar } from './TopToolbar';
import { SceneTreePanel } from './SceneTreePanel';
import { ViewportPanel } from './ViewportPanel';
import { InspectorPanel } from './InspectorPanel';
import { BottomDrawer } from './BottomDrawer';

export const EditorLayout: React.FC = () => {
  const canvasContainerRef = useRef<HTMLDivElement | null>(null);
  const { engineRef, state, selectedNode } = useEngine(canvasContainerRef);

  const [leftWidth, setLeftWidth] = useState(248);
  const [rightWidth, setRightWidth] = useState(296);
  const [bottomHeight, setBottomHeight] = useState(148);
  const [bottomCollapsed, setBottomCollapsed] = useState(false);
  const [renamingNodeId, setRenamingNodeId] = useState<string | null>(null);
  const [draggingHandle, setDraggingHandle] = useState<'left' | 'right' | 'bottom' | null>(null);

  const startRename = useCallback((id: string) => setRenamingNodeId(id), []);
  const stopRename = useCallback(() => setRenamingNodeId(null), []);

  useEditorShortcuts({
    engineRef,
    selectedNodeId: state.selectedNodeId,
    onStartRename: startRename,
  });

  const startResize = (handle: 'left' | 'right' | 'bottom', e: React.PointerEvent) => {
    e.preventDefault();
    setDraggingHandle(handle);
    const startX = e.clientX;
    const startY = e.clientY;
    const initLeft = leftWidth;
    const initRight = rightWidth;
    const initBottom = bottomHeight;

    const onMove = (ev: PointerEvent) => {
      if (handle === 'left') {
        setLeftWidth(Math.max(180, Math.min(440, initLeft + (ev.clientX - startX))));
      } else if (handle === 'right') {
        setRightWidth(Math.max(220, Math.min(480, initRight - (ev.clientX - startX))));
      } else {
        setBottomCollapsed(false);
        setBottomHeight(Math.max(96, Math.min(380, initBottom - (ev.clientY - startY))));
      }
    };

    const onUp = () => {
      setDraggingHandle(null);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      document.body.style.cursor = '';
    };

    document.body.style.cursor = handle === 'bottom' ? 'row-resize' : 'col-resize';
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  };

  return (
    <div className="w-screen h-screen flex flex-col bg-[#0c0e12] text-[#e4e7ec] overflow-hidden">
      {/* Top Toolbar */}
      <TopToolbar
        engineRef={engineRef}
        playState={state.playState}
        transformMode={state.transformMode}
        transformSpace={state.transformSpace}
        snapEnabled={state.snapEnabled}
        canUndo={state.canUndo}
        canRedo={state.canRedo}
        undoLabel={state.undoLabel}
        redoLabel={state.redoLabel}
        environment={state.environment}
      />

      {/* Main Split Workspace */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {/* Left: Godot-style Scene Tree */}
        <div style={{ width: leftWidth }} className="shrink-0 h-full overflow-hidden">
          <SceneTreePanel
            engineRef={engineRef}
            tree={state.tree}
            selectedNodeId={state.selectedNodeId}
            renamingNodeId={renamingNodeId}
            onStartRename={startRename}
            onStopRename={stopRename}
          />
        </div>

        {/* Left Resize Handle */}
        <div
          data-dragging={draggingHandle === 'left'}
          onPointerDown={(e) => startResize('left', e)}
          className="split-handle w-[4px] bg-[#1a1f29] cursor-col-resize shrink-0"
        />

        {/* Center Column: 3D Viewport + Resizable Bottom Drawer */}
        <div className="flex-1 min-w-0 min-h-0 flex flex-col overflow-hidden">
          <ViewportPanel
            canvasContainerRef={canvasContainerRef}
            engineRef={engineRef}
            ready={state.ready}
            error={state.error}
            backend={state.backend}
            playState={state.playState}
            shadingMode={state.shadingMode}
            gridVisible={state.gridVisible}
            rubberOverlayEnabled={state.rubberOverlayEnabled}
            flySpeed={state.flySpeed}
            stats={state.stats}
            vehicleTelemetry={state.vehicleTelemetry}
          />

          {/* Bottom Resize Handle */}
          <div
            data-dragging={draggingHandle === 'bottom'}
            onPointerDown={(e) => startResize('bottom', e)}
            className="split-handle h-[4px] bg-[#1a1f29] cursor-row-resize shrink-0"
          />

          <div
            style={{ height: bottomCollapsed ? 32 : bottomHeight }}
            className="shrink-0 overflow-hidden transition-[height] duration-75"
          >
            <BottomDrawer
              engineRef={engineRef}
              logs={state.logs}
              stats={state.stats}
              collapsed={bottomCollapsed}
              onToggleCollapse={() => setBottomCollapsed((c) => !c)}
            />
          </div>
        </div>

        {/* Right Resize Handle */}
        <div
          data-dragging={draggingHandle === 'right'}
          onPointerDown={(e) => startResize('right', e)}
          className="split-handle w-[4px] bg-[#1a1f29] cursor-col-resize shrink-0"
        />

        {/* Right: UE5 + Godot Details / Inspector */}
        <div style={{ width: rightWidth }} className="shrink-0 h-full overflow-hidden">
          <InspectorPanel
            engineRef={engineRef}
            selectedNode={selectedNode}
            selectedVersion={state.selectedVersion}
            environment={state.environment}
          />
        </div>
      </div>
    </div>
  );
};
