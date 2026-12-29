import { useEffect } from 'react';
import { Engine } from '@/engine';

interface ShortcutOptions {
  engineRef: React.RefObject<Engine | null>;
  selectedNodeId: string | null;
  onStartRename: (nodeId: string) => void;
}

/**
 * Global editor keyboard shortcuts (UE5 + Godot bindings).
 * Automatically ignores keystrokes inside inputs or while flying with RMB held.
 */
export function useEditorShortcuts({
  engineRef,
  selectedNodeId,
  onStartRename,
}: ShortcutOptions): void {
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const engine = engineRef.current;
      if (!engine || !engine.isReady) return;

      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target?.isContentEditable) {
        return;
      }

      const mod = e.ctrlKey || e.metaKey;

      // Save scene (Ctrl+S)
      if (mod && e.key.toLowerCase() === 's') {
        e.preventDefault();
        engine.saveSceneJSON();
        return;
      }

      // Undo (Ctrl+Z)
      if (mod && !e.shiftKey && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        engine.history.undo();
        return;
      }

      // Redo (Ctrl+Y or Ctrl+Shift+Z)
      if ((mod && e.key.toLowerCase() === 'y') || (mod && e.shiftKey && e.key.toLowerCase() === 'z')) {
        e.preventDefault();
        engine.history.redo();
        return;
      }

      // Duplicate (Ctrl+D)
      if (mod && e.key.toLowerCase() === 'd') {
        e.preventDefault();
        if (selectedNodeId) engine.duplicateNode(selectedNodeId);
        return;
      }

      // Don't intercept transform keys while flying with RMB
      if (engine.getIsFlying() || engine.currentPlayState === 'playing') return;

      switch (e.key.toLowerCase()) {
        case 'q':
          engine.setTransformMode('select');
          break;
        case 'w':
          engine.setTransformMode('translate');
          break;
        case 'e':
          engine.setTransformMode('rotate');
          break;
        case 'r':
          engine.setTransformMode('scale');
          break;
        case 'f':
          engine.focusSelectedNode();
          break;
        case 'f2':
          if (selectedNodeId) {
            e.preventDefault();
            onStartRename(selectedNodeId);
          }
          break;
        case 'delete':
        case 'backspace':
          if (selectedNodeId) {
            engine.deleteNode(selectedNodeId);
          }
          break;
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [engineRef, selectedNodeId, onStartRename]);
}
