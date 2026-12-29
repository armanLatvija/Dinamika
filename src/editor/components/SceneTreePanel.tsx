import React, { useMemo, useState } from 'react';
import {
  Box,
  Camera,
  Car,
  ChevronDown,
  ChevronRight,
  Circle,
  Copy,
  Cylinder,
  Eye,
  EyeOff,
  Flag,
  Folder,
  Globe,
  Lightbulb,
  Mountain,
  Plus,
  Search,
  Square,
  Sun,
  Trash2,
} from 'lucide-react';
import { Engine, SceneTreeSnapshotItem } from '@/engine';

interface SceneTreePanelProps {
  engineRef: React.RefObject<Engine | null>;
  tree: SceneTreeSnapshotItem[];
  selectedNodeId: string | null;
  renamingNodeId: string | null;
  onStartRename: (id: string) => void;
  onStopRename: () => void;
}

const NODE_ICONS: Record<string, React.ReactNode> = {
  group: <Folder className="w-3.5 h-3.5 text-slate-400" />,
  camera: <Camera className="w-3.5 h-3.5 text-cyan-400" />,
  terrain: <Mountain className="w-3.5 h-3.5 text-emerald-400" />,
  track: <Flag className="w-3.5 h-3.5 text-rose-400" />,
  vehicle: <Car className="w-3.5 h-3.5 text-amber-400" />,
  world_environment: <Globe className="w-3.5 h-3.5 text-amber-400" />,
};

function getItemIcon(item: SceneTreeSnapshotItem): React.ReactNode {
  if (item.type === 'light') {
    return item.isSunLight ? (
      <Sun className="w-3.5 h-3.5 text-amber-400" />
    ) : (
      <Lightbulb className="w-3.5 h-3.5 text-yellow-300" />
    );
  }
  if (item.type === 'mesh') {
    if (item.subType === 'sphere') return <Circle className="w-3.5 h-3.5 text-indigo-300" />;
    if (item.subType === 'cylinder') return <Cylinder className="w-3.5 h-3.5 text-indigo-300" />;
    if (item.subType === 'plane') return <Square className="w-3.5 h-3.5 text-indigo-300" />;
    return <Box className="w-3.5 h-3.5 text-indigo-300" />;
  }
  return NODE_ICONS[item.type] ?? <Box className="w-3.5 h-3.5 text-slate-400" />;
}

const ADD_MENU_ITEMS: Array<{
  section: string;
  items: Array<{
    label: string;
    kind: 'group' | 'box' | 'sphere' | 'plane' | 'cylinder' | 'torus' | 'directional' | 'point' | 'spot' | 'camera' | 'terrain' | 'track';
  }>;
}> = [
  { section: 'Structure', items: [{ label: 'Group Node', kind: 'group' }] },
  {
    section: 'Primitives',
    items: [
      { label: 'Box Mesh', kind: 'box' },
      { label: 'Sphere Mesh', kind: 'sphere' },
      { label: 'Cylinder Mesh', kind: 'cylinder' },
      { label: 'Torus Mesh', kind: 'torus' },
      { label: 'Plane Mesh', kind: 'plane' },
    ],
  },
  {
    section: 'Lighting & Camera',
    items: [
      { label: 'Directional Light', kind: 'directional' },
      { label: 'Point Light', kind: 'point' },
      { label: 'Spot Light', kind: 'spot' },
      { label: 'Camera Node', kind: 'camera' },
    ],
  },
  {
    section: 'World',
    items: [
      { label: 'Prototype Track', kind: 'track' },
      { label: 'Procedural Terrain', kind: 'terrain' },
    ],
  },
];

export const SceneTreePanel: React.FC<SceneTreePanelProps> = ({
  engineRef,
  tree,
  selectedNodeId,
  renamingNodeId,
  onStartRename,
  onStopRename,
}) => {
  const [search, setSearch] = useState('');
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [addOpen, setAddOpen] = useState(false);
  const [renameDraft, setRenameDraft] = useState('');
  const [draggedId, setDraggedId] = useState<string | null>(null);
  const [dropTargetId, setDropTargetId] = useState<string | null>(null);

  const byId = useMemo(() => {
    const map = new Map<string, SceneTreeSnapshotItem>();
    for (const item of tree) map.set(item.id, item);
    return map;
  }, [tree]);

  const roots = useMemo(() => tree.filter((n) => n.parentId === null), [tree]);

  const matchesSearch = (item: SceneTreeSnapshotItem, q: string): boolean => {
    if (!q) return true;
    if (item.name.toLowerCase().includes(q)) return true;
    return item.childrenIds.some((cid) => {
      const child = byId.get(cid);
      return child ? matchesSearch(child, q) : false;
    });
  };

  const toggleCollapse = (id: string) => {
    setCollapsed((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const renderNode = (item: SceneTreeSnapshotItem, depth: number) => {
    const q = search.trim().toLowerCase();
    if (q && !matchesSearch(item, q)) return null;

    const hasChildren = item.childrenIds.length > 0;
    const isCollapsed = collapsed.has(item.id) && !q;
    const isSelected = selectedNodeId === item.id;
    const isRenaming = renamingNodeId === item.id;
    const isDropTarget = dropTargetId === item.id;

    return (
      <div key={item.id}>
        <div
          draggable={item.type !== 'world_environment'}
          onDragStart={(e) => {
            setDraggedId(item.id);
            e.dataTransfer.setData('text/dinamika-node-id', item.id);
            e.dataTransfer.effectAllowed = 'move';
          }}
          onDragOver={(e) => {
            if (!draggedId || draggedId === item.id || item.type === 'world_environment') return;
            e.preventDefault();
            setDropTargetId(item.id);
          }}
          onDragLeave={() => {
            if (dropTargetId === item.id) setDropTargetId(null);
          }}
          onDrop={(e) => {
            e.preventDefault();
            setDropTargetId(null);
            const nodeId = e.dataTransfer.getData('text/dinamika-node-id') || draggedId;
            if (nodeId && nodeId !== item.id) {
              engineRef.current?.reparentNode(nodeId, item.id);
            }
            setDraggedId(null);
          }}
          onDragEnd={() => {
            setDraggedId(null);
            setDropTargetId(null);
          }}
          onClick={() => engineRef.current?.sceneManager.selectNode(item.id)}
          onDoubleClick={() => {
            setRenameDraft(item.name);
            onStartRename(item.id);
          }}
          className={`group h-6 pr-1.5 flex items-center gap-1 cursor-pointer text-[11px] transition-colors ${
            isDropTarget
              ? 'bg-amber-500/25 ring-1 ring-inset ring-amber-400'
              : isSelected
                ? 'bg-amber-500/18 text-amber-100 border-l-2 border-amber-400'
                : 'text-[#c9d0db] hover:bg-[#1b202b] border-l-2 border-transparent'
          }`}
          style={{ paddingLeft: `${depth * 13 + 6}px` }}
        >
          {/* Expand chevron */}
          <button
            onClick={(e) => {
              e.stopPropagation();
              toggleCollapse(item.id);
            }}
            className={`w-3.5 h-3.5 flex items-center justify-center shrink-0 ${
              hasChildren ? 'text-[#7b869a] hover:text-white' : 'invisible'
            }`}
          >
            {isCollapsed ? (
              <ChevronRight className="w-3 h-3" />
            ) : (
              <ChevronDown className="w-3 h-3" />
            )}
          </button>

          {/* Icon */}
          <span className="shrink-0">{getItemIcon(item)}</span>

          {/* Name or inline rename input */}
          {isRenaming ? (
            <input
              autoFocus
              defaultValue={renameDraft || item.name}
              onClick={(e) => e.stopPropagation()}
              onChange={(e) => setRenameDraft(e.target.value)}
              onBlur={(e) => {
                engineRef.current?.renameNode(item.id, e.target.value);
                onStopRename();
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  engineRef.current?.renameNode(item.id, (e.target as HTMLInputElement).value);
                  onStopRename();
                } else if (e.key === 'Escape') {
                  onStopRename();
                }
              }}
              className="flex-1 min-w-0 h-[18px] px-1 bg-[#0b0d12] border border-amber-500/70 rounded-[2px] text-[11px] text-white outline-none"
            />
          ) : (
            <span className={`flex-1 min-w-0 truncate ${!item.visible ? 'opacity-45 line-through' : ''}`}>
              {item.name}
            </span>
          )}

          {/* Active camera badge */}
          {item.isActiveGameCamera && (
            <span className="text-[8.5px] px-1 rounded bg-cyan-500/20 text-cyan-300 font-mono-num shrink-0">
              CAM
            </span>
          )}

          {/* Visibility toggle */}
          <button
            onClick={(e) => {
              e.stopPropagation();
              engineRef.current?.toggleNodeVisibility(item.id);
            }}
            title={item.visible ? 'Hide' : 'Show'}
            className={`w-4 h-4 flex items-center justify-center rounded shrink-0 ${
              item.visible
                ? 'opacity-0 group-hover:opacity-70 hover:!opacity-100 text-[#9aa3b2]'
                : 'opacity-90 text-amber-400'
            }`}
          >
            {item.visible ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
          </button>
        </div>

        {hasChildren && !isCollapsed && (
          <div>
            {item.childrenIds.map((cid) => {
              const child = byId.get(cid);
              return child ? renderNode(child, depth + 1) : null;
            })}
          </div>
        )}
      </div>
    );
  };

  const selectedItem = selectedNodeId ? byId.get(selectedNodeId) ?? null : null;

  return (
    <aside className="h-full flex flex-col bg-[#13161d] border-r border-[#252b37] overflow-hidden">
      {/* Header */}
      <div className="h-8 px-2.5 bg-[#171b23] border-b border-[#222834] flex items-center justify-between shrink-0">
        <span className="text-[10.5px] font-semibold uppercase tracking-wider text-[#cfd5df]">
          Scene Tree
        </span>
        <div className="flex items-center gap-1 relative">
          <button
            onClick={() => setAddOpen((o) => !o)}
            title="Add Node"
            className="h-5 px-1.5 rounded-[3px] bg-amber-500/15 hover:bg-amber-500/30 text-amber-300 text-[10px] font-medium flex items-center gap-0.5 transition-colors"
          >
            <Plus className="w-3 h-3" />
            Add
          </button>
          {addOpen && (
            <>
              <div className="fixed inset-0 z-40" onClick={() => setAddOpen(false)} />
              <div className="absolute right-0 top-6 w-44 rounded-[5px] bg-[#161a22] border border-[#2f3747] shadow-2xl py-1 z-50 max-h-80 overflow-y-auto">
                {ADD_MENU_ITEMS.map((section) => (
                  <div key={section.section}>
                    <div className="px-2.5 pt-1.5 pb-0.5 text-[9px] font-semibold uppercase tracking-wider text-[#687385]">
                      {section.section}
                    </div>
                    {section.items.map((it) => (
                      <button
                        key={it.kind}
                        onClick={() => {
                          engineRef.current?.createNode(it.kind);
                          setAddOpen(false);
                        }}
                        className="w-full px-3 py-1 text-left text-[11px] text-[#d5dbe5] hover:bg-amber-500/20 hover:text-amber-200 transition-colors"
                      >
                        {it.label}
                      </button>
                    ))}
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      </div>

      {/* Search bar */}
      <div className="p-1.5 border-b border-[#222834] shrink-0">
        <div className="relative flex items-center">
          <Search className="w-3 h-3 text-[#687385] absolute left-2 pointer-events-none" />
          <input
            type="text"
            placeholder="Filter nodes..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full h-6 pl-6 pr-2 rounded-[3px] bg-[#0e1117] border border-[#252b37] focus:border-amber-500/60 text-[11px] text-[#e4e7ec] placeholder-[#5a6475] outline-none"
          />
        </div>
      </div>

      {/* Tree list (also acts as root drop zone) */}
      <div
        className="flex-1 overflow-y-auto py-1"
        onDragOver={(e) => {
          if (draggedId) e.preventDefault();
        }}
        onDrop={(e) => {
          const nodeId = e.dataTransfer.getData('text/dinamika-node-id');
          if (nodeId && e.target === e.currentTarget) {
            engineRef.current?.reparentNode(nodeId, null);
            setDraggedId(null);
            setDropTargetId(null);
          }
        }}
      >
        {roots.map((root) => renderNode(root, 0))}
      </div>

      {/* Footer quick actions */}
      <div className="h-7 px-2 border-t border-[#222834] bg-[#101319] flex items-center justify-between text-[10px] text-[#758094] shrink-0">
        <span className="font-mono-num">{tree.length} nodes</span>
        <div className="flex items-center gap-0.5">
          <button
            disabled={!selectedItem || selectedItem.type === 'world_environment' || selectedItem.type === 'terrain'}
            onClick={() => selectedNodeId && engineRef.current?.duplicateNode(selectedNodeId)}
            title="Duplicate (Ctrl+D)"
            className="w-5 h-5 rounded flex items-center justify-center hover:bg-[#1e2430] hover:text-white disabled:opacity-30 disabled:pointer-events-none"
          >
            <Copy className="w-3 h-3" />
          </button>
          <button
            disabled={!selectedItem || selectedItem.type === 'world_environment'}
            onClick={() => selectedNodeId && engineRef.current?.deleteNode(selectedNodeId)}
            title="Delete (Del)"
            className="w-5 h-5 rounded flex items-center justify-center hover:bg-rose-500/20 hover:text-rose-400 disabled:opacity-30 disabled:pointer-events-none"
          >
            <Trash2 className="w-3 h-3" />
          </button>
        </div>
      </div>
    </aside>
  );
};
