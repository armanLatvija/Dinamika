import React, { useEffect, useRef, useState } from 'react';

interface ScrubInputProps {
  label?: string;
  axisColor?: string;
  value: number;
  step?: number;
  min?: number;
  max?: number;
  precision?: number;
  suffix?: string;
  onChange: (value: number) => void;
  onCommit?: (value: number) => void;
}

/**
 * UE5/Blender-style drag-to-scrub numeric input.
 * Drag horizontally on the label/input to scrub (Shift for 10x finer control).
 * Click/double-click to type an exact number directly.
 */
export const ScrubInput: React.FC<ScrubInputProps> = ({
  label,
  axisColor,
  value,
  step = 0.05,
  min,
  max,
  precision = 2,
  suffix = '',
  onChange,
  onCommit,
}) => {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(String(value));
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!editing) {
      setDraft(Number.isFinite(value) ? value.toFixed(precision) : '0');
    }
  }, [value, precision, editing]);

  const clampVal = (v: number) => {
    let next = v;
    if (min !== undefined) next = Math.max(min, next);
    if (max !== undefined) next = Math.min(max, next);
    return Number(next.toFixed(precision));
  };

  const handlePointerDown = (e: React.PointerEvent) => {
    if (editing || e.button !== 0) return;
    e.preventDefault();
    const startX = e.clientX;
    const startVal = value;
    let moved = false;
    let latest = value;

    const onMove = (ev: PointerEvent) => {
      const dx = ev.clientX - startX;
      if (Math.abs(dx) > 2) moved = true;
      const mult = ev.shiftKey ? 0.1 : ev.altKey ? 5 : 1;
      latest = clampVal(startVal + dx * step * mult);
      onChange(latest);
    };

    const onUp = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      document.body.style.cursor = '';
      if (moved) {
        onCommit?.(latest);
      } else {
        setEditing(true);
        requestAnimationFrame(() => {
          inputRef.current?.focus();
          inputRef.current?.select();
        });
      }
    };

    document.body.style.cursor = 'ew-resize';
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  };

  const commitDraft = () => {
    const parsed = parseFloat(draft);
    if (Number.isFinite(parsed)) {
      const clamped = clampVal(parsed);
      onChange(clamped);
      onCommit?.(clamped);
    }
    setEditing(false);
  };

  return (
    <div
      className="flex items-center h-[22px] rounded-[3px] bg-[#0e1117] border border-[#252b37] focus-within:border-amber-500/70 overflow-hidden transition-colors"
    >
      {label && (
        <span
          onPointerDown={handlePointerDown}
          title="Drag horizontally to scrub (Shift = fine)"
          className="h-full px-1.5 flex items-center justify-center text-[10px] font-semibold cursor-ew-resize select-none shrink-0"
          style={{
            backgroundColor: axisColor ? `${axisColor}22` : '#191d26',
            color: axisColor ?? '#9aa3b2',
            borderRight: '1px solid #252b37',
          }}
        >
          {label}
        </span>
      )}
      {editing ? (
        <input
          ref={inputRef}
          type="number"
          className="no-spinners w-full h-full px-1.5 bg-transparent text-[11px] font-mono-num text-[#e4e7ec] outline-none"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commitDraft}
          onKeyDown={(e) => {
            if (e.key === 'Enter') commitDraft();
            if (e.key === 'Escape') setEditing(false);
          }}
        />
      ) : (
        <div
          onPointerDown={handlePointerDown}
          className="w-full h-full px-1.5 flex items-center justify-end text-[11px] font-mono-num text-[#d8dce3] cursor-ew-resize truncate"
        >
          {Number.isFinite(value) ? value.toFixed(precision) : '0.00'}
          {suffix}
        </div>
      )}
    </div>
  );
};
