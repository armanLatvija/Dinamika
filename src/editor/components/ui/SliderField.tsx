import React, { useEffect, useRef } from 'react';

interface SliderFieldProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  precision?: number;
  suffix?: string;
  onDragStart?: () => void;
  onChange: (value: number) => void;
  onCommit?: (value: number) => void;
}

/**
 * Studio range slider supporting live uniform updates during drag (`onChange`)
 * and deferred Undo/autosave/PMREM commit on release (`onCommit`).
 * Attaches a one-shot window pointerup listener so releasing outside the thumb still commits.
 */
export const SliderField: React.FC<SliderFieldProps> = ({
  label,
  value,
  min,
  max,
  step,
  precision = 2,
  suffix = '',
  onDragStart,
  onChange,
  onCommit,
}) => {
  const draggingRef = useRef(false);
  const latestValueRef = useRef(value);
  const onCommitRef = useRef(onCommit);
  onCommitRef.current = onCommit;
  latestValueRef.current = value;

  useEffect(() => {
    return () => {
      if (draggingRef.current) {
        draggingRef.current = false;
        onCommitRef.current?.(latestValueRef.current);
      }
    };
  }, []);

  const beginDrag = () => {
    if (draggingRef.current) return;
    draggingRef.current = true;
    onDragStart?.();

    const finishDrag = () => {
      window.removeEventListener('pointerup', finishDrag);
      window.removeEventListener('pointercancel', finishDrag);
      if (!draggingRef.current) return;
      draggingRef.current = false;
      onCommitRef.current?.(latestValueRef.current);
    };

    window.addEventListener('pointerup', finishDrag);
    window.addEventListener('pointercancel', finishDrag);
  };

  return (
    <div className="grid grid-cols-[1fr_76px_46px] items-center gap-2 py-[3px]">
      <span className="text-[11px] text-[#a6afc0] truncate" title={label}>
        {label}
      </span>
      <input
        type="range"
        className="studio-slider"
        min={min}
        max={max}
        step={step}
        value={value}
        onPointerDown={beginDrag}
        onChange={(e) => {
          const next = parseFloat(e.target.value);
          latestValueRef.current = next;
          onChange(next);
        }}
        onKeyDown={(e) => {
          if (
            e.key === 'ArrowLeft' ||
            e.key === 'ArrowRight' ||
            e.key === 'ArrowUp' ||
            e.key === 'ArrowDown'
          ) {
            if (!draggingRef.current) {
              draggingRef.current = true;
              onDragStart?.();
            }
          }
        }}
        onKeyUp={(e) => {
          if (
            draggingRef.current &&
            (e.key === 'ArrowLeft' ||
              e.key === 'ArrowRight' ||
              e.key === 'ArrowUp' ||
              e.key === 'ArrowDown')
          ) {
            draggingRef.current = false;
            onCommit?.(latestValueRef.current);
          }
        }}
      />
      <span className="text-[10.5px] font-mono-num text-[#d8dce3] text-right">
        {value.toFixed(precision)}
        {suffix}
      </span>
    </div>
  );
};
