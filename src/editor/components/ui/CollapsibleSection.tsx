import React, { useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';

interface CollapsibleSectionProps {
  title: string;
  icon?: React.ReactNode;
  defaultOpen?: boolean;
  rightSlot?: React.ReactNode;
  children: React.ReactNode;
}

export const CollapsibleSection: React.FC<CollapsibleSectionProps> = ({
  title,
  icon,
  defaultOpen = true,
  rightSlot,
  children,
}) => {
  const [open, setOpen] = useState(defaultOpen);

  return (
    <div className="border-b border-[#222834]">
      <div
        role="button"
        tabIndex={0}
        onClick={() => setOpen((o) => !o)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') setOpen((o) => !o);
        }}
        className="w-full h-7 px-2.5 flex items-center justify-between bg-[#171b23] hover:bg-[#1c212c] cursor-pointer transition-colors"
      >
        <div className="flex items-center gap-1.5 min-w-0">
          {open ? (
            <ChevronDown className="w-3.5 h-3.5 text-[#7a8599] shrink-0" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5 text-[#7a8599] shrink-0" />
          )}
          {icon && <span className="text-amber-400/90 shrink-0">{icon}</span>}
          <span className="text-[10.5px] font-semibold uppercase tracking-wider text-[#cfd5df] truncate">
            {title}
          </span>
        </div>
        {rightSlot && (
          <div
            onClick={(e) => e.stopPropagation()}
            className="flex items-center gap-1 shrink-0"
          >
            {rightSlot}
          </div>
        )}
      </div>
      {open && <div className="px-2.5 py-2 space-y-1.5 bg-[#13161d]">{children}</div>}
    </div>
  );
};
