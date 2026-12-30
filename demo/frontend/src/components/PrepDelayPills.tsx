import React from 'react';
import { Timer } from 'lucide-react';

export interface PrepDelayPillsProps {
  value: number;
  options: ReadonlyArray<number>;
  onChange: (seconds: number) => void;
  disabled?: boolean;
  zeroLabel?: string;
}

export const PrepDelayPills: React.FC<PrepDelayPillsProps> = ({
  value,
  options,
  onChange,
  disabled = false,
  zeroLabel = '0s',
}) => (
  <div className="flex items-center justify-between gap-2 text-[11px]">
    <span className="inline-flex items-center gap-1 text-slate-400 whitespace-nowrap">
      <Timer className="h-3 w-3 text-cyan-400" />
      <span>准备倒计时</span>
    </span>
    <div className="inline-flex items-center gap-0.5 rounded-lg border border-white/10 bg-slate-950/80 p-0.5 font-mono text-[10px] tabular-nums">
      {options.map((sec) => {
        const active = value === sec;
        const label = sec === 0 ? zeroLabel : `${sec}s`;
        return (
          <button
            key={sec}
            type="button"
            disabled={disabled}
            onClick={() => onChange(sec)}
            className={`rounded-md px-2 py-0.5 font-semibold transition ${
              active
                ? 'bg-cyan-400/20 text-cyan-200 ring-1 ring-cyan-400/45'
                : 'text-slate-400 hover:text-slate-200'
            } disabled:opacity-45`}
          >
            {label}
          </button>
        );
      })}
    </div>
  </div>
);
