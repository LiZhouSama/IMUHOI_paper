import React, { useState } from 'react';
import { AlertCircle, AlertTriangle, Check, CheckCircle2, Copy, Info, X } from 'lucide-react';
import type { ToastItem } from '../types/protocol';

export interface ToastStackProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

export const ToastStack: React.FC<ToastStackProps> = ({ toasts, onDismiss }) => {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  if (toasts.length === 0) return null;

  const handleCopy = (id: string, text: string) => {
    void navigator.clipboard?.writeText(text);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
  };

  return (
    <div className="pointer-events-none fixed top-[148px] left-4 z-40 flex w-[360px] max-w-[calc(100vw-2rem)] flex-col gap-2">
      {toasts.map((t) => {
        const style =
          t.severity === 'success'
            ? 'border-emerald-500/45 bg-emerald-950/94 text-emerald-100'
            : t.severity === 'error'
            ? 'border-rose-500/50 bg-rose-950/94 text-rose-100'
            : t.severity === 'warning'
            ? 'border-amber-500/45 bg-amber-950/94 text-amber-100'
            : 'border-cyan-400/40 bg-slate-900/95 text-slate-100';

        const Icon =
          t.severity === 'success'
            ? CheckCircle2
            : t.severity === 'error'
            ? AlertCircle
            : t.severity === 'warning'
            ? AlertTriangle
            : Info;

        return (
          <div
            key={t.id}
            className={`pointer-events-auto flex items-start gap-2.5 rounded-xl border px-3.5 py-2.5 text-xs shadow-2xl backdrop-blur-md ${style}`}
          >
            <Icon className="mt-0.5 h-4 w-4 shrink-0" />
            <div className="min-w-0 flex-1">
              <div className="font-semibold whitespace-normal break-words">{t.title}</div>
              {t.detail && (
                <div className="mt-0.5 whitespace-normal break-words font-mono text-[11px] opacity-85 leading-relaxed">
                  {t.detail}
                </div>
              )}
              {t.copyText && (
                <button
                  type="button"
                  onClick={() => handleCopy(t.id, t.copyText!)}
                  className="mt-1.5 inline-flex items-center gap-1 rounded-md border border-white/15 bg-white/10 px-2 py-0.5 font-mono text-[10px] font-medium hover:bg-white/20"
                >
                  {copiedId === t.id ? (
                    <>
                      <Check className="h-3 w-3 text-emerald-300" />
                      已复制
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" />
                      复制路径
                    </>
                  )}
                </button>
              )}
            </div>
            <button
              type="button"
              onClick={() => onDismiss(t.id)}
              className="rounded p-0.5 opacity-65 hover:bg-white/10 hover:opacity-100"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        );
      })}
    </div>
  );
};
