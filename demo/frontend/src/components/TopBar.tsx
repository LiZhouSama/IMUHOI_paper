import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Check,
  Cpu,
  Power,
  Square,
} from 'lucide-react';
import type {
  CalibrationState,
  RecordingStatus,
  SensorHealth,
  WorkflowStage,
} from '../types/protocol';
import type { WsConnectionState } from '../net/wsClient';

export interface TopBarProps {
  stage: WorkflowStage;
  onSelectStage: (stage: WorkflowStage) => void;
  onNextStage: () => void;
  health: SensorHealth;
  wsState: WsConnectionState;
  calibration: CalibrationState;
  recording: RecordingStatus;
  onToggleRecord: () => void;
  recordBusy: boolean;
  alertsOpen: boolean;
  onToggleAlerts: () => void;
  verifyAllPass: boolean;
  onShutdownServer: (force: boolean) => Promise<void>;
  shutdownBusy: boolean;
}

function formatTimer(sec: number): string {
  const s = Math.max(0, sec);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`;
}

export const TopBar: React.FC<TopBarProps> = ({
  stage,
  onSelectStage,
  onNextStage,
  health,
  wsState,
  calibration,
  recording,
  onToggleRecord,
  recordBusy,
  alertsOpen,
  onToggleAlerts,
  verifyAllPass,
  onShutdownServer,
  shutdownBusy,
}) => {
  const [shutdownOpen, setShutdownOpen] = useState(false);
  const shutdownRef = useRef<HTMLDivElement | null>(null);

  const backendOnline = wsState === 'connected';

  useEffect(() => {
    if (!shutdownOpen) return;
    const onMouseDown = (e: MouseEvent) => {
      if (shutdownRef.current && !shutdownRef.current.contains(e.target as Node)) {
        setShutdownOpen(false);
      }
    };
    window.addEventListener('mousedown', onMouseDown);
    return () => window.removeEventListener('mousedown', onMouseDown);
  }, [shutdownOpen]);

  useEffect(() => {
    if (!backendOnline) setShutdownOpen(false);
  }, [backendOnline]);
  const isMock = backendOnline && health.mock.enabled;
  const imu6Count = health.xsens_trackers.imu6_present.filter(Boolean).length;
  const full17Count =
    typeof health.xsens_trackers.full17_count === 'number'
      ? health.xsens_trackers.full17_count
      : Array.isArray(health.xsens_trackers.full17_present)
      ? health.xsens_trackers.full17_present.filter(Boolean).length
      : health.xsens_trackers.total_trackers;

  const sensorsReady =
    backendOnline &&
    health.xsens_pose.connected &&
    imu6Count === 6 &&
    health.tb100.connected;
  const calReady = Boolean(
    calibration.human_calibrated && calibration.world_calibrated
  );
  const verifyDone = Boolean(
    calibration.verify_approved || calibration.approved || verifyAllPass
  );

  // Only count real warning/error alerts (never treat mock info badge as warning)
  const errorCount = backendOnline
    ? health.alerts.filter((a) => a.severity === 'error').length
    : 1;
  const warnCount = backendOnline
    ? health.alerts.filter((a) => a.severity === 'warning').length
    : 0;
  const alertTotal = errorCount + warnCount;

  // Xsens status pill calculation (shows full 17/17 coverage, distinguishing mock vs real vs missing)
  let xsensStatus: PillTone = 'off';
  let xsensText = '未连接';
  if (!backendOnline) {
    xsensStatus = 'off';
    xsensText = '未连接';
  } else if (isMock) {
    if (imu6Count < 6 || full17Count < 17) {
      xsensStatus = 'warn';
      xsensText = `模拟 · 缺追踪器 ${full17Count}/17`;
    } else {
      xsensStatus = 'mock';
      xsensText = `模拟中 · 17/17`;
    }
  } else if (health.xsens_pose.connected) {
    if (!health.xsens_trackers.connected || imu6Count < 6) {
      xsensStatus = 'error';
      xsensText = `缺追踪器 ${full17Count}/17`;
    } else if (full17Count < 17) {
      xsensStatus = 'warn';
      xsensText = `缺追踪器 ${full17Count}/17`;
    } else {
      xsensStatus = 'ok';
      xsensText = `已连接 · 17/17`;
    }
  }

  // TB100 status pill calculation
  let tbStatus: PillTone = 'off';
  let tbText = '未连接';
  if (!backendOnline) {
    tbStatus = 'off';
    tbText = '未连接';
  } else if (isMock) {
    tbStatus = 'mock';
    tbText = `模拟中 · ${health.tb100.hz.toFixed(0)}Hz`;
  } else if (health.tb100.connected) {
    tbStatus = health.tb100.crc_errors > 10 ? 'warn' : 'ok';
    tbText = `已连接 · ${health.tb100.hz.toFixed(0)}Hz`;
  }

  const steps: Array<{
    id: WorkflowStage;
    num: number;
    label: string;
    done: boolean;
    warn?: boolean;
  }> = [
    {
      id: 'connect',
      num: 1,
      label: '连接',
      done: sensorsReady,
      warn:
        backendOnline &&
        health.xsens_pose.connected &&
        (!health.xsens_trackers.connected || imu6Count < 6),
    },
    { id: 'calibrate', num: 2, label: '校准', done: calReady },
    { id: 'verify', num: 3, label: '确认', done: verifyDone },
    { id: 'record', num: 4, label: '录制', done: false },
  ];

  const showRecordAction = stage === 'record' || recording.active;

  return (
    <header className="glass-panel relative z-30 flex h-14 shrink-0 items-center justify-between gap-3 border-x-0 border-t-0 px-4">
      {/* Left: Wordmark + ONLY 2 compact sensor pills */}
      <div className="flex items-center gap-3 min-w-0">
        <div className="flex items-center gap-2 shrink-0">
          <div className="relative flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-400/35 bg-gradient-to-br from-cyan-500/20 via-slate-900 to-violet-500/20 shadow-glowCyan">
            <Cpu className="h-4 w-4 text-cyan-300" />
            <span
              className={`absolute -right-0.5 -top-0.5 h-2 w-2 rounded-full ring-2 ring-[#090C11] ${
                !backendOnline
                  ? 'bg-rose-500'
                  : isMock
                  ? 'bg-violet-400'
                  : 'bg-emerald-400'
              }`}
            />
          </div>
          <span className="text-sm font-bold tracking-wide text-slate-100 whitespace-nowrap">
            IMUHOI <span className="text-cyan-400 font-semibold">采集台</span>
          </span>
        </div>

        <div className="hidden sm:flex items-center gap-1.5">
          <StatusPill
            label="人体 Xsens"
            value={xsensText}
            tone={xsensStatus}
            onClick={onToggleAlerts}
          />
          <StatusPill
            label="物体 TB100"
            value={tbText}
            tone={tbStatus}
            onClick={onToggleAlerts}
          />
        </div>
      </div>

      {/* Center: Clean 4-step numbered workflow stepper */}
      <nav className="flex items-center gap-1 rounded-xl border border-white/[0.08] bg-slate-950/70 p-1">
        {steps.map((s, idx) => {
          const active = stage === s.id;
          return (
            <React.Fragment key={s.id}>
              <button
                type="button"
                onClick={() => onSelectStage(s.id)}
                className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
                  active
                    ? 'bg-cyan-400/18 text-cyan-200 ring-1 ring-cyan-400/45 shadow-glowCyan'
                    : 'text-slate-400 hover:bg-white/5 hover:text-slate-200'
                }`}
              >
                <span
                  className={`flex h-4 w-4 items-center justify-center rounded-full font-mono text-[10px] font-bold ${
                    s.done
                      ? 'bg-emerald-500/25 text-emerald-300 ring-1 ring-emerald-400/50'
                      : s.warn
                      ? 'bg-rose-500/25 text-rose-300 ring-1 ring-rose-400/50'
                      : active
                      ? 'bg-cyan-400 text-slate-950'
                      : 'bg-white/10 text-slate-400'
                  }`}
                >
                  {s.done ? <Check className="h-2.5 w-2.5 stroke-[3]" /> : s.num}
                </span>
                <span className="whitespace-nowrap">{s.label}</span>
              </button>
              {idx < steps.length - 1 && <div className="h-px w-2.5 bg-white/10" />}
            </React.Fragment>
          );
        })}
      </nav>

      {/* Right: Optional compact alert bell + ONE primary CTA */}
      <div className="flex items-center gap-2 shrink-0">
        {alertTotal > 0 && (
          <button
            type="button"
            onClick={onToggleAlerts}
            title="查看传感器诊断与告警"
            className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition ${
              errorCount > 0
                ? 'border-rose-500/50 bg-rose-500/15 text-rose-200 hover:bg-rose-500/25'
                : 'border-amber-500/45 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25'
            } ${alertsOpen ? 'ring-1 ring-white/30' : ''}`}
          >
            <AlertTriangle className="h-3.5 w-3.5" />
            <span className="font-mono tabular-nums text-[11px]">{alertTotal}</span>
          </button>
        )}

        {showRecordAction ? (
          <button
            type="button"
            disabled={recordBusy || !backendOnline}
            onClick={onToggleRecord}
            className={`flex items-center gap-2 rounded-lg border px-3.5 py-1.5 text-xs font-bold transition ${
              recording.active
                ? 'animate-rec-pulse border-rose-400 bg-rose-500 text-white shadow-glowRose hover:bg-rose-600'
                : 'border-rose-500/55 bg-rose-500/20 text-rose-100 hover:bg-rose-500/30 hover:border-rose-400'
            } disabled:opacity-45 disabled:cursor-not-allowed`}
          >
            {recording.active ? (
              <>
                <Square className="h-3 w-3 fill-current" />
                <span>停止录制</span>
                <span className="rounded bg-black/25 px-1.5 py-0.5 font-mono text-[11px] tabular-nums">
                  {formatTimer(recording.elapsed_s)}
                </span>
                <span className="hidden md:inline font-mono text-[10px] opacity-90 tabular-nums">
                  {recording.mxtp02_frames}帧
                </span>
                {recording.drops > 0 && (
                  <span className="rounded bg-amber-400 px-1 py-0.5 font-mono text-[10px] font-bold text-slate-950 tabular-nums">
                    丢{recording.drops}
                  </span>
                )}
              </>
            ) : (
              <>
                <span className="h-2.5 w-2.5 rounded-full bg-rose-500 shadow-[0_0_8px_#F43F5E]" />
                <span>开始录制</span>
              </>
            )}
          </button>
        ) : (
          <button
            type="button"
            onClick={onNextStage}
            className="flex items-center gap-1.5 rounded-lg border border-cyan-400/50 bg-cyan-500/18 px-3.5 py-1.5 text-xs font-bold text-cyan-100 shadow-glowCyan transition hover:bg-cyan-500/28"
          >
            <span>下一步</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        )}

        {/* Compact Stop Backend Power Control */}
        <div ref={shutdownRef} className="relative">
          <button
            type="button"
            disabled={!backendOnline || shutdownBusy}
            onClick={() => setShutdownOpen((v) => !v)}
            title="停止后端"
            className={`flex items-center gap-1 rounded-lg border px-2 py-1.5 text-xs font-medium transition ${
              shutdownOpen
                ? 'border-rose-500/55 bg-rose-500/20 text-rose-200'
                : 'border-white/10 bg-white/5 text-slate-400 hover:border-rose-500/45 hover:bg-rose-500/15 hover:text-rose-200'
            } disabled:opacity-35 disabled:cursor-not-allowed`}
          >
            <Power className="h-3.5 w-3.5" />
            <span className="hidden xl:inline whitespace-nowrap">停止后端</span>
          </button>

          {shutdownOpen && backendOnline && (
            <div className="absolute right-0 top-11 z-50 w-72 rounded-xl border border-white/15 bg-[#0D121B]/95 p-3.5 shadow-2xl backdrop-blur-xl ring-1 ring-white/10">
              {recording.active ? (
                <div className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                  <div className="min-w-0">
                    <div className="text-xs font-bold text-amber-200">
                      当前正在录制中！
                    </div>
                    <p className="mt-1 text-[11px] text-amber-100/85 leading-relaxed">
                      建议先停止录制保存 .pt，再关闭后端。若强制关闭，当前未停止的采集可能无法自动导出。
                    </p>
                  </div>
                </div>
              ) : (
                <div>
                  <div className="text-xs font-bold text-slate-100">
                    停止后端与中继服务？
                  </div>
                  <p className="mt-1 text-[11px] text-slate-400 leading-relaxed">
                    将安全释放 TB100 串口并关闭 WSL 后端服务。
                  </p>
                </div>
              )}

              <div className="mt-3 flex items-center justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShutdownOpen(false)}
                  className="rounded-lg border border-white/10 bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:bg-white/10"
                >
                  取消
                </button>
                <button
                  type="button"
                  disabled={shutdownBusy}
                  onClick={async () => {
                    setShutdownOpen(false);
                    await onShutdownServer(recording.active);
                  }}
                  className="rounded-lg border border-rose-400/60 bg-rose-500/85 px-3 py-1.5 text-xs font-bold text-white transition hover:bg-rose-500 disabled:opacity-45"
                >
                  {recording.active ? '强制停止' : '确认停止'}
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </header>
  );
};

type PillTone = 'ok' | 'mock' | 'warn' | 'error' | 'off';

const PILL_STYLES: Record<PillTone, { dot: string; wrap: string }> = {
  ok: {
    dot: 'bg-emerald-400 shadow-[0_0_6px_#10B981]',
    wrap: 'border-emerald-500/30 bg-emerald-950/40 text-emerald-200',
  },
  mock: {
    dot: 'bg-violet-400 shadow-[0_0_6px_#A78BFA]',
    wrap: 'border-violet-400/40 bg-violet-950/45 text-violet-200',
  },
  warn: {
    dot: 'bg-amber-400 animate-pulse',
    wrap: 'border-amber-500/45 bg-amber-500/15 text-amber-200',
  },
  error: {
    dot: 'bg-rose-500 animate-pulse shadow-[0_0_8px_#F43F5E]',
    wrap: 'border-rose-500/50 bg-rose-500/15 text-rose-200',
  },
  off: {
    dot: 'bg-slate-600',
    wrap: 'border-white/10 bg-slate-900/70 text-slate-400',
  },
};

const StatusPill: React.FC<{
  label: string;
  value: string;
  tone: PillTone;
  onClick: () => void;
}> = ({ label, value, tone, onClick }) => {
  const s = PILL_STYLES[tone];
  return (
    <button
      type="button"
      onClick={onClick}
      className={`flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] transition hover:brightness-110 ${s.wrap}`}
    >
      <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${s.dot}`} />
      <span className="font-medium opacity-80 whitespace-nowrap">{label}</span>
      <span className="font-mono font-semibold tabular-nums whitespace-nowrap">{value}</span>
    </button>
  );
};
