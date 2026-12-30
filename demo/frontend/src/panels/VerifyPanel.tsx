import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Lock,
  RotateCcw,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import type { LiveVerifyState, VerifyCheck } from '../types/protocol';
import { PrepDelayPills } from '../components/PrepDelayPills';

export interface VerifyPanelProps {
  backendOnline: boolean;
  prepActive: boolean;
  verify: LiveVerifyState;
  graspHistory: number[];
  onLockGrasp: (hand: 'right' | 'left', prepS: number) => Promise<boolean>;
  onResetGrasp: () => Promise<void>;
  onApproveAndEnterRecord: () => Promise<void>;
}

const CHECK_LABELS_ZH: Record<string, string> = {
  gravity: 'TB100 重力静置残差',
  tb100_gravity: 'TB100 重力静置残差',
  gyro_corr: '3D 旋转陀螺相关度',
  world_gyro_corr: '3D 旋转陀螺相关度',
  wahba: 'Wahba 倾角残差',
  wahba_tilt: 'Wahba 倾角残差',
  imu6_rms: '身体 6-IMU 静置噪声',
  human_static_rms: '身体 6-IMU 静置噪声',
  human_cal: '人体 6-IMU 校准状态',
  human_calibrated: '人体 6-IMU 校准状态',
  obj_anchor: '物体初始位置锚点',
  obj_init: '物体初始位置锚点',
  grasp_sync: '刚体握持同步误差',
};

const FALLBACK_CHECKS: VerifyCheck[] = [
  { id: 'gravity', label: 'TB100 重力静置残差', status: 'warn', value: '—', threshold: '< 0.15 m/s²' },
  { id: 'gyro_corr', label: '3D 旋转陀螺相关度', status: 'warn', value: '—', threshold: '>= 0.92' },
  { id: 'imu6_rms', label: '身体 6-IMU 静置噪声', status: 'warn', value: '—', threshold: '< 0.25 m/s²' },
  { id: 'human_cal', label: '人体 6-IMU 校准状态', status: 'warn', value: '待校准', threshold: '已完成' },
  { id: 'obj_anchor', label: '物体初始位置锚点', status: 'warn', value: '待设定', threshold: '已确认' },
];

function localizeCheckLabel(chk: VerifyCheck): string {
  const key = chk.id.toLowerCase();
  if (CHECK_LABELS_ZH[key]) return CHECK_LABELS_ZH[key];
  const lower = chk.label.toLowerCase();
  if (lower.includes('gravity')) return 'TB100 重力静置残差';
  if (lower.includes('corr')) return '3D 旋转陀螺相关度';
  if (lower.includes('wahba') || lower.includes('tilt')) return 'Wahba 倾角残差';
  if (lower.includes('rms') || lower.includes('static')) return '身体 6-IMU 静置噪声';
  if (lower.includes('human')) return '人体 6-IMU 校准状态';
  if (lower.includes('anchor') || lower.includes('init')) return '物体初始位置锚点';
  if (lower.includes('grasp') || lower.includes('sync')) return '刚体握持同步误差';
  return chk.label;
}

export const VerifyPanel: React.FC<VerifyPanelProps> = ({
  backendOnline,
  prepActive,
  verify,
  graspHistory,
  onLockGrasp,
  onResetGrasp,
  onApproveAndEnterRecord,
}) => {
  const [hand, setHand] = useState<'right' | 'left'>(
    verify.hand === 'left' ? 'left' : 'right'
  );
  const [graspPrepS, setGraspPrepS] = useState(3);
  const [busy, setBusy] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w <= 0 || h <= 0) return;

    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    if (graspHistory.length < 2) {
      ctx.fillStyle = 'rgba(148, 163, 184, 0.58)';
      ctx.font = '11px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('点击「锁定握持参考」后实时显示同步误差曲线', w * 0.5, h * 0.5);
      return;
    }

    const maxY = Math.max(12, ...graspHistory, 10);
    const passY = h - (3.0 / maxY) * (h - 12) - 6;

    ctx.strokeStyle = 'rgba(16, 185, 129, 0.48)';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, passY);
    ctx.lineTo(w, passY);
    ctx.stroke();
    ctx.setLineDash([]);

    const stepX = w / Math.max(1, graspHistory.length - 1);
    const lastVal = graspHistory[graspHistory.length - 1];
    const strokeColor =
      lastVal <= 3.0 ? '#10B981' : lastVal <= 8.0 ? '#F59E0B' : '#F43F5E';

    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, lastVal <= 3.0 ? 'rgba(16,185,129,0.28)' : 'rgba(245,158,11,0.25)');
    grad.addColorStop(1, 'rgba(9,12,17,0)');

    ctx.beginPath();
    graspHistory.forEach((v, idx) => {
      const x = idx * stepX;
      const y = h - Math.min(1, v / maxY) * (h - 12) - 6;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.lineTo(w, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();
  }, [graspHistory]);

  const errDeg = verify.grasp_err_deg;
  const errColor =
    errDeg === null
      ? 'text-slate-400'
      : errDeg <= 3.0
      ? 'text-emerald-400'
      : errDeg <= 8.0
      ? 'text-amber-400'
      : 'text-rose-400';

  const checks = verify.checks.length > 0 ? verify.checks : FALLBACK_CHECKS;

  return (
    <div className="space-y-3 pb-4">
      {/* Clear Chinese Instruction Box */}
      <div className="rounded-xl border border-cyan-400/25 bg-cyan-500/8 px-3.5 py-2.5 text-xs text-slate-200 leading-relaxed">
        趁物体还在手里，点击<strong>「锁定握持参考」</strong>转动手腕，确认 3D 中两套坐标轴同步旋转且误差 &lt; 3°。点击下方确认后将自动释放手部锁定。
      </div>

      {/* Rigid-Grasp Lockstep Card */}
      <section className="glass-card rounded-xl p-3.5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Lock className="h-4 w-4 text-cyan-400" />
            <h3 className="text-xs font-bold text-slate-100">手-物同步验证</h3>
          </div>
          <span
            className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
              verify.locked
                ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/40'
                : 'bg-slate-800 text-slate-400'
            }`}
          >
            {verify.locked
              ? `已锁定（${verify.hand === 'left' ? '左手' : '右手'}）`
              : '未锁定'}
          </span>
        </div>

        <div className="mt-2.5">
          <PrepDelayPills
            value={graspPrepS}
            options={[0, 3, 5]}
            onChange={setGraspPrepS}
            disabled={busy || prepActive || !backendOnline}
          />
        </div>

        <div className="mt-2 flex items-center gap-1.5">
          <div className="grid grid-cols-2 rounded-lg border border-white/10 bg-slate-950 p-0.5 text-xs font-medium">
            <button
              type="button"
              onClick={() => setHand('right')}
              className={`rounded-md px-2.5 py-1 transition ${
                hand === 'right'
                  ? 'bg-cyan-400/20 text-cyan-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              右手
            </button>
            <button
              type="button"
              onClick={() => setHand('left')}
              className={`rounded-md px-2.5 py-1 transition ${
                hand === 'left'
                  ? 'bg-cyan-400/20 text-cyan-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              左手
            </button>
          </div>

          <button
            type="button"
            disabled={busy || prepActive || !backendOnline}
            onClick={async () => {
              setBusy(true);
              try {
                await onLockGrasp(hand, graspPrepS);
              } finally {
                setBusy(false);
              }
            }}
            className="flex-1 rounded-lg border border-cyan-400/50 bg-cyan-500/20 py-1.5 text-xs font-bold text-cyan-100 shadow-glowCyan transition hover:bg-cyan-500/30 disabled:opacity-45"
          >
            {`锁定握持参考${graspPrepS > 0 ? ` · ${graspPrepS}s后` : ''}`}
          </button>

          <button
            type="button"
            disabled={busy || prepActive || !verify.locked}
            onClick={async () => {
              setBusy(true);
              try {
                await onResetGrasp();
              } finally {
                setBusy(false);
              }
            }}
            title="重置锁存"
            className="rounded-lg border border-white/10 bg-white/5 p-1.5 text-slate-300 hover:bg-white/10 disabled:opacity-35"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* Big Clean Error Readout */}
        <div className="mt-3 flex items-baseline justify-between rounded-xl border border-white/10 bg-slate-950/75 px-3.5 py-2.5">
          <div>
            <div className="text-xs font-medium text-slate-300">同步误差</div>
            <div className="mt-0.5 text-[10px] text-slate-500">理想值 &lt; 3.0°</div>
          </div>
          <div className={`font-mono text-3xl font-bold tracking-tight tabular-nums ${errColor}`}>
            {errDeg !== null ? `${errDeg.toFixed(1)}°` : '—.—°'}
          </div>
        </div>

        {/* Compact Sparkline with Header */}
        <div className="mt-2.5 overflow-hidden rounded-xl border border-white/[0.07] bg-slate-950/70 p-2">
          <div className="mb-1 flex items-center justify-between text-[10px]">
            <span className="text-slate-500">同步误差曲线</span>
            <span className="inline-flex items-center gap-1.5 font-mono text-emerald-400/90">
              <span className="inline-block w-3 border-t border-dashed border-emerald-400" />
              3.0° 合格线
            </span>
          </div>
          <canvas ref={canvasRef} className="h-[62px] w-full block" />
        </div>
      </section>

      {/* Traffic-Light Checklist */}
      <section className="glass-card rounded-xl p-3.5">
        <div className="mb-2 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <h3 className="text-xs font-bold text-slate-100">录制前检查清单</h3>
          </div>
          <span
            className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
              verify.all_pass
                ? 'bg-emerald-500/20 text-emerald-300'
                : 'bg-amber-500/20 text-amber-300'
            }`}
          >
            {verify.all_pass ? '全部通过' : '待完善'}
          </span>
        </div>

        <div className="space-y-1.5">
          {checks.slice(0, 6).map((chk) => {
            const Icon =
              chk.status === 'pass'
                ? CheckCircle2
                : chk.status === 'fail'
                ? XCircle
                : AlertTriangle;
            const badgeCls =
              chk.status === 'pass'
                ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300'
                : chk.status === 'fail'
                ? 'border-rose-500/45 bg-rose-500/15 text-rose-300'
                : 'border-amber-500/35 bg-amber-500/10 text-amber-300';
            return (
              <div
                key={chk.id}
                className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.06] bg-slate-950/60 px-2.5 py-2 text-xs"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <Icon
                    className={`h-3.5 w-3.5 shrink-0 ${
                      chk.status === 'pass'
                        ? 'text-emerald-400'
                        : chk.status === 'fail'
                        ? 'text-rose-400'
                        : 'text-amber-400'
                    }`}
                  />
                  <span className="truncate text-slate-200">{localizeCheckLabel(chk)}</span>
                </div>
                <span
                  className={`shrink-0 rounded-md border px-2 py-0.5 font-mono text-[11px] font-semibold tabular-nums ${badgeCls}`}
                >
                  {typeof chk.value === 'number' ? chk.value.toFixed(2) : String(chk.value)}
                </span>
              </div>
            );
          })}
        </div>
      </section>

      {/* Primary CTA */}
      <button
        type="button"
        disabled={busy || !backendOnline}
        onClick={async () => {
          setBusy(true);
          try {
            await onApproveAndEnterRecord();
          } finally {
            setBusy(false);
          }
        }}
        className="flex w-full items-center justify-center gap-2 rounded-xl border border-emerald-400/55 bg-gradient-to-r from-emerald-500/25 via-cyan-500/20 to-emerald-500/25 py-3 text-xs font-bold text-emerald-100 shadow-glowEmerald transition hover:brightness-115 disabled:opacity-45"
      >
        <span>确认对齐无误，去设初始位置与录制</span>
        <ArrowRight className="h-4 w-4" />
      </button>
    </div>
  );
};
