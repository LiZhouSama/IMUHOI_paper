import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Anchor,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  Copy,
  Crosshair,
  Download,
  Film,
  FolderOpen,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
  Zap,
} from 'lucide-react';
import type {
  CalibrationState,
  ExportFileEntry,
  InferJobStatus,
  LiveImu6State,
  LiveInferState,
  RecordingStatus,
  TakeSession,
} from '../types/protocol';
import { IMU6_SLOT_LABELS } from '../types/protocol';
import { PrepDelayPills } from '../components/PrepDelayPills';

export interface RecordConfig {
  seqName: string;
  humanImuSource: 'real' | 'synth';
  accFilterMode: 'imuhoi_7_5hz' | 'standard_12hz' | 'raw';
  applyLeverArm: boolean;
  prepSeconds: number;
  enableLiveInfer: boolean;
}

export interface RecordPanelProps {
  backendOnline: boolean;
  prepActive: boolean;
  calibration: CalibrationState;
  onProbeDock: (
    anchorJoint: string,
    handOffsetM: [number, number, number],
    prepS: number
  ) => Promise<boolean>;
  onConfirmObjectInit: (
    params: {
      mode: 'dock' | 'palm_touch' | 'bimanual_clamp' | 'manual';
      anchor_joint?: string;
      hand_offset_m?: [number, number, number];
      obj_offset_m?: [number, number, number];
      snap_plane_y?: number | null;
      contact_init?: [number, number, number];
    },
    prepS: number
  ) => Promise<boolean>;
  config: RecordConfig;
  onChangeConfig: (next: RecordConfig) => void;
  recording: RecordingStatus;
  recordBusy: boolean;
  onStartRecord: () => Promise<void>;
  onStopRecord: () => Promise<void>;
  imu6: LiveImu6State;
  tbAccHistory: Array<[number, number, number]>;
  sessions: TakeSession[];
  sessionsLoading: boolean;
  onRefreshSessions: () => Promise<void>;
  activePlaybackKey: string | null;
  onInspectPlayback: (takeId: string, ptFile?: string, inferFile?: string | null) => Promise<void>;
  onReexportSession: (takeId: string) => Promise<void>;
  onRunInference: (takeId: string, ptFile: string) => Promise<void>;
  onDeleteSession: (takeId: string) => Promise<void>;
  onDeleteSessionExport: (takeId: string, filename: string) => Promise<void>;
  activeInferJobs: Record<string, InferJobStatus>;
  inferenceAvailable: boolean;
  liveInfer: LiveInferState;
  liveInferBusy: boolean;
  alignGtDelayed: boolean;
  onToggleAlignGtDelayed: () => void;
  onToggleEnableLiveInfer: (enabled: boolean) => Promise<void>;
  onResetLiveInfer: () => Promise<void>;
}

const JOINT_OPTIONS: ReadonlyArray<{ id: string; label: string }> = [
  { id: 'right_palm', label: '右手掌心 (SMPL 40)' },
  { id: 'left_palm', label: '左手掌心 (SMPL 25)' },
  { id: 'right_wrist', label: '右手腕' },
  { id: 'left_wrist', label: '左手腕' },
  { id: 'pelvis', label: '骨盆中心' },
  { id: 'head', label: '头部' },
];

const CONTACT_PRESETS: ReadonlyArray<{
  label: string;
  value: [number, number, number];
}> = [
  { label: '静置地面', value: [0, 0, 0] },
  { label: '右手握持', value: [0, 1, 0] },
  { label: '左手握持', value: [1, 0, 0] },
  { label: '双手握持', value: [1, 1, 0] },
];

function formatSec(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${String(m).padStart(2, '0')}:${s.toFixed(1).padStart(4, '0')}`;
}

export const RecordPanel: React.FC<RecordPanelProps> = ({
  backendOnline,
  prepActive,
  calibration,
  onProbeDock,
  onConfirmObjectInit,
  config,
  onChangeConfig,
  recording,
  recordBusy,
  onStartRecord,
  onStopRecord,
  imu6,
  tbAccHistory,
  sessions,
  sessionsLoading,
  onRefreshSessions,
  activePlaybackKey,
  onInspectPlayback,
  onReexportSession,
  onRunInference,
  onDeleteSession,
  onDeleteSessionExport,
  activeInferJobs,
  inferenceAvailable,
  liveInfer,
  liveInferBusy,
  alignGtDelayed,
  onToggleAlignGtDelayed,
  onToggleEnableLiveInfer,
  onResetLiveInfer,
}) => {
  const [copiedPath, setCopiedPath] = useState<string | null>(null);
  const [reexportingTake, setReexportingTake] = useState<string | null>(null);
  const [confirmDeleteKey, setConfirmDeleteKey] = useState<string | null>(null);
  const [deletingKey, setDeletingKey] = useState<string | null>(null);
  const [showExportAdv, setShowExportAdv] = useState(false);
  const [showTelemetry, setShowTelemetry] = useState(false);
  const sparkCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Card 4.1: Per-Take Object Position Init (expanded by default until confirmed)
  const [anchorOpen, setAnchorOpen] = useState<boolean>(
    () => !calibration.obj_init_confirmed
  );
  const [initTab, setInitTab] = useState<'palm_touch' | 'bimanual_clamp' | 'dock'>(
    'bimanual_clamp'
  );
  const [initPrepS, setInitPrepS] = useState(3);
  const [anchorJoint, setAnchorJoint] = useState('right_palm');
  const [handOffCm, setHandOffCm] = useState<[number, number, number]>([0, 0, 0]);
  const [objOffCm, setObjOffCm] = useState<[number, number, number]>([0, 0, 0]);
  const [showOffsetAdv, setShowOffsetAdv] = useState(false);
  const [snapEnabled, setSnapEnabled] = useState(true);
  const [snapPlaneY, setSnapPlaneY] = useState(0.0);
  const [contactInit, setContactInit] = useState<[number, number, number]>([0, 0, 0]);
  const [anchorBusy, setAnchorBusy] = useState(false);

  const prevInitConfirmedRef = useRef<boolean>(Boolean(calibration.obj_init_confirmed));
  useEffect(() => {
    const confirmed = Boolean(calibration.obj_init_confirmed);
    if (!prevInitConfirmedRef.current && confirmed) {
      setAnchorOpen(false);
    } else if (prevInitConfirmedRef.current && !confirmed) {
      setAnchorOpen(true);
    }
    prevInitConfirmedRef.current = confirmed;
  }, [calibration.obj_init_confirmed]);

  const dockPos = calibration.dock_pos ?? calibration.dock_position ?? null;
  const objInitPos = calibration.obj_trans_init ?? null;
  const anchorDisabled = anchorBusy || prepActive || recording.active || !backendOnline;

  useEffect(() => {
    if (!showTelemetry) return;
    const canvas = sparkCanvasRef.current;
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

    const midY = h * 0.5;
    ctx.strokeStyle = 'rgba(148,163,184,0.18)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();

    if (tbAccHistory.length < 2) return;

    let maxAbs = 5.0;
    for (const v of tbAccHistory) {
      maxAbs = Math.max(maxAbs, Math.abs(v[0]), Math.abs(v[1]), Math.abs(v[2]));
    }
    const stepX = w / Math.max(1, tbAccHistory.length - 1);
    const colors = ['#F43F5E', '#10B981', '#38BDF8'];

    for (let ch = 0; ch < 3; ch++) {
      ctx.beginPath();
      tbAccHistory.forEach((sample, idx) => {
        const x = idx * stepX;
        const y = midY - (sample[ch] / maxAbs) * (midY - 6);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = colors[ch];
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }, [tbAccHistory, showTelemetry]);

  const handleCopy = (path: string) => {
    void navigator.clipboard?.writeText(path);
    setCopiedPath(path);
    window.setTimeout(() => setCopiedPath((prev) => (prev === path ? null : prev)), 1500);
  };

  return (
    <div className="space-y-3 pb-4">
      {/* Card 4.1: 设定本条物体初始位置 (Per-Take Anchor Right Before Recording!) */}
      <section
        className={`glass-card rounded-xl transition ${
          anchorOpen
            ? 'border-emerald-400/35'
            : calibration.obj_init_confirmed
            ? 'border-emerald-500/25'
            : 'border-amber-500/35'
        }`}
      >
        <button
          type="button"
          onClick={() => setAnchorOpen((v) => !v)}
          className="flex w-full items-center justify-between gap-2 px-3.5 py-3 text-left"
        >
          <div className="flex min-w-0 items-center gap-2">
            {calibration.obj_init_confirmed ? (
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            ) : (
              <Anchor className="h-4 w-4 shrink-0 text-amber-400" />
            )}
            <div className="min-w-0">
              <div className="text-xs font-bold text-slate-100">
                4.1 设定本条物体初始位置
              </div>
              {!anchorOpen && (
                <div
                  className={`mt-0.5 truncate font-mono text-[10px] tabular-nums ${
                    calibration.obj_init_confirmed ? 'text-emerald-300' : 'text-amber-300'
                  }`}
                >
                  {calibration.obj_init_confirmed && objInitPos
                    ? `✓ 初始位置已锁定 [${objInitPos[0].toFixed(2)}, ${objInitPos[1].toFixed(2)}, ${objInitPos[2].toFixed(2)}] · 重新设定`
                    : '尚未设定初始位置（点击展开）'}
                </div>
              )}
            </div>
          </div>
          {anchorOpen ? (
            <ChevronDown className="h-4 w-4 shrink-0 text-slate-400" />
          ) : (
            <ChevronRight className="h-4 w-4 shrink-0 text-slate-400" />
          )}
        </button>

        {anchorOpen && (
          <div className="space-y-2.5 border-t border-white/[0.06] px-3.5 pb-3.5 pt-2.5">
            <p className="text-[11px] text-slate-300 leading-relaxed">
              将物体摆放到本条动作的起始位置并锁定，之后保持静止直接点下方开始录制。
            </p>

            {/* 3 Mode Buttons */}
            <div className="grid grid-cols-3 gap-1 rounded-lg bg-slate-950/75 p-1 text-[11px] font-semibold">
              {(
                [
                  ['palm_touch', '手掌接触'],
                  ['bimanual_clamp', '双手夹持'],
                  ['dock', '桌面基座'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  disabled={anchorDisabled}
                  onClick={() => setInitTab(id)}
                  className={`rounded-md py-1.5 transition ${
                    initTab === id
                      ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/45'
                      : 'text-slate-400 hover:text-slate-200'
                  } disabled:opacity-45`}
                >
                  {label}
                </button>
              ))}
            </div>

            {initTab === 'palm_touch' && (
              <select
                disabled={anchorDisabled}
                value={anchorJoint}
                onChange={(e) => setAnchorJoint(e.target.value)}
                className="w-full rounded-lg border border-white/10 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200"
              >
                {JOINT_OPTIONS.map((j) => (
                  <option key={j.id} value={j.id}>
                    {j.label}
                  </option>
                ))}
              </select>
            )}

            {initTab === 'dock' && (
              <div className="space-y-1.5">
                <div className="flex items-center gap-1.5">
                  <select
                    disabled={anchorDisabled}
                    value={anchorJoint}
                    onChange={(e) => setAnchorJoint(e.target.value)}
                    className="flex-1 rounded-lg border border-white/10 bg-slate-950 px-2 py-1.5 text-xs text-slate-200"
                  >
                    {JOINT_OPTIONS.map((j) => (
                      <option key={j.id} value={j.id}>
                        {j.label}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    disabled={anchorDisabled}
                    onClick={async () => {
                      setAnchorBusy(true);
                      try {
                        await onProbeDock(
                          anchorJoint,
                          [handOffCm[0] / 100, handOffCm[1] / 100, handOffCm[2] / 100],
                          initPrepS
                        );
                      } finally {
                        setAnchorBusy(false);
                      }
                    }}
                    className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-cyan-400/40 bg-cyan-500/15 px-2.5 py-1.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-45"
                  >
                    <Crosshair className="h-3.5 w-3.5" />
                    探测基座
                  </button>
                </div>
                {dockPos && (
                  <div className="rounded-lg border border-white/5 bg-slate-950/65 px-2.5 py-1 font-mono text-[11px] text-emerald-300 tabular-nums">
                    基座坐标：[{dockPos[0].toFixed(3)}, {dockPos[1].toFixed(3)}, {dockPos[2].toFixed(3)}] m
                  </div>
                )}
              </div>
            )}

            {initTab !== 'dock' && (
              <div className="flex items-center justify-between gap-2 rounded-lg border border-white/5 bg-slate-950/60 px-2.5 py-1.5">
                <label className="flex items-center gap-2 text-xs text-slate-200 cursor-pointer">
                  <input
                    type="checkbox"
                    disabled={anchorDisabled}
                    checked={snapEnabled}
                    onChange={(e) => setSnapEnabled(e.target.checked)}
                    className="accent-emerald-500"
                  />
                  <span>贴合地面 / 桌面</span>
                </label>
                <div className="flex items-center gap-1">
                  <span className="text-[10px] text-slate-500">高度 y =</span>
                  <input
                    type="number"
                    step="0.02"
                    disabled={!snapEnabled || anchorDisabled}
                    value={snapPlaneY}
                    onChange={(e) => setSnapPlaneY(Number(e.target.value) || 0)}
                    className="w-16 rounded border border-white/10 bg-slate-900 px-1.5 py-0.5 text-right font-mono text-xs text-slate-200 tabular-nums disabled:opacity-40"
                  />
                  <span className="text-[10px] text-slate-500">m</span>
                </div>
              </div>
            )}

            <div className="grid grid-cols-2 gap-1">
              {CONTACT_PRESETS.map((cp) => {
                const active =
                  contactInit[0] === cp.value[0] &&
                  contactInit[1] === cp.value[1] &&
                  contactInit[2] === cp.value[2];
                return (
                  <button
                    key={cp.label}
                    type="button"
                    disabled={anchorDisabled}
                    onClick={() => setContactInit(cp.value)}
                    className={`rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                      active
                        ? 'border-cyan-400/45 bg-cyan-500/15 text-cyan-200'
                        : 'border-white/5 bg-slate-950/60 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {cp.label}
                  </button>
                );
              })}
            </div>

            {initTab === 'palm_touch' && (
              <div>
                <button
                  type="button"
                  onClick={() => setShowOffsetAdv((v) => !v)}
                  className="flex items-center gap-1 text-[11px] text-slate-400 hover:text-slate-200"
                >
                  {showOffsetAdv ? (
                    <ChevronDown className="h-3 w-3" />
                  ) : (
                    <ChevronRight className="h-3 w-3" />
                  )}
                  <span>偏移微调 (cm)</span>
                </button>
                {showOffsetAdv && (
                  <div className="mt-1.5 space-y-2 rounded-lg border border-white/5 bg-slate-950/60 p-2">
                    <Vec3CmInput label="手部偏移 (cm)" value={handOffCm} onChange={setHandOffCm} />
                    <Vec3CmInput label="物体局部偏移 (cm)" value={objOffCm} onChange={setObjOffCm} />
                  </div>
                )}
              </div>
            )}

            <PrepDelayPills
              value={initPrepS}
              options={[0, 3, 5]}
              onChange={setInitPrepS}
              disabled={anchorDisabled}
            />

            <button
              type="button"
              disabled={anchorDisabled}
              onClick={async () => {
                setAnchorBusy(true);
                try {
                  const ok = await onConfirmObjectInit(
                    {
                      mode: initTab,
                      anchor_joint: anchorJoint,
                      hand_offset_m: [
                        handOffCm[0] / 100,
                        handOffCm[1] / 100,
                        handOffCm[2] / 100,
                      ],
                      obj_offset_m: [
                        objOffCm[0] / 100,
                        objOffCm[1] / 100,
                        objOffCm[2] / 100,
                      ],
                      snap_plane_y: initTab !== 'dock' && snapEnabled ? snapPlaneY : null,
                      contact_init: contactInit,
                    },
                    initTab === 'dock' ? 0 : initPrepS
                  );
                  if (ok) setAnchorOpen(false);
                } finally {
                  setAnchorBusy(false);
                }
              }}
              className="w-full rounded-lg border border-emerald-500/50 bg-emerald-500/20 py-2 text-xs font-bold text-emerald-100 shadow-glowEmerald transition hover:bg-emerald-500/30 disabled:opacity-45"
            >
              {anchorBusy
                ? '正在确认位置...'
                : `确认物体初始位置${initTab !== 'dock' && initPrepS > 0 ? ` · ${initPrepS}s后` : ''}`}
            </button>
          </div>
        )}
      </section>

      {/* Card 4.2: 开始录制与自动导出 .pt */}
      <section className="glass-card rounded-xl p-3.5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Film className="h-4 w-4 text-rose-400" />
            <h3 className="text-xs font-bold text-slate-100">4.2 开始录制与自动导出 .pt</h3>
          </div>
          {recording.active && (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-rose-500/20 px-2 py-0.5 font-mono text-[10px] font-bold text-rose-300 tabular-nums">
              <span className="h-1.5 w-1.5 rounded-full bg-rose-500 animate-ping" />
              {formatSec(recording.elapsed_s)}
            </span>
          )}
        </div>

        {!calibration.obj_init_confirmed && !recording.active && (
          <div className="mt-2 flex items-center gap-1.5 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-200">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" />
            <span>建议先在上方 4.1 锁定本条物体初始位置后再开始录制。</span>
          </div>
        )}

        <div className="mt-2.5 space-y-2.5">
          <div>
            <label className="block text-[11px] text-slate-400">序列名称</label>
            <input
              type="text"
              disabled={recording.active}
              value={config.seqName}
              onChange={(e) => onChangeConfig({ ...config, seqName: e.target.value })}
              placeholder="take_001"
              className="mt-1 w-full rounded-lg border border-white/10 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-cyan-400 focus:outline-none disabled:opacity-50"
            />
          </div>

          {/* Inline Live AI Inference Toggle (Strictly Active Only While Recording!) */}
          <div
            className={`rounded-xl border p-2.5 transition ${
              config.enableLiveInfer
                ? recording.active && liveInfer.active
                  ? 'border-violet-400/50 bg-violet-950/25 shadow-[0_0_16px_rgba(167,139,250,0.14)]'
                  : 'border-violet-400/30 bg-slate-950/65'
                : 'border-white/[0.07] bg-slate-950/50'
            }`}
          >
            <label
              className={`flex items-center justify-between gap-2 text-xs ${
                recording.active || !inferenceAvailable || !backendOnline
                  ? 'opacity-65 cursor-not-allowed'
                  : 'cursor-pointer'
              }`}
              title={
                !inferenceAvailable
                  ? '未检测到 IMUHOI++ 模型权重'
                  : '仅在录制期间运行实时推理，以录制第 1 帧作为 t=0 初值，停止录制立即结束'
              }
            >
              <span className="flex items-center gap-1.5 font-semibold text-slate-100">
                <Zap
                  className={`h-3.5 w-3.5 ${
                    config.enableLiveInfer ? 'text-violet-400' : 'text-slate-500'
                  }`}
                />
                <span>录制时叠加实时 AI 推理（10 帧延迟）</span>
              </span>
              <input
                type="checkbox"
                disabled={recording.active || !inferenceAvailable || !backendOnline || liveInferBusy}
                checked={config.enableLiveInfer}
                onChange={(e) => void onToggleEnableLiveInfer(e.target.checked)}
                className="h-4 w-4 accent-violet-400"
              />
            </label>

            {config.enableLiveInfer && (
              <div className="mt-2 space-y-2 border-t border-white/[0.06] pt-2">
                {!recording.active ? (
                  <>
                    <div className="flex items-center gap-1.5 text-[11px]">
                      {liveInfer.status === 'loading' || liveInferBusy ? (
                        <>
                          <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-cyan-400" />
                          <span className="text-cyan-200">模型加载到 GPU 中...</span>
                        </>
                      ) : liveInfer.status === 'error' ? (
                        <>
                          <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-rose-400" />
                          <span className="text-rose-200">{liveInfer.error || '模型预加载失败'}</span>
                        </>
                      ) : (
                        <>
                          <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                          <span className="text-emerald-200">
                            {liveInfer.status === 'armed' ? 'GPU 已就绪' : '已开启'}
                            （点击开始录制后以第 1 帧初始化并启动推理）
                          </span>
                        </>
                      )}
                    </div>

                    {!calibration.obj_init_confirmed && (
                      <div className="text-[10px] text-amber-300/90">
                        提示：4.1 物体初始位置未锁定时，录制期间将仅实时推理人体姿态。
                      </div>
                    )}
                  </>
                ) : (
                  <div className="space-y-2">
                    {/* Active Recording Live Inference Telemetry */}
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold tabular-nums ${
                          liveInfer.status === 'running'
                            ? 'border-violet-400/45 bg-violet-500/20 text-violet-200'
                            : liveInfer.status === 'error'
                            ? 'border-rose-500/45 bg-rose-500/15 text-rose-200'
                            : 'border-cyan-400/40 bg-cyan-500/15 text-cyan-200'
                        }`}
                      >
                        {liveInfer.status === 'running'
                          ? `运行中 · ${
                              liveInfer.step_ms !== null
                                ? `${liveInfer.step_ms.toFixed(1)} ms/帧`
                                : '—'
                            }`
                          : liveInfer.status === 'warming_up'
                          ? `预热 ${liveInfer.warmup_frames}/${liveInfer.warmup_target}`
                          : liveInfer.status === 'loading'
                          ? '加载模型...'
                          : liveInfer.status === 'error'
                          ? '推理异常'
                          : '启动中...'}
                      </span>

                      <button
                        type="button"
                        disabled={liveInferBusy || !liveInfer.active}
                        onClick={() => void onResetLiveInfer()}
                        title="以当前姿态与物体初始位置重新对齐 t=0"
                        className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/5 px-2 py-0.5 text-[10px] font-medium text-slate-200 hover:bg-white/10 hover:text-cyan-200 disabled:opacity-40"
                      >
                        <RotateCcw className="h-3 w-3" />
                        重置初值
                      </button>
                    </div>

                    {liveInfer.status === 'warming_up' && (
                      <div className="h-1 w-full overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full bg-cyan-400 transition-all duration-100"
                          style={{
                            width: `${Math.min(
                              100,
                              (liveInfer.warmup_frames / Math.max(1, liveInfer.warmup_target)) * 100
                            )}%`,
                          }}
                        />
                      </div>
                    )}

                    {/* Live 3-Pill Contact State Readout */}
                    <div className="grid grid-cols-3 gap-1 text-[10px] font-semibold">
                      {(
                        [
                          { label: '左手接触', val: liveInfer.pred_contact?.[0], tone: 'cyan' },
                          { label: '右手接触', val: liveInfer.pred_contact?.[1], tone: 'cyan' },
                          { label: '物体运动', val: liveInfer.pred_contact?.[2], tone: 'amber' },
                        ] as const
                      ).map((item) => {
                        const active = typeof item.val === 'number' && item.val >= 0.5;
                        const cls = active
                          ? item.tone === 'amber'
                            ? 'border-amber-400/50 bg-amber-500/20 text-amber-200'
                            : 'border-cyan-400/50 bg-cyan-500/20 text-cyan-200'
                          : 'border-white/[0.06] bg-white/[0.02] text-slate-500';
                        return (
                          <div
                            key={item.label}
                            className={`flex items-center justify-between rounded-md border px-1.5 py-1 ${cls}`}
                          >
                            <span>{item.label}</span>
                            <span className="font-mono text-[9px] tabular-nums">
                              {typeof item.val === 'number' ? item.val.toFixed(2) : '—'}
                            </span>
                          </div>
                        );
                      })}
                    </div>

                    {liveInfer.error && (
                      <div className="text-[10px] text-rose-300">{liveInfer.error}</div>
                    )}
                  </div>
                )}

                <label
                  className="flex items-center justify-between text-[11px] text-slate-300 cursor-pointer"
                  title="将 Xsens 真值人体延迟 10 帧显示，与实时 AI 预测严格对齐到同一时刻，消除相位差"
                >
                  <span>真值对齐 -10帧</span>
                  <input
                    type="checkbox"
                    checked={alignGtDelayed}
                    onChange={onToggleAlignGtDelayed}
                    className="accent-violet-400"
                  />
                </label>
              </div>
            )}
          </div>

          {!recording.active && (
            <PrepDelayPills
              value={config.prepSeconds}
              options={[0, 3, 5]}
              zeroLabel="立即 0s"
              onChange={(sec) => onChangeConfig({ ...config, prepSeconds: sec })}
              disabled={recordBusy || prepActive || !backendOnline}
            />
          )}

          {/* Big Primary Record / Stop Button */}
          {recording.active ? (
            <div className="space-y-2">
              <button
                type="button"
                disabled={recordBusy}
                onClick={() => void onStopRecord()}
                className="animate-rec-pulse flex w-full items-center justify-center gap-2 rounded-xl border border-rose-400 bg-rose-500 py-3 text-sm font-bold text-white shadow-glowRose transition hover:bg-rose-600 disabled:opacity-50"
              >
                <Square className="h-4 w-4 fill-current" />
                {recordBusy ? '正在保存并导出 .pt...' : '停止并自动转 .pt'}
              </button>
              <div className="grid grid-cols-4 gap-1 rounded-lg border border-rose-500/25 bg-rose-950/30 p-1.5 text-center font-mono text-[10px] tabular-nums">
                <div>
                  <div className="font-sans text-slate-500">姿态帧</div>
                  <div className="text-slate-100">{recording.mxtp02_frames}</div>
                </div>
                <div>
                  <div className="font-sans text-slate-500">6-IMU</div>
                  <div className="text-emerald-300">{recording.mxtp23_frames}</div>
                </div>
                <div>
                  <div className="font-sans text-slate-500">TB100</div>
                  <div className="text-amber-300">{recording.tb100_frames}</div>
                </div>
                <div>
                  <div className="font-sans text-slate-500">丢包</div>
                  <div className={recording.drops > 0 ? 'text-rose-400' : 'text-slate-300'}>
                    {recording.drops}
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <button
              type="button"
              disabled={recordBusy || prepActive || !backendOnline}
              onClick={() => void onStartRecord()}
              className="flex w-full items-center justify-center gap-2 rounded-xl border border-rose-500/55 bg-rose-500/22 py-3 text-sm font-bold text-rose-100 transition hover:bg-rose-500/32 hover:border-rose-400 disabled:opacity-45 disabled:cursor-not-allowed"
            >
              <Circle className="h-3.5 w-3.5 fill-rose-500 text-rose-400" />
              {recordBusy
                ? '正在启动...'
                : `开始录制${config.prepSeconds > 0 ? ` · ${config.prepSeconds}s后` : ''}`}
            </button>
          )}

          {/* Collapsible Advanced Export Settings (default: Real 6-IMU + IMUHOI++ 7.5Hz) */}
          <div className="border-t border-white/[0.06] pt-2">
            <button
              type="button"
              onClick={() => setShowExportAdv((v) => !v)}
              className="flex w-full items-center justify-between text-[11px] text-slate-400 hover:text-slate-200"
            >
              <span className="flex items-center gap-1">
                {showExportAdv ? (
                  <ChevronDown className="h-3.5 w-3.5" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5" />
                )}
                <span>导出高级设置</span>
              </span>
              <span className="font-mono text-[10px] text-slate-500">
                {config.humanImuSource === 'real' ? '真实6-IMU' : '合成'} ·{' '}
                {config.accFilterMode === 'imuhoi_7_5hz'
                  ? '7.5Hz'
                  : config.accFilterMode === 'standard_12hz'
                  ? '12Hz'
                  : '原始'}
              </span>
            </button>

            {showExportAdv && (
              <div className="mt-2 space-y-2 rounded-lg border border-white/[0.06] bg-slate-950/60 p-2.5 text-xs">
                <div>
                  <div className="mb-1 text-[10px] text-slate-400">human_imu 数据源</div>
                  <div className="grid grid-cols-2 rounded-lg border border-white/10 bg-slate-900 p-0.5 text-[11px] font-medium">
                    <button
                      type="button"
                      disabled={recording.active}
                      onClick={() => onChangeConfig({ ...config, humanImuSource: 'real' })}
                      className={`rounded-md py-1 transition ${
                        config.humanImuSource === 'real'
                          ? 'bg-emerald-500/20 text-emerald-200'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      真实 6-IMU（推荐）
                    </button>
                    <button
                      type="button"
                      disabled={recording.active}
                      onClick={() => onChangeConfig({ ...config, humanImuSource: 'synth' })}
                      className={`rounded-md py-1 transition ${
                        config.humanImuSource === 'synth'
                          ? 'bg-cyan-500/20 text-cyan-200'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      运动学合成
                    </button>
                  </div>
                </div>

                <div>
                  <div className="mb-1 text-[10px] text-slate-400">加速度低通滤波</div>
                  <select
                    disabled={recording.active}
                    value={config.accFilterMode}
                    onChange={(e) =>
                      onChangeConfig({
                        ...config,
                        accFilterMode: e.target.value as RecordConfig['accFilterMode'],
                      })
                    }
                    className="w-full rounded-lg border border-white/10 bg-slate-900 px-2 py-1.5 text-xs text-slate-200"
                  >
                    <option value="imuhoi_7_5hz">IMUHOI++ 7.5Hz 匹配（默认）</option>
                    <option value="standard_12hz">标准 12Hz 低通</option>
                    <option value="raw">原始未滤波</option>
                  </select>
                </div>

                <label className="flex items-center justify-between pt-1 text-[11px] text-slate-300 cursor-pointer">
                  <span>启用杆臂加速度变换补偿</span>
                  <input
                    type="checkbox"
                    disabled={recording.active}
                    checked={config.applyLeverArm}
                    onChange={(e) =>
                      onChangeConfig({ ...config, applyLeverArm: e.target.checked })
                    }
                    className="accent-cyan-400"
                  />
                </label>
              </div>
            )}
          </div>

          {/* Collapsible Live IMU Telemetry */}
          <div className="border-t border-white/[0.06] pt-2">
            <button
              type="button"
              onClick={() => setShowTelemetry((v) => !v)}
              className="flex w-full items-center justify-between text-[11px] text-slate-400 hover:text-slate-200"
            >
              <span className="flex items-center gap-1">
                {showTelemetry ? (
                  <ChevronDown className="h-3.5 w-3.5" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5" />
                )}
                <Activity className="h-3 w-3 text-cyan-400" />
                <span>实时 IMU 波形监控</span>
              </span>
              {imu6.static_rms !== null && (
                <span className="font-mono text-[10px] text-slate-500 tabular-nums">
                  RMS {imu6.static_rms.toFixed(2)}
                </span>
              )}
            </button>

            {showTelemetry && (
              <div className="mt-2 space-y-2 rounded-lg border border-white/[0.06] bg-slate-950/60 p-2.5">
                <div className="grid grid-cols-2 gap-x-2.5 gap-y-1 font-mono text-[10px] tabular-nums">
                  {IMU6_SLOT_LABELS.map((slot, idx) => {
                    const norm = imu6.acc_norms[idx] ?? 0;
                    const present = Boolean(imu6.present_mask[idx]);
                    const pct = Math.min(100, (norm / 20) * 100);
                    return (
                      <div key={slot}>
                        <div className="flex justify-between text-slate-400">
                          <span className={`font-sans ${present ? 'text-slate-300' : 'text-rose-400'}`}>
                            {slot}
                          </span>
                          <span className="text-slate-300">{norm.toFixed(1)}</span>
                        </div>
                        <div className="mt-0.5 h-1 w-full overflow-hidden rounded-full bg-slate-800">
                          <div
                            className={`h-full rounded-full transition-all duration-75 ${
                              present ? 'bg-emerald-400' : 'bg-rose-500/50'
                            }`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
                <div>
                  <div className="mb-1 flex items-center justify-between text-[10px] text-slate-400">
                    <span>TB100 世界线加速度 (m/s²)</span>
                    <span className="font-mono space-x-1">
                      <span className="text-rose-400">X</span>
                      <span className="text-emerald-400">Y</span>
                      <span className="text-sky-400">Z</span>
                    </span>
                  </div>
                  <canvas
                    ref={sparkCanvasRef}
                    className="h-[52px] w-full rounded bg-slate-950/80 block"
                  />
                </div>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Captured Sessions Library */}
      <section className="glass-card rounded-xl p-3.5">
        <div className="mb-2.5 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <FolderOpen className="h-4 w-4 text-violet-400" />
            <h3 className="text-xs font-bold text-slate-100">
              4.3 历史采集记录 ({sessions.length})
            </h3>
          </div>
          <button
            type="button"
            disabled={sessionsLoading || !backendOnline}
            onClick={() => void onRefreshSessions()}
            title="刷新列表"
            className="rounded p-1 text-slate-400 hover:bg-white/10 hover:text-slate-200"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${sessionsLoading ? 'animate-spin' : ''}`} />
          </button>
        </div>

        {sessions.length === 0 ? (
          <div className="rounded-lg border border-dashed border-white/10 bg-slate-950/40 px-3 py-6 text-center text-xs text-slate-500 leading-relaxed">
            暂无录制序列。点击上方<strong>「开始录制」</strong>采集并自动生成 `.pt` 文件。
          </div>
        ) : (
          <div className="max-h-[380px] space-y-2 overflow-y-auto pr-0.5">
            {sessions.map((take) => {
              const exportsList: ExportFileEntry[] =
                take.exports && take.exports.length > 0 ? take.exports : [];

              return (
                <div
                  key={take.take_id}
                  className="rounded-xl border border-white/10 bg-slate-950/65 p-2.5 space-y-2"
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <div className="min-w-0">
                      <div className="truncate font-mono text-xs font-semibold text-slate-100">
                        {take.seq_name || take.take_id}
                      </div>
                      <div className="font-mono text-[10px] text-slate-500 tabular-nums">
                        {take.duration_s ? `${take.duration_s.toFixed(1)}s` : ''}
                        {take.num_frames ? ` · ${take.num_frames} 帧` : ''}
                      </div>
                    </div>

                    {confirmDeleteKey === `take::${take.take_id}` ? (
                      <div className="flex shrink-0 items-center gap-1">
                        <button
                          type="button"
                          disabled={deletingKey === `take::${take.take_id}`}
                          onClick={async () => {
                            const dKey = `take::${take.take_id}`;
                            setDeletingKey(dKey);
                            try {
                              await onDeleteSession(take.take_id);
                              setConfirmDeleteKey(null);
                            } finally {
                              setDeletingKey(null);
                            }
                          }}
                          className="rounded-md border border-rose-400/60 bg-rose-500/25 px-2 py-1 text-[10px] font-bold text-rose-100 hover:bg-rose-500/40 disabled:opacity-45"
                        >
                          {deletingKey === `take::${take.take_id}` ? '删除中' : '确认删除'}
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteKey(null)}
                          className="rounded-md border border-white/10 bg-white/5 px-1.5 py-1 text-[10px] text-slate-300 hover:bg-white/10"
                        >
                          取消
                        </button>
                      </div>
                    ) : (
                      <div className="flex shrink-0 items-center gap-1">
                        <button
                          type="button"
                          disabled={reexportingTake === take.take_id || !backendOnline}
                          onClick={async () => {
                            setReexportingTake(take.take_id);
                            try {
                              await onReexportSession(take.take_id);
                            } finally {
                              setReexportingTake(null);
                            }
                          }}
                          title="按当前导出高级设置重新导出 .pt"
                          className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/5 px-2 py-1 text-[10px] text-slate-300 hover:bg-white/10 hover:text-cyan-200 disabled:opacity-40"
                        >
                          {reexportingTake === take.take_id ? (
                            <Loader2 className="h-3 w-3 animate-spin" />
                          ) : (
                            <Download className="h-3 w-3" />
                          )}
                          重导
                        </button>
                        <button
                          type="button"
                          disabled={!backendOnline || recording.active}
                          onClick={() => setConfirmDeleteKey(`take::${take.take_id}`)}
                          title="删除采集"
                          className="rounded-md p-1 text-slate-500 transition hover:bg-rose-500/15 hover:text-rose-300 disabled:opacity-35"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    )}
                  </div>

                  {exportsList.length === 0 ? (
                    <button
                      type="button"
                      disabled={reexportingTake === take.take_id || !backendOnline}
                      onClick={async () => {
                        setReexportingTake(take.take_id);
                        try {
                          await onReexportSession(take.take_id);
                        } finally {
                          setReexportingTake(null);
                        }
                      }}
                      className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 py-1.5 text-xs font-semibold text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-45"
                    >
                      {reexportingTake === take.take_id ? (
                        <>
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          正在导出 .pt...
                        </>
                      ) : (
                        <>
                          <Download className="h-3.5 w-3.5" />
                          导出 .pt
                        </>
                      )}
                    </button>
                  ) : (
                    <div className="space-y-1.5">
                      {exportsList.map((exp) => {
                        const key = `${take.take_id}::${exp.filename}`;
                        const isPlaying = activePlaybackKey === key;
                        const job = activeInferJobs[key];
                        const jobRunning =
                          job &&
                          (job.status === 'queued' ||
                            job.status === 'loading' ||
                            job.status === 'running');
                        const copyTarget = exp.path || exp.rel_path || exp.filename;
                        const inferReady = exp.inference_ready !== false;
                        const inferBlockedMsg =
                          exp.inference_warning ||
                          '该序列缺少已确认的物体初始锚点或裁剪起点非静止，无法运行 AI 推理';

                        return (
                          <div
                            key={exp.filename}
                            className={`rounded-lg border p-2 transition ${
                              isPlaying
                                ? 'border-violet-400/55 bg-violet-500/15'
                                : 'border-white/[0.06] bg-white/[0.02]'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-1.5">
                              <button
                                type="button"
                                onClick={() =>
                                  void onInspectPlayback(
                                    take.take_id,
                                    exp.filename,
                                    exp.infer_file ?? null
                                  )
                                }
                                className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
                              >
                                <Play className="h-3 w-3 shrink-0 fill-current text-cyan-400" />
                                <span className="truncate font-mono text-[11px] text-slate-200 hover:text-cyan-200">
                                  {exp.filename}
                                </span>
                                {exp.is_crop && (
                                  <span className="shrink-0 rounded bg-amber-500/20 px-1 py-0.5 text-[9px] font-bold text-amber-300">
                                    裁剪
                                  </span>
                                )}
                                {!inferReady && (
                                  <span
                                    title={inferBlockedMsg}
                                    className="inline-flex shrink-0 items-center gap-0.5 rounded bg-rose-500/20 px-1 py-0.5 text-[9px] font-bold text-rose-300"
                                  >
                                    <AlertTriangle className="h-2.5 w-2.5" />
                                    不可推理
                                  </span>
                                )}
                                {(exp.has_infer || exp.infer_file) && (
                                  <span className="shrink-0 rounded bg-violet-500/25 px-1 py-0.5 text-[9px] font-bold text-violet-200">
                                    AI
                                  </span>
                                )}
                              </button>
                              <div className="flex shrink-0 items-center gap-0.5">
                                {confirmDeleteKey === `exp::${key}` ? (
                                  <>
                                    <button
                                      type="button"
                                      disabled={deletingKey === `exp::${key}`}
                                      onClick={async () => {
                                        const dKey = `exp::${key}`;
                                        setDeletingKey(dKey);
                                        try {
                                          await onDeleteSessionExport(take.take_id, exp.filename);
                                          setConfirmDeleteKey(null);
                                        } finally {
                                          setDeletingKey(null);
                                        }
                                      }}
                                      className="rounded border border-rose-400/60 bg-rose-500/25 px-1.5 py-0.5 text-[10px] font-bold text-rose-100 hover:bg-rose-500/40 disabled:opacity-45"
                                    >
                                      {deletingKey === `exp::${key}` ? '...' : '确认删除'}
                                    </button>
                                    <button
                                      type="button"
                                      onClick={() => setConfirmDeleteKey(null)}
                                      className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 text-[10px] text-slate-300 hover:bg-white/10"
                                    >
                                      取消
                                    </button>
                                  </>
                                ) : (
                                  <>
                                    <button
                                      type="button"
                                      onClick={() => handleCopy(copyTarget)}
                                      title="复制 .pt 路径"
                                      className="rounded p-1 text-slate-400 hover:bg-white/10 hover:text-slate-100"
                                    >
                                      {copiedPath === copyTarget ? (
                                        <Check className="h-3 w-3 text-emerald-400" />
                                      ) : (
                                        <Copy className="h-3 w-3" />
                                      )}
                                    </button>
                                    <button
                                      type="button"
                                      disabled={!backendOnline}
                                      onClick={() => setConfirmDeleteKey(`exp::${key}`)}
                                      title="删除此 .pt 文件"
                                      className="rounded p-1 text-slate-500 hover:bg-rose-500/15 hover:text-rose-300 disabled:opacity-35"
                                    >
                                      <Trash2 className="h-3 w-3" />
                                    </button>
                                  </>
                                )}
                              </div>
                            </div>

                            <div className="mt-1.5 flex items-center gap-1.5">
                              <button
                                type="button"
                                onClick={() =>
                                  void onInspectPlayback(
                                    take.take_id,
                                    exp.filename,
                                    exp.infer_file ?? null
                                  )
                                }
                                className="flex-1 rounded-md border border-cyan-400/35 bg-cyan-500/10 py-1 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/20"
                              >
                                {isPlaying ? '回放中' : '回放 / 裁剪'}
                              </button>

                              <button
                                type="button"
                                disabled={
                                  Boolean(jobRunning) ||
                                  !inferenceAvailable ||
                                  !inferReady ||
                                  !backendOnline
                                }
                                onClick={() => void onRunInference(take.take_id, exp.filename)}
                                title={
                                  !inferReady
                                    ? inferBlockedMsg
                                    : inferenceAvailable
                                    ? '运行 IMUHOI++ 离线 AI 推理'
                                    : '未检测到 IMUHOI++ 推理权重'
                                }
                                className="inline-flex flex-1 items-center justify-center gap-1 rounded-md border border-violet-400/40 bg-violet-500/15 py-1 text-[11px] font-semibold text-violet-200 hover:bg-violet-500/25 disabled:opacity-40 disabled:cursor-not-allowed"
                              >
                                {jobRunning ? (
                                  <>
                                    <Loader2 className="h-3 w-3 animate-spin" />
                                    {Math.round((job.progress ?? 0) * 100)}%
                                  </>
                                ) : (
                                  <>
                                    <Sparkles className="h-3 w-3" />
                                    {exp.infer_file ? '重跑 AI' : 'AI 推理'}
                                  </>
                                )}
                              </button>
                            </div>

                            {jobRunning && (
                              <div className="mt-1.5">
                                <div className="h-1 w-full overflow-hidden rounded-full bg-slate-900">
                                  <div
                                    className="h-full bg-violet-400 transition-all duration-150"
                                    style={{
                                      width: `${Math.round(
                                        Math.max(0.05, Math.min(1, job.progress ?? 0)) * 100
                                      )}%`,
                                    }}
                                  />
                                </div>
                                <div className="mt-0.5 truncate text-[9px] text-violet-300/80">
                                  {job.message}
                                </div>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
};

const Vec3CmInput: React.FC<{
  label: string;
  value: [number, number, number];
  onChange: (next: [number, number, number]) => void;
}> = ({ label, value, onChange }) => (
  <div>
    <div className="mb-1 text-[10px] text-slate-400">{label}</div>
    <div className="grid grid-cols-3 gap-1">
      {(['X', 'Y', 'Z'] as const).map((ax, i) => (
        <div
          key={ax}
          className="flex items-center gap-1 rounded border border-white/10 bg-slate-900 px-1.5 py-1"
        >
          <span className="font-mono text-[9px] text-slate-500">{ax}</span>
          <input
            type="number"
            step="0.5"
            value={value[i]}
            onChange={(e) => {
              const next: [number, number, number] = [...value] as [number, number, number];
              next[i] = Number(e.target.value) || 0;
              onChange(next);
            }}
            className="w-full bg-transparent text-right font-mono text-[11px] text-slate-200 tabular-nums focus:outline-none"
          />
        </div>
      ))}
    </div>
  </div>
);
