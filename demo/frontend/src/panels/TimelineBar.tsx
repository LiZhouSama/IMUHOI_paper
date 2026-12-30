import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Loader2,
  Pause,
  Play,
  Radio,
  Repeat,
  Scissors,
  Sparkles,
} from 'lucide-react';
import type {
  CropCheckResult,
  InferJobStatus,
  PlaybackBundle,
} from '../types/protocol';

export interface TimelineBarProps {
  bundle: PlaybackBundle;
  takeId: string;
  ptFile: string;
  currentFrame: number;
  playing: boolean;
  speed: number;
  loop: boolean;
  aiOverlayVisible: boolean;
  onTogglePlay: () => void;
  onSeek: (frame: number) => void;
  onStep: (delta: number) => void;
  onChangeSpeed: (speed: number) => void;
  onToggleLoop: () => void;
  onReturnToLive: () => void;
  onToggleAiOverlay: () => void;
  onRunInference: () => Promise<void>;
  inferJob: InferJobStatus | null;
  inferenceAvailable: boolean;
  onCheckCropStart: (startFrame: number) => Promise<CropCheckResult | null>;
  onExportCrop: (startFrame: number, endFrame: number) => Promise<void>;
}

const SPEEDS = [0.25, 0.5, 1, 2] as const;

export const TimelineBar: React.FC<TimelineBarProps> = ({
  bundle,
  takeId,
  ptFile,
  currentFrame,
  playing,
  speed,
  loop,
  aiOverlayVisible,
  onTogglePlay,
  onSeek,
  onStep,
  onChangeSpeed,
  onToggleLoop,
  onReturnToLive,
  onToggleAiOverlay,
  onRunInference,
  inferJob,
  inferenceAvailable,
  onCheckCropStart,
  onExportCrop,
}) => {
  const maxFrame = Math.max(0, bundle.num_frames - 1);
  const [inFrame, setInFrame] = useState(0);
  const [outFrame, setOutFrame] = useState(maxFrame);
  const [cropCheck, setCropCheck] = useState<CropCheckResult | null>(null);
  const [checkingCrop, setCheckingCrop] = useState(false);
  const [exportingCrop, setExportingCrop] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragModeRef = useRef<'none' | 'playhead' | 'in' | 'out'>('none');

  useEffect(() => {
    setInFrame(0);
    setOutFrame(Math.max(0, bundle.num_frames - 1));
    setCropCheck(null);
  }, [takeId, ptFile, bundle.num_frames]);

  useEffect(() => {
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      setCheckingCrop(true);
      try {
        const res = await onCheckCropStart(inFrame);
        if (!cancelled) setCropCheck(res);
      } catch {
        if (!cancelled) setCropCheck(null);
      } finally {
        if (!cancelled) setCheckingCrop(false);
      }
    }, 180);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [inFrame, onCheckCropStart]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT')
      ) {
        return;
      }
      if (e.code === 'Space') {
        e.preventDefault();
        onTogglePlay();
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        onStep(-1);
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        onStep(1);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onTogglePlay, onStep]);

  // Draw Waveform & [ ] Trim Scrubber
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

    const T = Math.max(1, bundle.num_frames);
    const frameToX = (f: number) => (maxFrame > 0 ? (f / maxFrame) * w : 0);

    ctx.fillStyle = 'rgba(9, 12, 17, 0.72)';
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h * 0.5);
    ctx.lineTo(w, h * 0.5);
    ctx.stroke();

    const handSpeed = bundle.waveforms?.hand_speed ?? [];
    if (handSpeed.length > 1) {
      let maxSpd = 0.8;
      for (const v of handSpeed) if (v > maxSpd) maxSpd = v;

      ctx.beginPath();
      handSpeed.forEach((v, i) => {
        const x = (i / Math.max(1, handSpeed.length - 1)) * w;
        const y = h - 4 - (v / maxSpd) * (h - 14);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = '#22D3EE';
      ctx.lineWidth = 1.6;
      ctx.stroke();

      ctx.lineTo(w, h);
      ctx.lineTo(0, h);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, 0, 0, h);
      grad.addColorStop(0, 'rgba(34, 211, 238, 0.24)');
      grad.addColorStop(1, 'rgba(34, 211, 238, 0.02)');
      ctx.fillStyle = grad;
      ctx.fill();
    }

    const objAcc = bundle.waveforms?.obj_acc ?? [];
    if (objAcc.length > 1) {
      let maxAcc = 5.0;
      for (const v of objAcc) if (v > maxAcc) maxAcc = v;

      ctx.beginPath();
      objAcc.forEach((v, i) => {
        const x = (i / Math.max(1, objAcc.length - 1)) * w;
        const y = h - 4 - (v / maxAcc) * (h - 14);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.9)';
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }

    const drops = bundle.waveforms?.drop_frames ?? [];
    if (drops.length > 0) {
      ctx.strokeStyle = 'rgba(244, 63, 94, 0.85)';
      ctx.lineWidth = 1.5;
      for (const df of drops) {
        const x = frameToX(Math.max(0, Math.min(T - 1, df)));
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
    }

    const inX = frameToX(inFrame);
    const outX = frameToX(outFrame);
    ctx.fillStyle = 'rgba(4, 7, 12, 0.65)';
    ctx.fillRect(0, 0, inX, h);
    ctx.fillRect(outX, 0, Math.max(0, w - outX), h);

    ctx.strokeStyle = 'rgba(34, 211, 238, 0.35)';
    ctx.lineWidth = 1;
    ctx.strokeRect(inX, 0.5, Math.max(1, outX - inX), h - 1);

    // In [ handle
    ctx.fillStyle = '#10B981';
    ctx.fillRect(inX - 2, 0, 4, h);
    ctx.fillRect(inX - 2, 0, 10, 4);
    ctx.fillRect(inX - 2, h - 4, 10, 4);

    // Out ] handle
    ctx.fillStyle = '#F59E0B';
    ctx.fillRect(outX - 2, 0, 4, h);
    ctx.fillRect(outX - 8, 0, 10, 4);
    ctx.fillRect(outX - 8, h - 4, 10, 4);

    // Playhead
    const curX = frameToX(currentFrame);
    ctx.strokeStyle = '#F8FAFC';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(curX, 0);
    ctx.lineTo(curX, h);
    ctx.stroke();

    ctx.fillStyle = '#22D3EE';
    ctx.beginPath();
    ctx.moveTo(curX - 5, 0);
    ctx.lineTo(curX + 5, 0);
    ctx.lineTo(curX, 7);
    ctx.closePath();
    ctx.fill();
  }, [bundle, currentFrame, inFrame, outFrame, maxFrame]);

  const pointerToFrame = useCallback(
    (clientX: number): number => {
      const canvas = canvasRef.current;
      if (!canvas || maxFrame <= 0) return 0;
      const rect = canvas.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
      return Math.round(ratio * maxFrame);
    },
    [maxFrame]
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.setPointerCapture(e.pointerId);

    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const w = Math.max(1, rect.width);
    const inX = maxFrame > 0 ? (inFrame / maxFrame) * w : 0;
    const outX = maxFrame > 0 ? (outFrame / maxFrame) * w : w;

    if (Math.abs(px - inX) <= 10) {
      dragModeRef.current = 'in';
    } else if (Math.abs(px - outX) <= 10) {
      dragModeRef.current = 'out';
    } else {
      dragModeRef.current = 'playhead';
      onSeek(pointerToFrame(e.clientX));
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (dragModeRef.current === 'none') return;
    const f = pointerToFrame(e.clientX);
    if (dragModeRef.current === 'in') {
      const clamped = Math.min(f, Math.max(0, outFrame - 5));
      setInFrame(clamped);
      onSeek(clamped);
    } else if (dragModeRef.current === 'out') {
      const clamped = Math.max(f, Math.min(maxFrame, inFrame + 5));
      setOutFrame(clamped);
      onSeek(clamped);
    } else {
      onSeek(f);
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    dragModeRef.current = 'none';
    const canvas = canvasRef.current;
    if (canvas && canvas.hasPointerCapture(e.pointerId)) {
      canvas.releasePointerCapture(e.pointerId);
    }
  };

  const hasPred = Boolean(bundle.pred_human || bundle.pred_obj_trans);
  const bundleInferReady =
    bundle.inference_ready !== false && bundle.meta?.inference_ready !== false;
  const inferBlockedReason =
    bundle.inference_warning ||
    (typeof bundle.meta?.inference_warning === 'string'
      ? bundle.meta.inference_warning
      : null) ||
    '该导出文件标记为不可推理（缺少确认锚点或裁剪起点非静止）';
  const inferRunning =
    inferJob &&
    (inferJob.status === 'queued' ||
      inferJob.status === 'loading' ||
      inferJob.status === 'running');

  return (
    <div className="glass-panel relative z-20 shrink-0 border-x-0 border-b-0 px-3.5 py-2">
      {/* Ultra-Clean Single Control Row */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onReturnToLive}
            className="inline-flex items-center gap-1 rounded-lg border border-cyan-400/40 bg-cyan-500/15 px-2.5 py-1 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/25"
          >
            <Radio className="h-3.5 w-3.5" />
            返回实时
          </button>

          <div className="flex items-center gap-0.5 rounded-lg border border-white/10 bg-slate-950/75 p-0.5">
            <button
              type="button"
              onClick={() => onStep(-1)}
              title="上一帧 (←)"
              className="rounded p-1 text-slate-400 hover:bg-white/10 hover:text-slate-100"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={onTogglePlay}
              title="播放 / 暂停 (空格)"
              className="rounded-md bg-cyan-400/20 p-1 text-cyan-200 hover:bg-cyan-400/30"
            >
              {playing ? (
                <Pause className="h-3.5 w-3.5 fill-current" />
              ) : (
                <Play className="h-3.5 w-3.5 fill-current" />
              )}
            </button>
            <button
              type="button"
              onClick={() => onStep(1)}
              title="下一帧 (→)"
              className="rounded p-1 text-slate-400 hover:bg-white/10 hover:text-slate-100"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="flex items-center gap-0.5 rounded-lg border border-white/10 bg-slate-950/75 p-0.5 font-mono text-[10px]">
            {SPEEDS.map((sp) => (
              <button
                key={sp}
                type="button"
                onClick={() => onChangeSpeed(sp)}
                className={`rounded px-1.5 py-0.5 transition ${
                  speed === sp
                    ? 'bg-white/15 text-cyan-200 font-bold'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {sp}x
              </button>
            ))}
            <button
              type="button"
              onClick={onToggleLoop}
              title="循环播放"
              className={`rounded p-1 transition ${
                loop ? 'bg-cyan-500/20 text-cyan-300' : 'text-slate-500 hover:text-slate-300'
              }`}
            >
              <Repeat className="h-3 w-3" />
            </button>
          </div>

          <span className="font-mono text-xs tabular-nums text-slate-200">
            <span className="text-cyan-300 font-semibold">{currentFrame}</span>
            <span className="text-slate-500"> / {maxFrame}</span>
          </span>
        </div>

        {/* Center: Crop Start Safety Badge */}
        <div className="flex items-center gap-2">
          <span className="font-mono text-[11px] text-slate-400 tabular-nums">
            <span className="text-emerald-400">[{inFrame}</span>..
            <span className="text-amber-400">{outFrame}]</span>
          </span>

          {checkingCrop ? (
            <span className="inline-flex items-center gap-1 rounded-full border border-white/10 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-400">
              <Loader2 className="h-3 w-3 animate-spin" />
              检测起点...
            </span>
          ) : cropCheck ? (
            <span
              title={
                cropCheck.warning ||
                `手速 ${cropCheck.hand_speed_mps.toFixed(2)} m/s · 物体加速度 ${cropCheck.obj_acc_mps2.toFixed(2)} m/s²`
              }
              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                cropCheck.is_stationary
                  ? 'border-emerald-500/45 bg-emerald-500/15 text-emerald-200'
                  : 'border-amber-500/50 bg-amber-500/15 text-amber-200'
              }`}
            >
              {cropCheck.is_stationary ? (
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
              ) : (
                <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
              )}
              <span>{cropCheck.is_stationary ? '起点静止 ✓' : '起点运动中 ⚠'}</span>
            </span>
          ) : null}
        </div>

        {/* Right: Export Crop + AI Overlay */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={exportingCrop}
            onClick={async () => {
              setExportingCrop(true);
              try {
                await onExportCrop(inFrame, outFrame);
              } finally {
                setExportingCrop(false);
              }
            }}
            className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/45 bg-emerald-500/15 px-2.5 py-1 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-45"
          >
            {exportingCrop ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Scissors className="h-3.5 w-3.5" />
            )}
            导出裁剪 .pt
          </button>

          {hasPred ? (
            <button
              type="button"
              onClick={onToggleAiOverlay}
              className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-semibold transition ${
                aiOverlayVisible
                  ? 'border-violet-400/60 bg-violet-500/25 text-violet-100'
                  : 'border-white/15 bg-white/5 text-slate-300 hover:bg-white/10'
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              AI 叠加 {aiOverlayVisible ? '开' : '关'}
            </button>
          ) : (
            <button
              type="button"
              disabled={Boolean(inferRunning) || !inferenceAvailable || !bundleInferReady}
              title={
                !bundleInferReady
                  ? inferBlockedReason
                  : !inferenceAvailable
                  ? '未检测到 IMUHOI++ 推理权重'
                  : '运行 IMUHOI++ AI 推理叠加'
              }
              onClick={() => void onRunInference()}
              className="inline-flex items-center gap-1 rounded-lg border border-violet-400/45 bg-violet-500/15 px-2.5 py-1 text-xs font-semibold text-violet-200 transition hover:bg-violet-500/25 disabled:opacity-40 disabled:cursor-not-allowed"
            >
              {inferRunning ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  AI {Math.round((inferJob?.progress ?? 0) * 100)}%
                </>
              ) : !bundleInferReady ? (
                <>
                  <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                  不可推理
                </>
              ) : (
                <>
                  <Sparkles className="h-3.5 w-3.5" />
                  AI 叠加
                </>
              )}
            </button>
          )}
        </div>
      </div>

      {/* Waveform Scrubber + Trim Handles */}
      <div className="mt-2">
        <canvas
          ref={canvasRef}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          className="h-[52px] w-full cursor-ew-resize rounded-xl border border-white/10 block touch-none"
        />
        <div className="mt-1 flex items-center justify-between text-[10px] text-slate-500">
          <div className="flex items-center gap-3">
            <span className="inline-flex items-center gap-1">
              <span className="h-1.5 w-3 rounded-full bg-cyan-400" />
              手部速度
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-1.5 w-3 rounded-full bg-amber-400" />
              物体加速度
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2.5 w-0.5 bg-rose-500" />
              丢帧 ({bundle.waveforms?.drop_frames?.length ?? 0})
            </span>
          </div>
          <span>
            拖拽 <span className="text-emerald-400 font-mono">[</span> /{' '}
            <span className="text-amber-400 font-mono">]</span> 裁剪起止 · 空格播放 · ←/→ 逐帧
          </span>
        </div>
      </div>
    </div>
  );
};
