import React, { useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronRight, PlayCircle } from 'lucide-react';

export interface GyroGestureDemoProps {
  worldCalibrated: boolean;
}

// 5 phases spanning the exact 4.0s loop:
// 0: 0.0-1.0s Pitch (上下翻腕)
// 1: 1.0-1.5s Pause 1 (短停)
// 2: 1.5-2.5s Roll (左右拧腕)
// 3: 2.5-3.0s Pause 2 (短停)
// 4: 3.0-4.0s Figure-8 multi-axis (斜向画 8 字)
type GesturePhase = 0 | 1 | 2 | 3 | 4;

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

function rotatePoint(p: Vec3, pitchRad: number, rollRad: number, yawRad: number): Vec3 {
  // Roll around Z
  const cz = Math.cos(rollRad);
  const sz = Math.sin(rollRad);
  const x1 = p.x * cz - p.y * sz;
  const y1 = p.x * sz + p.y * cz;
  const z1 = p.z;

  // Pitch around X
  const cx = Math.cos(pitchRad);
  const sx = Math.sin(pitchRad);
  const x2 = x1;
  const y2 = y1 * cx - z1 * sx;
  const z2 = y1 * sx + z1 * cx;

  // Yaw around Y
  const cy = Math.cos(yawRad);
  const sy = Math.sin(yawRad);
  return {
    x: x2 * cy + z2 * sy,
    y: y2,
    z: -x2 * sy + z2 * cy,
  };
}

function getGesturePose(tMod: number): {
  phase: GesturePhase;
  pitch: number;
  roll: number;
  yaw: number;
} {
  const deg = Math.PI / 180;
  if (tMod < 1.0) {
    // 0.0-1.0s: smooth +-70 deg pitch oscillation
    const u = tMod;
    const env = Math.sin(Math.PI * u);
    const wave = Math.sin(2 * Math.PI * 1.5 * u);
    return { phase: 0, pitch: 70 * deg * wave * Math.min(1, env * 2.2), roll: 0, yaw: 0 };
  }
  if (tMod < 1.5) {
    return { phase: 1, pitch: 0, roll: 0, yaw: 0 };
  }
  if (tMod < 2.5) {
    // 1.5-2.5s: smooth +-75 deg roll oscillation
    const u = tMod - 1.5;
    const env = Math.sin(Math.PI * u);
    const wave = Math.sin(2 * Math.PI * 1.5 * u);
    return { phase: 2, pitch: 0, roll: 75 * deg * wave * Math.min(1, env * 2.2), yaw: 0 };
  }
  if (tMod < 3.0) {
    return { phase: 3, pitch: 0, roll: 0, yaw: 0 };
  }
  // 3.0-4.0s: smooth combined pitch + roll + yaw figure-8
  const u = tMod - 3.0;
  const env = Math.sin(Math.PI * u);
  return {
    phase: 4,
    pitch: 46 * deg * Math.sin(2 * Math.PI * u) * Math.min(1, env * 2.4),
    roll: 56 * deg * Math.sin(4 * Math.PI * u) * Math.min(1, env * 2.4),
    yaw: 44 * deg * Math.sin(2 * Math.PI * u + 0.65) * Math.min(1, env * 2.4),
  };
}

export const GyroGestureDemo: React.FC<GyroGestureDemoProps> = ({ worldCalibrated }) => {
  const [open, setOpen] = useState<boolean>(() => !worldCalibrated);
  const [phase, setPhase] = useState<GesturePhase>(0);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const progressBarRef = useRef<HTMLDivElement | null>(null);
  const prevCalRef = useRef<boolean>(worldCalibrated);

  // Auto-collapse once world calibration transitions from false -> true
  useEffect(() => {
    if (!prevCalRef.current && worldCalibrated) {
      setOpen(false);
    }
    prevCalRef.current = worldCalibrated;
  }, [worldCalibrated]);

  useEffect(() => {
    if (!open) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = 116;
    const H = 106;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);

    // Slight static studio camera tilt so all 3 axes are legible in rest pose
    const camYaw = -0.42;
    const camPitch = 0.28;
    const cx = W * 0.54;
    const cy = H * 0.54;
    const focal = 175;
    const camDist = 3.4;

    const project = (v: Vec3): { sx: number; sy: number; z: number } => {
      const c = rotatePoint(v, camPitch, 0, camYaw);
      const scale = focal / (camDist - c.z);
      return {
        sx: cx + c.x * scale,
        sy: cy - c.y * scale,
        z: c.z,
      };
    };

    let rafId = 0;
    const startMs = performance.now();
    let lastPhase: GesturePhase = 0;

    // 3D box corners for the gripped object + mounted amber TB100 module
    const objVerts: Vec3[] = [
      { x: -0.22, y: -0.16, z: -0.52 },
      { x: 0.22, y: -0.16, z: -0.52 },
      { x: 0.22, y: 0.16, z: -0.52 },
      { x: -0.22, y: 0.16, z: -0.52 },
      { x: -0.22, y: -0.16, z: 0.56 },
      { x: 0.22, y: -0.16, z: 0.56 },
      { x: 0.22, y: 0.16, z: 0.56 },
      { x: -0.22, y: 0.16, z: 0.56 },
    ];
    const objFaces: ReadonlyArray<{ idx: [number, number, number, number]; shade: string }> = [
      { idx: [4, 5, 6, 7], shade: 'rgba(51, 65, 85, 0.92)' },   // front
      { idx: [0, 3, 2, 1], shade: 'rgba(30, 41, 59, 0.9)' },    // back
      { idx: [3, 7, 6, 2], shade: 'rgba(71, 85, 105, 0.92)' },  // top
      { idx: [0, 1, 5, 4], shade: 'rgba(15, 23, 42, 0.9)' },    // bottom
      { idx: [1, 2, 6, 5], shade: 'rgba(51, 65, 85, 0.85)' },   // right
      { idx: [0, 4, 7, 3], shade: 'rgba(30, 41, 59, 0.85)' },   // left
    ];

    // Mounted amber TB100 sensor cap on top face of the gripped object
    const tbVerts: Vec3[] = [
      { x: -0.13, y: 0.16, z: -0.16 },
      { x: 0.13, y: 0.16, z: -0.16 },
      { x: 0.13, y: 0.24, z: -0.16 },
      { x: -0.13, y: 0.24, z: -0.16 },
      { x: -0.13, y: 0.16, z: 0.18 },
      { x: 0.13, y: 0.16, z: 0.18 },
      { x: 0.13, y: 0.24, z: 0.18 },
      { x: -0.13, y: 0.24, z: 0.18 },
    ];

    const drawArrowhead = (
      x0: number,
      y0: number,
      x1: number,
      y1: number,
      color: string,
      size = 5
    ) => {
      const ang = Math.atan2(y1 - y0, x1 - x0);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - size * Math.cos(ang - 0.5), y1 - size * Math.sin(ang - 0.5));
      ctx.lineTo(x1 - size * Math.cos(ang + 0.5), y1 - size * Math.sin(ang + 0.5));
      ctx.closePath();
      ctx.fill();
    };

    const drawFrame = (nowMs: number) => {
      rafId = requestAnimationFrame(drawFrame);

      const elapsedS = (nowMs - startMs) * 0.001;
      const tMod = elapsedS % 4.0;
      const pose = getGesturePose(tMod);

      if (pose.phase !== lastPhase) {
        lastPhase = pose.phase;
        setPhase(pose.phase);
      }
      if (progressBarRef.current) {
        progressBarRef.current.style.width = `${(tMod / 4.0) * 100}%`;
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);

      // Subtle radial studio backdrop
      const bgGrad = ctx.createRadialGradient(cx, cy, 4, cx, cy, 62);
      bgGrad.addColorStop(0, 'rgba(34, 211, 238, 0.11)');
      bgGrad.addColorStop(1, 'rgba(9, 12, 17, 0)');
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, W, H);

      // Phase-specific dashed motion arc guide behind/around object
      ctx.save();
      if (pose.phase === 0) {
        // Cyan vertical pitch arc
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.65)';
        ctx.lineWidth = 1.6;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.arc(cx, cy, 39, -1.15, 0.95);
        ctx.stroke();
        ctx.setLineDash([]);
        const ax1 = cx + 39 * Math.cos(-1.15);
        const ay1 = cy + 39 * Math.sin(-1.15);
        drawArrowhead(ax1 + 4, ay1 + 2, ax1, ay1, '#22D3EE', 5);
        const ax2 = cx + 39 * Math.cos(0.95);
        const ay2 = cy + 39 * Math.sin(0.95);
        drawArrowhead(ax2 + 3, ay2 - 3, ax2, ay2, '#22D3EE', 5);
      } else if (pose.phase === 2) {
        // Emerald roll arc around wrist
        ctx.strokeStyle = 'rgba(16, 185, 129, 0.7)';
        ctx.lineWidth = 1.6;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.ellipse(cx, cy - 2, 41, 26, 0, -2.5, -0.65);
        ctx.stroke();
        ctx.setLineDash([]);
        const rx1 = cx + 41 * Math.cos(-2.5);
        const ry1 = cy - 2 + 26 * Math.sin(-2.5);
        drawArrowhead(rx1 + 4, ry1 - 2, rx1, ry1, '#10B981', 5);
        const rx2 = cx + 41 * Math.cos(-0.65);
        const ry2 = cy - 2 + 26 * Math.sin(-0.65);
        drawArrowhead(rx2 - 4, ry2 - 2, rx2, ry2, '#10B981', 5);
      } else if (pose.phase === 4) {
        // Violet tilted figure-8 path
        ctx.strokeStyle = 'rgba(167, 139, 250, 0.68)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 2.5]);
        ctx.beginPath();
        for (let i = 0; i <= 48; i++) {
          const a = (i / 48) * Math.PI * 2;
          const fx = cx + 38 * Math.sin(a);
          const fy = cy - 4 + 19 * Math.sin(2 * a) - 10 * Math.sin(a);
          if (i === 0) ctx.moveTo(fx, fy);
          else ctx.lineTo(fx, fy);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.restore();

      // Stylized static forearm entering from bottom-left to wrist pivot
      const wristPivot = project({ x: 0, y: 0, z: -0.45 });
      ctx.save();
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.34)';
      ctx.lineWidth = 13;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(10, H - 8);
      ctx.lineTo(wristPivot.sx, wristPivot.sy);
      ctx.stroke();
      ctx.strokeStyle = 'rgba(203, 213, 225, 0.25)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(wristPivot.sx, wristPivot.sy, 6.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      // Transform & project gripped object + TB100 module
      const projObj = objVerts.map((v) =>
        project(rotatePoint(v, pose.pitch, pose.roll, pose.yaw))
      );
      const projTb = tbVerts.map((v) =>
        project(rotatePoint(v, pose.pitch, pose.roll, pose.yaw))
      );

      // Painter-sort faces of object + TB100
      const drawPolys: Array<{
        pts: Array<{ sx: number; sy: number }>;
        z: number;
        fill: string;
        stroke: string;
      }> = [];

      for (const f of objFaces) {
        const pts = f.idx.map((idx) => projObj[idx]);
        const avgZ = (pts[0].z + pts[1].z + pts[2].z + pts[3].z) * 0.25;
        drawPolys.push({
          pts,
          z: avgZ,
          fill: f.shade,
          stroke: 'rgba(148, 163, 184, 0.35)',
        });
      }

      for (const f of objFaces) {
        const pts = f.idx.map((idx) => projTb[idx]);
        const avgZ = (pts[0].z + pts[1].z + pts[2].z + pts[3].z) * 0.25 + 0.02;
        drawPolys.push({
          pts,
          z: avgZ,
          fill: 'rgba(245, 158, 11, 0.92)',
          stroke: 'rgba(254, 243, 199, 0.65)',
        });
      }

      drawPolys.sort((a, b) => a.z - b.z);
      for (const poly of drawPolys) {
        ctx.beginPath();
        ctx.moveTo(poly.pts[0].sx, poly.pts[0].sy);
        for (let k = 1; k < poly.pts.length; k++) {
          ctx.lineTo(poly.pts[k].sx, poly.pts[k].sy);
        }
        ctx.closePath();
        ctx.fillStyle = poly.fill;
        ctx.fill();
        ctx.strokeStyle = poly.stroke;
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }

      // Stylized hand fingers wrap band over center of gripped object
      const handCenter = project(rotatePoint({ x: 0, y: -0.02, z: -0.22 }, pose.pitch, pose.roll, pose.yaw));
      ctx.fillStyle = 'rgba(203, 213, 225, 0.42)';
      ctx.beginPath();
      ctx.arc(handCenter.sx, handCenter.sy, 8.5, 0, Math.PI * 2);
      ctx.fill();

      // Rotating 3D RGB Axes (X=rose, Y=emerald, Z=sky)
      const origin = project({ x: 0, y: 0, z: 0 });
      const axes: Array<{ vec: Vec3; color: string; label: string }> = [
        { vec: { x: 0.78, y: 0, z: 0 }, color: '#F43F5E', label: 'X' },
        { vec: { x: 0, y: 0.78, z: 0 }, color: '#10B981', label: 'Y' },
        { vec: { x: 0, y: 0, z: 0.78 }, color: '#38BDF8', label: 'Z' },
      ];
      const projAxes = axes
        .map((a) => ({
          ...a,
          tip: project(rotatePoint(a.vec, pose.pitch, pose.roll, pose.yaw)),
        }))
        .sort((a, b) => a.tip.z - b.tip.z);

      for (const a of projAxes) {
        ctx.strokeStyle = a.color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(origin.sx, origin.sy);
        ctx.lineTo(a.tip.sx, a.tip.sy);
        ctx.stroke();
        drawArrowhead(origin.sx, origin.sy, a.tip.sx, a.tip.sy, a.color, 5.5);

        ctx.fillStyle = a.color;
        ctx.font = 'bold 9px "JetBrains Mono", monospace';
        ctx.fillText(
          a.label,
          a.tip.sx + (a.tip.sx >= origin.sx ? 3 : -8),
          a.tip.sy + (a.tip.sy >= origin.sy ? 8 : -3)
        );
      }

      // Pulsing amber "停" badge ring during 0.5s pause phases (1 & 3)
      if (pose.phase === 1 || pose.phase === 3) {
        const pulse = 0.5 + 0.5 * Math.sin(elapsedS * 14);
        const bx = W - 18;
        const by = 18;
        ctx.beginPath();
        ctx.arc(bx, by, 12 + pulse * 3, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(245, 158, 11, ${0.45 + pulse * 0.4})`;
        ctx.lineWidth = 1.6;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(bx, by, 10.5, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(245, 158, 11, 0.92)';
        ctx.fill();

        ctx.fillStyle = '#090C11';
        ctx.font = 'bold 10px Inter, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('停', bx, by + 0.5);
        ctx.textAlign = 'left';
        ctx.textBaseline = 'alphabetic';
      }
    };

    rafId = requestAnimationFrame(drawFrame);
    return () => {
      cancelAnimationFrame(rafId);
    };
  }, [open]);

  return (
    <div className="mt-2 overflow-hidden rounded-xl border border-white/[0.08] bg-slate-950/75">
      {/* Compact Header Toggle */}
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-2.5 py-1.5 text-[11px] transition hover:bg-white/[0.03]"
      >
        <span className="inline-flex items-center gap-1.5 font-semibold text-cyan-200">
          <PlayCircle className="h-3.5 w-3.5 text-cyan-400" />
          <span>动作示范（4 秒循环）</span>
        </span>
        <span className="inline-flex items-center gap-0.5 text-[10px] text-slate-400">
          <span>{open ? '收起' : '展开'}</span>
          {open ? (
            <ChevronDown className="h-3 w-3" />
          ) : (
            <ChevronRight className="h-3 w-3" />
          )}
        </span>
      </button>

      {open && (
        <div className="border-t border-white/[0.06] px-2.5 pb-2 pt-2">
          <div className="flex items-center gap-2.5">
            {/* Left: 116x106 3D-Projected 60 FPS Wrist Rotation Canvas */}
            <canvas
              ref={canvasRef}
              style={{ width: 116, height: 106 }}
              className="shrink-0 rounded-lg border border-white/[0.06] bg-[#090C11]/90 block"
            />

            {/* Right: Synced 3-Step Phase List + 4s Timeline Bar */}
            <div className="flex min-w-0 flex-1 flex-col justify-between self-stretch py-0.5">
              <div className="space-y-1 text-[11px]">
                <PhaseRow
                  time="0–1s"
                  label="上下翻腕"
                  sub="俯仰"
                  active={phase === 0}
                  pauseActive={phase === 1}
                  accent="cyan"
                  hasPause
                />
                <PhaseRow
                  time="1.5–2.5s"
                  label="左右拧腕"
                  sub="滚转"
                  active={phase === 2}
                  pauseActive={phase === 3}
                  accent="emerald"
                  hasPause
                />
                <PhaseRow
                  time="3–4s"
                  label="斜向画 8 字"
                  sub="多轴"
                  active={phase === 4}
                  pauseActive={false}
                  accent="violet"
                  hasPause={false}
                />
              </div>

              {/* 4s Progress Bar with Tick Marks at 1s / 1.5s / 2.5s / 3s */}
              <div className="mt-2">
                <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    ref={progressBarRef}
                    className={`h-full rounded-full ${
                      phase === 1 || phase === 3
                        ? 'bg-amber-400'
                        : phase === 2
                        ? 'bg-emerald-400'
                        : phase === 4
                        ? 'bg-violet-400'
                        : 'bg-cyan-400'
                    }`}
                    style={{ width: '0%' }}
                  />
                  {[25, 37.5, 62.5, 75].map((pct) => (
                    <span
                      key={pct}
                      style={{ left: `${pct}%` }}
                      className="pointer-events-none absolute top-0 h-full w-px bg-[#090C11]/90"
                    />
                  ))}
                </div>
                <div className="mt-1 text-[10px] text-amber-300/90 leading-tight">
                  要点：握紧别打滑，不要只水平转圈
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

const PhaseRow: React.FC<{
  time: string;
  label: string;
  sub: string;
  active: boolean;
  pauseActive: boolean;
  accent: 'cyan' | 'emerald' | 'violet';
  hasPause: boolean;
}> = ({ time, label, sub, active, pauseActive, accent, hasPause }) => {
  const activeCls =
    accent === 'cyan'
      ? 'border-cyan-400/45 bg-cyan-500/15 text-cyan-100'
      : accent === 'emerald'
      ? 'border-emerald-400/45 bg-emerald-500/15 text-emerald-100'
      : 'border-violet-400/45 bg-violet-500/15 text-violet-100';

  return (
    <div
      className={`flex items-center justify-between gap-1 rounded-md border px-1.5 py-0.5 transition ${
        active
          ? activeCls
          : pauseActive
          ? 'border-amber-400/40 bg-amber-500/10 text-slate-200'
          : 'border-transparent bg-white/[0.02] text-slate-400'
      }`}
    >
      <div className="flex min-w-0 items-center gap-1">
        <span className="font-mono text-[9px] opacity-75 tabular-nums shrink-0">{time}</span>
        <span className="truncate font-semibold">{label}</span>
        <span className="text-[9px] opacity-65 shrink-0">({sub})</span>
      </div>
      {hasPause && (
        <span
          className={`shrink-0 rounded px-1 py-px text-[9px] font-bold transition ${
            pauseActive
              ? 'bg-amber-400 text-slate-950'
              : 'bg-white/5 text-slate-500'
          }`}
        >
          短停
        </span>
      )}
    </div>
  );
};
