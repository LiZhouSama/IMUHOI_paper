import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Loader2,
  RotateCcw,
  Save,
  Trash2,
} from 'lucide-react';
import type {
  CalJobStatus,
  CalibrationState,
  LiveObjectState,
  ObjectProfile,
} from '../types/protocol';
import { IMU6_SLOT_LABELS } from '../types/protocol';
import { PrepDelayPills } from '../components/PrepDelayPills';
import { GyroGestureDemo } from '../components/GyroGestureDemo';

export interface CalibratePanelProps {
  backendOnline: boolean;
  prepActive: boolean;
  calibration: CalibrationState;
  calJob: CalJobStatus;
  liveObject: LiveObjectState;
  profiles: ObjectProfile[];
  onLoadProfile: (profile: ObjectProfile) => Promise<void>;
  onSaveProfile: (name: string) => Promise<void>;
  onDeleteProfile: (profileId: string) => Promise<void>;
  onCalibrateHuman: (durationS: number, mode: string, prepS: number) => Promise<boolean>;
  onCalibrateWorldGyro: (
    durationS: number,
    hand: 'auto' | 'right' | 'left',
    prepS: number
  ) => Promise<boolean>;
  onCalibrateWorldStatic: (desiredFacing: string, prepS: number) => Promise<boolean>;
  onCalibrateObjectLevel: (durationS: number, prepS: number) => Promise<boolean>;
  onCalibrateObject2Pose: (
    params: {
      step: 'pose1' | 'pose2' | 'solve';
      duration_s?: number;
      axis1?: string;
      axis2?: string;
    },
    prepS: number
  ) => Promise<boolean>;
  onUpdateExtrinsic: (params: {
    euler_deg?: [number, number, number];
    lever_arm_sensor_m?: [number, number, number];
  }) => Promise<void>;
  onResetCalibration: () => Promise<void>;
  onGoToVerify: () => void;
}

type AccordionStep = '2.1' | '2.2';

const AXES_OPTIONS = ['+Y', '-Y', '+Z', '-Z', '+X', '-X'] as const;

function numVal(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

export const CalibratePanel: React.FC<CalibratePanelProps> = ({
  backendOnline,
  prepActive,
  calibration,
  calJob,
  liveObject,
  profiles,
  onLoadProfile,
  onSaveProfile,
  onDeleteProfile,
  onCalibrateHuman,
  onCalibrateWorldGyro,
  onCalibrateWorldStatic,
  onCalibrateObjectLevel,
  onCalibrateObject2Pose,
  onUpdateExtrinsic,
  onResetCalibration,
  onGoToVerify,
}) => {
  const [busyKey, setBusyKey] = useState<string | null>(null);

  // Accordion: only ONE step expanded at a time (2.1 Human -> 2.2 Object Axis Alignment)
  const [expandedStep, setExpandedStep] = useState<AccordionStep>(() =>
    calibration.human_calibrated ? '2.2' : '2.1'
  );

  // 2.1 Human T-Pose (default 5s solo prep)
  const [humanDuration, setHumanDuration] = useState(2.0);
  const [humanMode, setHumanMode] = useState('auto');
  const [humanPrepS, setHumanPrepS] = useState(5);
  const [showHumanAdv, setShowHumanAdv] = useState(false);

  // 2.2 Object Alignment + Collapsed Advanced Tools (default 3s solo prep)
  const [gyroDuration, setGyroDuration] = useState(4.0);
  const [gyroHand, setGyroHand] = useState<'auto' | 'right' | 'left'>('auto');
  const [alignPrepS, setAlignPrepS] = useState(3);
  const [showAlignAdv, setShowAlignAdv] = useState(false);
  const [axis1, setAxis1] = useState<string>('+Y');
  const [axis2, setAxis2] = useState<string>('-Z');
  const [pose1Done, setPose1Done] = useState(false);
  const [pose2Done, setPose2Done] = useState(false);
  const [eulerDeg, setEulerDeg] = useState<[number, number, number]>([0, 0, 0]);
  const [leverCm, setLeverCm] = useState<[number, number, number]>([0, 0, 0]);
  const [profileName, setProfileName] = useState('');
  const extrinsicTimerRef = useRef<number | null>(null);
  const extrinsicGenRef = useRef(0);

  const cancelPendingExtrinsic = () => {
    extrinsicGenRef.current += 1;
    if (extrinsicTimerRef.current !== null) {
      window.clearTimeout(extrinsicTimerRef.current);
      extrinsicTimerRef.current = null;
    }
  };

  useEffect(() => {
    return () => {
      cancelPendingExtrinsic();
    };
  }, []);

  useEffect(() => {
    cancelPendingExtrinsic();
    if (Array.isArray(calibration.euler_deg) && calibration.euler_deg.length === 3) {
      setEulerDeg([
        Number(calibration.euler_deg[0]) || 0,
        Number(calibration.euler_deg[1]) || 0,
        Number(calibration.euler_deg[2]) || 0,
      ]);
    } else {
      setEulerDeg([0, 0, 0]);
    }
    if (
      Array.isArray(calibration.lever_arm_sensor_m) &&
      calibration.lever_arm_sensor_m.length === 3
    ) {
      setLeverCm([
        Math.round((Number(calibration.lever_arm_sensor_m[0]) || 0) * 1000) / 10,
        Math.round((Number(calibration.lever_arm_sensor_m[1]) || 0) * 1000) / 10,
        Math.round((Number(calibration.lever_arm_sensor_m[2]) || 0) * 1000) / 10,
      ]);
    } else {
      setLeverCm([0, 0, 0]);
    }
  }, [calibration.euler_deg, calibration.lever_arm_sensor_m]);

  const runAction = async (key: string, fn: () => Promise<unknown>) => {
    setBusyKey(key);
    try {
      await fn();
    } finally {
      setBusyKey(null);
    }
  };

  const scheduleExtrinsicPush = (
    nextEuler: [number, number, number],
    nextLeverCm: [number, number, number]
  ) => {
    cancelPendingExtrinsic();
    const gen = extrinsicGenRef.current;
    extrinsicTimerRef.current = window.setTimeout(() => {
      extrinsicTimerRef.current = null;
      if (gen !== extrinsicGenRef.current) return;
      void onUpdateExtrinsic({
        euler_deg: nextEuler,
        lever_arm_sensor_m: [
          nextLeverCm[0] / 100,
          nextLeverCm[1] / 100,
          nextLeverCm[2] / 100,
        ],
      });
    }, 120);
  };

  const anyBusy = busyKey !== null || calJob.active || prepActive || !backendOnline;

  // Summaries for collapsed completed steps
  const humanErrs = Array.isArray(calibration.human_errors_deg)
    ? calibration.human_errors_deg.filter((x): x is number => typeof x === 'number')
    : [];
  const maxHumanErr = humanErrs.length > 0 ? Math.max(...humanErrs) : null;
  const yawDeg =
    numVal(calibration.world_yaw_deg) ??
    (numVal(calibration.world_yaw_rad) !== null
      ? (numVal(calibration.world_yaw_rad)! * 180) / Math.PI
      : null);
  const dtMs =
    numVal(calibration.sync_dt_ms) ??
    (numVal(calibration.sync_dt_tb_to_xsens_s) !== null
      ? numVal(calibration.sync_dt_tb_to_xsens_s)! * 1000
      : null);
  const gyroCorr = numVal(calibration.gyro_corr) ?? numVal(calibration.gyro_corr_mean);
  const omegaNorm = Math.hypot(
    liveObject.omega_world[0],
    liveObject.omega_world[1],
    liveObject.omega_world[2]
  );

  return (
    <div className="space-y-2.5 pb-4">
      {/* Live Calibration Job Progress Banner */}
      {calJob.active && (
        <div className="rounded-xl border border-cyan-400/50 bg-cyan-500/15 p-3 shadow-glowCyan">
          <div className="flex items-center justify-between text-xs font-semibold text-cyan-200">
            <span className="flex items-center gap-2">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              正在采集中...
            </span>
            <span className="font-mono tabular-nums">
              {Math.round(Math.max(0, Math.min(1, calJob.progress)) * 100)}%
            </span>
          </div>
          <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-950/70">
            <div
              className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-emerald-400 transition-all duration-100"
              style={{
                width: `${Math.round(Math.max(0, Math.min(1, calJob.progress)) * 100)}%`,
              }}
            />
          </div>
          {calJob.message && (
            <p className="mt-1.5 text-[11px] text-cyan-100/90">{calJob.message}</p>
          )}
        </div>
      )}

      {/* Compact Top Row: Hint + Reset Button */}
      <div className="flex items-center justify-between px-0.5 text-[11px] text-slate-400">
        <span>按顺序完成以下 2 步坐标系校准：</span>
        <button
          type="button"
          disabled={anyBusy}
          onClick={() =>
            void runAction('reset', async () => {
              cancelPendingExtrinsic();
              await onResetCalibration();
              setPose1Done(false);
              setPose2Done(false);
              setExpandedStep('2.1');
            })
          }
          className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] text-slate-400 transition hover:bg-white/10 hover:text-rose-300 disabled:opacity-40"
        >
          <RotateCcw className="h-3 w-3" />
          重置校准
        </button>
      </div>

      {/* Step 2.1: 人体姿态校准 (T-Pose) */}
      <AccordionCard
        step="2.1"
        title="人体姿态校准 (T-Pose)"
        done={Boolean(calibration.human_calibrated)}
        expanded={expandedStep === '2.1'}
        onToggle={() => setExpandedStep('2.1')}
        summary={
          calibration.human_calibrated
            ? `已校准${maxHumanErr !== null ? `（6-IMU 最大误差 ${maxHumanErr.toFixed(1)}°）` : ''}`
            : '待校准'
        }
      >
        <p className="text-[11px] text-slate-300 leading-relaxed">
          穿好设备保持自然站立或 T-Pose 静止 {humanDuration} 秒，自动对齐 6 颗身体传感器与地面高度。
        </p>

        <div className="mt-2.5">
          <PrepDelayPills
            value={humanPrepS}
            options={[0, 3, 5, 8]}
            onChange={setHumanPrepS}
            disabled={anyBusy}
          />
        </div>

        <button
          type="button"
          disabled={anyBusy}
          onClick={() =>
            void runAction('human', async () => {
              const ok = await onCalibrateHuman(humanDuration, humanMode, humanPrepS);
              if (ok) setExpandedStep('2.2');
            })
          }
          className="mt-2 w-full rounded-lg border border-cyan-400/50 bg-cyan-500/20 py-2 text-xs font-bold text-cyan-100 shadow-glowCyan transition hover:bg-cyan-500/30 disabled:opacity-45"
        >
          {busyKey === 'human'
            ? '正在校准人体...'
            : `开始人体校准 (${humanDuration}s)${humanPrepS > 0 ? ` · ${humanPrepS}s后` : ''}`}
        </button>

        {humanErrs.length > 0 && (
          <div className="mt-2.5 grid grid-cols-3 gap-1 rounded-lg border border-white/5 bg-slate-950/65 p-2 font-mono text-[10px] tabular-nums">
            {IMU6_SLOT_LABELS.map((slot, i) => {
              const err = calibration.human_errors_deg?.[i];
              return (
                <div key={slot} className="flex items-center justify-between px-1">
                  <span className="font-sans text-slate-400">{slot}</span>
                  <span
                    className={
                      typeof err === 'number' && err <= 5
                        ? 'text-emerald-400'
                        : 'text-amber-400'
                    }
                  >
                    {typeof err === 'number' ? `${err.toFixed(1)}°` : '—'}
                  </span>
                </div>
              );
            })}
          </div>
        )}

        <button
          type="button"
          onClick={() => setShowHumanAdv((v) => !v)}
          className="mt-2 flex items-center gap-1 text-[11px] text-slate-400 hover:text-slate-200"
        >
          {showHumanAdv ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
          <span>高级参数</span>
        </button>
        {showHumanAdv && (
          <div className="mt-1.5 grid grid-cols-2 gap-1.5">
            <select
              value={humanDuration}
              onChange={(e) => setHumanDuration(Number(e.target.value))}
              className="rounded-lg border border-white/10 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-200"
            >
              <option value={1.5}>采集 1.5s</option>
              <option value={2.0}>采集 2.0s</option>
              <option value={3.0}>采集 3.0s</option>
            </select>
            <select
              value={humanMode}
              onChange={(e) => setHumanMode(e.target.value)}
              className="rounded-lg border border-white/10 bg-slate-950 px-2 py-1 text-xs text-slate-200"
            >
              <option value="auto">自动（关联 MXTP02）</option>
              <option value="tpose">纯 T-Pose 兜底</option>
            </select>
          </div>
        )}
      </AccordionCard>

      {/* Step 2.2: 物体坐标系对齐 */}
      <AccordionCard
        step="2.2"
        title="物体坐标系对齐"
        done={Boolean(calibration.world_calibrated)}
        expanded={expandedStep === '2.2'}
        onToggle={() => setExpandedStep('2.2')}
        summary={
          calibration.world_calibrated
            ? `偏航 ${yawDeg !== null ? `${yawDeg.toFixed(1)}°` : '—'} · 延时 ${
                dtMs !== null ? `${dtMs.toFixed(0)}ms` : '—'
              }${gyroCorr !== null ? ` · 相关度 ${gyroCorr.toFixed(2)}` : ''}`
            : '待对齐'
        }
      >
        <p className="text-[11px] text-slate-300 leading-relaxed">
          总计 {gyroDuration} 秒：单手握紧物体，按下方示范依次上下翻腕、短停、左右拧腕、再斜向转动。
        </p>

        {/* Animated 4-Second 3D-Projected Wrist-Rotation Gesture Demo */}
        <GyroGestureDemo worldCalibrated={Boolean(calibration.world_calibrated)} />

        {/* Live Angular Speed Gauge */}
        <div className="mt-2 rounded-lg border border-white/5 bg-slate-950/65 px-2.5 py-1.5">
          <div className="flex items-center justify-between text-[10px]">
            <span className="text-slate-400">当前物体旋转角速度 |ω|</span>
            <span
              className={`font-mono font-semibold tabular-nums ${
                omegaNorm >= 0.5 ? 'text-emerald-400' : 'text-slate-400'
              }`}
            >
              {omegaNorm.toFixed(2)} rad/s
            </span>
          </div>
          <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className={`h-full rounded-full transition-all duration-75 ${
                omegaNorm >= 0.5 ? 'bg-emerald-400' : 'bg-cyan-500/60'
              }`}
              style={{ width: `${Math.min(100, (omegaNorm / 6.0) * 100)}%` }}
            />
          </div>
        </div>

        <div className="mt-2.5">
          <PrepDelayPills
            value={alignPrepS}
            options={[0, 3, 5]}
            onChange={setAlignPrepS}
            disabled={anyBusy}
          />
        </div>

        <button
          type="button"
          disabled={anyBusy}
          onClick={() =>
            void runAction('world_gyro', async () => {
              await onCalibrateWorldGyro(gyroDuration, gyroHand, alignPrepS);
            })
          }
          className="mt-2 w-full rounded-lg border border-cyan-400/50 bg-cyan-500/20 py-2 text-xs font-bold text-cyan-100 shadow-glowCyan transition hover:bg-cyan-500/30 disabled:opacity-45"
        >
          {busyKey === 'world_gyro'
            ? '正在采集 3D 旋转...'
            : `开始 3D 旋转对齐 (${gyroDuration}s)${alignPrepS > 0 ? ` · ${alignPrepS}s后` : ''}`}
        </button>

        {/* Single Collapsed Advanced Section for ALL Expert Extrinsic / Lever-Arm / Fallback Tools */}
        <div className="mt-2.5 border-t border-white/[0.06] pt-2">
          <button
            type="button"
            onClick={() => setShowAlignAdv((v) => !v)}
            className="flex items-center gap-1 text-[11px] text-slate-400 hover:text-slate-200"
          >
            {showAlignAdv ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" />
            )}
            <span>高级：外参标定 / 杆臂 / 静态兜底</span>
          </button>

          {showAlignAdv && (
            <div className="mt-2.5 space-y-3 rounded-lg border border-white/[0.07] bg-slate-950/65 p-2.5">
              {/* Hand & duration + Static fallback */}
              <div className="grid grid-cols-2 gap-1.5">
                <select
                  value={gyroHand}
                  onChange={(e) => setGyroHand(e.target.value as 'auto' | 'right' | 'left')}
                  className="rounded-lg border border-white/10 bg-slate-900 px-2 py-1 text-[11px] text-slate-200"
                >
                  <option value="auto">自动识别手持</option>
                  <option value="right">右手握持</option>
                  <option value="left">左手握持</option>
                </select>
                <select
                  value={gyroDuration}
                  onChange={(e) => setGyroDuration(Number(e.target.value))}
                  className="rounded-lg border border-white/10 bg-slate-900 px-2 py-1 font-mono text-[11px] text-slate-200"
                >
                  <option value={3.0}>时长 3s</option>
                  <option value={4.0}>时长 4s</option>
                  <option value={5.0}>时长 5s</option>
                </select>
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={anyBusy}
                  onClick={() =>
                    void runAction('world_static', () =>
                      onCalibrateWorldStatic('pelvis', alignPrepS)
                    )
                  }
                  className="rounded-lg border border-white/10 bg-white/5 py-1.5 text-[11px] font-medium text-slate-200 hover:bg-white/10 disabled:opacity-45"
                >
                  静态朝向兜底
                </button>
                <button
                  type="button"
                  disabled={anyBusy}
                  onClick={() =>
                    void runAction('level', () => onCalibrateObjectLevel(1.5, alignPrepS))
                  }
                  className="rounded-lg border border-amber-400/35 bg-amber-500/12 py-1.5 text-[11px] font-medium text-amber-200 hover:bg-amber-500/20 disabled:opacity-45"
                >
                  桌面一键调平
                </button>
              </div>

              {/* 2-Pose Gravity Jig */}
              <div className="space-y-1.5 border-t border-white/5 pt-2">
                <div className="text-[10px] font-semibold text-slate-400">
                  2-Pose 重力标定（精确求解 R_sensor_from_obj）
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  <div className="flex items-center gap-1">
                    <select
                      value={axis1}
                      onChange={(e) => setAxis1(e.target.value)}
                      className="w-12 rounded border border-white/10 bg-slate-900 px-1 py-1 font-mono text-[10px] text-slate-200"
                    >
                      {AXES_OPTIONS.map((a) => (
                        <option key={a} value={a}>
                          {a}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      disabled={anyBusy}
                      onClick={() =>
                        void runAction('pose1', async () => {
                          const ok = await onCalibrateObject2Pose(
                            {
                              step: 'pose1',
                              duration_s: 1.5,
                              axis1,
                              axis2,
                            },
                            alignPrepS
                          );
                          if (ok) setPose1Done(true);
                        })
                      }
                      className={`flex-1 rounded border py-1 text-[10px] font-medium ${
                        pose1Done
                          ? 'border-emerald-500/45 bg-emerald-500/15 text-emerald-200'
                          : 'border-white/10 bg-white/5 text-slate-200 hover:bg-white/10'
                      }`}
                    >
                      {pose1Done ? '姿态 1 ✓' : '采集姿态 1'}
                    </button>
                  </div>
                  <div className="flex items-center gap-1">
                    <select
                      value={axis2}
                      onChange={(e) => setAxis2(e.target.value)}
                      className="w-12 rounded border border-white/10 bg-slate-900 px-1 py-1 font-mono text-[10px] text-slate-200"
                    >
                      {AXES_OPTIONS.map((a) => (
                        <option key={a} value={a}>
                          {a}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      disabled={anyBusy}
                      onClick={() =>
                        void runAction('pose2', async () => {
                          const ok = await onCalibrateObject2Pose(
                            {
                              step: 'pose2',
                              duration_s: 1.5,
                              axis1,
                              axis2,
                            },
                            alignPrepS
                          );
                          if (ok) setPose2Done(true);
                        })
                      }
                      className={`flex-1 rounded border py-1 text-[10px] font-medium ${
                        pose2Done
                          ? 'border-emerald-500/45 bg-emerald-500/15 text-emerald-200'
                          : 'border-white/10 bg-white/5 text-slate-200 hover:bg-white/10'
                      }`}
                    >
                      {pose2Done ? '姿态 2 ✓' : '采集姿态 2'}
                    </button>
                  </div>
                </div>
                <button
                  type="button"
                  disabled={anyBusy || !pose1Done || !pose2Done}
                  onClick={() =>
                    void runAction('solve2pose', () =>
                      onCalibrateObject2Pose({ step: 'solve', axis1, axis2 }, 0)
                    )
                  }
                  className="w-full rounded-lg border border-cyan-400/35 bg-cyan-500/10 py-1 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-40"
                >
                  求解 2-Pose 外参
                </button>
              </div>

              {/* Manual Euler Sliders */}
              <div className="space-y-1 border-t border-white/5 pt-2">
                <div className="flex items-center justify-between text-[10px] text-slate-400">
                  <span>手动欧拉角微调 (deg)</span>
                  <button
                    type="button"
                    onClick={() => {
                      const z: [number, number, number] = [0, 0, 0];
                      setEulerDeg(z);
                      scheduleExtrinsicPush(z, leverCm);
                    }}
                    className="text-slate-500 hover:text-cyan-300"
                  >
                    归零
                  </button>
                </div>
                {(['X', 'Y', 'Z'] as const).map((axis, i) => (
                  <div key={axis} className="flex items-center gap-2">
                    <span
                      className={`w-3 font-mono text-[10px] font-bold ${
                        i === 0 ? 'text-rose-400' : i === 1 ? 'text-emerald-400' : 'text-sky-400'
                      }`}
                    >
                      {axis}
                    </span>
                    <input
                      type="range"
                      min={-180}
                      max={180}
                      step={1}
                      value={eulerDeg[i]}
                      onChange={(e) => {
                        const next: [number, number, number] = [...eulerDeg] as [
                          number,
                          number,
                          number,
                        ];
                        next[i] = Number(e.target.value);
                        setEulerDeg(next);
                        scheduleExtrinsicPush(next, leverCm);
                      }}
                      className="studio-slider flex-1"
                    />
                    <span className="w-10 text-right font-mono text-[10px] text-slate-200 tabular-nums">
                      {eulerDeg[i].toFixed(0)}°
                    </span>
                  </div>
                ))}
              </div>

              {/* Lever Arm (Origin -> Sensor, r_O->S in sensor frame) */}
              <div className="space-y-1.5 border-t border-white/5 pt-2">
                <div
                  className="flex items-center justify-between"
                  title="从物体原点指向 TB100 传感器的有向杆臂向量 r_O→S，在 TB100 传感器坐标系下表示（刚体加速度变换：a_O = a_S − α×r − ω×(ω×r)）。"
                >
                  <span className="text-[10px] text-slate-400">
                    杆臂 原点→传感器 (r_O→S, cm)
                  </span>
                  <span className="font-mono text-[9px] text-slate-500">传感器坐标系</span>
                </div>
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
                        value={leverCm[i]}
                        onChange={(e) => {
                          const next: [number, number, number] = [...leverCm] as [
                            number,
                            number,
                            number,
                          ];
                          next[i] = Number(e.target.value) || 0;
                          setLeverCm(next);
                          scheduleExtrinsicPush(eulerDeg, next);
                        }}
                        className="w-full bg-transparent text-right font-mono text-[11px] text-slate-200 tabular-nums focus:outline-none"
                      />
                    </div>
                  ))}
                </div>
              </div>

              {/* Mounting Profiles Load / Save / Delete */}
              <div className="space-y-1.5 border-t border-white/5 pt-2">
                <div className="text-[10px] text-slate-400">
                  物体挂载配置存取 ({profiles.length})
                </div>
                {profiles.length > 0 && (
                  <div className="max-h-24 space-y-1 overflow-y-auto">
                    {profiles.map((p) => (
                      <div
                        key={p.profile_id}
                        className={`flex items-center justify-between gap-1 rounded border px-2 py-1 text-[11px] ${
                          calibration.profile_id === p.profile_id
                            ? 'border-amber-400/45 bg-amber-500/15 text-amber-100'
                            : 'border-white/5 bg-slate-900/70 text-slate-300'
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => void onLoadProfile(p)}
                          className="flex-1 truncate text-left hover:text-cyan-300"
                        >
                          {p.name || p.profile_id}
                        </button>
                        <button
                          type="button"
                          onClick={() => void onDeleteProfile(p.profile_id)}
                          title="删除配置"
                          className="rounded p-0.5 text-slate-500 hover:text-rose-300"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
                <div className="flex items-center gap-1.5">
                  <input
                    type="text"
                    value={profileName}
                    onChange={(e) => setProfileName(e.target.value)}
                    placeholder="保存为配置名称..."
                    className="flex-1 rounded border border-white/10 bg-slate-900 px-2 py-1 text-[11px] text-slate-200 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
                  />
                  <button
                    type="button"
                    disabled={!profileName.trim() || anyBusy}
                    onClick={async () => {
                      await runAction('save_prof', () => onSaveProfile(profileName.trim()));
                      setProfileName('');
                    }}
                    className="inline-flex items-center gap-1 rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-1 text-[11px] font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-40"
                  >
                    <Save className="h-3 w-3" />
                    保存
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      </AccordionCard>

      {/* Bottom CTA */}
      <button
        type="button"
        onClick={onGoToVerify}
        className="flex w-full items-center justify-center gap-2 rounded-xl border border-cyan-400/50 bg-cyan-500/18 py-2.5 text-xs font-bold text-cyan-100 shadow-glowCyan transition hover:bg-cyan-500/28"
      >
        <span>进入第 3 步：对齐确认（趁物体还在手里）</span>
        <ArrowRight className="h-4 w-4" />
      </button>
    </div>
  );
};

interface AccordionCardProps {
  step: string;
  title: string;
  done: boolean;
  expanded: boolean;
  onToggle: () => void;
  summary: string;
  children: React.ReactNode;
}

const AccordionCard: React.FC<AccordionCardProps> = ({
  step,
  title,
  done,
  expanded,
  onToggle,
  summary,
  children,
}) => (
  <section
    className={`glass-card rounded-xl transition ${
      expanded ? 'border-cyan-400/30' : 'hover:border-white/15'
    }`}
  >
    <button
      type="button"
      onClick={onToggle}
      className="flex w-full items-center justify-between gap-2 px-3.5 py-3 text-left"
    >
      <div className="flex items-center gap-2 min-w-0">
        {done ? (
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
        ) : (
          <span
            className={`flex h-5 w-7 shrink-0 items-center justify-center rounded-md font-mono text-[10px] font-bold ${
              expanded
                ? 'bg-cyan-400/20 text-cyan-200 ring-1 ring-cyan-400/40'
                : 'bg-white/10 text-slate-400'
            }`}
          >
            {step}
          </span>
        )}
        <div className="min-w-0">
          <div className="text-xs font-bold text-slate-100">{title}</div>
          {!expanded && (
            <div
              className={`mt-0.5 truncate font-mono text-[10px] tabular-nums ${
                done ? 'text-emerald-300' : 'text-slate-500'
              }`}
            >
              {done ? `✓ ${summary}` : summary}
            </div>
          )}
        </div>
      </div>
      {expanded ? (
        <ChevronDown className="h-4 w-4 shrink-0 text-cyan-400" />
      ) : (
        <ChevronRight className="h-4 w-4 shrink-0 text-slate-500" />
      )}
    </button>

    {expanded && <div className="border-t border-white/[0.06] px-3.5 pb-3.5 pt-3">{children}</div>}
  </section>
);
