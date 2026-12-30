import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  LogOut,
  PanelRightClose,
  PanelRightOpen,
  Sparkles,
  Zap,
} from 'lucide-react';
import * as api from './net/api';
import { StudioWsClient, type WsConnectionState } from './net/wsClient';
import {
  WebSerialTb100Bridge,
  type WebSerialBridgeState,
} from './net/webSerialTb100';
import { StudioViewport, type PrepCountdownState } from './scene/StudioViewport';
import { TopBar } from './components/TopBar';
import { AlertsDrawer } from './components/AlertsDrawer';
import { ToastStack } from './components/ToastStack';
import {
  isCountdownAudioMuted,
  playDoneChime,
  playErrorBeep,
  playStartBeep,
  playTickBeep,
  setCountdownAudioMuted,
} from './utils/countdownAudio';
import { ConnectPanel } from './panels/ConnectPanel';
import { CalibratePanel } from './panels/CalibratePanel';
import { VerifyPanel } from './panels/VerifyPanel';
import { RecordPanel, type RecordConfig } from './panels/RecordPanel';
import { TimelineBar } from './panels/TimelineBar';
import {
  DEFAULT_CAL_JOB,
  DEFAULT_HEALTH,
  DEFAULT_IMU6,
  DEFAULT_LIVE_INFER,
  DEFAULT_OBJECT,
  DEFAULT_RECORDING,
  DEFAULT_VERIFY,
  type AppMode,
  type CalJobStatus,
  type CalibrationState,
  type CropCheckResult,
  type ExportFileEntry,
  type InferJobStatus,
  type LiveFrame,
  type LiveImu6State,
  type LiveInferState,
  type LiveObjectState,
  type LiveVerifyState,
  type MeshInfo,
  type ObjectProfile,
  type PlaybackBundle,
  type RecordingStatus,
  type SensorHealth,
  type SmplhTemplate,
  type TakeSession,
  type ToastItem,
  type ViewportLayers,
  type WorkflowStage,
} from './types/protocol';

const STAGE_ORDER: WorkflowStage[] = ['connect', 'calibrate', 'verify', 'record'];

const MOCK_BANNER_ACTIONS: ReadonlyArray<{ id: string; label: string }> = [
  { id: 'idle', label: '待机' },
  { id: 'tpose', label: 'T-Pose' },
  { id: 'gyro_wave', label: '3D旋转' },
  { id: 'bimanual_clamp', label: '双手夹持' },
  { id: 'palm_touch', label: '手掌接触' },
  { id: 'grasp_verify', label: '握持验证' },
  { id: 'pickup_swing', label: '拾取挥动' },
  { id: 'drop_tracker', label: '断连小臂' },
  { id: 'restore_trackers', label: '恢复全部' },
];

function incrementSeqName(name: string): string {
  const m = name.match(/^(.*?)(\d+)$/);
  if (!m) return `${name}_002`;
  const prefix = m[1];
  const numStr = m[2];
  const next = String(Number(numStr) + 1).padStart(numStr.length, '0');
  return `${prefix}${next}`;
}

function normalizeSessions(rawList: TakeSession[]): TakeSession[] {
  return rawList.map((raw) => {
    const rawExports = (raw as { exports?: unknown[] }).exports ?? [];
    const inferFiles = Array.isArray(raw.infer_files) ? raw.infer_files : [];
    const normalizedExports: ExportFileEntry[] = rawExports
      .map((item): ExportFileEntry | null => {
        if (typeof item === 'string') {
          const stem = item.replace(/\.pt$/i, '');
          const matchedInfer = inferFiles.find((f) => f.startsWith(`${stem}_infer`)) ?? null;
          return {
            filename: item,
            is_crop: item.includes('_crop_'),
            infer_file: matchedInfer,
            has_infer: Boolean(matchedInfer),
          };
        }
        if (item && typeof item === 'object') {
          const obj = item as Record<string, unknown>;
          const filename = String(obj.filename ?? obj.name ?? '');
          if (!filename) return null;
          const stem = filename.replace(/\.pt$/i, '');
          const matchedInfer =
            (typeof obj.infer_file === 'string' ? obj.infer_file : null) ??
            inferFiles.find((f) => f.startsWith(`${stem}_infer`)) ??
            null;
          return {
            filename,
            path: typeof obj.path === 'string' ? obj.path : undefined,
            rel_path: typeof obj.rel_path === 'string' ? obj.rel_path : undefined,
            is_crop:
              typeof obj.is_crop === 'boolean'
                ? obj.is_crop
                : filename.includes('_crop_'),
            num_frames: typeof obj.num_frames === 'number' ? obj.num_frames : undefined,
            duration_s: typeof obj.duration_s === 'number' ? obj.duration_s : undefined,
            infer_file: matchedInfer,
            has_infer: Boolean(obj.has_infer || matchedInfer),
            inference_ready:
              typeof obj.inference_ready === 'boolean' ? obj.inference_ready : undefined,
            inference_warning:
              typeof obj.inference_warning === 'string'
                ? obj.inference_warning
                : typeof obj.warning === 'string'
                ? obj.warning
                : null,
            created_at: typeof obj.created_at === 'string' ? obj.created_at : undefined,
          };
        }
        return null;
      })
      .filter((x): x is ExportFileEntry => x !== null && !x.filename.endsWith('_infer.pt'));

    return {
      ...raw,
      exports: normalizedExports,
      infer_files: inferFiles,
    };
  });
}

function extractExportPath(res: Record<string, unknown>): string | null {
  const candidates = [
    res.pt_path,
    res.export_path,
    res.path,
    (res.export as Record<string, unknown> | undefined)?.pt_path,
    (res.export as Record<string, unknown> | undefined)?.path,
    (res.export as Record<string, unknown> | undefined)?.rel_path,
    (res.crop as Record<string, unknown> | undefined)?.pt_path,
    (res.crop as Record<string, unknown> | undefined)?.path,
  ];
  for (const c of candidates) {
    if (typeof c === 'string' && c.length > 0) return c;
  }
  return null;
}

export const App: React.FC = () => {
  // Navigation & Layout
  const [stage, setStage] = useState<WorkflowStage>('connect');
  const [dockOpen, setDockOpen] = useState(true);
  const [alertsOpen, setAlertsOpen] = useState(false);
  const [copiedLaunchCmd, setCopiedLaunchCmd] = useState(false);
  const [mockActionMenuOpen, setMockActionMenuOpen] = useState(false);
  const mockActionMenuRef = useRef<HTMLDivElement | null>(null);

  // Solo-operator preparation countdown & Web Audio beep state
  const [prepCountdown, setPrepCountdown] = useState<PrepCountdownState | null>(null);
  const [audioMuted, setAudioMuted] = useState<boolean>(() => isCountdownAudioMuted());
  const prepActiveRef = useRef(false);
  const prepTimerRef = useRef<number | null>(null);
  const prepCancelFnRef = useRef<(() => void) | null>(null);
  const unmountedRef = useRef(false);

  // Viewport layers
  const [layers, setLayers] = useState<ViewportLayers>({
    xsensHuman: true,
    wireframe: false,
    skeleton: false,
    imuhoiPred: true,
    imu6Nodes: true,
    objectMesh: true,
    floorGrid: true,
  });

  // Backend metadata & assets
  const [template, setTemplate] = useState<SmplhTemplate | null>(null);
  const [wslEth0Ip, setWslEth0Ip] = useState('127.0.0.1');
  const [udpPort, setUdpPort] = useState(9763);
  const [relayPort, setRelayPort] = useState(17900);
  const [inferenceAvailable, setInferenceAvailable] = useState(true);
  const [meshes, setMeshes] = useState<MeshInfo[]>([]);
  const [profiles, setProfiles] = useState<ObjectProfile[]>([]);
  const [calibration, setCalibration] = useState<CalibrationState>({});

  // Live stream state
  const liveFrameRef = useRef<LiveFrame | null>(null);
  const [wsState, setWsState] = useState<WsConnectionState>('connecting');
  const [health, setHealth] = useState<SensorHealth>(DEFAULT_HEALTH);
  const [recording, setRecording] = useState<RecordingStatus>(DEFAULT_RECORDING);
  const [calJob, setCalJob] = useState<CalJobStatus>(DEFAULT_CAL_JOB);
  const [liveObject, setLiveObject] = useState<LiveObjectState>(DEFAULT_OBJECT);
  const [verify, setVerify] = useState<LiveVerifyState>(DEFAULT_VERIFY);
  const [imu6, setImu6] = useState<LiveImu6State>(DEFAULT_IMU6);
  const [liveInfer, setLiveInfer] = useState<LiveInferState>(DEFAULT_LIVE_INFER);
  const [liveInferBusy, setLiveInferBusy] = useState(false);
  // Default false so live Xsens human avatar stays 0-lag 60 FPS even while 30 Hz live AI inference runs
  const [alignGtDelayed, setAlignGtDelayed] = useState(false);

  // Rolling sparklines
  const [graspHistory, setGraspHistory] = useState<number[]>([]);
  const [tbAccHistory, setTbAccHistory] = useState<Array<[number, number, number]>>([]);

  // Web Serial bridge
  const webSerialRef = useRef<WebSerialTb100Bridge | null>(null);
  const [webSerialState, setWebSerialState] = useState<WebSerialBridgeState>({
    supported: typeof navigator !== 'undefined' && 'serial' in navigator,
    connected: false,
    connecting: false,
    baudRate: 115200,
    rttMs: null,
    clockOffsetS: null,
    bytesPerSec: 0,
    totalBytes: 0,
    error: null,
  });

  // Recording & Sessions
  const [recordConfig, setRecordConfig] = useState<RecordConfig>({
    seqName: 'take_001',
    humanImuSource: 'real',
    accFilterMode: 'imuhoi_7_5hz',
    applyLeverArm: false,
    prepSeconds: 0,
    enableLiveInfer: false,
  });
  const [recordBusy, setRecordBusy] = useState(false);
  const [mockBusy, setMockBusy] = useState(false);
  const [shutdownBusy, setShutdownBusy] = useState(false);
  const [sessions, setSessions] = useState<TakeSession[]>([]);
  const [sessionsLoading, setSessionsLoading] = useState(false);
  const [activeInferJobs, setActiveInferJobs] = useState<Record<string, InferJobStatus>>({});

  // Playback mode (with refs so async inference jobs never hijack a newly opened take)
  const [mode, setMode] = useState<AppMode>('live');
  const modeRef = useRef<AppMode>(mode);
  modeRef.current = mode;
  const [playbackMeta, setPlaybackMeta] = useState<{
    takeId: string;
    ptFile: string;
    inferFile: string | null;
  } | null>(null);
  const playbackMetaRef = useRef(playbackMeta);
  playbackMetaRef.current = playbackMeta;
  const [playbackBundle, setPlaybackBundle] = useState<PlaybackBundle | null>(null);
  const [playbackFrame, setPlaybackFrame] = useState(0);
  const playbackFrameRef = useRef(0);
  const [playing, setPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [playbackLoop, setPlaybackLoop] = useState(true);

  // Toasts
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const pushToast = useCallback(
    (
      severity: ToastItem['severity'],
      title: string,
      detail?: string,
      copyText?: string
    ) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev.slice(-3), { id, severity, title, detail, copyText }]);
      window.setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, severity === 'error' ? 7000 : 4800);
    },
    []
  );
  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  // Data refresh helpers
  const refreshCalibration = useCallback(async () => {
    try {
      const cal = await api.getCalibration();
      setCalibration(cal);
    } catch {
      // ignore offline
    }
  }, []);

  const refreshAssets = useCallback(async () => {
    const [mRes, pRes] = await Promise.allSettled([api.getMeshes(), api.getProfiles()]);
    if (mRes.status === 'fulfilled') setMeshes(mRes.value);
    if (pRes.status === 'fulfilled') setProfiles(pRes.value);
  }, []);

  const refreshSessions = useCallback(async () => {
    setSessionsLoading(true);
    try {
      const list = await api.getSessions();
      setSessions(normalizeSessions(list));
    } catch {
      // ignore offline
    } finally {
      setSessionsLoading(false);
    }
  }, []);

  const cancelPrepCountdown = useCallback(() => {
    if (prepTimerRef.current !== null) {
      window.clearInterval(prepTimerRef.current);
      prepTimerRef.current = null;
    }
    const cancelFn = prepCancelFnRef.current;
    prepCancelFnRef.current = null;
    if (cancelFn) cancelFn();
    setPrepCountdown(null);
    prepActiveRef.current = false;
  }, []);

  const toggleAudioMuted = useCallback(() => {
    setAudioMuted((prev) => {
      const next = !prev;
      setCountdownAudioMuted(next);
      return next;
    });
  }, []);

  const runWithPrepCountdown = useCallback(
    async (
      seconds: number,
      title: string,
      hint: string,
      action: () => Promise<boolean>,
      options?: { playDoneSound?: boolean }
    ): Promise<boolean> => {
      if (prepActiveRef.current) return false;
      prepActiveRef.current = true;
      const shouldPlayDone = options?.playDoneSound ?? true;
      const wholeSec = Math.max(0, Math.round(seconds));

      try {
        if (wholeSec > 0) {
          const completed = await new Promise<boolean>((resolve) => {
            let settled = false;
            const finish = (ok: boolean) => {
              if (settled) return;
              settled = true;
              if (prepTimerRef.current !== null) {
                window.clearInterval(prepTimerRef.current);
                prepTimerRef.current = null;
              }
              prepCancelFnRef.current = null;
              if (!unmountedRef.current) {
                setPrepCountdown(null);
              }
              resolve(ok);
            };

            prepCancelFnRef.current = () => finish(false);

            let remaining = wholeSec;
            setPrepCountdown({
              active: true,
              remaining,
              total: wholeSec,
              title,
              hint,
            });
            playTickBeep();

            prepTimerRef.current = window.setInterval(() => {
              if (unmountedRef.current) {
                finish(false);
                return;
              }
              remaining -= 1;
              if (remaining <= 0) {
                finish(true);
              } else {
                setPrepCountdown({
                  active: true,
                  remaining,
                  total: wholeSec,
                  title,
                  hint,
                });
                playTickBeep();
              }
            }, 1000);
          });

          if (!completed || unmountedRef.current) {
            return false;
          }
        }

        playStartBeep();
        const ok = await action();
        if (!unmountedRef.current) {
          if (ok) {
            if (shouldPlayDone) playDoneChime();
          } else {
            playErrorBeep();
          }
        }
        return ok;
      } catch {
        if (!unmountedRef.current) playErrorBeep();
        return false;
      } finally {
        prepActiveRef.current = false;
      }
    },
    []
  );

  // Cleanup prep countdown on unmount and allow Esc key to cancel
  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      if (prepTimerRef.current !== null) {
        window.clearInterval(prepTimerRef.current);
        prepTimerRef.current = null;
      }
      const cancelFn = prepCancelFnRef.current;
      prepCancelFnRef.current = null;
      if (cancelFn) cancelFn();
      prepActiveRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (!prepCountdown?.active) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        cancelPrepCountdown();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [prepCountdown?.active, cancelPrepCountdown]);

  // CRITICAL: Reset all live telemetry immediately on WebSocket disconnect (zero stale Hz / badges!)
  const clearStaleLiveState = useCallback(() => {
    cancelPrepCountdown();
    liveFrameRef.current = null;
    setHealth(DEFAULT_HEALTH);
    setRecording(DEFAULT_RECORDING);
    setCalJob(DEFAULT_CAL_JOB);
    setLiveObject(DEFAULT_OBJECT);
    setVerify(DEFAULT_VERIFY);
    setImu6(DEFAULT_IMU6);
    setLiveInfer(DEFAULT_LIVE_INFER);
    setGraspHistory([]);
    setTbAccHistory([]);
  }, [cancelPrepCountdown]);

  // Initialize WebSocket, WebSerial bridge, and bootstrap API fetches
  useEffect(() => {
    const serialBridge = new WebSerialTb100Bridge((st) => setWebSerialState(st));
    webSerialRef.current = serialBridge;
    setWebSerialState(serialBridge.getInitialState());

    let lastUiSyncMs = 0;
    let prevCalActive = false;
    let lastHydrateMs = -Infinity;
    let templateLoaded = false;

    const hydrateBackend = async (wsClient: StudioWsClient) => {
      const now = performance.now();
      if (templateLoaded && now - lastHydrateMs < 1000) return;
      lastHydrateMs = now;

      const [statusRes, tplRes] = await Promise.allSettled([
        api.getStatus(),
        api.getSmplhTemplate(),
      ]);

      if (statusRes.status === 'fulfilled') {
        const s = statusRes.value;
        if (s.wsl_eth0_ip) setWslEth0Ip(s.wsl_eth0_ip);
        if (typeof s.udp_port === 'number') setUdpPort(s.udp_port);
        if (typeof s.relay_port === 'number') setRelayPort(s.relay_port);
        if (typeof s.ws_port === 'number') {
          wsClient.setWsPort(s.ws_port);
          serialBridge.setWsPort(s.ws_port);
        }
        if (s.calibration) setCalibration(s.calibration);
        if (s.inference && typeof s.inference.available === 'boolean') {
          setInferenceAvailable(s.inference.available);
        }
      }
      if (tplRes.status === 'fulfilled') {
        templateLoaded = true;
        setTemplate(tplRes.value);
      }
      await Promise.allSettled([
        refreshAssets(),
        refreshCalibration(),
        refreshSessions(),
      ]);
    };

    const wsClient = new StudioWsClient(
      (frame) => {
        liveFrameRef.current = frame;

        const now = performance.now();
        if (now - lastUiSyncMs >= 180) {
          lastUiSyncMs = now;
          if (frame.health) setHealth(frame.health);
          if (frame.recording) setRecording(frame.recording);
          if (frame.cal_job) {
            setCalJob(frame.cal_job);
            if (prevCalActive && !frame.cal_job.active) {
              void refreshCalibration();
            }
            prevCalActive = frame.cal_job.active;
          }
          if (frame.object) {
            setLiveObject(frame.object);
            if (frame.object.present && Array.isArray(frame.object.acc_world)) {
              setTbAccHistory((prev) => {
                const next = prev.length >= 120 ? prev.slice(prev.length - 119) : prev;
                return [
                  ...next,
                  [
                    frame.object.acc_world[0] ?? 0,
                    frame.object.acc_world[1] ?? 0,
                    frame.object.acc_world[2] ?? 0,
                  ],
                ];
              });
            }
          }
          if (frame.verify) {
            setVerify(frame.verify);
            if (
              frame.verify.locked &&
              typeof frame.verify.grasp_err_deg === 'number' &&
              Number.isFinite(frame.verify.grasp_err_deg)
            ) {
              setGraspHistory((prev) => {
                const next = prev.length >= 140 ? prev.slice(prev.length - 139) : prev;
                return [...next, frame.verify.grasp_err_deg as number];
              });
            }
          }
          if (frame.imu6) setImu6(frame.imu6);
          if (frame.live_infer) setLiveInfer(frame.live_infer);
        }
      },
      (st) => {
        setWsState(st);
        if (st !== 'connected') {
          prevCalActive = false;
          clearStaleLiveState();
        } else {
          void hydrateBackend(wsClient);
        }
      }
    );
    wsClient.connect();
    void hydrateBackend(wsClient);

    return () => {
      wsClient.disconnect();
      void serialBridge.disconnect();
    };
  }, [clearStaleLiveState, refreshAssets, refreshCalibration, refreshSessions]);

  useEffect(() => {
    if (!mockActionMenuOpen) return;
    const onMouseDown = (e: MouseEvent) => {
      if (
        mockActionMenuRef.current &&
        !mockActionMenuRef.current.contains(e.target as Node)
      ) {
        setMockActionMenuOpen(false);
      }
    };
    window.addEventListener('mousedown', onMouseDown);
    return () => window.removeEventListener('mousedown', onMouseDown);
  }, [mockActionMenuOpen]);

  useEffect(() => {
    if (!health.mock.enabled) setMockActionMenuOpen(false);
  }, [health.mock.enabled]);

  // Playback rAF clock (wrap modulo num_frames)
  useEffect(() => {
    if (mode !== 'playback' || !playing || !playbackBundle) return;
    const totalFrames = Math.max(1, playbackBundle.num_frames);
    const maxF = totalFrames - 1;
    const fps = Math.max(1, playbackBundle.fps || 30);
    let lastTs = performance.now();
    let lastUiCommit = lastTs;
    let rafId = 0;

    const tick = (now: number) => {
      const dt = (now - lastTs) * 0.001;
      lastTs = now;
      let nextF = playbackFrameRef.current + dt * fps * playbackSpeed;
      if (nextF >= totalFrames) {
        if (playbackLoop) {
          nextF = nextF % totalFrames;
        } else {
          nextF = maxF;
          playbackFrameRef.current = nextF;
          setPlaybackFrame(maxF);
          setPlaying(false);
          return;
        }
      }
      playbackFrameRef.current = nextF;
      if (now - lastUiCommit >= 33) {
        lastUiCommit = now;
        setPlaybackFrame(Math.min(maxF, Math.floor(nextF)));
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [mode, playing, playbackBundle, playbackSpeed, playbackLoop]);

  const backendOnline = wsState === 'connected';
  const prepActive = Boolean(prepCountdown?.active);
  const simSwitchDisabled = recording.active || calJob.active || prepActive || !backendOnline;

  const handleToggleLayer = useCallback((key: keyof ViewportLayers) => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  const handleSelectStage = useCallback(
    (nextStage: WorkflowStage) => {
      // Belt-and-suspenders: leaving Stage 3 releases temporary rigid-grasp preview lock
      if (stage === 'verify' && nextStage !== 'verify' && verify.locked) {
        setGraspHistory([]);
        void api.resetVerifyGrasp().catch(() => {});
      }
      setStage(nextStage);
      setDockOpen(true);
    },
    [stage, verify.locked]
  );

  const handleNextStage = useCallback(() => {
    const idx = STAGE_ORDER.indexOf(stage);
    const nextStage = STAGE_ORDER[Math.min(STAGE_ORDER.length - 1, idx + 1)];
    handleSelectStage(nextStage);
  }, [handleSelectStage, stage]);

  // --- Sensor & Mock Actions ---
  const handleToggleMock = useCallback(
    async (forceState?: boolean) => {
      if (recording.active || calJob.active) {
        pushToast('warning', '无法切换模式', '请先停止当前录制或等待校准完成。');
        return;
      }
      setMockBusy(true);
      try {
        const nextEnabled = forceState ?? !health.mock.enabled;
        await api.setMockMode({ enabled: nextEnabled, scenario: 'studio_demo' });
        await refreshCalibration();
        pushToast(
          'info',
          nextEnabled ? '已开启模拟演示模式' : '已退出模拟，切回真实硬件',
          nextEnabled
            ? '当前数据为模拟生成，非真实 Xsens / TB100 传感器。'
            : '正在等待真实传感器接入。'
        );
      } catch (err) {
        pushToast('error', '切换模拟模式失败', err instanceof Error ? err.message : String(err));
      } finally {
        setMockBusy(false);
      }
    },
    [calJob.active, health.mock.enabled, pushToast, recording.active, refreshCalibration]
  );

  const handleTriggerMockAction = useCallback(
    async (action: string) => {
      try {
        await api.setMockMode(
          health.mock.enabled ? { action } : { enabled: true, action }
        );
      } catch (err) {
        pushToast('error', '触发模拟动作失败', err instanceof Error ? err.message : String(err));
      }
    },
    [health.mock.enabled, pushToast]
  );

  const handleConnectDirectSerial = useCallback(
    async (port: string, baud: number) => {
      try {
        const res = await api.controlDirectSerial({ action: 'connect', port, baud });
        const inner = res.result as { ok?: boolean; error?: string } | undefined;
        if (inner && inner.ok === false) {
          throw new Error(inner.error || '串口连接失败');
        }
        pushToast('success', 'WSL 串口已连接', `${port} @ ${baud}`);
      } catch (err) {
        pushToast('error', '串口连接失败', err instanceof Error ? err.message : String(err));
      }
    },
    [pushToast]
  );

  const handleDisconnectDirectSerial = useCallback(async () => {
    try {
      await api.controlDirectSerial({ action: 'disconnect' });
      pushToast('info', 'WSL 串口已断开');
    } catch (err) {
      pushToast('error', '断开串口失败', err instanceof Error ? err.message : String(err));
    }
  }, [pushToast]);

  // --- Mesh & Profiles ---
  const handleSelectMesh = useCallback(
    async (meshPath: string | null, scale: number) => {
      try {
        await api.updateObjectExtrinsic({
          mesh_path: meshPath,
          mesh_scale: scale,
        });
        await refreshCalibration();
      } catch (err) {
        pushToast('error', '切换物体模型失败', err instanceof Error ? err.message : String(err));
      }
    },
    [pushToast, refreshCalibration]
  );

  const handleUploadMesh = useCallback(
    async (file: File) => {
      try {
        const res = await api.uploadMesh(file);
        await refreshAssets();
        const uploadedPath = res.mesh?.path ?? res.path ?? null;
        if (uploadedPath) {
          await api.updateObjectExtrinsic({ mesh_path: uploadedPath, mesh_scale: 1.0 });
          await refreshCalibration();
        }
        pushToast('success', '物体模型已上传', file.name);
      } catch (err) {
        pushToast('error', '上传模型失败', err instanceof Error ? err.message : String(err));
      }
    },
    [pushToast, refreshAssets, refreshCalibration]
  );

  const handleLoadProfile = useCallback(
    async (profile: ObjectProfile) => {
      try {
        await api.updateObjectExtrinsic({
          profile_id: profile.profile_id,
          mesh_path: profile.mesh_path ?? null,
          mesh_scale: profile.mesh_scale ?? 1.0,
          euler_deg: profile.euler_deg,
          R_sensor_from_obj: profile.R_sensor_from_obj,
          lever_arm_sensor_m: profile.lever_arm_sensor_m,
          default_touch_offset_obj_m: profile.default_touch_offset_obj_m,
        });
        await refreshCalibration();
        pushToast('success', '已加载挂载配置', profile.name || profile.profile_id);
      } catch (err) {
        pushToast('error', '加载配置失败', err instanceof Error ? err.message : String(err));
      }
    },
    [pushToast, refreshCalibration]
  );

  const handleSaveCurrentProfile = useCallback(
    async (name: string) => {
      try {
        await api.saveProfile({
          name,
          mesh_path: calibration.mesh_path ?? null,
          mesh_scale: calibration.mesh_scale ?? 1.0,
          euler_deg: calibration.euler_deg,
          R_sensor_from_obj: calibration.R_sensor_from_obj,
          lever_arm_sensor_m: calibration.lever_arm_sensor_m,
          default_touch_offset_obj_m: calibration.default_touch_offset_obj_m,
        });
        await refreshAssets();
        pushToast('success', '已保存挂载配置', name);
      } catch (err) {
        pushToast('error', '保存配置失败', err instanceof Error ? err.message : String(err));
      }
    },
    [calibration, pushToast, refreshAssets]
  );

  const handleDeleteProfile = useCallback(
    async (profileId: string) => {
      try {
        await api.deleteProfile(profileId);
        await refreshAssets();
        pushToast('info', '已删除配置', profileId);
      } catch (err) {
        pushToast('error', '删除配置失败', err instanceof Error ? err.message : String(err));
      }
    },
    [pushToast, refreshAssets]
  );

  // --- Calibration Actions (wrapped with solo-operator prep countdown & audio cues) ---
  const handleCalibrateHuman = useCallback(
    async (durationS: number, modeStr: string, prepS: number): Promise<boolean> =>
      runWithPrepCountdown(
        prepS,
        '人体姿态校准 (T-Pose)',
        '请退后并摆好自然站立或 T-Pose 保持静止',
        async () => {
          try {
            await api.calibrateHuman({ duration_s: durationS, mode: modeStr });
            await refreshCalibration();
            pushToast('success', '人体 6-IMU 校准完成', '已更新传感器偏置与地面高度。');
            return true;
          } catch (err) {
            pushToast('error', '人体校准失败', err instanceof Error ? err.message : String(err));
            return false;
          }
        }
      ),
    [pushToast, refreshCalibration, runWithPrepCountdown]
  );

  const handleCalibrateWorldGyro = useCallback(
    async (
      durationS: number,
      hand: 'auto' | 'right' | 'left',
      prepS: number
    ): Promise<boolean> =>
      runWithPrepCountdown(
        prepS,
        '物体 3D 旋转对齐',
        '请单手握紧物体，滴声后绕三轴旋转并穿插短停',
        async () => {
          try {
            const res = await api.calibrateWorldGyro({ duration_s: durationS, hand });
            await refreshCalibration();
            const calObj = (res.calibration as Record<string, unknown> | undefined) ?? res;
            const yawVal = calObj.world_yaw_deg;
            const dtVal = calObj.sync_dt_ms;
            const detail =
              typeof yawVal === 'number'
                ? `偏航 ${yawVal.toFixed(1)}°${typeof dtVal === 'number' ? ` · 延时 ${dtVal.toFixed(1)} ms` : ''}`
                : undefined;
            pushToast('success', '物体坐标系对齐完成', detail);
            return true;
          } catch (err) {
            pushToast('error', '3D 旋转对齐失败', err instanceof Error ? err.message : String(err));
            return false;
          }
        }
      ),
    [pushToast, refreshCalibration, runWithPrepCountdown]
  );

  const handleCalibrateWorldStatic = useCallback(
    async (desiredFacing: string, prepS: number): Promise<boolean> =>
      runWithPrepCountdown(
        prepS,
        '静态朝向兜底',
        '请手持物体面向正前方保持静止',
        async () => {
          try {
            await api.calibrateWorldStatic({ desired_facing: desiredFacing });
            await refreshCalibration();
            pushToast('success', '已完成静态朝向兜底对齐');
            return true;
          } catch (err) {
            pushToast('error', '静态对齐失败', err instanceof Error ? err.message : String(err));
            return false;
          }
        }
      ),
    [pushToast, refreshCalibration, runWithPrepCountdown]
  );

  const handleCalibrateObjectLevel = useCallback(
    async (durationS: number, prepS: number): Promise<boolean> =>
      runWithPrepCountdown(
        prepS,
        '桌面一键调平',
        '请将物体平稳静置在水平桌面上，松手勿触碰',
        async () => {
          try {
            await api.calibrateObjectLevel({ duration_s: durationS });
            await refreshCalibration();
            pushToast('success', '已完成桌面一键调平');
            return true;
          } catch (err) {
            pushToast('error', '桌面调平失败', err instanceof Error ? err.message : String(err));
            return false;
          }
        }
      ),
    [pushToast, refreshCalibration, runWithPrepCountdown]
  );

  const handleCalibrateObject2Pose = useCallback(
    async (
      params: {
        step: 'pose1' | 'pose2' | 'solve';
        duration_s?: number;
        axis1?: string;
        axis2?: string;
      },
      prepS: number
    ): Promise<boolean> => {
      const effectivePrep = params.step === 'solve' ? 0 : prepS;
      const axisLabel =
        params.step === 'pose1' ? params.axis1 ?? '+Y' : params.axis2 ?? '-Z';
      return runWithPrepCountdown(
        effectivePrep,
        params.step === 'solve'
          ? '求解 2-Pose 外参'
          : `2-Pose 采集${params.step === 'pose1' ? '姿态 1' : '姿态 2'}`,
        params.step === 'solve'
          ? '正在求解物体外参矩阵'
          : `请将物体 ${axisLabel} 轴朝上静置桌面，松手勿触碰`,
        async () => {
          try {
            await api.calibrateObject2Pose(params);
            if (params.step === 'solve') {
              await refreshCalibration();
              pushToast('success', '2-Pose 重力标定求解完成', '已更新物体外参矩阵。');
            } else {
              pushToast('info', `已采集${params.step === 'pose1' ? '姿态 1' : '姿态 2'}`);
            }
            return true;
          } catch (err) {
            pushToast('error', '2-Pose 标定失败', err instanceof Error ? err.message : String(err));
            return false;
          }
        }
      );
    },
    [pushToast, refreshCalibration, runWithPrepCountdown]
  );

  const handleUpdateExtrinsic = useCallback(
    async (params: {
      euler_deg?: [number, number, number];
      lever_arm_sensor_m?: [number, number, number];
    }) => {
      try {
        await api.updateObjectExtrinsic(params);
        await refreshCalibration();
      } catch {
        // silent during rapid slider drag
      }
    },
    [refreshCalibration]
  );

  const handleProbeDock = useCallback(
    async (
      anchorJoint: string,
      handOffsetM: [number, number, number],
      prepS: number
    ): Promise<boolean> =>
      runWithPrepCountdown(
        prepS,
        '探测桌面基座',
        '请将手掌轻触桌面基座位置并保持静止',
        async () => {
          try {
            await api.probeDock({ anchor_joint: anchorJoint, hand_offset_m: handOffsetM });
            await refreshCalibration();
            pushToast('success', '基座坐标采集完成');
            return true;
          } catch (err) {
            pushToast('error', '探测基座失败', err instanceof Error ? err.message : String(err));
            return false;
          }
        }
      ),
    [pushToast, refreshCalibration, runWithPrepCountdown]
  );

  const handleConfirmObjectInit = useCallback(
    async (
      params: {
        mode: 'dock' | 'palm_touch' | 'bimanual_clamp' | 'manual';
        anchor_joint?: string;
        hand_offset_m?: [number, number, number];
        obj_offset_m?: [number, number, number];
        snap_plane_y?: number | null;
        contact_init?: [number, number, number];
      },
      prepS: number
    ): Promise<boolean> => {
      const hint =
        params.mode === 'bimanual_clamp'
          ? '请双手掌心对称夹持物体两侧并保持静止'
          : params.mode === 'palm_touch'
          ? '请用手掌轻触物体原点位置并保持静止'
          : '正在确认物体基座初始位置';
      return runWithPrepCountdown(
        prepS,
        '确认物体初始位置',
        hint,
        async () => {
          try {
            await api.confirmObjectInit(params);
            await refreshCalibration();
            pushToast('success', '物体初始位置已确认');
            return true;
          } catch (err) {
            pushToast('error', '确认位置失败', err instanceof Error ? err.message : String(err));
            return false;
          }
        }
      );
    },
    [pushToast, refreshCalibration, runWithPrepCountdown]
  );

  const handleResetCalibration = useCallback(async () => {
    try {
      await api.resetCalibration();
      setGraspHistory([]);
      await refreshCalibration();
      pushToast('info', '已重置所有校准数据');
    } catch (err) {
      pushToast('error', '重置失败', err instanceof Error ? err.message : String(err));
    }
  }, [pushToast, refreshCalibration]);

  // --- Verify Actions ---
  const handleLockGrasp = useCallback(
    async (hand: 'right' | 'left', prepS: number): Promise<boolean> =>
      runWithPrepCountdown(
        prepS,
        '锁定握持参考 (G0)',
        `请用${hand === 'left' ? '左手' : '右手'}握紧物体保持不动，滴声后自由转动手腕`,
        async () => {
          try {
            setGraspHistory([]);
            await api.lockVerifyGrasp(hand);
            pushToast('info', '已锁定握持参考', '请自由转动手腕，观察 3D 视口两套坐标轴是否同步。');
            return true;
          } catch (err) {
            pushToast('error', '锁定握持参考失败', err instanceof Error ? err.message : String(err));
            return false;
          }
        }
      ),
    [pushToast, runWithPrepCountdown]
  );

  const handleResetGrasp = useCallback(async () => {
    try {
      setGraspHistory([]);
      await api.resetVerifyGrasp();
    } catch (err) {
      pushToast('error', '重置锁存失败', err instanceof Error ? err.message : String(err));
    }
  }, [pushToast]);

  const handleApproveAndEnterRecord = useCallback(async () => {
    try {
      await api.approveVerify(true);
      // Belt-and-suspenders: ensure temporary rigid-grasp lock is always released on approve
      if (verify.locked) {
        setGraspHistory([]);
        await api.resetVerifyGrasp().catch(() => {});
      }
      await refreshCalibration();
      setStage('record');
      pushToast('success', '对齐已确认并释放手部锁定', '请在 4.1 设定本条物体初始位置后开始录制。');
    } catch (err) {
      pushToast('error', '确认对齐失败', err instanceof Error ? err.message : String(err));
    }
  }, [pushToast, refreshCalibration, verify.locked]);

  // --- Recording Actions ---
  const handleStartRecord = useCallback(async () => {
    await runWithPrepCountdown(
      recordConfig.prepSeconds,
      '准备开始录制',
      recordConfig.enableLiveInfer
        ? '请就位并保持起始静止姿态（将以第 1 帧初始化实时 AI 推理）'
        : '请就位并保持起始静止姿态，听到滴声后开始动作',
      async () => {
        setRecordBusy(true);
        try {
          setMode('live');
          setPlaying(false);
          const res = await api.startRecording({
            seq_name: recordConfig.seqName.trim() || 'take_001',
            human_imu_source: recordConfig.humanImuSource,
            acc_filter_mode: recordConfig.accFilterMode,
            apply_lever_arm: recordConfig.applyLeverArm,
            enable_live_infer: recordConfig.enableLiveInfer,
          });
          if (recordConfig.enableLiveInfer) {
            setLayers((prev) => ({ ...prev, imuhoiPred: true }));
          }
          if (res.live_infer && typeof res.live_infer === 'object') {
            setLiveInfer(res.live_infer as LiveInferState);
          }
          pushToast(
            'info',
            recordConfig.enableLiveInfer ? '开始录制（已同步启动实时 AI 推理）' : '开始录制',
            recordConfig.seqName.trim() || 'take_001'
          );
          return true;
        } catch (err) {
          pushToast('error', '启动录制失败', err instanceof Error ? err.message : String(err));
          return false;
        } finally {
          setRecordBusy(false);
        }
      },
      { playDoneSound: false }
    );
  }, [pushToast, recordConfig, runWithPrepCountdown]);

  const handleStopRecord = useCallback(async () => {
    setRecordBusy(true);
    try {
      const res = await api.stopRecording();
      // Immediately clear live inference hologram & rolling trail on recording stop
      if (liveFrameRef.current) {
        liveFrameRef.current = {
          ...liveFrameRef.current,
          recording: { ...liveFrameRef.current.recording, active: false },
          live_infer: {
            ...DEFAULT_LIVE_INFER,
            status: recordConfig.enableLiveInfer ? 'armed' : 'idle',
          },
        };
      }
      setLiveInfer({
        ...DEFAULT_LIVE_INFER,
        status: recordConfig.enableLiveInfer ? 'armed' : 'idle',
      });

      const exportedPath = extractExportPath(res);
      if (typeof res.export_error === 'string' && res.export_error.length > 0) {
        playErrorBeep();
        pushToast('warning', '原始数据已保存（自动转 .pt 异常）', res.export_error);
      } else {
        playDoneChime();
        pushToast(
          'success',
          '录制完成并已自动转 .pt',
          exportedPath ?? '导出成功',
          exportedPath ?? undefined
        );
      }
      setRecordConfig((prev) => ({
        ...prev,
        seqName: incrementSeqName(prev.seqName || 'take_001'),
      }));
      await refreshSessions();
    } catch (err) {
      playErrorBeep();
      pushToast('error', '停止录制失败', err instanceof Error ? err.message : String(err));
    } finally {
      setRecordBusy(false);
    }
  }, [pushToast, recordConfig.enableLiveInfer, refreshSessions]);

  const handleToggleRecord = useCallback(() => {
    if (recording.active) {
      void handleStopRecord();
    } else {
      void handleStartRecord();
    }
  }, [recording.active, handleStartRecord, handleStopRecord]);

  // --- Sessions, Playback, Crop & Inference ---
  const handleInspectPlayback = useCallback(
    async (takeId: string, ptFile?: string, inferFile?: string | null) => {
      try {
        const bundle = await api.getPlaybackBundle(takeId, ptFile, inferFile);
        const resolvedPt = ptFile ?? bundle.pt_file ?? `${takeId}.pt`;
        const resolvedInfer = inferFile ?? bundle.infer_file ?? null;
        setPlaybackBundle(bundle);
        setPlaybackMeta({ takeId, ptFile: resolvedPt, inferFile: resolvedInfer });
        playbackFrameRef.current = 0;
        setPlaybackFrame(0);
        setMode('playback');
        setPlaying(true);
        if (bundle.pred_human || bundle.pred_obj_trans) {
          setLayers((prev) => ({ ...prev, imuhoiPred: true }));
        }
      } catch (err) {
        pushToast('error', '加载回放失败', err instanceof Error ? err.message : String(err));
      }
    },
    [pushToast]
  );

  const handleReexportSession = useCallback(
    async (takeId: string) => {
      try {
        const res = await api.reexportSession(takeId, {
          human_imu_source: recordConfig.humanImuSource,
          acc_filter_mode: recordConfig.accFilterMode,
          apply_lever_arm: recordConfig.applyLeverArm,
        });
        const exportedPath = extractExportPath(res);
        pushToast(
          'success',
          '已重新导出 .pt',
          exportedPath ?? takeId,
          exportedPath ?? undefined
        );
        await refreshSessions();
      } catch (err) {
        pushToast('error', '重新导出失败', err instanceof Error ? err.message : String(err));
      }
    },
    [pushToast, recordConfig, refreshSessions]
  );

  const handleRunInference = useCallback(
    async (takeId: string, ptFile: string) => {
      const key = `${takeId}::${ptFile}`;
      try {
        const { job_id } = await api.startInference(takeId, ptFile);
        setActiveInferJobs((prev) => ({
          ...prev,
          [key]: {
            job_id,
            take_id: takeId,
            pt_file: ptFile,
            status: 'queued',
            progress: 0.05,
            message: '正在排队运行 IMUHOI++ 推理...',
          },
        }));

        const poll = async () => {
          try {
            const st = await api.getJobStatus(job_id);
            setActiveInferJobs((prev) => ({ ...prev, [key]: st }));
            if (st.status === 'done') {
              pushToast(
                'success',
                'IMUHOI++ AI 推理完成',
                st.infer_file ?? '可在 3D 回放中查看 AI 叠加效果。'
              );
              await refreshSessions();
              const activeMeta = playbackMetaRef.current;
              if (
                modeRef.current === 'playback' &&
                activeMeta &&
                activeMeta.takeId === takeId &&
                activeMeta.ptFile === ptFile
              ) {
                await handleInspectPlayback(takeId, ptFile, st.infer_file ?? null);
              }
            } else if (st.status === 'error') {
              pushToast('error', 'AI 推理失败', st.error ?? st.message);
            } else {
              window.setTimeout(() => void poll(), 700);
            }
          } catch {
            window.setTimeout(() => void poll(), 1200);
          }
        };
        window.setTimeout(() => void poll(), 500);
      } catch (err) {
        pushToast('error', '无法启动 AI 推理', err instanceof Error ? err.message : String(err));
      }
    },
    [handleInspectPlayback, pushToast, refreshSessions]
  );

  const handleCheckCropStart = useCallback(
    async (startFrame: number): Promise<CropCheckResult | null> => {
      if (!playbackMeta) return null;
      return api.checkCropStart(playbackMeta.takeId, playbackMeta.ptFile, startFrame);
    },
    [playbackMeta]
  );

  const handleExportCrop = useCallback(
    async (startFrame: number, endFrame: number) => {
      if (!playbackMeta) return;
      try {
        const res = await api.cropSession(playbackMeta.takeId, {
          source_pt: playbackMeta.ptFile,
          start_frame: startFrame,
          end_frame: endFrame,
          reanchor_mode: 'auto',
        });
        const croppedPath = extractExportPath(res);
        pushToast(
          'success',
          '裁剪片段已导出 .pt',
          croppedPath ?? `帧范围 [${startFrame}..${endFrame}]`,
          croppedPath ?? undefined
        );
        await refreshSessions();
      } catch (err) {
        pushToast('error', '导出裁剪失败', err instanceof Error ? err.message : String(err));
      }
    },
    [playbackMeta, pushToast, refreshSessions]
  );

  const handleDeleteSession = useCallback(
    async (takeId: string) => {
      try {
        await api.deleteSession(takeId);
        if (playbackMetaRef.current?.takeId === takeId) {
          setPlaying(false);
          setMode('live');
          setPlaybackBundle(null);
          setPlaybackMeta(null);
        }
        pushToast('info', '已删除采集记录', takeId);
        await refreshSessions();
      } catch (err) {
        pushToast('error', '删除采集失败', err instanceof Error ? err.message : String(err));
      }
    },
    [pushToast, refreshSessions]
  );

  const handleDeleteSessionExport = useCallback(
    async (takeId: string, filename: string) => {
      try {
        await api.deleteSessionExport(takeId, filename);
        if (
          playbackMetaRef.current?.takeId === takeId &&
          playbackMetaRef.current?.ptFile === filename
        ) {
          setPlaying(false);
          setMode('live');
          setPlaybackBundle(null);
          setPlaybackMeta(null);
        }
        pushToast('info', '已删除导出文件', filename);
        await refreshSessions();
      } catch (err) {
        pushToast('error', '删除导出文件失败', err instanceof Error ? err.message : String(err));
      }
    },
    [pushToast, refreshSessions]
  );

  // --- Real-Time Streaming IMUHOI++ Inference (Preload on Toggle, Runs Strictly During Recording!) ---
  const handleToggleEnableLiveInfer = useCallback(
    async (enabled: boolean) => {
      setRecordConfig((prev) => ({
        ...prev,
        enableLiveInfer: enabled,
        // Give solo operator a clean default 3s prep countdown when enabling live infer from 0s
        prepSeconds: enabled && prev.prepSeconds === 0 ? 3 : prev.prepSeconds,
      }));
      if (!enabled) return;

      setLayers((prev) => ({ ...prev, imuhoiPred: true }));
      setLiveInferBusy(true);
      setLiveInfer((prev) => ({
        ...prev,
        status: prev.status === 'armed' ? 'armed' : 'loading',
        error: null,
      }));
      try {
        const res = await api.preloadLiveInfer();
        if (res.live_infer) setLiveInfer(res.live_infer);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setLiveInfer((prev) => ({ ...prev, status: 'error', error: msg }));
        pushToast('error', '预加载实时推理模型失败', msg);
      } finally {
        setLiveInferBusy(false);
      }
    },
    [pushToast]
  );

  const handleResetLiveInfer = useCallback(async () => {
    setLiveInferBusy(true);
    try {
      const res = await api.resetLiveInfer();
      if (res.live_infer) setLiveInfer(res.live_infer);
      pushToast('info', '已重置实时推理初值', '已使用当前姿态与物体初始位置重新对齐 t=0。');
    } catch (err) {
      pushToast('error', '重置初值失败', err instanceof Error ? err.message : String(err));
    } finally {
      setLiveInferBusy(false);
    }
  }, [pushToast]);

  const handleShutdownServer = useCallback(
    async (force: boolean) => {
      setShutdownBusy(true);
      try {
        await api.shutdownServer(force);
        pushToast('info', '已发送停止指令，后端与传感器中继正在关闭');
      } catch (err) {
        pushToast('error', '停止后端失败', err instanceof Error ? err.message : String(err));
      } finally {
        setShutdownBusy(false);
      }
    },
    [pushToast]
  );

  const handleSeek = useCallback(
    (frame: number) => {
      const maxF = playbackBundle ? Math.max(0, playbackBundle.num_frames - 1) : 0;
      const clamped = Math.max(0, Math.min(maxF, Math.round(frame)));
      playbackFrameRef.current = clamped;
      setPlaybackFrame(clamped);
    },
    [playbackBundle]
  );

  const handleStep = useCallback(
    (delta: number) => {
      setPlaying(false);
      handleSeek(playbackFrameRef.current + delta);
    },
    [handleSeek]
  );

  const activePlaybackKey =
    mode === 'playback' && playbackMeta
      ? `${playbackMeta.takeId}::${playbackMeta.ptFile}`
      : null;

  const currentPlaybackInferJob = activePlaybackKey
    ? activeInferJobs[activePlaybackKey] ?? null
    : null;

  const activeMeshPath = liveObject.mesh_path ?? calibration.mesh_path ?? null;
  const activeMeshScale = liveObject.mesh_scale ?? calibration.mesh_scale ?? 1.0;

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#090C11] text-slate-100">
      {/* Ultra-Clean Top Command Bar */}
      <TopBar
        stage={stage}
        onSelectStage={handleSelectStage}
        onNextStage={handleNextStage}
        health={health}
        wsState={wsState}
        calibration={calibration}
        recording={recording}
        onToggleRecord={handleToggleRecord}
        recordBusy={recordBusy || prepActive}
        alertsOpen={alertsOpen}
        onToggleAlerts={() => setAlertsOpen((v) => !v)}
        verifyAllPass={verify.all_pass}
        onShutdownServer={handleShutdownServer}
        shutdownBusy={shutdownBusy}
      />

      {/* CRITICAL Banner 1: Backend Offline */}
      {!backendOnline && (
        <div className="z-20 flex shrink-0 flex-wrap items-center justify-center gap-3 border-b border-rose-500/40 bg-rose-950/90 px-4 py-2 text-xs text-rose-100">
          <div className="flex items-center gap-2 font-semibold">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
            <span>
              未连接到后端服务 — 请运行{' '}
              <code className="rounded bg-black/40 px-1.5 py-0.5 font-mono text-amber-200">
                wsl bash demo/launch.sh
              </code>{' '}
              启动服务
            </span>
          </div>
          <button
            type="button"
            onClick={() => {
              void navigator.clipboard?.writeText('wsl bash demo/launch.sh');
              setCopiedLaunchCmd(true);
              window.setTimeout(() => setCopiedLaunchCmd(false), 1500);
            }}
            className="inline-flex items-center gap-1 rounded-md border border-white/15 bg-white/10 px-2 py-0.5 text-[11px] font-medium text-white hover:bg-white/20"
          >
            {copiedLaunchCmd ? (
              <>
                <Check className="h-3 w-3 text-emerald-300" />
                已复制命令
              </>
            ) : (
              <>
                <Copy className="h-3 w-3" />
                复制启动命令
              </>
            )}
          </button>
        </div>
      )}

      {/* CRITICAL Banner 2: Strictly Single-Row Unmistakable Mock Demo Strip */}
      {backendOnline && health.mock.enabled && (
        <div className="relative z-30 flex h-10 shrink-0 flex-nowrap items-center justify-between gap-3 border-b border-violet-400/35 bg-gradient-to-r from-violet-950/95 via-[#1a1530]/96 to-amber-950/90 px-4 text-xs">
          <div className="flex min-w-0 items-center gap-2 font-semibold text-violet-100">
            <Sparkles className="h-3.5 w-3.5 shrink-0 text-amber-400" />
            <span className="truncate">模拟演示模式（非真实传感器）</span>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            {/* Compact "触发动作 ▾" Dropdown */}
            <div ref={mockActionMenuRef} className="relative">
              <button
                type="button"
                onClick={() => setMockActionMenuOpen((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-violet-400/45 bg-black/35 px-2.5 py-1 text-[11px] font-semibold text-violet-100 transition hover:bg-violet-500/25"
              >
                <Zap className="h-3 w-3 text-amber-300" />
                <span>
                  触发动作：
                  {MOCK_BANNER_ACTIONS.find((a) => a.id === health.mock.active_action)?.label ??
                    health.mock.active_action}
                </span>
                <ChevronDown
                  className={`h-3 w-3 transition-transform ${
                    mockActionMenuOpen ? 'rotate-180' : ''
                  }`}
                />
              </button>

              {mockActionMenuOpen && (
                <div className="absolute right-0 top-9 z-50 w-44 rounded-xl border border-violet-400/40 bg-[#0D121B]/96 p-1.5 shadow-2xl backdrop-blur-xl ring-1 ring-white/10">
                  {MOCK_BANNER_ACTIONS.map((act) => {
                    const active = health.mock.active_action === act.id;
                    return (
                      <button
                        key={act.id}
                        type="button"
                        onClick={() => {
                          void handleTriggerMockAction(act.id);
                          setMockActionMenuOpen(false);
                        }}
                        className={`flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-xs font-medium transition ${
                          active
                            ? 'bg-violet-500/25 text-violet-100 ring-1 ring-violet-400/45'
                            : 'text-slate-200 hover:bg-white/10'
                        }`}
                      >
                        <span>{act.label}</span>
                        {active && <Check className="h-3 w-3 text-violet-300" />}
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            <button
              type="button"
              disabled={mockBusy || simSwitchDisabled}
              title={
                simSwitchDisabled
                  ? '录制或校准进行中，无法切回真实硬件'
                  : '关闭模拟器并恢复真实传感器接收'
              }
              onClick={() => void handleToggleMock(false)}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-amber-400/55 bg-amber-500/20 px-2.5 py-1 text-[11px] font-bold text-amber-100 transition hover:bg-amber-500/30 disabled:opacity-45 disabled:cursor-not-allowed"
            >
              <LogOut className="h-3 w-3" />
              <span>退出模拟，切回真实硬件</span>
            </button>
          </div>
        </div>
      )}

      {/* Alerts & Diagnostics Popover */}
      <AlertsDrawer
        open={alertsOpen}
        onClose={() => setAlertsOpen(false)}
        health={health}
        wsState={wsState}
        onEnableMock={() => void handleToggleMock(true)}
        simSwitchDisabled={simSwitchDisabled}
      />

      {/* Main Studio Body */}
      <div className="relative flex min-h-0 flex-1 overflow-hidden">
        {/* Left/Center: 3D Viewport + Bottom Timeline Bar */}
        <div className="relative flex min-w-0 flex-1 flex-col overflow-hidden">
          <div className="relative min-h-0 flex-1">
            <StudioViewport
              template={template}
              liveFrameRef={liveFrameRef}
              mode={mode}
              playbackBundle={playbackBundle}
              playbackFrameRef={playbackFrameRef}
              layers={layers}
              onToggleLayer={handleToggleLayer}
              calJob={calJob}
              prepCountdown={prepCountdown}
              audioMuted={audioMuted}
              onToggleAudioMuted={toggleAudioMuted}
              onCancelPrepCountdown={cancelPrepCountdown}
              liveInferActive={backendOnline && recording.active && liveInfer.active}
              liveInferHasObjPred={Boolean(liveInfer.pred_obj_pos)}
              alignGtDelayed={alignGtDelayed}
              posSource={backendOnline ? liveObject.pos_source : 'unknown'}
              objectTelemetry={
                mode === 'playback'
                  ? {
                      present: Boolean(playbackBundle?.obj_rot_xyzw?.length),
                      gravityG: null,
                      accWorld: [0, 0, 0],
                      omegaWorld: [0, 0, 0],
                      accNormOverride:
                        playbackBundle?.waveforms?.obj_acc?.[playbackFrame] ?? 0,
                      omegaNormOverride: null,
                      quatXyzw: playbackBundle?.obj_rot_xyzw?.[playbackFrame]
                        ? ([
                            playbackBundle.obj_rot_xyzw[playbackFrame][0],
                            playbackBundle.obj_rot_xyzw[playbackFrame][1],
                            playbackBundle.obj_rot_xyzw[playbackFrame][2],
                            playbackBundle.obj_rot_xyzw[playbackFrame][3],
                          ] as [number, number, number, number])
                        : [0, 0, 0, 1],
                      verifyLocked: false,
                      verifyHand: 'right',
                      graspErrDeg: null,
                    }
                  : {
                      present: backendOnline && (health.tb100.connected || health.mock.enabled),
                      gravityG: liveObject.gravity_g ?? 1.0,
                      accWorld: liveObject.acc_world ?? [0, 0, 0],
                      omegaWorld: liveObject.omega_world ?? [0, 0, 0],
                      quatXyzw: liveObject.quat_xyzw ?? [0, 0, 0, 1],
                      verifyLocked: backendOnline && verify.locked,
                      verifyHand: verify.hand,
                      graspErrDeg: backendOnline ? verify.grasp_err_deg : null,
                    }
              }
              playbackLabel={playbackMeta?.ptFile ?? null}
              activeMeshPath={activeMeshPath}
              activeMeshScale={activeMeshScale}
            />

            {!dockOpen && (
              <button
                type="button"
                onClick={() => setDockOpen(true)}
                title="展开右侧操作面板"
                className="glass-pill absolute right-3.5 top-16 z-20 flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/20"
              >
                <PanelRightOpen className="h-4 w-4" />
                操作面板
              </button>
            )}

            {mode === 'live' && playbackBundle && playbackMeta && (
              <button
                type="button"
                onClick={() => setMode('playback')}
                className="glass-pill absolute bottom-3.5 left-44 z-20 flex items-center gap-1.5 rounded-lg border-violet-400/40 px-2.5 py-1 text-xs font-semibold text-violet-200 hover:bg-violet-500/20"
              >
                <span>返回回放：{playbackMeta.ptFile}</span>
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          {mode === 'playback' && playbackBundle && playbackMeta && (
            <TimelineBar
              bundle={playbackBundle}
              takeId={playbackMeta.takeId}
              ptFile={playbackMeta.ptFile}
              currentFrame={playbackFrame}
              playing={playing}
              speed={playbackSpeed}
              loop={playbackLoop}
              aiOverlayVisible={layers.imuhoiPred}
              onTogglePlay={() => setPlaying((p) => !p)}
              onSeek={handleSeek}
              onStep={handleStep}
              onChangeSpeed={setPlaybackSpeed}
              onToggleLoop={() => setPlaybackLoop((l) => !l)}
              onReturnToLive={() => {
                setPlaying(false);
                setMode('live');
              }}
              onToggleAiOverlay={() => handleToggleLayer('imuhoiPred')}
              onRunInference={() =>
                handleRunInference(playbackMeta.takeId, playbackMeta.ptFile)
              }
              inferJob={currentPlaybackInferJob}
              inferenceAvailable={inferenceAvailable}
              onCheckCropStart={handleCheckCropStart}
              onExportCrop={handleExportCrop}
            />
          )}
        </div>

        {/* Guided Right Inspector Dock (372px) */}
        {dockOpen && (
          <aside className="glass-panel relative z-20 flex w-[372px] shrink-0 flex-col border-y-0 border-r-0">
            <div className="flex items-center justify-between border-b border-white/[0.08] px-4 py-3">
              <div>
                <div className="text-[11px] font-bold text-cyan-400">
                  {stage === 'connect'
                    ? '第 1 步 · 连接传感器'
                    : stage === 'calibrate'
                    ? '第 2 步 · 校准坐标系'
                    : stage === 'verify'
                    ? '第 3 步 · 坐标系对齐确认'
                    : '第 4 步 · 设初始位置与录制'}
                </div>
                <div className="mt-0.5 text-[11px] text-slate-400">
                  {stage === 'connect'
                    ? '接入人体 Xsens、物体 TB100 并选择物体模型'
                    : stage === 'calibrate'
                    ? '依次完成人体姿态与物体坐标系对齐'
                    : stage === 'verify'
                    ? '趁物体还在手里验证同步，确认后自动释放锁定'
                    : '先锁定本条物体初始位置，再开始录制与回放裁剪'}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setDockOpen(false)}
                title="收起操作面板"
                className="rounded-lg p-1.5 text-slate-400 hover:bg-white/10 hover:text-slate-100"
              >
                <PanelRightClose className="h-4 w-4" />
              </button>
            </div>

            <div className="min-h-0 flex-1 overflow-y-auto px-3.5 pt-3">
              {stage === 'connect' && (
                <ConnectPanel
                  backendOnline={backendOnline}
                  health={health}
                  wslEth0Ip={wslEth0Ip}
                  udpPort={udpPort}
                  relayPort={relayPort}
                  webSerialState={webSerialState}
                  onConnectWebSerial={(baud) => void webSerialRef.current?.connect(baud)}
                  onDisconnectWebSerial={() => void webSerialRef.current?.disconnect()}
                  onConnectDirectSerial={handleConnectDirectSerial}
                  onDisconnectDirectSerial={handleDisconnectDirectSerial}
                  meshes={meshes}
                  calibration={calibration}
                  onSelectMesh={handleSelectMesh}
                  onUploadMesh={handleUploadMesh}
                  onToggleMock={(en) => handleToggleMock(en)}
                  simSwitchDisabled={simSwitchDisabled}
                  onGoToCalibrate={() => handleSelectStage('calibrate')}
                />
              )}

              {stage === 'calibrate' && (
                <CalibratePanel
                  backendOnline={backendOnline}
                  prepActive={prepActive}
                  calibration={calibration}
                  calJob={calJob}
                  liveObject={liveObject}
                  profiles={profiles}
                  onLoadProfile={handleLoadProfile}
                  onSaveProfile={handleSaveCurrentProfile}
                  onDeleteProfile={handleDeleteProfile}
                  onCalibrateHuman={handleCalibrateHuman}
                  onCalibrateWorldGyro={handleCalibrateWorldGyro}
                  onCalibrateWorldStatic={handleCalibrateWorldStatic}
                  onCalibrateObjectLevel={handleCalibrateObjectLevel}
                  onCalibrateObject2Pose={handleCalibrateObject2Pose}
                  onUpdateExtrinsic={handleUpdateExtrinsic}
                  onResetCalibration={handleResetCalibration}
                  onGoToVerify={() => handleSelectStage('verify')}
                />
              )}

              {stage === 'verify' && (
                <VerifyPanel
                  backendOnline={backendOnline}
                  prepActive={prepActive}
                  verify={verify}
                  graspHistory={graspHistory}
                  onLockGrasp={handleLockGrasp}
                  onResetGrasp={handleResetGrasp}
                  onApproveAndEnterRecord={handleApproveAndEnterRecord}
                />
              )}

              {stage === 'record' && (
                <RecordPanel
                  backendOnline={backendOnline}
                  prepActive={prepActive}
                  calibration={calibration}
                  onProbeDock={handleProbeDock}
                  onConfirmObjectInit={handleConfirmObjectInit}
                  config={recordConfig}
                  onChangeConfig={setRecordConfig}
                  recording={recording}
                  recordBusy={recordBusy}
                  onStartRecord={handleStartRecord}
                  onStopRecord={handleStopRecord}
                  imu6={imu6}
                  tbAccHistory={tbAccHistory}
                  sessions={sessions}
                  sessionsLoading={sessionsLoading}
                  onRefreshSessions={refreshSessions}
                  activePlaybackKey={activePlaybackKey}
                  onInspectPlayback={handleInspectPlayback}
                  onReexportSession={handleReexportSession}
                  onRunInference={handleRunInference}
                  onDeleteSession={handleDeleteSession}
                  onDeleteSessionExport={handleDeleteSessionExport}
                  activeInferJobs={activeInferJobs}
                  inferenceAvailable={inferenceAvailable}
                  liveInfer={liveInfer}
                  liveInferBusy={liveInferBusy}
                  alignGtDelayed={alignGtDelayed}
                  onToggleAlignGtDelayed={() => setAlignGtDelayed((v) => !v)}
                  onToggleEnableLiveInfer={handleToggleEnableLiveInfer}
                  onResetLiveInfer={handleResetLiveInfer}
                />
              )}
            </div>
          </aside>
        )}
      </div>

      {/* Top-Center Toast Notifications */}
      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
};

export default App;
