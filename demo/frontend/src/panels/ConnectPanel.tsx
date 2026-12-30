import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Box,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Play,
  Radio,
  Upload,
  Usb,
} from 'lucide-react';
import type {
  CalibrationState,
  MeshInfo,
  SensorHealth,
} from '../types/protocol';
import {
  IMU6_SLOT_LABELS,
  XSENS_17_LABELS_ZH,
  XSENS_17_SPARSE6_MASK,
} from '../types/protocol';
import type { WebSerialBridgeState } from '../net/webSerialTb100';

export interface ConnectPanelProps {
  backendOnline: boolean;
  health: SensorHealth;
  wslEth0Ip: string;
  udpPort: number;
  relayPort: number;
  webSerialState: WebSerialBridgeState;
  onConnectWebSerial: (baudRate: number) => void;
  onDisconnectWebSerial: () => void;
  onConnectDirectSerial: (port: string, baud: number) => Promise<void>;
  onDisconnectDirectSerial: () => Promise<void>;
  meshes: MeshInfo[];
  calibration: CalibrationState;
  onSelectMesh: (meshPath: string | null, scale: number) => Promise<void>;
  onUploadMesh: (file: File) => Promise<void>;
  onToggleMock: (enabled: boolean) => Promise<void>;
  simSwitchDisabled: boolean;
  onGoToCalibrate: () => void;
}

export const ConnectPanel: React.FC<ConnectPanelProps> = ({
  backendOnline,
  health,
  wslEth0Ip,
  udpPort,
  relayPort,
  webSerialState,
  onConnectWebSerial,
  onDisconnectWebSerial,
  onConnectDirectSerial,
  onDisconnectDirectSerial,
  meshes,
  calibration,
  onSelectMesh,
  onUploadMesh,
  onToggleMock,
  simSwitchDisabled,
  onGoToCalibrate,
}) => {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [webSerialBaud, setWebSerialBaud] = useState(115200);
  const [showGt11, setShowGt11] = useState(false);
  const [showTbAdvanced, setShowTbAdvanced] = useState(false);
  const [directPort, setDirectPort] = useState('/dev/ttyUSB0');
  const [directBaud, setDirectBaud] = useState(115200);
  const [serialBusy, setSerialBusy] = useState(false);
  const [meshScaleInput, setMeshScaleInput] = useState<string>(
    String(calibration.mesh_scale ?? 1.0)
  );
  const [uploadingMesh, setUploadingMesh] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (
      typeof calibration.mesh_scale === 'number' &&
      Number.isFinite(calibration.mesh_scale)
    ) {
      setMeshScaleInput(String(calibration.mesh_scale));
    }
  }, [calibration.mesh_scale]);

  const copyText = (key: string, text: string) => {
    void navigator.clipboard?.writeText(text);
    setCopiedKey(key);
    window.setTimeout(() => setCopiedKey((prev) => (prev === key ? null : prev)), 1500);
  };

  const isMock = backendOnline && health.mock.enabled;
  const xsensConnected = backendOnline && health.xsens_pose.connected;
  const trackersConnected = backendOnline && health.xsens_trackers.connected;
  const tbConnected = backendOnline && health.tb100.connected;
  const imu6Present = backendOnline
    ? health.xsens_trackers.imu6_present
    : [false, false, false, false, false, false];
  const imu6Count = imu6Present.filter(Boolean).length;

  const full17Present =
    backendOnline &&
    Array.isArray(health.xsens_trackers.full17_present) &&
    health.xsens_trackers.full17_present.length >= 17
      ? health.xsens_trackers.full17_present
      : Array.from({ length: 17 }, () => false);
  const full17Count =
    backendOnline && typeof health.xsens_trackers.full17_count === 'number'
      ? health.xsens_trackers.full17_count
      : full17Present.filter(Boolean).length;

  // Remaining 11 non-sparse-6 full-body GT trackers
  const gt11Items = XSENS_17_LABELS_ZH.map((label, idx) => ({
    idx,
    label,
    present: Boolean(full17Present[idx]),
    isSparse6: XSENS_17_SPARSE6_MASK[idx],
  })).filter((item) => !item.isSparse6);
  const gt11Missing = gt11Items.filter((item) => !item.present);

  // Auto-expand the 11 GT trackers list whenever any GT tracker drops while MXTP23 is streaming
  useEffect(() => {
    if (trackersConnected && gt11Missing.length > 0) {
      setShowGt11(true);
    }
  }, [trackersConnected, gt11Missing.length]);

  // Auto-expand the Windows relay / serial settings when Web Serial fails to open (e.g. Bluetooth HC-05)
  useEffect(() => {
    if (webSerialState.error && webSerialState.error.includes('win_sensor_relay.ps1')) {
      setShowTbAdvanced(true);
    }
  }, [webSerialState.error]);

  const mxtp23Missing = xsensConnected && !trackersConnected;
  const missingSlots = IMU6_SLOT_LABELS.filter((_, i) => !imu6Present[i]);

  const relayCmd = `.\\demo\\scripts\\win_sensor_relay.ps1 -ComPort AUTO -UdpPort ${udpPort} -WslPort ${relayPort}`;
  const xsensAddr = `${wslEth0Ip || '127.0.0.1'}:${udpPort}`;
  const activeMeshPath = calibration.mesh_path ?? '';

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadingMesh(true);
    try {
      await onUploadMesh(file);
    } finally {
      setUploadingMesh(false);
      e.target.value = '';
    }
  };

  return (
    <div className="space-y-3 pb-4">
      {/* Single Clear Warning Box for Missing MXTP23, Missing Sparse-6, or Missing GT-11 */}
      {backendOnline &&
        (mxtp23Missing ||
          (trackersConnected && (imu6Count < 6 || gt11Missing.length > 0))) && (
          <div
            className={`rounded-xl border p-3 text-xs ${
              mxtp23Missing || imu6Count < 6
                ? 'border-rose-500/45 bg-rose-500/12 text-rose-100'
                : 'border-amber-500/45 bg-amber-500/12 text-amber-100'
            }`}
          >
            <div className="flex items-start gap-2">
              <AlertTriangle
                className={`mt-0.5 h-4 w-4 shrink-0 ${
                  mxtp23Missing || imu6Count < 6 ? 'text-rose-400' : 'text-amber-400'
                }`}
              />
              <div className="min-w-0 space-y-1">
                {mxtp23Missing ? (
                  <>
                    <div className="font-bold text-rose-200">
                      未检测到 17 颗 MTw 追踪器数据流 (MXTP23)
                    </div>
                    <div className="text-[11px] text-rose-200/85 leading-relaxed">
                      请在 Xsens MVN Network Streamer 中同时勾选{' '}
                      <strong>Quaternion</strong> 与 <strong>Motion Tracker Kinematics</strong>。
                    </div>
                  </>
                ) : (
                  <>
                    {imu6Count < 6 && (
                      <div>
                        <div className="font-bold text-rose-200">
                          缺少 {6 - imu6Count} 颗核心稀疏输入 IMU：{missingSlots.join('、')}
                        </div>
                        <div className="text-[11px] text-rose-200/85">
                          请检查对应 MTw 电量与绑带连接后再校准。
                        </div>
                      </div>
                    )}
                    {gt11Missing.length > 0 && (
                      <div>
                        <div className="font-bold text-amber-200">
                          缺少 {gt11Missing.length} 颗全身真值追踪器：
                          {gt11Missing.map((x) => x.label).join('、')}
                        </div>
                        <div className="text-[11px] text-amber-200/85">
                          全身真值可能受影响，建议补齐全部 17 颗 MTw 后再采集。
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>
          </div>
        )}

      {/* Card 1: 人体 Xsens (Full 17 Trackers = 6 Core Sparse + 11 GT) */}
      <section className="glass-card rounded-xl p-3.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Radio
              className={`h-4 w-4 ${
                !xsensConnected
                  ? 'text-slate-500'
                  : isMock
                  ? 'text-violet-400'
                  : imu6Count === 6 && full17Count === 17
                  ? 'text-emerald-400'
                  : 'text-amber-400'
              }`}
            />
            <h3 className="text-xs font-bold text-slate-100">人体 Xsens</h3>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="font-mono text-[11px] text-slate-400 tabular-nums">
              {xsensConnected ? `${health.xsens_pose.hz.toFixed(0)} Hz` : '0 Hz'}
            </span>
            <span
              className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold tabular-nums ${
                !xsensConnected
                  ? 'bg-slate-800 text-slate-400'
                  : isMock
                  ? full17Count === 17
                    ? 'border border-violet-400/40 bg-violet-500/20 text-violet-200'
                    : 'border border-amber-500/45 bg-amber-500/15 text-amber-200'
                  : imu6Count === 6 && full17Count === 17
                  ? 'border border-emerald-500/35 bg-emerald-500/15 text-emerald-300'
                  : imu6Count < 6
                  ? 'border border-rose-500/40 bg-rose-500/15 text-rose-200'
                  : 'border border-amber-500/45 bg-amber-500/15 text-amber-200'
              }`}
            >
              {!xsensConnected
                ? '0/17 未连接'
                : isMock
                ? `模拟 ${full17Count}/17`
                : full17Count === 17
                ? '17/17 已连接'
                : `${full17Count}/17 缺追踪器`}
            </span>
          </div>
        </div>

        {/* Always-Visible Row: 6 Core Sparse IMUHOI Input Trackers */}
        <div className="mt-2.5 flex items-center justify-between text-[10px] text-slate-400">
          <span>6 稀疏输入（核心模型输入）</span>
          <span className="font-mono tabular-nums text-slate-400">{imu6Count}/6</span>
        </div>
        <div className="mt-1.5 grid grid-cols-6 gap-1">
          {IMU6_SLOT_LABELS.map((slot, idx) => {
            const present = Boolean(imu6Present[idx]);
            const dotClass = !xsensConnected
              ? 'bg-slate-600'
              : present
              ? isMock
                ? 'bg-violet-400 shadow-[0_0_6px_#A78BFA]'
                : 'bg-emerald-400 shadow-[0_0_6px_#10B981]'
              : 'bg-rose-500 animate-pulse shadow-[0_0_6px_#F43F5E]';
            return (
              <div
                key={slot}
                className="flex flex-col items-center gap-1 rounded-lg border border-white/[0.06] bg-slate-950/60 py-1.5 px-0.5"
              >
                <span className={`h-2 w-2 rounded-full ${dotClass}`} />
                <span
                  className={`text-[10px] leading-none ${
                    !xsensConnected
                      ? 'text-slate-500'
                      : present
                      ? 'text-slate-200'
                      : 'text-rose-300 font-semibold'
                  }`}
                >
                  {slot}
                </span>
              </div>
            );
          })}
        </div>

        {/* Collapsible Remaining 11 Full-Body GT Trackers (Auto-Expands if Any Missing!) */}
        <div className="mt-2.5 border-t border-white/[0.06] pt-2">
          <button
            type="button"
            onClick={() => setShowGt11((v) => !v)}
            className="flex w-full items-center justify-between text-[11px] text-slate-400 hover:text-slate-200"
          >
            <span className="flex items-center gap-1">
              {showGt11 ? (
                <ChevronDown className="h-3.5 w-3.5" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" />
              )}
              <span>展开其余 11 颗全身真值追踪器</span>
            </span>
            <span
              className={`font-mono text-[10px] tabular-nums ${
                !xsensConnected
                  ? 'text-slate-500'
                  : gt11Missing.length === 0
                  ? isMock
                    ? 'text-violet-300'
                    : 'text-cyan-300'
                  : 'text-amber-400 font-semibold'
              }`}
            >
              {xsensConnected
                ? gt11Missing.length === 0
                  ? '11/11'
                  : `缺 ${gt11Missing.length} 颗`
                : '0/11'}
            </span>
          </button>

          {showGt11 && (
            <div className="mt-2 grid grid-cols-3 gap-1">
              {gt11Items.map((item) => {
                const dotClass = !xsensConnected
                  ? 'bg-slate-600'
                  : item.present
                  ? isMock
                    ? 'bg-violet-400'
                    : 'bg-cyan-400 shadow-[0_0_5px_#22D3EE]'
                  : 'bg-rose-500 animate-pulse';
                return (
                  <div
                    key={item.label}
                    className={`flex items-center gap-1.5 rounded-md border px-2 py-1 text-[10px] ${
                      !xsensConnected
                        ? 'border-white/[0.05] bg-slate-950/50 text-slate-500'
                        : item.present
                        ? 'border-white/[0.06] bg-slate-950/60 text-slate-200'
                        : 'border-rose-500/35 bg-rose-500/10 text-rose-200 font-semibold'
                    }`}
                  >
                    <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${dotClass}`} />
                    <span className="truncate">{item.label}</span>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Concise Setup Tip when Disconnected (or compact UDP target) */}
        {!xsensConnected && (
          <div className="mt-2.5 rounded-lg border border-white/10 bg-slate-950/70 p-2.5">
            <p className="text-[11px] text-slate-400 leading-relaxed">
              MVN Network Streamer 勾选 <span className="text-slate-200">Quaternion</span> 与{' '}
              <span className="text-slate-200">Motion Tracker Kinematics</span>，UDP 发送至：
            </p>
            <div className="mt-1.5 flex items-center justify-between gap-2">
              <code className="truncate font-mono text-xs text-cyan-300">{xsensAddr}</code>
              <button
                type="button"
                onClick={() => copyText('xsens', xsensAddr)}
                className="inline-flex shrink-0 items-center gap-1 rounded-md border border-white/10 bg-white/5 px-2 py-1 text-[11px] text-slate-200 hover:bg-white/10"
              >
                {copiedKey === 'xsens' ? (
                  <>
                    <Check className="h-3 w-3 text-emerald-400" />
                    已复制
                  </>
                ) : (
                  <>
                    <Copy className="h-3 w-3" />
                    复制地址
                  </>
                )}
              </button>
            </div>
          </div>
        )}
      </section>

      {/* Card 2: 物体 TB100 */}
      <section className="glass-card rounded-xl p-3.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Usb
              className={`h-4 w-4 ${
                !tbConnected
                  ? 'text-slate-500'
                  : isMock
                  ? 'text-violet-400'
                  : 'text-emerald-400'
              }`}
            />
            <h3 className="text-xs font-bold text-slate-100">物体 TB100</h3>
          </div>
          <div className="flex items-center gap-2">
            <span className="font-mono text-[11px] text-slate-400 tabular-nums">
              {tbConnected ? `${health.tb100.hz.toFixed(0)} Hz` : '0 Hz'}
            </span>
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                !tbConnected
                  ? 'bg-slate-800 text-slate-400'
                  : isMock
                  ? 'border border-violet-400/40 bg-violet-500/20 text-violet-200'
                  : 'border border-emerald-500/35 bg-emerald-500/15 text-emerald-300'
              }`}
            >
              {!tbConnected ? '未连接' : isMock ? '模拟数据' : '已连接'}
            </span>
          </div>
        </div>

        {/* Single Clear Primary Button: Browser Web Serial */}
        <div className="mt-3">
          {webSerialState.connected ? (
            <button
              type="button"
              onClick={onDisconnectWebSerial}
              className="w-full rounded-lg border border-rose-500/45 bg-rose-500/15 py-2 text-xs font-semibold text-rose-200 transition hover:bg-rose-500/25"
            >
              断开 USB 串口连接 (RTT {webSerialState.rttMs?.toFixed(1) ?? '—'}ms)
            </button>
          ) : (
            <button
              type="button"
              disabled={!backendOnline || !webSerialState.supported || webSerialState.connecting}
              onClick={() => onConnectWebSerial(webSerialBaud)}
              className="w-full rounded-lg border border-cyan-400/45 bg-cyan-500/15 py-2 text-xs font-semibold text-cyan-100 transition hover:bg-cyan-500/25 disabled:opacity-45 disabled:cursor-not-allowed"
            >
              {webSerialState.connecting
                ? '正在打开 USB 串口...'
                : webSerialState.supported
                ? '网页直连 USB 串口 (TB100)'
                : '当前浏览器不支持 Web Serial（请使用 Chrome / Edge）'}
            </button>
          )}
          {webSerialState.error && (
            <div className="mt-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-2.5 py-2 text-[11px] text-rose-200 leading-relaxed">
              {webSerialState.error}
            </div>
          )}
          <p className="mt-1.5 text-[10px] text-slate-400 leading-relaxed">
            有线 USB-C 可直接用上方网页直连；<span className="text-amber-200/90">蓝牙 HC-05（如 COM3/COM4）推荐使用下方 Windows 中继脚本</span>。
          </p>
        </div>

        {/* Collapsible Windows Relay & Serial Settings */}
        <div className="mt-2.5 border-t border-white/[0.06] pt-2">
          <button
            type="button"
            onClick={() => setShowTbAdvanced((v) => !v)}
            className="flex w-full items-center justify-between text-[11px] text-slate-400 hover:text-slate-200"
          >
            <span className="flex items-center gap-1">
              {showTbAdvanced ? (
                <ChevronDown className="h-3.5 w-3.5" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" />
              )}
              <span>使用 Windows 高精度中继 / 串口设置</span>
            </span>
            {backendOnline && health.relay.connected && (
              <span className="font-mono text-[10px] text-emerald-400">中继在线</span>
            )}
          </button>

          {showTbAdvanced && (
            <div className="mt-2.5 space-y-2.5 rounded-lg border border-white/[0.07] bg-slate-950/65 p-2.5 text-[11px]">
              {/* Windows .NET Relay PS1 Command */}
              <div>
                <div className="flex items-center justify-between text-slate-300">
                  <span className="font-medium">Windows .NET 中继（蓝牙 HC-05 / 双传感器推荐）</span>
                  <span className="font-mono text-[10px] text-slate-500">:{relayPort}</span>
                </div>
                <p className="mt-1 text-[10px] text-slate-400 leading-relaxed">
                  自动检测端口（或把 <code className="font-mono text-amber-300">AUTO</code> 改为具体蓝牙传出端口如{' '}
                  <code className="font-mono text-amber-300">COM3</code>）：
                </p>
                <div className="mt-1.5 flex items-center gap-1.5">
                  <code className="flex-1 truncate rounded bg-black/50 px-2 py-1 font-mono text-[10px] text-slate-300">
                    {relayCmd}
                  </code>
                  <button
                    type="button"
                    onClick={() => copyText('relay', relayCmd)}
                    className="shrink-0 rounded border border-white/10 bg-white/5 px-2 py-1 text-[10px] text-slate-200 hover:bg-white/10"
                  >
                    {copiedKey === 'relay' ? '已复制' : '复制命令'}
                  </button>
                </div>
                <div className="mt-1.5 flex items-center gap-1.5">
                  <code className="flex-1 truncate rounded bg-black/40 px-2 py-1 font-mono text-[10px] text-amber-200/90">
                    {`.\\demo\\scripts\\win_sensor_relay.ps1 -ComPort COM3`}
                  </code>
                  <button
                    type="button"
                    onClick={() =>
                      copyText('relay_com3', `.\\demo\\scripts\\win_sensor_relay.ps1 -ComPort COM3`)
                    }
                    className="shrink-0 rounded border border-amber-400/25 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-200 hover:bg-amber-500/20"
                  >
                    {copiedKey === 'relay_com3' ? '已复制' : '复制 COM3'}
                  </button>
                </div>
              </div>

              {/* Web Serial Baud */}
              <div className="flex items-center justify-between border-t border-white/5 pt-2">
                <span className="text-slate-400">网页串口波特率</span>
                <select
                  value={webSerialBaud}
                  onChange={(e) => setWebSerialBaud(Number(e.target.value))}
                  disabled={webSerialState.connected}
                  className="rounded border border-white/10 bg-slate-900 px-2 py-1 font-mono text-[11px] text-slate-200"
                >
                  <option value={115200}>115200</option>
                  <option value={460800}>460800</option>
                  <option value={921600}>921600</option>
                </select>
              </div>

              {/* Direct WSL /dev/tty */}
              <div className="border-t border-white/5 pt-2">
                <div className="text-slate-400 mb-1">WSL 本地串口直连 (/dev/tty*)</div>
                <div className="flex items-center gap-1.5">
                  <input
                    type="text"
                    value={directPort}
                    onChange={(e) => setDirectPort(e.target.value)}
                    placeholder="/dev/ttyUSB0"
                    className="flex-1 rounded-lg border border-white/10 bg-slate-900 px-2 py-1 font-mono text-[11px] text-slate-200 focus:border-cyan-400 focus:outline-none"
                  />
                  <input
                    type="number"
                    value={directBaud}
                    onChange={(e) => setDirectBaud(Number(e.target.value))}
                    className="w-20 rounded-lg border border-white/10 bg-slate-900 px-2 py-1 font-mono text-[11px] text-slate-200"
                  />
                  <button
                    type="button"
                    disabled={serialBusy || !backendOnline}
                    onClick={async () => {
                      setSerialBusy(true);
                      try {
                        await onConnectDirectSerial(directPort, directBaud);
                      } finally {
                        setSerialBusy(false);
                      }
                    }}
                    className="rounded-lg border border-cyan-400/40 bg-cyan-500/15 px-2 py-1 text-[11px] text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-40"
                  >
                    连接
                  </button>
                  <button
                    type="button"
                    disabled={serialBusy || !backendOnline}
                    onClick={async () => {
                      setSerialBusy(true);
                      try {
                        await onDisconnectDirectSerial();
                      } finally {
                        setSerialBusy(false);
                      }
                    }}
                    className="rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[11px] text-slate-300 hover:bg-white/10 disabled:opacity-40"
                  >
                    断开
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Card 3: 物体模型 */}
      <section className="glass-card rounded-xl p-3.5">
        <div className="flex items-center gap-2">
          <Box className="h-4 w-4 text-amber-400" />
          <h3 className="text-xs font-bold text-slate-100">物体模型</h3>
        </div>

        <div className="mt-2.5 flex items-center gap-1.5">
          <select
            disabled={!backendOnline}
            value={activeMeshPath}
            onChange={(e) => {
              const val = e.target.value || null;
              const scale = Number(meshScaleInput) || 1.0;
              void onSelectMesh(val, scale);
            }}
            className="min-w-0 flex-1 rounded-lg border border-white/10 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none disabled:opacity-50"
          >
            <option value="">无模型（点 + 三轴坐标系）</option>
            {meshes.map((m) => (
              <option key={m.path} value={m.path}>
                {m.category ? `[${m.category}] ` : ''}
                {m.name}
              </option>
            ))}
          </select>

          <input
            ref={fileInputRef}
            type="file"
            accept=".obj,.stl,.glb,.gltf"
            onChange={(e) => void handleFileChange(e)}
            className="hidden"
          />
          <button
            type="button"
            disabled={uploadingMesh || !backendOnline}
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-white/10 bg-white/5 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-white/10 disabled:opacity-45"
          >
            <Upload className="h-3.5 w-3.5" />
            <span>{uploadingMesh ? '上传中...' : '上传'}</span>
          </button>
        </div>

        {activeMeshPath && (
          <div className="mt-2 flex items-center justify-between text-[11px] text-slate-400">
            <span>模型缩放比例（1.0 = 米）</span>
            <input
              type="number"
              step="0.01"
              min="0.001"
              max="100"
              value={meshScaleInput}
              onChange={(e) => setMeshScaleInput(e.target.value)}
              onBlur={() => {
                const s = Number(meshScaleInput);
                if (Number.isFinite(s) && s > 0) {
                  void onSelectMesh(activeMeshPath, s);
                }
              }}
              className="w-20 rounded border border-white/10 bg-slate-950 px-2 py-0.5 text-right font-mono text-xs text-slate-200 tabular-nums focus:border-cyan-400 focus:outline-none"
            />
          </div>
        )}
      </section>

      {/* Primary Stage CTA */}
      <button
        type="button"
        onClick={onGoToCalibrate}
        className="flex w-full items-center justify-center gap-2 rounded-xl border border-cyan-400/50 bg-cyan-500/18 py-2.5 text-xs font-bold text-cyan-100 shadow-glowCyan transition hover:bg-cyan-500/28"
      >
        <span>进入第 2 步：校准与初始化</span>
        <ArrowRight className="h-4 w-4" />
      </button>

      {/* Subtle Footer Link for Hardware-Free Simulator Demo */}
      {backendOnline && !isMock && (
        <div className="pt-1 text-center">
          <button
            type="button"
            disabled={simSwitchDisabled}
            title={
              simSwitchDisabled
                ? '录制或校准进行中，无法切换传感器模式'
                : undefined
            }
            onClick={() => void onToggleMock(true)}
            className="inline-flex items-center gap-1.5 text-[11px] text-slate-400 transition hover:text-violet-300 disabled:opacity-40"
          >
            <Play className="h-3 w-3 fill-current text-violet-400" />
            <span>还没穿设备？开启模拟演示</span>
          </button>
        </div>
      )}
    </div>
  );
};
