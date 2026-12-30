import React from 'react';
import { AlertCircle, AlertTriangle, CheckCircle2, Info, Play, X } from 'lucide-react';
import type { SensorHealth } from '../types/protocol';
import type { WsConnectionState } from '../net/wsClient';

export interface AlertsDrawerProps {
  open: boolean;
  onClose: () => void;
  health: SensorHealth;
  wsState: WsConnectionState;
  onEnableMock: () => void;
  simSwitchDisabled: boolean;
}

export const AlertsDrawer: React.FC<AlertsDrawerProps> = ({
  open,
  onClose,
  health,
  wsState,
  onEnableMock,
  simSwitchDisabled,
}) => {
  if (!open) return null;

  const online = wsState === 'connected';
  const isMock = online && health.mock.enabled;
  const imu6Count = health.xsens_trackers.imu6_present.filter(Boolean).length;
  const full17Count =
    typeof health.xsens_trackers.full17_count === 'number'
      ? health.xsens_trackers.full17_count
      : Array.isArray(health.xsens_trackers.full17_present)
      ? health.xsens_trackers.full17_present.filter(Boolean).length
      : health.xsens_trackers.total_trackers;

  return (
    <div className="fixed right-4 top-16 z-50 w-[380px] max-w-[calc(100vw-2rem)]">
      <div className="rounded-2xl border border-white/15 bg-[#0D121B]/96 p-4 shadow-2xl backdrop-blur-xl">
        <div className="flex items-center justify-between border-b border-white/10 pb-2.5">
          <div>
            <h3 className="text-xs font-bold tracking-wide text-slate-100">
              传感器状态与诊断告警
            </h3>
            <p className="mt-0.5 text-[11px] text-slate-400">
              {online
                ? isMock
                  ? '当前为模拟数据流（非真实硬件）'
                  : '实时监测 Xsens、6-IMU 与 TB100 链路'
                : '尚未连接后端服务'}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-white/10 hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Summary Grid */}
        <div className="mt-3 grid grid-cols-2 gap-2 font-mono text-[11px] tabular-nums">
          <div className="rounded-lg border border-white/10 bg-slate-950/75 p-2">
            <div className="text-[10px] font-sans text-slate-500">人体姿态 (MXTP02)</div>
            <div
              className={
                !online || !health.xsens_pose.connected
                  ? 'text-slate-400'
                  : isMock
                  ? 'text-violet-300'
                  : 'text-emerald-400'
              }
            >
              {online && health.xsens_pose.connected
                ? `${isMock ? '模拟 ' : ''}${health.xsens_pose.hz.toFixed(1)} Hz · 丢包 ${health.xsens_pose.drops}`
                : '未连接'}
            </div>
          </div>
          <div className="rounded-lg border border-white/10 bg-slate-950/75 p-2">
            <div className="text-[10px] font-sans text-slate-500">全身追踪器 (MXTP23)</div>
            <div
              className={
                !online
                  ? 'text-slate-400'
                  : full17Count === 17 && imu6Count === 6
                  ? isMock
                    ? 'text-violet-300'
                    : 'text-emerald-400'
                  : imu6Count === 6
                  ? 'text-amber-400'
                  : 'text-rose-400'
              }
            >
              {online
                ? `${full17Count}/17 颗 · 6输入 ${imu6Count}/6`
                : '未连接'}
            </div>
          </div>
          <div className="rounded-lg border border-white/10 bg-slate-950/75 p-2">
            <div className="text-[10px] font-sans text-slate-500">物体 IMU (TB100)</div>
            <div
              className={
                !online || !health.tb100.connected
                  ? 'text-slate-400'
                  : isMock
                  ? 'text-violet-300'
                  : 'text-emerald-400'
              }
            >
              {online && health.tb100.connected
                ? `${isMock ? '模拟 ' : ''}${health.tb100.hz.toFixed(0)} Hz · CRC错 ${health.tb100.crc_errors}`
                : '未连接'}
            </div>
          </div>
          <div className="rounded-lg border border-white/10 bg-slate-950/75 p-2">
            <div className="text-[10px] font-sans text-slate-500">中继 / 网页串口</div>
            <div className="text-cyan-300">
              {online && health.web_serial.connected
                ? `网页串口 (${health.web_serial.rtt_ms?.toFixed(1) ?? '—'}ms)`
                : online && health.relay.connected
                ? `Win中继 (${health.relay.clients}路)`
                : '待机'}
            </div>
          </div>
        </div>

        {/* Active Alerts List */}
        <div className="mt-3 max-h-[260px] space-y-2 overflow-y-auto pr-0.5">
          {!online && (
            <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/45 bg-rose-500/12 p-2.5 text-xs">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
              <div>
                <div className="font-semibold text-rose-200">未连接到后端服务</div>
                <div className="mt-0.5 text-[11px] text-rose-200/85">
                  请在终端运行 <code className="font-mono">wsl bash demo/launch.sh</code> 启动采集后台。
                </div>
              </div>
            </div>
          )}

          {online && health.alerts.length === 0 ? (
            <div className="flex items-center gap-2 rounded-xl border border-emerald-500/25 bg-emerald-500/10 p-3 text-xs text-emerald-200">
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
              <span>当前数据链路正常，无传感器告警。</span>
            </div>
          ) : (
            online &&
            health.alerts.map((alert) => {
              const styles =
                alert.severity === 'error'
                  ? 'border-rose-500/40 bg-rose-500/10 text-rose-100'
                  : alert.severity === 'warning'
                  ? 'border-amber-500/40 bg-amber-500/10 text-amber-100'
                  : 'border-violet-400/35 bg-violet-500/12 text-violet-100';
              const Icon =
                alert.severity === 'error'
                  ? AlertCircle
                  : alert.severity === 'warning'
                  ? AlertTriangle
                  : Info;
              const iconColor =
                alert.severity === 'error'
                  ? 'text-rose-400'
                  : alert.severity === 'warning'
                  ? 'text-amber-400'
                  : 'text-violet-300';

              return (
                <div
                  key={alert.id}
                  className={`flex items-start gap-2.5 rounded-xl border p-2.5 text-xs ${styles}`}
                >
                  <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${iconColor}`} />
                  <div className="min-w-0">
                    <div className="font-semibold leading-snug">{alert.title}</div>
                    <div className="mt-0.5 text-[11px] opacity-85 leading-relaxed">
                      {alert.detail}
                    </div>
                  </div>
                </div>
              );
            })
          )}
        </div>

        {online && !isMock && (
          <div className="mt-3 border-t border-white/10 pt-3">
            <button
              type="button"
              disabled={simSwitchDisabled}
              title={
                simSwitchDisabled
                  ? '录制或校准进行中，无法切换传感器模式'
                  : undefined
              }
              onClick={() => {
                onEnableMock();
                onClose();
              }}
              className="flex w-full items-center justify-center gap-2 rounded-xl border border-violet-400/40 bg-violet-500/15 py-2 text-xs font-semibold text-violet-200 transition hover:bg-violet-500/25 disabled:opacity-45 disabled:cursor-not-allowed"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              无硬件试玩：开启模拟演示模式
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
