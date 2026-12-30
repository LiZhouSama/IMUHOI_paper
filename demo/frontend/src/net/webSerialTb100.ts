import { resolveWsUrl } from './wsClient';

// Minimal Web Serial type declarations so strict TypeScript compiles cleanly
// across standard DOM lib versions without extra @types/w3c-web-serial dependency.
interface SerialPortLike {
  open(options: { baudRate: number; bufferSize?: number }): Promise<void>;
  close(): Promise<void>;
  readable: ReadableStream<Uint8Array> | null;
  getInfo?: () => { usbVendorId?: number; usbProductId?: number };
}

interface NavigatorSerialLike {
  requestPort(): Promise<SerialPortLike>;
}

export interface WebSerialBridgeState {
  supported: boolean;
  connected: boolean;
  connecting: boolean;
  baudRate: number;
  rttMs: number | null;
  clockOffsetS: number | null;
  bytesPerSec: number;
  totalBytes: number;
  error: string | null;
}

function uint8ToBase64(bytes: Uint8Array): string {
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const sub = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
    binary += String.fromCharCode(...sub);
  }
  return btoa(binary);
}

export function isWebSerialSupported(): boolean {
  return typeof navigator !== 'undefined' && 'serial' in navigator;
}

export class WebSerialTb100Bridge {
  private port: SerialPortLike | null = null;
  private reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
  private readLoopPromise: Promise<void> | null = null;
  private shutdownPromise: Promise<void> | null = null;
  private ws: WebSocket | null = null;
  private pingTimer: number | null = null;
  private statsTimer: number | null = null;
  private active = false;
  private wsPort: number;

  private rttMs: number | null = null;
  private clockOffsetS: number | null = null;
  private bytesInWindow = 0;
  private totalBytes = 0;
  private baudRate = 115200;

  private readonly onState: (state: WebSerialBridgeState) => void;

  constructor(onState: (state: WebSerialBridgeState) => void, wsPort?: number) {
    this.onState = onState;
    this.wsPort = wsPort ?? 8766;
  }

  public setWsPort(port: number): void {
    this.wsPort = Number.isFinite(port) && port > 0 ? port : 8766;
  }

  public getInitialState(): WebSerialBridgeState {
    return {
      supported: isWebSerialSupported(),
      connected: false,
      connecting: false,
      baudRate: this.baudRate,
      rttMs: null,
      clockOffsetS: null,
      bytesPerSec: 0,
      totalBytes: 0,
      error: null,
    };
  }

  private emit(partial: Partial<WebSerialBridgeState>): void {
    this.onState({
      supported: isWebSerialSupported(),
      connected: this.active,
      connecting: false,
      baudRate: this.baudRate,
      rttMs: this.rttMs,
      clockOffsetS: this.clockOffsetS,
      bytesPerSec: 0,
      totalBytes: this.totalBytes,
      error: null,
      ...partial,
    });
  }

  public async connect(baudRate = 115200): Promise<void> {
    if (!isWebSerialSupported()) {
      this.emit({
        connected: false,
        error: 'Web Serial API requires Chrome/Edge on http://127.0.0.1 or HTTPS.',
      });
      return;
    }

    await this.shutdown(null);
    this.baudRate = baudRate;
    this.rttMs = null;
    this.clockOffsetS = null;
    this.bytesInWindow = 0;
    this.totalBytes = 0;
    this.emit({ connecting: true, connected: false, error: null });

    try {
      const serial = (navigator as unknown as { serial: NavigatorSerialLike }).serial;
      const port = await serial.requestPort();
      try {
        // Omit custom bufferSize: Windows Bluetooth SPP (BthModem / HC-05) often rejects non-default bufferSize
        await port.open({ baudRate });
      } catch (openErr) {
        const raw = openErr instanceof Error ? openErr.message : String(openErr);
        const lower = raw.toLowerCase();
        if (
          lower.includes('failed to open serial port') ||
          lower.includes('networkerror') ||
          lower.includes('cannot open') ||
          lower.includes('already open')
        ) {
          throw new Error(
            '浏览器无法打开该串口（常见原因：① Windows 蓝牙 HC-05 串口常被浏览器限制，请直接运行 Windows 中继脚本 .\\demo\\scripts\\win_sensor_relay.ps1 -ComPort COM3；② 误选了蓝牙「传入」端口；③ 端口被串口助手占用）'
          );
        }
        throw openErr;
      }
      this.port = port;

      await this.openIngestSocket();

      this.active = true;
      this.startPingLoop();
      this.startStatsLoop();
      this.emit({ connected: true, connecting: false, error: null });

      this.readLoopPromise = this.readLoop();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      await this.shutdown(msg);
    }
  }

  public async disconnect(): Promise<void> {
    await this.shutdown(null);
  }

  private openIngestSocket(): Promise<void> {
    return new Promise((resolve, reject) => {
      const url = resolveWsUrl('/ws/ingest/tb100', this.wsPort);
      const ws = new WebSocket(url);
      this.ws = ws;

      const timeout = window.setTimeout(() => {
        reject(new Error('WebSocket /ws/ingest/tb100 connection timed out'));
      }, 4500);

      ws.onopen = () => {
        if (this.ws !== ws) return;
        window.clearTimeout(timeout);
        this.sendPing();
        resolve();
      };

      ws.onmessage = (evt: MessageEvent) => {
        if (this.ws !== ws) return;
        if (typeof evt.data !== 'string') return;
        try {
          const msg = JSON.parse(evt.data) as {
            type?: string;
            t0_ms?: number;
            server_ts_s?: number;
          };
          if (msg.type === 'pong' && typeof msg.t0_ms === 'number' && typeof msg.server_ts_s === 'number') {
            const t1Ms = performance.now();
            const rtt = Math.max(0, t1Ms - msg.t0_ms);
            const midBrowserS = (msg.t0_ms + t1Ms) * 0.5 * 0.001;
            const sampleOffset = msg.server_ts_s - midBrowserS;

            if (this.rttMs === null || rtt <= this.rttMs * 1.45) {
              const alpha = this.clockOffsetS === null ? 1.0 : 0.25;
              this.clockOffsetS =
                this.clockOffsetS === null
                  ? sampleOffset
                  : this.clockOffsetS * (1 - alpha) + sampleOffset * alpha;
            }
            this.rttMs = this.rttMs === null ? rtt : this.rttMs * 0.7 + rtt * 0.3;
          }
        } catch {
          // ignore
        }
      };

      ws.onerror = () => {
        if (this.ws !== ws) return;
        window.clearTimeout(timeout);
        reject(new Error('Failed to open WebSocket /ws/ingest/tb100'));
      };

      ws.onclose = () => {
        if (this.ws !== ws) return;
        if (this.active) {
          void this.shutdown('Ingest WebSocket closed unexpectedly');
        }
      };
    });
  }

  private sendPing(): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.ws.send(
      JSON.stringify({
        type: 'ping',
        t0_ms: performance.now(),
        ...(this.rttMs !== null ? { rtt_ms: Number(this.rttMs.toFixed(2)) } : {}),
      })
    );
  }

  private startPingLoop(): void {
    if (this.pingTimer !== null) window.clearInterval(this.pingTimer);
    this.sendPing();
    this.pingTimer = window.setInterval(() => {
      this.sendPing();
    }, 1000);
  }

  private startStatsLoop(): void {
    if (this.statsTimer !== null) window.clearInterval(this.statsTimer);
    this.statsTimer = window.setInterval(() => {
      const bps = this.bytesInWindow;
      this.bytesInWindow = 0;
      if (this.active) {
        this.emit({
          connected: true,
          bytesPerSec: bps,
          totalBytes: this.totalBytes,
          rttMs: this.rttMs,
          clockOffsetS: this.clockOffsetS,
        });
      }
    }, 1000);
  }

  private async readLoop(): Promise<void> {
    const port = this.port;
    if (!port || !port.readable) {
      if (this.active) {
        void this.shutdown('Serial port stream unavailable');
      }
      return;
    }

    const reader = port.readable.getReader();
    this.reader = reader;
    let loopError: string | null = null;
    let endedWhileActive = false;

    try {
      while (this.active) {
        const { value, done } = await reader.read();
        if (done) {
          endedWhileActive = this.active;
          break;
        }
        if (!value || value.byteLength === 0) continue;

        const nowMs = performance.now();
        this.bytesInWindow += value.byteLength;
        this.totalBytes += value.byteLength;

        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
          const offsetS =
            this.clockOffsetS !== null
              ? this.clockOffsetS
              : Date.now() * 0.001 - nowMs * 0.001;
          this.ws.send(
            JSON.stringify({
              type: 'chunk',
              browser_perf_ms: nowMs,
              data_b64: uint8ToBase64(value),
              clock_offset_s: offsetS,
              ...(this.rttMs !== null ? { rtt_ms: Number(this.rttMs.toFixed(2)) } : {}),
            })
          );
        }
      }
    } catch (err) {
      if (this.active) {
        const msg = err instanceof Error ? err.message : String(err);
        loopError = `Serial read error: ${msg}`;
      }
    } finally {
      // Release reader lock BEFORE shutdown() closes the port.
      try {
        reader.releaseLock();
      } catch {
        // ignore
      }
      if (this.reader === reader) {
        this.reader = null;
      }
    }

    if (loopError) {
      void this.shutdown(loopError);
    } else if (endedWhileActive) {
      void this.shutdown('Serial stream ended (device disconnected)');
    }
  }

  private shutdown(errorMsg: string | null): Promise<void> {
    if (this.shutdownPromise) {
      return this.shutdownPromise;
    }

    const run = async () => {
      this.active = false;

      if (this.pingTimer !== null) {
        window.clearInterval(this.pingTimer);
        this.pingTimer = null;
      }
      if (this.statsTimer !== null) {
        window.clearInterval(this.statsTimer);
        this.statsTimer = null;
      }

      const reader = this.reader;
      if (reader) {
        try {
          await reader.cancel();
        } catch {
          // ignore
        }
      }

      const loopP = this.readLoopPromise;
      this.readLoopPromise = null;
      if (loopP) {
        try {
          await loopP;
        } catch {
          // ignore
        }
      }

      // Ensure lock is released even if readLoop was never entered
      if (this.reader) {
        try {
          this.reader.releaseLock();
        } catch {
          // ignore
        }
        this.reader = null;
      }

      const port = this.port;
      this.port = null;
      if (port) {
        try {
          await port.close();
        } catch {
          // ignore
        }
      }

      const ws = this.ws;
      this.ws = null;
      if (ws) {
        ws.onopen = null;
        ws.onmessage = null;
        ws.onerror = null;
        ws.onclose = null;
        try {
          ws.close();
        } catch {
          // ignore
        }
      }

      this.emit({
        connected: false,
        connecting: false,
        bytesPerSec: 0,
        error: errorMsg,
      });
    };

    this.shutdownPromise = run().finally(() => {
      this.shutdownPromise = null;
    });
    return this.shutdownPromise;
  }
}
