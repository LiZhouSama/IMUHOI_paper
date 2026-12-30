import type { LiveFrame } from '../types/protocol';

export type WsConnectionState = 'connecting' | 'connected' | 'disconnected';

export function resolveWsUrl(path: string, explicitWsPort?: number): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  // In Vite dev mode (port 5173/4173), use Vite's /ws proxy on the same host:port.
  if (import.meta.env.DEV) {
    return `${proto}//${window.location.host}${path}`;
  }
  const wsPort = explicitWsPort ?? 8766;
  return `${proto}//${window.location.hostname}:${wsPort}${path}`;
}

export class StudioWsClient {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private closedManually = false;
  private attempt = 0;
  private wsPort: number;

  private readonly onFrame: (frame: LiveFrame) => void;
  private readonly onStateChange: (state: WsConnectionState) => void;

  constructor(
    onFrame: (frame: LiveFrame) => void,
    onStateChange: (state: WsConnectionState) => void,
    wsPort?: number
  ) {
    this.onFrame = onFrame;
    this.onStateChange = onStateChange;
    this.wsPort = wsPort ?? 8766;
  }

  public setWsPort(port: number): void {
    const normalized = Number.isFinite(port) && port > 0 ? port : 8766;
    if (this.wsPort === normalized) return;
    this.wsPort = normalized;
    if (!import.meta.env.DEV && this.ws) {
      this.reconnectNow();
    }
  }

  public connect(): void {
    this.closedManually = false;
    this.clearReconnect();
    this.openSocket();
  }

  public disconnect(): void {
    this.closedManually = true;
    this.clearReconnect();
    this.detachAndCloseCurrent();
    this.onStateChange('disconnected');
  }

  private detachAndCloseCurrent(): void {
    const prev = this.ws;
    this.ws = null;
    if (prev) {
      prev.onopen = null;
      prev.onmessage = null;
      prev.onerror = null;
      prev.onclose = null;
      try {
        prev.close();
      } catch {
        // ignore
      }
    }
  }

  private reconnectNow(): void {
    this.clearReconnect();
    this.detachAndCloseCurrent();
    this.openSocket();
  }

  private openSocket(): void {
    if (this.closedManually) return;
    this.detachAndCloseCurrent();
    const url = resolveWsUrl('/ws/live', this.wsPort);
    this.onStateChange('connecting');

    let ws: WebSocket;
    try {
      ws = new WebSocket(url);
    } catch {
      this.scheduleReconnect();
      return;
    }
    this.ws = ws;

    ws.onopen = () => {
      if (this.ws !== ws) return;
      this.attempt = 0;
      this.onStateChange('connected');
    };

    ws.onmessage = (event: MessageEvent) => {
      if (this.ws !== ws) return;
      if (typeof event.data !== 'string') return;
      try {
        const msg = JSON.parse(event.data) as LiveFrame;
        if (msg && msg.type === 'live_frame') {
          this.onFrame(msg);
        }
      } catch {
        // ignore malformed frames
      }
    };

    ws.onerror = () => {
      if (this.ws !== ws) return;
      // onclose will trigger reconnect
    };

    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.ws = null;
      this.onStateChange('disconnected');
      if (!this.closedManually) {
        this.scheduleReconnect();
      }
    };
  }

  private scheduleReconnect(): void {
    if (this.closedManually) return;
    this.clearReconnect();
    const delayMs = Math.min(4000, 400 * Math.pow(1.5, Math.min(this.attempt, 6)));
    this.attempt += 1;
    this.reconnectTimer = window.setTimeout(() => {
      this.openSocket();
    }, delayMs);
  }

  private clearReconnect(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }
}
