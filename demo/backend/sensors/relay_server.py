"""WSL TCP Relay Server receiving QPC-timestamped Xsens UDP & TB100 serial streams from Windows.

Wire framing (24-byte big-endian header + variable payload):
  - ``magic``       (4s): ``b"IMHR"``
  - ``stream_id``   (u8): ``1=XSENS_UDP``, ``2=TB100_RAW``, ``3=HEARTBEAT``
  - ``flags``       (u8): bitmask (heartbeat status flags)
  - ``reserved``   (u16): 0
  - ``qpc_ns``     (u64): Windows ``Stopwatch.GetTimestamp()`` monotonic nanoseconds
  - ``seq``        (u32): monotonic sender sequence counter
  - ``payload_len``(u32): byte length of following payload
  - ``payload``         : ``payload_len`` raw bytes
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from collections import Counter
from typing import Any, Callable, Dict, Optional, Tuple


RELAY_MAGIC = b"IMHR"
RELAY_HEADER_STRUCT = struct.Struct(">4sBBHQII")
RELAY_HEADER_SIZE = RELAY_HEADER_STRUCT.size  # 24 bytes
MAX_PAYLOAD_BYTES = 1024 * 1024  # 1 MiB sanity cap

STREAM_XSENS_UDP = 1
STREAM_TB100_RAW = 2
STREAM_HEARTBEAT = 3
STREAM_SHUTDOWN = 4


def pack_relay_frame(
    stream_id: int,
    qpc_ns: int,
    seq: int,
    payload: bytes = b"",
    flags: int = 0,
) -> bytes:
    """Serialize one IMHR binary relay frame."""
    header = RELAY_HEADER_STRUCT.pack(
        RELAY_MAGIC,
        int(stream_id) & 0xFF,
        int(flags) & 0xFF,
        0,
        int(qpc_ns) & 0xFFFFFFFFFFFFFFFF,
        int(seq) & 0xFFFFFFFF,
        len(payload),
    )
    return header + payload


class QpcClockMapper:
    """Maps Windows QPC monotonic nanoseconds into unified WSL (host_wall_s, perf_s) time.

    Uses a minimum-latency lower-envelope anchor so TCP scheduling bursts never introduce
    relative jitter between Xsens UDP and TB100 serial packets stamped on the same Windows QPC.
    """

    def __init__(self, reset_threshold_s: float = 0.5, drift_slew_rate: float = 2e-3) -> None:
        self._lock = threading.RLock()
        self._reset_threshold_s = float(reset_threshold_s)
        self._drift_slew_rate = float(drift_slew_rate)
        self._perf_offset_s: Optional[float] = None
        self._wall_minus_perf_s: Optional[float] = None
        self._last_qpc_s: Optional[float] = None

    def reset(self) -> None:
        with self._lock:
            self._perf_offset_s = None
            self._wall_minus_perf_s = None
            self._last_qpc_s = None

    @property
    def initialized(self) -> bool:
        with self._lock:
            return self._perf_offset_s is not None and self._wall_minus_perf_s is not None

    def peek_qpc_ns(
        self,
        qpc_ns: int,
        wsl_wall_s: Optional[float] = None,
        wsl_perf_s: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Map ``qpc_ns`` using current anchor WITHOUT initializing or mutating it (for heartbeats)."""
        now_perf = time.perf_counter() if wsl_perf_s is None else float(wsl_perf_s)
        now_wall = time.time() if wsl_wall_s is None else float(wsl_wall_s)
        with self._lock:
            if self._perf_offset_s is None or self._wall_minus_perf_s is None:
                return now_wall, now_perf
            mapped_perf = float(qpc_ns) * 1e-9 + self._perf_offset_s
            mapped_wall = mapped_perf + self._wall_minus_perf_s
            return mapped_wall, mapped_perf

    def map_qpc_ns(
        self,
        qpc_ns: int,
        wsl_wall_s: Optional[float] = None,
        wsl_perf_s: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Return ``(mapped_host_wall_s, mapped_perf_s)`` in WSL's unified timeline."""
        now_perf = time.perf_counter() if wsl_perf_s is None else float(wsl_perf_s)
        now_wall = time.time() if wsl_wall_s is None else float(wsl_wall_s)
        qpc_s = float(qpc_ns) * 1e-9

        with self._lock:
            instant_offset = now_perf - qpc_s
            instant_wmp = now_wall - now_perf

            if self._perf_offset_s is None or self._wall_minus_perf_s is None:
                self._perf_offset_s = instant_offset
                self._wall_minus_perf_s = instant_wmp
                self._last_qpc_s = qpc_s
            else:
                delta = instant_offset - self._perf_offset_s
                dt_qpc = max(0.0, qpc_s - (self._last_qpc_s or qpc_s))
                if abs(delta) > self._reset_threshold_s:
                    # Relay restarted or VM suspend/resume jump: step-reset immediately.
                    self._perf_offset_s = instant_offset
                    self._wall_minus_perf_s = instant_wmp
                    self._last_qpc_s = qpc_s
                elif delta < 0.0:
                    # Lower transit delay observed: slew smoothly downward so TCP coalescing
                    # bursts never collapse short inter-packet QPC deltas or step backward.
                    self._perf_offset_s += max(delta, -0.0005)
                    self._last_qpc_s = max(self._last_qpc_s or qpc_s, qpc_s)
                else:
                    # Track WSL2/Hyper-V <-> Windows QPC clock drift (up to 2000 ppm = 2 ms/s)
                    # while keeping per-frame steps <= ~0.03 ms so sub-ms relative QPC deltas hold.
                    dt_eff = min(max(dt_qpc, 0.005), 1.0)
                    max_step = self._drift_slew_rate * dt_eff
                    self._perf_offset_s += min(delta, max_step)
                    self._last_qpc_s = max(self._last_qpc_s or qpc_s, qpc_s)

                # Smooth wall-minus-perf offset slowly unless wall clock stepped (NTP).
                wmp_delta = instant_wmp - self._wall_minus_perf_s
                if abs(wmp_delta) > 0.25:
                    self._wall_minus_perf_s = instant_wmp
                else:
                    self._wall_minus_perf_s += 0.01 * wmp_delta

            mapped_perf = qpc_s + self._perf_offset_s
            mapped_wall = mapped_perf + self._wall_minus_perf_s
            return mapped_wall, mapped_perf


def _recv_exact(
    sock: socket.socket,
    n_bytes: int,
    stop_event: threading.Event,
    inactivity_timeout_s: Optional[float] = None,
) -> Optional[bytes]:
    chunks = bytearray()
    last_rx = time.perf_counter()
    while len(chunks) < n_bytes:
        if stop_event.is_set():
            return None
        try:
            data = sock.recv(n_bytes - len(chunks))
        except socket.timeout:
            if (
                inactivity_timeout_s is not None
                and inactivity_timeout_s > 0.0
                and (time.perf_counter() - last_rx) >= inactivity_timeout_s
            ):
                return None
            continue
        except OSError:
            return None
        if not data:
            return None
        last_rx = time.perf_counter()
        chunks.extend(data)
    return bytes(chunks)


class RelayServer:
    """Lightweight WSL TCP server ingesting IMHR framed packets from ``win_sensor_relay.ps1``."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 17900,
        on_xsens_datagram: Optional[Callable[[bytes, float, float], None]] = None,
        on_tb100_bytes: Optional[Callable[[bytes, float, float], None]] = None,
        on_heartbeat: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_client_disconnect: Optional[Callable[[], None]] = None,
        max_clients: int = 4,
        client_inactivity_timeout_s: float = 15.0,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self._on_xsens_datagram = on_xsens_datagram
        self._on_tb100_bytes = on_tb100_bytes
        self._on_heartbeat = on_heartbeat
        self._on_client_disconnect = on_client_disconnect
        self.max_clients = max(1, int(max_clients))
        self.client_inactivity_timeout_s = float(client_inactivity_timeout_s)

        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self._listen_sock: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._client_socks: Dict[int, socket.socket] = {}
        self._next_client_id: int = 1

        self.bound: bool = False
        self.error: Optional[str] = None
        self.last_seen_perf_s: Optional[float] = None
        self.last_heartbeat: Optional[Dict[str, Any]] = None
        self.stats: Counter = Counter()

    def start(self) -> bool:
        """Bind listening TCP socket and start accept loop. Never raises on bind failure."""
        with self._lock:
            if self._accept_thread is not None and self._accept_thread.is_alive():
                return self.bound
            self._stop_event.clear()
            self.error = None
            self.bound = False

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((self.host, self.port))
                sock.listen(4)
                sock.settimeout(0.25)
            except OSError as exc:
                self.error = f"Failed to bind Relay TCP {self.host}:{self.port} ({exc})"
                try:
                    sock.close()
                except OSError:
                    pass
                return False

            self._listen_sock = sock
            self.bound = True
            self._accept_thread = threading.Thread(
                target=self._accept_loop,
                name=f"relay-tcp-{self.port}",
                daemon=True,
            )
            self._accept_thread.start()
            return True

    def broadcast_shutdown(self) -> int:
        """Send an IMHR STREAM_SHUTDOWN control frame to all connected Windows relays."""
        frame = pack_relay_frame(STREAM_SHUTDOWN, 0, 0, b"", flags=0)
        with self._lock:
            clients = list(self._client_socks.values())
        notified = 0
        for csock in clients:
            try:
                csock.sendall(frame)
                notified += 1
            except OSError:
                pass
        return notified

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            lsock = self._listen_sock
            self._listen_sock = None
            self.bound = False
            clients = list(self._client_socks.values())
            self._client_socks.clear()

        if lsock is not None:
            try:
                lsock.close()
            except OSError:
                pass
        for csock in clients:
            try:
                csock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                csock.close()
            except OSError:
                pass

        thread = self._accept_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._accept_thread = None

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set():
            lsock = self._listen_sock
            if lsock is None:
                break
            try:
                conn, addr = lsock.accept()
            except socket.timeout:
                continue
            except OSError as exc:
                if not self._stop_event.is_set():
                    self.error = f"Relay TCP accept error: {exc}"
                break

            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            conn.settimeout(0.5)

            with self._lock:
                if len(self._client_socks) >= self.max_clients:
                    self.stats["rejected_max_clients"] += 1
                    try:
                        conn.close()
                    except OSError:
                        pass
                    continue
                cid = self._next_client_id
                self._next_client_id += 1
                self._client_socks[cid] = conn
                self.last_seen_perf_s = time.perf_counter()

            client_thread = threading.Thread(
                target=self._client_loop,
                args=(cid, conn, addr),
                name=f"relay-client-{cid}",
                daemon=True,
            )
            client_thread.start()

    def _client_loop(self, client_id: int, conn: socket.socket, _addr: Tuple[str, int]) -> None:
        mapper = QpcClockMapper()
        inactivity_s = self.client_inactivity_timeout_s
        try:
            while not self._stop_event.is_set():
                t_wait_start = time.perf_counter()
                hdr = _recv_exact(conn, RELAY_HEADER_SIZE, self._stop_event, inactivity_s)
                if hdr is None:
                    if (
                        not self._stop_event.is_set()
                        and inactivity_s > 0.0
                        and (time.perf_counter() - t_wait_start) >= inactivity_s * 0.95
                    ):
                        with self._lock:
                            self.stats["idle_disconnects"] += 1
                    break
                magic, stream_id, flags, _reserved, qpc_ns, seq, payload_len = (
                    RELAY_HEADER_STRUCT.unpack(hdr)
                )
                if magic != RELAY_MAGIC or payload_len > MAX_PAYLOAD_BYTES:
                    with self._lock:
                        self.stats["bad_headers"] += 1
                    break

                payload = b""
                if payload_len > 0:
                    payload_opt = _recv_exact(conn, payload_len, self._stop_event, inactivity_s)
                    if payload_opt is None:
                        break
                    payload = payload_opt

                recv_perf = time.perf_counter()
                recv_wall = time.time()
                if stream_id in (STREAM_XSENS_UDP, STREAM_TB100_RAW):
                    # Only fresh sensor data packets initialize/update the QPC clock anchor.
                    host_ts_s, perf_ts_s = mapper.map_qpc_ns(
                        qpc_ns=qpc_ns,
                        wsl_wall_s=recv_wall,
                        wsl_perf_s=recv_perf,
                    )
                else:
                    host_ts_s, perf_ts_s = mapper.peek_qpc_ns(
                        qpc_ns=qpc_ns,
                        wsl_wall_s=recv_wall,
                        wsl_perf_s=recv_perf,
                    )

                with self._lock:
                    self.last_seen_perf_s = recv_perf
                    self.stats["frames_total"] += 1
                    self.stats[f"stream_{stream_id}"] += 1

                if stream_id == STREAM_XSENS_UDP:
                    if self._on_xsens_datagram is not None:
                        self._on_xsens_datagram(payload, host_ts_s, perf_ts_s)
                elif stream_id == STREAM_TB100_RAW:
                    if self._on_tb100_bytes is not None:
                        self._on_tb100_bytes(payload, host_ts_s, perf_ts_s)
                elif stream_id == STREAM_HEARTBEAT:
                    hb: Dict[str, Any] = {
                        "seq": int(seq),
                        "flags": int(flags),
                        "host_ts_s": host_ts_s,
                        "perf_ts_s": perf_ts_s,
                    }
                    if payload:
                        try:
                            parsed = json.loads(payload.decode("utf-8", errors="replace"))
                            if isinstance(parsed, dict):
                                hb.update(parsed)
                        except ValueError:
                            pass
                    with self._lock:
                        self.last_heartbeat = hb
                    if self._on_heartbeat is not None:
                        self._on_heartbeat(hb)
        finally:
            with self._lock:
                self._client_socks.pop(client_id, None)
                remaining = len(self._client_socks)
            try:
                conn.close()
            except OSError:
                pass
            if remaining == 0 and self._on_client_disconnect is not None:
                try:
                    self._on_client_disconnect()
                except Exception:
                    pass

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            n_clients = len(self._client_socks)
            age_ms: Optional[float] = None
            if self.last_seen_perf_s is not None:
                age_ms = round((time.perf_counter() - self.last_seen_perf_s) * 1000.0, 1)
            connected = n_clients > 0 and (age_ms is None or age_ms < 5000.0)
            return {
                "connected": connected,
                "clients": n_clients,
                "port": self.port,
                "bound": self.bound,
                "last_seen_age_ms": age_ms,
                "error": self.error,
                "heartbeat": dict(self.last_heartbeat) if self.last_heartbeat is not None else None,
            }
