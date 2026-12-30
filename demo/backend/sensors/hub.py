"""Central SensorHub unifying Xsens UDP, Windows Relay, Web Serial, Direct Serial & Mock Simulator."""

from __future__ import annotations

import itertools
import math
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import (
    RELAY_TCP_HOST,
    RELAY_TCP_PORT,
    XSENS_6IMU_NAMES,
    XSENS_6IMU_SEGMENT_IDS,
    XSENS_17_SPARSE6_MASK,
    XSENS_17_TRACKER_IDS,
    XSENS_17_TRACKER_NAMES,
    XSENS_HAND_SEGMENT_IDS,
    XSENS_UDP_HOST,
    XSENS_UDP_PORT,
    get_wsl_eth0_ip,
)
from .mock_replay import MockSensorPlayer
from .relay_server import RelayServer
from .tb100_serial import DirectSerialReader, TB100StreamDecoder
from .xsens_udp import MvnStreamDecoder, XsensUdpReceiver


_CONNECTED_TIMEOUT_S = 1.5
_RATE_WINDOW_S = 2.0


def _compute_rate_hz(ts_deque: Deque[float], now_perf: float) -> float:
    cutoff = now_perf - _RATE_WINDOW_S
    newest = 0.0
    oldest = 0.0
    count = 0
    for t in reversed(ts_deque):
        if t < cutoff:
            break
        if count == 0:
            newest = t
        oldest = t
        count += 1
    if count < 2:
        return 0.0
    span = newest - oldest
    if span <= 1e-4:
        return 0.0
    return round((count - 1) / span, 1)


def _estimate_tb100_drift_ppm(frames: List[Dict[str, Any]]) -> Optional[float]:
    """Robustly estimate TB100 device oscillator drift (ppm) from the latest continuous reset epoch."""
    if len(frames) < 40:
        return None
    latest_epoch = int(frames[-1].get("reset_epoch", 0))
    epoch_frames = [f for f in frames if int(f.get("reset_epoch", 0)) == latest_epoch]
    if len(epoch_frames) < 40:
        return None
    hw = np.array([int(f["device_ts_unwrapped_us"]) for f in epoch_frames], dtype=np.float64)
    perf = np.array([float(f["perf_ts_s"]) for f in epoch_frames], dtype=np.float64)
    hw_s = (hw - hw[0]) * 1e-6
    if hw_s[-1] < 1.5 or not np.isfinite(perf).all():
        return None

    # Binned lower-envelope samples reject serial arrival jitter spikes.
    n_bins = min(12, max(3, len(epoch_frames) // 15))
    edges = np.linspace(float(hw_s[0]), float(hw_s[-1]), n_bins + 1)
    bx: List[float] = []
    by: List[float] = []
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        mask = (hw_s >= lo) & (hw_s <= hi if bi == n_bins - 1 else hw_s < hi)
        if not np.any(mask):
            continue
        sub_x = hw_s[mask]
        sub_y = perf[mask]
        rel = sub_y - sub_x
        idx = int(np.argmin(np.abs(rel - float(np.percentile(rel, 10.0)))))
        bx.append(float(sub_x[idx]))
        by.append(float(sub_y[idx]))

    if len(bx) < 3:
        return None
    slope, _ = np.polyfit(np.asarray(bx), np.asarray(by), 1)
    if not (0.95 <= float(slope) <= 1.05):
        return None
    # Match calibration.fit_tb100_hardware_clock: device_drift_ppm = (1/slope - 1) * 1e6
    # (positive when device oscillator runs faster than host clock, e.g. +2864 ppm).
    return round((1.0 / float(slope) - 1.0) * 1e6, 1)


_VALID_TB100_SOURCES = ("auto", "relay", "web_serial", "direct_serial")


class SensorHub:
    """Unified thread-safe ingestion hub implementing the Canonical Contract (#8 Section 3)."""

    def __init__(
        self,
        udp_port: int = XSENS_UDP_PORT,
        relay_port: int = RELAY_TCP_PORT,
        udp_host: str = XSENS_UDP_HOST,
        relay_host: str = RELAY_TCP_HOST,
    ) -> None:
        self.udp_port = int(udp_port)
        self.relay_port = int(relay_port)
        self.udp_host = str(udp_host)
        self.relay_host = str(relay_host)
        self._lock = threading.RLock()
        self._serial_lock = threading.RLock()
        self._started: bool = False
        self._wsl_ip_cache: Optional[str] = None

        # Shared Xsens decoder + isolated per-transport TB100 decoders (never interleave framing/unwrappers)
        self.mvn_decoder = MvnStreamDecoder(
            on_mxtp02=self._on_mxtp02,
            on_mxtp23=self._on_mxtp23,
        )
        self.tb100_decoders: Dict[str, TB100StreamDecoder] = {
            "relay": TB100StreamDecoder(),
            "web_serial": TB100StreamDecoder(),
            "direct_serial": TB100StreamDecoder(),
        }
        self._preferred_tb100_source: str = "auto"
        self._tb100_source_last_perf: Dict[str, float] = {}

        # Independent sensor transports (each isolated; failure in one never stops another)
        self.udp_receiver = XsensUdpReceiver(
            decoder=self.mvn_decoder,
            host=self.udp_host,
            port=self.udp_port,
        )
        self.relay_server = RelayServer(
            host=self.relay_host,
            port=self.relay_port,
            on_xsens_datagram=self._on_relay_xsens,
            on_tb100_bytes=self._on_relay_tb100,
            on_client_disconnect=self._on_relay_disconnect,
        )
        self.direct_serial: Optional[DirectSerialReader] = None
        self.mock_player = MockSensorPlayer(
            on_mxtp02=self._on_mxtp02,
            on_mxtp23=self._on_mxtp23,
            on_tb100=self._on_tb100,
        )

        # Latest frames & ring buffers (~30 s capacity)
        self._latest_mxtp02: Optional[Dict[str, Any]] = None
        self._latest_mxtp23: Optional[Dict[str, Any]] = None
        self._latest_tb100: Optional[Dict[str, Any]] = None

        self._ring_mxtp02: Deque[Dict[str, Any]] = deque(maxlen=2400)
        self._ring_mxtp23: Deque[Dict[str, Any]] = deque(maxlen=2400)
        self._ring_tb100: Deque[Dict[str, Any]] = deque(maxlen=6000)

        # Telemetry & rate counters
        self._ts_mxtp02: Deque[float] = deque(maxlen=256)
        self._ts_mxtp23: Deque[float] = deque(maxlen=256)
        self._ts_tb100: Deque[float] = deque(maxlen=512)

        self._mxtp02_packets: int = 0
        self._mxtp02_drops: int = 0
        self._mxtp02_last_sc: Optional[int] = None
        self._mxtp02_last_perf: Optional[float] = None
        self._mxtp02_source: str = "none"

        self._mxtp23_packets: int = 0
        self._mxtp23_last_perf: Optional[float] = None
        self._mxtp23_source: str = "none"

        self._tb100_packets: int = 0
        self._tb100_crc_errors: int = 0
        self._tb100_last_perf: Optional[float] = None
        self._tb100_source: str = "none"
        self._tb_drift_cache_ppm: Optional[float] = None
        self._tb_drift_cache_perf: float = -1e9

        # Web Serial state
        self._web_serial_connected: bool = False
        self._web_serial_rtt_ms: Optional[float] = None
        self._web_serial_clock_offset_s: Optional[float] = None
        self._web_serial_last_perf: Optional[float] = None

        # Subscribers
        self._subs_mxtp02: List[Callable[[Dict[str, Any]], None]] = []
        self._subs_mxtp23: List[Callable[[Dict[str, Any]], None]] = []
        self._subs_tb100: List[Callable[[Dict[str, Any]], None]] = []

    @property
    def tb100_decoder(self) -> TB100StreamDecoder:
        """Return the active transport's TB100 decoder (backwards-compatible accessor)."""
        src = self._tb100_source if self._tb100_source in self.tb100_decoders else "relay"
        return self.tb100_decoders[src]

    def set_active_tb100_source(self, source: Optional[str]) -> Dict[str, Any]:
        """Select the active TB100 transport ('auto'|'relay'|'web_serial'|'direct_serial')."""
        norm = "auto" if source is None else str(source).strip().lower()
        if norm not in _VALID_TB100_SOURCES:
            return {
                "ok": False,
                "active_source": self._preferred_tb100_source,
                "error": f"Invalid TB100 source {source!r}; expected one of {list(_VALID_TB100_SOURCES)}",
            }
        with self._lock:
            changed = norm != self._preferred_tb100_source
            self._preferred_tb100_source = norm
            if changed and norm != "auto" and self._tb100_source != norm:
                self._latest_tb100 = None
                self._ring_tb100.clear()
                self._ts_tb100.clear()
                self._tb100_last_perf = None
                self._tb100_source = norm
        return {"ok": True, "active_source": norm, "error": None}

    def start(self) -> None:
        """Start UDP and Relay listeners. Never raises if ports are busy."""
        with self._lock:
            if self._started:
                return
            self._started = True
        self._wsl_ip_cache = get_wsl_eth0_ip()
        self.udp_receiver.start()
        self.relay_server.start()

    def stop(self) -> None:
        """Stop all sensor transports and mock player cleanly."""
        self.mock_player.stop()
        with self._serial_lock:
            ds = self.direct_serial
            self.direct_serial = None
            if ds is not None:
                ds.stop()
        with self._lock:
            self._started = False
        self.relay_server.stop()
        self.udp_receiver.stop()

    def subscribe_mxtp02(self, cb: Callable[[Dict[str, Any]], None]) -> Callable[[], None]:
        with self._lock:
            self._subs_mxtp02.append(cb)

        def _unsub() -> None:
            with self._lock:
                if cb in self._subs_mxtp02:
                    self._subs_mxtp02.remove(cb)

        return _unsub

    def subscribe_mxtp23(self, cb: Callable[[Dict[str, Any]], None]) -> Callable[[], None]:
        with self._lock:
            self._subs_mxtp23.append(cb)

        def _unsub() -> None:
            with self._lock:
                if cb in self._subs_mxtp23:
                    self._subs_mxtp23.remove(cb)

        return _unsub

    def subscribe_tb100(self, cb: Callable[[Dict[str, Any]], None]) -> Callable[[], None]:
        with self._lock:
            self._subs_tb100.append(cb)

        def _unsub() -> None:
            with self._lock:
                if cb in self._subs_tb100:
                    self._subs_tb100.remove(cb)

        return _unsub

    def _on_relay_disconnect(self) -> None:
        self.tb100_decoders["relay"].reset()

    def _on_relay_xsens(self, payload: bytes, host_ts_s: float, perf_ts_s: float) -> None:
        self.mvn_decoder.feed_datagram(
            payload,
            host_ts_s=host_ts_s,
            perf_ts_s=perf_ts_s,
            source="relay",
        )

    def _on_relay_tb100(self, payload: bytes, host_ts_s: float, perf_ts_s: float) -> None:
        frames = self.tb100_decoders["relay"].feed_bytes(
            payload,
            arrival_ts_s=host_ts_s,
            perf_ts_s=perf_ts_s,
            source="relay",
        )
        for frame in frames:
            self._on_tb100(frame)

    def _on_mxtp02(self, frame: Dict[str, Any]) -> None:
        source = str(frame.get("source", "udp"))
        if self.mock_player.enabled and source != "mock":
            return
        now_perf = time.perf_counter()
        with self._lock:
            sc = int(frame["sample_counter"])
            if self._mxtp02_last_sc is not None and source == self._mxtp02_source:
                delta = sc - self._mxtp02_last_sc
                if 1 < delta < 1000:
                    self._mxtp02_drops += delta - 1
            self._mxtp02_last_sc = sc
            self._mxtp02_packets += 1
            self._mxtp02_last_perf = now_perf
            self._mxtp02_source = source
            self._ts_mxtp02.append(now_perf)
            self._latest_mxtp02 = frame
            self._ring_mxtp02.append(frame)
            subs = list(self._subs_mxtp02)

        for cb in subs:
            try:
                cb(frame)
            except Exception:
                pass

    def _on_mxtp23(self, frame: Dict[str, Any]) -> None:
        source = str(frame.get("source", "udp"))
        if self.mock_player.enabled and source != "mock":
            return
        now_perf = time.perf_counter()
        with self._lock:
            self._mxtp23_packets += 1
            self._mxtp23_last_perf = now_perf
            self._mxtp23_source = source
            self._ts_mxtp23.append(now_perf)
            self._latest_mxtp23 = frame
            self._ring_mxtp23.append(frame)
            subs = list(self._subs_mxtp23)

        for cb in subs:
            try:
                cb(frame)
            except Exception:
                pass

    def _accept_tb100_source_locked(self, source: str, now_perf: float) -> bool:
        """Ensure only one live TB100 transport feeds SensorHub at a time (no interleaving)."""
        if source == "mock":
            return self.mock_player.enabled
        if self.mock_player.enabled:
            return False
        self._tb100_source_last_perf[source] = now_perf
        if self._preferred_tb100_source != "auto":
            return source == self._preferred_tb100_source
        # In auto mode, stick with the currently active live source until it times out.
        if (
            self._tb100_source in self.tb100_decoders
            and self._tb100_source != source
            and self._tb100_last_perf is not None
            and (now_perf - self._tb100_last_perf) < _CONNECTED_TIMEOUT_S
        ):
            return False
        if self._tb100_source in self.tb100_decoders and self._tb100_source != source:
            # Clean handoff to a new transport after previous transport went silent.
            self._ring_tb100.clear()
            self._ts_tb100.clear()
            self._tb_drift_cache_ppm = None
            self._tb_drift_cache_perf = -1e9
        return True

    def _on_tb100(self, frame: Dict[str, Any]) -> None:
        source = str(frame.get("source", "direct_serial"))
        now_perf = time.perf_counter()
        with self._lock:
            if not self._accept_tb100_source_locked(source, now_perf):
                return
            if not bool(frame.get("crc_ok", True)):
                self._tb100_crc_errors += 1
                return
            self._tb100_packets += 1
            self._tb100_last_perf = now_perf
            self._tb100_source = source
            self._ts_tb100.append(now_perf)
            self._latest_tb100 = frame
            self._ring_tb100.append(frame)
            subs = list(self._subs_tb100)

        for cb in subs:
            try:
                cb(frame)
            except Exception:
                pass

    def ingest_web_serial_chunk(
        self,
        raw_bytes: bytes,
        browser_perf_ms: float,
        server_recv_ts_s: float,
        clock_offset_s: float,
    ) -> int:
        """Decode raw TB100 bytes streamed from Browser Web Serial over ``/ws/ingest/tb100``."""
        now_perf = time.perf_counter()
        now_wall = time.time()
        recv_wall = float(server_recv_ts_s) if math.isfinite(server_recv_ts_s) else now_wall

        arrival_wall = recv_wall
        if math.isfinite(browser_perf_ms) and math.isfinite(clock_offset_s) and clock_offset_s != 0.0:
            est_wall = float(browser_perf_ms) * 1e-3 + float(clock_offset_s)
            if abs(est_wall - recv_wall) <= 2.0:
                arrival_wall = est_wall

        arrival_perf = now_perf + (arrival_wall - now_wall)
        with self._lock:
            self._web_serial_connected = True
            self._web_serial_last_perf = now_perf
            if math.isfinite(clock_offset_s):
                self._web_serial_clock_offset_s = float(clock_offset_s)

        frames = self.tb100_decoders["web_serial"].feed_bytes(
            raw_bytes,
            arrival_ts_s=arrival_wall,
            perf_ts_s=arrival_perf,
            source="web_serial",
        )
        valid_count = 0
        for frame in frames:
            if frame.get("crc_ok", True):
                valid_count += 1
            self._on_tb100(frame)
        return valid_count

    def set_web_serial_status(
        self,
        connected: bool,
        rtt_ms: Optional[float] = None,
        clock_offset_s: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._web_serial_connected = bool(connected)
            if connected:
                self._web_serial_last_perf = time.perf_counter()
            else:
                self.tb100_decoders["web_serial"].reset()
            if rtt_ms is not None and math.isfinite(rtt_ms):
                self._web_serial_rtt_ms = round(float(rtt_ms), 2)
            elif not connected:
                self._web_serial_rtt_ms = None
            if clock_offset_s is not None and math.isfinite(clock_offset_s):
                self._web_serial_clock_offset_s = float(clock_offset_s)
            elif not connected:
                self._web_serial_clock_offset_s = None

    def connect_direct_serial(self, port: str, baud: int = 115200) -> Dict[str, Any]:
        """Open a direct WSL serial reader (e.g. ``/dev/ttyUSB0``) safely serialized against races."""
        with self._serial_lock:
            prev = self.direct_serial
            self.direct_serial = None
            if prev is not None:
                prev.stop()
            decoder = self.tb100_decoders["direct_serial"]
            decoder.reset()
            reader = DirectSerialReader(
                port=str(port),
                baud=int(baud),
                decoder=decoder,
                on_frame=self._on_tb100,
                source="direct_serial",
            )
            self.direct_serial = reader
            status = reader.start()
            return {
                "ok": status.get("error") is None,
                **status,
            }

    def disconnect_direct_serial(self) -> Dict[str, Any]:
        with self._serial_lock:
            reader = self.direct_serial
            self.direct_serial = None
            if reader is not None:
                reader.stop()
            self.tb100_decoders["direct_serial"].reset()
        return {"ok": True, "connected": False, "error": None}

    def _clear_stream_buffers_locked(self) -> None:
        self._latest_mxtp02 = None
        self._latest_mxtp23 = None
        self._latest_tb100 = None
        self._ring_mxtp02.clear()
        self._ring_mxtp23.clear()
        self._ring_tb100.clear()
        self._ts_mxtp02.clear()
        self._ts_mxtp23.clear()
        self._ts_tb100.clear()
        self._mxtp02_last_sc = None
        self._mxtp02_last_perf = None
        self._mxtp23_last_perf = None
        self._tb100_last_perf = None
        self._mxtp02_packets = 0
        self._mxtp02_drops = 0
        self._mxtp23_packets = 0
        self._tb100_packets = 0
        self._tb100_crc_errors = 0
        self._tb100_source = "none"
        self._tb_drift_cache_ppm = None
        self._tb_drift_cache_perf = -1e9
        self._tb100_source_last_perf.clear()
        for dec in self.tb100_decoders.values():
            dec.reset()

    def set_mock_mode(
        self,
        enabled: bool,
        scenario: str = "studio_demo",
        source_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        want = bool(enabled)
        norm_scenario = str(scenario or "studio_demo")
        norm_source = str(source_dir) if source_dir else None
        if want:
            cur = self.mock_player.get_status()
            if (
                cur.get("enabled")
                and cur.get("scenario") == norm_scenario
                and cur.get("source_dir") == norm_source
            ):
                return {"ok": True, **cur}
        # Always stop any running mock thread BEFORE clearing buffers so no trailing
        # mock frame can repopulate state after the reset.
        status = self.mock_player.stop()
        with self._lock:
            self._clear_stream_buffers_locked()
        if want:
            status = self.mock_player.start(scenario=norm_scenario, source_dir=norm_source)
        return {"ok": True, **status}

    def trigger_mock_action(self, action: str) -> Dict[str, Any]:
        return self.mock_player.trigger_action(action)

    def get_latest(self) -> Dict[str, Optional[Dict[str, Any]]]:
        with self._lock:
            return {
                "mxtp02": self._latest_mxtp02,
                "mxtp23": self._latest_mxtp23,
                "tb100": self._latest_tb100,
            }

    def get_ring_buffers(
        self,
        duration_s: float = 10.0,
        streams: Optional[Sequence[str]] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        dur = max(0.0, float(duration_s))
        now_perf = time.perf_counter()
        want = set(streams) if streams is not None else {"mxtp02", "mxtp23", "tb100"}

        def _slice_buf(buf: Deque[Dict[str, Any]]) -> List[Dict[str, Any]]:
            if not buf:
                return []
            ref_t = max(now_perf, float(buf[-1]["perf_ts_s"]))
            cutoff = ref_t - dur
            # Reverse-walk from newest so short slices (e.g. 1s) are O(window) instead of O(maxlen).
            # Include a 0.1s slew margin before early-breaking to preserve exactness under tiny jitter.
            stop_t = cutoff - 0.1
            tail: List[Dict[str, Any]] = []
            for f in reversed(buf):
                ts = float(f["perf_ts_s"])
                if ts >= cutoff:
                    tail.append(f)
                elif ts < stop_t:
                    break
            tail.reverse()
            return tail

        out: Dict[str, List[Dict[str, Any]]] = {}
        with self._lock:
            if "mxtp02" in want:
                out["mxtp02"] = _slice_buf(self._ring_mxtp02)
            if "mxtp23" in want:
                out["mxtp23"] = _slice_buf(self._ring_mxtp23)
            if "tb100" in want:
                out["tb100"] = _slice_buf(self._ring_tb100)
        return out

    def get_health(self) -> Dict[str, Any]:
        """Return complete sensor health & actionable alert payload per #8 Section 3."""
        now_perf = time.perf_counter()
        relay_st = self.relay_server.get_status()
        mock_st = self.mock_player.get_status()
        mock_enabled = bool(mock_st["enabled"])

        with self._lock:
            # Xsens MXTP02 pose health
            if self._mxtp02_last_perf is not None:
                m02_age_s = max(0.0, now_perf - self._mxtp02_last_perf)
                m02_connected = m02_age_s < _CONNECTED_TIMEOUT_S
                m02_age_ms = round(min(m02_age_s * 1000.0, 99999.0), 1)
            else:
                m02_connected = False
                m02_age_ms = 0.0
            m02_hz = _compute_rate_hz(self._ts_mxtp02, now_perf) if m02_connected else 0.0
            m02_packets = self._mxtp02_packets
            m02_drops = self._mxtp02_drops
            m02_source = self._mxtp02_source if m02_connected else ("mock" if mock_enabled else "none")
            m02_error = None if (m02_connected or mock_enabled) else self.udp_receiver.error

            # Xsens MXTP23 tracker health
            if self._mxtp23_last_perf is not None:
                m23_age_s = max(0.0, now_perf - self._mxtp23_last_perf)
                m23_connected = m23_age_s < _CONNECTED_TIMEOUT_S
                m23_age_ms = round(min(m23_age_s * 1000.0, 99999.0), 1)
            else:
                m23_connected = False
                m23_age_ms = 0.0
            m23_hz = _compute_rate_hz(self._ts_mxtp23, now_perf) if m23_connected else 0.0
            m23_packets = self._mxtp23_packets

            latest_trackers = (
                self._latest_mxtp23.get("trackers", {})
                if (m23_connected and self._latest_mxtp23 is not None)
                else {}
            )
            total_trackers = len(latest_trackers)
            imu6_present = [sid in latest_trackers for sid in XSENS_6IMU_SEGMENT_IDS]
            imu6_names = list(XSENS_6IMU_NAMES)
            imu6_missing = [
                name for name, ok in zip(imu6_names, imu6_present) if not ok
            ]
            full17_ids = list(XSENS_17_TRACKER_IDS)
            full17_names = list(XSENS_17_TRACKER_NAMES)
            full17_sparse6_mask = list(XSENS_17_SPARSE6_MASK)
            full17_present = [sid in latest_trackers for sid in XSENS_17_TRACKER_IDS]
            full17_missing = [
                name for name, ok in zip(full17_names, full17_present) if not ok
            ]
            full17_count = sum(1 for ok in full17_present if ok)
            gt11_missing = [
                name
                for name, ok, is_s6 in zip(full17_names, full17_present, full17_sparse6_mask)
                if (not ok) and (not is_s6)
            ]
            right_hand_id, left_hand_id = XSENS_HAND_SEGMENT_IDS
            hand_trackers = {
                "right": right_hand_id in latest_trackers,
                "left": left_hand_id in latest_trackers,
            }

            # TB100 object IMU health
            if self._tb100_last_perf is not None:
                tb_age_s = max(0.0, now_perf - self._tb100_last_perf)
                tb_connected = tb_age_s < _CONNECTED_TIMEOUT_S
                tb_age_ms = round(min(tb_age_s * 1000.0, 99999.0), 1)
            else:
                tb_connected = False
                tb_age_ms = 0.0
            tb_hz = _compute_rate_hz(self._ts_tb100, now_perf) if tb_connected else 0.0
            tb_packets = self._tb100_packets
            tb_crc_errors = self._tb100_crc_errors
            tb_latest = self._latest_tb100 if tb_connected else None
            tb_qos = int(tb_latest["qos"]) if tb_latest is not None else 0
            tb_temp_c = float(tb_latest["temp_c"]) if tb_latest is not None else None
            tb_device_id = (
                str(tb_latest["device_id"])
                if (tb_latest is not None and tb_latest.get("device_id"))
                else None
            )
            tb_source = self._tb100_source if tb_connected else ("mock" if mock_enabled else "none")
            ds_snap = self.direct_serial
            tb_error = (
                ds_snap.error
                if (ds_snap is not None and not tb_connected and not mock_enabled)
                else None
            )
            active_tb_transports = sorted(
                src
                for src, ts in self._tb100_source_last_perf.items()
                if (now_perf - ts) < _CONNECTED_TIMEOUT_S
            )
            need_drift = (
                tb_connected
                and len(self._ring_tb100) >= 40
                and (
                    self._tb_drift_cache_ppm is None
                    or (now_perf - self._tb_drift_cache_perf) >= 2.0
                )
            )
            if need_drift:
                recent_tb_list = list(itertools.islice(reversed(self._ring_tb100), 400))
                recent_tb_list.reverse()
            else:
                recent_tb_list = None
            if not tb_connected:
                self._tb_drift_cache_ppm = None
                self._tb_drift_cache_perf = -1e9
            cached_drift_ppm = self._tb_drift_cache_ppm

            ws_connected = self._web_serial_connected
            if ws_connected and self._web_serial_last_perf is not None:
                if (now_perf - self._web_serial_last_perf) > 15.0:
                    ws_connected = False
            ws_rtt = self._web_serial_rtt_ms
            ws_offset = self._web_serial_clock_offset_s

        if recent_tb_list is not None:
            tb_drift_ppm = _estimate_tb100_drift_ppm(recent_tb_list)
            with self._lock:
                self._tb_drift_cache_ppm = tb_drift_ppm
                self._tb_drift_cache_perf = now_perf
        else:
            tb_drift_ppm = cached_drift_ppm

        # Build actionable alerts list
        alerts: List[Dict[str, str]] = []
        if mock_enabled:
            alerts.append(
                {
                    "id": "mock_active",
                    "severity": "info",
                    "title": "Simulator Mode Active",
                    "detail": (
                        f"Streaming deterministic 60 Hz Xsens (17 trackers) + 133 Hz TB100 "
                        f"[action: {mock_st['active_action']}]."
                    ),
                }
            )

        if m02_connected and not m23_connected:
            alerts.append(
                {
                    "id": "mxtp23_missing",
                    "severity": "error",
                    "title": "Xsens 6-IMU Trackers (MXTP23) Missing",
                    "detail": (
                        "MXTP02 pose is streaming, but MXTP23 is not arriving. "
                        "Enable 'Motion Tracker Kinematics' in Xsens MVN Network Streamer."
                    ),
                }
            )

        if m23_connected and imu6_missing:
            alerts.append(
                {
                    "id": "imu6_missing_trackers",
                    "severity": "error",
                    "title": f"Missing Required Body Trackers ({len(imu6_missing)}/6)",
                    "detail": (
                        "Missing IMUHOI body trackers: "
                        + ", ".join(imu6_missing)
                        + ". Verify MTw battery, RF link, and MVN segment assignment."
                    ),
                }
            )

        if m23_connected and gt11_missing:
            alerts.append(
                {
                    "id": "xsens_gt11_missing_trackers",
                    "severity": "warning",
                    "title": f"Missing Full-Body GT Trackers ({len(gt11_missing)}/11)",
                    "detail": (
                        "Missing non-sparse-6 Xsens full-body GT trackers: "
                        + ", ".join(gt11_missing)
                        + ". Check MTw battery, RF link, and MVN segment assignment."
                    ),
                }
            )

        if m23_connected and (not hand_trackers["right"]) and (not hand_trackers["left"]):
            alerts.append(
                {
                    "id": "hand_trackers_missing",
                    "severity": "warning",
                    "title": "Hand Trackers (RightHand 11 / LeftHand 15) Missing",
                    "detail": "Dynamic 3D Gyro-Yaw calibration will fall back to MXTP02 hand differentiation.",
                }
            )

        if not mock_enabled:
            wsl_ip = self._wsl_ip_cache or get_wsl_eth0_ip()
            if self.udp_receiver.error and not relay_st["connected"]:
                alerts.append(
                    {
                        "id": "xsens_udp_bind_error",
                        "severity": "warning",
                        "title": f"Xsens UDP Port {self.udp_port} Unavailable",
                        "detail": str(self.udp_receiver.error),
                    }
                )
            if relay_st.get("error"):
                alerts.append(
                    {
                        "id": "relay_bind_error",
                        "severity": "warning",
                        "title": f"Windows Relay Port {self.relay_port} Unavailable",
                        "detail": str(relay_st["error"]),
                    }
                )
            if not m02_connected:
                alerts.append(
                    {
                        "id": "xsens_disconnected",
                        "severity": "warning",
                        "title": "Xsens MVN Not Connected",
                        "detail": (
                            f"Send MVN UDP to {wsl_ip}:{self.udp_port} or run "
                            "demo/scripts/win_sensor_relay.ps1 on Windows."
                        ),
                    }
                )
            if not tb_connected:
                alerts.append(
                    {
                        "id": "tb100_disconnected",
                        "severity": "warning",
                        "title": "TB100 Object IMU Not Connected",
                        "detail": (
                            "Connect via Browser Web Serial, run win_sensor_relay.ps1 on Windows, "
                            "or attach a WSL /dev/tty* serial port."
                        ),
                    }
                )
            if tb_error:
                alerts.append(
                    {
                        "id": "tb100_serial_error",
                        "severity": "error",
                        "title": "Direct Serial Connection Error",
                        "detail": str(tb_error),
                    }
                )

        if (not mock_enabled) and len(active_tb_transports) > 1:
            alerts.append(
                {
                    "id": "tb100_multiple_transports",
                    "severity": "warning",
                    "title": f"Multiple TB100 Transports Active ({', '.join(active_tb_transports)})",
                    "detail": (
                        f"Locked onto '{tb_source}' to prevent clock/frame interleaving. "
                        "Disconnect unused TB100 transports."
                    ),
                }
            )

        if tb_crc_errors >= 5 or (tb_packets > 20 and tb_crc_errors / max(1, tb_packets) > 0.02):
            alerts.append(
                {
                    "id": "tb100_crc_errors",
                    "severity": "warning",
                    "title": f"High TB100 CRC Errors ({tb_crc_errors})",
                    "detail": "Check USB serial cable integrity, 115200 baud setting, or RF interference.",
                }
            )

        # Compute overall studio status
        if mock_enabled:
            overall = "mock"
        elif m02_connected and m23_connected and (not imu6_missing) and tb_connected:
            overall = "ok"
        elif (not m02_connected) and (not m23_connected) and (not tb_connected):
            overall = "disconnected"
        else:
            overall = "degraded"

        return {
            "overall": overall,
            "xsens_pose": {
                "connected": m02_connected,
                "hz": m02_hz,
                "age_ms": m02_age_ms,
                "packets": m02_packets,
                "drops": m02_drops,
                "source": m02_source,
                "error": m02_error,
            },
            "xsens_trackers": {
                "connected": m23_connected,
                "hz": m23_hz,
                "age_ms": m23_age_ms,
                "packets": m23_packets,
                "total_trackers": total_trackers,
                "imu6_present": imu6_present,
                "imu6_names": imu6_names,
                "imu6_missing": imu6_missing,
                "full17_ids": full17_ids,
                "full17_names": full17_names,
                "full17_present": full17_present,
                "full17_missing": full17_missing,
                "full17_count": full17_count,
                "full17_sparse6_mask": full17_sparse6_mask,
                "hand_trackers": hand_trackers,
            },
            "tb100": {
                "connected": tb_connected,
                "hz": tb_hz,
                "age_ms": tb_age_ms,
                "packets": tb_packets,
                "crc_errors": tb_crc_errors,
                "qos": tb_qos,
                "temp_c": tb_temp_c,
                "drift_ppm": tb_drift_ppm,
                "device_id": tb_device_id,
                "source": tb_source,
                "error": tb_error,
            },
            "relay": {
                "connected": bool(relay_st["connected"]),
                "clients": int(relay_st["clients"]),
                "port": int(relay_st["port"]),
                "last_seen_age_ms": relay_st["last_seen_age_ms"],
            },
            "web_serial": {
                "connected": ws_connected,
                "rtt_ms": ws_rtt,
                "clock_offset_s": ws_offset,
            },
            "mock": {
                "enabled": mock_enabled,
                "scenario": str(mock_st["scenario"]),
                "active_action": str(mock_st["active_action"]),
            },
            "alerts": alerts,
        }
