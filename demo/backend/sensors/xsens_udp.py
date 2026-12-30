"""Xsens MVN Network Streamer UDP receiver and shared binary MXTP stream decoder.

Supports both direct WSL UDP ingestion (0.0.0.0:9763) and Windows relay packets
through the exact same ``MvnStreamDecoder`` instance, emitting canonical ``mxtp02``
(quaternion pose) and ``mxtp23`` (17-tracker kinematics) frame dictionaries.
"""

from __future__ import annotations

import math
import socket
import struct
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_PORT = 9763
HEADER_SIZE = 24
HEADER_STRUCT = struct.Struct(">6sIBBIBBBBHH")
POSE_QUAT_STRUCT = struct.Struct(">Ifffffff")
TRACKER_KINEMATICS_STRUCT = struct.Struct(">Iffffffffffffffff")

BODY_SEGMENTS: Tuple[str, ...] = (
    "Pelvis",
    "L5",
    "L3",
    "T12",
    "T8",
    "Neck",
    "Head",
    "Right Shoulder",
    "Right Upper Arm",
    "Right Forearm",
    "Right Hand",
    "Left Shoulder",
    "Left Upper Arm",
    "Left Forearm",
    "Left Hand",
    "Right Upper Leg",
    "Right Lower Leg",
    "Right Foot",
    "Right Toe",
    "Left Upper Leg",
    "Left Lower Leg",
    "Left Foot",
    "Left Toe",
)

FINGER_SEGMENTS: Tuple[str, ...] = (
    "Carpus",
    "First Metacarpal",
    "First Proximal Phalange",
    "First Distal Phalange",
    "Second Metacarpal",
    "Second Proximal Phalange",
    "Second Middle Phalange",
    "Second Distal Phalange",
    "Third Metacarpal",
    "Third Proximal Phalange",
    "Third Middle Phalange",
    "Third Distal Phalange",
    "Fourth Metacarpal",
    "Fourth Proximal Phalange",
    "Fourth Middle Phalange",
    "Fourth Distal Phalange",
    "Fifth Metacarpal",
    "Fifth Proximal Phalange",
    "Fifth Middle Phalange",
    "Fifth Distal Phalange",
)


class MvnPacketError(ValueError):
    """Raised when a datagram is malformed or shorter than declared by MXTP header."""


@dataclass(frozen=True)
class MvnHeader:
    packet_id: str
    message_type: str
    sample_counter: int
    datagram_counter_raw: int
    datagram_index: int
    datagram_is_last: bool
    number_of_items: int
    time_code_ms: int
    character_id: int
    body_segment_count: int
    prop_count: int
    finger_segment_count: int
    reserved: int
    payload_size: int
    actual_payload_size: int
    payload_size_ok: bool
    valid_mxtp: bool


@dataclass
class DatagramPart:
    header: MvnHeader
    payload: bytes
    host_ts_s: float
    perf_ts_s: float
    source: str


@dataclass
class PendingSample:
    first_seen_perf_s: float
    parts: Dict[int, DatagramPart]
    last_index: Optional[int] = None


def parse_datagram(data: bytes) -> Tuple[MvnHeader, bytes]:
    """Decode the 24-byte big-endian Xsens MVN MXTP header and return ``(header, payload)``."""
    if len(data) < HEADER_SIZE:
        raise MvnPacketError(f"datagram too short: {len(data)} bytes")

    (
        packet_id_bytes,
        sample_counter,
        datagram_counter_raw,
        number_of_items,
        time_code_ms,
        character_id,
        body_segment_count,
        prop_count,
        finger_segment_count,
        reserved,
        payload_size,
    ) = HEADER_STRUCT.unpack_from(data, 0)

    packet_id = packet_id_bytes.decode("ascii", errors="replace")
    message_type = packet_id[4:6] if len(packet_id) == 6 else ""
    valid_mxtp = packet_id.startswith("MXTP") and len(packet_id) == 6
    actual_payload_size = max(0, len(data) - HEADER_SIZE)
    if actual_payload_size < payload_size:
        raise MvnPacketError(
            f"{packet_id}: payload shorter than header declares ({actual_payload_size} < {payload_size})"
        )
    payload_size_ok = actual_payload_size == payload_size
    payload = data[HEADER_SIZE : HEADER_SIZE + payload_size]

    header = MvnHeader(
        packet_id=packet_id,
        message_type=message_type,
        sample_counter=int(sample_counter),
        datagram_counter_raw=int(datagram_counter_raw),
        datagram_index=int(datagram_counter_raw & 0x7F),
        datagram_is_last=bool(datagram_counter_raw & 0x80),
        number_of_items=int(number_of_items),
        time_code_ms=int(time_code_ms),
        character_id=int(character_id),
        body_segment_count=int(body_segment_count),
        prop_count=int(prop_count),
        finger_segment_count=int(finger_segment_count),
        reserved=int(reserved),
        payload_size=int(payload_size),
        actual_payload_size=int(actual_payload_size),
        payload_size_ok=payload_size_ok,
        valid_mxtp=valid_mxtp,
    )
    return header, payload


def _read_mvn_string(payload: bytes, offset: int) -> Tuple[str, int]:
    if offset + 4 > len(payload):
        raise MvnPacketError("payload ended before string length")
    (length,) = struct.unpack_from(">i", payload, offset)
    offset += 4
    if length < 0 or offset + length > len(payload):
        raise MvnPacketError(f"invalid MVN string length: {length}")
    text = payload[offset : offset + length].decode("utf-8", errors="replace")
    return text, offset + length


def _infer_segment_id_base(segment_ids: Sequence[int], body_segment_count: int) -> str:
    if not segment_ids:
        return "one"
    check_slice = segment_ids[:body_segment_count] if body_segment_count > 0 else segment_ids
    id_set = set(check_slice)
    if 0 in id_set:
        return "zero"
    return "one"


def _validate_quat_wxyz(qw: float, qx: float, qy: float, qz: float) -> Optional[np.ndarray]:
    if not (math.isfinite(qw) and math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz)):
        return None
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm < 1e-8:
        return None
    inv = 1.0 / norm
    return np.array((qw * inv, qx * inv, qy * inv, qz * inv), dtype=np.float64)


def _parse_scale_payload(parts: Sequence[DatagramPart]) -> Dict[str, Any]:
    segments: List[Dict[str, Any]] = []
    points: List[Dict[str, Any]] = []
    for part in parts:
        payload = part.payload
        offset = 0
        if len(payload) < 4:
            continue
        try:
            (seg_count,) = struct.unpack_from(">I", payload, offset)
            offset += 4
            for _ in range(seg_count):
                name, offset = _read_mvn_string(payload, offset)
                x, y, z = struct.unpack_from(">fff", payload, offset)
                offset += 12
                segments.append({"name": name, "pos_m": [float(x), float(y), float(z)]})
            if offset + 4 <= len(payload):
                (point_count,) = struct.unpack_from(">I", payload, offset)
                offset += 4
                for _ in range(point_count):
                    seg_id, pt_id = struct.unpack_from(">HH", payload, offset)
                    offset += 4
                    name, offset = _read_mvn_string(payload, offset)
                    flags, x, y, z = struct.unpack_from(">Ifff", payload, offset)
                    offset += 16
                    points.append(
                        {
                            "segment_id": int(seg_id),
                            "point_id": int(pt_id),
                            "name": name,
                            "flags": int(flags),
                            "pos_m": [float(x), float(y), float(z)],
                        }
                    )
        except (struct.error, MvnPacketError):
            continue
    return {
        "host_ts_s": float(parts[0].host_ts_s),
        "perf_ts_s": float(parts[0].perf_ts_s),
        "sample_counter": int(parts[0].header.sample_counter),
        "character_id": int(parts[0].header.character_id),
        "segments": segments,
        "points": points,
    }


def _parse_timecode_payload(parts: Sequence[DatagramPart]) -> Dict[str, Any]:
    tc_str = ""
    for part in parts:
        try:
            tc_str, _ = _read_mvn_string(part.payload, 0)
        except MvnPacketError:
            tc_str = part.payload.decode("ascii", errors="replace").strip("\x00")
    return {
        "host_ts_s": float(parts[0].host_ts_s),
        "perf_ts_s": float(parts[0].perf_ts_s),
        "sample_counter": int(parts[0].header.sample_counter),
        "time_code_ms": int(parts[0].header.time_code_ms),
        "character_id": int(parts[0].header.character_id),
        "timecode": tc_str,
    }


class MvnStreamDecoder:
    """Thread-safe multi-datagram MXTP reassembler and decoder shared across UDP & Relay."""

    def __init__(
        self,
        on_mxtp02: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_mxtp23: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_scale: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_timecode: Optional[Callable[[Dict[str, Any]], None]] = None,
        pending_timeout_s: float = 0.08,
        character_id: Optional[int] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._on_mxtp02 = on_mxtp02
        self._on_mxtp23 = on_mxtp23
        self._on_scale = on_scale
        self._on_timecode = on_timecode
        self.pending_timeout_s = float(pending_timeout_s)
        self.character_id = character_id

        self._pending: Dict[Tuple[str, int, int], PendingSample] = {}
        self.stats: Counter = Counter()
        self.latest_scale: Optional[Dict[str, Any]] = None
        self.latest_timecode: Optional[Dict[str, Any]] = None

    def reset(self) -> None:
        with self._lock:
            self._pending.clear()
            self.stats.clear()

    def feed_datagram(
        self,
        data: bytes,
        host_ts_s: Optional[float] = None,
        perf_ts_s: Optional[float] = None,
        source: str = "udp",
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """Parse one raw UDP datagram, reassembling split MXTP samples.

        Returns a list of ``(kind, frame_dict)`` pairs decoded by this datagram
        (e.g. ``("mxtp02", {...})`` or ``("mxtp23", {...})``).
        """
        now_wall = time.time() if host_ts_s is None else float(host_ts_s)
        now_perf = time.perf_counter() if perf_ts_s is None else float(perf_ts_s)

        emitted: List[Tuple[str, Dict[str, Any]]] = []
        with self._lock:
            self.stats["packets"] += 1
            try:
                header, payload = parse_datagram(data)
            except MvnPacketError:
                self.stats["packet_parse_errors"] += 1
                return emitted

            if not header.valid_mxtp:
                self.stats["invalid_mxtp"] += 1
                return emitted

            if self.character_id is not None and header.character_id != self.character_id:
                self.stats["ignored_character"] += 1
                return emitted

            part = DatagramPart(
                header=header,
                payload=payload,
                host_ts_s=now_wall,
                perf_ts_s=now_perf,
                source=source,
            )
            self._handle_part_locked(part, emitted)
            self._flush_stale_locked(now_perf, emitted)

        self._dispatch_callbacks(emitted)
        return emitted

    def flush_stale(self, now_perf_s: Optional[float] = None) -> List[Tuple[str, Dict[str, Any]]]:
        now_perf = time.perf_counter() if now_perf_s is None else float(now_perf_s)
        emitted: List[Tuple[str, Dict[str, Any]]] = []
        with self._lock:
            self._flush_stale_locked(now_perf, emitted)
        self._dispatch_callbacks(emitted)
        return emitted

    def _dispatch_callbacks(self, emitted: Sequence[Tuple[str, Dict[str, Any]]]) -> None:
        for kind, frame in emitted:
            if kind == "mxtp02" and self._on_mxtp02 is not None:
                self._on_mxtp02(frame)
            elif kind == "mxtp23" and self._on_mxtp23 is not None:
                self._on_mxtp23(frame)
            elif kind == "mxtp13" and self._on_scale is not None:
                self._on_scale(frame)
            elif kind == "mxtp25" and self._on_timecode is not None:
                self._on_timecode(frame)

    def _handle_part_locked(
        self,
        part: DatagramPart,
        emitted: List[Tuple[str, Dict[str, Any]]],
    ) -> None:
        h = part.header
        key = (h.packet_id, h.character_id, h.sample_counter)

        # Single-datagram sample OR trailing 0x80 terminator (common in MXTP13 scale bursts).
        if h.datagram_is_last and h.datagram_index == 0:
            existing = self._pending.pop(key, None)
            if existing is not None:
                sorted_indices = sorted(existing.parts)
                parts = [existing.parts[i] for i in sorted_indices] + [part]
                self._decode_sample_locked(parts, emitted)
                return
            self._decode_sample_locked([part], emitted)
            return

        state = self._pending.get(key)
        if state is None:
            state = PendingSample(first_seen_perf_s=part.perf_ts_s, parts={})
            self._pending[key] = state
        if h.datagram_index in state.parts:
            self.stats["duplicate_datagrams"] += 1
        state.parts[h.datagram_index] = part
        if h.datagram_is_last:
            state.last_index = h.datagram_index

        if state.last_index is not None:
            expected = set(range(state.last_index + 1))
            if expected.issubset(state.parts):
                parts = [state.parts[i] for i in sorted(expected)]
                del self._pending[key]
                self._decode_sample_locked(parts, emitted)

    def _flush_stale_locked(
        self,
        now_perf_s: float,
        emitted: List[Tuple[str, Dict[str, Any]]],
    ) -> None:
        if not self._pending:
            return
        stale_keys = [
            key
            for key, state in self._pending.items()
            if (now_perf_s - state.first_seen_perf_s) >= self.pending_timeout_s
        ]
        for key in stale_keys:
            state = self._pending.pop(key)
            packet_id = key[0]
            if packet_id in ("MXTP02", "MXTP23"):
                # Discard timed-out incomplete pose/tracker samples instead of
                # dispatching stale late frames out-of-order.
                self.stats["incomplete_samples_dropped"] += 1
                self.stats[f"{packet_id.lower()}_incomplete_dropped"] += 1
                continue
            self.stats["incomplete_samples_flushed"] += 1
            self._decode_sample_locked(list(state.parts.values()), emitted)

    def _decode_sample_locked(
        self,
        parts: Sequence[DatagramPart],
        emitted: List[Tuple[str, Dict[str, Any]]],
    ) -> None:
        if not parts:
            return
        ordered = sorted(
            parts,
            key=lambda p: (
                1 if (len(parts) > 1 and p.header.datagram_is_last and p.header.datagram_index == 0) else 0,
                p.header.datagram_index,
            ),
        )
        first = ordered[0]
        mtype = first.header.message_type
        self.stats["samples_decoded"] += 1
        self.stats[f"type_{mtype}"] += 1

        if mtype == "02":
            frame = self._decode_mxtp02(ordered)
            if frame is not None:
                self.stats["mxtp02_samples"] += 1
                emitted.append(("mxtp02", frame))
        elif mtype == "23":
            frame = self._decode_mxtp23(ordered)
            if frame is not None:
                self.stats["mxtp23_samples"] += 1
                emitted.append(("mxtp23", frame))
        elif mtype == "13":
            scale_info = _parse_scale_payload(ordered)
            self.latest_scale = scale_info
            emitted.append(("mxtp13", scale_info))
        elif mtype == "25":
            tc_info = _parse_timecode_payload(ordered)
            self.latest_timecode = tc_info
            emitted.append(("mxtp25", tc_info))

    def _decode_mxtp02(self, parts: Sequence[DatagramPart]) -> Optional[Dict[str, Any]]:
        raw_records: List[Tuple[int, float, float, float, float, float, float, float]] = []
        fmt = POSE_QUAT_STRUCT
        for part in parts:
            max_items = min(part.header.number_of_items, len(part.payload) // fmt.size)
            for idx in range(max_items):
                rec = fmt.unpack_from(part.payload, idx * fmt.size)
                raw_records.append(rec)

        if not raw_records:
            return None

        h0 = parts[0].header
        raw_ids = [int(rec[0]) for rec in raw_records]
        id_base = _infer_segment_id_base(raw_ids, h0.body_segment_count)

        segment_positions: Dict[int, np.ndarray] = {}
        segment_quats_wxyz: Dict[int, np.ndarray] = {}
        isfinite = math.isfinite
        sqrt = math.sqrt
        np_array = np.array
        f64 = np.float64
        zero_base = id_base == "zero"
        for rec in raw_records:
            raw_id, px, py, pz, qw, qx, qy, qz = rec
            if not (
                isfinite(px) and isfinite(py) and isfinite(pz)
                and isfinite(qw) and isfinite(qx) and isfinite(qy) and isfinite(qz)
            ):
                self.stats["invalid_records"] += 1
                continue
            qnorm = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if qnorm < 1e-8:
                self.stats["invalid_records"] += 1
                continue
            inv = 1.0 / qnorm
            seg_id = int(raw_id) + 1 if zero_base else int(raw_id)
            segment_positions[seg_id] = np_array((px, py, pz), dtype=f64)
            segment_quats_wxyz[seg_id] = np_array((qw * inv, qx * inv, qy * inv, qz * inv), dtype=f64)

        if not segment_positions:
            self.stats["rejected_samples"] += 1
            return None

        has_fingers = bool(h0.finger_segment_count > 0 or len(segment_positions) > len(BODY_SEGMENTS))
        ref = parts[-1]
        return {
            "host_ts_s": float(ref.host_ts_s),
            "perf_ts_s": float(ref.perf_ts_s),
            "sample_counter": int(h0.sample_counter),
            "time_code_ms": int(h0.time_code_ms),
            "character_id": int(h0.character_id),
            "has_fingers": has_fingers,
            "source": str(ref.source),
            "segment_positions": segment_positions,
            "segment_quats_wxyz": segment_quats_wxyz,
        }

    def _decode_mxtp23(self, parts: Sequence[DatagramPart]) -> Optional[Dict[str, Any]]:
        raw_records: List[Tuple[Any, ...]] = []
        fmt = TRACKER_KINEMATICS_STRUCT
        for part in parts:
            max_items = min(part.header.number_of_items, len(part.payload) // fmt.size)
            for idx in range(max_items):
                rec = fmt.unpack_from(part.payload, idx * fmt.size)
                raw_records.append(rec)

        if not raw_records:
            return None

        h0 = parts[0].header
        raw_ids = [int(rec[0]) for rec in raw_records]
        id_base = _infer_segment_id_base(raw_ids, h0.body_segment_count)

        trackers: Dict[int, Dict[str, np.ndarray]] = {}
        isfinite = math.isfinite
        sqrt = math.sqrt
        np_array = np.array
        f64 = np.float64
        zero_base = id_base == "zero"
        for rec in raw_records:
            (
                raw_id,
                qw, qx, qy, qz,
                fax, fay, faz,
                lax, lay, laz,
                gx, gy, gz,
                mx, my, mz,
            ) = rec
            if not (
                isfinite(qw) and isfinite(qx) and isfinite(qy) and isfinite(qz)
                and isfinite(fax) and isfinite(fay) and isfinite(faz)
                and isfinite(lax) and isfinite(lay) and isfinite(laz)
                and isfinite(gx) and isfinite(gy) and isfinite(gz)
                and isfinite(mx) and isfinite(my) and isfinite(mz)
            ):
                self.stats["invalid_records"] += 1
                continue
            qnorm = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if qnorm < 1e-8:
                self.stats["invalid_records"] += 1
                continue
            inv = 1.0 / qnorm
            seg_id = int(raw_id) + 1 if zero_base else int(raw_id)
            trackers[seg_id] = {
                "quat_wxyz": np_array((qw * inv, qx * inv, qy * inv, qz * inv), dtype=f64),
                "free_acc": np_array((fax, fay, faz), dtype=f64),
                "local_acc": np_array((lax, lay, laz), dtype=f64),
                "ang_vel": np_array((gx, gy, gz), dtype=f64),
                "mag": np_array((mx, my, mz), dtype=f64),
            }

        if not trackers:
            self.stats["rejected_samples"] += 1
            return None

        ref = parts[-1]
        return {
            "host_ts_s": float(ref.host_ts_s),
            "perf_ts_s": float(ref.perf_ts_s),
            "sample_counter": int(h0.sample_counter),
            "time_code_ms": int(h0.time_code_ms),
            "character_id": int(h0.character_id),
            "source": str(ref.source),
            "trackers": trackers,
        }


class XsensUdpReceiver:
    """Isolated background UDP listener feeding Xsens datagrams into ``MvnStreamDecoder``."""

    def __init__(
        self,
        decoder: MvnStreamDecoder,
        host: str = "0.0.0.0",
        port: int = DEFAULT_PORT,
        recv_bytes: int = 65535,
        socket_buffer_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        self.decoder = decoder
        self.host = str(host)
        self.port = int(port)
        self.recv_bytes = int(recv_bytes)
        self.socket_buffer_bytes = int(socket_buffer_bytes)

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sock: Optional[socket.socket] = None
        self._lock = threading.RLock()
        self.bound: bool = False
        self.error: Optional[str] = None
        self.packets_received: int = 0

    def start(self) -> bool:
        """Bind UDP socket and launch background thread. Never raises on bind failure."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self.bound
            self._stop_event.clear()
            self.error = None
            self.bound = False

            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if self.socket_buffer_bytes > 0:
                    try:
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.socket_buffer_bytes)
                    except OSError:
                        pass
                sock.bind((self.host, self.port))
                sock.settimeout(0.2)
            except OSError as exc:
                self.error = f"Failed to bind Xsens UDP {self.host}:{self.port} ({exc})"
                try:
                    sock.close()
                except OSError:
                    pass
                return False

            self._sock = sock
            self.bound = True
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"xsens-udp-{self.port}",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            sock = self._sock
            self._sock = None
            self.bound = False
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._thread = None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            sock = self._sock
            if sock is None:
                break
            try:
                data, _addr = sock.recvfrom(self.recv_bytes)
            except socket.timeout:
                self.decoder.flush_stale()
                continue
            except OSError as exc:
                if not self._stop_event.is_set():
                    self.error = f"Xsens UDP receive error: {exc}"
                break

            perf_ts_s = time.perf_counter()
            host_ts_s = time.time()
            self.packets_received += 1
            try:
                self.decoder.feed_datagram(
                    data,
                    host_ts_s=host_ts_s,
                    perf_ts_s=perf_ts_s,
                    source="udp",
                )
            except Exception as exc:
                self.error = f"Xsens decode error: {exc}"

    def get_status(self) -> Dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "bound": self.bound,
            "packets_received": self.packets_received,
            "error": self.error,
        }


def pack_mxtp02_datagram(
    segment_positions: Dict[int, Sequence[float]],
    segment_quats_wxyz: Dict[int, Sequence[float]],
    sample_counter: int = 1,
    time_code_ms: int = 0,
    character_id: int = 0,
    body_segment_count: int = 23,
    finger_segment_count: int = 0,
    datagram_index: int = 0,
    datagram_is_last: bool = True,
) -> bytes:
    """Encode an ``MXTP02`` binary datagram (useful for testing and relay validation)."""
    seg_ids = sorted(segment_positions.keys())
    chunks = []
    for seg_id in seg_ids:
        pos = segment_positions[seg_id]
        q = segment_quats_wxyz[seg_id]
        chunks.append(
            POSE_QUAT_STRUCT.pack(
                int(seg_id),
                float(pos[0]),
                float(pos[1]),
                float(pos[2]),
                float(q[0]),
                float(q[1]),
                float(q[2]),
                float(q[3]),
            )
        )
    payload = b"".join(chunks)
    dc_raw = (int(datagram_index) & 0x7F) | (0x80 if datagram_is_last else 0x00)
    header = HEADER_STRUCT.pack(
        b"MXTP02",
        int(sample_counter) & 0xFFFFFFFF,
        dc_raw,
        len(seg_ids),
        int(time_code_ms) & 0xFFFFFFFF,
        int(character_id) & 0xFF,
        int(body_segment_count) & 0xFF,
        0,
        int(finger_segment_count) & 0xFF,
        0,
        len(payload),
    )
    return header + payload


def pack_mxtp23_datagram(
    trackers: Dict[int, Dict[str, Sequence[float]]],
    sample_counter: int = 1,
    time_code_ms: int = 0,
    character_id: int = 0,
    body_segment_count: int = 23,
    datagram_index: int = 0,
    datagram_is_last: bool = True,
) -> bytes:
    """Encode an ``MXTP23`` Motion Tracker Kinematics binary datagram."""
    seg_ids = sorted(trackers.keys())
    chunks = []
    for seg_id in seg_ids:
        tr = trackers[seg_id]
        q = tr["quat_wxyz"]
        fa = tr["free_acc"]
        la = tr["local_acc"]
        av = tr["ang_vel"]
        mg = tr.get("mag", (0.0, 0.0, 0.0))
        chunks.append(
            TRACKER_KINEMATICS_STRUCT.pack(
                int(seg_id),
                float(q[0]),
                float(q[1]),
                float(q[2]),
                float(q[3]),
                float(fa[0]),
                float(fa[1]),
                float(fa[2]),
                float(la[0]),
                float(la[1]),
                float(la[2]),
                float(av[0]),
                float(av[1]),
                float(av[2]),
                float(mg[0]),
                float(mg[1]),
                float(mg[2]),
            )
        )
    payload = b"".join(chunks)
    dc_raw = (int(datagram_index) & 0x7F) | (0x80 if datagram_is_last else 0x00)
    header = HEADER_STRUCT.pack(
        b"MXTP23",
        int(sample_counter) & 0xFFFFFFFF,
        dc_raw,
        len(seg_ids),
        int(time_code_ms) & 0xFFFFFFFF,
        int(character_id) & 0xFF,
        int(body_segment_count) & 0xFF,
        0,
        0,
        0,
        len(payload),
    )
    return header + payload
