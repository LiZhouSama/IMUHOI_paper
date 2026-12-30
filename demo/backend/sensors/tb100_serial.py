"""TB100 object IMU binary frame decoder and non-fatal direct WSL serial reader.

Exact wire protocol (73-byte frames):
  - Header: ``0xAA 0x55`` (2 B)
  - Payload length: ``0x44`` (68 B)
  - Subheader: ``0x2B 0xEC 0x41 0x00`` (4 B)
  - Payload: ``<I H h h H 4i 3i 3i 3h b B H H`` (64 B)
  - Trailer: Modbus CRC16 little-endian over ``frame[2:-2]`` (2 B)

Key fixes preserved over legacy code:
  - ``out_rate_hz = int(out_rate_i) * 10`` (datasheet unit is 10 Hz steps)
  - ``Uint32TimestampUnwrapper`` distinguishes genuine 71.6-minute wraps from device resets
  - Lazy ``import serial`` inside ``DirectSerialReader`` with auto-reconnect loop
"""

from __future__ import annotations

import struct
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


TB100_HEADER = b"\xAA\x55"
TB100_SUBHEADER = b"\x2b\xec\x41\x00"
TB100_EXPECTED_PAYLOAD_LEN = 0x44  # 68 bytes -> 73-byte total frame
TB100_PAYLOAD64_STRUCT = struct.Struct("<I H h h H 4i 3i 3i 3h b B H H")
TB100_GRAVITY_MPS2 = 9.794

UINT32_MOD = 1 << 32
UINT32_HALF = 1 << 31


def modbus_crc16(data: bytes) -> int:
    """Compute standard Modbus CRC-16 (poly 0xA001, init 0xFFFF)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


class Uint32TimestampUnwrapper:
    """Stateful uint32 -> epoch-scoped monotonic int64 microsecond unwrapper.

    Distinguishes genuine 71.6-minute ``0xFFFFFFFF -> 0x00000000`` counter wraps
    from TB100 hardware power-cycle / USB-replug resets. On a detected device reset,
    increments ``reset_epoch`` and starts a fresh hardware clock epoch at the new raw
    counter value instead of inventing a fake bridging interval across an outage.
    """

    def __init__(
        self,
        max_wrap_gap_us: int = 600_000_000,  # 10 min forward gap across 2^32 boundary
        reset_backward_threshold_us: int = 5_000_000,  # >5s sudden backward jump => reset
        default_step_us: int = 7500,  # kept for signature compatibility; never used to bridge resets
    ) -> None:
        self._max_wrap_gap_us = int(max_wrap_gap_us)
        self._reset_backward_threshold_us = int(reset_backward_threshold_us)
        self._default_step_us = int(default_step_us)
        self._last_raw: Optional[int] = None
        self._last_unwrapped: Optional[int] = None
        self._wrap_offset: int = 0
        self.wrap_count: int = 0
        self.reset_count: int = 0
        self.reset_epoch: int = 0

    def reset(self) -> None:
        self._last_raw = None
        self._last_unwrapped = None
        self._wrap_offset = 0
        self.wrap_count = 0
        self.reset_count = 0
        self.reset_epoch = 0

    def unwrap_with_epoch(self, raw_u32: int, *, advance: bool = True) -> Tuple[int, int]:
        """Return ``(unwrapped_us, reset_epoch)`` without fabricating intervals across resets."""
        cur = int(raw_u32) & 0xFFFFFFFF
        if self._last_raw is None or self._last_unwrapped is None:
            if advance:
                self._last_raw = cur
                self._last_unwrapped = cur
            return cur, self.reset_epoch

        prev = self._last_raw
        wrap_offset = self._wrap_offset
        is_wrap = False
        is_reset = False

        if cur >= prev:
            delta = cur - prev
            if delta > UINT32_HALF:
                # Possible tiny out-of-order packet right across a wrap boundary.
                back_across_wrap = UINT32_MOD - delta
                if wrap_offset >= UINT32_MOD and back_across_wrap <= self._reset_backward_threshold_us:
                    return (wrap_offset - UINT32_MOD) + cur, self.reset_epoch
                # Otherwise a wild forward jump > 35.8 min: treat as reset/discontinuity.
                is_reset = True
        else:
            back = prev - cur
            if back > UINT32_HALF:
                fwd_mod = (cur + UINT32_MOD) - prev
                if fwd_mod <= self._max_wrap_gap_us:
                    wrap_offset += UINT32_MOD
                    is_wrap = True
                else:
                    # Device reset from >2^31 back near zero.
                    is_reset = True
            elif back > self._reset_backward_threshold_us:
                # Device reset from <2^31 back near zero.
                is_reset = True
            else:
                # Tiny out-of-order jitter (<5 s): return without modifying epoch/offset.
                return wrap_offset + cur, self.reset_epoch

        if is_reset:
            new_epoch = self.reset_epoch + 1
            if advance:
                self._wrap_offset = 0
                self._last_raw = cur
                self._last_unwrapped = cur
                self.reset_epoch = new_epoch
                self.reset_count += 1
            return cur, new_epoch

        unwrapped = wrap_offset + cur
        if advance:
            self._wrap_offset = wrap_offset
            self._last_raw = cur
            self._last_unwrapped = unwrapped
            if is_wrap:
                self.wrap_count += 1
        return unwrapped, self.reset_epoch

    def unwrap(self, raw_u32: int, *, advance: bool = True) -> int:
        unwrapped, _ = self.unwrap_with_epoch(raw_u32, advance=advance)
        return int(unwrapped)


class TB100StreamDecoder:
    """Thread-safe streaming TB100 byte decoder shared by Relay, Web Serial & Direct Serial."""

    def __init__(self, max_buffer_bytes: int = 65536) -> None:
        self._lock = threading.RLock()
        self._buf = bytearray()
        self._max_buffer_bytes = int(max_buffer_bytes)
        self._ts_unwrapper = Uint32TimestampUnwrapper()
        self._last_valid_perf_ts: Optional[float] = None
        self._last_valid_host_ts: Optional[float] = None
        self._last_device_id: Optional[bytes] = None
        self.valid_frames: int = 0
        self.crc_errors: int = 0
        self.invalid_frames: int = 0
        self.resync_bytes: int = 0

    def reset(self) -> None:
        with self._lock:
            self._buf.clear()
            self._ts_unwrapper.reset()
            self._last_valid_perf_ts = None
            self._last_valid_host_ts = None
            self._last_device_id = None
            self.valid_frames = 0
            self.crc_errors = 0
            self.invalid_frames = 0
            self.resync_bytes = 0

    @property
    def wrap_count(self) -> int:
        return self._ts_unwrapper.wrap_count

    @property
    def reset_count(self) -> int:
        return self._ts_unwrapper.reset_count

    @property
    def reset_epoch(self) -> int:
        return self._ts_unwrapper.reset_epoch

    def feed_bytes(
        self,
        data: bytes,
        arrival_ts_s: Optional[float] = None,
        perf_ts_s: Optional[float] = None,
        source: str = "direct_serial",
    ) -> List[Dict[str, Any]]:
        """Append raw serial bytes and return all newly decoded ``tb100`` frame dicts."""
        if not data:
            return []
        wall_ts = time.time() if arrival_ts_s is None else float(arrival_ts_s)
        mono_ts = time.perf_counter() if perf_ts_s is None else float(perf_ts_s)

        with self._lock:
            self._buf.extend(data)
            if len(self._buf) > self._max_buffer_bytes:
                drop = len(self._buf) - self._max_buffer_bytes
                del self._buf[:drop]
                self.resync_bytes += drop

            out: List[Dict[str, Any]] = []
            while True:
                idx = self._buf.find(TB100_HEADER)
                if idx < 0:
                    if len(self._buf) > 1:
                        self.resync_bytes += len(self._buf) - 1
                        self._buf = self._buf[-1:]
                    break
                if idx > 0:
                    self.resync_bytes += idx
                    del self._buf[:idx]
                if len(self._buf) < 3:
                    break

                payload_len = self._buf[2]
                if payload_len != TB100_EXPECTED_PAYLOAD_LEN:
                    # Reject any non-0x44 length byte immediately to resync fast on false 0xAA 0x55 headers.
                    del self._buf[:1]
                    self.resync_bytes += 1
                    continue

                frame_len = 2 + 1 + payload_len + 2  # 73 bytes
                if len(self._buf) < frame_len:
                    break

                frame = bytes(self._buf[:frame_len])
                expected_crc = int.from_bytes(frame[-2:], "little")
                computed_crc = modbus_crc16(frame[2:-2])
                crc_ok = expected_crc == computed_crc
                content = frame[3 : 3 + payload_len]
                # Bytes 3..6 (content[:4]) are the per-unit 4-byte message info / device address word
                # (e.g. 2b ec 41 00 on unit #1, 2b 20 4a 00 on unit #2) — accept ANY unit when CRC16 passes!
                simple_sum_ok = (sum(content[:66]) & 0xFFFF) == int.from_bytes(content[66:68], "little")

                if crc_ok:
                    parsed = self._parse_content68_locked(
                        content,
                        host_ts_s=wall_ts,
                        perf_ts_s=mono_ts,
                        crc_ok=True,
                        simple_sum_ok=simple_sum_ok,
                        source=source,
                    )
                    if parsed is not None:
                        self._last_device_id = content[:4]
                        self.valid_frames += 1
                        out.append(parsed)
                    del self._buf[:frame_len]
                else:
                    # Distinguish a corrupted TB100 frame from random false-header noise in stream.
                    is_known_unit = (
                        simple_sum_ok
                        or content[:4] == TB100_SUBHEADER
                        or (self._last_device_id is not None and content[:4] == self._last_device_id)
                    )
                    if is_known_unit:
                        self.crc_errors += 1
                        parsed = self._parse_content68_locked(
                            content,
                            host_ts_s=wall_ts,
                            perf_ts_s=mono_ts,
                            crc_ok=False,
                            simple_sum_ok=simple_sum_ok,
                            source=source,
                        )
                        if parsed is not None:
                            out.append(parsed)
                    # Always advance by 1 byte on CRC failure to resync cleanly on false headers.
                    del self._buf[:1]
                    self.resync_bytes += 1

            self._assign_chunk_timing_locked(out, mono_ts, wall_ts)
            return out

    def _parse_content68_locked(
        self,
        content: bytes,
        host_ts_s: float,
        perf_ts_s: float,
        crc_ok: bool,
        simple_sum_ok: bool,
        source: str,
    ) -> Optional[Dict[str, Any]]:
        try:
            (
                ts_us,
                status,
                _roll_i,
                _pitch_i,
                _yaw_i,
                qw_i,
                qx_i,
                qy_i,
                qz_i,
                gx_i,
                gy_i,
                gz_i,
                ax_i,
                ay_i,
                az_i,
                mx_i,
                my_i,
                mz_i,
                temp_i,
                out_rate_i,
                _reserved_i,
                _simple_sum_i,
            ) = TB100_PAYLOAD64_STRUCT.unpack(content[4:68])
        except struct.error:
            return None

        quat = np.array(
            [qw_i * 1e-7, qx_i * 1e-7, qy_i * 1e-7, qz_i * 1e-7],
            dtype=np.float64,
        )
        acc = np.array([ax_i * 1e-5, ay_i * 1e-5, az_i * 1e-5], dtype=np.float64)
        gyro = np.array([gx_i * 1e-5, gy_i * 1e-5, gz_i * 1e-5], dtype=np.float64)
        mag = np.array([mx_i * 1e-3, my_i * 1e-3, mz_i * 1e-3], dtype=np.float64)

        qnorm = float(np.linalg.norm(quat))
        if crc_ok:
            if (
                (not np.isfinite(quat).all())
                or qnorm < 1e-8
                or (not np.isfinite(acc).all())
                or (not np.isfinite(gyro).all())
                or (not np.isfinite(mag).all())
            ):
                self.invalid_frames += 1
                return None
            quat = quat / qnorm
        elif np.isfinite(quat).all() and qnorm > 1e-8:
            quat = quat / qnorm

        ts_unwrapped, reset_epoch = self._ts_unwrapper.unwrap_with_epoch(ts_us, advance=bool(crc_ok))

        return {
            "host_ts_s": float(host_ts_s),
            "perf_ts_s": float(perf_ts_s),
            "device_ts_us": int(ts_us),
            "device_ts_unwrapped_us": int(ts_unwrapped),
            "reset_epoch": int(reset_epoch),
            "device_id": content[:4].hex(),
            "source": str(source),
            "quat_wxyz": quat,
            "acc_g": acc,
            "gyro_rads": gyro,
            "mag": mag,
            "temp_c": float(temp_i),
            "qos": int(status & 0x7),
            "out_rate_hz": int(out_rate_i) * 10,
            "crc_ok": bool(crc_ok),
            "simple_sum_ok": bool(simple_sum_ok),
        }

    def _assign_chunk_timing_locked(
        self,
        frames: List[Dict[str, Any]],
        chunk_perf_ts: float,
        chunk_host_ts: float,
    ) -> None:
        """Reconstruct strictly monotonic per-packet timestamps for multi-frame buffered reads."""
        valid_frames = [f for f in frames if f["crc_ok"]]
        if not valid_frames:
            return

        min_eps = 1e-6
        k = len(valid_frames)
        if k == 1:
            t_cur = chunk_perf_ts
            w_cur = chunk_host_ts
            if self._last_valid_perf_ts is not None and t_cur <= self._last_valid_perf_ts:
                t_cur = self._last_valid_perf_ts + min_eps
            if self._last_valid_host_ts is not None and w_cur <= self._last_valid_host_ts:
                w_cur = self._last_valid_host_ts + min_eps
            valid_frames[0]["perf_ts_s"] = t_cur
            valid_frames[0]["host_ts_s"] = w_cur
            self._last_valid_perf_ts = t_cur
            self._last_valid_host_ts = w_cur
            return

        # Only subtract hardware timestamps within the same reset_epoch so power-cycle resets
        # never distort arrival timestamp spacing.
        last_epoch = int(valid_frames[-1].get("reset_epoch", 0))
        ts_last_us = int(valid_frames[-1]["device_ts_unwrapped_us"])
        same_epoch_dts: List[Optional[float]] = [
            max(0.0, min(2.0, (ts_last_us - int(f["device_ts_unwrapped_us"])) * 1e-6))
            if int(f.get("reset_epoch", 0)) == last_epoch
            else None
            for f in valid_frames
        ]
        # For any pre-reset frames earlier in the same chunk, fall back to a small uniform step
        # strictly prior to the post-reset block rather than subtracting across epochs.
        max_post_dt = max((dt for dt in same_epoch_dts if dt is not None), default=0.0)
        dts_s: List[float] = []
        pre_count = sum(1 for dt in same_epoch_dts if dt is None)
        seen_pre = 0
        for dt in same_epoch_dts:
            if dt is None:
                rem = pre_count - seen_pre
                dts_s.append(max_post_dt + rem * 1e-4)
                seen_pre += 1
            else:
                dts_s.append(dt)
        t_end = chunk_perf_ts
        w_end = chunk_host_ts
        if self._last_valid_perf_ts is not None and t_end <= self._last_valid_perf_ts + k * min_eps:
            t_end = self._last_valid_perf_ts + k * min_eps
        if self._last_valid_host_ts is not None and w_end <= self._last_valid_host_ts + k * min_eps:
            w_end = self._last_valid_host_ts + k * min_eps

        t_cands = [t_end - dt for dt in dts_s]
        w_cands = [w_end - dt for dt in dts_s]

        if self._last_valid_perf_ts is not None and t_cands[0] <= self._last_valid_perf_ts:
            span = t_end - (self._last_valid_perf_ts + min_eps)
            hw_span = max(dts_s[0], min_eps)
            t_cands = [
                (self._last_valid_perf_ts + min_eps) + span * (1.0 - dt / hw_span)
                for dt in dts_s
            ]
        if self._last_valid_host_ts is not None and w_cands[0] <= self._last_valid_host_ts:
            span = w_end - (self._last_valid_host_ts + min_eps)
            hw_span = max(dts_s[0], min_eps)
            w_cands = [
                (self._last_valid_host_ts + min_eps) + span * (1.0 - dt / hw_span)
                for dt in dts_s
            ]

        prev_t = self._last_valid_perf_ts
        prev_w = self._last_valid_host_ts
        for f, tc, wc in zip(valid_frames, t_cands, w_cands):
            if prev_t is not None and tc <= prev_t:
                tc = prev_t + min_eps
            if prev_w is not None and wc <= prev_w:
                wc = prev_w + min_eps
            f["perf_ts_s"] = tc
            f["host_ts_s"] = wc
            prev_t = tc
            prev_w = wc
        self._last_valid_perf_ts = prev_t
        self._last_valid_host_ts = prev_w


class DirectSerialReader:
    """Non-fatal direct WSL serial reader (lazy pyserial import + auto-reconnect loop)."""

    def __init__(
        self,
        port: str,
        baud: int = 115200,
        decoder: Optional[TB100StreamDecoder] = None,
        on_frame: Optional[Callable[[Dict[str, Any]], None]] = None,
        source: str = "direct_serial",
    ) -> None:
        self.port = str(port)
        self.baud = int(baud)
        self.decoder = decoder if decoder is not None else TB100StreamDecoder()
        self._on_frame = on_frame
        self.source = str(source)

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self.connected: bool = False
        self.error: Optional[str] = None
        self.bytes_read: int = 0

    def start(self) -> Dict[str, Any]:
        """Launch the non-fatal serial reader thread. Never raises if pyserial/port missing."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self.get_status()
            self._stop_event.clear()
            self.error = None
            self.connected = False

            try:
                import serial  # type: ignore  # noqa: F401
            except ImportError as exc:
                self.error = f"pyserial is not installed in WSL SAGE: {exc}"
                return self.get_status()

            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"tb100-serial-{self.port}",
                daemon=True,
            )
            self._thread.start()
            return self.get_status()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        self._thread = None
        self.connected = False

    def _run_loop(self) -> None:
        try:
            import serial  # type: ignore
        except ImportError as exc:
            self.error = f"pyserial unavailable: {exc}"
            return

        backoff_s = 0.5
        while not self._stop_event.is_set():
            ser = None
            try:
                ser = serial.Serial(
                    port=self.port,
                    baudrate=self.baud,
                    bytesize=serial.EIGHTBITS,
                    parity=serial.PARITY_NONE,
                    stopbits=serial.STOPBITS_ONE,
                    timeout=0.1,
                )
                self.connected = True
                self.error = None
                backoff_s = 0.5

                while not self._stop_event.is_set():
                    waiting = getattr(ser, "in_waiting", 0)
                    chunk = ser.read(max(1, min(4096, int(waiting) if waiting else 128)))
                    if not chunk:
                        continue
                    perf_ts_s = time.perf_counter()
                    host_ts_s = time.time()
                    self.bytes_read += len(chunk)
                    frames = self.decoder.feed_bytes(
                        chunk,
                        arrival_ts_s=host_ts_s,
                        perf_ts_s=perf_ts_s,
                        source=self.source,
                    )
                    if self._on_frame is not None:
                        for frame in frames:
                            self._on_frame(frame)
            except Exception as exc:
                self.connected = False
                if not self._stop_event.is_set():
                    self.error = f"Serial {self.port} @ {self.baud}: {exc}"
            finally:
                self.connected = False
                if ser is not None:
                    try:
                        ser.close()
                    except Exception:
                        pass

            if not self._stop_event.is_set():
                self._stop_event.wait(timeout=backoff_s)
                backoff_s = min(2.0, backoff_s * 1.5)

    def get_status(self) -> Dict[str, Any]:
        return {
            "port": self.port,
            "baud": self.baud,
            "connected": self.connected,
            "bytes_read": self.bytes_read,
            "error": self.error,
        }


def pack_tb100_frame(
    device_ts_us: int,
    quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    acc_g: Sequence[float] = (0.0, -1.0, 0.0),
    gyro_rads: Sequence[float] = (0.0, 0.0, 0.0),
    mag: Sequence[float] = (0.0, 0.0, 0.0),
    euler_deg: Sequence[float] = (0.0, 0.0, 0.0),
    temp_c: int = 32,
    out_rate_hz: int = 800,
    qos: int = 7,
    corrupt_crc: bool = False,
    subheader: bytes = TB100_SUBHEADER,
) -> bytes:
    """Build a spec-compliant 73-byte TB100 binary frame (for unit tests & relay checks)."""
    if len(subheader) != 4:
        raise ValueError(f"subheader must be 4 bytes, got {len(subheader)}")
    out_rate_raw = max(0, min(255, int(round(float(out_rate_hz) / 10.0))))
    status = int(qos) & 0x7
    body_without_sum = struct.pack(
        "<I H h h H 4i 3i 3i 3h b B H",
        int(device_ts_us) & 0xFFFFFFFF,
        status,
        int(round(float(euler_deg[0]) * 100.0)),
        int(round(float(euler_deg[1]) * 100.0)),
        int(round(float(euler_deg[2]) * 100.0)) & 0xFFFF,
        int(round(float(quat_wxyz[0]) * 1e7)),
        int(round(float(quat_wxyz[1]) * 1e7)),
        int(round(float(quat_wxyz[2]) * 1e7)),
        int(round(float(quat_wxyz[3]) * 1e7)),
        int(round(float(gyro_rads[0]) * 1e5)),
        int(round(float(gyro_rads[1]) * 1e5)),
        int(round(float(gyro_rads[2]) * 1e5)),
        int(round(float(acc_g[0]) * 1e5)),
        int(round(float(acc_g[1]) * 1e5)),
        int(round(float(acc_g[2]) * 1e5)),
        int(round(float(mag[0]) * 1e3)),
        int(round(float(mag[1]) * 1e3)),
        int(round(float(mag[2]) * 1e3)),
        max(-128, min(127, int(temp_c))),
        out_rate_raw,
        0,
    )
    prefix66 = bytes(subheader) + body_without_sum
    simple_sum = sum(prefix66) & 0xFFFF
    content68 = prefix66 + struct.pack("<H", simple_sum)
    len_plus_content = bytes([TB100_EXPECTED_PAYLOAD_LEN]) + content68
    crc = modbus_crc16(len_plus_content)
    if corrupt_crc:
        crc ^= 0xFFFF
    return TB100_HEADER + len_plus_content + crc.to_bytes(2, "little")
