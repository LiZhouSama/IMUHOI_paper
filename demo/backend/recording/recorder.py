from __future__ import annotations

import copy
import json
import os
import re
import tempfile
import threading
import time
import uuid
from collections import Counter, deque
from pathlib import Path

import numpy as np

from ..kinematics.calibration import SENSOR_IDS, default_calibration, jsonable


RAW_FILES = {"mxtp02": "mxtp02_pose.npz", "mxtp23": "mxtp23_trackers.npz", "tb100": "tb100_imu.npz"}
TRACKER_FIELDS = {"quat_wxyz": 4, "free_acc": 3, "local_acc": 3, "ang_vel": 3, "mag": 3}
META_LOCK = threading.RLock()


def atomic_json(path, data):
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(jsonable(data), fh, ensure_ascii=False, allow_nan=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _serialize(stream, frames):
    # Keep raw CRC failures, partial frames and clocks. Missing sensor values
    # are NaN under an explicit presence mask. No object arrays or pickle.
    n = len(frames)

    def column(key, dtype=np.float64, default=None):
        return np.asarray([default if fr.get(key) is None else fr.get(key) for fr in frames], dtype=dtype)

    raw = dict(host_ts_s=column("host_ts_s"), perf_ts_s=column("perf_ts_s", default=np.nan),
               source=column("source", str, ""))
    if stream == "tb100":
        for key in ("device_ts_us", "device_ts_unwrapped_us", "qos", "out_rate_hz", "reset_epoch"):
            raw[key] = column(key, np.int64, 0)
        for key in ("quat_wxyz", "acc_g", "gyro_rads", "mag"):
            size = 4 if key == "quat_wxyz" else 3
            raw[key] = column(key, default=[np.nan] * size).reshape(n, size)
        raw["temp_c"] = column("temp_c", default=np.nan)
        raw["crc_ok"] = column("crc_ok", bool, True)
        return raw

    for key in ("sample_counter", "time_code_ms", "character_id"):
        raw[key] = column(key, np.int64, 0)
    pose = stream == "mxtp02"
    group = "segment_quats_wxyz" if pose else "trackers"
    ids = sorted({int(i) for fr in frames for i in fr[group]})
    slots = {k: j for j, k in enumerate(ids)}
    raw["segment_ids" if pose else "tracker_ids"] = np.array(ids, dtype=np.int32)
    raw["present_mask"] = np.zeros((n, len(ids)), dtype=bool)
    if pose:
        raw["has_fingers"] = column("has_fingers", bool, False)
    sizes = {"segment_quats_wxyz": 4, "segment_positions": 3} if pose else TRACKER_FIELDS
    for key, size in sizes.items():
        raw[key] = np.full((n, len(ids), size), np.nan)
    for i, fr in enumerate(frames):
        for k, item in fr[group].items():
            j = slots[int(k)]
            raw["present_mask"][i, j] = True
            for key in sizes:
                value = fr[key].get(k) if pose else item.get(key)
                if value is not None:
                    raw[key][i, j] = value
    return raw


def _fast_snapshot_frame(stream, frame):
    """Lightweight frame snapshot avoiding recursive copy.deepcopy() on 255 Hz hot sensor threads.

    Decoder and mock frames allocate fresh leaf NumPy arrays per packet and never mutate them
    in-place; shallow-copying the dict containers preserves isolation at ~5 us vs ~1200 us.
    """
    snap = dict(frame)
    if stream == "mxtp02":
        if "segment_positions" in snap and isinstance(snap["segment_positions"], dict):
            snap["segment_positions"] = dict(snap["segment_positions"])
        if "segment_quats_wxyz" in snap and isinstance(snap["segment_quats_wxyz"], dict):
            snap["segment_quats_wxyz"] = dict(snap["segment_quats_wxyz"])
    elif stream == "mxtp23":
        if "trackers" in snap and isinstance(snap["trackers"], dict):
            snap["trackers"] = dict(snap["trackers"])
    return snap


def _fast_median_int(values):
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n & 1:
        return float(s[mid])
    return 0.5 * (s[mid - 1] + s[mid])


class SessionRecorder:
    """Snapshot inputs under a lock, commit all three streams together at stop."""

    def __init__(self, captures_dir):
        self.root = Path(captures_dir)
        self._lock = threading.RLock()
        self._active = self._writing = self._retry = False
        self._take_id = self._name = None
        self._buffers = {s: [] for s in RAW_FILES}
        self._drops = Counter()
        self._elapsed = 0.0
        self._tb_last_valid_ts_us = None
        self._tb_last_epoch = None
        self._tb_dt_history = deque(maxlen=32)
        self._tb_nominal_us = 0.0
        self._tb_dt_count = 0

    @property
    def pending_save(self) -> bool:
        with self._lock:
            return bool(self._retry)

    def start_take(self, seq_name=None, calibration=None, profile=None, meta=None, *, take_id=None):
        with self._lock:
            if self._active or self._writing or self._retry:
                raise RuntimeError("Finish saving the current take before starting another")
            ident = take_id or time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", ident) or (self.root / ident).exists():
                raise ValueError("Invalid or duplicate take ID")
            self._cal = copy.deepcopy(jsonable(calibration if calibration is not None else default_calibration()))
            self._profile = copy.deepcopy(jsonable(profile or {}))
            self._meta = copy.deepcopy(jsonable(meta or {}))
            self._take_id, self._name = ident, str(seq_name or ident)
            self._buffers = {s: [] for s in RAW_FILES}
            self._drops = Counter()
            self._tb_last_valid_ts_us = None
            self._tb_last_epoch = None
            self._tb_dt_history = deque(maxlen=32)
            self._tb_nominal_us = 0.0
            self._tb_dt_count = 0
            self._start = time.monotonic()
            self._created = time.strftime("%Y-%m-%dT%H:%M:%S")
            self._active = True
            return self.get_status()

    def append(self, stream, frame):
        with self._lock:
            if not self._active:
                return False
            frames = self._buffers[stream]
            if stream == "tb100":
                if not frame.get("crc_ok", True):
                    self._drops["tb100_crc"] += 1
                else:
                    ts_us = int(frame["device_ts_unwrapped_us"])
                    epoch = int(frame.get("reset_epoch", 0))
                    if self._tb_last_epoch is not None and epoch > self._tb_last_epoch:
                        # Hardware power-cycle reset: start a fresh epoch without bridging.
                        self._drops["tb100_reset"] += 1
                        self._tb_last_epoch = epoch
                        self._tb_last_valid_ts_us = ts_us
                        self._tb_dt_history.clear()
                        self._tb_nominal_us = 0.0
                        self._tb_dt_count = 0
                    elif self._tb_last_epoch is not None and epoch < self._tb_last_epoch:
                        self._drops["tb100_late_dropped"] += 1
                        return False
                    elif self._tb_last_valid_ts_us is not None:
                        delta = ts_us - self._tb_last_valid_ts_us
                        if delta <= 0:
                            self._drops["tb100_late_dropped"] += 1
                            return False
                        # Infer nominal wire period from observed deltas rather than
                        # out_rate_hz (TB100 firmware reports internal 800 Hz while
                        # 115200-baud UART delivers ~133 Hz / ~7500 us).
                        hist_len = len(self._tb_dt_history)
                        if hist_len >= 5:
                            if self._tb_nominal_us <= 0.0 or hist_len < 12 or (self._tb_dt_count & 15) == 0:
                                self._tb_nominal_us = _fast_median_int(self._tb_dt_history)
                            nominal_us = self._tb_nominal_us
                            if nominal_us > 0.0 and delta > 1.65 * nominal_us:
                                self._drops["tb100_missing"] += max(1, int(round(delta / nominal_us)) - 1)
                        self._tb_dt_history.append(delta)
                        self._tb_dt_count += 1
                        self._tb_last_valid_ts_us = ts_us
                    else:
                        self._tb_last_epoch = epoch
                        self._tb_last_valid_ts_us = ts_us
            else:
                if frames:
                    delta = (int(frame["sample_counter"]) - int(frames[-1]["sample_counter"])) % (1 << 32)
                    if delta == 0 or delta >= (1 << 31):
                        # Reject late/out-of-order or duplicate MVN counters instead of
                        # corrupting monotonic export clocks.
                        self._drops[stream + "_late_dropped"] += 1
                        return False
                    if delta > 1:
                        self._drops[stream + "_missing"] += delta - 1
                if stream == "mxtp23" and not all(i in frame["trackers"] for i in SENSOR_IDS):
                    self._drops["mxtp23_partial"] += 1
            frames.append(_fast_snapshot_frame(stream, frame))
            return True

    def on_mxtp02(self, frame):
        return self.append("mxtp02", frame)

    def on_mxtp23(self, frame):
        return self.append("mxtp23", frame)

    def on_tb100(self, frame):
        return self.append("tb100", frame)

    append_mxtp02 = on_mxtp02
    append_mxtp23 = on_mxtp23
    append_tb100 = on_tb100

    def get_status(self):
        with self._lock:
            elapsed = time.monotonic() - self._start if self._active else self._elapsed
            counts = {name + "_frames": len(buffer) for name, buffer in self._buffers.items()}
            late_dropped = sum(v for k, v in self._drops.items() if k.endswith("_late_dropped"))
            return dict(active=self._active, pending_save=self._retry, writing=self._writing,
                        take_id=self._take_id, seq_name=self._name,
                        elapsed_s=elapsed, drops=sum(self._drops.values()),
                        late_dropped=late_dropped, drop_counts=dict(self._drops), **counts)

    def stop_take(self):
        with self._lock:
            if self._writing:
                raise RuntimeError("Take is already being finalized")
            if not self._active and not self._retry:
                return self.get_status()
            if self._active:
                self._elapsed = time.monotonic() - self._start
            # Freeze buffers & metadata under lock; run NPZ compression & disk IO
            # strictly outside the lock so live sensor threads never stall.
            self._active, self._writing = False, True
            status = self.get_status()
            buffers_snapshot = {stream: list(buf) for stream, buf in self._buffers.items()}
            cal_snapshot = self._cal
            dest = self.root / self._take_id
            meta = dict(self._meta)
            meta.update(status, pending_save=False, writing=False,
                        created_at=self._created, duration_s=self._elapsed,
                        profile=self._profile, exports=[], stopped_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        try:
            self.root.mkdir(exist_ok=True, parents=True)
            # Use a sibling on the same filesystem. A crash never publishes a partial take.
            with tempfile.TemporaryDirectory(dir=str(self.root), prefix=".writing-") as tmp:
                stage = Path(tmp) / "take"
                raw = stage / "raw"
                raw.mkdir(parents=True)
                for stream, name in RAW_FILES.items():
                    with (raw / name).open("wb") as f:
                        np.savez_compressed(f, **_serialize(stream, buffers_snapshot[stream]))
                        f.flush()
                        os.fsync(f.fileno())
                atomic_json(stage / "calibration.json", cal_snapshot)
                atomic_json(stage / "session_meta.json", meta)
                if dest.exists():
                    raise FileExistsError(str(dest))
                stage.rename(dest)
        except Exception:
            with self._lock:
                self._writing, self._retry = False, True
            raise
        with self._lock:
            self._writing = self._retry = False
            self._buffers = {s: [] for s in RAW_FILES}
            self._tb_last_valid_ts_us = None
            self._tb_last_epoch = None
            self._tb_dt_history.clear()
            self._tb_nominal_us = 0.0
            self._tb_dt_count = 0
        return dict(status, pending_save=False, writing=False, take_dir=str(dest), duration_s=status["elapsed_s"])
