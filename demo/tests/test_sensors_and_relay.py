"""Phase 1 integration & unit tests for Slice B sensors, relay, mock simulator, and config."""

from __future__ import annotations

import math
import socket
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from backend import config as demo_config
from backend.config import (
    SMPL24_SENSOR_POS_INDICES,
    SMPL24_SENSOR_ROT_INDICES,
    SMPLH_PALM_INDICES,
    TB100_GRAVITY_MPS2,
    XSENS_6IMU_NAMES,
    XSENS_6IMU_SEGMENT_IDS,
    XSENS_17_TRACKER_IDS,
    discover_object_meshes,
    get_wsl_eth0_ip,
    resolve_mesh_file,
)
from backend.sensors.hub import SensorHub
from backend.sensors.mock_replay import (
    GRASP_VERIFY_G0,
    MOCK_ACTIONS,
    TB100_ZUP_TO_SMPL_RXM90,
    XSENS_ZUP_TO_SMPL,
    MockSensorPlayer,
    _rot_y,
)
from backend.sensors.relay_server import (
    RELAY_HEADER_SIZE,
    RELAY_MAGIC,
    STREAM_HEARTBEAT,
    STREAM_TB100_RAW,
    STREAM_XSENS_UDP,
    QpcClockMapper,
    RelayServer,
    pack_relay_frame,
)
from backend.sensors.tb100_serial import (
    TB100_EXPECTED_PAYLOAD_LEN,
    TB100_HEADER,
    TB100_SUBHEADER,
    TB100StreamDecoder,
    Uint32TimestampUnwrapper,
    modbus_crc16,
    pack_tb100_frame,
)
from backend.sensors.xsens_udp import (
    HEADER_STRUCT,
    MvnPacketError,
    MvnStreamDecoder,
    XsensUdpReceiver,
    pack_mxtp02_datagram,
    pack_mxtp23_datagram,
    parse_datagram,
)


def _alloc_free_udp_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _alloc_free_tcp_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _wait_until(predicate, timeout_s: float = 3.0, interval_s: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return bool(predicate())


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _geodesic_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    tr = float(np.trace(r_a.T @ r_b))
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(c))


def _build_mxtp13_datagram(
    payload: bytes,
    sample_counter: int,
    datagram_index: int,
    datagram_is_last: bool,
    character_id: int = 0,
) -> bytes:
    dc_raw = (int(datagram_index) & 0x7F) | (0x80 if datagram_is_last else 0x00)
    header = HEADER_STRUCT.pack(
        b"MXTP13",
        int(sample_counter) & 0xFFFFFFFF,
        dc_raw,
        0,
        1234,
        int(character_id) & 0xFF,
        23,
        0,
        0,
        0,
        len(payload),
    )
    return header + payload


def _pack_mvn_str(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return struct.pack(">i", len(encoded)) + encoded


def _sample_23_segments() -> Tuple[Dict[int, List[float]], Dict[int, List[float]]]:
    positions = {
        sid: [0.05 * sid, -0.02 * sid, 0.90 + 0.01 * sid] for sid in range(1, 24)
    }
    quats = {sid: [1.0, 0.0, 0.0, 0.0] for sid in range(1, 24)}
    # Non-unit quaternion to verify decoder normalization
    quats[1] = [2.0, 0.0, 0.0, 0.0]
    return positions, quats


def _sample_17_trackers() -> Dict[int, Dict[str, List[float]]]:
    trackers: Dict[int, Dict[str, List[float]]] = {}
    for idx, sid in enumerate(XSENS_17_TRACKER_IDS):
        trackers[sid] = {
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "free_acc": [0.1 * idx, -0.05 * idx, 0.02 * idx],
            "local_acc": [0.0, 0.0, 9.81],
            "ang_vel": [0.2, -0.3, 0.1 * (idx % 3)],
            "mag": [0.3, 0.0, -0.4],
        }
    return trackers


# =============================================================================
# 1. MvnStreamDecoder Tests (MXTP02 single + split, MXTP23 17 trackers, MXTP13)
# =============================================================================


class TestMvnStreamDecoder:
    def test_mxtp02_single_datagram_and_normalization(self) -> None:
        positions, quats = _sample_23_segments()
        received: List[Dict[str, Any]] = []
        dec = MvnStreamDecoder(on_mxtp02=received.append)

        raw = pack_mxtp02_datagram(
            positions,
            quats,
            sample_counter=42,
            time_code_ms=1050,
            character_id=0,
            body_segment_count=23,
            finger_segment_count=0,
            datagram_index=0,
            datagram_is_last=True,
        )
        emitted = dec.feed_datagram(raw, host_ts_s=100.5, perf_ts_s=10.5, source="udp")

        assert len(emitted) == 1
        assert len(received) == 1
        kind, frame = emitted[0]
        assert kind == "mxtp02"
        assert frame["sample_counter"] == 42
        assert frame["time_code_ms"] == 1050
        assert frame["character_id"] == 0
        assert frame["has_fingers"] is False
        assert frame["source"] == "udp"
        assert len(frame["segment_positions"]) == 23
        assert len(frame["segment_quats_wxyz"]) == 23
        assert np.allclose(frame["segment_positions"][7], positions[7], atol=1e-5)
        assert np.allclose(frame["segment_quats_wxyz"][1], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
        assert frame["segment_positions"][1].dtype == np.float64
        assert frame["segment_quats_wxyz"][1].dtype == np.float64

    def test_mxtp02_multi_datagram_split_in_order_and_out_of_order(self) -> None:
        positions, quats = _sample_23_segments()
        # Add 2 finger segments to test has_fingers flag as well
        positions[24] = [0.2, 0.1, 1.0]
        quats[24] = [1.0, 0.0, 0.0, 0.0]

        part0_ids = list(range(1, 13))
        part1_ids = list(range(13, 25))

        d0 = pack_mxtp02_datagram(
            {k: positions[k] for k in part0_ids},
            {k: quats[k] for k in part0_ids},
            sample_counter=100,
            body_segment_count=23,
            finger_segment_count=1,
            datagram_index=0,
            datagram_is_last=False,
        )
        d1 = pack_mxtp02_datagram(
            {k: positions[k] for k in part1_ids},
            {k: quats[k] for k in part1_ids},
            sample_counter=100,
            body_segment_count=23,
            finger_segment_count=1,
            datagram_index=1,
            datagram_is_last=True,
        )

        # In-order reassembly
        dec = MvnStreamDecoder()
        assert dec.feed_datagram(d0, host_ts_s=200.0, perf_ts_s=1.0) == []
        emitted = dec.feed_datagram(d1, host_ts_s=200.001, perf_ts_s=1.001)
        assert len(emitted) == 1
        kind, frame = emitted[0]
        assert kind == "mxtp02"
        assert frame["has_fingers"] is True
        assert set(frame["segment_positions"].keys()) == set(range(1, 25))
        assert np.allclose(frame["segment_positions"][24], [0.2, 0.1, 1.0], atol=1e-5)

        # Out-of-order reassembly (part 1 arrives before part 0)
        d0_ooo = pack_mxtp02_datagram(
            {k: positions[k] for k in part0_ids},
            {k: quats[k] for k in part0_ids},
            sample_counter=101,
            body_segment_count=23,
            finger_segment_count=1,
            datagram_index=0,
            datagram_is_last=False,
        )
        d1_ooo = pack_mxtp02_datagram(
            {k: positions[k] for k in part1_ids},
            {k: quats[k] for k in part1_ids},
            sample_counter=101,
            body_segment_count=23,
            finger_segment_count=1,
            datagram_index=1,
            datagram_is_last=True,
        )
        assert dec.feed_datagram(d1_ooo, host_ts_s=200.02, perf_ts_s=1.02) == []
        emitted_ooo = dec.feed_datagram(d0_ooo, host_ts_s=200.021, perf_ts_s=1.021)
        assert len(emitted_ooo) == 1
        assert set(emitted_ooo[0][1]["segment_positions"].keys()) == set(range(1, 25))

    def test_mxtp02_zero_based_segment_ids_normalized_to_one_based(self) -> None:
        positions = {sid: [float(sid), 0.0, 1.0] for sid in range(0, 23)}
        quats = {sid: [1.0, 0.0, 0.0, 0.0] for sid in range(0, 23)}
        raw = pack_mxtp02_datagram(positions, quats, sample_counter=5)
        dec = MvnStreamDecoder()
        emitted = dec.feed_datagram(raw)
        assert len(emitted) == 1
        frame = emitted[0][1]
        assert min(frame["segment_positions"].keys()) == 1
        assert max(frame["segment_positions"].keys()) == 23
        assert np.allclose(frame["segment_positions"][1], [0.0, 0.0, 1.0], atol=1e-6)

    def test_mxtp23_17_trackers_single_and_split(self) -> None:
        trackers = _sample_17_trackers()
        received: List[Dict[str, Any]] = []
        dec = MvnStreamDecoder(on_mxtp23=received.append)

        # Single datagram with all 17 trackers
        raw = pack_mxtp23_datagram(trackers, sample_counter=77, time_code_ms=2500)
        emitted = dec.feed_datagram(raw, host_ts_s=300.0, perf_ts_s=5.0, source="relay")
        assert len(emitted) == 1
        assert len(received) == 1
        kind, frame = emitted[0]
        assert kind == "mxtp23"
        assert frame["sample_counter"] == 77
        assert frame["source"] == "relay"
        assert set(frame["trackers"].keys()) == set(XSENS_17_TRACKER_IDS)
        for sid in XSENS_6IMU_SEGMENT_IDS:
            assert sid in frame["trackers"]
        t10 = frame["trackers"][10]
        assert set(t10.keys()) == {"quat_wxyz", "free_acc", "local_acc", "ang_vel", "mag"}
        assert np.allclose(t10["local_acc"], [0.0, 0.0, 9.81], atol=1e-4)

        # Multi-datagram split across 2 datagrams
        ids_a = XSENS_17_TRACKER_IDS[:9]
        ids_b = XSENS_17_TRACKER_IDS[9:]
        p0 = pack_mxtp23_datagram(
            {k: trackers[k] for k in ids_a},
            sample_counter=78,
            datagram_index=0,
            datagram_is_last=False,
        )
        p1 = pack_mxtp23_datagram(
            {k: trackers[k] for k in ids_b},
            sample_counter=78,
            datagram_index=1,
            datagram_is_last=True,
        )
        assert dec.feed_datagram(p0, host_ts_s=300.02, perf_ts_s=5.02) == []
        emitted_split = dec.feed_datagram(p1, host_ts_s=300.021, perf_ts_s=5.021)
        assert len(emitted_split) == 1
        assert set(emitted_split[0][1]["trackers"].keys()) == set(XSENS_17_TRACKER_IDS)

    def test_mxtp13_scale_burst_with_0x80_terminator(self) -> None:
        scales: List[Dict[str, Any]] = []
        dec = MvnStreamDecoder(on_scale=scales.append)

        # Part 0: 2 segments
        seg_payload = (
            struct.pack(">I", 2)
            + _pack_mvn_str("Pelvis")
            + struct.pack(">fff", 0.0, 0.0, 0.95)
            + _pack_mvn_str("Head")
            + struct.pack(">fff", 0.0, 0.0, 1.65)
        )
        # Part 1: 0 segments + 1 point
        pt_payload = (
            struct.pack(">II", 0, 1)
            + struct.pack(">HH", 11, 1)
            + _pack_mvn_str("RightHandGrip")
            + struct.pack(">Ifff", 0, 0.1, -0.02, 0.0)
        )
        d0 = _build_mxtp13_datagram(seg_payload, sample_counter=1, datagram_index=0, datagram_is_last=False)
        d1 = _build_mxtp13_datagram(pt_payload, sample_counter=1, datagram_index=1, datagram_is_last=False)
        # Trailing 0x80 terminator (index=0, is_last=True)
        term = _build_mxtp13_datagram(b"", sample_counter=1, datagram_index=0, datagram_is_last=True)

        assert dec.feed_datagram(d0, perf_ts_s=1.0) == []
        assert dec.feed_datagram(d1, perf_ts_s=1.001) == []
        emitted = dec.feed_datagram(term, perf_ts_s=1.002)

        assert len(emitted) == 1
        assert len(scales) == 1
        kind, info = emitted[0]
        assert kind == "mxtp13"
        assert dec.latest_scale is info
        assert [s["name"] for s in info["segments"]] == ["Pelvis", "Head"]
        assert len(info["points"]) == 1
        assert info["points"][0]["name"] == "RightHandGrip"
        assert info["points"][0]["segment_id"] == 11

    def test_malformed_and_truncated_datagrams_rejected(self) -> None:
        dec = MvnStreamDecoder()
        assert dec.feed_datagram(b"short") == []
        assert dec.stats["packet_parse_errors"] == 1

        bad_magic = HEADER_STRUCT.pack(b"NOPE02", 1, 0x80, 0, 0, 0, 0, 0, 0, 0, 0)
        assert dec.feed_datagram(bad_magic) == []
        assert dec.stats["invalid_mxtp"] == 1

        # Declared payload longer than actual bytes
        trunc = HEADER_STRUCT.pack(b"MXTP02", 1, 0x80, 1, 0, 0, 23, 0, 0, 0, 32) + b"\x00" * 10
        with pytest.raises(MvnPacketError):
            parse_datagram(trunc)
        assert dec.feed_datagram(trunc) == []
        assert dec.stats["packet_parse_errors"] == 2

    def test_incomplete_mxtp02_dropped_not_dispatched_and_invalid_quats_rejected(self) -> None:
        # #3 (P1): incomplete MXTP02 sample is discarded after timeout, never emitted late
        positions, quats = _sample_23_segments()
        dec = MvnStreamDecoder(pending_timeout_s=0.05)
        part0 = pack_mxtp02_datagram(
            {k: positions[k] for k in range(1, 12)},
            {k: quats[k] for k in range(1, 12)},
            sample_counter=500,
            datagram_index=0,
            datagram_is_last=False,
        )
        assert dec.feed_datagram(part0, perf_ts_s=1.0) == []
        flushed = dec.flush_stale(now_perf_s=1.2)
        assert flushed == []
        assert dec.stats["incomplete_samples_dropped"] == 1
        assert dec.stats["mxtp02_incomplete_dropped"] == 1

        # #21 (P2): zero-norm / NaN quaternions & NaN positions rejected instead of substituted
        bad_q = dict(quats)
        bad_q[1] = [0.0, 0.0, 0.0, 0.0]
        bad_pkt = pack_mxtp02_datagram(positions, bad_q, sample_counter=501)
        emitted_bad = dec.feed_datagram(bad_pkt, perf_ts_s=2.0)
        assert len(emitted_bad) == 1
        assert 1 not in emitted_bad[0][1]["segment_quats_wxyz"]
        assert dec.stats["invalid_records"] >= 1

        bad_p = dict(positions)
        bad_p[2] = [float("nan"), 0.0, 1.0]
        bad_pos_pkt = pack_mxtp02_datagram(bad_p, quats, sample_counter=502)
        emitted_nan = dec.feed_datagram(bad_pos_pkt, perf_ts_s=2.1)
        assert 2 not in emitted_nan[0][1]["segment_positions"]


# =============================================================================
# 2. TB100StreamDecoder & Uint32TimestampUnwrapper Tests
# =============================================================================


class TestTB100StreamDecoder:
    def test_valid_73b_packet_crc_and_out_rate_scaling(self) -> None:
        dec = TB100StreamDecoder()
        raw = pack_tb100_frame(
            device_ts_us=12_345_678,
            quat_wxyz=(0.7071068, 0.0, 0.7071068, 0.0),
            acc_g=(0.12, -0.98, 0.04),
            gyro_rads=(0.5, -1.2, 0.3),
            mag=(0.31, -0.04, -0.45),
            temp_c=34,
            out_rate_hz=800,
            qos=6,
        )
        assert len(raw) == 73
        assert raw[:2] == TB100_HEADER
        assert raw[2] == TB100_EXPECTED_PAYLOAD_LEN
        assert raw[3:7] == TB100_SUBHEADER
        # Verify wire byte stores raw = out_rate_hz / 10 (80 -> 800 Hz)
        assert raw[66] == 80
        assert modbus_crc16(raw[2:-2]) == int.from_bytes(raw[-2:], "little")

        frames = dec.feed_bytes(raw, arrival_ts_s=1000.0, perf_ts_s=50.0, source="relay")
        assert len(frames) == 1
        f = frames[0]
        assert f["crc_ok"] is True
        assert f["device_ts_us"] == 12_345_678
        assert f["device_ts_unwrapped_us"] == 12_345_678
        assert f["out_rate_hz"] == 800
        assert f["qos"] == 6
        assert f["temp_c"] == pytest.approx(34.0)
        assert f["source"] == "relay"
        assert np.allclose(f["quat_wxyz"], [0.7071068, 0.0, 0.7071068, 0.0], atol=1e-5)
        assert np.allclose(f["acc_g"], [0.12, -0.98, 0.04], atol=1e-4)
        assert np.allclose(f["gyro_rads"], [0.5, -1.2, 0.3], atol=1e-4)
        assert np.allclose(f["mag"], [0.31, -0.04, -0.45], atol=1e-2)
        assert dec.valid_frames == 1
        assert dec.crc_errors == 0

        # Explicit check of other raw * 10 values (e.g. raw=13 -> 130 Hz, raw=1 -> 10 Hz)
        for target_hz in (10, 130, 200, 1000):
            pkt = pack_tb100_frame(device_ts_us=12_350_000 + target_hz * 10, out_rate_hz=target_hz)
            assert pkt[66] == target_hz // 10
            out = dec.feed_bytes(pkt, arrival_ts_s=1000.0 + target_hz * 1e-4, perf_ts_s=50.0 + target_hz * 1e-4)
            assert len(out) == 1
            assert out[0]["out_rate_hz"] == target_hz

    def test_one_byte_noise_resync_and_false_header_recovery(self) -> None:
        dec = TB100StreamDecoder()
        valid1 = pack_tb100_frame(device_ts_us=100_000, out_rate_hz=130)
        valid2 = pack_tb100_frame(device_ts_us=107_500, out_rate_hz=130)

        # False 0xAA 0x55 with bad length (<4), then false 0xAA 0x55 0x44 + random noise,
        # then a single garbage byte immediately before a real frame, then byte-by-byte streaming.
        stream = (
            b"\x01\x02\xAA\x55\x02"  # invalid payload_len < 4
            + b"\xAA\x55\x44"  # false header overlapping with real frame right after!
            + valid1
            + b"\xFF"  # 1-byte noise between frames
            + valid2
        )

        # Feed in small odd-sized chunks to test streaming reassembly + 1-byte resync
        decoded: List[Dict[str, Any]] = []
        ts = 10.0
        for i in range(0, len(stream), 5):
            chunk = stream[i : i + 5]
            ts += 0.001
            decoded.extend(dec.feed_bytes(chunk, arrival_ts_s=1000.0 + ts, perf_ts_s=ts))

        valid_decoded = [f for f in decoded if f["crc_ok"]]
        assert len(valid_decoded) == 2
        assert [f["device_ts_us"] for f in valid_decoded] == [100_000, 107_500]
        assert dec.valid_frames == 2
        assert dec.resync_bytes > 0

    def test_corrupt_crc_rejection_does_not_advance_unwrapper(self) -> None:
        dec = TB100StreamDecoder()
        f1 = pack_tb100_frame(device_ts_us=500_000)
        corrupt = pack_tb100_frame(device_ts_us=999_999_999, corrupt_crc=True)
        f2 = pack_tb100_frame(device_ts_us=507_500)

        out1 = dec.feed_bytes(f1, arrival_ts_s=100.0, perf_ts_s=1.0)
        out_bad = dec.feed_bytes(corrupt, arrival_ts_s=100.007, perf_ts_s=1.007)
        out2 = dec.feed_bytes(f2, arrival_ts_s=100.015, perf_ts_s=1.015)

        assert len(out1) == 1 and out1[0]["crc_ok"] is True
        assert any(not f["crc_ok"] for f in out_bad)
        assert dec.crc_errors == 1
        assert dec.valid_frames == 2
        assert len(out2) == 1 and out2[0]["crc_ok"] is True
        # Unwrapper was not corrupted by the bad CRC packet's bogus timestamp
        assert out2[0]["device_ts_unwrapped_us"] == 507_500
        assert dec.reset_count == 0
        assert dec.wrap_count == 0

    def test_uint32_71_6_min_wraparound_vs_device_reset(self) -> None:
        # 1) Genuine 71.6-minute uint32 wraparound across 2^32
        unwrapper_wrap = Uint32TimestampUnwrapper()
        t_a = (1 << 32) - 10_000
        t_b = (1 << 32) - 2_500
        t_c = 5_000  # 7500 us after t_b across 2^32 boundary
        t_d = 12_500

        u_a = unwrapper_wrap.unwrap(t_a)
        u_b = unwrapper_wrap.unwrap(t_b)
        u_c = unwrapper_wrap.unwrap(t_c)
        u_d = unwrapper_wrap.unwrap(t_d)

        assert u_b - u_a == 7_500
        assert u_c - u_b == 7_500
        assert u_d - u_c == 7_500
        assert u_c == (1 << 32) + 5_000
        assert unwrapper_wrap.wrap_count == 1
        assert unwrapper_wrap.reset_count == 0

        # Also verify end-to-end through TB100StreamDecoder
        dec = TB100StreamDecoder()
        p_wrap = b"".join(
            pack_tb100_frame(device_ts_us=ts) for ts in (t_a, t_b, t_c, t_d)
        )
        frames = dec.feed_bytes(p_wrap, arrival_ts_s=200.0, perf_ts_s=20.0)
        assert len(frames) == 4
        unwrapped_seq = [f["device_ts_unwrapped_us"] for f in frames]
        assert np.diff(unwrapped_seq).tolist() == [7_500, 7_500, 7_500]
        assert dec.wrap_count == 1
        assert dec.reset_count == 0
        # Multi-frame chunk timing should also be strictly monotonic
        perf_seq = [f["perf_ts_s"] for f in frames]
        assert all(perf_seq[i + 1] > perf_seq[i] for i in range(len(perf_seq) - 1))

        # 2) Device power-cycle / USB reset from < 2^31 back near zero (>5s backward jump)
        # #5 (P1): Must increment reset_epoch and start fresh at cur (NO invented +7500 us bridge!)
        unwrapper_rst1 = Uint32TimestampUnwrapper()
        r1, e1 = unwrapper_rst1.unwrap_with_epoch(120_000_000)
        r2, e2 = unwrapper_rst1.unwrap_with_epoch(120_007_500)
        r3, e3 = unwrapper_rst1.unwrap_with_epoch(50_000)  # device rebooted!
        r4, e4 = unwrapper_rst1.unwrap_with_epoch(57_500)

        assert r2 - r1 == 7_500
        assert (e1, e2, e3, e4) == (0, 0, 1, 1)
        assert r3 == 50_000
        assert r4 == 57_500
        assert unwrapper_rst1.reset_count == 1
        assert unwrapper_rst1.reset_epoch == 1
        assert unwrapper_rst1.wrap_count == 0

        # 3) Device reset from > 2^31 far from wrap boundary (forward mod gap > 600s)
        unwrapper_rst2 = Uint32TimestampUnwrapper()
        m1, me1 = unwrapper_rst2.unwrap_with_epoch(2_500_000_000)
        m2, me2 = unwrapper_rst2.unwrap_with_epoch(50_000)
        m3, me3 = unwrapper_rst2.unwrap_with_epoch(57_500)

        assert (me1, me2, me3) == (0, 1, 1)
        assert m1 == 2_500_000_000
        assert m2 == 50_000
        assert m3 == 57_500
        assert unwrapper_rst2.reset_count == 1
        assert unwrapper_rst2.wrap_count == 0

        # Verify TB100StreamDecoder emits reset_epoch on decoded frames and rejects zero-quat (#21) & bad subheader (#20)
        dec_ep = TB100StreamDecoder()
        f_ep0 = dec_ep.feed_bytes(pack_tb100_frame(device_ts_us=120_000_000), arrival_ts_s=1.0, perf_ts_s=1.0)
        f_ep1 = dec_ep.feed_bytes(pack_tb100_frame(device_ts_us=50_000), arrival_ts_s=2.0, perf_ts_s=2.0)
        assert f_ep0[0]["reset_epoch"] == 0
        assert f_ep1[0]["reset_epoch"] == 1

        # #20: non-0x44 length & bad subheader rejected before waiting for 73 bytes
        dec_fast = TB100StreamDecoder()
        dec_fast.feed_bytes(b"\xAA\x55\x20\x00\x00\x00\x00", arrival_ts_s=1.0, perf_ts_s=1.0)
        assert dec_fast.resync_bytes >= 5
        dec_fast.feed_bytes(b"\xAA\x55\x44\xDE\xAD\xBE\xEF", arrival_ts_s=1.1, perf_ts_s=1.1)
        assert dec_fast.crc_errors == 0

        # #21: zero quaternion TB100 frame rejected (invalid_frames incremented)
        dec_q = TB100StreamDecoder()
        bad_q_pkt = pack_tb100_frame(device_ts_us=100_000, quat_wxyz=(0.0, 0.0, 0.0, 0.0))
        out_bad_q = dec_q.feed_bytes(bad_q_pkt, arrival_ts_s=1.0, perf_ts_s=1.0)
        assert out_bad_q == []
        assert dec_q.invalid_frames == 1


# =============================================================================
# 3. RelayServer Live TCP IMHR Framing & QPC Delta Preservation Tests
# =============================================================================


class TestRelayServer:
    def test_qpc_clock_mapper_preserves_burst_deltas(self) -> None:
        mapper = QpcClockMapper()
        qpc0 = 500_000_000_000  # 500 s in ns
        # Both frames arrive at the exact same WSL instant (coalesced TCP burst),
        # but Windows QPC stamped them 15.0 ms apart.
        w1, p1 = mapper.map_qpc_ns(qpc0, wsl_wall_s=1700000000.0, wsl_perf_s=100.0)
        w2, p2 = mapper.map_qpc_ns(
            qpc0 + 15_000_000, wsl_wall_s=1700000000.0, wsl_perf_s=100.0
        )
        # Downward slew is capped at 0.5 ms so delta is preserved in [14.5 ms, 15.0 ms]
        assert 0.0144 <= (p2 - p1) <= 0.0151
        assert 0.0144 <= (w2 - w1) <= 0.0151

    def test_live_tcp_imhr_framing_and_qpc_delta_preservation(self) -> None:
        xsens_rx: List[Tuple[bytes, float, float]] = []
        tb_rx: List[Tuple[bytes, float, float]] = []
        hb_rx: List[Dict[str, Any]] = []

        # #28 (P2): max_clients cap rejects excess connections cleanly
        port_cap = _alloc_free_tcp_port()
        srv_cap = RelayServer(host="127.0.0.1", port=port_cap, max_clients=1)
        assert srv_cap.start() is True
        c1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        c2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            c1.connect(("127.0.0.1", port_cap))
            assert _wait_until(lambda: srv_cap.get_status()["clients"] == 1)
            c2.connect(("127.0.0.1", port_cap))
            assert _wait_until(lambda: srv_cap.stats["rejected_max_clients"] >= 1)
        finally:
            c1.close()
            c2.close()
            srv_cap.stop()

        port = _alloc_free_tcp_port()
        srv = RelayServer(
            host="127.0.0.1",
            port=port,
            on_xsens_datagram=lambda data, wall, perf: xsens_rx.append((data, wall, perf)),
            on_tb100_bytes=lambda data, wall, perf: tb_rx.append((data, wall, perf)),
            on_heartbeat=lambda hb: hb_rx.append(hb),
        )
        assert srv.start() is True

        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            client.settimeout(2.0)
            client.connect(("127.0.0.1", port))
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            positions, quats = _sample_23_segments()
            mxtp02_bytes = pack_mxtp02_datagram(positions, quats, sample_counter=10)
            tb_bytes = pack_tb100_frame(device_ts_us=1_000_000, out_rate_hz=800)
            hb_payload = b'{"com_port":"COM4","serial_open":true,"udp_bound":true}'

            base_qpc_ns = 900_000_000_000
            # Send Xsens (t=0 ms), TB100 (t=+15 ms), Heartbeat (t=+20 ms) in a single TCP burst!
            f_xsens = pack_relay_frame(STREAM_XSENS_UDP, base_qpc_ns, seq=1, payload=mxtp02_bytes)
            f_tb = pack_relay_frame(STREAM_TB100_RAW, base_qpc_ns + 15_000_000, seq=2, payload=tb_bytes)
            f_hb = pack_relay_frame(STREAM_HEARTBEAT, base_qpc_ns + 20_000_000, seq=3, payload=hb_payload, flags=3)
            assert len(f_xsens) == RELAY_HEADER_SIZE + len(mxtp02_bytes)
            assert f_xsens[:4] == RELAY_MAGIC

            client.sendall(f_xsens + f_tb + f_hb)

            assert _wait_until(lambda: len(xsens_rx) == 1 and len(tb_rx) == 1 and len(hb_rx) == 1)

            assert xsens_rx[0][0] == mxtp02_bytes
            assert tb_rx[0][0] == tb_bytes
            assert hb_rx[0]["com_port"] == "COM4"
            assert hb_rx[0]["serial_open"] is True
            assert hb_rx[0]["flags"] == 3

            # Verify Windows QPC 15.0 ms delta between Xsens and TB100 was preserved despite single-burst send!
            dt_perf_ms = (tb_rx[0][2] - xsens_rx[0][2]) * 1000.0
            dt_wall_ms = (tb_rx[0][1] - xsens_rx[0][1]) * 1000.0
            assert 14.0 <= dt_perf_ms <= 16.0
            assert 14.0 <= dt_wall_ms <= 16.0

            st = srv.get_status()
            assert st["connected"] is True
            assert st["clients"] == 1
            assert st["port"] == port
            assert st["heartbeat"]["com_port"] == "COM4"
        finally:
            client.close()
            srv.stop()

    def test_relay_bad_magic_closes_client_and_bind_failure_non_fatal(self) -> None:
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            blocker.bind(("0.0.0.0", 0))
            blocker.listen(1)
            busy_port = int(blocker.getsockname()[1])

            srv_busy = RelayServer(host="0.0.0.0", port=busy_port)
            assert srv_busy.start() is False
            assert srv_busy.bound is False
            assert srv_busy.error is not None
            srv_busy.stop()
        finally:
            blocker.close()

        # #28 (P2): max_clients cap rejects excess connections cleanly
        port_cap = _alloc_free_tcp_port()
        srv_cap = RelayServer(host="127.0.0.1", port=port_cap, max_clients=1)
        assert srv_cap.start() is True
        c1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        c2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            c1.connect(("127.0.0.1", port_cap))
            assert _wait_until(lambda: srv_cap.get_status()["clients"] == 1)
            c2.connect(("127.0.0.1", port_cap))
            assert _wait_until(lambda: srv_cap.stats["rejected_max_clients"] >= 1)
        finally:
            c1.close()
            c2.close()
            srv_cap.stop()

        port = _alloc_free_tcp_port()
        srv = RelayServer(host="127.0.0.1", port=port)
        assert srv.start() is True
        cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            cli.connect(("127.0.0.1", port))
            cli.sendall(b"BAD!" + b"\x00" * 20)
            assert _wait_until(lambda: srv.stats["bad_headers"] >= 1)
        finally:
            cli.close()
            srv.stop()


# =============================================================================
# 4. SensorHub & MockSensorPlayer Integration Tests
# =============================================================================


class TestSensorHubAndMock:
    def test_zero_sensor_startup_and_bind_failure_non_fatal(self) -> None:
        # Hold BOTH a UDP port (no SO_REUSEADDR) and a TCP listening port on 127.0.0.1
        udp_blocker = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        tcp_blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            udp_blocker.bind(("0.0.0.0", 0))
            busy_udp = int(udp_blocker.getsockname()[1])
            tcp_blocker.bind(("127.0.0.1", 0))
            tcp_blocker.listen(1)
            busy_tcp = int(tcp_blocker.getsockname()[1])

            hub = SensorHub(udp_port=busy_udp, relay_port=busy_tcp)
            try:
                hub.start()  # Must NEVER raise even when both ports fail to bind!
                health = hub.get_health()
                assert health["overall"] == "disconnected"
                assert health["xsens_pose"]["connected"] is False
                assert health["xsens_pose"]["error"] is not None
                assert health["xsens_trackers"]["connected"] is False
                assert health["tb100"]["connected"] is False
                assert health["relay"]["connected"] is False

                alert_ids = {a["id"] for a in health["alerts"]}
                assert "xsens_udp_bind_error" in alert_ids
                assert "relay_bind_error" in alert_ids
                assert "xsens_disconnected" in alert_ids
                assert "tb100_disconnected" in alert_ids

                # Verify canonical #8 Section 3 top-level health schema
                assert set(health.keys()) == {
                    "overall",
                    "xsens_pose",
                    "xsens_trackers",
                    "tb100",
                    "relay",
                    "web_serial",
                    "mock",
                    "alerts",
                }
                assert hub.get_latest() == {"mxtp02": None, "mxtp23": None, "tb100": None}
            finally:
                hub.stop()
        finally:
            udp_blocker.close()
            tcp_blocker.close()

    def test_mxtp23_missing_alert_and_drop_counting_over_live_udp(self) -> None:
        udp_port = _alloc_free_udp_port()
        relay_port = _alloc_free_tcp_port()
        hub = SensorHub(udp_port=udp_port, relay_port=relay_port)
        got_mxtp02: List[Dict[str, Any]] = []
        unsub = hub.subscribe_mxtp02(got_mxtp02.append)
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            hub.start()
            positions, quats = _sample_23_segments()
            # Send sample counters 1, 2, 6 -> 3 dropped samples (3, 4, 5)
            for sc in (1, 2, 6):
                pkt = pack_mxtp02_datagram(positions, quats, sample_counter=sc)
                sender.sendto(pkt, ("127.0.0.1", udp_port))
                time.sleep(0.01)

            assert _wait_until(lambda: len(got_mxtp02) >= 3)
            health = hub.get_health()
            assert health["overall"] == "degraded"
            assert health["xsens_pose"]["connected"] is True
            assert health["xsens_pose"]["packets"] == 3
            assert health["xsens_pose"]["drops"] == 3
            assert health["xsens_pose"]["source"] == "udp"
            assert health["xsens_trackers"]["connected"] is False

            mxtp23_alerts = [a for a in health["alerts"] if a["id"] == "mxtp23_missing"]
            assert len(mxtp23_alerts) == 1
            assert mxtp23_alerts[0]["severity"] == "error"
        finally:
            unsub()
            sender.close()
            hub.stop()

    def test_mock_mode_6imu_drop_tracker_and_restore_alerts(self) -> None:
        hub = SensorHub(udp_port=_alloc_free_udp_port(), relay_port=_alloc_free_tcp_port())
        try:
            hub.start()
            res = hub.set_mock_mode(True, scenario="studio_demo")
            assert res["ok"] is True
            assert res["enabled"] is True

            assert _wait_until(
                lambda: (
                    hub.get_health()["xsens_pose"]["connected"]
                    and hub.get_health()["xsens_trackers"]["connected"]
                    and hub.get_health()["tb100"]["connected"]
                ),
                timeout_s=2.5,
            )

            h_ok = hub.get_health()
            assert h_ok["overall"] == "mock"
            assert h_ok["xsens_trackers"]["total_trackers"] == 17
            assert h_ok["xsens_trackers"]["imu6_present"] == [True] * 6
            assert h_ok["xsens_trackers"]["imu6_names"] == list(XSENS_6IMU_NAMES)
            assert h_ok["xsens_trackers"]["imu6_missing"] == []
            assert h_ok["xsens_trackers"]["hand_trackers"] == {"right": True, "left": True}
            assert any(a["id"] == "mock_active" for a in h_ok["alerts"])
            assert not any(a["id"] == "imu6_missing_trackers" for a in h_ok["alerts"])

            # Drop RightForearm (seg_id 10 -> index 5)
            drop_res = hub.trigger_mock_action("drop_tracker")
            assert drop_res["ok"] is True
            assert 10 in drop_res["dropped_trackers"]

            assert _wait_until(
                lambda: "RightForearm" in hub.get_health()["xsens_trackers"]["imu6_missing"],
                timeout_s=1.5,
            )
            h_drop = hub.get_health()
            assert h_drop["xsens_trackers"]["total_trackers"] == 16
            assert h_drop["xsens_trackers"]["imu6_present"] == [True, True, True, True, True, False]
            assert h_drop["xsens_trackers"]["imu6_missing"] == ["RightForearm"]
            miss_alerts = [a for a in h_drop["alerts"] if a["id"] == "imu6_missing_trackers"]
            assert len(miss_alerts) == 1
            assert miss_alerts[0]["severity"] == "error"
            assert "RightForearm" in miss_alerts[0]["detail"]

            # Restore trackers
            rest_res = hub.trigger_mock_action("restore_trackers")
            assert rest_res["ok"] is True
            assert rest_res["dropped_trackers"] == []

            assert _wait_until(
                lambda: hub.get_health()["xsens_trackers"]["imu6_missing"] == [],
                timeout_s=1.5,
            )
            h_rest = hub.get_health()
            assert h_rest["xsens_trackers"]["total_trackers"] == 17
            assert h_rest["xsens_trackers"]["imu6_present"] == [True] * 6
            assert not any(a["id"] == "imu6_missing_trackers" for a in h_rest["alerts"])

            # Ring buffers should contain recent frames
            rings = hub.get_ring_buffers(duration_s=5.0)
            assert len(rings["mxtp02"]) >= 2
            assert len(rings["mxtp23"]) >= 2
            assert len(rings["tb100"]) >= 2

            # Idempotent set_mock_mode(True) with unchanged scenario must NOT wipe buffers/packets
            pkts_before = hub.get_health()["xsens_pose"]["packets"]
            again = hub.set_mock_mode(True, scenario="studio_demo")
            assert again["ok"] is True
            assert again["enabled"] is True
            assert hub.get_health()["xsens_pose"]["packets"] >= pkts_before

            # Disabling mock mode clears mock buffers cleanly
            off_res = hub.set_mock_mode(False)
            assert off_res["enabled"] is False
            assert hub.get_latest() == {"mxtp02": None, "mxtp23": None, "tb100": None}
        finally:
            hub.stop()

    def test_web_serial_chunk_ingest_and_crc_filtering(self) -> None:
        hub = SensorHub(udp_port=_alloc_free_udp_port(), relay_port=_alloc_free_tcp_port())
        tb_frames: List[Dict[str, Any]] = []
        unsub = hub.subscribe_tb100(tb_frames.append)
        try:
            hub.start()
            now_wall = time.time()
            browser_perf_ms = 2500.0
            clock_offset_s = now_wall - (browser_perf_ms * 1e-3)

            hub.set_web_serial_status(
                connected=True, rtt_ms=1.75, clock_offset_s=clock_offset_s
            )

            good1 = pack_tb100_frame(device_ts_us=2_000_000, acc_g=(0.0, 0.0, -1.0), temp_c=31, out_rate_hz=800, qos=7)
            bad = pack_tb100_frame(device_ts_us=2_007_500, corrupt_crc=True)
            good2 = pack_tb100_frame(device_ts_us=2_015_000, acc_g=(0.1, 0.0, -1.0), temp_c=31, out_rate_hz=800, qos=7)

            n_valid = hub.ingest_web_serial_chunk(
                raw_bytes=good1 + bad + good2,
                browser_perf_ms=browser_perf_ms,
                server_recv_ts_s=now_wall,
                clock_offset_s=clock_offset_s,
            )

            assert n_valid == 2
            assert len(tb_frames) == 2
            assert all(f["crc_ok"] and f["source"] == "web_serial" for f in tb_frames)
            assert tb_frames[1]["perf_ts_s"] > tb_frames[0]["perf_ts_s"]

            health = hub.get_health()
            assert health["tb100"]["connected"] is True
            assert health["tb100"]["source"] == "web_serial"
            assert health["tb100"]["packets"] == 2
            assert health["tb100"]["crc_errors"] == 1
            assert health["tb100"]["temp_c"] == pytest.approx(31.0)
            assert health["tb100"]["qos"] == 7
            assert health["web_serial"]["connected"] is True
            assert health["web_serial"]["rtt_ms"] == pytest.approx(1.75)
            assert health["web_serial"]["clock_offset_s"] == pytest.approx(clock_offset_s)

            latest_tb = hub.get_latest()["tb100"]
            assert latest_tb is not None
            assert latest_tb["device_ts_us"] == 2_015_000
            assert latest_tb["out_rate_hz"] == 800

            # #4 (P1): Isolated per-transport TB100 decoders & active source selector prevent interleaving
            assert hub.tb100_decoders["web_serial"] is not hub.tb100_decoders["relay"]
            assert hub.tb100_decoders["web_serial"] is not hub.tb100_decoders["direct_serial"]
            relay_pkt = pack_tb100_frame(device_ts_us=9_000_000)
            hub._on_relay_tb100(relay_pkt, now_wall + 0.01, time.perf_counter())
            # While web_serial is active in auto mode, relay must NOT overwrite latest_tb100
            assert hub.get_latest()["tb100"]["source"] == "web_serial"
            assert hub.get_latest()["tb100"]["device_ts_us"] == 2_015_000
            # Explicit source switch accepts relay cleanly
            assert hub.set_active_tb100_source("relay")["ok"] is True
            hub._on_relay_tb100(pack_tb100_frame(device_ts_us=9_007_500), now_wall + 0.02, time.perf_counter())
            assert hub.get_latest()["tb100"]["source"] == "relay"
            assert hub.set_active_tb100_source("bogus")["ok"] is False
        finally:
            unsub()
            hub.stop()

    def test_deterministic_mock_player_all_actions_and_physics(self) -> None:
        # Determinism check: identical seeds produce identical synthesized frames
        p1 = MockSensorPlayer(seed=12345)
        p2 = MockSensorPlayer(seed=12345)

        for action in MOCK_ACTIONS:
            r1 = p1.trigger_action(action)
            r2 = p2.trigger_action(action)
            assert r1["ok"] is True
            assert r2["ok"] is True
            m02_1, m23_1 = p1.synthesize_xsens_pair(2.5, 100.0, 10.0, 1)
            m02_2, m23_2 = p2.synthesize_xsens_pair(2.5, 100.0, 10.0, 1)
            tb_1 = p1.synthesize_tb100_frame(2.5, 100.0, 10.0)
            tb_2 = p2.synthesize_tb100_frame(2.5, 100.0, 10.0)
            assert np.allclose(m02_1["segment_positions"][1], m02_2["segment_positions"][1])
            assert set(m23_1["trackers"].keys()) == set(m23_2["trackers"].keys())
            assert np.allclose(tb_1["quat_wxyz"], tb_2["quat_wxyz"])
            assert np.allclose(tb_1["acc_g"], tb_2["acc_g"])
            assert np.allclose(tb_1["gyro_rads"], tb_2["gyro_rads"])

        # Unknown action rejected cleanly
        bad = p1.trigger_action("nonexistent_action")
        assert bad["ok"] is False
        assert bad["error"] is not None

        # Physics check 1: tpose negative specific force (~[0, 0, -1] g in TB100 world)
        p_phys = MockSensorPlayer(seed=2026)
        p_phys.trigger_action("tpose")
        tb_static = p_phys.synthesize_tb100_frame(5.0, 500.0, 50.0)
        r_tb_s = _quat_wxyz_to_mat(tb_static["quat_wxyz"])
        acc_tb_world_g = r_tb_s @ tb_static["acc_g"]
        assert np.allclose(acc_tb_world_g, [0.0, 0.0, -1.0], atol=0.02)

        # Physics check 2: grasp_verify constant rigid-grasp offset G0 with psi=37 deg & dt=28 ms
        p_phys.trigger_action("grasp_verify")
        r_map = _rot_y(math.radians(37.0)) @ TB100_ZUP_TO_SMPL_RXM90
        t_eval = 5.0
        m02, _ = p_phys.synthesize_xsens_pair(t_eval, 500.0, 50.0, 10)
        # Account for 28 ms TB100 pipeline lag
        tb = p_phys.synthesize_tb100_frame(t_eval + 0.028, 500.028, 50.028)
        r_hand_mvn = _quat_wxyz_to_mat(m02["segment_quats_wxyz"][11])
        r_wh_smpl = XSENS_ZUP_TO_SMPL @ r_hand_mvn @ XSENS_ZUP_TO_SMPL.T
        r_wo_smpl = r_map @ _quat_wxyz_to_mat(tb["quat_wxyz"])
        g_measured = r_wh_smpl.T @ r_wo_smpl
        assert _geodesic_deg(g_measured, GRASP_VERIFY_G0) < 0.5

        # Physics check 3: pickup_swing stationary start (u=0.3s) vs dynamic swing (u=4.5s)
        p_phys.trigger_action("pickup_swing")
        tb_start = p_phys.synthesize_tb100_frame(0.3 + 0.028, 10.3, 1.3)
        tb_swing = p_phys.synthesize_tb100_frame(4.5 + 0.028, 14.5, 5.5)
        assert float(np.linalg.norm(tb_start["gyro_rads"])) < 0.05
        assert float(np.linalg.norm(tb_swing["gyro_rads"])) > 0.4

        # #22 (P2): +2864 ppm drift means device clock runs faster than host (device_ts > host_ts)
        tb_t0 = p_phys.synthesize_tb100_frame(0.0, 100.0, 10.0)
        tb_t10 = p_phys.synthesize_tb100_frame(10.0, 110.0, 20.0)
        hw_dt_s = (tb_t10["device_ts_unwrapped_us"] - tb_t0["device_ts_unwrapped_us"]) * 1e-6
        assert hw_dt_s == pytest.approx(10.0 * (1.0 + 2864e-6), abs=1e-4)

    def test_mock_player_raw_npz_replay(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        n = 10
        ts = np.arange(n, dtype=np.float64) / 60.0
        np.savez(
            raw_dir / "mxtp02_pose.npz",
            host_ts_s=ts,
            segment_positions=np.zeros((n, 23, 3), dtype=np.float64),
            segment_quats_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (n, 23, 1)),
        )
        np.savez(
            raw_dir / "mxtp23_trackers.npz",
            host_ts_s=ts,
            quat_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (n, 17, 1)),
            free_acc=np.zeros((n, 17, 3), dtype=np.float64),
            local_acc=np.tile([0.0, 0.0, 9.81], (n, 17, 1)),
            ang_vel=np.zeros((n, 17, 3), dtype=np.float64),
        )
        np.savez(
            raw_dir / "tb100_imu.npz",
            host_ts_s=ts,
            quat_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
            acc_sensor_g=np.tile([0.0, 0.0, -1.0], (n, 1)),
            gyro_sensor_rads=np.zeros((n, 3), dtype=np.float64),
        )

        got02: List[Dict[str, Any]] = []
        got23: List[Dict[str, Any]] = []
        gottb: List[Dict[str, Any]] = []
        player = MockSensorPlayer(
            on_mxtp02=got02.append, on_mxtp23=got23.append, on_tb100=gottb.append
        )
        try:
            player.start(scenario="replay", source_dir=str(tmp_path))
            assert _wait_until(
                lambda: len(got02) >= 2 and len(got23) >= 2 and len(gottb) >= 2,
                timeout_s=2.0,
            )
            assert got02[0]["source"] == "mock"
            assert len(got23[0]["trackers"]) == 17
            assert gottb[0]["crc_ok"] is True
        finally:
            player.stop()


# =============================================================================
# 5. Config Constants, Mesh Discovery & Path-Traversal Rejection Tests
# =============================================================================


class TestConfigAndMeshes:
    def test_canonical_constants_and_wsl_ip(self) -> None:
        assert XSENS_6IMU_SEGMENT_IDS == (1, 21, 17, 7, 14, 10)
        assert XSENS_6IMU_NAMES == (
            "Pelvis",
            "LeftLowerLeg",
            "RightLowerLeg",
            "Head",
            "LeftForearm",
            "RightForearm",
        )
        assert SMPL24_SENSOR_ROT_INDICES == (0, 4, 5, 15, 18, 19)
        assert SMPL24_SENSOR_POS_INDICES == (0, 7, 8, 15, 20, 21)
        assert SMPLH_PALM_INDICES == (25, 40)
        assert TB100_GRAVITY_MPS2 == pytest.approx(9.794)
        # #14 (P1): Loopback default bindings unless overridden via env
        assert demo_config.HTTP_HOST == "127.0.0.1"
        assert demo_config.WS_HOST == "127.0.0.1"
        assert demo_config.RELAY_TCP_HOST == "127.0.0.1"

        ip = get_wsl_eth0_ip()
        parts = ip.split(".")
        assert len(parts) == 4
        assert all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)

    def test_discover_object_meshes_schema_and_files(self) -> None:
        meshes = discover_object_meshes()
        assert isinstance(meshes, list)
        assert len(meshes) > 0, "Expected at least one dataset/badminton mesh in repo"
        ids = set()
        for entry in meshes:
            assert {"id", "name", "category", "path", "abs_path", "ext", "size_bytes"}.issubset(
                entry.keys()
            )
            assert entry["id"] not in ids
            ids.add(entry["id"])
            p = Path(str(entry["abs_path"]))
            assert p.is_file()
            assert str(entry["ext"]).lower() in demo_config.UPLOADED_MESH_EXTS

        # First discovered mesh resolves cleanly via resolve_mesh_file
        first = meshes[0]
        resolved = resolve_mesh_file(str(first["path"]))
        assert resolved is not None
        assert resolved == Path(str(first["abs_path"])).resolve()

    def test_resolve_mesh_file_blocks_path_traversal_and_symlink_escape(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Built-in traversal & out-of-root repo file rejections
        assert resolve_mesh_file("") is None
        assert resolve_mesh_file("../../etc/passwd") is None
        assert resolve_mesh_file("/etc/passwd") is None
        assert resolve_mesh_file("demo/backend/server.py") is None
        assert resolve_mesh_file("demo/backend/config.py") is None
        assert resolve_mesh_file("demo/profiles/meshes/../../backend/config.py") is None
        assert resolve_mesh_file("outputs/badminton_eval_20261217/data/../../../demo/backend/server.py") is None

        # Symlink escape inside an allowed mesh root MUST be rejected!
        allowed_root = tmp_path / "allowed_meshes"
        allowed_root.mkdir()
        secret_file = tmp_path / "secret.obj"
        secret_file.write_text("v 0 0 0\n", encoding="utf-8")
        legit_file = allowed_root / "cube.obj"
        legit_file.write_text("v 0 0 0\n", encoding="utf-8")
        non_mesh_file = allowed_root / "weights.pt"
        non_mesh_file.write_bytes(b"not a mesh")
        escape_link = allowed_root / "escape.obj"
        escape_link.symlink_to(secret_file)

        monkeypatch.setattr(demo_config, "MESH_SEARCH_ROOTS", (("uploaded", allowed_root),))
        monkeypatch.setattr(demo_config, "UPLOADED_MESHES_DIR", allowed_root)

        assert resolve_mesh_file(str(legit_file)) == legit_file.resolve()
        assert resolve_mesh_file(str(non_mesh_file)) is None
        assert resolve_mesh_file(str(escape_link)) is None
        assert resolve_mesh_file(str(secret_file)) is None
        assert resolve_mesh_file(str(allowed_root / ".." / "secret.obj")) is None
