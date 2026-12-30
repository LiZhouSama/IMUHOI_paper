"""Phase 2 end-to-end tests for Slice C Flask REST + WebSocket server + real IMU-HOI++ GPU inference."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import socket
import time
from pathlib import Path
from typing import Any, Dict

import pytest
import websockets

from backend.sensors.tb100_serial import pack_tb100_frame
from backend.server import StudioState, StudioWebSocketServer, create_app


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


def _wait_until(predicate, timeout_s: float = 5.0, interval_s: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return bool(predicate())


def _make_isolated_studio(tmp_path: Path):
    ws_port = _alloc_free_tcp_port()
    state = StudioState(
        http_port=_alloc_free_tcp_port(),
        ws_port=ws_port,
        udp_port=_alloc_free_udp_port(),
        relay_port=_alloc_free_tcp_port(),
        captures_dir=tmp_path / "captures",
        profiles_dir=tmp_path / "profiles",
        uploaded_meshes_dir=tmp_path / "uploaded_meshes",
        auto_mock=False,
    )
    app = create_app(state)
    client = app.test_client()
    ws_srv = StudioWebSocketServer(state, host="127.0.0.1", port=ws_port, live_hz=30.0)
    ws_srv.start()
    return state, client, ws_srv, ws_port


async def _fetch_one_live_frame(ws_port: int) -> Dict[str, Any]:
    uri = f"ws://127.0.0.1:{ws_port}/ws/live"
    async with websockets.connect(uri) as ws:
        raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
        return json.loads(raw)


class TestServerE2E:
    def test_zero_sensor_startup_assets_profiles_and_serial_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        state, client, ws_srv, _ = _make_isolated_studio(tmp_path)
        try:
            # 1) /api/status with 0 sensors connected
            r_st = client.get("/api/status")
            assert r_st.status_code == 200
            st = r_st.get_json()
            assert st["ok"] is True
            assert st["health"]["overall"] == "disconnected"
            assert st["recording"]["active"] is False
            assert "wsl_eth0_ip" in st
            assert "inference" in st and isinstance(st["inference"]["available"], bool)

            # 2) /api/smplh_template
            r_tpl = client.get("/api/smplh_template")
            assert r_tpl.status_code == 200
            tpl = r_tpl.get_json()
            assert len(tpl["vertices"]) == 6890
            assert len(tpl["faces"]) == 13776
            assert tpl["palm_indices"] == [25, 40]

            # 3) /api/meshes + /api/meshes/file + traversal/non-mesh blocking + upload
            r_m = client.get("/api/meshes")
            assert r_m.status_code == 200
            meshes = r_m.get_json()["meshes"]
            assert len(meshes) > 0

            r_mf = client.get(f"/api/meshes/file?path={meshes[0]['path']}")
            assert r_mf.status_code == 200
            assert len(r_mf.data) > 0

            assert client.get("/api/meshes/file?path=../../etc/passwd").status_code == 404
            assert client.get("/api/meshes/file?path=demo/backend/server.py").status_code == 404
            assert client.get("/api/meshes/file").status_code == 400

            # Upload valid .obj & reject unsupported .exe
            r_up = client.post(
                "/api/meshes/upload",
                data={"file": (io.BytesIO(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"), "tri.obj")},
                content_type="multipart/form-data",
            )
            assert r_up.status_code == 200
            assert r_up.get_json()["ok"] is True
            assert (tmp_path / "uploaded_meshes" / "tri.obj").is_file()

            r_bad_up = client.post(
                "/api/meshes/upload",
                data={"file": (io.BytesIO(b"MZ"), "evil.exe")},
                content_type="multipart/form-data",
            )
            assert r_bad_up.status_code == 400

            # 4) Profiles CRUD
            r_p0 = client.get("/api/profiles")
            assert r_p0.status_code == 200
            assert len(r_p0.get_json()["profiles"]) == 1

            r_ps = client.post(
                "/api/profiles",
                json={
                    "profile_id": "test_racket",
                    "name": "Test Racket",
                    "euler_deg": [10.0, -5.0, 15.0],
                    "lever_arm_sensor_m": [0.0, 0.05, 0.0],
                    "mesh_scale": 1.0,
                },
            )
            assert r_ps.status_code == 200
            assert r_ps.get_json()["profile"]["profile_id"] == "test_racket"
            assert len(client.get("/api/profiles").get_json()["profiles"]) == 2

            r_pd = client.delete("/api/profiles/test_racket")
            assert r_pd.status_code == 200
            assert len(client.get("/api/profiles").get_json()["profiles"]) == 1
            assert client.delete("/api/profiles/does_not_exist").status_code == 404

            # 5) Serial endpoint validation & failure propagation (#17 fix regression)
            assert client.post("/api/sensors/serial", json={"action": "bogus"}).status_code == 400
            assert client.post("/api/sensors/serial", json={"action": "connect"}).status_code == 400
            assert client.post("/api/sensors/serial", json={"action": "disconnect"}).status_code == 200

            monkeypatch.setattr(
                state.hub,
                "connect_direct_serial",
                lambda port, baud=115200: {"ok": False, "error": "pyserial missing"},
            )
            r_ser_fail = client.post(
                "/api/sensors/serial",
                json={"action": "connect", "port": "/dev/ttyUSB99", "baud": 115200},
            )
            assert r_ser_fail.status_code == 400
            assert r_ser_fail.get_json()["ok"] is False

            # 6) #1 (P0) mock source_dir confinement + #13 (P1) mesh_path validation + #14 (P1) Origin check
            assert (
                client.post(
                    "/api/sensors/mock",
                    json={"enabled": True, "source_dir": "../../etc"},
                ).status_code
                == 400
            )
            assert (
                client.post(
                    "/api/sensors/mock",
                    json={"enabled": True, "source_dir": "/tmp"},
                ).status_code
                == 400
            )
            assert (
                client.post(
                    "/api/calibration/object_extrinsic",
                    json={"mesh_path": "demo/backend/server.py"},
                ).status_code
                == 400
            )
            assert (
                client.post(
                    "/api/profiles",
                    json={"profile_id": "bad_mesh_prof", "name": "Bad", "mesh_path": "../../etc/passwd"},
                ).status_code
                == 400
            )
            # Non-loopback Origin rejected with HTTP 403 (#14)
            r_bad_origin = client.get(
                "/api/status", headers={"Origin": "https://evil.example"}
            )
            assert r_bad_origin.status_code == 403
            r_ok_origin = client.get(
                "/api/status", headers={"Origin": "http://127.0.0.1:5173"}
            )
            assert r_ok_origin.status_code == 200
            assert r_ok_origin.headers.get("Access-Control-Allow-Origin") == "http://127.0.0.1:5173"

            # #8 (P1): Stale/absent sensors rejected by dock_probe, object_init, lock_grasp
            assert client.post("/api/calibration/dock_probe", json={}).status_code == 400
            assert client.post("/api/calibration/object_init", json={"mode": "manual", "manual_pos": [0, 1, 0]}).status_code == 400
            assert client.post("/api/verify/lock_grasp", json={"hand": "right"}).status_code == 400
        finally:
            ws_srv.stop()
            state.shutdown()

    def test_ws_live_schema_and_web_serial_ingest(self, tmp_path: Path) -> None:
        state, _, ws_srv, ws_port = _make_isolated_studio(tmp_path)
        try:
            async def _exercise_ws() -> None:
                # 1) /ws/live initial frame & ping/pong
                async with websockets.connect(f"ws://127.0.0.1:{ws_port}/ws/live") as ws_live:
                    raw = await asyncio.wait_for(ws_live.recv(), timeout=3.0)
                    frame = json.loads(raw)
                    assert frame["type"] == "live_frame"
                    assert set(frame.keys()) == {
                        "type",
                        "ts",
                        "health",
                        "recording",
                        "cal_job",
                        "human",
                        "object",
                        "verify",
                        "imu6",
                    }
                    assert frame["human"]["present"] is False
                    assert len(frame["human"]["local_quats_xyzw"]) == 208
                    assert len(frame["human"]["joints_24"]) == 24
                    assert frame["object"]["pos_source"] == "unknown"
                    assert frame["object"]["pos"] is None

                    await ws_live.send(json.dumps({"type": "ping", "t0_ms": 1234.5}))
                    pong = None
                    for _ in range(10):
                        msg = json.loads(await asyncio.wait_for(ws_live.recv(), timeout=2.0))
                        if msg.get("type") == "pong":
                            pong = msg
                            break
                    assert pong is not None
                    assert pong["t0_ms"] == pytest.approx(1234.5)
                    assert isinstance(pong["server_ts_s"], float)

                # 2) /ws/ingest/tb100 ping/pong + base64 chunk ingest
                async with websockets.connect(
                    f"ws://127.0.0.1:{ws_port}/ws/ingest/tb100"
                ) as ws_ing:
                    t0_ms = 5000.0
                    await ws_ing.send(json.dumps({"type": "ping", "t0_ms": t0_ms, "rtt_ms": 1.2}))
                    pong = json.loads(await asyncio.wait_for(ws_ing.recv(), timeout=2.0))
                    assert pong["type"] == "pong"
                    assert pong["t0_ms"] == pytest.approx(t0_ms)
                    offset_s = float(pong["server_ts_s"]) - (t0_ms * 1e-3)

                    pkt = pack_tb100_frame(
                        device_ts_us=7_000_000,
                        acc_g=(0.0, 0.0, -1.0),
                        temp_c=33,
                        out_rate_hz=800,
                        qos=7,
                    )
                    await ws_ing.send(
                        json.dumps(
                            {
                                "type": "chunk",
                                "browser_perf_ms": t0_ms + 5.0,
                                "data_b64": base64.b64encode(pkt).decode("ascii"),
                                "clock_offset_s": offset_s,
                                "rtt_ms": 1.2,
                            }
                        )
                    )
                    assert _wait_until(
                        lambda: state.hub.get_health()["tb100"]["packets"] >= 1,
                        timeout_s=2.0,
                    )
                    h = state.hub.get_health()
                    assert h["tb100"]["connected"] is True
                    assert h["tb100"]["source"] == "web_serial"
                    assert h["web_serial"]["connected"] is True
                    assert h["web_serial"]["rtt_ms"] == pytest.approx(1.2)

                # Disconnecting ingest WS updates web_serial.connected -> False
                assert _wait_until(
                    lambda: state.hub.get_health()["web_serial"]["connected"] is False,
                    timeout_s=2.0,
                )

                # 3) Unknown WS path rejected with 1008
                async with websockets.connect(f"ws://127.0.0.1:{ws_port}/ws/unknown") as ws_bad:
                    with pytest.raises(websockets.exceptions.ConnectionClosed) as exc_info:
                        await asyncio.wait_for(ws_bad.recv(), timeout=2.0)
                    close_code = (
                        exc_info.value.rcvd.code
                        if getattr(exc_info.value, "rcvd", None) is not None
                        else exc_info.value.code
                    )
                    assert close_code == 1008

                # 4) #14 (P1): Non-loopback Origin on WS handshake rejected with HTTP 403
                with pytest.raises(Exception) as ws_exc:
                    async with websockets.connect(
                        f"ws://127.0.0.1:{ws_port}/ws/live",
                        origin="https://evil.example",
                    ):
                        pass
                status_code = getattr(ws_exc.value, "status_code", None)
                if status_code is None and hasattr(ws_exc.value, "response"):
                    status_code = getattr(ws_exc.value.response, "status_code", None)
                assert status_code == 403 or "403" in str(ws_exc.value)

            asyncio.run(_exercise_ws())
        finally:
            ws_srv.stop()
            state.shutdown()

    def test_full_4_stage_workflow_record_crop_and_gpu_inference(self, tmp_path: Path) -> None:
        state, client, ws_srv, ws_port = _make_isolated_studio(tmp_path)
        try:
            # --- Stage 1: Connect Simulator + Mock Idempotency Regression ---
            r_mock = client.post(
                "/api/sensors/mock", json={"enabled": True, "scenario": "studio_demo"}
            )
            assert r_mock.status_code == 200
            assert _wait_until(
                lambda: (
                    state.hub.get_health()["xsens_pose"]["packets"] >= 5
                    and state.hub.get_health()["xsens_trackers"]["packets"] >= 5
                    and state.hub.get_health()["tb100"]["packets"] >= 10
                ),
                timeout_s=3.0,
            )

            pkts_before = state.hub.get_health()["xsens_pose"]["packets"]
            r_act = client.post(
                "/api/sensors/mock", json={"enabled": True, "action": "tpose"}
            )
            assert r_act.status_code == 200
            assert r_act.get_json()["mock"].get("unchanged") is True
            assert state.hub.get_health()["xsens_pose"]["packets"] >= pkts_before

            # Unknown mock action must return 400
            r_bad_act = client.post("/api/sensors/mock", json={"action": "invalid_xyz"})
            assert r_bad_act.status_code == 400

            # --- Stage 2: Calibrate (Human -> Object Level/Extrinsic -> World Gyro -> Object Init) ---
            time.sleep(0.3)  # let action blend complete into tpose
            r_hum = client.post(
                "/api/calibration/human", json={"duration_s": 0.45, "mode": "auto"}
            )
            assert r_hum.status_code == 200
            cal_h = r_hum.get_json()["calibration"]
            assert cal_h["human_calibrated"] is True
            assert max(cal_h["human_errors_deg"]) < 2.0

            r_lvl = client.post("/api/calibration/object_level", json={"duration_s": 0.3})
            assert r_lvl.status_code == 200
            assert r_lvl.get_json()["calibration"]["obj_extrinsic_calibrated"] is True

            # Reset extrinsic back to identity to match mock simulator's R_SO = I
            r_ext = client.post(
                "/api/calibration/object_extrinsic",
                json={"euler_deg": [0.0, 0.0, 0.0], "lever_arm_sensor_m": [0.0, 0.0, 0.0], "mesh_scale": 1.0},
            )
            assert r_ext.status_code == 200

            # World gyro-yaw + latency calibration on gyro_wave
            assert client.post("/api/sensors/mock", json={"action": "gyro_wave"}).status_code == 200
            time.sleep(0.35)
            r_gyro = client.post(
                "/api/calibration/world_gyro", json={"duration_s": 3.6, "hand": "auto"}
            )
            assert r_gyro.status_code == 200, r_gyro.get_json()
            cal_w = r_gyro.get_json()["calibration"]
            assert cal_w["world_calibrated"] is True
            assert abs(cal_w["world_yaw_deg"] - 37.0) < 2.5
            assert abs(cal_w["sync_dt_ms"] - 28.0) < 6.0
            assert cal_w["gyro_corr"] > 0.90
            # #24 (P2): gyro_bias_tb persisted on SessionCalibration
            assert "gyro_bias_tb" in cal_w and len(cal_w["gyro_bias_tb"]) == 3

            # Dock probe + bimanual_clamp object init
            assert client.post("/api/sensors/mock", json={"action": "bimanual_clamp"}).status_code == 200
            time.sleep(0.35)
            r_dock = client.post(
                "/api/calibration/dock_probe",
                json={"anchor_joint": "right_palm", "hand_offset_m": [0.0, 0.0, 0.0]},
            )
            assert r_dock.status_code == 200
            assert r_dock.get_json()["calibration"]["dock_pos"] is not None

            r_init = client.post(
                "/api/calibration/object_init",
                json={"mode": "bimanual_clamp", "contact_init": [0, 0, 0]},
            )
            assert r_init.status_code == 200
            assert r_init.get_json()["calibration"]["obj_init_confirmed"] is True

            frame_init = asyncio.run(_fetch_one_live_frame(ws_port))
            assert frame_init["human"]["present"] is True
            assert frame_init["object"]["present"] is True
            assert frame_init["object"]["pos_source"] == "confirmed_init"
            assert frame_init["object"]["pos"] is not None

            # --- Stage 3: Verify Lockstep Gate ---
            assert client.post("/api/sensors/mock", json={"action": "grasp_verify"}).status_code == 200
            time.sleep(0.35)
            r_lock = client.post("/api/verify/lock_grasp", json={"hand": "right"})
            assert r_lock.status_code == 200
            time.sleep(0.15)

            frame_grip = asyncio.run(_fetch_one_live_frame(ws_port))
            assert frame_grip["verify"]["locked"] is True
            assert frame_grip["verify"]["hand"] == "right"
            assert frame_grip["object"]["pos_source"] == "rigid_grip"
            assert frame_grip["verify"]["grasp_err_deg"] is not None
            assert frame_grip["verify"]["grasp_err_deg"] < 4.0

            assert client.post("/api/verify/reset_grasp").status_code == 200
            r_app = client.post("/api/verify/approve", json={"approved": True})
            assert r_app.status_code == 200
            assert r_app.get_json()["calibration"]["verify_approved"] is True

            # --- Stage 4: Record -> Stop & Auto-Export -> Playback -> Crop -> Re-Export -> GPU Infer ---
            assert client.post("/api/sensors/mock", json={"action": "pickup_swing"}).status_code == 200
            time.sleep(0.3)

            r_rec = client.post(
                "/api/record/start",
                json={
                    "seq_name": "e2e_take",
                    "human_imu_source": "real",
                    "acc_filter_mode": "imuhoi_7_5hz",
                    "apply_lever_arm": False,
                },
            )
            assert r_rec.status_code == 200
            time.sleep(0.1)

            frame_rec = asyncio.run(_fetch_one_live_frame(ws_port))
            assert frame_rec["recording"]["active"] is True
            assert frame_rec["object"]["pos_source"] == "ghost_anchor"

            # #11 (P1): Switching sensor source during active recording rejected with HTTP 409
            r_sw_busy = client.post("/api/sensors/mock", json={"enabled": False})
            assert r_sw_busy.status_code == 409

            time.sleep(1.4)
            r_stop = client.post("/api/record/stop")
            assert r_stop.status_code == 200
            stop_body = r_stop.get_json()
            assert stop_body["export_error"] is None, stop_body["export_error"]
            assert stop_body["export"] is not None
            take_id = stop_body["take"]["take_id"]
            pt_file = stop_body["export"]["filename"]

            # #30 (P2): Hidden dotfiles in exports/ are ignored by /sessions & rejected by /infer
            exports_dir = tmp_path / "captures" / take_id / "exports"
            (exports_dir / ".tmp_infer_deadbeef.part").write_bytes(b"partial")
            (exports_dir / ".hidden.pt").write_bytes(b"hidden")

            # Sessions list
            r_sess = client.get("/api/sessions")
            assert r_sess.status_code == 200
            sessions = r_sess.get_json()["sessions"]
            this_sess = next(s for s in sessions if s["take_id"] == take_id)
            assert all(not e["filename"].startswith(".") for e in this_sess["exports"])
            assert client.post(
                f"/api/sessions/{take_id}/infer", json={"pt_file": ".hidden.pt"}
            ).status_code == 400

            # Playback bundle
            r_pb = client.get(f"/api/sessions/{take_id}/playback?pt={pt_file}")
            assert r_pb.status_code == 200
            pb = r_pb.get_json()
            T = pb["num_frames"]
            assert T >= 30
            assert pb["inference_ready"] is True
            assert len(pb["local_quats_xyzw"]) == T
            assert len(pb["root_trans"]) == T
            assert len(pb["obj_rot_xyzw"]) == T
            assert len(pb["waveforms"]["hand_speed"]) == T

            # Crop check & #9/#10: nonzero crop BEFORE parent inference is marked inference_ready=False
            r_cc = client.get(f"/api/sessions/{take_id}/crop_check?pt={pt_file}&start=0")
            assert r_cc.status_code == 200
            cc = r_cc.get_json()
            assert "is_stationary" in cc and "hand_speed_mps" in cc

            end_f = min(T - 1, 25)
            r_crop_unver = client.post(
                f"/api/sessions/{take_id}/crop",
                json={
                    "source_pt": pt_file,
                    "start_frame": 2,
                    "end_frame": end_f,
                    "reanchor_mode": "auto",
                },
            )
            assert r_crop_unver.status_code == 200
            unver_crop_info = r_crop_unver.get_json()["crop"]
            crop_T = end_f - 2 + 1
            assert unver_crop_info["num_frames"] == crop_T
            if unver_crop_info["inference_ready"] is False:
                # #9 (P1): Backend rejects inference on captures with inference_ready=False (HTTP 400)
                r_reject_unver = client.post(
                    f"/api/sessions/{take_id}/infer",
                    json={"pt_file": unver_crop_info["filename"]},
                )
                assert r_reject_unver.status_code == 400

            # Re-export with synthetic human IMUs + standard_12hz
            r_reexp = client.post(
                f"/api/sessions/{take_id}/export",
                json={
                    "human_imu_source": "synth",
                    "acc_filter_mode": "standard_12hz",
                    "apply_lever_arm": False,
                },
            )
            assert r_reexp.status_code == 200

            # Infer path-traversal rejection (#17 security fix regression)
            assert (
                client.post(
                    f"/api/sessions/{take_id}/infer", json={"pt_file": "../calibration.json"}
                ).status_code
                == 400
            )
            assert (
                client.post(
                    f"/api/sessions/{take_id}/infer", json={"pt_file": "/etc/passwd"}
                ).status_code
                == 400
            )

            # Real GPU IMU-HOI++ inference E2E on full exported take -> then verified crop -> GPU inference on cropped take!
            st_info = client.get("/api/status").get_json()["inference"]
            if st_info["available"]:
                def _run_and_verify_infer(target_pt: str, expected_len: int) -> None:
                    r_inf = client.post(
                        f"/api/sessions/{take_id}/infer", json={"pt_file": target_pt}
                    )
                    assert r_inf.status_code == 200, r_inf.get_json()
                    job_id = r_inf.get_json()["job_id"]

                    final_job: Dict[str, Any] = {}

                    def _job_done() -> bool:
                        nonlocal final_job
                        resp = client.get(f"/api/jobs/{job_id}")
                        assert resp.status_code == 200
                        final_job = resp.get_json()
                        return final_job["status"] in ("done", "error")

                    assert _wait_until(_job_done, timeout_s=60.0, interval_s=0.25)
                    assert final_job["status"] == "done", final_job.get("error")
                    infer_file = final_job["infer_file"]
                    assert infer_file is not None

                    r_pb_ai = client.get(
                        f"/api/sessions/{take_id}/playback?pt={target_pt}&infer={infer_file}"
                    )
                    assert r_pb_ai.status_code == 200, r_pb_ai.get_json()
                    pb_ai = r_pb_ai.get_json()
                    assert pb_ai["num_frames"] == expected_len
                    assert pb_ai["pred_human"] is not None
                    assert len(pb_ai["pred_human"]["local_quats_xyzw"]) == expected_len
                    assert len(pb_ai["pred_human"]["root_trans"]) == expected_len
                    assert pb_ai["pred_obj_trans"] is not None
                    assert len(pb_ai["pred_obj_trans"]) == expected_len
                    assert pb_ai["pred_contact"] is not None
                    assert len(pb_ai["pred_contact"]) == expected_len

                # 1) Full exported take GPU inference
                _run_and_verify_infer(pt_file, T)

                # 2) Crop AFTER parent inference exists -> inherits parent_inference (inference_ready=True) -> GPU inference!
                r_crop_ver = client.post(
                    f"/api/sessions/{take_id}/crop",
                    json={
                        "source_pt": pt_file,
                        "start_frame": 2,
                        "end_frame": end_f,
                        "reanchor_mode": "auto",
                    },
                )
                assert r_crop_ver.status_code == 200
                ver_crop_info = r_crop_ver.get_json()["crop"]
                assert ver_crop_info["inference_ready"] is True
                assert ver_crop_info["obj_trans_source"] == "parent_inference"
                _run_and_verify_infer(ver_crop_info["filename"], crop_T)

            # #11 (P1): Switching source while idle invalidates source-dependent calibration & approval
            r_sw_idle = client.post("/api/sensors/mock", json={"enabled": False})
            assert r_sw_idle.status_code == 200
            cal_after = client.get("/api/calibration").get_json()["calibration"]
            assert cal_after["human_calibrated"] is False
            assert cal_after["world_calibrated"] is False
            assert cal_after["verify_approved"] is False
        finally:
            ws_srv.stop()
            state.shutdown()
