"""Phase 2 unit & integration tests for Slice A kinematics, calibration, recording, export, and cropping."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch

from backend.config import (
    HUMAN_LEVER_ARMS_M,
    SMPLH_NEUTRAL_PATH,
    XSENS_6IMU_SEGMENT_IDS,
    discover_object_meshes,
)
from backend.kinematics.calibration import (
    GENERIC,
    GRAVITY,
    ObjectMountingProfile,
    ProfileStore,
    SessionCalibration,
    VerificationGate,
    calibrate_human_6imu,
    calibrate_object_2pose_gravity,
    calibrate_object_level_on_table,
    calibrate_world_gyro_yaw,
    calibrate_world_static_heading,
    compute_live_calibrated_6imu,
    compute_live_calibrated_tb100,
    compute_object_init_pose,
    default_calibration,
    probe_dock_position,
)
from backend.kinematics.rotations import (
    TB100_RX_NEG90,
    XSENS_ZUP_TO_SMPL,
    average_so3,
    continuous_quats,
    euler_xyz_deg_to_rotmat,
    geodesic_angle_deg,
    get_tb_world_conv_matrix,
    project_so3,
    quat_wxyz_to_rotmat,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    rot6d_to_rotmat,
    rotation_y,
    rotmat_to_euler_xyz_deg,
    rotmat_to_quat_wxyz,
    rotmat_to_quat_xyzw,
    rotmat_to_rot6d,
    rotmat_to_rotvec,
    rotvec_to_rotmat,
    slerp_rotmats,
)
from backend.kinematics.smplh_retarget import FEET, RealtimeSmplhRetargeter
from backend.kinematics.smplh_template import load_smplh_template
from backend.recording.cropper import crop_exported_take, inspect_crop_start
from backend.recording.exporter import export_take_to_imuhoi, load_playback_bundle, load_pt
from backend.recording.recorder import SessionRecorder
from backend.sensors.mock_replay import _TRACKER_MOUNT_R_SB, MockSensorPlayer


def _synthesize_mock_stream(
    action: str,
    duration_s: float,
    start_t: float = 1.0,
    xsens_hz: float = 60.0,
    tb_hz: float = 133.333,
    seed: int = 20261221,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate deterministic synchronized mock streams without real-time wall waits."""
    player = MockSensorPlayer(seed=seed)
    player.trigger_action(action)
    # Bypass initial action blend by setting switch time in the past
    player._action_switch_t = -10.0

    m02_list: List[Dict[str, Any]] = []
    m23_list: List[Dict[str, Any]] = []
    tb_list: List[Dict[str, Any]] = []

    base_wall = 1734770000.0
    base_perf = 100.0

    n_x = int(round(duration_s * xsens_hz))
    for i in range(n_x):
        sim_t = start_t + i / xsens_hz
        m02, m23 = player.synthesize_xsens_pair(
            sim_t=sim_t,
            host_ts_s=base_wall + sim_t,
            perf_ts_s=base_perf + sim_t,
            sample_counter=i + 1,
        )
        m02_list.append(m02)
        m23_list.append(m23)

    n_tb = int(round(duration_s * tb_hz))
    for i in range(n_tb):
        sim_t = start_t + i / tb_hz
        tb = player.synthesize_tb100_frame(
            sim_t=sim_t,
            host_ts_s=base_wall + sim_t,
            perf_ts_s=base_perf + sim_t,
        )
        tb_list.append(tb)

    return m02_list, m23_list, tb_list


# =============================================================================
# 1. Rotation Utilities Tests
# =============================================================================


class TestRotations:
    def test_rotation_conversions_and_roundtrips(self) -> None:
        r = euler_xyz_deg_to_rotmat([23.5, -41.2, 67.8])
        assert np.allclose(r.T @ r, np.eye(3), atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-12)

        assert np.allclose(rotmat_to_euler_xyz_deg(r), [23.5, -41.2, 67.8], atol=1e-6)
        assert np.allclose(quat_wxyz_to_rotmat(rotmat_to_quat_wxyz(r)), r, atol=1e-10)
        assert np.allclose(
            quat_xyzw_to_wxyz(quat_wxyz_to_xyzw(rotmat_to_quat_wxyz(r))),
            rotmat_to_quat_wxyz(r),
            atol=1e-12,
        )
        assert np.allclose(rotvec_to_rotmat(rotmat_to_rotvec(r)), r, atol=1e-10)
        assert np.allclose(rot6d_to_rotmat(rotmat_to_rot6d(r)), r, atol=1e-10)

        # Noisy matrix projection onto SO(3)
        noisy = r + 0.05 * np.array([[0.1, -0.2, 0.3], [-0.1, 0.2, 0.1], [0.2, 0.1, -0.1]])
        proj = project_so3(noisy)
        assert np.allclose(proj.T @ proj, np.eye(3), atol=1e-12)
        assert np.linalg.det(proj) == pytest.approx(1.0, abs=1e-12)

        # Geodesic angle and average_so3
        r_y30 = rotation_y(math.radians(30.0))
        r_y50 = rotation_y(math.radians(50.0))
        assert float(geodesic_angle_deg(r_y30, r_y50)) == pytest.approx(20.0, abs=1e-6)
        avg = average_so3(np.stack([r_y30, r_y50], axis=0))
        assert float(geodesic_angle_deg(avg, rotation_y(math.radians(40.0)))) < 1e-6

        # SLERP midpoint check
        mid = slerp_rotmats([0.0, 1.0], np.stack([r_y30, r_y50], axis=0), [0.5])[0]
        assert float(geodesic_angle_deg(mid, rotation_y(math.radians(40.0)))) < 1e-6

        # Continuous quaternions flip negative hemisphere transitions
        q_raw = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]])
        q_cont = continuous_quats(q_raw)
        assert float(np.dot(q_cont[0], q_cont[1])) > 0.99

        # TB world convention matrices
        assert np.allclose(get_tb_world_conv_matrix("Rx-90"), TB100_RX_NEG90)
        assert np.allclose(get_tb_world_conv_matrix("C"), XSENS_ZUP_TO_SMPL)
        with pytest.raises(ValueError):
            get_tb_world_conv_matrix("invalid")


# =============================================================================
# 2. SMPL-H Template & Realtime Retargeting Tests
# =============================================================================


class TestSmplhTemplateAndRetarget:
    def test_load_smplh_template_schema_and_weights(self) -> None:
        tpl = load_smplh_template(str(SMPLH_NEUTRAL_PATH))
        verts = np.asarray(tpl["vertices"], dtype=np.float32)
        faces = np.asarray(tpl["faces"], dtype=np.int32)
        joints = np.asarray(tpl["joints_rest"], dtype=np.float32)
        parents = np.asarray(tpl["parents"], dtype=np.int64)
        skin_idx = np.asarray(tpl["skin_indices"], dtype=np.uint16)
        skin_w = np.asarray(tpl["skin_weights"], dtype=np.float32)

        assert verts.shape == (6890, 3)
        assert faces.shape == (13776, 3)
        assert joints.shape == (52, 3)
        assert parents.shape == (52,)
        assert parents[0] == -1
        assert skin_idx.shape == (6890, 4)
        assert skin_w.shape == (6890, 4)
        assert np.allclose(skin_w.sum(axis=1), 1.0, atol=1e-5)
        assert tpl["palm_indices"] == [25, 40]
        assert tpl["sensor_joint_indices"] == [0, 4, 5, 15, 18, 19]
        assert len(tpl["joint_names"]) == 52

    def test_retarget_frame_and_batch_with_and_without_fingers(self) -> None:
        ret = RealtimeSmplhRetargeter(str(SMPLH_NEUTRAL_PATH))
        m02_list, _, _ = _synthesize_mock_stream("pickup_swing", duration_s=1.0, start_t=3.5)

        f0 = ret.retarget_frame(m02_list[0], floor_shift_y=0.05)
        assert f0["local_quats_xyzw"].shape == (52, 4)
        assert f0["local_rotvecs"].shape == (52, 3)
        assert f0["root_trans"].shape == (3,)
        assert f0["joints_24"].shape == (24, 3)
        assert f0["global_rotmats_24"].shape == (24, 3, 3)
        assert f0["hand_rotmats"]["left"].shape == (3, 3)
        assert f0["hand_rotmats"]["right"].shape == (3, 3)
        assert f0["hand_quats_xyzw"]["left"].shape == (4,)
        assert f0["hand_quats_xyzw"]["right"].shape == (4,)
        assert f0["has_fingers"] is False
        assert np.allclose(np.linalg.norm(f0["local_quats_xyzw"], axis=-1), 1.0, atol=1e-5)

        # Synthetic frame with 40 finger segments (IDs 24..63)
        m02_fingers = dict(m02_list[0])
        q_with_f = dict(m02_list[0]["segment_quats_wxyz"])
        for seg_id in range(24, 64):
            q_with_f[seg_id] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        m02_fingers["segment_quats_wxyz"] = q_with_f
        m02_fingers["has_fingers"] = True
        ff = ret.retarget_frame(m02_fingers)
        assert ff["has_fingers"] is True
        assert np.isfinite(ff["local_quats_xyzw"]).all()

        # Batch retargeting with foot grounding
        batch = ret.retarget_batch(m02_list[:20], ground_feet=True)
        T = 20
        assert batch["pose"].shape == (T, 72)
        assert batch["pose_hand"].shape == (T, 90)
        assert batch["trans"].shape == (T, 3)
        assert batch["position_global_full_gt_world"].shape == (T, 24, 3)
        assert batch["rotation_global"].shape == (T, 24, 3, 3)
        assert batch["rotation_local_full_gt_list"].shape == (T, 144)
        assert batch["local_quats_xyzw"].shape == (T, 52, 4)
        assert batch["host_ts_s"].shape == (T,)
        min_foot_y = float(batch["position_global_full_gt_world"][:, FEET, 1].min())
        assert min_foot_y == pytest.approx(0.0, abs=1e-4)


# =============================================================================
# 3. Calibration, ProfileStore & VerificationGate Tests
# =============================================================================


    def test_toes_follow_their_own_side(self) -> None:
        ret = RealtimeSmplhRetargeter(str(SMPLH_NEUTRAL_PATH))
        frame = _synthesize_mock_stream("tpose", duration_s=0.1)[0][0]
        rest = ret.retarget_frame(frame)["global_rotmats_24"]
        bend = rotmat_to_quat_wxyz(rotvec_to_rotmat(np.array([0.0, np.radians(25.0), 0.0])))
        for mvn_toe, smpl_toe, other_toe in ((23, 10, 11), (19, 11, 10)):
            quats = dict(frame["segment_quats_wxyz"])
            quats[mvn_toe] = bend
            moved = ret.retarget_frame(dict(frame, segment_quats_wxyz=quats))["global_rotmats_24"]
            assert geodesic_angle_deg(rest[smpl_toe], moved[smpl_toe]) > 20.0
            assert np.allclose(rest[other_toe], moved[other_toe], atol=1e-6)


class TestCalibrationAndVerify:
    def test_profile_store_crud_and_session_calibration_roundtrip(self, tmp_path: Path) -> None:
        store = ProfileStore(tmp_path / "profiles")
        # Default generic profile always present and undeletable
        initial = store.list_profiles()
        assert len(initial) == 1
        assert initial[0]["profile_id"] == GENERIC
        with pytest.raises(ValueError):
            store.delete_profile(GENERIC)

        r_so = euler_xyz_deg_to_rotmat([10.0, -20.0, 30.0])
        prof = ObjectMountingProfile(
            profile_id="racket_v1",
            name="Badminton Racket",
            R_sensor_from_obj=r_so,
            lever_arm_sensor_m=[0.01, -0.02, 0.05],
            mesh_path="demo/profiles/meshes/racket.obj",
            mesh_scale=1.0,
            default_touch_offset_obj_m=[0.0, 0.03, 0.0],
        )
        store.save_profile(prof)
        loaded = store.get_profile("racket_v1")
        assert loaded is not None
        assert loaded.name == "Badminton Racket"
        assert np.allclose(loaded.R_sensor_from_obj, r_so, atol=1e-6)
        assert np.allclose(loaded.lever_arm_sensor_m, [0.01, -0.02, 0.05], atol=1e-6)
        assert np.allclose(loaded.r_O_to_S, r_so.T @ np.array([0.01, -0.02, 0.05]), atol=1e-6)
        assert len(store.list_profiles()) == 2

        # Path traversal ID blocked
        with pytest.raises(ValueError):
            store.get_profile("../escape")

        assert store.delete_profile("racket_v1") is True
        assert store.get_profile("racket_v1") is None
        assert store.delete_profile("nonexistent_profile") is False

        # SessionCalibration serialization & alias round-trip
        cal = default_calibration()
        cal.world_yaw_rad = math.radians(37.0)
        cal.sync_dt_tb_to_xsens_s = 0.028
        cal.R_S_from_B = np.tile(r_so, (6, 1, 1))
        cal.obj_trans_init = np.array([0.1, 0.8, 0.4])
        cal.contact_init = np.array([0.0, 1.0, 0.0])
        cal.human_calibrated = True
        cal.world_calibrated = True
        cal.obj_init_confirmed = True
        cal.gyro_bias_tb = np.array([0.004, -0.002, 0.001])

        restored = SessionCalibration.from_dict(cal.to_dict())
        assert restored.world_yaw_rad == pytest.approx(math.radians(37.0))
        assert restored.sync_dt_tb_to_xsens_s == pytest.approx(0.028)
        assert np.allclose(restored.R_S_from_B, cal.R_S_from_B, atol=1e-6)
        assert np.allclose(restored.obj_trans_init, [0.1, 0.8, 0.4], atol=1e-6)
        assert np.allclose(restored.gyro_bias_tb, [0.004, -0.002, 0.001], atol=1e-8)
        assert np.allclose(restored.R_smpl_from_tb_world, rotation_y(math.radians(37.0)) @ TB100_RX_NEG90)

    def test_human_6imu_calibration_recovers_ground_truth_mounts(self) -> None:
        m02, m23, _ = _synthesize_mock_stream("tpose", duration_s=1.0, start_t=2.0)

        # Primary paired mode (auto with MXTP02)
        res_auto = calibrate_human_6imu(m23, mxtp02_frames=m02, mode="auto")
        assert res_auto["mode_used"] == "mxtp02"
        assert res_auto["human_calibrated"] is True
        assert "warnings" in res_auto and isinstance(res_auto["warnings"], list)
        assert res_auto["R_S_from_B"].shape == (6, 3, 3)
        assert np.all(res_auto["errors_deg"] < 1.0)
        for slot, seg_id in enumerate(XSENS_6IMU_SEGMENT_IDS):
            err = float(geodesic_angle_deg(res_auto["R_S_from_B"][slot], _TRACKER_MOUNT_R_SB[seg_id]))
            assert err < 0.5, f"Slot {slot} (seg {seg_id}) mount error {err:.2f} deg"

        # T-pose fallback mode (no MXTP02)
        res_tp = calibrate_human_6imu(m23, mxtp02_frames=None, mode="tpose", known_heading_rad=0.0)
        assert res_tp["mode_used"] == "tpose"
        for slot, seg_id in enumerate(XSENS_6IMU_SEGMENT_IDS):
            err = float(geodesic_angle_deg(res_tp["R_S_from_B"][slot], _TRACKER_MOUNT_R_SB[seg_id]))
            assert err < 0.5

    def test_world_gyro_yaw_and_static_heading_recover_37deg_28ms(self) -> None:
        m02, m23, tb = _synthesize_mock_stream("gyro_wave", duration_s=5.0, start_t=1.0)

        # Primary: MXTP23 hand gyro
        res = calibrate_world_gyro_yaw(m23, m02, tb, hand="auto", tb_world_conv="Rx-90")
        assert res["world_calibrated"] is True
        assert res["source"] == "mxtp23_hand"
        assert res["hand_used"] == "right"
        assert abs(res["world_yaw_deg"] - 37.0) < 1.0
        assert abs(res["sync_dt_tb_to_xsens_s"] - 0.028) < 0.0025
        assert res["gyro_corr_mean"] > 0.96
        assert res["wahba_tilt_deg"] < 1.5

        # Fallback: MXTP02 hand differentiation when MXTP23 absent
        res_fb = calibrate_world_gyro_yaw([], m02, tb, hand="right", tb_world_conv="Rx-90")
        assert res_fb["source"] == "mxtp02_hand"
        assert abs(res_fb["world_yaw_deg"] - 37.0) < 1.5
        assert abs(res_fb["sync_dt_tb_to_xsens_s"] - 0.028) < 0.004

        # Static facing fallback on tpose (pelvis faces +Z, object faces +Z)
        m02_t, _, tb_t = _synthesize_mock_stream("tpose", duration_s=0.5, start_t=1.0)
        res_st = calibrate_world_static_heading(
            m02_t[0], tb_t, np.eye(3), desired_facing="pelvis", tb_world_conv="Rx-90"
        )
        assert res_st["world_method"] == "static_facing"
        assert abs(math.degrees(res_st["world_yaw_rad"]) - 37.0) < 0.5

    def test_object_2pose_gravity_and_level_on_table(self) -> None:
        r_so_gt = euler_xyz_deg_to_rotmat([25.0, -40.0, 65.0])

        # Pose 1: object +Y points world up -> gravity (-Y) in object is [0, -1, 0]
        # TB100 measures negative specific force: acc_g_sensor = R_SO @ g_obj
        acc_pose1 = r_so_gt @ np.array([0.0, -1.0, 0.0])
        # Pose 2: object -Z points world up -> gravity in object is [0, 0, +1]
        acc_pose2 = r_so_gt @ np.array([0.0, 0.0, 1.0])

        rng = np.random.default_rng(7)
        p1_frames = [
            {"acc_g": acc_pose1 + rng.normal(0, 0.002, 3), "crc_ok": True} for _ in range(40)
        ]
        p2_frames = [
            {"acc_g": acc_pose2 + rng.normal(0, 0.002, 3), "crc_ok": True} for _ in range(40)
        ]

        res = calibrate_object_2pose_gravity(p1_frames, p2_frames, pose1_axis="+Y", pose2_axis="-Z")
        err_deg = float(geodesic_angle_deg(res["R_sensor_from_obj"], r_so_gt))
        assert err_deg < 0.5
        assert res["separation_deg"] == pytest.approx(90.0, abs=1.0)

        # Collinear axes rejected
        with pytest.raises(ValueError):
            calibrate_object_2pose_gravity(p1_frames, p1_frames, pose1_axis="+Y", pose2_axis="-Z")

        # Level-on-table removes roll/pitch tilt so R_WO[:, 1] == [0, 1, 0]
        r_tilt = euler_xyz_deg_to_rotmat([18.0, 42.0, -14.0])  # tilted sensor in SMPL world
        r_tb_s = TB100_RX_NEG90.T @ r_tilt
        q_wxyz = rotmat_to_quat_wxyz(r_tb_s)
        tb_level = [{"quat_wxyz": q_wxyz, "crc_ok": True} for _ in range(20)]
        lvl = calibrate_object_level_on_table(tb_level, world_yaw_rad=0.0, tb_world_conv="Rx-90")
        r_wo = r_tilt @ lvl["R_sensor_from_obj"]
        assert np.allclose(r_wo[:, 1], [0.0, 1.0, 0.0], atol=1e-5)

    def test_dock_probe_object_init_modes_and_mesh_floor_snap(self) -> None:
        ret = RealtimeSmplhRetargeter(str(SMPLH_NEUTRAL_PATH))
        m02, _, tb = _synthesize_mock_stream("bimanual_clamp", duration_s=0.3, start_t=1.0)
        smpl_f = ret.retarget_frame(m02[0])
        cal = default_calibration()
        cal.world_yaw_rad = math.radians(37.0)

        # 1) Dock probe + dock init
        dock = probe_dock_position(smpl_f, anchor_joint="right_palm", hand_offset_m=(0.0, -0.02, 0.0))
        cal.dock_position = dock["dock_pos"]
        init_dock = compute_object_init_pose("dock", smpl_f, tb[0], cal, {"contact_init": [0, 0, 0]})
        assert np.allclose(init_dock["obj_trans_init"], dock["dock_pos"], atol=1e-6)
        assert init_dock["obj_init_confirmed"] is True

        # 2) Palm touch
        init_pt = compute_object_init_pose(
            "palm_touch",
            smpl_f,
            tb[0],
            cal,
            {"anchor_joint": "right_palm", "obj_offset_m": [0.0, 0.05, 0.0]},
        )
        expected_pt = np.asarray(smpl_f["joints_24"][23], dtype=np.float64) - init_pt["R_WO"] @ np.array(
            [0.0, 0.05, 0.0]
        )
        assert np.allclose(init_pt["obj_trans_init"], expected_pt, atol=1e-5)

        # 3) Bimanual clamp midpoint
        init_bi = compute_object_init_pose("bimanual_clamp", smpl_f, tb[0], cal, {})
        expected_mid = 0.5 * (
            np.asarray(smpl_f["joints_24"][22], dtype=np.float64)
            + np.asarray(smpl_f["joints_24"][23], dtype=np.float64)
        )
        assert np.allclose(init_bi["obj_trans_init"], expected_mid, atol=1e-5)

        # 4) Manual + snap_plane_y with a real discovered mesh
        meshes = discover_object_meshes()
        assert len(meshes) > 0
        cal.mesh_path = str(meshes[0]["path"])
        init_snap = compute_object_init_pose(
            "manual",
            smpl_f,
            tb[0],
            cal,
            {"manual_pos": [0.3, 0.9, 0.4], "snap_plane_y": 0.0, "contact_init": [0, 0, 0]},
        )
        assert init_snap["obj_trans_init"][0] == pytest.approx(0.3, abs=1e-6)
        assert init_snap["obj_trans_init"][2] == pytest.approx(0.4, abs=1e-6)
        assert np.isfinite(init_snap["obj_trans_init"][1])

        # #13 (P1): Disallowed mesh_path rejected before trimesh.load()
        cal.mesh_path = "demo/backend/server.py"
        with pytest.raises(ValueError):
            compute_object_init_pose(
                "manual",
                smpl_f,
                tb[0],
                cal,
                {"manual_pos": [0.3, 0.9, 0.4], "snap_plane_y": 0.0},
            )

    def test_live_calibrated_readouts_and_verification_gate(self) -> None:
        ret = RealtimeSmplhRetargeter(str(SMPLH_NEUTRAL_PATH))
        cal = default_calibration()
        cal.world_yaw_rad = math.radians(37.0)
        cal.world_calibrated = True
        cal.world_method = "gyro_yaw"
        cal.gyro_corr = 0.99
        cal.wahba_tilt_deg = 0.2
        cal.human_calibrated = True
        cal.R_S_from_B = np.stack([_TRACKER_MOUNT_R_SB[sid] for sid in XSENS_6IMU_SEGMENT_IDS], axis=0)

        # 1) Lock rigid grasp on grasp_verify and verify geodesic error stays small during rotation
        m02_g, m23_g, tb_g = _synthesize_mock_stream("grasp_verify", duration_s=1.5, start_t=2.0)
        gate = VerificationGate()
        smpl_0 = ret.retarget_frame(m02_g[0])
        tb_live_0 = compute_live_calibrated_tb100(tb_g[0], cal)
        assert "static_acc_residual" in tb_live_0 and np.isfinite(tb_live_0["static_acc_residual"])
        lock_res = gate.lock_grasp_reference(smpl_0["hand_rotmats"]["right"], tb_live_0["R_WO"], hand="right")
        assert lock_res["locked"] is True
        assert gate.hand == "right"

        errs = []
        prev_st = tb_live_0
        for idx in range(0, len(m02_g), 5):
            smpl_i = ret.retarget_frame(m02_g[idx])
            # Match closest TB100 sample by host_ts_s
            t_x = m02_g[idx]["host_ts_s"]
            tb_i = min(tb_g, key=lambda f: abs(f["host_ts_s"] - t_x))
            tb_live = compute_live_calibrated_tb100(tb_i, cal, prev_state=prev_st)
            prev_st = tb_live
            imu6_live = compute_live_calibrated_6imu(m23_g[idx], cal)
            ev = gate.evaluate(smpl_i["hand_rotmats"]["right"], tb_live["R_WO"], tb_live, imu6_live, cal)
            assert ev["locked"] is True
            assert ev["grasp_err_deg"] is not None
            errs.append(ev["grasp_err_deg"])
        assert max(errs) < 2.5

        # 2) Static settled window on tpose passes all verification checks (all_pass == True)
        m02_t, m23_t, tb_t = _synthesize_mock_stream("tpose", duration_s=0.4, start_t=2.0)
        smpl_t0 = ret.retarget_frame(m02_t[0])
        tb_lt0 = compute_live_calibrated_tb100(tb_t[0], cal)
        gate.lock_grasp_reference(smpl_t0["hand_rotmats"]["right"], tb_lt0["R_WO"], hand="right")
        last_ev = None
        for idx in range(10):
            smpl_i = ret.retarget_frame(m02_t[idx])
            tb_live = compute_live_calibrated_tb100(tb_t[idx * 2], cal)
            imu6_live = compute_live_calibrated_6imu(m23_t[idx], cal)
            last_ev = gate.evaluate(smpl_i["hand_rotmats"]["right"], tb_live["R_WO"], tb_live, imu6_live, cal)
        assert last_ev is not None
        assert last_ev["gravity_err_mps2"] < 0.15
        assert last_ev["human_static_rms"] < 0.30
        assert last_ev["all_pass"] is True

        # 3) Lever-arm transport acceleration check
        cal.apply_lever_arm = True
        cal.r_O_to_S = np.array([0.0, 0.25, 0.0])
        tb_spin = dict(tb_t[0])
        tb_spin["gyro_rads"] = np.array([0.0, 0.0, 4.0])
        tb_live_la = compute_live_calibrated_tb100(tb_spin, cal)
        assert not np.allclose(tb_live_la["acc_world_obj"], tb_live_la["acc_world_sensor"], atol=0.1)


    def test_live_body_acceleration_is_moved_to_the_training_points(self) -> None:
        """Every sensor sits on a swinging segment; the model needs the acceleration of the reference point."""
        cal = default_calibration()
        cal.R_S_from_B = np.stack([_TRACKER_MOUNT_R_SB[k] for k in XSENS_6IMU_SEGMENT_IDS])
        arms = np.array(HUMAN_LEVER_ARMS_M)
        axis = np.array([0.8, 0.0, 0.6])

        def segment(t: float) -> Tuple[np.ndarray, np.ndarray]:
            """Position of the reference point and rotation of the segment (2 Hz swing while walking)."""
            pos = np.array([0.1 * np.sin(9.0 * t), 0.05 * np.cos(12.0 * t), 1.2 * t])
            return pos, rotvec_to_rotmat(axis * 0.6 * np.sin(4.0 * np.pi * t))

        def packet(t: float) -> Dict[str, Any]:
            eps = 1e-4
            states = [segment(t + k * eps) for k in (-1, 0, 1)]
            spin = rotmat_to_rotvec(states[2][1] @ states[0][1].T) / (2 * eps)
            trackers = {}
            for seg_id, arm, mount in zip(XSENS_6IMU_SEGMENT_IDS, arms, cal.R_SB):
                pos = [p + r @ arm for p, r in states]
                acc = (pos[2] - 2 * pos[1] + pos[0]) / eps ** 2
                sensor = XSENS_ZUP_TO_SMPL.T @ states[1][1] @ mount.T
                trackers[seg_id] = dict(
                    quat_wxyz=rotmat_to_quat_wxyz(sensor),
                    free_acc=XSENS_ZUP_TO_SMPL.T @ acc,
                    ang_vel=(XSENS_ZUP_TO_SMPL @ sensor).T @ spin,
                )
            return dict(trackers=trackers, time_code_ms=int(round(t * 1000)))

        err, raw_err = [], []
        for t in np.arange(0.5, 1.5, 0.02):
            out = compute_live_calibrated_6imu(packet(t), cal, prev_frame=packet(t - 0.02))
            v = [(segment(s + 1e-4)[0] - segment(s - 1e-4)[0]) / 2e-4 for s in (t - 0.02, t)]
            truth = (v[1] - v[0]) / 0.02
            err.append(np.linalg.norm(out["acc_smpl"] - truth, axis=1))
            raw_err.append(np.linalg.norm(out["acc_sensor_smpl"] - truth, axis=1))
            assert np.allclose(out["acc_norms"], np.linalg.norm(out["acc_sensor_smpl"], axis=1))
        # Shins: the plain sensor reading is off by more than 10 m/s^2. At least 97% of the error is removed.
        assert np.min(np.mean(raw_err, axis=0)[1:3]) > 10.0
        assert np.max(np.mean(err, axis=0) / np.mean(raw_err, axis=0)) < 0.03

    def test_calibration_files_without_measured_offsets_use_the_default(self) -> None:
        old = default_calibration().to_dict()
        old["human_lever_arms_m"] = np.zeros((6, 3)).tolist()
        assert np.allclose(SessionCalibration.from_dict(old).human_lever_arms_m, HUMAN_LEVER_ARMS_M)
        old["human_lever_arms_m"][1] = [0.0, 0.3, 0.0]
        assert np.allclose(SessionCalibration.from_dict(old).human_lever_arms_m[1], [0.0, 0.3, 0.0])


# =============================================================================
# 4. Recording, Export, Cropper & Playback Bundle Tests
# =============================================================================


class TestRecordingExportAndCropping:
    def test_record_export_inspect_crop_and_playback_bundle(self, tmp_path: Path) -> None:
        captures_dir = tmp_path / "captures"
        ret = RealtimeSmplhRetargeter(str(SMPLH_NEUTRAL_PATH))

        # Calibrate first using tpose + gyro_wave
        m02_tp, m23_tp, _ = _synthesize_mock_stream("tpose", duration_s=0.6, start_t=1.0)
        h_res = calibrate_human_6imu(m23_tp, mxtp02_frames=m02_tp, mode="auto")
        m02_gw, m23_gw, tb_gw = _synthesize_mock_stream("gyro_wave", duration_s=4.5, start_t=1.0)
        w_res = calibrate_world_gyro_yaw(m23_gw, m02_gw, tb_gw, hand="auto")

        # Prepare full calibrated session
        cal = default_calibration()
        cal.R_S_from_B = h_res["R_S_from_B"]
        cal.floor_shift_y = h_res["floor_shift_y"]
        cal.human_calibrated = True
        cal.world_yaw_rad = w_res["world_yaw_rad"]
        cal.sync_dt_tb_to_xsens_s = w_res["sync_dt_tb_to_xsens_s"]
        cal.world_calibrated = True
        cal.world_method = "gyro_yaw"
        cal.gyro_corr = w_res["gyro_corr"]
        cal.wahba_tilt_deg = w_res["wahba_tilt_deg"]

        # Synthesize 5.5s pickup_swing (0..1s strictly static, 3.2..5.5s dynamic swing)
        m02_sw, m23_sw, tb_sw = _synthesize_mock_stream("pickup_swing", duration_s=5.5, start_t=0.0)
        smpl_0 = ret.retarget_frame(m02_sw[0], floor_shift_y=cal.floor_shift_y)
        init_res = compute_object_init_pose(
            "manual",
            smpl_0,
            tb_sw[0],
            cal,
            {"manual_pos": [0.25, 0.85, 0.35], "contact_init": [0.0, 0.0, 0.0]},
        )
        cal.obj_trans_init = init_res["obj_trans_init"]
        cal.contact_init = init_res["contact_init"]
        cal.obj_init_confirmed = True

        # 1) Record raw take
        recorder = SessionRecorder(captures_dir)
        st_start = recorder.start_take(
            seq_name="swing_test",
            calibration=cal.to_dict(),
            profile={"profile_id": GENERIC},
            meta={"seq_name": "swing_test"},
            take_id="take_swing_001",
        )
        assert st_start["active"] is True
        for f in m02_sw:
            assert recorder.on_mxtp02(f) is True
        for f in m23_sw:
            assert recorder.on_mxtp23(f) is True
        for f in tb_sw:
            assert recorder.on_tb100(f) is True

        stop_res = recorder.stop_take()
        assert stop_res["active"] is False
        assert stop_res["mxtp02_frames"] == len(m02_sw)
        assert stop_res["mxtp23_frames"] == len(m23_sw)
        assert stop_res["tb100_frames"] == len(tb_sw)
        take_dir = Path(stop_res["take_dir"])
        assert (take_dir / "raw" / "mxtp02_pose.npz").is_file()
        assert (take_dir / "raw" / "mxtp23_trackers.npz").is_file()
        assert (take_dir / "raw" / "tb100_imu.npz").is_file()
        assert (take_dir / "calibration.json").is_file()
        assert (take_dir / "session_meta.json").is_file()

        # 2) Export to IMUHOI++ .pt (real 6-IMU, 7.5Hz filter)
        exp = export_take_to_imuhoi(
            take_dir=str(take_dir),
            model_path=str(SMPLH_NEUTRAL_PATH),
            human_imu_source="real",
            acc_filter_mode="imuhoi_7_5hz",
            apply_lever_arm=False,
            seq_name="swing_test",
        )
        pt_path = Path(exp["pt_path"])
        assert pt_path.is_file()
        assert exp["inference_ready"] is True
        T = int(exp["num_frames"])
        assert 150 <= T <= 170

        seq = load_pt(pt_path)
        assert seq["human_imu"].shape == (T, 6, 9)
        assert seq["human_imu_real"].shape == (T, 6, 9)
        assert seq["human_imu_synth"].shape == (T, 6, 9)
        assert seq["obj_imu"].shape == (T, 9)
        assert seq["pose"].shape == (T, 72)
        assert seq["pose_hand"].shape == (T, 90)
        assert seq["trans"].shape == (T, 3)
        assert seq["position_global_full_gt_world"].shape == (T, 24, 3)
        assert seq["rotation_global"].shape == (T, 24, 3, 3)
        assert seq["rotation_local_full_gt_list"].shape == (T, 144)
        assert seq["local_quats_xyzw"].shape == (T, 52, 4)
        assert seq["obj_rot"].shape == (T, 3, 3)
        assert seq["obj_rot_6d"].shape == (T, 6)
        assert seq["obj_trans"].shape == (T, 3)
        assert seq["v_init"].shape == (6, 3)
        assert seq["p_init"].shape == (10, 6)
        assert seq["trans_init"].shape == (3,)
        assert seq["obj_trans_init"].shape == (3,)
        assert seq["obj_vel_init"].shape == (3,)
        assert seq["hand_vel_glb_init"].shape == (2, 3)
        assert seq["contact_init"].shape == (3,)
        assert seq["has_object"] is True
        assert seq["body_model_type"] == "smplh"
        # #31 (P2): Canonical documented metadata & non-temporal 1D betas [16]
        assert seq["dataset"] == "imuhoi_demo_capture"
        assert seq["frame_rate"] == pytest.approx(30.0)
        assert seq["fps"] == pytest.approx(30.0)
        assert seq["betas"].shape == (16,)
        assert torch.isfinite(seq["human_imu"]).all()
        assert torch.isfinite(seq["obj_imu"]).all()
        assert float(seq["position_global_full_gt_world"][:, FEET, 1].min()) == pytest.approx(0.0, abs=1e-4)

        # The recorded body accelerations are moved to the training points: they match the synthetic ones,
        # which come from the body motion itself. Without this step they do not.
        exp_plain = export_take_to_imuhoi(
            take_dir=str(take_dir), model_path=str(SMPLH_NEUTRAL_PATH), seq_name="plain", human_lever_arm=False
        )
        plain = load_pt(Path(exp_plain["pt_path"]))
        assert seq["human_lever_arm"] is True and plain["human_lever_arm"] is False
        assert torch.equal(seq["human_imu"][..., 3:], plain["human_imu"][..., 3:])
        moving = slice(100, T - 5)
        rms = lambda s: (s["human_imu_real"] - s["human_imu_synth"])[moving, :, :3].pow(2).sum(-1).mean(0).sqrt()
        assert rms(seq)[5] < 0.5 * rms(plain)[5]

        # Also test synth + standard_12hz alias export
        exp_synth = export_take_to_imuhoi(
            take_dir=str(take_dir),
            model_path=str(SMPLH_NEUTRAL_PATH),
            human_imu_source="synth",
            acc_filter_mode="standard_12hz",
            apply_lever_arm=True,
            seq_name="swing_synth",
        )
        seq_synth = load_pt(Path(exp_synth["pt_path"]))
        assert seq_synth["human_imu_source"] == "synth"
        assert seq_synth["acc_filter_mode"] == "butter_12hz"
        assert torch.allclose(seq_synth["human_imu"], seq_synth["human_imu_synth"])

        # 3) Inspect crop start: stationary early frame (t~0.17s -> frame 5) vs moving mid-swing (t~4.3s -> frame 130)
        chk_static = inspect_crop_start(str(pt_path), start_frame=5)
        assert chk_static["is_stationary"] is True
        assert chk_static["hand_speed_mps"] < 0.15

        chk_moving = inspect_crop_start(str(pt_path), start_frame=130)
        assert chk_moving["is_stationary"] is False
        assert chk_moving["warning"] is not None
        assert chk_moving["hand_speed_mps"] > 0.15

        # 4) Crop exported take (inclusive [5, 105] -> 101 frames) without mutating parent!
        parent_sha_before = hashlib.sha256(pt_path.read_bytes()).hexdigest()
        crop_res = crop_exported_take(
            take_dir=str(take_dir),
            source_pt_path=pt_path.name,
            start_frame=5,
            end_frame=105,
            reanchor_mode="auto",
        )
        parent_sha_after = hashlib.sha256(pt_path.read_bytes()).hexdigest()
        assert parent_sha_before == parent_sha_after, "Parent .pt must NEVER be mutated by cropping"

        crop_path = Path(crop_res["pt_path"])
        assert crop_path.is_file()
        assert "_crop_5_105" in crop_path.stem
        assert crop_res["num_frames"] == 101
        crop_seq = load_pt(crop_path)
        assert crop_seq["num_frames"] == 101
        assert crop_seq["human_imu"].shape == (101, 6, 9)
        assert crop_seq["obj_imu"].shape == (101, 9)
        assert crop_seq["pose"].shape == (101, 72)
        assert crop_seq["obj_trans_source"] == "assumed_stationary"
        assert crop_seq["inference_ready"] is True
        assert float(crop_seq["position_global_full_gt_world"][:, FEET, 1].min()) == pytest.approx(0.0, abs=1e-4)

        # Manual reanchor crop on moving frame
        crop_man = crop_exported_take(
            take_dir=str(take_dir),
            source_pt_path=pt_path.name,
            start_frame=120,
            end_frame=150,
            reanchor_mode="manual",
            obj_trans_init_override=[0.1, 1.1, 0.2],
            contact_init_override=[0.0, 1.0, 1.0],
        )
        man_seq = load_pt(Path(crop_man["pt_path"]))
        assert man_seq["num_frames"] == 31
        assert man_seq["obj_trans_source"] == "manual"
        assert man_seq["betas"].shape == (16,)
        assert torch.allclose(man_seq["contact_init"], torch.tensor([0.0, 1.0, 1.0]))

        # #10 (P1): Nonzero crop on moving/displaced start without override/parent-infer stays inference_ready=False
        crop_unverified = crop_exported_take(
            take_dir=str(take_dir),
            source_pt_path=pt_path.name,
            start_frame=125,
            end_frame=155,
            reanchor_mode="auto",
        )
        assert crop_unverified["inference_ready"] is False
        assert len(crop_unverified["warnings"]) > 0

        # 5) Playback bundle verification
        bundle = load_playback_bundle(str(take_dir), pt_file=pt_path.name)
        assert bundle["num_frames"] == T
        assert bundle["fps"] == pytest.approx(30.0)
        assert bundle["local_quats_xyzw"].shape == (T, 52, 4)
        assert bundle["root_trans"].shape == (T, 3)
        assert bundle["joints_24"].shape == (T, 24, 3)
        assert bundle["obj_rot_xyzw"].shape == (T, 4)
        assert bundle["obj_trans"].shape == (T, 3)
        assert bundle["pred_human"] is None
        assert bundle["pred_obj_trans"] is None
        assert len(bundle["waveforms"]["hand_speed"]) == T
        assert len(bundle["waveforms"]["obj_acc"]) == T
        assert len(bundle["waveforms"]["imu6_norm"]) == T
        assert isinstance(bundle["waveforms"]["drop_frames"], list)

        # 6) Real IMUDataset loader compatibility (canonical skeleton, full + 60-frame windowed) on full & cropped .pt!
        from dataset.dataset_IMUHOI import IMUDataset

        for label, target_pt, expected_t in (("full", pt_path, T), ("cropped", crop_path, 101)):
            ds_full = IMUDataset(
                data_dir=str(target_pt.parent),
                sequence_paths=[str(target_pt)],
                full_sequence=True,
                require_canonical_skeleton=True,
            )
            assert len(ds_full) == 1, f"IMUDataset full_sequence failed to load {label} .pt"
            sample = ds_full[0]
            assert sample["human_imu"].shape == (expected_t, 6, 9)
            assert sample["obj_imu"].shape == (expected_t, 9)
            assert sample["trans"].shape == (expected_t, 3)
            assert sample["ori_root_reduced"].shape == (expected_t, 10, 3, 3)
            assert sample["obj_trans"].shape == (expected_t, 3)
            assert sample["obj_rot"].shape == (expected_t, 6)
            assert sample["position_global"].shape == (expected_t, 24, 3)
            assert sample["rotation_global"].shape == (expected_t, 24, 3, 3)
            assert sample["pose"].shape == (expected_t, 72)
            assert sample["has_object"] is True
            assert sample["body_model_type"] == "smplh"
            assert torch.isfinite(sample["human_imu"]).all()
            assert torch.isfinite(sample["obj_imu"]).all()

            ds_win = IMUDataset(
                data_dir=str(target_pt.parent),
                sequence_paths=[str(target_pt)],
                window_size=60,
                full_sequence=False,
                random_window=False,
                require_canonical_skeleton=True,
            )
            assert len(ds_win) == 1, f"IMUDataset windowed failed to load {label} .pt"
            w_sample = ds_win[0]
            assert w_sample["human_imu"].shape == (60, 6, 9)
            assert w_sample["obj_imu"].shape == (60, 9)

        # 7) Confirm session_meta.json tracks exports and drop counters are exact
        meta = json.loads((take_dir / "session_meta.json").read_text(encoding="utf-8"))
        assert len(meta["exports"]) >= 4
        assert stop_res["drop_counts"].get("mxtp02_missing", 0) == 0
        assert stop_res["drop_counts"].get("mxtp23_missing", 0) == 0
        assert stop_res["drop_counts"].get("tb100_missing", 0) == 0

        # 8) Verify SessionRecorder accurately detects genuine 2-packet TB100 drops
        rec_drop = SessionRecorder(captures_dir)
        rec_drop.start_take(seq_name="drop_check", take_id="take_drop_001")
        for idx, f in enumerate(tb_sw[:40]):
            if idx in (20, 21):
                continue  # omit 2 consecutive TB100 frames
            rec_drop.on_tb100(f)
        drop_stop = rec_drop.stop_take()
        assert drop_stop["drop_counts"].get("tb100_missing", 0) == 2

    def test_adversarial_review_regressions_recorder_epochs_and_synth_interval(
        self, tmp_path: Path
    ) -> None:
        captures_dir = tmp_path / "captures"
        m02_sw, m23_sw, tb_sw = _synthesize_mock_stream("tpose", duration_s=1.2, start_t=0.0)

        # #2 (P1): Retryable stop_take() on disk collision preserves buffers via pending_save
        # #3 (P1): Out-of-order / duplicate sample_counter frames rejected into late_dropped
        rec = SessionRecorder(captures_dir)
        rec.start_take(seq_name="retry_test", take_id="take_retry_001")
        for f in m02_sw[:10]:
            assert rec.on_mxtp02(f) is True
        # Feed duplicate and stale out-of-order counter
        assert rec.on_mxtp02(m02_sw[9]) is False
        assert rec.on_mxtp02(m02_sw[5]) is False
        st_mid = rec.get_status()
        assert st_mid["mxtp02_frames"] == 10
        assert st_mid["late_dropped"] == 2

        # Force disk save failure by creating target directory ahead of stop_take
        blocker_dir = captures_dir / "take_retry_001"
        blocker_dir.mkdir(parents=True)
        with pytest.raises(FileExistsError):
            rec.stop_take()
        assert rec.pending_save is True
        assert rec.get_status()["pending_save"] is True
        # Remove collision and retry stop_take — buffered frames must still save cleanly!
        blocker_dir.rmdir()
        retry_res = rec.stop_take()
        assert rec.pending_save is False
        assert retry_res["mxtp02_frames"] == 10
        assert (Path(retry_res["take_dir"]) / "raw" / "mxtp02_pose.npz").is_file()

        # #5 (P1): TB100 hardware reset_epoch split -> exporter uses longest continuous epoch with warning
        # #12 (P1): human_imu_source="synth" succeeds with zero MXTP23 frames & emits imu6_valid_mask
        rec_ep = SessionRecorder(captures_dir)
        cal = default_calibration()
        cal.world_yaw_rad = math.radians(37.0)
        cal.world_calibrated = True
        cal.obj_trans_init = np.array([0.0, 0.8, 0.4])
        cal.obj_init_confirmed = True
        rec_ep.start_take(
            seq_name="epoch_synth",
            calibration=cal.to_dict(),
            take_id="take_epoch_synth",
        )
        for f in m02_sw:
            rec_ep.on_mxtp02(f)
        # Deliberately feed NO mxtp23 frames (#12) and inject a TB100 reset_epoch transition at frame 20 (#5)
        for idx, f in enumerate(tb_sw):
            f_copy = dict(f)
            if idx < 20:
                f_copy["reset_epoch"] = 0
            else:
                f_copy["reset_epoch"] = 1
                # Restart hardware counter near 50_000 us after power-cycle
                f_copy["device_ts_unwrapped_us"] = 50_000 + (idx - 20) * 7_500
                f_copy["device_ts_us"] = f_copy["device_ts_unwrapped_us"]
            rec_ep.on_tb100(f_copy)
        ep_stop = rec_ep.stop_take()
        assert ep_stop["drop_counts"].get("tb100_reset", 0) == 1

        exp = export_take_to_imuhoi(
            take_dir=ep_stop["take_dir"],
            model_path=str(SMPLH_NEUTRAL_PATH),
            human_imu_source="synth",
            acc_filter_mode="imuhoi_7_5hz",
            seq_name="epoch_synth",
        )
        assert any("reset" in w.lower() or "epoch" in w.lower() for w in exp["warnings"])
        seq_ep = load_pt(Path(exp["pt_path"]))
        assert seq_ep["human_imu_source"] == "synth"
        assert "imu6_valid_mask" in seq_ep
        assert seq_ep["imu6_valid_mask"].shape == (seq_ep["num_frames"], 6)
        assert not bool(seq_ep["imu6_valid_mask"].any())
