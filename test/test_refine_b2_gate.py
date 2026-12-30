"""Unit and integration tests for Route B2-Gate human refinement."""
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from easydict import EasyDict
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix
from torch import nn

import model.rnn.human_pose as hp
from configs import FRAME_RATE, _REDUCED_POSE_NAMES
from model.rnn.imuhoi_model import (
    IMUHOIModel,
    _align_config_refine_coord_frame,
    _infer_ot_refine_coord_frame,
)
from model.rnn.object_trans import (
    DEFAULT_B2_LEAKY_TAU_SEC,
    build_leaky_toeplitz,
)
from model.rnn.object_trans_v2 import V2ObjectTransModule
from model.rnn.online import detached_copy
from train.rnn.loss.object_trans_loss import ObjectTransLoss
from utils.utils import load_config


REPO_ROOT = Path(__file__).resolve().parents[1]


def _yaw_matrix(angle_rad: float, dtype=torch.float32) -> torch.Tensor:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=dtype)


def _make_cfg(frame: str = "b2_gate", **overrides):
    data = dict(
        imu_dim=9,
        obj_imu_dim=9,
        num_human_imus=6,
        hidden_dim_multiplier=1,
        object_trans_hidden_dim=16,
        object_trans_num_layers=1,
        object_trans_state_feedback=False,
        object_trans_lb_stats=False,
        refine_coord_frame=frame,
        refine_leaky_tau_sec=DEFAULT_B2_LEAKY_TAU_SEC,
    )
    data.update(overrides)
    return SimpleNamespace(**data)


def _randomize_b2_heads(module: V2ObjectTransModule, seed: int = 123, scale: float = 0.15) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for head in (module.refine_pos_head, module.refine_vel_head):
            for param in head.parameters():
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * scale)


def _synthetic_refinement_inputs(bsz: int = 3, seq_len: int = 16, seed: int = 7):
    torch.manual_seed(seed)
    pose_dim = len(_REDUCED_POSE_NAMES) * 6
    base_pose = torch.randn(bsz, seq_len, pose_dim)
    base_root = torch.randn(bsz, seq_len, 3) * 2.0
    fused_pos = base_root + torch.randn(bsz, seq_len, 3) * 0.4
    obj_vel = torch.randn(bsz, seq_len, 3)
    weights = torch.softmax(torch.randn(bsz, seq_len, 4), dim=-1)
    contact = torch.sigmoid(torch.randn(bsz, seq_len, 3))
    lhand = base_root + torch.randn(bsz, seq_len, 3) * 0.3
    rhand = base_root + torch.randn(bsz, seq_len, 3) * 0.3
    has_obj = torch.ones(bsz)
    if bsz >= 2:
        has_obj[-1] = 0.0

    human_imu = torch.randn(bsz, seq_len, 6, 9)
    root_rot = rotation_6d_to_matrix(torch.randn(bsz, seq_len, 6).reshape(-1, 6)).reshape(bsz, seq_len, 3, 3)
    human_imu[:, :, 0, 3:9] = matrix_to_rotation_6d(root_rot.reshape(-1, 3, 3)).reshape(bsz, seq_len, 6)

    obj_imu = torch.randn(bsz, seq_len, 9)
    obj_rot = rotation_6d_to_matrix(torch.randn(bsz, seq_len, 6).reshape(-1, 6)).reshape(bsz, seq_len, 3, 3)
    obj_imu[:, :, 3:9] = matrix_to_rotation_6d(obj_rot.reshape(-1, 3, 3)).reshape(bsz, seq_len, 6)

    return dict(
        base_pose=base_pose,
        base_root=base_root,
        fused_pos=fused_pos,
        obj_vel=obj_vel,
        weights=weights,
        contact=contact,
        lhand=lhand,
        rhand=rhand,
        has_obj=has_obj,
        human_imu=human_imu,
        obj_imu=obj_imu,
        root_rot=root_rot,
        obj_rot=obj_rot,
    )


def test_default_yaml_selects_b2_gate_refine():
    cfg = load_config(str(REPO_ROOT / "configs" / "IMUHOI_train_rnn.yaml"))
    assert cfg.enable_ot_refine is True
    assert cfg.refine_coord_frame == "b2_gate"
    assert float(cfg.refine_leaky_tau_sec) == pytest.approx(5.0)

    mod = V2ObjectTransModule(cfg)
    assert mod.refine_coord_frame == "b2_gate"
    assert int(mod._refine_coord_frame_code.item()) == 3
    assert hasattr(mod, "refine_pos_head")
    assert hasattr(mod, "refine_vel_head")
    assert not hasattr(mod, "refine_head")
    expected_gamma = math.exp(-1.0 / (FRAME_RATE * 5.0))
    assert mod.refine_leaky_gamma == pytest.approx(expected_gamma, rel=1e-6)
    assert float(mod._refine_leaky_gamma.item()) == pytest.approx(expected_gamma, rel=1e-6)
    assert mod.refine_pos_head.linear1.in_features == len(_REDUCED_POSE_NAMES) * 6 + 34
    assert mod.refine_pos_head.linear2.out_features == len(_REDUCED_POSE_NAMES) * 6 + 1
    assert mod.refine_vel_head.linear1.in_features == len(_REDUCED_POSE_NAMES) * 6 + 57 + 6 * 3
    assert mod.refine_vel_head.linear2.out_features == 2


def test_b2_gate_init_identity_contact_gate_and_object_mask():
    mod = V2ObjectTransModule(_make_cfg("b2_gate")).eval()
    inp = _synthetic_refinement_inputs(bsz=3, seq_len=14, seed=11)

    with torch.no_grad():
        init_out = mod._compute_human_refinement(
            inp["base_pose"], inp["base_root"], inp["fused_pos"], inp["obj_vel"],
            inp["weights"], inp["contact"], inp["lhand"], inp["rhand"],
            inp["has_obj"], enable_refine=True, human_imu=inp["human_imu"], obj_imu=inp["obj_imu"],
        )
    assert torch.all(init_out["pose_delta"] == 0)
    assert torch.all(init_out["root_trans_delta"] == 0)
    assert torch.all(init_out["refine_vel_corr_local_xz"] == 0)
    assert torch.all(init_out["refine_step_corr_world_xz"] == 0)

    _randomize_b2_heads(mod, seed=29)
    # Force gate == 0 on frames [8, 14) for all samples
    contact = inp["contact"].clone()
    weights = inp["weights"].clone()
    contact[:, 8:, :2] = 0.0
    weights[:, 8:, :2] = 0.0
    weights[:, 8:, 2] = 1.0
    weights[:, 8:, 3] = 0.0

    with torch.no_grad():
        out = mod._compute_human_refinement(
            inp["base_pose"], inp["base_root"], inp["fused_pos"], inp["obj_vel"],
            weights, contact, inp["lhand"], inp["rhand"],
            inp["has_obj"], enable_refine=True, human_imu=inp["human_imu"], obj_imu=inp["obj_imu"],
        )

    # Active object rows produce non-trivial deltas
    assert out["pose_delta"][0].abs().max().item() > 1e-3
    assert out["root_trans_delta"][0].abs().max().item() > 1e-4

    # Non-object row (index 2) is identically zero everywhere
    for key in (
        "pose_delta",
        "root_trans_delta",
        "refine_vel_corr_local_xz",
        "refine_step_corr_world_xz",
        "refine_y_delta",
    ):
        assert torch.all(out[key][2] == 0), key

    # Zero-gate frames have strictly zero velocity/step correction and pure exponential decay
    assert torch.all(out["refine_vel_corr_local_xz"][:, 8:] == 0)
    assert torch.all(out["refine_step_corr_world_xz"][:, 8:] == 0)
    gamma = mod.refine_leaky_gamma
    xz_delta = out["root_trans_delta"][:, :, [0, 2]]
    for t in range(8, 14):
        torch.testing.assert_close(xz_delta[:, t], gamma * xz_delta[:, t - 1], atol=1e-6, rtol=1e-6)


def test_b2_gate_toeplitz_matches_sequential_leaky_recursion():
    torch.manual_seed(5)
    seq_len = 25
    gamma = math.exp(-1.0 / (30.0 * 3.0))
    steps = torch.randn(4, seq_len, 2)
    mat = build_leaky_toeplitz(seq_len, gamma, steps.device)
    fast = torch.einsum("kj,bjd->bkd", mat, steps)

    seq_out = torch.zeros_like(steps)
    state = torch.zeros(4, 2)
    for t in range(1, seq_len):
        state = gamma * state + steps[:, t]
        seq_out[:, t] = state
    torch.testing.assert_close(fast, seq_out, atol=1e-6, rtol=1e-6)


def test_b2_gate_exact_se2_equivariance_and_y_sensitivity():
    mod = V2ObjectTransModule(_make_cfg("b2_gate")).eval()
    _randomize_b2_heads(mod, seed=77)
    inp = _synthetic_refinement_inputs(bsz=3, seq_len=14, seed=19)

    with torch.no_grad():
        out_orig = mod._compute_human_refinement(
            inp["base_pose"], inp["base_root"], inp["fused_pos"], inp["obj_vel"],
            inp["weights"], inp["contact"], inp["lhand"], inp["rhand"],
            inp["has_obj"], enable_refine=True, human_imu=inp["human_imu"], obj_imu=inp["obj_imu"],
        )

    q_yaw = _yaw_matrix(2.216568)
    t_xz = torch.tensor([42.5, 0.0, -73.8]).view(1, 1, 3)

    def rot_vec(v):
        return torch.einsum("ij,btj->bti", q_yaw, v)

    human_imu_2 = inp["human_imu"].clone()
    root_rot_2 = torch.einsum("ij,btjk->btik", q_yaw, inp["root_rot"])
    human_imu_2[:, :, 0, 3:9] = matrix_to_rotation_6d(root_rot_2.reshape(-1, 3, 3)).reshape(3, 14, 6)

    obj_imu_2 = inp["obj_imu"].clone()
    obj_imu_2[:, :, :3] = rot_vec(inp["obj_imu"][:, :, :3])
    obj_rot_2 = torch.einsum("ij,btjk->btik", q_yaw, inp["obj_rot"])
    obj_imu_2[:, :, 3:9] = matrix_to_rotation_6d(obj_rot_2.reshape(-1, 3, 3)).reshape(3, 14, 6)

    with torch.no_grad():
        out_se2 = mod._compute_human_refinement(
            inp["base_pose"],
            rot_vec(inp["base_root"]) + t_xz,
            rot_vec(inp["fused_pos"]) + t_xz,
            rot_vec(inp["obj_vel"]),
            inp["weights"],
            inp["contact"],
            rot_vec(inp["lhand"]) + t_xz,
            rot_vec(inp["rhand"]) + t_xz,
            inp["has_obj"],
            enable_refine=True,
            human_imu=human_imu_2,
            obj_imu=obj_imu_2,
        )

    torch.testing.assert_close(out_se2["pose_delta"], out_orig["pose_delta"], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out_se2["refined_pose"], out_orig["refined_pose"], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out_se2["refine_y_delta"], out_orig["refine_y_delta"], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        out_se2["refine_vel_corr_local_xz"], out_orig["refine_vel_corr_local_xz"], atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        out_se2["root_trans_delta"], rot_vec(out_orig["root_trans_delta"]), atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        out_se2["refined_root_trans"], rot_vec(out_orig["refined_root_trans"]) + t_xz, atol=1e-5, rtol=1e-4
    )

    # Vertical shift (+0.5m in Y) must still affect output (ground height preserved)
    t_y = torch.tensor([0.0, 0.5, 0.0]).view(1, 1, 3)
    with torch.no_grad():
        out_y = mod._compute_human_refinement(
            inp["base_pose"], inp["base_root"] + t_y, inp["fused_pos"] + t_y, inp["obj_vel"],
            inp["weights"], inp["contact"], inp["lhand"] + t_y, inp["rhand"] + t_y,
            inp["has_obj"], enable_refine=True, human_imu=inp["human_imu"], obj_imu=inp["obj_imu"],
        )
    assert not torch.allclose(out_y["root_trans_delta"], out_orig["root_trans_delta"], atol=1e-4)


def test_b2_gate_checkpoint_roundtrip_strict_guard_and_auto_alignment(tmp_path):
    custom_tau = 2.0
    src = V2ObjectTransModule(_make_cfg("b2_gate", refine_leaky_tau_sec=custom_tau))
    _randomize_b2_heads(src, seed=31)
    sd = src.state_dict()
    assert int(sd["_refine_coord_frame_code"].item()) == 3
    expected_gamma = math.exp(-1.0 / (FRAME_RATE * custom_tau))
    assert float(sd["_refine_leaky_gamma"].item()) == pytest.approx(expected_gamma, rel=1e-6)

    # Loading a tau=2.0 checkpoint into a default tau=5.0 module refreshes gamma & Toeplitz cache
    dst = V2ObjectTransModule(_make_cfg("b2_gate", refine_leaky_tau_sec=5.0))
    _ = dst._get_b2_leaky_toeplitz(12, torch.device("cpu"))
    assert len(dst._b2_toeplitz_cache) == 1
    dst.load_state_dict(sd, strict=True)
    assert len(dst._b2_toeplitz_cache) == 0
    assert dst.refine_leaky_gamma == pytest.approx(expected_gamma, rel=1e-6)

    # Cross-frame strict guard rejects mismatched checkpoints
    se2_mod = V2ObjectTransModule(_make_cfg("se2"))
    world_mod = V2ObjectTransModule(_make_cfg("world"))
    with pytest.raises(RuntimeError, match="refine_coord_frame"):
        se2_mod.load_state_dict(sd, strict=False)
    with pytest.raises(RuntimeError, match="refine_coord_frame"):
        world_mod.load_state_dict(sd, strict=False)
    with pytest.raises(RuntimeError, match="refine_coord_frame"):
        dst.load_state_dict(world_mod.state_dict(), strict=False)

    # _infer_ot_refine_coord_frame handles all 4 modes + bufferless b2_gate fallback
    b2_ckpt = tmp_path / "b2.pt"
    torch.save({"module_state_dict": sd}, b2_ckpt)
    assert _infer_ot_refine_coord_frame(str(b2_ckpt)) == "b2_gate"

    sd_no_marker = {k: v for k, v in sd.items() if k != "_refine_coord_frame_code"}
    b2_fallback_ckpt = tmp_path / "b2_fallback.pt"
    torch.save({"module_state_dict": sd_no_marker}, b2_fallback_ckpt)
    assert _infer_ot_refine_coord_frame(str(b2_fallback_ckpt)) == "b2_gate"

    world_ckpt = tmp_path / "world.pt"
    torch.save({"module_state_dict": world_mod.state_dict()}, world_ckpt)
    se2_ckpt = tmp_path / "se2.pt"
    torch.save({"module_state_dict": se2_mod.state_dict()}, se2_ckpt)

    # _align_config_refine_coord_frame clones without mutating caller for EasyDict, dict, SimpleNamespace
    for cfg in (
        EasyDict({"refine_coord_frame": "b2_gate", "imu_dim": 9}),
        {"refine_coord_frame": "b2_gate", "imu_dim": 9},
        SimpleNamespace(refine_coord_frame="b2_gate", imu_dim=9),
    ):
        aligned_world = _align_config_refine_coord_frame(cfg, str(world_ckpt))
        aligned_se2 = _align_config_refine_coord_frame(cfg, str(se2_ckpt))
        if isinstance(cfg, dict):
            assert cfg["refine_coord_frame"] == "b2_gate"
            assert aligned_world["refine_coord_frame"] == "world"
            assert aligned_se2["refine_coord_frame"] == "se2"
            if isinstance(cfg, EasyDict):
                assert aligned_world.refine_coord_frame == "world"
                assert aligned_se2.refine_coord_frame == "se2"
        else:
            assert cfg.refine_coord_frame == "b2_gate"
            assert aligned_world.refine_coord_frame == "world"
            assert aligned_se2.refine_coord_frame == "se2"


def test_b2_gate_online_leaky_continuity_in_object_trans_module():
    mod = V2ObjectTransModule(_make_cfg("b2_gate", refine_leaky_tau_sec=3.0)).eval()
    _randomize_b2_heads(mod, seed=41)
    inp = _synthetic_refinement_inputs(bsz=2, seq_len=15, seed=23)
    hands = torch.stack((inp["lhand"], inp["rhand"]), dim=2)
    obj_init = inp["fused_pos"][:, 0]

    with torch.no_grad():
        out = mod.inference(
            hands,
            inp["contact"],
            obj_init,
            inference_mode="online",
            online_window=6,
            obj_imu=inp["obj_imu"],
            human_imu=inp["human_imu"],
            obj_vel_input=inp["obj_vel"],
            has_object_mask=inp["has_obj"],
            human_pose_input=inp["base_pose"],
            root_trans_input=inp["base_root"],
            enable_refine=True,
        )

    gamma = mod.refine_leaky_gamma
    xz_delta = out["root_trans_delta"][:, :, [0, 2]]
    steps = out["refine_step_corr_world_xz"]
    torch.testing.assert_close(xz_delta[:, 0], torch.zeros_like(xz_delta[:, 0]), atol=1e-6, rtol=1e-6)
    for t in range(1, 15):
        expected = gamma * xz_delta[:, t - 1] + steps[:, t]
        torch.testing.assert_close(xz_delta[:, t], expected, atol=1e-5, rtol=1e-5)
    # Non-object row remains strictly zero
    assert torch.all(out["root_trans_delta"][1] == 0)


def _build_lightweight_pipeline(monkeypatch, device: torch.device, cuda_graph: bool = False):
    body = nn.Module()
    body.register_buffer("rest", torch.randn(1, 24, 3))
    monkeypatch.setattr(hp, "load_body_models_from_cfg", lambda *a, **kw: ({"smplh": body}, "smplh"))
    monkeypatch.setattr(hp, "forward_body_model_joints", lambda skeleton, **kw: skeleton.rest)
    cfg = SimpleNamespace(
        human_pose_hidden=16,
        human_pose_layers=1,
        velocity_hidden_dim=32,
        object_trans_hidden_dim=16,
        object_trans_num_layers=1,
        object_trans_state_feedback=False,
        object_trans_lb_stats=False,
        velocity_contact_arch="v5",
        object_trans_arch="v2",
        enable_ot_refine=True,
        refine_coord_frame="b2_gate",
        refine_leaky_tau_sec=3.0,
        online_cuda_graph=cuda_graph,
        human_pose_smoothing_half_width=1,
    )
    model = IMUHOIModel(cfg, device).to(device).eval()
    _randomize_b2_heads(model.object_trans_module, seed=53, scale=0.1)
    return model


def _build_pipeline_inputs(batch_size: int, seq_len: int, device: torch.device, seed: int = 17):
    torch.manual_seed(seed)
    data = {
        "human_imu": torch.randn(batch_size, seq_len, 6, 9, device=device),
        "obj_imu": torch.randn(batch_size, seq_len, 9, device=device),
        "v_init": torch.randn(batch_size, 6, 3, device=device),
        "p_init": torch.randn(batch_size, 10, 6, device=device),
        "trans_init": torch.randn(batch_size, 3, device=device),
        "obj_trans_init": torch.randn(batch_size, 3, device=device),
        "obj_vel_init": torch.randn(batch_size, 3, device=device),
        "hand_vel_glb_init": torch.randn(batch_size, 2, 3, device=device),
        "contact_init": torch.randn(batch_size, 3, device=device),
        "has_object": torch.ones(batch_size, device=device, dtype=torch.bool),
    }
    return data


def test_b2_gate_pipeline_online_continuity_chunk_and_compute_fk_parity(monkeypatch):
    device = torch.device("cpu")
    model = _build_lightweight_pipeline(monkeypatch, device=device, cuda_graph=False)
    data = _build_pipeline_inputs(batch_size=2, seq_len=20, device=device, seed=37)
    data["has_object"][1] = False

    with torch.no_grad():
        out_c1 = model.inference(
            data,
            use_object_data=True,
            compute_fk=False,
            refine_human=True,
            inference_mode="online",
            online_window=7,
            online_lookahead=2,
            online_chunk=1,
        )
        out_c3 = model.inference(
            data,
            use_object_data=True,
            compute_fk=False,
            refine_human=True,
            inference_mode="online",
            online_window=7,
            online_lookahead=2,
            online_chunk=3,
        )
        out_fk = model.inference(
            data,
            use_object_data=True,
            compute_fk=True,
            refine_human=True,
            inference_mode="online",
            online_window=7,
            online_lookahead=2,
            online_chunk=1,
        )

    gamma = model.object_trans_module.refine_leaky_gamma
    xz_delta = out_c1["root_trans_delta"][:, :, [0, 2]]
    steps = out_c1["refine_step_corr_world_xz"]
    publish_len = xz_delta.shape[1]
    assert publish_len == 18
    torch.testing.assert_close(xz_delta[:, 0], torch.zeros_like(xz_delta[:, 0]), atol=1e-6, rtol=1e-6)
    for t in range(1, publish_len):
        expected = gamma * xz_delta[:, t - 1] + steps[:, t]
        torch.testing.assert_close(xz_delta[:, t], expected, atol=1e-5, rtol=1e-5)

    # Non-object row has zero correction
    assert torch.all(out_c1["root_trans_delta"][1] == 0)
    torch.testing.assert_close(out_c1["root_trans_pred"][1], out_c1["stage1_root_trans_pred"][1])

    # Chunked vs single-frame parity
    for key in ("root_trans_delta", "root_trans_pred", "p_pred", "pred_palm_glb_pos"):
        torch.testing.assert_close(out_c3[key], out_c1[key], atol=1e-5, rtol=1e-5)

    # Deferred refine (compute_fk=False) vs eager per-window derive (compute_fk=True) parity
    for key in ("root_trans_delta", "root_trans_pred", "p_pred", "pred_palm_glb_pos", "root_vel_pred"):
        torch.testing.assert_close(out_fk[key], out_c1[key], atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
@pytest.mark.parametrize("chunk", [1, 3])
def test_b2_gate_pipeline_online_cuda_graph_parity(chunk, monkeypatch):
    device = torch.device("cuda")
    model = _build_lightweight_pipeline(monkeypatch, device=device, cuda_graph=True)
    data = _build_pipeline_inputs(batch_size=1, seq_len=21, device=device, seed=61)
    args = dict(
        use_object_data=True,
        compute_fk=False,
        refine_human=True,
        inference_mode="online",
        online_window=7,
        online_lookahead=2,
        online_chunk=chunk,
    )
    with torch.no_grad():
        expected = model.inference(data, online_cuda_graph=False, **args)
        actual = model.inference(data, **args)
        assert all(call.num_graphs > 0 for call in model._online_graph_calls.values())
        snapshot = detached_copy(actual)
        # Re-run on perturbed input to ensure no CUDA-graph output buffer aliasing
        data_perturbed = dict(data, human_imu=-data["human_imu"])
        model.inference(data_perturbed, **args)
    assert actual.keys() == expected.keys()
    for key, ref in expected.items():
        if isinstance(ref, torch.Tensor):
            torch.testing.assert_close(actual[key], ref, atol=1e-5, rtol=1e-5, msg=key)
            assert torch.equal(actual[key], snapshot[key]), key
        else:
            assert actual[key] == ref


def test_b2_gate_loss_formula_gradient_isolation_and_history_mask():
    torch.manual_seed(91)
    bsz, seq_len = 2, 40
    mod = V2ObjectTransModule(_make_cfg("b2_gate")).train()
    _randomize_b2_heads(mod, seed=83, scale=0.05)

    inp = _synthetic_refinement_inputs(bsz=bsz, seq_len=seq_len, seed=43)
    inp["has_obj"] = torch.tensor([1.0, 1.0])
    hands = torch.stack((inp["lhand"], inp["rhand"]), dim=2)
    obj_init = inp["fused_pos"][:, 0]

    out = mod(
        hands,
        inp["contact"],
        obj_init,
        obj_imu=inp["obj_imu"],
        human_imu=inp["human_imu"],
        obj_vel_input=inp["obj_vel"],
        has_object_mask=inp["has_obj"],
        human_pose_input=inp["base_pose"],
        root_trans_input=inp["base_root"],
        enable_refine=True,
    )

    trans_gt = inp["base_root"] + torch.randn_like(inp["base_root"]) * 0.1
    ori_gt = rotation_6d_to_matrix(inp["base_pose"].reshape(-1, 6)).reshape(
        bsz, seq_len, len(_REDUCED_POSE_NAMES), 3, 3
    )
    batch = {
        "human_imu": inp["human_imu"],
        "obj_trans": inp["fused_pos"],
        "obj_vel": inp["obj_vel"],
        "trans": trans_gt,
        "ori_root_reduced": ori_gt,
        "has_object": torch.tensor([True, True]),
    }

    # Isolate refine losses only (zero out OT core weights) to test exact formula + gradient isolation
    weights = {key: 0.0 for key in ObjectTransLoss.LOSS_KEYS}
    weights["refine_pose"] = 100.0
    weights["refine_root_trans"] = 10.0
    loss_fn = ObjectTransLoss(weights=weights)
    assert "refine_root_trans" not in ObjectTransLoss.MODEL_SELECTION_KEYS
    assert "refine_pose" not in ObjectTransLoss.MODEL_SELECTION_KEYS

    total_loss, raw_losses, weighted_losses = loss_fn(out, batch, torch.device("cpu"))

    # Exact reference formula from Route B2-Gate
    ref_root = out["refined_root_trans"]
    l_y = torch.nn.functional.mse_loss(ref_root[..., 1], trans_gt[..., 1])
    ref_xz = ref_root[..., [0, 2]]
    gt_xz = trans_gt[..., [0, 2]]
    l_rel = torch.nn.functional.mse_loss(ref_xz - ref_xz[:, :1], gt_xz - gt_xz[:, :1])
    l_vel1 = torch.nn.functional.mse_loss(
        (ref_xz[:, 1:] - ref_xz[:, :-1]) * FRAME_RATE,
        (gt_xz[:, 1:] - gt_xz[:, :-1]) * FRAME_RATE,
    )
    l_h = sum(
        torch.nn.functional.mse_loss(ref_xz[:, h:] - ref_xz[:, :-h], gt_xz[:, h:] - gt_xz[:, :-h])
        for h in (5, 15, 30)
    )
    l_reg = (out["refine_vel_corr_local_xz"] ** 2).mean()
    expected_root_loss = l_y + l_rel + l_h + 0.1 * l_vel1 + 0.005 * l_reg
    torch.testing.assert_close(raw_losses["refine_root_trans"], expected_root_loss, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        weighted_losses["refine_root_trans"], 10.0 * expected_root_loss, atol=1e-5, rtol=1e-5
    )

    # Backward: gradients flow into both refine heads and NEVER into object_trans_head
    mod.zero_grad()
    total_loss.backward()
    pos_grad = sum(p.grad.abs().sum().item() for p in mod.refine_pos_head.parameters() if p.grad is not None)
    vel_grad = sum(p.grad.abs().sum().item() for p in mod.refine_vel_head.parameters() if p.grad is not None)
    ot_grad = sum(p.grad.abs().sum().item() for p in mod.object_trans_head.parameters() if p.grad is not None)
    assert pos_grad > 0.0
    assert vel_grad > 0.0
    assert ot_grad == 0.0

    # History-training prefix mask: anchor shifts to first supervised frame without NaN/error
    masked_out = dict(out)
    loss_mask = torch.zeros(bsz, seq_len, dtype=torch.bool)
    loss_mask[:, 12:] = True
    masked_out["ot_loss_mask"] = loss_mask
    masked_total, masked_raw, _ = loss_fn(masked_out, batch, torch.device("cpu"))
    assert torch.isfinite(masked_total)
    assert torch.isfinite(masked_raw["refine_root_trans"])


def test_b2_gate_mamba2_conversion_and_bf16_training_smoke():
    from model.mamba2.wrappers import Mamba2RNN

    cfg = _make_cfg(
        "b2_gate",
        recurrent_core="mamba2",
        mamba2={"scan_impl": "torch"},
    )
    mod = V2ObjectTransModule(cfg)
    assert isinstance(mod.refine_pos_head, Mamba2RNN)
    assert isinstance(mod.refine_vel_head, Mamba2RNN)
    assert not hasattr(mod, "refine_head")

    inp = _synthetic_refinement_inputs(bsz=2, seq_len=10, seed=71)
    hands = torch.stack((inp["lhand"], inp["rhand"]), dim=2)
    with torch.no_grad():
        out = mod(
            hands,
            inp["contact"],
            inp["fused_pos"][:, 0],
            obj_imu=inp["obj_imu"],
            human_imu=inp["human_imu"],
            obj_vel_input=inp["obj_vel"],
            has_object_mask=inp["has_obj"],
            human_pose_input=inp["base_pose"],
            root_trans_input=inp["base_root"],
            enable_refine=True,
        )
    assert torch.isfinite(out["refined_root_trans"]).all()
    assert torch.isfinite(out["refined_pose"]).all()

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_mod = V2ObjectTransModule(_make_cfg("b2_gate")).to(device).train()
        _randomize_b2_heads(gpu_mod, seed=73, scale=0.05)
        g_inp = {k: v.to(device) for k, v in inp.items()}
        g_hands = torch.stack((g_inp["lhand"], g_inp["rhand"]), dim=2)
        with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
            g_out = gpu_mod(
                g_hands,
                g_inp["contact"],
                g_inp["fused_pos"][:, 0],
                obj_imu=g_inp["obj_imu"],
                human_imu=g_inp["human_imu"],
                obj_vel_input=g_inp["obj_vel"],
                has_object_mask=torch.ones(2, device=device),
                human_pose_input=g_inp["base_pose"],
                root_trans_input=g_inp["base_root"],
                enable_refine=True,
            )
            batch = {
                "human_imu": g_inp["human_imu"],
                "obj_trans": g_inp["fused_pos"],
                "obj_vel": g_inp["obj_vel"],
                "trans": g_inp["base_root"] + 0.05,
                "ori_root_reduced": rotation_6d_to_matrix(
                    g_inp["base_pose"].reshape(-1, 6)
                ).reshape(2, 10, len(_REDUCED_POSE_NAMES), 3, 3),
                "has_object": torch.tensor([True, True], device=device),
            }
            loss_fn = ObjectTransLoss(weights={"refine_pose": 100.0, "refine_root_trans": 10.0})
            loss, _, _ = loss_fn(g_out, batch, device)
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in gpu_mod.refine_vel_head.parameters())

