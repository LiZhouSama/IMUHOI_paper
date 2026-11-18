"""Per-event contact shifts of scripts/vc_probe/dump_contact_oracle.py (A3 onset / release / shrink / extend)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vc_probe"))
import dump_contact_oracle as D  # noqa: E402
import eval_batch_online  # noqa: E402


def _segments(labels):
    edges = np.diff(np.concatenate(([0], (labels > 0.5).astype(np.int8), [0])))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def test_equal_onset_and_release_shift_is_the_evaluator_shift():
    rng = np.random.default_rng(0)
    for length in (1, 2, 7, 40, 173):
        for _ in range(20):
            # Random 0/1 runs, including sequences that start or end in contact.
            labels = (np.cumsum(rng.random(length) < 0.15) % 2).astype(bool)
            if rng.random() < 0.5:
                labels = ~labels
            raw = {key: torch.from_numpy(labels.copy())[None] for key in ("lhand_contact", "rhand_contact", "obj_contact")}
            for k in range(-15, 16):
                if abs(k) >= length:  # the evaluator's shift returns a wrong length there (never hit: T >> 15)
                    continue
                spec = {"contact": "all", "region": "all", "shift": k}
                ref = eval_batch_online._build_vc_oracles(raw, spec, torch.device("cpu"), torch.float32)
                ref = ref["oracle_vc_contact"][0, :, 0].numpy()
                out, _, _, merged = D.shift_events(labels.astype(np.float32), k, k)
                assert np.array_equal(out, ref), (length, k)
                assert merged == 0


def test_onset_release_shrink_extend():
    labels = np.zeros(60, dtype=np.float32)
    labels[10:30] = 1.0
    labels[36:44] = 1.0
    out, n, vanished, merged = D.shift_events(labels, 5, 0)  # late onset only
    assert _segments(out) == [(15, 30), (41, 44)] and (n, vanished, merged) == (2, 0, 0)
    out, *_ = D.shift_events(labels, 0, -5)  # early release only
    assert _segments(out) == [(10, 25), (36, 39)]
    out, n, vanished, merged = D.shift_events(labels, 5, -5)  # shrink: the 8-frame segment vanishes
    assert _segments(out) == [(15, 25)] and (vanished, merged) == (1, 0)
    out, n, vanished, merged = D.shift_events(labels, -5, 5)  # extend: the 6-frame gap closes
    assert _segments(out) == [(5, 49)] and (vanished, merged) == (0, 1)
    out, n, vanished, merged = D.shift_events(labels, -15, 0)  # early onset, clipped at frame 0, then merged
    assert _segments(out) == [(0, 44)] and (vanished, merged) == (0, 1)
    assert out.dtype == labels.dtype


def test_sequence_edges_keep_their_end():
    labels = np.zeros(30, dtype=np.float32)
    labels[:8] = 1.0
    labels[22:] = 1.0
    # The first segment has no observed onset and the last no observed release: those ends stay.
    out, *_ = D.shift_events(labels, 5, -3)
    assert _segments(out) == [(0, 5), (27, 30)]
    out, *_ = D.shift_events(labels, -4, 4)
    assert _segments(out) == [(0, 12), (18, 30)]


def test_prediction_flip_inverts_masked_frames_only():
    rng = np.random.default_rng(1)
    hand = torch.from_numpy(rng.random((2, 50, 2)).astype(np.float32))
    move = torch.from_numpy(rng.random((2, 50, 1)).astype(np.float32))
    vc_out = {"pred_hand_contact_prob": torch.cat((hand, move), dim=-1), "pred_obj_move_prob": move,
              "pred_hand_contact_prob_marginal": hand, "pred_obj_vel": torch.ones(2, 50, 3)}
    mask = torch.from_numpy((rng.random((2, 50, 3)) < 0.2).astype(np.float32))
    out = D.flip_prediction(vc_out, {D.FLIP_KEY: mask})
    expected = torch.where(mask > 0.5, 1.0 - vc_out["pred_hand_contact_prob"], vc_out["pred_hand_contact_prob"])
    assert torch.equal(out["pred_hand_contact_prob"], expected)
    assert torch.equal(out["pred_obj_move_prob"], expected[..., 2:3])
    assert torch.equal(out["pred_hand_contact_prob_marginal"], expected[..., :2])
    assert out["pred_obj_vel"] is vc_out["pred_obj_vel"]
    same = D.flip_prediction(vc_out, {D.FLIP_KEY: torch.zeros(2, 50, 3)})
    assert all(torch.equal(same[k], vc_out[k]) for k in vc_out)
    assert D.flip_prediction(vc_out, {}) is vc_out


def test_prediction_flip_mask_is_the_gt_flicker_mask():
    # Same seed and length -> the same frames as --flip_frac, whatever the labels are.
    labels = (np.arange(300) // 37 % 2).astype(np.float64)
    for frac in (0.01, 0.05, 0.2):
        _, gt_mask = D.flicker(labels, frac, 1234)
        _, pred_mask = D.flicker(np.zeros(300), frac, 1234)
        assert np.array_equal(gt_mask, pred_mask)
