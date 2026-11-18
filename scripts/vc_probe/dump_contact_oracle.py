#!/usr/bin/env python3
"""A3: downstream sensitivity to contact errors -- eval_batch_online with corrupted GT contact as the VC output.

The evaluator's own oracle (``--oracle_vc_contact all [--oracle_vc_shift K]``) replaces the VC contact channels
(left hand, right hand, object motion) by GT labels, optionally delayed by K frames.  ``--flip_frac f`` adds
flicker on top: in every sequence and channel, runs of 3-10 frames are inverted, starting with probability
f / 6.5 per frame (about a fraction f of the frames is flipped).  The flip pattern is seeded by sequence file name
and channel only, so every pipeline receives exactly the same corrupted contact.

``--onset_shift A`` / ``--release_shift B`` (2026-11-05) move every onset by A and every release by B frames
(positive = later) in every channel: onset or release only, a shrunk segment (A = +K, B = -K) or an extended one
(A = -K, B = +K).  A = B = K is the evaluator's uniform ``--oracle_vc_shift K``, frame for frame
(test/test_contact_oracle_events.py).

``--flip_pred_frac f`` (2026-11-06) keeps the VC's own contact prediction and inverts it (p -> 1 - p, all three
channels) on the frames of the same flicker mask as ``--flip_frac f`` (same seed, so the same frames).  The inversion
is applied wherever the evaluator applies its oracle, i.e. to every window's VC output before the OT and the
published contact read it, so the flipped contact also feeds the next window's contact initializer.  No GT contact is
injected: run it without ``--oracle_vc_contact``; ``--flip_pred_frac 0`` reproduces the plain evaluation.

    python scripts/vc_probe/dump_contact_oracle.py [--flip_frac 0.1] [--onset_shift A --release_shift B] -- \
        <eval_batch_online.py arguments> --oracle_vc_contact all [--oracle_vc_shift K]
    python scripts/vc_probe/dump_contact_oracle.py --flip_pred_frac 0.05 -- <eval_batch_online.py arguments>
"""
from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import eval_batch_online as ebo  # noqa: E402
from model.rnn.imuhoi_model import IMUHOIModel  # noqa: E402

MIN_RUN, MAX_RUN = 3, 10
STATE = {"flip_frac": 0.0, "onset": 0, "release": 0, "samples": None, "flipped": 0, "frames": 0,
         "changed": 0, "segments": 0, "vanished": 0, "merged": 0, "flip_pred": None}
FLIP_KEY = "flip_vc_contact"  # [B, T, 3] 0/1 mask in data_dict; sliced into every window like the oracles
_orig_group_runner = ebo._run_batched_online_group
_orig_build = ebo._build_vc_oracles
_orig_input_dict = ebo.build_model_input_dict
_orig_apply = IMUHOIModel._apply_vc_oracle.__func__


def shift_events(labels: np.ndarray, onset: int, release: int):
    """Move every onset of the 0/1 ``labels`` by ``onset`` and every release by ``release`` frames (positive = later).

    A segment that starts at the first frame or ends at the last frame keeps that end, exactly like the edge padding
    of the evaluator's uniform shift; segments shortened to nothing vanish and segments pushed into each other merge.
    Returns the shifted labels (dtype of ``labels``), the number of input segments, of vanished and of merged ones.
    """
    x = np.asarray(labels) > 0.5
    length = x.shape[0]
    edges = np.diff(np.concatenate(([0], x.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    out = np.zeros(length, dtype=bool)
    vanished = 0
    for start, end in zip(starts, ends):
        new_start = 0 if start == 0 else min(max(start + onset, 0), length)
        new_end = length if end == length else min(max(end + release, 0), length)
        if new_end > new_start:
            out[new_start:new_end] = True
        else:
            vanished += 1
    segments_out = int(np.count_nonzero(np.diff(np.concatenate(([0], out.astype(np.int8)))) == 1))
    return out.astype(np.asarray(labels).dtype), len(starts), vanished, len(starts) - vanished - segments_out


def flicker(labels: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Invert random 3-10 frame runs of ``labels`` so that about ``frac`` of the frames are flipped."""
    rng = np.random.default_rng(seed)
    flip = np.zeros(labels.shape[0], dtype=bool)
    starts = np.flatnonzero(rng.random(labels.shape[0]) < frac / ((MIN_RUN + MAX_RUN) / 2.0))
    for start, length in zip(starts, rng.integers(MIN_RUN, MAX_RUN + 1, size=starts.size)):
        flip[start:start + length] = True
    return np.where(flip, 1.0 - labels, labels), flip


def _build(raw_batch, spec, device, dtype):
    oracles = _orig_build(raw_batch, spec, device, dtype)
    events = STATE["onset"] != 0 or STATE["release"] != 0
    if (STATE["flip_frac"] > 0 or events) and "oracle_vc_contact" in oracles:
        oracle = oracles["oracle_vc_contact"].float().cpu().numpy()
        for row, sample in enumerate(STATE["samples"]):
            length = int(sample["lhand_contact"].shape[0])
            stem = Path(sample["_cache_key"]).stem
            for channel in range(oracle.shape[-1]):
                values = oracle[row, :length, channel]
                finite = np.isfinite(values)
                if not finite.any():
                    continue
                if events:
                    # Event shifts need the whole label sequence (oracle region "all").
                    assert finite.all(), "--onset_shift/--release_shift need --oracle_vc_region all"
                    shifted, segments, vanished, merged = shift_events(values, STATE["onset"], STATE["release"])
                    STATE["changed"] += int(np.count_nonzero(shifted != values))
                    STATE["segments"] += segments
                    STATE["vanished"] += vanished
                    STATE["merged"] += merged
                    values = shifted
                    oracle[row, :length, channel] = values
                if STATE["flip_frac"] > 0:
                    seed = zlib.crc32(f"{stem}|{channel}".encode())
                    flipped, mask = flicker(np.where(finite, values, 0.0), STATE["flip_frac"], seed)
                    oracle[row, :length, channel] = np.where(finite, flipped, values)
                    STATE["flipped"] += int((mask & finite).sum())
                STATE["frames"] += int(finite.sum())
        oracles["oracle_vc_contact"] = torch.from_numpy(oracle).to(device=device, dtype=dtype)
    return oracles


def _input_dict(raw_batch, config, device, *args, **kwargs):
    """Add the prediction-flip mask (rows = STATE samples, padded frames never flipped)."""
    data = _orig_input_dict(raw_batch, config, device, *args, **kwargs)
    if STATE["flip_pred"] is None:
        return data
    batch, seq_len = data["human_imu"].shape[:2]
    assert len(STATE["samples"]) == batch, (len(STATE["samples"]), batch)
    mask = np.zeros((batch, seq_len, 3), dtype=np.float32)
    for row, sample in enumerate(STATE["samples"]):
        length = int(sample["lhand_contact"].shape[0])
        stem = Path(sample["_cache_key"]).stem
        for channel in range(3):
            _, flip = flicker(np.zeros(length), STATE["flip_pred"], zlib.crc32(f"{stem}|{channel}".encode()))
            mask[row, :length, channel] = flip
        STATE["flipped"] += int(mask[row, :length].sum())
        STATE["frames"] += 3 * length
    data[FLIP_KEY] = torch.from_numpy(mask).to(device=data["human_imu"].device)
    return data


def flip_prediction(vc_out, data):
    """Invert the VC contact output (p -> 1 - p) on the masked frames; the derived contact keys follow."""
    mask = data.get(FLIP_KEY)
    contact = vc_out.get("pred_hand_contact_prob")
    if not isinstance(mask, torch.Tensor) or not isinstance(contact, torch.Tensor):
        return vc_out
    assert "pred_hand_contact_prob_frame" not in vc_out, "segment-decoded contact is not supported"
    assert mask.shape[1] == contact.shape[1], (mask.shape, contact.shape)
    flip = mask.to(device=contact.device) > 0.5
    head = torch.where(flip, 1.0 - contact[..., :3], contact[..., :3])
    vc_out = dict(vc_out)
    vc_out["pred_hand_contact_prob"] = torch.cat((head, contact[..., 3:]), dim=-1)
    if isinstance(vc_out.get("pred_obj_move_prob"), torch.Tensor):
        vc_out["pred_obj_move_prob"] = head[..., 2:3]
    if isinstance(vc_out.get("pred_hand_contact_prob_marginal"), torch.Tensor):
        vc_out["pred_hand_contact_prob_marginal"] = head[..., :2]
    return vc_out


def _apply_vc_oracle(cls, vc_out, data):
    return flip_prediction(_orig_apply(cls, vc_out, data), data)


def _group_runner(model, config, device, samples, *args, **kwargs):
    STATE["samples"] = list(samples)
    return _orig_group_runner(model, config, device, samples, *args, **kwargs)


def main() -> int:
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit(__doc__)
    split = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--flip_frac", type=float, default=0.0)
    ap.add_argument("--onset_shift", type=int, default=0, help="move every GT onset by this many frames (+ = later)")
    ap.add_argument("--release_shift", type=int, default=0, help="move every GT release by this many frames")
    ap.add_argument("--flip_pred_frac", type=float, default=None,
                    help="invert the VC's own contact prediction on this fraction of frames (no GT injected)")
    own = ap.parse_args(argv[:split])
    eval_args = argv[split + 1:]
    if own.flip_pred_frac is not None:
        if "--oracle_vc_contact" in eval_args or own.flip_frac or own.onset_shift or own.release_shift:
            raise SystemExit("--flip_pred_frac perturbs the prediction itself: no GT oracle or GT perturbation")
    elif "--oracle_vc_contact" not in eval_args:
        raise SystemExit("pass --oracle_vc_contact all (and optionally --oracle_vc_shift K) to the evaluator")
    if (own.onset_shift or own.release_shift) and "--oracle_vc_shift" in eval_args:
        raise SystemExit("--onset_shift/--release_shift replace --oracle_vc_shift; do not combine them")
    STATE["flip_frac"] = own.flip_frac
    STATE["onset"], STATE["release"] = own.onset_shift, own.release_shift
    ebo._build_vc_oracles = _build
    ebo._run_batched_online_group = _group_runner
    if own.flip_pred_frac is not None:
        STATE["flip_pred"] = own.flip_pred_frac
        ebo.build_model_input_dict = _input_dict
        IMUHOIModel._apply_vc_oracle = classmethod(_apply_vc_oracle)
    sys.argv = [str(ROOT / "eval_batch_online.py")] + eval_args
    rc = ebo.main()
    if own.onset_shift or own.release_shift:
        print(f"[A3] events onset {own.onset_shift:+d} release {own.release_shift:+d}: {STATE['segments']} segments, "
              f"{STATE['vanished']} vanished, {STATE['merged']} merged; changed {STATE['changed']} of "
              f"{STATE['frames']} oracle frames ({STATE['changed'] / max(STATE['frames'], 1):.3f})")
    if own.flip_frac > 0:
        print(f"[A3] flicker {own.flip_frac:.3f}: flipped {STATE['flipped']} of {STATE['frames']} oracle frames "
              f"({STATE['flipped'] / max(STATE['frames'], 1):.3f})")
    if own.flip_pred_frac is not None:
        print(f"[A3] prediction flicker {own.flip_pred_frac:.3f}: flipped {STATE['flipped']} of {STATE['frames']} "
              f"predicted contact frames ({STATE['flipped'] / max(STATE['frames'], 1):.3f})")
    return int(rc or 0)


if __name__ == "__main__":
    raise SystemExit(main())
