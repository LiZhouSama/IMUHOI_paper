#!/usr/bin/env python3
"""B4: GT interaction strata (frame type x motion mode) of the five online test sets.

Every frame of every test sequence receives

* a frame type, read from the GT labels the evaluator itself uses (exhaustive, mutually exclusive):
    static_pre    object at rest, no hand contact, before the object first moves (still at its initial pose)
    static_post   object at rest, no hand contact, after it has moved at least once
    nohand_move   object moving (``obj_contact`` = obj_move label) without hand contact
    left / right / both   GT hand contact (``lhand_contact`` / ``rhand_contact``, the HOI-metric masks)

* a motion mode (exhaustive, mutually exclusive); ``static`` coincides with static_pre + static_post.
    Hand-driven, one label per GT hand-contact segment (union of both hands, gaps <= 5 frames merged):
      sit_ride    the person sits on the object while it moves (chair, stool, yoga ball)
      swing       lifted and rotating fast (>= 25 % of the frames above 360 deg/s): bats, rackets
      lift_carry  lifted: the lowest object point rises > 8 cm above its support (p90 over the segment);
                  submode carry (root travels >= 1 m while the object is lifted) or lift_inplace
      roll_ball   a ball moved on its support
      tilted_drag on its support, slides >= 15 cm while its up axis tilts > 15 deg (tall objects and tools
                  dragged at an angle, a trolley case on its wheels, a table lifted at one end)
      push_drag   on its support, slides >= 15 cm upright; submode push (moves away from the body), pull, lateral
      pivot       on its support, tilts > 15 deg with < 15 cm slide (tipping / rocking in place)
      rotate      on its support, turns >= 30 deg about the vertical without sliding or tilting
      touch       none of the above (the object barely moves)
    Non-hand, one label per run of nohand_move frames outside hand segments (gaps <= 5 frames merged):
      gt_artifact      PAHOI only, per frame: the object is static in the raw mocap world and its motion comes
                       from the per-frame SMPL-root minus BVH-hips offset added in preprocessing
      sit_ride         seated on the object
      body_carry       lifted and held against the torso / back without hand contact (backpack)
      foot             on its support with a foot within 15 cm (push / kick)
      boundary         short run (<= 30 frames) within 15 frames of a hand-contact segment: the object moves
                       a few frames before the GT hand onset or after the GT release
      hand_unlabelled  a palm within 10 cm, or the object moves with a palm (GT hand label missing)
      free_or_noise    no body part near: rolling / falling object, or GT pose noise

* attributes: support state (rest / on_support / mid / lifted), fast rotation (> 360 deg/s), walking
  (root > 0.3 m/s), contact phase (idle / approach / onset / hold / release / post_release), the nearer
  palm's distance to the object surface (``palm_dist_m``, e.g. to split static frames into touched /
  untouched) and ``published`` (frame < T - 10, the frames the online evaluator scores).

Outputs (default ``experiments/13_interaction_mode_strata/partition``):
    <ds>.npz         per-frame codes, flat arrays over all frames of all sequences + offsets
    segments.csv     one row per interaction segment (hand segments and non-hand runs) with statistics
    intervals.csv    every maximal run of one frame type / one motion mode (start, end exclusive, .pt frames)
    sequences.csv    per-sequence published-frame counts per frame type and motion mode
    census.json      aggregated published-frame / segment / sequence counts

    python scripts/b4_modes/make_interaction_partition.py [--datasets omomo behave ...] [--out DIR]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from process.preprocess import (  # noqa: E402
    _lowpass_rotation_matrices,
    _zero_phase_lowpass,
    compute_object_movement_mask,
)

FPS = 30.0
LOOKAHEAD_FRAMES = 10  # the online evaluator publishes frames [0, T - 10)
LOWPASS_HZ = 6.0  # same low-pass as the obj_move criterion

# Online test sets = config ``full_sequence_test_path`` of every main-table run.
DATASETS = {
    "omomo": "process/IMUHOI++cano/processed_split_data_OMOMO_full/test",
    "imhd": "process/IMUHOI++cano/processed_split_data_IMHD/test",
    "behave": "process/IMUHOI++cano/processed_split_data_BEHAVE/test",
    "hodome": "process/IMUHOI++cano/processed_split_data_HODOME/test",
    "pahoi": "process/IMUHOI++cano/processed_split_data_PAHOI_full/test",
}

# Thresholds (metres, degrees, frames).
MAX_GAP = 5
LIFT_M = 0.08  # segment lifted if p90 rise > 8 cm (as in experiments/02 mode labels)
ON_SUPPORT_M = 0.04  # frame on its support if rise < 4 cm
SLIDE_M = 0.15  # max horizontal excursion for push / drag
TILT_DEG = 15.0
YAW_DEG = 30.0
FAST_ROT_DEG_S = 360.0
SWING_SHARE = 0.25
CARRY_ROOT_M = 1.0
WALK_M_S = 0.3
NEAR_M = 0.15  # body part (joint) to object surface sample
PALM_NEAR_M = 0.10
SEATED_PELVIS_RATIO = 0.8  # seated if pelvis below 0.8 x standing pelvis height
TRANSITION_F = 15
TRANSITION_MAX_RUN = 30
SUPPORT_SEARCH_F = 60
# Fallback support height above the 2nd-percentile foot-joint height when a sequence has no rest frame
# (static-frame histogram peak of each test set; PAHOI objects rest on a table and always have rest frames).
FLOOR_OFFSET_M = {"omomo": -0.04, "imhd": 0.02, "behave": 0.02, "hodome": 0.06, "pahoi": 0.0}
BALLS = {"yogaball", "basketball", "football", "yoga ball"}

PALM_JOINTS = (22, 23)
TORSO_JOINTS = (3, 6, 9, 12, 13, 14, 16, 17)
HIP_JOINTS = (0, 1, 2)
FOOT_JOINTS = (7, 8, 10, 11)

FTYPES = ("static_pre", "static_post", "nohand_move", "left", "right", "both")
MODES = ("static", "lift_carry", "swing", "push_drag", "tilted_drag", "pivot", "rotate", "roll_ball", "touch",
         "sit_ride", "body_carry", "foot", "boundary", "hand_unlabelled", "free_or_noise", "gt_artifact")
HAND_MODES = ("sit_ride", "swing", "lift_carry", "roll_ball", "tilted_drag", "push_drag", "pivot", "rotate", "touch")
NOHAND_MODES = ("gt_artifact", "sit_ride", "body_carry", "foot", "boundary", "hand_unlabelled", "free_or_noise")
SUBMODES = ("-", "carry", "lift_inplace", "push", "pull", "lateral")
SUPPORTS = ("rest", "on_support", "mid", "lifted")
PHASES = ("idle", "approach", "onset", "hold", "release", "post_release")
CODE_TABLES = {"ftype": FTYPES, "mode": MODES, "submode": SUBMODES, "support": SUPPORTS, "phase": PHASES}


def runs(mask: np.ndarray, max_gap: int = 0):
    """[(start, end)) of True runs, merging gaps of <= max_gap False frames."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    out, start, prev = [], int(idx[0]), int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev > max_gap + 1:
            out.append((start, prev + 1))
            start = i
        prev = i
    out.append((start, prev + 1))
    return out


def central_velocity(x: np.ndarray) -> np.ndarray:
    v = np.zeros_like(x)
    if len(x) < 2:
        return v
    v[1:-1] = (x[2:] - x[:-2]) * FPS / 2.0
    v[0] = (x[1] - x[0]) * FPS
    v[-1] = (x[-1] - x[-2]) * FPS
    return v


def moving_average(x: np.ndarray, k: int) -> np.ndarray:
    if len(x) < k:
        return x.copy()
    pad = k // 2
    xp = np.pad(x, (pad, k - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")


def angle_between_rotations_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    c = (np.einsum("tij,tij->t", Ra, Rb) - 1.0) / 2.0  # trace(Ra^T Rb)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def action_tag(ds: str, d: dict) -> str:
    """Action word carried by the dataset (BEHAVE name suffix, IMHD action, PAHOI action field)."""
    seq = str(d["seq_name"])
    if ds == "behave":
        m = re.match(r"Date\d+_Sub\d+_[a-z]+_?([a-z0-9]*)", seq)
        return (m.group(1) if m else "") or "-"
    if ds == "imhd":
        return seq.split("__")[-1]
    if ds == "pahoi":
        return str(d.get("action", ""))
    return "-"


class Sequence:
    """GT per-frame quantities of one test sequence (all T frames)."""

    def __init__(self, path: Path, ds: str):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.ds = ds
        self.stem = path.stem
        self.seq_name = str(d["seq_name"])
        self.obj = str(d["obj_name"])
        self.action = action_tag(ds, d)
        self.weight = str(d.get("object_weight", "")) if ds == "pahoi" else ""
        pos = d["position_global_full_gt_world"].double().numpy()
        self.T = T = pos.shape[0]
        up = int(np.argmax(np.abs((pos[:, 15] - pos[:, [10, 11]].mean(1)).mean(0))))
        if up != 1:
            raise ValueError(f"{path}: expected a y-up canonical sequence, got up axis {up}")
        self.lh = d["lhand_contact"].numpy().astype(bool)
        self.rh = d["rhand_contact"].numpy().astype(bool)
        self.mv = d["obj_contact"].numpy().astype(bool)
        if not (len(self.lh) == len(self.rh) == len(self.mv) == T):
            raise ValueError(f"{path}: label lengths differ from T={T}")
        R = d["obj_rot"].double().numpy()
        t = d["obj_trans"].double().numpy()
        s = d["obj_scale"].double().numpy().reshape(-1)
        pts = d["obj_points_canonical"].float().numpy().astype(np.float64)
        world = np.einsum("tij,nj->tni", R, pts) * s[:, None, None] + t[:, None, :]

        self.foot_floor = float(np.percentile(pos[:, list(FOOT_JOINTS), 1].min(1), 2))
        self.low = world[..., 1].min(1) - self.foot_floor  # lowest object point above the foot floor (m)
        self.trans_lp = _zero_phase_lowpass(t, LOWPASS_HZ, FPS)
        self.rot_lp = _lowpass_rotation_matrices(R, LOWPASS_HZ, FPS)
        ang = np.zeros(T)
        if T >= 3:
            ang[1:-1] = angle_between_rotations_deg(self.rot_lp[:-2], self.rot_lp[2:]) * FPS / 2.0
            ang[0], ang[-1] = ang[1], ang[-2]
        self.ang_speed = ang  # deg/s on the low-passed rotation track
        self.v_obj = central_velocity(self.trans_lp)

        root_lp = _zero_phase_lowpass(pos[:, 0], LOWPASS_HZ, FPS)
        self.root_h = root_lp[:, [0, 2]]
        root_speed = np.linalg.norm(central_velocity(root_lp)[:, [0, 2]], axis=-1)
        self.walking = moving_average(root_speed, 15) > WALK_M_S

        def joint_dist(j):
            return np.linalg.norm(world - pos[:, j, None, :], axis=-1)  # [T, N]

        def group_min(joints):
            return np.min(np.stack([joint_dist(j).min(axis=1) for j in joints], axis=1), axis=1)

        self.d_palm = np.stack([joint_dist(j).min(axis=1) for j in PALM_JOINTS], axis=1)  # [T, 2]
        self.d_torso = group_min(TORSO_JOINTS)
        self.d_foot = group_min(FOOT_JOINTS)
        self.d_hip = group_min(HIP_JOINTS)
        # Seated on the object: pelvis/hips near the surface, the nearest surface point below the pelvis,
        # and the pelvis clearly lower than when standing.
        pelvis_dist = joint_dist(0)
        nearest_y = world[np.arange(T), pelvis_dist.argmin(axis=1), 1]
        pelvis_y = pos[:, 0, 1]
        pelvis_h = pelvis_y - self.foot_floor
        standing = float(np.percentile(pelvis_h, 90))
        self.seated = (self.d_hip < NEAR_M) & (nearest_y < pelvis_y) & (pelvis_h < SEATED_PELVIS_RATIO * standing)
        # The object moves together with a palm (catches grasps on parts missing from the mesh, e.g. a trolley handle).
        v_palm = np.stack([central_velocity(_zero_phase_lowpass(pos[:, j], LOWPASS_HZ, FPS)) for j in PALM_JOINTS], 1)
        speed = np.linalg.norm(self.v_obj, axis=-1)
        rel = np.linalg.norm(self.v_obj[:, None, :] - v_palm, axis=-1).min(axis=1) / np.maximum(speed, 0.05)
        self.palm_coupled = (rel < 0.5) & (speed > 0.10)

        # PAHOI: object motion that exists only through the per-frame SMPL-root offset.
        self.artifact = np.zeros(T, dtype=bool)
        if ds == "pahoi" and "obj_trans_bvh_world" in d:
            moving_raw_world = compute_object_movement_mask(d["obj_trans_bvh_world"], d["obj_rot"]).numpy()
            self.artifact = self.mv & ~moving_raw_world

        self.hand = self.lh | self.rh
        self.static = ~self.mv & ~self.hand
        self.published = np.arange(T) < T - LOOKAHEAD_FRAMES

    # ------------------------------------------------------------------ segment statistics
    def support_height(self, a: int, b: int):
        lo, hi = max(0, a - SUPPORT_SEARCH_F), min(self.T, b + SUPPORT_SEARCH_F)
        before = np.flatnonzero(self.static[lo:a]) + lo
        after = np.flatnonzero(self.static[b:hi]) + b
        cands = []
        if before.size:
            cands.append(float(np.median(self.low[before[-15:]])))
        if after.size:
            cands.append(float(np.median(self.low[after[:15]])))
        if cands:
            return min(cands), "neighbour_rest"
        idx = np.flatnonzero(self.static)
        if idx.size:
            return float(np.percentile(self.low[idx], 5)), "sequence_rest"
        return FLOOR_OFFSET_M[self.ds], "floor_fallback"

    def reference_frame(self, a: int) -> int:
        before = np.flatnonzero(self.static[max(0, a - SUPPORT_SEARCH_F):a])
        return int(before[-1] + max(0, a - SUPPORT_SEARCH_F)) if before.size else a

    def segment_stats(self, a: int, b: int) -> dict:
        support, source = self.support_height(a, b)
        rise = self.low[a:b] - support
        ref = self.reference_frame(a)
        e_up = np.array([0.0, 1.0, 0.0])
        u_obj = self.rot_lp[ref].T @ e_up
        tilt = np.degrees(np.arccos(np.clip(np.einsum("tij,j->ti", self.rot_lp[a:b], u_obj) @ e_up, -1, 1)))
        x_obj = self.rot_lp[ref].T @ np.array([1.0, 0.0, 0.0])
        xt = np.einsum("tij,j->ti", self.rot_lp[a:b], x_obj)[:, [0, 2]]
        yaw = np.degrees(np.abs(np.arctan2(xt[:, 1], xt[:, 0])))
        c = self.trans_lp[a:b][:, [0, 2]]
        steps = np.linalg.norm(np.diff(c, axis=0), axis=1) if b - a > 1 else np.zeros(0)
        root_steps = np.linalg.norm(np.diff(self.root_h[a:b], axis=0), axis=1) if b - a > 1 else np.zeros(0)
        lifted = rise > LIFT_M
        v_h = self.v_obj[a:b][:, [0, 2]]
        away = c - self.root_h[a:b]
        speed_h = np.linalg.norm(v_h, axis=-1)
        sel = speed_h > 0.05
        if sel.any():
            cosv = np.einsum("ti,ti->t", v_h[sel], away[sel]) / (
                speed_h[sel] * np.maximum(np.linalg.norm(away[sel], axis=-1), 1e-6))
            direction = float(np.mean(cosv))
        else:
            direction = 0.0
        palm_min = self.d_palm[a:b].min(axis=1)
        return dict(
            support_m=support, support_source=source,
            rise_p90=float(np.percentile(rise, 90)),
            lifted_share=float(np.mean(lifted)),
            on_support_share=float(np.mean(rise < ON_SUPPORT_M)),
            excursion_m=float(np.max(np.linalg.norm(c - c[0], axis=1))),
            path_m=float(steps.sum()),
            tilt_max_deg=float(tilt.max()),
            yaw_max_deg=float(yaw.max()),
            fast_rot_share=float(np.mean(self.ang_speed[a:b] > FAST_ROT_DEG_S)),
            root_travel_lifted_m=float(root_steps[lifted[1:]].sum()) if b - a > 1 else 0.0,
            root_travel_m=float(root_steps.sum()),
            seated_share=float(np.mean(self.seated[a:b])),
            torso_near_share=float(np.mean(self.d_torso[a:b] < NEAR_M)),
            foot_near_share=float(np.mean(self.d_foot[a:b] < NEAR_M)),
            palm_near_share=float(np.mean(palm_min < PALM_NEAR_M)),
            palm_dist_median_m=float(np.median(palm_min)),
            coupled_share=float(np.mean(self.palm_coupled[a:b])),
            push_direction=direction,
            rise=rise,
        )


def classify_hand_segment(seq: Sequence, st: dict):
    if st["seated_share"] >= 0.5:
        return "sit_ride", "-"
    if st["rise_p90"] > LIFT_M:
        if st["fast_rot_share"] >= SWING_SHARE:
            return "swing", "-"
        return "lift_carry", ("carry" if st["root_travel_lifted_m"] >= CARRY_ROOT_M else "lift_inplace")
    if seq.obj in BALLS:
        return "roll_ball", "-"
    sub = "push" if st["push_direction"] > 0.2 else ("pull" if st["push_direction"] < -0.2 else "lateral")
    if st["excursion_m"] >= SLIDE_M:
        return ("tilted_drag" if st["tilt_max_deg"] > TILT_DEG else "push_drag"), sub
    if st["tilt_max_deg"] > TILT_DEG:
        return "pivot", "-"
    if st["yaw_max_deg"] >= YAW_DEG:
        return "rotate", "-"
    return "touch", "-"


def classify_nohand_run(st: dict, n: int, gap_to_hand: int):
    if st["seated_share"] >= 0.5:
        return "sit_ride"
    if st["torso_near_share"] >= 0.5 and st["rise_p90"] > LIFT_M:
        return "body_carry"
    if st["foot_near_share"] >= 0.3 and st["rise_p90"] <= LIFT_M and st["palm_dist_median_m"] > NEAR_M:
        return "foot"
    if n <= TRANSITION_MAX_RUN and gap_to_hand <= TRANSITION_F:
        return "boundary"
    if st["palm_near_share"] >= 0.5 or st["coupled_share"] >= 0.5:
        return "hand_unlabelled"
    return "free_or_noise"


def label_sequence(seq: Sequence):
    T = seq.T
    code = {k: {name: i for i, name in enumerate(v)} for k, v in CODE_TABLES.items()}
    ftype = np.full(T, -1, dtype=np.int8)
    first_move = np.flatnonzero(seq.mv | seq.hand)
    t_first = int(first_move[0]) if first_move.size else T
    idx = np.arange(T)
    ftype[seq.static & (idx < t_first)] = code["ftype"]["static_pre"]
    ftype[seq.static & (idx >= t_first)] = code["ftype"]["static_post"]
    ftype[seq.mv & ~seq.hand] = code["ftype"]["nohand_move"]
    ftype[seq.lh & ~seq.rh] = code["ftype"]["left"]
    ftype[seq.rh & ~seq.lh] = code["ftype"]["right"]
    ftype[seq.lh & seq.rh] = code["ftype"]["both"]
    assert (ftype >= 0).all()

    mode = np.full(T, -1, dtype=np.int8)
    submode = np.zeros(T, dtype=np.int8)
    support = np.full(T, code["support"]["rest"], dtype=np.int8)
    seg_index = np.full(T, -1, dtype=np.int32)
    mode[seq.static] = code["mode"]["static"]
    segments = []

    def assign_support(frames, rise):
        s = np.where(rise > LIFT_M, code["support"]["lifted"],
                     np.where(rise < ON_SUPPORT_M, code["support"]["on_support"], code["support"]["mid"]))
        support[frames] = s

    hand_spans = runs(seq.hand, MAX_GAP)
    in_hand_span = np.zeros(T, dtype=bool)
    for a, b in hand_spans:
        in_hand_span[a:b] = True
        st = seq.segment_stats(a, b)
        m, sub = classify_hand_segment(seq, st)
        span = np.arange(a, b)
        frames = span[~seq.static[a:b]]  # hand frames + moving gap frames; static gap frames stay static
        mode[frames] = code["mode"][m]
        submode[frames] = code["submode"][sub]
        assign_support(frames, st["rise"][frames - a])
        seg_index[frames] = len(segments)
        lh, rh = seq.lh[a:b], seq.rh[a:b]
        both = float(np.mean(lh & rh))
        hands = "LR" if both >= 0.3 else ("L" if lh.sum() >= rh.sum() else "R")
        segments.append(dict(kind="hand", start=a, end=b, mode=m, submode=sub, hands=hands,
                             share_left_only=float(np.mean(lh & ~rh)), share_right_only=float(np.mean(rh & ~lh)),
                             share_both=both, **{k: v for k, v in st.items() if k != "rise"}))

    nohand = seq.mv & ~seq.hand & ~in_hand_span
    artifact = nohand & seq.artifact
    for a, b in runs(artifact, 0):
        frames = np.arange(a, b)
        st = seq.segment_stats(a, b)
        mode[frames] = code["mode"]["gt_artifact"]
        assign_support(frames, st["rise"])
        seg_index[frames] = len(segments)
        segments.append(dict(kind="nohand", start=a, end=b, mode="gt_artifact", submode="-", hands="-",
                             share_left_only=0.0, share_right_only=0.0, share_both=0.0,
                             **{k: v for k, v in st.items() if k != "rise"}))
    hand_idx = np.flatnonzero(seq.hand)
    for a, b in runs(nohand & ~artifact, MAX_GAP):
        span = np.arange(a, b)
        frames = span[(nohand & ~artifact)[a:b]]
        st = seq.segment_stats(a, b)
        if hand_idx.size:
            before = hand_idx[hand_idx < a]
            after = hand_idx[hand_idx >= b]
            gaps = ([a - 1 - int(before[-1])] if before.size else []) + ([int(after[0]) - b] if after.size else [])
            gap_to_hand = min(gaps) if gaps else 10 ** 6
        else:
            gap_to_hand = 10 ** 6
        m = classify_nohand_run(st, b - a, gap_to_hand)
        mode[frames] = code["mode"][m]
        assign_support(frames, st["rise"][frames - a])
        seg_index[frames] = len(segments)
        segments.append(dict(kind="nohand", start=a, end=b, mode=m, submode="-", hands="-",
                             share_left_only=0.0, share_right_only=0.0, share_both=0.0,
                             gap_to_hand_f=int(min(gap_to_hand, 10 ** 6)),
                             **{k: v for k, v in st.items() if k != "rise"}))
    assert (mode >= 0).all(), f"{seq.stem}: unlabelled frames"
    static_mode = mode == code["mode"]["static"]
    assert np.array_equal(static_mode, seq.static), f"{seq.stem}: static mode != static frame type"

    # Contact phase relative to hand-contact segments.
    phase = np.full(T, code["phase"]["idle"], dtype=np.int8)
    best = np.full(T, 10 ** 6)
    for a, b in hand_spans:
        for t in range(max(0, a - TRANSITION_F), a):
            if a - t < best[t] and not in_hand_span[t]:
                best[t], phase[t] = a - t, code["phase"]["approach"]
        for t in range(b, min(T, b + TRANSITION_F)):
            if t - b + 1 < best[t] and not in_hand_span[t]:
                best[t], phase[t] = t - b + 1, code["phase"]["post_release"]
        for t in range(a, b):
            d_on, d_off = t - a, b - 1 - t
            if d_on < TRANSITION_F and d_on <= d_off:
                phase[t] = code["phase"]["onset"]
            elif d_off < TRANSITION_F:
                phase[t] = code["phase"]["release"]
            else:
                phase[t] = code["phase"]["hold"]

    frames = dict(ftype=ftype, mode=mode, submode=submode, support=support, phase=phase,
                  fast_rot=seq.ang_speed > FAST_ROT_DEG_S, walking=seq.walking, seg=seg_index,
                  palm_dist_m=seq.d_palm.min(axis=1).astype(np.float16), published=seq.published)
    return frames, segments


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/13_interaction_mode_strata/partition")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    seg_rows, seq_rows, interval_rows = [], [], []
    census = {}
    for ds in args.datasets:
        t0 = time.time()
        files = sorted((ROOT / DATASETS[ds]).glob("*.pt"))
        meta = collections.defaultdict(list)
        per_frame = collections.defaultdict(list)
        ds_segments = []
        for path in files:
            seq = Sequence(path, ds)
            frames, segments = label_sequence(seq)
            offset = len(ds_segments)
            frames["seg"] = np.where(frames["seg"] >= 0, frames["seg"] + offset, -1).astype(np.int32)
            for key, value in frames.items():
                per_frame[key].append(value)
            for k, v in (("stem", seq.stem), ("seq_name", seq.seq_name), ("obj_name", seq.obj),
                         ("action", seq.action), ("weight", seq.weight), ("num_frames", seq.T),
                         ("num_published", seq.T - LOOKAHEAD_FRAMES)):
                meta[k].append(v)
            pub = seq.published
            for i, sg in enumerate(segments):
                n_pub = int(pub[sg["start"]:sg["end"]].sum())
                ds_segments.append(dict(dataset=ds, seg=offset + i, stem=seq.stem, seq_name=seq.seq_name,
                                        obj=seq.obj, action=seq.action, n_frames=sg["end"] - sg["start"],
                                        n_published=n_pub, **sg))
            # Human-readable listing: maximal runs of each frame type and each motion mode.
            for kind, table in (("ftype", FTYPES), ("mode", MODES)):
                values = frames[kind]
                change = np.flatnonzero(np.diff(values)) + 1
                starts = np.concatenate([[0], change])
                ends = np.concatenate([change, [seq.T]])
                for a, b in zip(starts, ends):
                    interval_rows.append(dict(
                        dataset=ds, stem=seq.stem, seq_name=seq.seq_name, obj=seq.obj, action=seq.action,
                        label_kind=kind, label=table[int(values[a])],
                        submode=SUBMODES[int(frames["submode"][a])] if kind == "mode" else "",
                        seg=int(frames["seg"][a]) if kind == "mode" else "",
                        start=int(a), end=int(b), n_frames=int(b - a), n_published=int(pub[a:b].sum())))
            row = dict(dataset=ds, stem=seq.stem, seq_name=seq.seq_name, obj=seq.obj, action=seq.action,
                       weight=seq.weight, T=seq.T, published=int(pub.sum()))
            for i, name in enumerate(FTYPES):
                row["ft_" + name] = int(((frames["ftype"] == i) & pub).sum())
            for i, name in enumerate(MODES):
                row["m_" + name] = int(((frames["mode"] == i) & pub).sum())
            seq_rows.append(row)
        lengths = np.asarray(meta["num_frames"], dtype=np.int64)
        payload = {k: np.asarray(v) for k, v in meta.items()}
        payload["offsets"] = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        for key, chunks in per_frame.items():
            payload[key] = np.concatenate(chunks)
        payload["codes"] = np.asarray(json.dumps({k: list(v) for k, v in CODE_TABLES.items()}))
        payload["meta"] = np.asarray(json.dumps(dict(
            dataset=ds, data_dir=DATASETS[ds], lookahead_frames=LOOKAHEAD_FRAMES,
            frame_index="frame i of the .pt file; the online evaluator publishes [0, T-10)",
            created=time.strftime("%Y-%m-%d %H:%M:%S"), script="scripts/b4_modes/make_interaction_partition.py")))
        np.savez_compressed(args.out / f"{ds}.npz", **payload)
        seg_rows.extend(ds_segments)

        pub = payload["published"]
        c = dict(sequences=len(files), published_frames=int(pub.sum()), ftype={}, mode={}, mode_segments={},
                 mode_sequences={}, submode_segments={})
        for i, name in enumerate(FTYPES):
            m = (payload["ftype"] == i) & pub
            c["ftype"][name] = dict(frames=int(m.sum()),
                                    sequences=int(sum(1 for r in seq_rows if r["dataset"] == ds and r["ft_" + name])))
        for i, name in enumerate(MODES):
            m = (payload["mode"] == i) & pub
            c["mode"][name] = int(m.sum())
            c["mode_sequences"][name] = int(sum(1 for r in seq_rows if r["dataset"] == ds and r["m_" + name]))
            c["mode_segments"][name] = int(sum(1 for s in ds_segments if s["mode"] == name and s["n_published"]))
        for s in ds_segments:
            if s["submode"] != "-" and s["n_published"]:
                key = f"{s['mode']}/{s['submode']}"
                c["submode_segments"][key] = c["submode_segments"].get(key, 0) + 1
        census[ds] = c
        print(f"[B4] {ds}: {len(files)} sequences, {int(pub.sum())} published frames, "
              f"{len(ds_segments)} segments, {time.time() - t0:.0f} s", flush=True)

    seg_fields = ["dataset", "seg", "stem", "seq_name", "obj", "action", "kind", "start", "end", "n_frames",
                  "n_published", "mode", "submode", "hands", "share_left_only", "share_right_only", "share_both",
                  "support_m", "support_source", "rise_p90", "lifted_share", "on_support_share", "excursion_m",
                  "path_m", "tilt_max_deg", "yaw_max_deg", "fast_rot_share", "root_travel_lifted_m",
                  "root_travel_m", "seated_share", "torso_near_share", "foot_near_share", "palm_near_share",
                  "palm_dist_median_m", "coupled_share", "push_direction", "gap_to_hand_f"]
    tag = "_".join(args.datasets) if set(args.datasets) != set(DATASETS) else ""
    suffix = f"_{tag}" if tag else ""
    with open(args.out / f"segments{suffix}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=seg_fields, extrasaction="ignore")
        w.writeheader()
        for r in seg_rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(args.out / f"sequences{suffix}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(seq_rows[0].keys()))
        w.writeheader()
        w.writerows(seq_rows)
    with open(args.out / f"intervals{suffix}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(interval_rows[0].keys()))
        w.writeheader()
        w.writerows(interval_rows)
    (args.out / f"census{suffix}.json").write_text(json.dumps(census, indent=1))
    print(f"[B4] wrote {args.out}")


if __name__ == "__main__":
    main()
