"""Shared definitions of the pose-encoding analysis (paper Sec. "Analysis of Interaction Pose Encoding").

Question: does the VC pose encoding b_t, which reads only the reconstructed body motion, arrange frames by the
interaction state (which hand moves the object, contact phase), and is that arrangement learned?

Frames: published frames of the sliding window (t >= 60; the first block is published by the warm-up pass, which sees
more than the 10-frame lookahead).  Labels: GT interaction partition of experiments/13 (``scripts/b4_modes``).
Representations (all taken from the same forward pass of the paper main-table pipeline):
    b      pose encoding b_t (128-d boundary features)
    in     encoder input: the normalized HP pose stream (pose, joint velocities / accelerations, root velocity)
    rand   b_t of freshly initialised copies of the VC (untrained encoder, seeds 0..4)
    pose   HP joint positions in the pelvis heading frame (posture only, no dynamics, no temporal context)
Separability: balanced accuracy of a k-NN vote among frames of OTHER subjects in standardized PCA-32 space
(primary), and of a linear probe with subject-grouped folds (secondary).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/b4_modes"))

DUMP = ROOT / "outputs/IMUHOI++/RNN_cano/pose_encoding_20261122"
CACHE = DUMP / "cache"
EXP = ROOT / "experiments/15_pose_encoding_map"

# Paper order and spelling (Table "sota_object_metrics").
DATASETS = {"omomo": "OMOMO", "imhd": "IMHD", "behave": "BEHAVE", "hodome": "HODOME", "pahoi": "PAHOI"}
WARMUP = 60
N_RANDOM = 5
RAND_KEYS = tuple(f"rand_b_s{seed}" for seed in range(N_RANDOM))
FEATURES = {"b": "feat_b", "in": "feat_in", "grp": "feat_grp", "hc": "feat_hc", "om": "feat_om",
            **{f"rand{seed}": key for seed, key in enumerate(RAND_KEYS)}}
REP_LABELS = {"pose": "posture only", "in": "encoder input", "rand": "untrained encoder", "b": "pose encoding"}

CONFIG = ("no contact", "left hand", "right hand", "both hands")
# B4 phase codes: idle, approach (15 f before an onset), onset (first 15 f), hold, release (last 15 f), post_release.
PHASE = ("idle", "approach", "onset", "hold", "release", "post-release")
MODES = ("lift_carry", "push_drag", "tilted_drag", "swing", "sit_ride")

PER_CLASS = 1500      # frames sampled per class
MIN_GAP = 5           # frames between two sampled frames of one class within a sequence
MIN_CLASS = 200       # a class needs this many sampled frames ...
MIN_CLASS_SEQS = 3    # ... from this many sequences
# Contact phases: a transition phase lasts 15 frames, so one event yields at most three frames MIN_GAP apart.
MIN_CLASS_PHASE = 100
PCA_DIM = 32
K_NEIGHBOURS = 15
N_BOOT = 1000

# Categorical colours: neutral grey for "no contact"; blue / orange / aqua are the three slots of the reference palette
# that pass the all-pairs colour-vision checks on a white surface (dataviz validator, scatter form).
CONFIG_COLORS = ("#96958f", "#2a78d6", "#eb6834", "#1baf7a")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def subject_of(name: str, ds: str) -> str:
    if ds == "omomo":
        return re.match(r"(sub\d+)", name).group(1)
    if ds == "behave":
        return re.match(r"Date\d+_(Sub\d+)", name).group(1)
    if ds == "imhd":
        return name.split("__")[1].split("_")[1]
    if ds == "pahoi":
        return name.split("_")[0]
    if ds == "hodome":
        return re.match(r"(subject\d+)", name).group(1)
    raise ValueError(ds)


def load_cache(ds: str) -> dict:
    with np.load(CACHE / f"{ds}.npz", allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["codes"] = json.loads(str(d["codes"]))
    return d


def label_sets(d: dict) -> dict:
    """name -> (per-frame labels with -1 = not used, class names)."""
    ftype = d["ftype"].astype(int)
    config = np.where(ftype <= 2, 0, ftype - 2)                 # static / no-hand motion -> no contact
    mode_names = d["codes"]["mode"]
    keep = [mode_names.index(m) for m in MODES]
    mode = np.where((ftype >= 3) & np.isin(d["mode"], keep), d["mode"].astype(int), -1)
    # Transition frames of contacts that are cut by the start or the end of the recording show no transition.
    phase = np.where(d["phase_cut"], -1, d["phase"].astype(int))
    return {"config": (config, list(CONFIG)), "phase": (phase, list(PHASE)), "mode": (mode, mode_names)}


def balanced_sample(labels, seq, t, rng, per_class=PER_CLASS, min_gap=MIN_GAP, min_class=MIN_CLASS):
    """Per class: up to ``per_class`` random frames, at least ``min_gap`` frames apart within a sequence.

    Classes whose sample holds fewer than ``min_class`` frames or comes from fewer than MIN_CLASS_SEQS sequences are
    dropped.  Returns (frame indices, kept class ids, dropped class ids, {class id: (frames, sequences) sampled})."""
    picks, kept, dropped, sizes = [], [], [], {}
    for c in np.unique(labels[labels >= 0]):
        cand = np.flatnonzero(labels == c)
        cand = cand[rng.permutation(len(cand))]
        taken, last = [], {}
        for j in cand:
            times = last.setdefault(int(seq[j]), [])
            if all(abs(int(t[j]) - u) >= min_gap for u in times):
                times.append(int(t[j]))
                taken.append(j)
                if len(taken) >= per_class:
                    break
        taken = np.array(taken, dtype=np.int64)
        sizes[int(c)] = (len(taken), len(np.unique(seq[taken])))
        if len(taken) >= min_class and len(np.unique(seq[taken])) >= MIN_CLASS_SEQS:
            picks.append(taken)
            kept.append(int(c))
        else:
            dropped.append(int(c))
    return (np.concatenate(picks) if picks else np.zeros(0, dtype=np.int64)), kept, dropped, sizes


def reduce(X: np.ndarray) -> np.ndarray:
    """Standardize, then PCA to at most PCA_DIM dimensions (the space of the k-NN vote and of the maps)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    X = StandardScaler().fit_transform(X.astype(np.float32))
    return PCA(n_components=min(PCA_DIM, X.shape[1]), random_state=0).fit_transform(X)


def knn_cross_group(Z, y, groups, k=K_NEIGHBOURS):
    """Class-balanced vote among the k nearest frames of other groups; returns per-frame predictions."""
    from sklearn.neighbors import NearestNeighbors

    n_cls = int(y.max()) + 1
    pred = np.empty_like(y)
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        _, nb = NearestNeighbors(n_neighbors=k).fit(Z[tr]).kneighbors(Z[te])
        votes = y[tr][nb]
        weight = 1.0 / np.bincount(y[tr], minlength=n_cls).clip(1)
        score = np.stack([(votes == c).sum(1) * weight[c] for c in range(n_cls)], axis=1)
        pred[te] = score.argmax(1)
    return pred


def probe_cross_group(X, y, groups, n_splits=5):
    """Linear probe (standardize, PCA-32, class-balanced logistic regression) with group-wise folds."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pred = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=min(n_splits, len(np.unique(groups)))).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), PCA(n_components=min(PCA_DIM, X.shape[1]), random_state=0),
                            LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
        pred[te] = clf.fit(X[tr], y[tr]).predict(X[te])
    return pred


def balanced_accuracy(correct, y) -> float:
    """Mean per-class recall; ``correct`` may be fractional (an average over several models)."""
    return float(np.mean([correct[y == c].mean() for c in np.unique(y)]))


def bootstrap(correct: dict, y, seq, pairs, n_boot=N_BOOT, seed=0) -> dict:
    """Sequence bootstrap of the balanced accuracy of every entry of ``correct`` and of the paired differences."""
    rng = np.random.default_rng(seed)
    seqs = np.unique(seq)
    rows = {s: np.flatnonzero(seq == s) for s in seqs}
    draws = {k: [] for k in correct}
    for _ in range(n_boot):
        pick = np.concatenate([rows[s] for s in rng.choice(seqs, len(seqs))])
        yy = y[pick]
        for k, c in correct.items():
            draws[k].append(balanced_accuracy(c[pick], yy))
    draws = {k: np.array(v) for k, v in draws.items()}
    out = {k: [float(v) for v in np.percentile(d, [2.5, 97.5])] for k, d in draws.items()}
    for a, b in pairs:
        out[f"{a}-{b}"] = [float(v) for v in np.percentile(draws[a] - draws[b], [2.5, 97.5])]
    return out
