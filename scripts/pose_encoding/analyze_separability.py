#!/usr/bin/env python3
"""Cross-subject separability of GT interaction labels in the pose encoding and its controls, five datasets.

    python scripts/pose_encoding/analyze_separability.py            # writes results/separability.{json,md}, samples.npz

Label sets: ``config`` (no contact / left / right / both, the state the VC predicts), ``phase`` (idle / approach /
onset / hold / release / post-release) and ``mode`` (motion mode of the hand-contact frames; a control: the encoder is
not trained on it).  See ``pe_common.py`` for the frames, the sampling and the two scores.  The untrained encoder is
scored for each of its five initialisations; the table gives their mean and range.  95 % CIs: bootstrap over sequences
(1000 resamples, paired for the differences).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pe_common as C  # noqa: E402

REPS = ("b", "in", "pose", *[f"rand{s}" for s in range(C.N_RANDOM)], "grp", "hc", "om")
MIN_CLASS = {"phase": C.MIN_CLASS_PHASE}


def analyze(ds: str, seed: int):
    d = C.load_cache(ds)
    subjects = np.unique(d["subjects"][d["seq"]], return_inverse=True)[1]
    rng = np.random.default_rng(seed)
    result, samples = {"subjects": int(subjects.max() + 1), "sequences": int(len(d["seq_names"])),
                       "frames": int(len(d["t"]))}, {}
    for name, (labels, names) in C.label_sets(d).items():
        idx, kept, dropped, sizes = C.balanced_sample(labels, d["seq"], d["t"], rng, min_class=MIN_CLASS.get(name, C.MIN_CLASS))
        entry = {"classes": [names[c] for c in kept], "dropped": [names[c] for c in dropped],
                 "n": [int((labels[idx] == c).sum()) for c in kept],
                 "sampled": {names[c]: list(map(int, size)) for c, size in sizes.items()}}   # frames, sequences
        if len(kept) < 2:
            result[name] = entry
            continue
        y = np.searchsorted(np.array(kept), labels[idx])
        groups, seq = subjects[idx], d["seq"][idx]
        samples[f"{ds}/{name}/idx"] = idx
        samples[f"{ds}/{name}/y"] = y.astype(np.int8)
        entry.update(chance=1.0 / len(kept), sequences=int(len(np.unique(seq))))
        knn_ok, probe_ok = {}, {}
        for rep in REPS:
            X = d[f"feat_{rep}"][idx].astype(np.float32)
            knn_ok[rep] = (C.knn_cross_group(C.reduce(X), y, groups) == y).astype(np.float64)
            probe_ok[rep] = (C.probe_cross_group(X, y, groups) == y).astype(np.float64)
        for ok in (knn_ok, probe_ok):
            ok["rand"] = np.mean([ok[f"rand{s}"] for s in range(C.N_RANDOM)], axis=0)   # mean over initialisations
        pairs = (("b", "in"), ("b", "rand"), ("b", "pose"))
        ci = C.bootstrap(knn_ok, y, seq, pairs)
        ci_probe = C.bootstrap(probe_ok, y, seq, pairs, n_boot=300)
        for rep in (*REPS, "rand"):
            entry[rep] = {"knn": C.balanced_accuracy(knn_ok[rep], y), "knn_ci": ci[rep],
                          "probe": C.balanced_accuracy(probe_ok[rep], y), "probe_ci": ci_probe[rep],
                          "knn_recall": [float(knn_ok[rep][y == c].mean()) for c in range(len(kept))]}
        seeds = [entry[f"rand{s}"]["knn"] for s in range(C.N_RANDOM)]
        entry["rand"]["knn_range"] = [min(seeds), max(seeds)]
        for a, b in pairs:
            entry[f"{a}-{b}"] = {"knn": entry[a]["knn"] - entry[b]["knn"], "knn_ci": ci[f"{a}-{b}"],
                                 "probe": entry[a]["probe"] - entry[b]["probe"], "probe_ci": ci_probe[f"{a}-{b}"]}
        result[name] = entry
        print(f"[{ds}] {name:6s} {'/'.join(entry['classes'])}: " + "  ".join(
            f"{rep} {entry[rep]['knn']:.3f}" for rep in ("b", "in", "rand", "pose", "hc"))
              + f"  b-in {entry['b-in']['knn']:+.3f} [{entry['b-in']['knn_ci'][0]:+.3f}, {entry['b-in']['knn_ci'][1]:+.3f}]", flush=True)
    return result, samples


def table(results: dict, name: str, title: str) -> list[str]:
    lines = [f"## {title}", "",
             "| dataset | classes (frames per class) | chance | pose encoding | encoder input | untrained encoder (range) | "
             "posture only | encoding - input [95 % CI] | encoding - untrained [95 % CI] | linear probe: encoding / input / untrained |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for ds, label in C.DATASETS.items():
        e = results[ds].get(name, {})
        if "b" not in e:
            lines.append(f"| {label} | fewer than two usable classes (dropped: {', '.join(e.get('dropped', []))}) | | | | | | | | |")
            continue
        dropped = "; dropped: " + ", ".join(f"{k} ({e['sampled'][k][0]})" for k in e["dropped"]) if e["dropped"] else ""
        r = e["rand"]
        lines.append(
            f"| {label} | {' / '.join(e['classes'])} ({', '.join(str(n) for n in e['n'])}{dropped}) | {e['chance']:.3f} | "
            f"{e['b']['knn']:.3f} | {e['in']['knn']:.3f} | {r['knn']:.3f} ({r['knn_range'][0]:.3f}-{r['knn_range'][1]:.3f}) | "
            f"{e['pose']['knn']:.3f} | {e['b-in']['knn']:+.3f} [{e['b-in']['knn_ci'][0]:+.3f}, {e['b-in']['knn_ci'][1]:+.3f}] | "
            f"{e['b-rand']['knn']:+.3f} [{e['b-rand']['knn_ci'][0]:+.3f}, {e['b-rand']['knn_ci'][1]:+.3f}] | "
            f"{e['b']['probe']:.3f} / {e['in']['probe']:.3f} / {r['probe']:.3f} |")
    return lines + [""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", default=list(C.DATASETS))
    ap.add_argument("--seed", type=int, default=0, help="sampling seed")
    args = ap.parse_args()
    out = C.EXP / "results"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "separability.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    samples_path = C.CACHE / "samples.npz"
    samples = dict(np.load(samples_path)) if samples_path.exists() else {}
    for ds in args.datasets:
        results[ds], new = analyze(ds, args.seed)
        samples = {**{k: v for k, v in samples.items() if not k.startswith(f"{ds}/")}, **new}
        path.write_text(json.dumps(results, indent=1))
        np.savez(samples_path, **samples)
    if all(ds in results for ds in C.DATASETS):
        lines = ["# Separability of GT interaction labels (cross-subject k-NN balanced accuracy)", "",
                 f"Sliding-window test frames, at most {C.PER_CLASS} frames per class (>= {C.MIN_GAP} frames apart within a "
                 f"sequence), standardized PCA-{C.PCA_DIM}, k = {C.K_NEIGHBOURS}, neighbours from other subjects only. "
                 f"A class needs {C.MIN_CLASS} sampled frames ({C.MIN_CLASS_PHASE} for the contact phases) from "
                 f"{C.MIN_CLASS_SEQS} sequences. Untrained encoder: mean over five initialisations.", ""]
        lines += table(results, "config", "Contact configuration (the state the VC predicts)")
        lines += table(results, "phase", "Contact phase")
        lines += table(results, "mode", "Motion mode of the hand-contact frames (control: not a training target)")
        (out / "separability.md").write_text("\n".join(lines))
        print("\n".join(lines))


if __name__ == "__main__":
    main()
