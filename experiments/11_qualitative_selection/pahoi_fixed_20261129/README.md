# Qualitative comparison candidate selection

CPU-only selection from existing paper-row errors. No rendering, inference, training, network or GPU use. All distances are **cm**. These are metric-screened candidates, not visually inspected final figure panels.

## Reproduce

```bash
/home/l/anaconda3/envs/SAGE/bin/python -I /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/scripts/qual_select/select_candidates.py --repo /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI --output-dir experiments/11_qualitative_selection_reproduction --datasets pahoi --frames-root outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/main --ours-run 'full/{dataset}' --imuhoi-run 'imuhoi/{dataset}' --ours-reference 'outputs/pahoifix_20261120/evals/main/full/{dataset}/eval.json' --imuhoi-reference 'outputs/pahoifix_20261120/evals/main/imuhoi/{dataset}/eval.json' --check-paper-tables
```

The command above uses defaults. Exact settings for this run (pass changed values as CLI flags when reproducing a non-default run):

```json
{
  "check_paper_tables": true,
  "diversity_penalty": 0.5,
  "fps": 30,
  "frames_root": "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/main",
  "imuhoi_reference": "outputs/pahoifix_20261120/evals/main/imuhoi/{dataset}/eval.json",
  "imuhoi_run": "imuhoi/{dataset}",
  "keyframes": 5,
  "max_ours_hoi_cm": 12,
  "max_ours_obj_cm": 20,
  "max_ours_root_cm": 15,
  "metric_atol": 0.0001,
  "min_hoi_gap_cm": 5,
  "min_obj_gap_cm": 5,
  "min_ratio": 1.5,
  "min_run_seconds": 2,
  "min_start_frame": 70,
  "no_single_hand_fallback": false,
  "ours_reference": "outputs/pahoifix_20261120/evals/main/full/{dataset}/eval.json",
  "ours_run": "full/{dataset}",
  "root_quantile": 0.75,
  "top_k": 5,
  "window_seconds": [
    2,
    3,
    4,
    5
  ]
}
```

Only `candidates.csv` and this README are written. The script refuses to overwrite either existing file. Python/NumPy suffices; no project modules or torch are imported.

## Definitions verified in the evaluator

- `hoi_rel_err_cm[t,h] = 100 * norm((pred_object - pred_palm_h) - (GT_object - GT_palm_h))`. Palms are SMPL-24 anchors **22/23**, not wrists. `eval_IMUHOI.py:926-944,979-1009`; `utils/human_pose.py:163-174`.
- `hand_err_cm[t,h] = 100 * norm(pred_palm_h - GT_palm_h)`: **global palm position** error. This is not the hand-object error; common global translation can cancel in relative HOI. Both hand arrays are finite and stored on **every frame**, including non-contact frames. They are not zeroed or NaN-masked off contact (`eval_IMUHOI.py:995-1009`).
- Published contact-palm sequence HOI is the mean of `left_error[left_GT_contact]` concatenated with `right_error[right_GT_contact]`; a bimanual frame contributes **two** observations, single-hand contributes **one**, no-contact contributes **zero**. A sequence without either-hand contact is NaN, excluded from the macro mean. Dataset HOI is the equal-weight mean of finite sequence HOIs, not a pooled-frame mean (`utils/hoi_metrics.py:113-141,79-86`). It is NOT the separate egoimu/root-at-no-contact protocol.
- Sequence object error is the mean global object translation error over **all frames**. Dataset object error is the equal-weight mean of sequence means. NPZ sequence values and aggregate metrics were re-derived and checked.
- Window/all-bimanual HOI uses exactly those same contact observations on the chosen subset; object and root use frame means. `*_all_bimanual_cm` always refers to every both-contact frame of that sequence, even for fallback rows. `*_all_scored_cm` refers to all frames of that row's contact mode. Single-hand fallback HOI includes **only the contacting hand**, not the deliberately different two-hands-on-single-hand-frame ablation metric in `utils/hoi_metrics.py:89-109`.
- `root_err_cm` is `100 * norm(root_trans_pred - GT_trans)` (`eval_IMUHOI.py:665-674,995`), not MPJPE. The CSV also reports global palm error for the window as a useful independent body-alignment check.
- Frames are **zero-based indices into the full published sequence**, not seconds, CSR global offsets, or post-warmup-cropped indices. Window start and end are both **inclusive**. Five keyframes are uniformly spaced inside each window; they have not been visually inspected.

## Selection and ranking (predeclared, identical across datasets)

1. A meaningful bimanual sequence has at least one uninterrupted both-GT-contact run >= 2 s (60 frames at 30 fps). No gap closing or contact-label smoothing. Eligibility counts include the complete sequence; scored windows start at frame >= 70 to exclude warmup/history.
2. Exhaustively scan every start frame for lengths [2, 3, 4, 5] seconds, entirely inside uninterrupted contact runs. First choose each sequence's highest scoring valid window. The global best window can be 2 s; longer windows are not artificially favored.
3. Good-in-absolute-terms gates: our window HOI <= dataset median of per-bimanual-frame mean hand HOI and <= 12; object <= dataset bimanual-frame object median and <= 20; root <= dataset bimanual-frame 0.75 quantile and <= 15. These dataset distributions pool frames, not equally weighted sequences (long sequences have more weight). Reported per-dataset thresholds expose that choice. Gates are on window **means**, not worst frames.
4. Both HOI and object gaps (IMUHOI minus ours) >= 5 / 5 cm, respectively, and IMUHOI/ours >= 1.5 for both. Raw score is the harmonic mean of the two positive gaps. It cannot trade our poor absolute quality for an arbitrarily large opponent error.
5. Greedy diversity-aware ranking: adjusted score = raw score / (1 + 0.5 * number of previously selected sequences of the same object). Stable ties use sequence identifier. Objects come from `records.json.obj_name`; action diversity is not invented when unavailable. At most one row per sequence.
6. If fewer than 5 bimanual sequences pass **all** gates, retain them first, then fill from uninterrupted exactly-one-hand-contact runs using that dataset's single-hand medians/quantile with identical absolute/gap caps. Every such row is explicitly `fallback=True`. No duplicate sequence and no arbitrary threshold relaxation. A fallback run may change which hand contacts, but always has exactly one contacting hand.

## Paper-row and sequence alignment audit

Explicit post-fix sources (added 2026-11-29). Per-frame errors, `eval.json` and `records.json` of **ours** are read from `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/main/full/{dataset}` and of **IMUHOI** from `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/main/imuhoi/{dataset}`; the references are `outputs/pahoifix_20261120/evals/main/full/{dataset}/eval.json` and `outputs/pahoifix_20261120/evals/main/imuhoi/{dataset}/eval.json` (`{dataset}` substituted). Both runs and both references use the canonical float64 axis-angle conversion, so obj/HOI/root/MPJPE/MPJRE are all compared directly with the reference (absolute tolerance above), together with the online protocol fields. The same five metrics are also required to equal the IMUHOI++ and IMUHOI rows of `tab:sota_object_metrics` and `tab:sota_human_metrics` in the current `docs/latex.tex` to two decimals. All NPZ sequence names, frame counts, CSR offsets and GT contacts are required to be equal across the two methods, and every per-sequence object/contact-HOI mean is reconstructed from the frame series. Any failing dataset is stopped and omitted, never silently replaced.

## Rendering identifiers and baseline availability

- `seq_path` is the canonical test `.pt` input recorded by the evaluator, checked to exist. `seq_name` is the input filename stem (`dataset/dataset_IMUHOI.py:419-425`). In OMOMO and PAHOI, numeric stems are opaque: use `obj_name` for object diversity; do not infer actions from numbers.
- The baseline full JSON contains `per_sequence` rows keyed by exactly the same stem; match by name, **not list order** (baseline list order differs). Every selected baseline row is verified to have exactly **10 extra tail frames** compared with the NPZ. This is explained by RNN strict lookahead: `eval_batch_online.py:411-420` returns `[0, source_length-10)`, and `eval_IMUHOI.py:621-628` compares with the same GT prefix. No start offset is introduced; use the exact CSV frame indices for all methods. Per-baseline sequence-level object and contact-palm HOI (`Comparisons/common/metrics.py:144-187`) are included in CSV; these are **full-source-sequence** numbers including the extra tail, not window estimates or precisely equal-length RNN sequence comparisons, and did not affect ranking.
- Existing baseline predictions are `predictions_vis/<stem>.pt` with slash/backslash sanitized to underscore (`Comparisons/eval_comparison.py:674-705`). Payload includes `seq_name`, `local_rot`, `root_trans`, `joints`, `obj_trans` and their targets. Availability columns check real files; missing paths are blank, not fabricated. Full evaluations cover all sequences, whereas prediction caches cover only 24 per dataset (15 on IMHD). Missing files would require a separate later prediction-export step; this selection task does not run one.
- Existing `eval_vis_subset.json` is checked against full-evaluation checkpoint path/epoch, protocol, GlobalPose physics flags, and every subset sequence's obj/HOI scores (0.001 cm tolerance). It is provenance evidence, not a cryptographic guarantee that a `.pt` was never overwritten. The selection script does not deserialize prediction tensors.

## Caveats

This is deliberate best-case qualitative screening, not an unbiased quantitative benchmark. Metrics do not certify a good camera angle, a visible manipulation action, object orientation correctness, mesh penetration, plausible finger placement or visually separated poses. Bimanual contact alone may include resting on objects. Inspect GT motion and all methods together before committing the panel. Root/palm constraints reduce but cannot eliminate body-alignment concerns. Large IMUHOI drift is real within these rows, but may need a shared wide camera or an inset to show both methods fairly. No candidate is prioritized just because baseline predictions are already saved.

## pahoi

- Verified 113 identical sequences, counts, offsets and GT contact labels.
- Bimanual-eligible sequences (a contiguous >= 60-frame GT run): **47**. Total bimanual frames: 6692.
- Strict bimanual candidate sequences after all quality/gap gates: **14**; selected 5 bimanual + 0 single-hand fallback.
- Bimanual dataset thresholds (cm): `{"hoi_limit": 6.27876353263855, "hoi_median": 6.27876353263855, "obj_limit": 8.268754959106445, "obj_median": 8.268754959106445, "root_limit": 7.872250914573669, "root_quantile": 7.872250914573669}`.
- All per-sequence frame reconstructions, NPZ macro means and reference metric/protocol checks passed (absolute tolerance 0.0001 cm).
- ours_newfull: obj 8.40865354, HOI 6.89040152 cm; frames `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/main/full/pahoi/frames.npz`; reference `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/pahoifix_20261120/evals/main/full/pahoi/eval.json`
- ours_newfull: obj/HOI/MPJRE/MPJPE/root equal the current docs/latex.tex tables to two decimals (8.41 / 6.89 / 2.72 / 1.96 / 5.20).
- imuhoi3b: obj 19.70966106, HOI 21.55877787 cm; frames `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/main/imuhoi/pahoi/frames.npz`; reference `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/pahoifix_20261120/evals/main/imuhoi/pahoi/eval.json`
- imuhoi3b: obj/HOI/MPJRE/MPJPE/root equal the current docs/latex.tex tables to two decimals (19.71 / 21.56 / 2.72 / 1.96 / 6.23).

|Rank|Sequence / object|Contact|Window (inclusive)|HOI ours / IMUHOI|Object ours / IMUHOI|Root ours|Saved baseline predictions|
|---:|---|---|---|---:|---:|---:|---|
|1|`1_261` / empty bucket|bimanual|125–184|3.50 / 58.96|4.00 / 58.28|3.55|none|
|2|`1_196` / water dispenser|bimanual|96–185|6.27 / 56.22|6.24 / 57.81|7.59|none|
|3|`2_011` / milkbox|bimanual|93–152|2.98 / 52.87|4.97 / 51.94|5.70|none|
|4|`2_251` / luggage|bimanual|121–210|6.25 / 48.90|6.76 / 49.06|5.08|none|
|5|`2_064` / empty storage box|bimanual|97–156|5.26 / 38.89|3.99 / 33.72|6.88|none|

Baseline full evaluations contain per-sequence errors for every selected sequence with identical identifiers. Baseline length is always the RNN published length + 10: strict lookahead discards the RNN final 10 frames, so the same zero-based source-frame indices align directly. Full-sequence baseline scores include that extra tail. Prediction files only exist for a pre-existing visual subset; they did not affect ranking.

- dip18: 113 per-sequence records; 0/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- globalpose: 113 per-sequence records; 0/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- tip: 113 per-sequence records; 0/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- transpose: 113 per-sequence records; 0/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.