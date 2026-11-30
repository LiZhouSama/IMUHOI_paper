# Qualitative comparison candidate selection

> 2026-11-29: rebuilt on the current paper results (fixed online HP, fixed PAHOI corpus). See [`REBUILD_20261129.md`](REBUILD_20261129.md):
> PAHOI re-screened (`pahoi_fixed_20261129/`), IMUHOI++ / IMUHOI re-exported for all rows, 150 / 150 exports verified against the paper
> per-sequence errors, final figure `qualitative_overlay.{pdf,png}` (in `docs/latex.tex` as `fig:qualitative`, Sec. 5.2.3; upload the PDF to
> Overleaf `Figures/`). The two notes below describe the 11-17 outputs, which the rebuild supersedes.

> 2026-11-21: PAHOI object-alignment fix (see [`14`](../14_pahoi_object_alignment_fix/README.md)). The PAHOI candidates and numbers below were screened on the pre-fix corpus and models and are invalid. The PAHOI renders, overlays, predictions and verification files under `outputs/qualitative_20261117/`, and the three composite figures that contain a PAHOI panel (`overlay/figure_{best,first}_per_dataset`, `overlay/figure_all_candidates`), were moved out of the repository. Re-screen PAHOI on the fixed corpus and rebuild the composite before using it; the per-dataset renders of the other four datasets are unchanged.

> 2026-11-18: the candidates were screened on paper-row errors from before the online HP v_init fix (`experiments/12_hp_online_vinit_bug`). After the fix the IMUHOI++ errors drop by about 1 cm on OMOMO and change little elsewhere, so the ranking may shift slightly. Render any final panel with the fixed code (current `model/rnn/human_pose.py`); the overlay figure in `outputs/qualitative_20261117/overlay/` was rendered before the fix.

CPU-only selection from existing paper-row errors. No rendering, inference, training, network or GPU use. All distances are **cm**. These are metric-screened candidates, not visually inspected final figure panels.

## Reproduce

```bash
/home/l/anaconda3/envs/SAGE/bin/python -I /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/scripts/qual_select/select_candidates.py --repo /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI --output-dir experiments/11_qualitative_selection_reproduction --datasets omomo behave imhd pahoi hodome
```

The command above uses defaults. Exact settings for this run (pass changed values as CLI flags when reproducing a non-default run):

```json
{
  "diversity_penalty": 0.5,
  "fps": 30,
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

The source of current **ours** is `outputs/IMUHOI++/RNN_cano/paper_newfull_20261113/inputs/full_sources.json`, whose `original_files.reference.json` resolves the final `v2c_lg_static_biclose_s42` paper row. The `imuhoi++` rows in `experiments/01_all5_imuhoipp_vs_imuhoi3b/metrics.csv` are **obsolete old-full** rows and intentionally not used as the current ours reference. This is a version difference, not a mismatch in the requested frame caches. IMUHOI uses the **best** `imuhoi3b` rows of that CSV. All current NPZs' sequence names, frame counts, CSR offsets and GT contacts are required to be byte-for-byte equal across the two methods. All sequences' object/contact-HOI means are reconstructed; macro means and obj/HOI/root/MPJPE are compared to the corresponding authoritative references. **Historical MPJRE mismatch found and resolved:** the October IMUHOI reference JSONs use the old noncanonical axis-angle conversion, while the current drift JSONs use canonical float64 conversion. Current IMUHOI MPJRE is therefore checked against the current paper human table (`docs/latex.tex:804-809`, rounded to two decimals), not the obsolete October angular values. Exact old/current values are reported below. This affects angular metric bookkeeping only: object/HOI/root/MPJPE match the original reference exactly. Current ours MPJRE also matches its current reference. Any unresolved failing dataset is stopped and omitted, never silently replaced.

## Rendering identifiers and baseline availability

- `seq_path` is the canonical test `.pt` input recorded by the evaluator, checked to exist. `seq_name` is the input filename stem (`dataset/dataset_IMUHOI.py:419-425`). In OMOMO and PAHOI, numeric stems are opaque: use `obj_name` for object diversity; do not infer actions from numbers.
- The baseline full JSON contains `per_sequence` rows keyed by exactly the same stem; match by name, **not list order** (baseline list order differs). Every selected baseline row is verified to have exactly **10 extra tail frames** compared with the NPZ. This is explained by RNN strict lookahead: `eval_batch_online.py:411-420` returns `[0, source_length-10)`, and `eval_IMUHOI.py:621-628` compares with the same GT prefix. No start offset is introduced; use the exact CSV frame indices for all methods. Per-baseline sequence-level object and contact-palm HOI (`Comparisons/common/metrics.py:144-187`) are included in CSV; these are **full-source-sequence** numbers including the extra tail, not window estimates or precisely equal-length RNN sequence comparisons, and did not affect ranking.
- Existing baseline predictions are `predictions_vis/<stem>.pt` with slash/backslash sanitized to underscore (`Comparisons/eval_comparison.py:674-705`). Payload includes `seq_name`, `local_rot`, `root_trans`, `joints`, `obj_trans` and their targets. Availability columns check real files; missing paths are blank, not fabricated. Full evaluations cover all sequences, whereas prediction caches cover only 24 per dataset (15 on IMHD). Missing files would require a separate later prediction-export step; this selection task does not run one.
- Existing `eval_vis_subset.json` is checked against full-evaluation checkpoint path/epoch, protocol, GlobalPose physics flags, and every subset sequence's obj/HOI scores (0.001 cm tolerance). It is provenance evidence, not a cryptographic guarantee that a `.pt` was never overwritten. The selection script does not deserialize prediction tensors.

## Caveats

This is deliberate best-case qualitative screening, not an unbiased quantitative benchmark. Metrics do not certify a good camera angle, a visible manipulation action, object orientation correctness, mesh penetration, plausible finger placement or visually separated poses. Bimanual contact alone may include resting on objects. Inspect GT motion and all methods together before committing the panel. Root/palm constraints reduce but cannot eliminate body-alignment concerns. Large IMUHOI drift is real within these rows, but may need a shared wide camera or an inset to show both methods fairly. No candidate is prioritized just because baseline predictions are already saved.

## omomo

- Verified 1173 identical sequences, counts, offsets and GT contact labels.
- Bimanual-eligible sequences (a contiguous >= 60-frame GT run): **571**. Total bimanual frames: 74617.
- Strict bimanual candidate sequences after all quality/gap gates: **37**; selected 5 bimanual + 0 single-hand fallback.
- Bimanual dataset thresholds (cm): `{"hoi_limit": 8.361690521240234, "hoi_median": 8.361690521240234, "obj_limit": 11.534444808959961, "obj_median": 11.534444808959961, "root_limit": 8.596075057983398, "root_quantile": 8.596075057983398}`.
- All per-sequence frame reconstructions, NPZ macro means and reference metric/protocol checks passed (absolute tolerance 0.0001 cm).
- ours_newfull: obj 12.58085231, HOI 9.30728984 cm; reference `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/omomo/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/eval_omomo_final.json`
- Historical IMUHOI MPJRE JSON 5.33968864 deg differs from current 4.52700396; current paper docs/latex.tex:804-809 reports 4.53. This is the documented axis-angle conversion correction, not a trajectory/HOI mismatch.
- imuhoi3b: obj 17.83741699, HOI 15.04002199 cm; reference `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/imuhoi3b_20261012_omomo_unified/vc_imuhoi_ot_3branch/eval_omomo_best.json`

|Rank|Sequence / object|Contact|Window (inclusive)|HOI ours / IMUHOI|Object ours / IMUHOI|Root ours|Saved baseline predictions|
|---:|---|---|---|---:|---:|---:|---|
|1|`3590` / smallbox|bimanual|131–190|7.65 / 31.38|6.58 / 29.74|2.03|none|
|2|`991` / largebox|bimanual|115–204|7.45 / 26.93|6.92 / 27.48|5.58|none|
|3|`565` / clothesstand|bimanual|73–132|7.28 / 25.51|10.49 / 30.44|5.68|none|
|4|`653` / monitor|bimanual|106–165|6.67 / 25.27|9.53 / 27.50|5.44|none|
|5|`5730` / smalltable|bimanual|122–181|8.35 / 22.69|9.88 / 27.14|6.31|none|

Baseline full evaluations contain per-sequence errors for every selected sequence with identical identifiers. Baseline length is always the RNN published length + 10: strict lookahead discards the RNN final 10 frames, so the same zero-based source-frame indices align directly. Full-sequence baseline scores include that extra tail. Prediction files only exist for a pre-existing visual subset; they did not affect ranking.

- dip18: 1173 per-sequence records; 0/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- globalpose: 1173 per-sequence records; 0/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- tip: 1173 per-sequence records; 0/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- transpose: 1173 per-sequence records; 0/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.

## behave

- Verified 59 identical sequences, counts, offsets and GT contact labels.
- Bimanual-eligible sequences (a contiguous >= 60-frame GT run): **45**. Total bimanual frames: 26964.
- Strict bimanual candidate sequences after all quality/gap gates: **29**; selected 5 bimanual + 0 single-hand fallback.
- Bimanual dataset thresholds (cm): `{"hoi_limit": 12, "hoi_median": 12.899567127227783, "obj_limit": 20, "obj_median": 20.786670684814453, "root_limit": 15, "root_quantile": 21.22424077987671}`.
- All per-sequence frame reconstructions, NPZ macro means and reference metric/protocol checks passed (absolute tolerance 0.0001 cm).
- ours_newfull: obj 21.59797603, HOI 16.63351002 cm; reference `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/behave/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/eval_behave_final.json`
- Historical IMUHOI MPJRE JSON 7.42165043 deg differs from current 6.48636301; current paper docs/latex.tex:804-809 reports 6.49. This is the documented axis-angle conversion correction, not a trajectory/HOI mismatch.
- imuhoi3b: obj 95.45479462, HOI 79.90333410 cm; reference `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/imuhoi3b_20261008_behave/vc_imuhoi_ot_3branch/eval_behave_best.json`

|Rank|Sequence / object|Contact|Window (inclusive)|HOI ours / IMUHOI|Object ours / IMUHOI|Root ours|Saved baseline predictions|
|---:|---|---|---|---:|---:|---:|---|
|1|`Date06_Sub07_boxtiny` / boxtiny|bimanual|567–626|10.87 / 163.85|13.11 / 156.98|14.50|none|
|2|`Date06_Sub07_tablesmall_move` / tablesmall|bimanual|963–1022|7.72 / 117.22|15.63 / 157.50|11.09|none|
|3|`Date02_Sub02_yogaball_sit` / yogaball|bimanual|570–659|11.99 / 119.42|6.26 / 130.44|9.29|dip18, globalpose, tip, transpose|
|4|`Date01_Sub01_boxlarge_hand` / boxlarge|bimanual|70–129|7.41 / 99.81|8.87 / 100.88|10.50|dip18, globalpose, tip, transpose|
|5|`Date05_Sub05_chairblack` / chairblack|bimanual|1824–1883|8.40 / 74.26|15.52 / 123.78|14.99|none|

Baseline full evaluations contain per-sequence errors for every selected sequence with identical identifiers. Baseline length is always the RNN published length + 10: strict lookahead discards the RNN final 10 frames, so the same zero-based source-frame indices align directly. Full-sequence baseline scores include that extra tail. Prediction files only exist for a pre-existing visual subset; they did not affect ranking.

- dip18: 59 per-sequence records; 2/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- globalpose: 59 per-sequence records; 2/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- tip: 59 per-sequence records; 2/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- transpose: 59 per-sequence records; 2/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.

## imhd

- Verified 15 identical sequences, counts, offsets and GT contact labels.
- Bimanual-eligible sequences (a contiguous >= 60-frame GT run): **9**. Total bimanual frames: 11803.
- Strict bimanual candidate sequences after all quality/gap gates: **6**; selected 5 bimanual + 0 single-hand fallback.
- Bimanual dataset thresholds (cm): `{"hoi_limit": 9.936685562133789, "hoi_median": 9.936685562133789, "obj_limit": 16.12900161743164, "obj_median": 16.12900161743164, "root_limit": 15, "root_quantile": 25.427836418151855}`.
- All per-sequence frame reconstructions, NPZ macro means and reference metric/protocol checks passed (absolute tolerance 0.0001 cm).
- ours_newfull: obj 32.10725884, HOI 16.52569229 cm; reference `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/imhd/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/eval_imhd_final.json`
- Historical IMUHOI MPJRE JSON 8.87073126 deg differs from current 6.94425869; current paper docs/latex.tex:804-809 reports 6.94. This is the documented axis-angle conversion correction, not a trajectory/HOI mismatch.
- imuhoi3b: obj 103.23975523, HOI 97.49208430 cm; reference `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/imhd/imuhoi3b/vc_imuhoi_ot_3branch/eval_imhd_best.json`

|Rank|Sequence / object|Contact|Window (inclusive)|HOI ours / IMUHOI|Object ours / IMUHOI|Root ours|Saved baseline predictions|
|---:|---|---|---|---:|---:|---:|---|
|1|`20230827__20230827_zhaochf_bat__bat_twohands_swing1` / bat|bimanual|626–685|7.31 / 74.80|14.93 / 86.17|8.93|dip18, globalpose, tip, transpose|
|2|`20230901__20230901_songzn_suitcase__suitcase_twohands_carry` / suitcase|bimanual|412–471|9.84 / 77.37|15.85 / 75.21|7.95|dip18, globalpose, tip, transpose|
|3|`20230825__20230825_songzn_bat__bat_holdhead_hit` / bat|bimanual|1623–1682|5.16 / 60.94|4.63 / 63.01|4.97|dip18, globalpose, tip, transpose|
|4|`20231015__20231015_zhaochf_pan__freestyle1` / pan|bimanual|201–260|8.12 / 33.69|7.70 / 32.55|3.64|dip18, globalpose, tip, transpose|
|5|`20230827__20230827_yuzhm_bat__bat_rub` / bat|bimanual|316–405|9.58 / 51.52|10.22 / 44.20|4.47|dip18, globalpose, tip, transpose|

Baseline full evaluations contain per-sequence errors for every selected sequence with identical identifiers. Baseline length is always the RNN published length + 10: strict lookahead discards the RNN final 10 frames, so the same zero-based source-frame indices align directly. Full-sequence baseline scores include that extra tail. Prediction files only exist for a pre-existing visual subset; they did not affect ranking.

- dip18: 15 per-sequence records; 5/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- globalpose: 15 per-sequence records; 5/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- tip: 15 per-sequence records; 5/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- transpose: 15 per-sequence records; 5/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.

## pahoi

- Verified 113 identical sequences, counts, offsets and GT contact labels.
- Bimanual-eligible sequences (a contiguous >= 60-frame GT run): **48**. Total bimanual frames: 6887.
- Strict bimanual candidate sequences after all quality/gap gates: **9**; selected 5 bimanual + 0 single-hand fallback.
- Bimanual dataset thresholds (cm): `{"hoi_limit": 6.077319622039795, "hoi_median": 6.077319622039795, "obj_limit": 8.086648941040039, "obj_median": 8.086648941040039, "root_limit": 7.390303611755371, "root_quantile": 7.390303611755371}`.
- All per-sequence frame reconstructions, NPZ macro means and reference metric/protocol checks passed (absolute tolerance 0.0001 cm).
- ours_newfull: obj 9.17555097, HOI 7.08296855 cm; reference `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/pahoi/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/eval_pahoi_final.json`
- Historical IMUHOI MPJRE JSON 3.69042370 deg differs from current 2.83584074; current paper docs/latex.tex:804-809 reports 2.84. This is the documented axis-angle conversion correction, not a trajectory/HOI mismatch.
- imuhoi3b: obj 12.72190583, HOI 11.01656041 cm; reference `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/imuhoi3b/vc_imuhoi_ot_3branch/eval_pahoi_best.json`

|Rank|Sequence / object|Contact|Window (inclusive)|HOI ours / IMUHOI|Object ours / IMUHOI|Root ours|Saved baseline predictions|
|---:|---|---|---|---:|---:|---:|---|
|1|`2_269` / bucket|bimanual|109–168|4.55 / 22.12|8.05 / 24.44|5.10|none|
|2|`2_011` / milkbox|bimanual|93–152|4.09 / 16.25|4.35 / 20.10|5.38|none|
|3|`1_066` / empty storage box|bimanual|70–129|3.04 / 17.47|4.38 / 12.80|5.19|dip18, globalpose, tip, transpose|
|4|`1_261` / empty bucket|bimanual|113–172|2.63 / 11.71|5.88 / 16.32|5.18|none|
|5|`1_196` / water dispenser|bimanual|70–129|5.46 / 12.96|6.50 / 17.18|5.84|none|

Baseline full evaluations contain per-sequence errors for every selected sequence with identical identifiers. Baseline length is always the RNN published length + 10: strict lookahead discards the RNN final 10 frames, so the same zero-based source-frame indices align directly. Full-sequence baseline scores include that extra tail. Prediction files only exist for a pre-existing visual subset; they did not affect ranking.

- dip18: 113 per-sequence records; 1/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- globalpose: 113 per-sequence records; 1/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- tip: 113 per-sequence records; 1/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- transpose: 113 per-sequence records; 1/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.

## hodome

- Verified 36 identical sequences, counts, offsets and GT contact labels.
- Bimanual-eligible sequences (a contiguous >= 60-frame GT run): **35**. Total bimanual frames: 30809.
- Strict bimanual candidate sequences after all quality/gap gates: **17**; selected 5 bimanual + 0 single-hand fallback.
- Bimanual dataset thresholds (cm): `{"hoi_limit": 12, "hoi_median": 12.305590629577637, "obj_limit": 20, "obj_median": 23.281536102294922, "root_limit": 15, "root_quantile": 25.91482925415039}`.
- All per-sequence frame reconstructions, NPZ macro means and reference metric/protocol checks passed (absolute tolerance 0.0001 cm).
- ours_newfull: obj 24.78998120, HOI 16.66699284 cm; reference `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/hodome/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/eval_hodome_final.json`
- Historical IMUHOI MPJRE JSON 7.29748938 deg differs from current 5.88541965; current paper docs/latex.tex:804-809 reports 5.89. This is the documented axis-angle conversion correction, not a trajectory/HOI mismatch.
- imuhoi3b: obj 81.23725537, HOI 58.91058462 cm; reference `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/imuhoi3b/vc_imuhoi_ot_3branch/eval_hodome_best.json`

|Rank|Sequence / object|Contact|Window (inclusive)|HOI ours / IMUHOI|Object ours / IMUHOI|Root ours|Saved baseline predictions|
|---:|---|---|---|---:|---:|---:|---|
|1|`subject02_keyboard` / keyboard|bimanual|322–381|6.56 / 89.98|5.57 / 101.70|4.49|dip18, globalpose, tip, transpose|
|2|`subject07_flower` / flower|bimanual|509–568|11.99 / 93.59|7.09 / 97.31|11.79|dip18, globalpose, tip, transpose|
|3|`subject02_table` / table|bimanual|1421–1480|11.58 / 97.10|12.62 / 74.77|10.84|dip18, globalpose, tip, transpose|
|4|`subject02_box` / box|bimanual|773–832|11.86 / 71.23|9.24 / 87.20|5.46|dip18, globalpose, tip, transpose|
|5|`subject03_pan` / pan|bimanual|369–428|11.99 / 76.92|18.62 / 74.73|14.95|dip18, globalpose, tip, transpose|

Baseline full evaluations contain per-sequence errors for every selected sequence with identical identifiers. Baseline length is always the RNN published length + 10: strict lookahead discards the RNN final 10 frames, so the same zero-based source-frame indices align directly. Full-sequence baseline scores include that extra tail. Prediction files only exist for a pre-existing visual subset; they did not affect ranking.

- dip18: 36 per-sequence records; 5/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- globalpose: 36 per-sequence records; 5/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- tip: 36 per-sequence records; 5/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
- transpose: 36 per-sequence records; 5/5 selected prediction files; subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm.
