# Reference-style qualitative overlays

## Completed artifacts

Frozen predictions were read only. No re-export, metric re-verification, candidate edit, or EgoIMU edit was performed. New implementation: `scripts/qual_render/render_overlay.py`; selection notes: `scripts/qual_render/overlay_judgements.py`.

All 25 candidate rows have seven static method panels, a labeled `row.png` and `row.pdf`. Combined outputs:

- `outputs/qualitative_20261117/overlay/figure_all_candidates.{png,pdf}` (25 rows)
- `outputs/qualitative_20261117/overlay/figure_first_per_dataset.{png,pdf}` (rank-1 review)
- **`outputs/qualitative_20261117/overlay/figure_best_per_dataset.{png,pdf}`** (five visually selected rows)
- Individual panels: `overlay/<dataset>/<rank>_<seq>/<method>.png`; settings: `overlay.json`.

## Layout and rendering choices

- Default anchor `own_root`: subtract each method’s own root x/z at each keyframe from its body AND object; preserve y. Thus object-minus-palm geometry is unchanged. `gt_root` and `world` are available. This view intentionally removes accumulated horizontal global-body drift, unlike the earlier world-coordinate grid.
- Default four frames, uniformly subsampled from the five candidate keyframes, with exact frame IDs saved per row. `--num_keyframes 0` retains all supplied keyframes; `--keyframes` overrides the source list.
- Horizontal time spacing **0.85 m** (reference used 0.5 m; increased for distinct silhouettes). Shift axis is perpendicular to the horizontal camera direction; earlier is always screen-left.
- GT-facing direction is the mean root-rotated anatomical +Z direction projected onto the ground, with a common **15° front-oblique yaw** and **18° elevation**. Every method shares this direction.
- Default perspective FOV **35°**, panels **600×440**. Each panel applies the SAME bounds-fit formula to its own complete body/object content; displaced objects can make a panel smaller. `--shared_camera` uses common target/distance per row. No hand/object correction or method-specific pose tweak.
- Floor/background/materials from EgoIMU: background (0.5,0.5,0.5); untiled floor RGB (132,150,183)/255, ambient 0.30, diffuse 0.10; human ambient 0.26/diffuse 0.41; object ambient 0.24; front light strength 1.32; shadows enabled.
- One floor height per row: min(0, all methods’ minimum mesh y) minus 0.025 m. This prevents the floor hiding badly below-ground object predictions, but can make everybody appear above the floor in heavily drifted rows. No mesh height is changed. A first-render floor setter issue was corrected and all 25 rows regenerated; final IMHD suitcase view was reopened to confirm lower objects remain visible.
- Default column order matches reference plus ours before GT: DIP (GT root trans.), TIP, TransPose, GlobalPose, IMUHOI, IMUHOI++, GT. Method labels are below columns; the earlier→later arrow is under the GT panel in each row.

## Palette

Colors retain the reference palette; GlobalPose is yellow as in the image rather than the commented alternate gold settings. Ours is new **saturated teal**: human RGB (0.02,0.68,0.65), approximately **#05ADA6**, alpha 0.78; object RGB (0,0.34,0.32), approximately **#005752**, alpha 0.85.

| Method | Human RGB | Object RGB | Human/object alpha |
|---|---|---|---|
| DIP | 215,122,244 | 215,35,246 | 180/255,0.6 |
| TIP | 0.70,0.95,0.68 | 0.50,0.85,0.45 | 0.6,0.6 |
| TransPose | 0.45,0.72,0.95 | 0.20,0.52,0.90 | 0.6,0.6 |
| GlobalPose | 0.95,0.88,0.18 | 0.86,0.70,0.05 | 0.6,0.6 |
| IMUHOI | 246,153,19 | 255,82,0 | 0.6,0.6 |
| GT | 160,63,238 | 61,3,126 | 0.6,0.6 |

Integer RGB entries are divided by 255. `--palette-json` overrides any method’s human/object RGBA. The original palette is intentionally retained rather than recolored for categorical color-vision separation; labels provide redundant identification.

## Exact commands

```bash
/home/l/anaconda3/envs/SAGE/bin/python scripts/qual_render/render_overlay.py --export_png
/home/l/anaconda3/envs/SAGE/bin/python scripts/qual_render/render_overlay.py --interactive --datasets omomo --ranks 1
/home/l/anaconda3/envs/SAGE/bin/python scripts/qual_render/render_overlay.py --compose-only --picks omomo:1 behave:1 imhd:2 pahoi:1 hodome:3
# Examples of optional settings:
/home/l/anaconda3/envs/SAGE/bin/python scripts/qual_render/render_overlay.py --export_png --datasets behave --ranks 1 --anchor gt_root --shared_camera --num_keyframes 5
```

Exports overwrite only the new overlay output subtree. To regenerate the final picked composite after a full export, run the compose-only command. PDF files embed the rendered raster panels (not vector meshes).

## Visual selection: all 25 rows inspected with Read

The decisions below are visual judgments, not new quantitative evidence. Metrics are the unchanged candidate-window contact-palm HOI in cm; they support rather than determine the selection.

| Dataset | Rank / sequence | HOI ours / IMUHOI (cm) | Visual judgment |
|---|---|---:|---|
| omomo | 1 / `3590` | 7.65 / 31.38 | Selected: small box stays between ours/GT hands; IMUHOI box visibly drops below the hands, especially late; DIP is also detached while TIP/TransPose/GlobalPose remain recognizable. |
| omomo | 2 / `991` | 7.45 / 26.93 | Large box remains fairly close to hands for both ours and IMUHOI; ours resembles GT more, but the visual advantage is weaker than rank 1; baselines are plausible with offset boxes. |
| omomo | 3 / `565` | 7.28 / 25.51 | Clothesstand manipulation and shadows are readable, but the thin pole makes hand contact hard to judge; ours versus IMUHOI advantage is not compelling at row scale. |
| omomo | 4 / `653` | 6.67 / 25.27 | Monitor is lower for IMUHOI and nearer the hands for ours; moderate advantage, with monitor/body occlusion; DIP visibly displaces the monitor to the side. |
| omomo | 5 / `5730` | 8.35 / 22.69 | Smalltable motion gives more pose diversity; ours resembles GT but contact is partly hidden by tabletop/legs, while IMUHOI is only moderately displaced; DIP/TransPose show clear dropping. |
| behave | 1 / `Date06_Sub07_boxtiny` | 10.87 / 163.85 | Selected: box rises from chest to overhead in ours/GT, while IMUHOI remains detached sideways; this is the clearest dynamic bimanual story; TIP box floats overhead and DIP/TransPose below hands. |
| behave | 2 / `Date06_Sub07_tablesmall_move` | 7.72 / 117.22 | Strong alternative: ours/GT grasp table edges while IMUHOI table is near shoulder level; the action is static and table silhouettes repeat; DIP and GlobalPose have major displacements. |
| behave | 3 / `Date02_Sub02_yogaball_sit` | 11.99 / 119.42 | IMUHOI ball floats by the head versus ours/GT seated on the ball; striking error but this is sitting/support, not the requested clear two-hand grasp, so not selected. |
| behave | 4 / `Date01_Sub01_boxlarge_hand` | 7.41 / 99.81 | Ours/GT hold the large box while IMUHOI box is detached sideways; clear advantage but large translucent box occludes fingers; other baselines mostly remain near upper-body height. |
| behave | 5 / `Date05_Sub05_chairblack` | 8.40 / 74.26 | IMUHOI chair sits too high against torso versus ours/GT low grip; visually strong, but captured chair mesh is speckled/complex and TIP drifts overhead, so poorer panel clarity. |
| imhd | 1 / `20230827__20230827_zhaochf_bat__bat_twohands_swing1` | 7.31 / 74.80 | Bat remains attached in ours/GT and floats above IMUHOI hands; clear dynamic alternative, but thin bat and very distant TransPose object make baseline interpretation less immediate. |
| imhd | 2 / `20230901__20230901_songzn_suitcase__suitcase_twohands_carry` | 9.84 / 77.37 | Selected: suitcase is visibly held by both hands in ours/GT; IMUHOI suitcase is high/sideways rather than below the grip; robust silhouette makes contact contrast clearest, although TIP/GlobalPose float far below bodies. |
| imhd | 3 / `20230825__20230825_songzn_bat__bat_holdhead_hit` | 5.16 / 60.94 | Ours/GT hold the bat at waist level while IMUHOI bat is lower; visible advantage, but the thin object and extreme baseline separation reduce legibility at publication scale. |
| imhd | 4 / `20231015__20231015_zhaochf_pan__freestyle1` | 8.12 / 33.69 | Pan is close to hands for ours and IMUHOI; ours follows GT more closely, but advantage over IMUHOI is modest here; DIP pan floats above the person. |
| imhd | 5 / `20230827__20230827_yuzhm_bat__bat_rub` | 9.58 / 51.52 | Bat aligns better with ours/GT hands than IMUHOI; moderate difference, but neighboring static bats overlap and make exact association harder; TIP has large upward drift. |
| pahoi | 1 / `2_269` | 4.55 / 22.12 | Selected, with caveat: bent bodies and bucket are recognizable; ours/GT hands meet the bucket rim, whereas IMUHOI rim sits lower under the hands; difference is modest, not a dramatic floating-object example. |
| pahoi | 2 / `2_011` | 4.09 / 16.25 | Milkbox is near waist in ours/IMUHOI/GT; small vertical difference is visible only on close inspection, so no compelling advantage at row scale; DIP is laterally detached. |
| pahoi | 3 / `1_066` | 3.04 / 17.47 | Storage box and hands overlap in most methods; ours/GT alignment is plausible but advantage over IMUHOI is weak, despite the numerical gap. |
| pahoi | 4 / `1_261` | 2.63 / 11.71 | Bucket is carried near the waist in ours and IMUHOI; the visual difference is small and partly occluded by hands, so not a persuasive superiority panel; baselines are mostly sensible. |
| pahoi | 5 / `1_196` | 5.46 / 12.96 | Water dispenser obscures much of the torso and hands; ours/GT pose looks consistent but IMUHOI advantage is hard to see, and large object masks the contact detail. |
| hodome | 1 / `subject02_keyboard` | 6.56 / 89.98 | Keyboard stays across ours/GT hands while IMUHOI floats at shoulder level; strong alternative, though thin edge-on keyboard is less readable than table. |
| hodome | 2 / `subject07_flower` | 11.99 / 93.59 | Flowers follow elevated hand in ours/GT while IMUHOI vase is down by waist; clear but branches occlude the grip and several baseline objects are far below bodies. |
| hodome | 3 / `subject02_table` | 11.58 / 97.10 | Selected: ours/GT hands meet round table edges while IMUHOI table is detached laterally/too high; large table gives unambiguous silhouette; TIP/TransPose have extreme but faithfully retained drift. |
| hodome | 4 / `subject02_box` | 11.86 / 71.23 | Box placement is better for ours/GT and too high for IMUHOI; clear advantage but front box obscures grip and torso, making rank 3 easier to read. |
| hodome | 5 / `subject03_pan` | 11.99 / 76.92 | Kneeling pan sequence shows ours/GT pan nearer hands and IMUHOI lower; advantage present but less decisive than table/keyboard; pose overlaps and small pan reduce clarity. |

## Execution checks and limitations

- All 25 candidate row images were opened with Read, and the final best-per-dataset composite was also opened. Both SMPL-H and SMPL-X were reused from the already tested geometry function; no new prediction conversion was introduced.
- One GPU/OpenGL job at a time, using the existing >=6 GiB gate. Interactive smoke: `timeout 20 ... --interactive --datasets omomo --ranks 1`; ready marker present, exit 124, no traceback. Qt gave a non-exposed-window swapBuffers warning. No manual GUI toggle test was performed.
- Degenerate captured mesh vertices can emit a normal-normalization RuntimeWarning; rendered objects remain present. BEHAVE chair mesh is visibly speckled/complex, so it was not chosen.
- Some static copies/large objects overlap (especially chairs/tables); spacing is shared and configurable, not tuned per method. Default four frames keeps the composition legible.
- PAHOI advantage is genuinely more subtle in this view. Rank 1 is the best of these five for rim/hand comparison, but should not be described as dramatic.
- Strong baseline drift is not hidden: auto-fit can make the body small or apparently floating above the common lowered floor. This is most visible in IMHD suitcase and HODome table. Physical floor height should not be interpreted as a new accuracy measure.
- Frozen predictions, original renderer scripts, candidate CSV, verification JSON and the EgoIMU repository were not modified.
