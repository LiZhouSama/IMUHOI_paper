# Qualitative comparison export and rendering

## Protocol and tolerances

The original candidate CSV is unchanged. DIP uses **DIP (GT root trans.)**, the paper checkpoint and `--gt_root_trans`; the user approved verification against `eval_<dataset>_test_online_gtroot.json` rather than its fixed-root CSV columns. Those descriptive columns did not affect selection/ranking. All other candidates, windows and keyframes retain their original definitions.

- Final mean acceptance: **0.1 cm**. Informational strict flag: all window/sequence means <= **0.01 cm**.
- Individual-frame acceptance against `frames.npz`: **0.5 cm inside** the candidate window and **2.0 cm outside**.
- Failed numerical items are recorded and excluded individually from rendering; the remaining items continue.
- Baseline reference JSONs supply sequence means, not per-frame series. Their frame maxima are marked unavailable, never invented; sequence means are checked at 0.1 cm.
- OMOMO `565` initially showed 0.010252953 cm maximum per-frame HOI difference, while CSV metrics differed by at most 0.001676107 cm. This passes the clarified tolerances; original evaluation batch membership was not reconstructed.
- All metric computations below are from saved prediction/GT tensors, not copied error series. The original evaluator is reused for inference; original source files are not edited.

## Verification status

| Dataset | Method | Checked | Pass | Max metric difference (cm) | Max frame difference (cm) |
|---|---|---:|---:|---:|---:|
| omomo | ours | 5/5 | 5/5 | 0.0016761064529422498 | 0.010252952575683594 |
| omomo | imuhoi | 5/5 | 5/5 | 0.003766208224824652 | 0.052021026611328125 |
| omomo | dip18 | 5/5 | 5/5 | 0.00011582374573038123 | n/a |
| omomo | tip | 5/5 | 5/5 | 0.0002226323497538374 | n/a |
| omomo | transpose | 5/5 | 5/5 | 0.00020454684082338304 | n/a |
| omomo | globalpose | 5/5 | 5/5 | 0.00034268997153574787 | n/a |
| behave | ours | 5/5 | 5/5 | 0.036025269826252426 | 0.061305999755859375 |
| behave | imuhoi | 5/5 | 5/5 | 0.03489151000977131 | 0.1487274169921875 |
| behave | dip18 | 5/5 | 5/5 | 0.004916814674643888 | n/a |
| behave | tip | 5/5 | 5/5 | 0.0029671138055533675 | n/a |
| behave | transpose | 5/5 | 5/5 | 0.004666837625748599 | n/a |
| behave | globalpose | 5/5 | 5/5 | 0.007109033408880805 | n/a |
| imhd | ours | 5/5 | 5/5 | 0.015978913837009223 | 0.05646514892578125 |
| imhd | imuhoi | 5/5 | 5/5 | 0.018691062927246094 | 0.819732666015625 |
| imhd | dip18 | 5/5 | 5/5 | 0.03089604662943657 | n/a |
| imhd | tip | 5/5 | 5/5 | 0.017926156953990358 | n/a |
| imhd | transpose | 5/5 | 5/5 | 0.013472137536439277 | n/a |
| imhd | globalpose | 5/5 | 5/5 | 0.008516288989738996 | n/a |
| pahoi | ours | 5/5 | 5/5 | 0.0019208093484239797 | 0.013234138488769531 |
| pahoi | imuhoi | 5/5 | 5/5 | 0.003893756866453657 | 0.006953239440917969 |
| pahoi | dip18 | 5/5 | 5/5 | 0.0012380966023428641 | n/a |
| pahoi | tip | 5/5 | 5/5 | 0.015374628141467284 | n/a |
| pahoi | transpose | 5/5 | 5/5 | 0.005782814717203877 | n/a |
| pahoi | globalpose | 5/5 | 5/5 | 0.01967738818058784 | n/a |
| hodome | ours | 5/5 | 5/5 | 0.009961609045664233 | 0.18663597106933594 |
| hodome | imuhoi | 5/5 | 5/5 | 0.010985835393270804 | 0.18548583984375 |
| hodome | dip18 | 5/5 | 5/5 | 0.02385261107463066 | n/a |
| hodome | tip | 5/5 | 5/5 | 0.059922587758336476 | n/a |
| hodome | transpose | 5/5 | 5/5 | 0.06162242294166731 | n/a |
| hodome | globalpose | 5/5 | 5/5 | 0.006559391410974058 | n/a |

## Per-sequence frame maxima (cm)

| Dataset | Method | Sequence | Inside window | Outside window | Strict means |
|---|---|---|---:|---:|---|
| omomo | ours | `3590` | 0.0015764236450195312 | 0.0028533935546875 | True |
| omomo | imuhoi | `3590` | 0.0027294158935546875 | 0.003177642822265625 | True |
| omomo | dip18 | `3590` | None | None | True |
| omomo | tip | `3590` | None | None | True |
| omomo | transpose | `3590` | None | None | True |
| omomo | globalpose | `3590` | None | None | True |
| omomo | ours | `991` | 0.0030956268310546875 | 0.003991127014160156 | True |
| omomo | imuhoi | `991` | 0.0056915283203125 | 0.008846282958984375 | True |
| omomo | dip18 | `991` | None | None | True |
| omomo | tip | `991` | None | None | True |
| omomo | transpose | `991` | None | None | True |
| omomo | globalpose | `991` | None | None | True |
| omomo | ours | `565` | 0.010252952575683594 | 0.004221916198730469 | True |
| omomo | imuhoi | `565` | 0.0055141448974609375 | 0.052021026611328125 | True |
| omomo | dip18 | `565` | None | None | True |
| omomo | tip | `565` | None | None | True |
| omomo | transpose | `565` | None | None | True |
| omomo | globalpose | `565` | None | None | True |
| omomo | ours | `653` | 0.002154827117919922 | 0.00455474853515625 | True |
| omomo | imuhoi | `653` | 0.0051727294921875 | 0.006565093994140625 | True |
| omomo | dip18 | `653` | None | None | True |
| omomo | tip | `653` | None | None | True |
| omomo | transpose | `653` | None | None | True |
| omomo | globalpose | `653` | None | None | True |
| omomo | ours | `5730` | 0.002246856689453125 | 0.0037078857421875 | True |
| omomo | imuhoi | `5730` | 0.004974365234375 | 0.004778861999511719 | True |
| omomo | dip18 | `5730` | None | None | True |
| omomo | tip | `5730` | None | None | True |
| omomo | transpose | `5730` | None | None | True |
| omomo | globalpose | `5730` | None | None | True |
| behave | ours | `Date06_Sub07_boxtiny` | 0.015100479125976562 | 0.030759811401367188 | True |
| behave | imuhoi | `Date06_Sub07_boxtiny` | 0.07337188720703125 | 0.082733154296875 | False |
| behave | dip18 | `Date06_Sub07_boxtiny` | None | None | True |
| behave | tip | `Date06_Sub07_boxtiny` | None | None | True |
| behave | transpose | `Date06_Sub07_boxtiny` | None | None | True |
| behave | globalpose | `Date06_Sub07_boxtiny` | None | None | True |
| behave | ours | `Date06_Sub07_tablesmall_move` | 0.047306060791015625 | 0.061305999755859375 | False |
| behave | imuhoi | `Date06_Sub07_tablesmall_move` | 0.0216064453125 | 0.03741455078125 | False |
| behave | dip18 | `Date06_Sub07_tablesmall_move` | None | None | True |
| behave | tip | `Date06_Sub07_tablesmall_move` | None | None | True |
| behave | transpose | `Date06_Sub07_tablesmall_move` | None | None | True |
| behave | globalpose | `Date06_Sub07_tablesmall_move` | None | None | True |
| behave | ours | `Date02_Sub02_yogaball_sit` | 0.016244888305664062 | 0.049582481384277344 | True |
| behave | imuhoi | `Date02_Sub02_yogaball_sit` | 0.01044464111328125 | 0.1487274169921875 | True |
| behave | dip18 | `Date02_Sub02_yogaball_sit` | None | None | True |
| behave | tip | `Date02_Sub02_yogaball_sit` | None | None | True |
| behave | transpose | `Date02_Sub02_yogaball_sit` | None | None | True |
| behave | globalpose | `Date02_Sub02_yogaball_sit` | None | None | True |
| behave | ours | `Date01_Sub01_boxlarge_hand` | 0.011073112487792969 | 0.011582374572753906 | True |
| behave | imuhoi | `Date01_Sub01_boxlarge_hand` | 0.04906463623046875 | 0.038021087646484375 | True |
| behave | dip18 | `Date01_Sub01_boxlarge_hand` | None | None | True |
| behave | tip | `Date01_Sub01_boxlarge_hand` | None | None | True |
| behave | transpose | `Date01_Sub01_boxlarge_hand` | None | None | True |
| behave | globalpose | `Date01_Sub01_boxlarge_hand` | None | None | True |
| behave | ours | `Date05_Sub05_chairblack` | 0.010182380676269531 | 0.022516250610351562 | True |
| behave | imuhoi | `Date05_Sub05_chairblack` | 0.013397216796875 | 0.02904510498046875 | True |
| behave | dip18 | `Date05_Sub05_chairblack` | None | None | True |
| behave | tip | `Date05_Sub05_chairblack` | None | None | True |
| behave | transpose | `Date05_Sub05_chairblack` | None | None | True |
| behave | globalpose | `Date05_Sub05_chairblack` | None | None | True |
| imhd | ours | `20230827__20230827_zhaochf_bat__bat_twohands_swing1` | 0.0012960433959960938 | 0.05646514892578125 | True |
| imhd | imuhoi | `20230827__20230827_zhaochf_bat__bat_twohands_swing1` | 0.0348052978515625 | 0.0443572998046875 | True |
| imhd | dip18 | `20230827__20230827_zhaochf_bat__bat_twohands_swing1` | None | None | True |
| imhd | tip | `20230827__20230827_zhaochf_bat__bat_twohands_swing1` | None | None | True |
| imhd | transpose | `20230827__20230827_zhaochf_bat__bat_twohands_swing1` | None | None | True |
| imhd | globalpose | `20230827__20230827_zhaochf_bat__bat_twohands_swing1` | None | None | True |
| imhd | ours | `20230901__20230901_songzn_suitcase__suitcase_twohands_carry` | 0.001995086669921875 | 0.026746749877929688 | True |
| imhd | imuhoi | `20230901__20230901_songzn_suitcase__suitcase_twohands_carry` | 0.04552459716796875 | 0.819732666015625 | False |
| imhd | dip18 | `20230901__20230901_songzn_suitcase__suitcase_twohands_carry` | None | None | False |
| imhd | tip | `20230901__20230901_songzn_suitcase__suitcase_twohands_carry` | None | None | False |
| imhd | transpose | `20230901__20230901_songzn_suitcase__suitcase_twohands_carry` | None | None | False |
| imhd | globalpose | `20230901__20230901_songzn_suitcase__suitcase_twohands_carry` | None | None | True |
| imhd | ours | `20230825__20230825_songzn_bat__bat_holdhead_hit` | 0.0021605491638183594 | 0.0033431053161621094 | True |
| imhd | imuhoi | `20230825__20230825_songzn_bat__bat_holdhead_hit` | 0.031402587890625 | 0.02840423583984375 | False |
| imhd | dip18 | `20230825__20230825_songzn_bat__bat_holdhead_hit` | None | None | True |
| imhd | tip | `20230825__20230825_songzn_bat__bat_holdhead_hit` | None | None | True |
| imhd | transpose | `20230825__20230825_songzn_bat__bat_holdhead_hit` | None | None | True |
| imhd | globalpose | `20230825__20230825_songzn_bat__bat_holdhead_hit` | None | None | True |
| imhd | ours | `20231015__20231015_zhaochf_pan__freestyle1` | 0.001678466796875 | 0.0033173561096191406 | True |
| imhd | imuhoi | `20231015__20231015_zhaochf_pan__freestyle1` | 0.006526947021484375 | 0.027914047241210938 | True |
| imhd | dip18 | `20231015__20231015_zhaochf_pan__freestyle1` | None | None | True |
| imhd | tip | `20231015__20231015_zhaochf_pan__freestyle1` | None | None | True |
| imhd | transpose | `20231015__20231015_zhaochf_pan__freestyle1` | None | None | True |
| imhd | globalpose | `20231015__20231015_zhaochf_pan__freestyle1` | None | None | True |
| imhd | ours | `20230827__20230827_yuzhm_bat__bat_rub` | 0.018895626068115234 | 0.01945638656616211 | False |
| imhd | imuhoi | `20230827__20230827_yuzhm_bat__bat_rub` | 0.025569915771484375 | 0.026004791259765625 | False |
| imhd | dip18 | `20230827__20230827_yuzhm_bat__bat_rub` | None | None | True |
| imhd | tip | `20230827__20230827_yuzhm_bat__bat_rub` | None | None | True |
| imhd | transpose | `20230827__20230827_yuzhm_bat__bat_rub` | None | None | True |
| imhd | globalpose | `20230827__20230827_yuzhm_bat__bat_rub` | None | None | True |
| pahoi | ours | `2_269` | 0.003295421600341797 | 0.004120826721191406 | True |
| pahoi | imuhoi | `2_269` | 0.00212860107421875 | 0.00643157958984375 | True |
| pahoi | dip18 | `2_269` | None | None | True |
| pahoi | tip | `2_269` | None | None | True |
| pahoi | transpose | `2_269` | None | None | True |
| pahoi | globalpose | `2_269` | None | None | True |
| pahoi | ours | `2_011` | 0.0016312599182128906 | 0.013234138488769531 | True |
| pahoi | imuhoi | `2_011` | 0.0043315887451171875 | 0.0048770904541015625 | True |
| pahoi | dip18 | `2_011` | None | None | True |
| pahoi | tip | `2_011` | None | None | True |
| pahoi | transpose | `2_011` | None | None | True |
| pahoi | globalpose | `2_011` | None | None | True |
| pahoi | ours | `1_066` | 0.0015034675598144531 | 0.0034112930297851562 | True |
| pahoi | imuhoi | `1_066` | 0.00115966796875 | 0.0014781951904296875 | True |
| pahoi | dip18 | `1_066` | None | None | True |
| pahoi | tip | `1_066` | None | None | True |
| pahoi | transpose | `1_066` | None | None | True |
| pahoi | globalpose | `1_066` | None | None | True |
| pahoi | ours | `1_261` | 0.00223541259765625 | 0.004032611846923828 | True |
| pahoi | imuhoi | `1_261` | 0.002124786376953125 | 0.0021409988403320312 | True |
| pahoi | dip18 | `1_261` | None | None | True |
| pahoi | tip | `1_261` | None | None | False |
| pahoi | transpose | `1_261` | None | None | True |
| pahoi | globalpose | `1_261` | None | None | False |
| pahoi | ours | `1_196` | 0.005366325378417969 | 0.0069484710693359375 | True |
| pahoi | imuhoi | `1_196` | 0.006953239440917969 | 0.0056438446044921875 | True |
| pahoi | dip18 | `1_196` | None | None | True |
| pahoi | tip | `1_196` | None | None | True |
| pahoi | transpose | `1_196` | None | None | True |
| pahoi | globalpose | `1_196` | None | None | True |
| hodome | ours | `subject02_keyboard` | 0.010730743408203125 | 0.013808250427246094 | True |
| hodome | imuhoi | `subject02_keyboard` | 0.005950927734375 | 0.01157379150390625 | True |
| hodome | dip18 | `subject02_keyboard` | None | None | False |
| hodome | tip | `subject02_keyboard` | None | None | False |
| hodome | transpose | `subject02_keyboard` | None | None | False |
| hodome | globalpose | `subject02_keyboard` | None | None | True |
| hodome | ours | `subject07_flower` | 0.007777214050292969 | 0.047141075134277344 | True |
| hodome | imuhoi | `subject07_flower` | 0.05617523193359375 | 0.02837371826171875 | True |
| hodome | dip18 | `subject07_flower` | None | None | True |
| hodome | tip | `subject07_flower` | None | None | True |
| hodome | transpose | `subject07_flower` | None | None | True |
| hodome | globalpose | `subject07_flower` | None | None | True |
| hodome | ours | `subject02_table` | 0.03172922134399414 | 0.04089641571044922 | True |
| hodome | imuhoi | `subject02_table` | 0.01290130615234375 | 0.0274200439453125 | True |
| hodome | dip18 | `subject02_table` | None | None | True |
| hodome | tip | `subject02_table` | None | None | False |
| hodome | transpose | `subject02_table` | None | None | False |
| hodome | globalpose | `subject02_table` | None | None | True |
| hodome | ours | `subject02_box` | 0.011273384094238281 | 0.07909202575683594 | True |
| hodome | imuhoi | `subject02_box` | 0.019287109375 | 0.044891357421875 | False |
| hodome | dip18 | `subject02_box` | None | None | True |
| hodome | tip | `subject02_box` | None | None | True |
| hodome | transpose | `subject02_box` | None | None | True |
| hodome | globalpose | `subject02_box` | None | None | True |
| hodome | ours | `subject03_pan` | 0.001750946044921875 | 0.18663597106933594 | True |
| hodome | imuhoi | `subject03_pan` | 0.0127716064453125 | 0.18548583984375 | True |
| hodome | dip18 | `subject03_pan` | None | None | True |
| hodome | tip | `subject03_pan` | None | None | True |
| hodome | transpose | `subject03_pan` | None | None | True |
| hodome | globalpose | `subject03_pan` | None | None | True |

Artifacts currently present: **175 prediction files; 25/25 composed grids**.
Full authoritative result: `outputs/qualitative_20261117/verify_predictions.json`. Individual group checks and execution logs are alongside it.

## Unified prediction format v1

`outputs/qualitative_20261117/predictions/<dataset>/<seq_name>/<method>.pt` contains:
- CPU tensors `local_rot[T,24,3,3]`, `root_trans[T,3]`, exact evaluated `joints[T,J,3]`, `palms[T,2,3]`, `obj_trans[T,3]`, `obj_rot[T,3,3]`, `obj_scale[T]`.
- GT additionally keeps original `pose_axis_angle` and boolean `contact[T,2]`.
- `body_model_path`, `body_model_type`, object mesh root/name, dataset/sequence identifiers, source path, frame count, FPS, units and provenance.
- World coordinates are canonical **y-up**, distances metres. A first-draft metadata string said z-up; no tensor was transformed. Corrected metadata matches the actual corpus/viewer convention.
- Local rotation 0 is root orientation; first 22 rotations feed root + 21 SMPL body joints. Neutral canonical shape and default hand pose are used, matching evaluation; no invented finger articulation.
- OMOMO/PAHOI use SMPL-X; BEHAVE/IMHD/HODome use SMPL-H resolved from dataset configuration. Rendering uses the payload model path, never one SMPL-X model globally.
- GT and baselines have full source length; RNN predictions have the strict-lookahead 10-frame tail removed. Frame 0 is shared. Baseline sequence metrics retain their extra tail.

## Provenance

Exact paths/settings for all 30 dataset-method rows are also collected in `outputs/qualitative_20261117/provenance_manifest.json`.

- IMUHOI++ / IMUHOI load each exact drift `job.json` (ours_newfull / imuhoi3b), preserving checkpoint paths, seed 42, Noitom sequence noise, smoothing and velocity-init settings. IMUHOI uses its specified **best** checkpoints; the final-checkpoint visualization resolver is not used.
- Capture wraps `_batched_online_predict_dataset`; published object translation uses the same `_build_published_object_trans` as evaluation, with exact `pred_joints_global` and derived palm anchors.
- Baselines load the `selected.pt` path embedded in their authoritative paper evaluation JSON. GlobalPose physics stays enabled; DIP uses the approved GT-root oracle before serialization.
- TIP executes the original full dataset order to preserve stochastic inference RNG consumption. Other methods evaluate only selected sequences. All jobs are serial with >=6144 MiB free-memory gate, 60-second retry, 30-minute maximum wait.
- **Object rotation for every predicted method is measured noisy object-IMU orientation**, converted from `obj_imu[:,3:9]`, explicitly recorded in each payload. It is not a model-predicted rotation and not silently replaced by GT. GT alone uses dataset `obj_rot`.
- Exact job/config/checkpoint/protocol provenance is embedded per file. Existing original evaluator files are unchanged.
- CPU mesh reconstruction checks on OMOMO GT/ours/DIP matched saved first-22 metric joints within 0.00005 cm. SMPL-H BEHAVE/IMHD geometry and SMPL-X PAHOI geometry were also loaded successfully; all 25 object mesh paths were resolved, including PAHOI FBX.

## Commands

From repository root:

```bash
/home/l/anaconda3/envs/SAGE/bin/python scripts/qual_render/run_exports.py
/home/l/anaconda3/envs/SAGE/bin/python scripts/qual_render/verify_predictions.py
/home/l/anaconda3/envs/SAGE/bin/python scripts/qual_render/render_qualitative.py --interactive --datasets omomo --ranks 1
/home/l/anaconda3/envs/SAGE/bin/python scripts/qual_render/render_qualitative.py --export_png
```

Renderer accepts `--datasets`, `--ranks`, `--seq`, `--methods`, `--width`, `--height`, `--distance`, `--elevation`, `--azimuth`, `--colors-json`, `--ghost`, and `--center-own-root`. The renderer refuses to run until full verification sets `rendering_permitted: true`. Code existence alone does not mean its smoke test or all renders have completed; consult logs/artifact count.

## Rendering design and limitations

- Reuses `vis_IMUHOI.StableMeshes`, `_smpl_forward_chunked`, and its object mesh loader/decimation. SMPL vertex generation runs on CPU; aitviewer renders OpenGL. No inference runs in the renderer.
- Interactive window shows candidate-window frames synchronously, named side-by-side lanes with scene-tree visibility controls. Keys 1–5 jump to selected keyframes; W/E jump to window start/end. Timeline indices are window-relative; window/global frame mapping is in the title.
- PNG rows are GT + methods, columns keyframes. Every method is directly labeled, including DIP (GT root trans.). Blue ours, #eda100 IMUHOI, grey GT; baselines have fixed distinct colors. Palette validation passed; yellow contrast warning is addressed by dark text labels and separate labeled rows.
- One GT-window camera target is shared across all methods. Shared distance automatically increases to fit every body/object at all keyframes without recentering prediction drift. `--fixed-distance` disables fitting and may crop drifted predictions; `--center-own-root` is explicitly a different visualization mode.
- The opaque floor is disabled so it cannot hide below-ground prediction errors. No coordinate or mesh correction is applied.
- Large baseline drift can make all subjects small under the honest shared camera. No selective zoom or per-method rescaling is applied by default. Mesh penetration and fingers were not independently corrected.
- Each sequence gets method/keyframe PNGs, `grid.png`, and `render.json` documenting camera/settings. Optional ghost overlay is visualization only.

## DIP fixed-root versus approved paper GT-root (HOI cm)

| Dataset | Sequence | Fixed-root CSV | GT-root paper |
|---|---|---:|---:|
| omomo | `3590` | 38.062801 | 36.840060 |
| omomo | `991` | 68.544209 | 94.147810 |
| omomo | `565` | 51.644754 | 79.926953 |
| omomo | `653` | 56.993509 | 70.804795 |
| omomo | `5730` | 83.928830 | 100.531911 |
| behave | `Date06_Sub07_boxtiny` | 93.238550 | 85.120832 |
| behave | `Date06_Sub07_tablesmall_move` | 146.845252 | 86.381644 |
| behave | `Date02_Sub02_yogaball_sit` | 70.604926 | 16.013512 |
| behave | `Date01_Sub01_boxlarge_hand` | 63.001831 | 54.376368 |
| behave | `Date05_Sub05_chairblack` | 52.666043 | 48.665111 |
| imhd | `20230827__20230827_zhaochf_bat__bat_twohands_swing1` | 135.350566 | 143.937673 |
| imhd | `20230901__20230901_songzn_suitcase__suitcase_twohands_carry` | 400.939526 | 406.047198 |
| imhd | `20230825__20230825_songzn_bat__bat_holdhead_hit` | 154.858378 | 161.457432 |
| imhd | `20231015__20231015_zhaochf_pan__freestyle1` | 299.077405 | 300.780670 |
| imhd | `20230827__20230827_yuzhm_bat__bat_rub` | 199.029791 | 196.694708 |
| pahoi | `2_269` | 50.804834 | 24.797009 |
| pahoi | `2_011` | 78.959308 | 47.610035 |
| pahoi | `1_066` | 83.866324 | 15.883030 |
| pahoi | `1_261` | 73.637924 | 39.575188 |
| pahoi | `1_196` | 74.764505 | 21.063230 |
| hodome | `subject02_keyboard` | 157.827716 | 157.216548 |
| hodome | `subject07_flower` | 294.358264 | 270.856603 |
| hodome | `subject02_table` | 142.686196 | 120.012678 |
| hodome | `subject02_box` | 98.516495 | 116.290219 |
| hodome | `subject03_pan` | 154.167297 | 192.930331 |

## Completed execution and visual inspection

All 150 candidate-method checks PASS; 132 also satisfy strict mean <=0.01 cm. Maximum mean difference 0.061622423 cm; maximum in-window frame difference 0.073371887 cm; maximum outside-window frame difference 0.819732666 cm.
All 175 prediction files, 875 individual keyframe PNGs and 25 composed grids exist. No FAIL item was skipped.
One interactive `timeout 20` smoke test emitted INTERACTIVE_READY, produced no traceback, and exited 124 as expected. Qt emitted a non-exposed-window swapBuffers warning; this tests initialization/event-loop entry, not manual playback or GUI interaction. No viewer process was left running.

### omomo / 3590

Seven labeled rows and five keyframes. Full bodies and small box are in frame. GT grey, ours blue, IMUHOI yellow, DIP purple with GT-root label, TIP green, TransPose pink, GlobalPose orange-brown. Visible hand-object separation in several baselines; no blank or missing mesh row.

### behave / Date06_Sub07_boxtiny

Full bodies and displaced boxes remain inside panels. GT/ours raise box overhead; IMUHOI object drifts far left, TIP above the body, other baselines lower. Early GT/ours box is partly hidden by body/hands due to rear camera angle. Colors/labels correct; no missing mesh evidence.

### imhd / 20230827__20230827_zhaochf_bat__bat_twohands_swing1

All seven bodies visible, with bats clearly visible in GT/ours and multiple displaced-baseline panels. Shared camera fits the large TransPose object drift but makes every person small. DIP/GlobalPose bats are difficult to distinguish at this scale/view, not evidence of a missing file: geometry loading passed. No obvious off-screen clipping; not a publication-ready close-up.

### pahoi / 2_269

All seven methods show bent body and bucket in frame across five keyframes. FBX bucket shape is recognizable; labels and colors correct. Different hand/bucket alignments remain visible. No mesh-loading or body-family artifact seen.

### hodome / subject02_keyboard

All seven bodies visible; keyboard present, partly body-occluded for GT/ours at rear-oblique angle. IMUHOI/GlobalPose keyboard displaced to side at shoulder height, TIP near lower body. All remain in frame; labels/colors correct.

### Visual limitations

- White padding is generous; the current grids are auditable review sheets rather than final tightly cropped paper layouts.
- Shared world camera honestly preserves drift. IMHD long-distance baseline errors force small subjects, so a separately disclosed detail view would improve publication readability.
- Some objects are partly occluded by bodies at the default camera azimuth. Mesh path/load checks passed for all 25 candidates; no missing mesh was silently omitted.
- Body family correctness was checked from exported metadata and model geometry, not inferred solely from screenshots.
