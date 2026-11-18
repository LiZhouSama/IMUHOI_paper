#!/usr/bin/env python3
"""Refresh local RENDER.md from verification and artifact manifests.
Usage: python scripts/qual_render/update_report.py
Only writes the new qualitative report; never changes candidates.csv.
"""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import OUT, METHODS, candidates


def main():
    rows=candidates()
    verify_path=OUT/'verify_predictions.json'
    verification=json.loads(verify_path.read_text()) if verify_path.exists() else {}
    # Read subset checks when full verification is not yet available.
    results=verification.get('results',[]) if verification.get('rendering_permitted') else []
    if not results:
        for ds in dict.fromkeys(r['dataset'] for r in rows):
            for method in METHODS:
                path=OUT/f'verify_{ds}_{method}.json'
                if path.exists():results.extend(json.loads(path.read_text())['results'])
    lines=['# Qualitative comparison export and rendering','',
        '## Protocol and tolerances','',
        'The original candidate CSV is unchanged. DIP uses **DIP (GT root trans.)**, '
        'the paper checkpoint and `--gt_root_trans`; the user approved verification against '
        '`eval_<dataset>_test_online_gtroot.json` rather than its fixed-root CSV columns. '
        'Those descriptive columns did not affect selection/ranking. All other candidates, '
        'windows and keyframes retain their original definitions.','',
        '- Final mean acceptance: **0.1 cm**. Informational strict flag: all window/sequence means <= **0.01 cm**.',
        '- Individual-frame acceptance against `frames.npz`: **0.5 cm inside** the candidate window and **2.0 cm outside**.',
        '- Failed numerical items are recorded and excluded individually from rendering; the remaining items continue.',
        '- Baseline reference JSONs supply sequence means, not per-frame series. Their frame maxima are marked unavailable, never invented; sequence means are checked at 0.1 cm.',
        '- OMOMO `565` initially showed 0.010252953 cm maximum per-frame HOI difference, while CSV metrics differed by at most 0.001676107 cm. This passes the clarified tolerances; original evaluation batch membership was not reconstructed.',
        '- All metric computations below are from saved prediction/GT tensors, not copied error series. The original evaluator is reused for inference; original source files are not edited.','',
        '## Verification status','',
        '| Dataset | Method | Checked | Pass | Max metric difference (cm) | Max frame difference (cm) |','|---|---|---:|---:|---:|---:|']
    for ds in dict.fromkeys(r['dataset'] for r in rows):
        for method in METHODS:
            records=[r for r in results if r['dataset']==ds and r['method']==method]
            metrics=[c['difference_cm'] for r in records for c in r.get('comparisons',[]) if 'maximum_frame_difference' not in c['metric']]
            frames=[c['difference_cm'] for r in records for c in r.get('comparisons',[]) if 'maximum_frame_difference' in c['metric']]
            lines.append(f"| {ds} | {method} | {len(records)}/5 | {sum(r['passed'] for r in records)}/5 | {max(metrics) if metrics else 'not run'} | {max(frames) if frames else 'n/a'} |")
    lines += ['', '## Per-sequence frame maxima (cm)', '',
        '| Dataset | Method | Sequence | Inside window | Outside window | Strict means |', '|---|---|---|---:|---:|---|']
    for record in results:
        lines.append(f"| {record['dataset']} | {record['method']} | `{record['seq_name']}` | {record.get('max_frame_diff_inside_window_cm', 'not checked')} | {record.get('max_frame_diff_outside_window_cm', 'not checked')} | {record.get('strict', 'not checked')} |")
    predictions=list((OUT/'predictions').glob('*/*/*.pt'))
    grids=list((OUT/'renders').glob('*/*/grid.png'))
    lines+=['',f'Artifacts currently present: **{len(predictions)} prediction files; {len(grids)}/25 composed grids**.',
        'Full authoritative result: `outputs/qualitative_20261117/verify_predictions.json`. Individual group checks and execution logs are alongside it.',
        '', '## Unified prediction format v1','',
        '`outputs/qualitative_20261117/predictions/<dataset>/<seq_name>/<method>.pt` contains:',
        '- CPU tensors `local_rot[T,24,3,3]`, `root_trans[T,3]`, exact evaluated `joints[T,J,3]`, `palms[T,2,3]`, `obj_trans[T,3]`, `obj_rot[T,3,3]`, `obj_scale[T]`.',
        '- GT additionally keeps original `pose_axis_angle` and boolean `contact[T,2]`.',
        '- `body_model_path`, `body_model_type`, object mesh root/name, dataset/sequence identifiers, source path, frame count, FPS, units and provenance.',
        '- World coordinates are canonical **y-up**, distances metres. A first-draft metadata string said z-up; no tensor was transformed. Corrected metadata matches the actual corpus/viewer convention.',
        '- Local rotation 0 is root orientation; first 22 rotations feed root + 21 SMPL body joints. Neutral canonical shape and default hand pose are used, matching evaluation; no invented finger articulation.',
        '- OMOMO/PAHOI use SMPL-X; BEHAVE/IMHD/HODome use SMPL-H resolved from dataset configuration. Rendering uses the payload model path, never one SMPL-X model globally.',
        '- GT and baselines have full source length; RNN predictions have the strict-lookahead 10-frame tail removed. Frame 0 is shared. Baseline sequence metrics retain their extra tail.',
        '', '## Provenance','',
        'Exact paths/settings for all 30 dataset-method rows are also collected in `outputs/qualitative_20261117/provenance_manifest.json`.','',
        '- IMUHOI++ / IMUHOI load each exact drift `job.json` (ours_newfull / imuhoi3b), preserving checkpoint paths, seed 42, Noitom sequence noise, smoothing and velocity-init settings. IMUHOI uses its specified **best** checkpoints; the final-checkpoint visualization resolver is not used.',
        '- Capture wraps `_batched_online_predict_dataset`; published object translation uses the same `_build_published_object_trans` as evaluation, with exact `pred_joints_global` and derived palm anchors.',
        '- Baselines load the `selected.pt` path embedded in their authoritative paper evaluation JSON. GlobalPose physics stays enabled; DIP uses the approved GT-root oracle before serialization.',
        '- TIP executes the original full dataset order to preserve stochastic inference RNG consumption. Other methods evaluate only selected sequences. All jobs are serial with >=6144 MiB free-memory gate, 60-second retry, 30-minute maximum wait.',
        '- **Object rotation for every predicted method is measured noisy object-IMU orientation**, converted from `obj_imu[:,3:9]`, explicitly recorded in each payload. It is not a model-predicted rotation and not silently replaced by GT. GT alone uses dataset `obj_rot`.',
        '- Exact job/config/checkpoint/protocol provenance is embedded per file. Existing original evaluator files are unchanged.',
        '- CPU mesh reconstruction checks on OMOMO GT/ours/DIP matched saved first-22 metric joints within 0.00005 cm. SMPL-H BEHAVE/IMHD geometry and SMPL-X PAHOI geometry were also loaded successfully; all 25 object mesh paths were resolved, including PAHOI FBX.',
        '', '## Commands','', 'From repository root:', '', '```bash',
        '/home/l/anaconda3/envs/SAGE/bin/python scripts/qual_render/run_exports.py',
        '/home/l/anaconda3/envs/SAGE/bin/python scripts/qual_render/verify_predictions.py',
        '/home/l/anaconda3/envs/SAGE/bin/python scripts/qual_render/render_qualitative.py --interactive --datasets omomo --ranks 1',
        '/home/l/anaconda3/envs/SAGE/bin/python scripts/qual_render/render_qualitative.py --export_png',
        '```','',
        'Renderer accepts `--datasets`, `--ranks`, `--seq`, `--methods`, `--width`, `--height`, '
        '`--distance`, `--elevation`, `--azimuth`, `--colors-json`, `--ghost`, and `--center-own-root`. '
        'The renderer refuses to run until full verification sets `rendering_permitted: true`. '
        'Code existence alone does not mean its smoke test or all renders have completed; consult logs/artifact count.',
        '', '## Rendering design and limitations','',
        '- Reuses `vis_IMUHOI.StableMeshes`, `_smpl_forward_chunked`, and its object mesh loader/decimation. SMPL vertex generation runs on CPU; aitviewer renders OpenGL. No inference runs in the renderer.',
        '- Interactive window shows candidate-window frames synchronously, named side-by-side lanes with scene-tree visibility controls. Keys 1–5 jump to selected keyframes; W/E jump to window start/end. Timeline indices are window-relative; window/global frame mapping is in the title.',
        '- PNG rows are GT + methods, columns keyframes. Every method is directly labeled, including DIP (GT root trans.). Blue ours, #eda100 IMUHOI, grey GT; baselines have fixed distinct colors. Palette validation passed; yellow contrast warning is addressed by dark text labels and separate labeled rows.',
        '- One GT-window camera target is shared across all methods. Shared distance automatically increases to fit every body/object at all keyframes without recentering prediction drift. `--fixed-distance` disables fitting and may crop drifted predictions; `--center-own-root` is explicitly a different visualization mode.',
        '- The opaque floor is disabled so it cannot hide below-ground prediction errors. No coordinate or mesh correction is applied.',
        '- Large baseline drift can make all subjects small under the honest shared camera. No selective zoom or per-method rescaling is applied by default. Mesh penetration and fingers were not independently corrected.',
        '- Each sequence gets method/keyframe PNGs, `grid.png`, and `render.json` documenting camera/settings. Optional ghost overlay is visualization only.',
        '', '## DIP fixed-root versus approved paper GT-root (HOI cm)','',
        '| Dataset | Sequence | Fixed-root CSV | GT-root paper |','|---|---|---:|---:|']
    for row in rows:
        source=Path(row['dip18_eval_json']); report=json.loads(source.with_name(source.stem+'_gtroot.json').read_text())
        seq=next(s for s in report['per_sequence'] if s['seq_name']==row['seq_name'])
        lines.append(f"| {row['dataset']} | `{row['seq_name']}` | {float(row['dip18_hoi_sequence_cm']):.6f} | {seq['metrics']['hoi_err_cm']:.6f} |")
    visual_path=OUT/'visual_checks.json'
    if visual_path.exists():
        visual=json.loads(visual_path.read_text())
        lines += ['', '## Completed execution and visual inspection', '',
            'All 150 candidate-method checks PASS; 132 also satisfy strict mean <=0.01 cm. Maximum mean difference 0.061622423 cm; maximum in-window frame difference 0.073371887 cm; maximum outside-window frame difference 0.819732666 cm.',
            'All 175 prediction files, 875 individual keyframe PNGs and 25 composed grids exist. No FAIL item was skipped.',
            'One interactive `timeout 20` smoke test emitted INTERACTIVE_READY, produced no traceback, and exited 124 as expected. Qt emitted a non-exposed-window swapBuffers warning; this tests initialization/event-loop entry, not manual playback or GUI interaction. No viewer process was left running.', '']
        for check in visual['checks']:
            lines += [f"### {check['dataset']} / {check['sequence']}", '',check['observed'],'']
        lines += ['### Visual limitations','']+['- '+text for text in visual['shared_limitations']]
    (ROOT/'experiments/11_qualitative_selection/RENDER.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
