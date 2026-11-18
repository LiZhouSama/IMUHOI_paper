"""Validate actual model/checkpoint, reference noise and full-sequence coverage."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from utils.utils import load_config
from model.rnn import build_object_trans_module
from scripts.ot_ablation import run_matrix as matrix
from scripts.ot_ablation.current_settings import TRAIN_ROWS, MARKERS


def validate(directory, ds, row):
    torch.set_num_threads(4)
    pipeline = directory / TRAIN_ROWS[row]
    for tag in ('best', 'final'):
        matrix.check_eval(pipeline, ds, tag)
    for name in ('object_trans_joint_train.log', 'eval_%s_best.log' % ds, 'eval_%s_final.log' % ds):
        path = pipeline / name
        if not path.is_file() or 'IMU noise keys re-rooted to the reference checkout:' not in path.read_text(errors='replace'):
            raise RuntimeError('Reference noise keys absent from ' + str(path))
    cfg = load_config(str(pipeline / 'config.yaml'))
    model = build_object_trans_module(cfg)
    manifest = json.loads((directory / 'experiment_manifest.json').read_text())
    run = manifest['pipelines'][TRAIN_ROWS[row]]
    state = torch.load(run['joint_ot_ckpt'], map_location='cpu')['model_state_dict']
    model.load_state_dict(state)
    assert model.ot_ablation_code == MARKERS[row]
    old = row.startswith('imuhoi3b')
    assert cfg.velocity_contact_arch == ('imuhoi' if old else 'v5')
    original_ot = old or row == 'our_vc_imuhoi3b_ot'
    if original_ot:
        assert cfg.object_trans_arch == 'imuhoi'
        assert [(h.n_hidden, h.n_rnn_layer) for h in (model.lhand_fk_head, model.rhand_fk_head, model.gating_head)] == [(128, 2), (128, 2), (64, 1)]
        assert Path(run['joint_vc_ckpt']).resolve() == matrix.upstream(ds, old)[1].resolve()
        assert Path(run['joint_hp_ckpt']).parent == Path(run['stage_dir'])
    else:
        assert Path(run['joint_hp_ckpt']).resolve() == matrix.upstream(ds, False)[0].resolve()
        assert Path(run['joint_vc_ckpt']).parent == Path(run['stage_dir'])
    if row == 'no_closedloop':
        assert model.bimanual_closure_enabled and not model._state_feedback_enabled()
        assert not model.fk_filter_enabled and not model.forearm_obj_rotation_enabled
        assert len(model.object_trans_head.heads) == 2
    elif row == 'learned_gate':
        assert not model.bimanual_closure_enabled and model._state_feedback_enabled()
        assert model.fk_filter_enabled and model.forearm_obj_rotation_enabled
        assert [(h.n_hidden, h.n_rnn_layer) for h in model.object_trans_head.heads] == [(192, 2), (192, 2), (64, 1)]
    oracle = row in ('gtc', 'imuhoi3b_gtc')
    assert bool(getattr(cfg, 'ot_train_oracle_contact', False)) == oracle
    for name in ('eval_%s_best.log' % ds, 'eval_%s_final.log' % ds):
        assert ("DIAGNOSTIC VC oracle: {'contact': 'all'" in (pipeline / name).read_text()) == oracle
    matrix.write_json(directory / 'verification.json', dict(passed=True, dataset=ds, row=row,
                      marker=MARKERS[row], parameters=sum(p.numel() for p in model.parameters()),
                      best_and_final_full_sequence_coverage=True, reference_noise_keys=True, oracle_contact=oracle))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--row', required=True)
    args = parser.parse_args()
    validate(args.directory, args.dataset, args.row)
