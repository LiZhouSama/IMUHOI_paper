"""CPU-only contracts of the paper-refresh queue's output validation."""
import json

import pytest

from scripts.paper_newfull.worker import valid


def make_eval(tmp_path, stem='eval_imhd'):
    bodies = {
        f'{stem}.json': {'results': {'imhd': {'obj_trans_err_fusion_refine': 50.7, 'hoi_err_fusion': 31.8}}},
        f'{stem}_records.json': {'datasets': {'imhd': [{'seq_name': 'example'}]}},
        f'{stem}_verification.json': {'passed': True, 'dataset': 'imhd', 'num_sequences': 1},
        f'{stem}.done': {'passed': True, 'dataset': 'imhd', 'num_sequences': 1},
    }
    for name, body in bodies.items():
        (tmp_path/name).write_text(json.dumps(body))
    return {'id': 'test', 'dataset': 'imhd', 'required': [str(tmp_path/name) for name in bodies]}


@pytest.mark.parametrize('stem', ['eval_imhd', 'eval_dump', 'imhd_ours_s0'])
def test_verified_evaluations_accept_all_output_stems(tmp_path, stem):
    # Verification files share an eval_ prefix but do not hold metric payloads.
    assert valid(make_eval(tmp_path, stem))


@pytest.mark.parametrize('suffix', ['_verification.json', '.done'])
def test_false_verification_or_completion_marker_is_rejected(tmp_path, suffix):
    job = make_eval(tmp_path)
    (tmp_path/f'eval_imhd{suffix}').write_text(json.dumps({'passed': False}))
    assert not valid(job)


def test_missing_completion_marker_is_rejected(tmp_path):
    job = make_eval(tmp_path)
    (tmp_path/'eval_imhd.done').unlink()
    assert not valid(job)


def test_nan_metric_is_rejected_even_with_completion_marker(tmp_path):
    job = make_eval(tmp_path)
    p = tmp_path/'eval_imhd.json'
    data = json.loads(p.read_text())
    data['results']['imhd']['hoi_err_fusion'] = float('nan')
    p.write_text(json.dumps(data))
    assert not valid(job)


@pytest.mark.parametrize('status,accepted', [('complete', True), ('running', False), ('failed', False)])
def test_training_requires_completed_manifest(tmp_path, status, accepted):
    job = make_eval(tmp_path)
    p = tmp_path/'experiment_manifest.json'
    p.write_text(json.dumps({'status': status}))
    job['required'].append(str(p))
    assert valid(job) is accepted


def test_non_object_json_is_rejected(tmp_path):
    job = make_eval(tmp_path)
    (tmp_path/'eval_imhd_verification.json').write_text('[]')
    assert not valid(job)
