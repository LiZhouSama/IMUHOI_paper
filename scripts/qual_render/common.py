"""Shared qualitative export helpers (imported by export_predictions.py)."""
from pathlib import Path
import csv
import json
import os
import time
import subprocess
import torch

ROOT = Path(__file__).resolve().parents[2]
METHODS = ['ours', 'imuhoi', 'dip18', 'tip', 'transpose', 'globalpose']


def _env_path(name, default):
    """Repository path taken from the environment; the default reproduces the 2026-11-17 run."""
    value = os.environ.get(name)
    path = Path(value) if value else Path(default)
    return path if path.is_absolute() else ROOT / path


# A later rebuild selects its own output root and candidate list through the environment, e.g.
#   QUAL_OUT=outputs/qualitative_20261129 QUAL_CANDIDATES=experiments/11_qualitative_selection/candidates_20261129.csv
OUT = _env_path('QUAL_OUT', 'outputs/qualitative_20261117')
CANDIDATES_CSV = _env_path('QUAL_CANDIDATES', 'experiments/11_qualitative_selection/candidates.csv')


def candidates():
    return list(csv.DictReader(CANDIDATES_CSV.open()))


def gpu_gate():
    for attempt in range(31):
        result = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
        free = int(result.splitlines()[0])
        if free >= 6144:
            print(f'GPU gate: {free} MiB free', flush=True)
            return
        if attempt == 30:
            raise RuntimeError('GPU free memory stayed below 6 GiB for 30 minutes')
        print(f'GPU gate waiting: {free} MiB free', flush=True)
        time.sleep(60)


def body_metadata(dataset):
    from configs import load_config
    from utils.dataset_config import resolve_evaluation_body_model_path
    cfg = load_config(str(ROOT / 'configs/IMUHOI_train_rnn.yaml'))
    path, family, _ = resolve_evaluation_body_model_path(cfg, cfg.datasets[dataset])
    return {'body_model_path': str(path), 'body_model_type': family,
            'object_geo_root': str(cfg.datasets[dataset]['object_geo_root']),
            'shape': 'canonical neutral shape; zero betas; default hand pose'}


def save_payload(row, method, local, root, joints, obj, rotation, sample, provenance):
    from eval_IMUHOI import _to_smpl24_joint_positions
    n = len(root)
    payload = dict(schema_version=1, dataset=row['dataset'], seq_name=row['seq_name'],
        seq_path=row['seq_path'], method=method, obj_name=row['obj_name'], num_frames=n,
        fps=30, units='metres', coordinates='dataset canonical world coordinates, y up',
        local_rot=local.detach().cpu(), root_trans=root.detach().cpu(),
        joints=joints.detach().cpu(), palms=_to_smpl24_joint_positions(joints)[...,22:24,:].detach().cpu(),
        obj_trans=obj.detach().cpu(), obj_rot=rotation.detach().cpu(),
        obj_scale=sample.get('obj_scale', torch.ones(n)).detach().cpu()[:n],
        provenance=provenance, **body_metadata(row['dataset']))
    if method == 'gt':
        payload['contact'] = torch.stack([sample['lhand_contact'][:n].bool(), sample['rhand_contact'][:n].bool()], dim=-1)
        payload['pose_axis_angle'] = sample['pose'][:n].detach().cpu()
    destination = OUT / 'predictions' / row['dataset'] / row['seq_name'] / f'{method}.pt'
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    print(f'Saved {destination} ({n} frames)', flush=True)


def save_gt(row, sample):
    from Comparisons.common.geometry import local_pose_axis_angle_to_rotmat
    from utils.rotation_conversions import rotation_6d_to_matrix
    local = local_pose_axis_angle_to_rotmat(sample['pose'].unsqueeze(0), num_joints=24)[0]
    save_payload(row, 'gt', local, sample['trans'], sample['position_global'],
        sample['obj_trans'], rotation_6d_to_matrix(sample['obj_rot']), sample,
        {'source': row['seq_path'], 'object_rotation_source': 'GT dataset obj_rot',
         'loader': 'dataset.dataset_IMUHOI.IMUDataset full_sequence=True'})
