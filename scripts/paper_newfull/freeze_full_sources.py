#!/usr/bin/env python
"""Freeze the five local seed-42 new-full checkpoints and reference evals for remote replay.

These are NOT the server's independently retrained seed-42 checkpoints. Every copied file is
hashed. Source HP remains its frozen stage checkpoint; VC/OT are the joint final checkpoints.
"""
from __future__ import annotations
import json
from pathlib import Path
import shutil

from train_job import CAMPAIGN, DATASETS, VARIANT, atomic_json, sha


def main():
    root = Path(__file__).resolve().parents[2]
    campaign = root / CAMPAIGN
    sources = {}
    expected_n = dict(omomo=1173, behave=59, imhd=15, pahoi=113, hodome=36)
    for ds in DATASETS:
        run = root / 'outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local' / ds / f'{VARIANT}_s42' / VARIANT
        rec_path = run / f'eval_{ds}_final_records.json'
        rec = json.loads(rec_path.read_text())
        protocol = rec['protocol']
        for key, value in dict(seed=42, simulate_imu_noise=True, simulate_imu_noise_seed=42,
                               online_window=60, online_lookahead=10, online_batch_size=48,
                               velocity_contact_arch='v5', object_trans_arch='v2').items():
            if protocol.get(key) != value:
                raise ValueError(f'{ds}: {key} = {protocol.get(key)!r}, expected {value!r}')
        if len(rec['datasets'][ds]) != expected_n[ds]:
            raise ValueError(f'{ds}: wrong sequence count')
        hp, vc, ot = [Path(protocol[k]) for k in ('human_pose_checkpoint','velocity_contact_checkpoint','object_trans_checkpoint')]
        if vc.name != 'final_velocity_contact.pt' or ot.name != 'final_object_trans.pt':
            raise ValueError(f'{ds}: VC/OT are not final')
        src = {'config.yaml': Path(rec['config']), 'hp_stage.pt': hp, 'final_velocity_contact.pt': vc,
               'final_object_trans.pt': ot, 'reference.json': run / f'eval_{ds}_final.json',
               'reference_records.json': rec_path}
        assets = campaign / 'assets' / 'full' / ds
        assets.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name, original in src.items():
            target = assets / name
            checksum = sha(original)
            if target.exists():
                if sha(target) != checksum:
                    raise RuntimeError(f'Refusing to change already-frozen asset {target}')
            else:
                shutil.copy2(original, target)
            hashes[name] = checksum
        sources[ds] = dict(dataset=ds, original_files={k:str(v) for k,v in src.items()},
                           asset_dir=str(assets.relative_to(campaign)), sha256=hashes,
                           num_sequences=expected_n[ds], protocol=protocol, training_seed=42,
                           source_machine='local', reporting_checkpoint='final')
    atomic_json(campaign / 'inputs/full_sources.json', sources)
    print('Frozen local seed-42 full sources:', ', '.join(sources))


if __name__ == '__main__':
    main()
