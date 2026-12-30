"""Subprocess parity tests for the 21_gppaper_maintable loader hook across all 5 datasets."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HOOK_DIR = PROJECT_ROOT / "experiments/21_gppaper_maintable/pyhook"
IMHDFIX_ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")


_CHILD_CHECK_SCRIPT = r"""
import copy
import glob
import json
import os
import shutil
import tempfile
from pathlib import Path
import torch

from process.gp_imu_noise import apply_globalpose_sequence_noise
import dataset.dataset_IMUHOI as main_ds_mod
import Comparisons.common.dataset as comp_ds_mod

assert getattr(main_ds_mod, "_gppaper_patched", False), "dataset.dataset_IMUHOI was not patched!"
assert getattr(comp_ds_mod, "_gppaper_patched", False), "Comparisons.common.dataset was not patched!"

roots = {
    "omomo": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/process/IMUHOI++cano/processed_split_data_OMOMO_full/test",
    "imhd": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix/process/IMUHOI++cano/processed_split_data_IMHD/test",
    "behave": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/process/IMUHOI++cano/processed_split_data_BEHAVE/test",
    "hodome": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/process/IMUHOI++cano/processed_split_data_HODOME/test",
    "pahoi": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/process/IMUHOI++cano/processed_split_data_PAHOI_full/test",
}

summary = {}
with tempfile.TemporaryDirectory() as tmpdir:
    for ds_name, ds_dir in roots.items():
        files = sorted(glob.glob(os.path.join(ds_dir, "*.pt")))
        assert files, f"No .pt files found in {ds_dir}"
        pt_file = files[0]

        # 1. Direct reference via apply_globalpose_sequence_noise
        raw = torch.load(pt_file, map_location="cpu")
        clean_human = raw["human_imu"].float().clone()
        ref_seq = copy.deepcopy(raw)
        apply_globalpose_sequence_noise(ref_seq, pt_file, base_seed=42, mode="gp_paper")

        # 2. Main pipeline IMUDataset (full_sequence=True)
        ds_main = main_ds_mod.IMUDataset(
            data_dir=[ds_dir],
            sequence_paths=[pt_file],
            window_size=60,
            full_sequence=True,
            simulate_imu_noise=True,
            simulate_imu_noise_seed=42,
            random_window=False,
        )
        item_main = ds_main[0]

        # 3. Comparisons IMUDataset (paper protocol: stored + lean)
        ds_comp = comp_ds_mod.IMUDataset(
            data_dir=[ds_dir],
            sequence_paths=[pt_file],
            window_size=60,
            full_sequence=True,
            simulate_imu_noise=True,
            simulate_imu_noise_seed=42,
            random_window=False,
            imu_protocol="imuhoi",
            imu_source="stored",
            lean=True,
        )
        item_comp = ds_comp[0]

        # 4. Simulated Colab checkout path (/tmp/.../content/IMUHOI_gppaper/process/...)
        rel_after_process = pt_file.split("/process/", 1)[1]
        colab_file = Path(tmpdir) / "content/IMUHOI_gppaper/process" / rel_after_process
        colab_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pt_file, colab_file)
        ds_colab = comp_ds_mod.IMUDataset(
            data_dir=[str(colab_file.parent)],
            sequence_paths=[str(colab_file)],
            window_size=60,
            full_sequence=True,
            simulate_imu_noise=True,
            simulate_imu_noise_seed=42,
            random_window=False,
            imu_protocol="imuhoi",
            imu_source="stored",
            lean=True,
        )
        item_colab = ds_colab[0]

        assert item_main["imu_noise_applied"] is True
        assert item_comp["imu_noise_applied"] is True
        assert item_colab["imu_noise_applied"] is True
        assert not torch.equal(item_main["human_imu"], clean_human), f"{ds_name}: noise was not applied!"
        assert torch.equal(item_main["human_imu"], ref_seq["human_imu"]), f"{ds_name}: main != ref human_imu"
        assert torch.equal(item_main["obj_imu"], ref_seq["obj_imu"]), f"{ds_name}: main != ref obj_imu"
        assert torch.equal(item_main["human_imu"], item_comp["human_imu"]), f"{ds_name}: main != comp human_imu"
        assert torch.equal(item_main["obj_imu"], item_comp["obj_imu"]), f"{ds_name}: main != comp obj_imu"
        assert torch.equal(item_main["human_imu"], item_colab["human_imu"]), f"{ds_name}: local != colab human_imu"
        assert torch.equal(item_main["obj_imu"], item_colab["obj_imu"]), f"{ds_name}: local != colab obj_imu"

        summary[ds_name] = {
            "file": os.path.basename(pt_file),
            "frames": int(item_main["human_imu"].shape[0]),
            "human_diff_vs_clean_max": float((item_main["human_imu"] - clean_human).abs().max().item()),
        }

print("PARITY_OK " + json.dumps(summary))
"""


def test_gppaper_hook_parity_all_5_datasets():
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{HOOK_DIR}:{PROJECT_ROOT}"
    env["IMUHOI_NOISE_MODEL"] = "gp_paper"
    env["CUDA_VISIBLE_DEVICES"] = ""
    res = subprocess.run(
        [sys.executable, "-c", _CHILD_CHECK_SCRIPT],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "PARITY_OK " in res.stdout, res.stdout


def test_hook_inactive_when_env_unset():
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{HOOK_DIR}:{PROJECT_ROOT}"
    env.pop("IMUHOI_NOISE_MODEL", None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import dataset.dataset_IMUHOI as m, Comparisons.common.dataset as c; "
        "assert not getattr(m, '_gppaper_patched', False); "
        "assert not getattr(c, '_gppaper_patched', False); "
        "print('INACTIVE_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "INACTIVE_OK" in res.stdout
