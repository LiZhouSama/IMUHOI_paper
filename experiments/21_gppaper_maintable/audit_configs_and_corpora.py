#!/usr/bin/env python3
"""Audit all 5 datasets' published training configs, eval specs, and corpus paths."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import yaml

MAIN = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
R = MAIN / "outputs/IMUHOI++/RNN_cano"

CONFIG_SOURCES = {
    "omomo": {
        "hp": R / "omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/config.yaml",
        "vc_ours": R / "vc_v5_20260930/vc_config_omomo_v5ar.yaml",
        "ot_full": R / "ot_combo_20261110/local/omomo/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        "vc_imuhoi": R / "imuhoi3b_20261008_omomo/vc_config.yaml",
        "ot_imuhoi3b": R / "imuhoi3b_20261012_omomo_unified/vc_imuhoi_ot_3branch/config.yaml",
    },
    "behave": {
        "hp": R / "behave_full_trust_20260911/hp_config.yaml",
        "vc_ours": R / "vc_v5_20260930/vc_config_behave_v5ar.yaml",
        "ot_full": R / "ot_combo_20261110/local/behave/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        "vc_imuhoi": R / "imuhoi3b_20261008_behave/vc_config.yaml",
        "ot_imuhoi3b": R / "imuhoi3b_20261008_behave/vc_imuhoi_ot_3branch/config.yaml",
    },
    "hodome": {
        "hp": R / "remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/hp_config.yaml",
        "vc_ours": R / "remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/vc_config.yaml",
        "ot_full": R / "ot_combo_20261110/local/hodome/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        "vc_imuhoi": R / "remaining3_v5ar_vs_imuhoi3b_20261010/hodome/imuhoi3b/vc_config.yaml",
        "ot_imuhoi3b": R / "remaining3_v5ar_vs_imuhoi3b_20261010/hodome/imuhoi3b/vc_imuhoi_ot_3branch/config.yaml",
    },
    "pahoi": {
        "hp": R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/hp_config.yaml",
        "vc_ours": R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/vc_config.yaml",
        "ot_full": R / "ot_combo_20261110/local/pahoi/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        "vc_imuhoi": R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/imuhoi3b/vc_config.yaml",
        "ot_imuhoi3b": R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/imuhoi3b/vc_imuhoi_ot_3branch/config.yaml",
    },
    "imhd": {
        "hp": R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd/proposed/hp_config.yaml",
        "vc_ours": R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd/proposed/vc_config.yaml",
        "ot_full": R / "ot_combo_20261110/local/imhd/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        "vc_imuhoi": R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd/imuhoi3b/vc_config.yaml",
        "ot_imuhoi3b": R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd/imuhoi3b/vc_imuhoi_ot_3branch/config.yaml",
    },
}


def main() -> None:
    for ds, stages in CONFIG_SOURCES.items():
        print(f"=== DATASET: {ds} ===")
        for stage, path in stages.items():
            assert path.is_file(), f"Missing {ds}/{stage}: {path}"
            cfg = yaml.safe_load(path.read_text())
            ds_cfg = cfg["datasets"][ds]
            print(
                f"  {stage:12s} epochs={cfg.get('epochs')} bs={cfg.get('batch_size')} "
                f"train_datasets={cfg.get('train_datasets')} "
                f"train_path={ds_cfg.get('train_path')} test_path={ds_cfg.get('test_path')} "
                f"full_test={ds_cfg.get('full_sequence_test_path')} "
                f"target_only={cfg.get('target_only')} amp={cfg.get('amp_enabled')}"
            )
        for row in ("full", "imuhoi"):
            spec_path = R / f"paper_hpfix_20261118/specs/main__{row}__{ds}.json"
            assert spec_path.is_file(), f"Missing spec {spec_path}"
            argv = json.loads(spec_path.read_text())["argv"]
            hp = argv[argv.index("--hp_ckpt") + 1]
            vc = argv[argv.index("--vc_ckpt") + 1]
            ot = argv[argv.index("--ot_ckpt") + 1]
            print(f"  spec {row:6s}: hp={Path(hp).name} vc={Path(vc).name} ot={Path(ot).name}")

    # Check base RNN config for Comparisons
    rnn_cfg = yaml.safe_load((MAIN / "configs/IMUHOI_train_rnn.yaml").read_text())
    print("\n=== Comparisons IMUHOI_train_rnn.yaml datasets ===")
    for ds in ("omomo", "imhd", "behave", "hodome", "pahoi"):
        d = rnn_cfg["datasets"][ds]
        root = IMHDFIX if ds == "imhd" else MAIN
        tr = root / d["train_path"]
        te = root / d.get("full_sequence_test_path", d.get("test_path"))
        sbp_tr = MAIN / "Comparisons/tip/sbp_cache" / Path(d["train_path"]).relative_to("process")
        print(
            f"  {ds:8s}: train={len(list(tr.glob('*.pt'))):4d} files ({d['train_path']}), "
            f"test={len(list(te.glob('*.pt'))):4d} files ({d.get('full_sequence_test_path', d.get('test_path'))}), "
            f"sbp_cache={len(list(sbp_tr.glob('*.pt'))) if sbp_tr.exists() else 0:4d}"
        )


if __name__ == "__main__":
    main()
