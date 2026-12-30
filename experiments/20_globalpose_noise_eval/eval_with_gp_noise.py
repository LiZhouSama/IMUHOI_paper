#!/usr/bin/env python3
"""Online full-sequence evaluation entry point with GlobalPose 7-IMU noise injection.

Wraps ``eval_batch_online.py`` in-process without modifying shared repository files.
When ``--gp_noise_mode`` is ``gp_paper`` or ``gp_code``, ``IMUDataset._apply_sequence_noise``
is replaced in-process with ``process.gp_imu_noise.apply_globalpose_sequence_noise``.
When ``--gp_noise_mode`` is ``noitom``, ``IMUDataset`` runs unmodified as a parity control.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import dataset.dataset_IMUHOI as dataset_mod
from process.gp_imu_noise import apply_globalpose_sequence_noise, canonical_sequence_noise_key


def _extract_gp_noise_mode(argv: list[str]) -> tuple[str, list[str]]:
    mode = "gp_paper"
    cleaned: list[str] = [argv[0]]
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg == "--gp_noise_mode":
            if i + 1 >= len(argv):
                raise ValueError("--gp_noise_mode requires an argument")
            mode = argv[i + 1].strip().lower()
            i += 2
            continue
        if arg.startswith("--gp_noise_mode="):
            mode = arg.split("=", 1)[1].strip().lower()
            i += 1
            continue
        cleaned.append(arg)
        i += 1
    if mode not in ("noitom", "gp_paper", "gp_code"):
        raise ValueError(f"Unsupported --gp_noise_mode={mode!r}; choose from noitom, gp_paper, gp_code")
    return mode, cleaned


def _install_gp_noise_hook(mode: str) -> None:
    def _gp_apply_sequence_noise(self, seq_data, file_path):
        if not self.simulate_imu_noise:
            return
        if not getattr(self, "_gp_noise_banner_printed", False):
            self._gp_noise_banner_printed = True
            noise_key = canonical_sequence_noise_key(file_path)
            real_path = os.path.realpath(os.path.abspath(file_path))
            print(
                f"[GPNoiseEval] Applying 7-IMU GlobalPose noise mode={mode!r} "
                f"| base_seed={self.simulate_imu_noise_seed}"
            )
            if noise_key != real_path:
                print(f"[GPNoiseEval] Noise key re-rooted: {real_path} -> {noise_key}")
        apply_globalpose_sequence_noise(
            seq_data,
            file_path,
            base_seed=self.simulate_imu_noise_seed,
            mode=mode,
        )

    dataset_mod.IMUDataset._apply_sequence_noise = _gp_apply_sequence_noise


def main() -> int:
    mode, cleaned_argv = _extract_gp_noise_mode(sys.argv)
    print(f"[GPNoiseEval] Selected IMU noise mode: {mode}")
    dataset_mod.sequence_noise_key = canonical_sequence_noise_key
    if mode in ("gp_paper", "gp_code"):
        _install_gp_noise_hook(mode)
    sys.argv = cleaned_argv
    import eval_batch_online

    return int(eval_batch_online.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
