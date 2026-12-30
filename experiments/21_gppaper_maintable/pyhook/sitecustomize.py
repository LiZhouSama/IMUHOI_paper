"""Campaign startup hook for 21_gppaper_maintable.

Activated ONLY when prepended to ``PYTHONPATH``:
1. Under NumPy < 2 (local WSL SAGE env), aliases ``numpy._core*`` -> ``numpy.core*``
   so checkpoints saved on Colab (NumPy 2.x) load directly via ``torch.load``.
2. When ``IMUHOI_NOISE_MODEL`` is set to ``gp_paper`` (or ``gp_code``), installs a
   ``sys.meta_path`` post-import hook that transparently patches:
     - ``dataset.dataset_IMUHOI.IMUDataset._apply_sequence_noise``
     - ``Comparisons.common.dataset.apply_main_sequence_noise``
   so every training and evaluation script in both the main RNN pipeline and
   ``Comparisons`` consumes the exact deterministic 7-IMU GlobalPose physical
   noise stream without modifying any tracked repository file.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys

_THIS_DIR = os.path.realpath(os.path.dirname(__file__))


def _chain_downstream_sitecustomize() -> None:
    """Execute any system sitecustomize shadowed on sys.path."""
    search_paths = [
        p for p in sys.path
        if p and os.path.realpath(p) != _THIS_DIR
    ]
    try:
        spec = importlib.machinery.PathFinder.find_spec("sitecustomize", search_paths)
        if spec is not None and spec.origin and os.path.realpath(os.path.dirname(spec.origin)) != _THIS_DIR:
            if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
    except Exception:
        pass


def _install_numpy2_compat_aliases() -> None:
    """Allow NumPy 1.x environments to unpickle NumPy 2.x RNG/scalar checkpoints."""
    try:
        import numpy as np
        if int(str(np.__version__).split(".")[0]) < 2:
            import numpy.core  # noqa: F401
            import numpy.core.multiarray  # noqa: F401
            import numpy.core.umath  # noqa: F401
            import numpy.core.numeric  # noqa: F401
            for name, mod in list(sys.modules.items()):
                if name == "numpy.core" or name.startswith("numpy.core."):
                    alias = "numpy._core" + name[len("numpy.core"):]
                    sys.modules.setdefault(alias, mod)
    except Exception:
        pass


_NOISE_MODE = os.environ.get("IMUHOI_NOISE_MODEL", "").strip().lower()
_TARGETS = {"dataset.dataset_IMUHOI", "Comparisons.common.dataset"}
_COMP_REPORTED = False


def _patch_dataset_imuhoi(module) -> None:
    if getattr(module, "_gppaper_patched", False):
        return

    def _gp_apply_sequence_noise(self, seq_data, file_path):
        if not self.simulate_imu_noise:
            return
        from process.gp_imu_noise import (
            apply_globalpose_sequence_noise,
            canonical_sequence_noise_key,
        )
        noise_key = canonical_sequence_noise_key(file_path)
        if not getattr(self, "_noise_key_reported", False):
            self._noise_key_reported = True
            print(
                f"[IMUHOI_NOISE_MODEL={_NOISE_MODE}] IMUDataset 7-IMU GlobalPose noise active "
                f"(seed={self.simulate_imu_noise_seed}, key={noise_key})",
                flush=True,
            )
        apply_globalpose_sequence_noise(
            seq_data,
            file_path,
            base_seed=self.simulate_imu_noise_seed,
            mode=_NOISE_MODE,
        )

    module.IMUDataset._apply_sequence_noise = _gp_apply_sequence_noise
    module._gppaper_patched = True


def _patch_comparisons_dataset(module) -> None:
    if getattr(module, "_gppaper_patched", False):
        return

    def _gp_apply_main_sequence_noise(seq_data, file_path, base_seed, noise_cfg) -> bool:
        global _COMP_REPORTED
        from process.gp_imu_noise import (
            apply_globalpose_sequence_noise,
            canonical_sequence_noise_key,
        )
        noise_key = canonical_sequence_noise_key(file_path)
        if not _COMP_REPORTED:
            _COMP_REPORTED = True
            print(
                f"[IMUHOI_NOISE_MODEL={_NOISE_MODE}] Comparisons 7-IMU GlobalPose noise active "
                f"(seed={base_seed}, key={noise_key})",
                flush=True,
            )
        apply_globalpose_sequence_noise(
            seq_data,
            file_path,
            base_seed=base_seed,
            mode=_NOISE_MODE,
        )
        return True

    module.apply_main_sequence_noise = _gp_apply_main_sequence_noise
    module._gppaper_patched = True


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, orig_loader, fullname: str):
        self._orig_loader = orig_loader
        self._fullname = fullname

    def create_module(self, spec):
        if hasattr(self._orig_loader, "create_module"):
            return self._orig_loader.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig_loader.exec_module(module)
        if self._fullname == "dataset.dataset_IMUHOI":
            _patch_dataset_imuhoi(module)
        elif self._fullname == "Comparisons.common.dataset":
            _patch_comparisons_dataset(module)


class _GPNoiseMetaFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._in_progress: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _TARGETS or fullname in self._in_progress:
            return None
        self._in_progress.add(fullname)
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PatchingLoader(spec.loader, fullname)
                    return spec
            return None
        finally:
            self._in_progress.discard(fullname)


_chain_downstream_sitecustomize()
_install_numpy2_compat_aliases()

if _NOISE_MODE in ("gp_paper", "gp_code"):
    sys.meta_path.insert(0, _GPNoiseMetaFinder())
elif _NOISE_MODE:
    raise ValueError(
        f"Unsupported IMUHOI_NOISE_MODEL={_NOISE_MODE!r}; expected 'gp_paper', 'gp_code', or unset."
    )
