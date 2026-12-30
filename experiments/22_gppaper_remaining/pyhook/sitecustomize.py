"""Campaign startup hook for 22_gppaper_remaining.

Activated ONLY when prepended to ``PYTHONPATH``:
1. Under NumPy < 2, aliases ``numpy._core*`` -> ``numpy.core*`` so Colab NumPy 2.x
   checkpoints load cleanly on NumPy 1.x environments.
2. Noise protocol via ``IMUHOI_NOISE_MODEL``:
   - ``gp_paper`` / ``gp_code``: patches ``IMUDataset._apply_sequence_noise`` and
     ``Comparisons.common.dataset.apply_main_sequence_noise`` to apply the
     deterministic 7-IMU GlobalPose physical noise stream (seed 42).
   - ``noitom`` or empty/unset: leaves standard Noitom synthetic noise active.
3. All-5 Joint Unified balanced training via ``IMUHOI_UNIFIED_BALANCED=1``:
   - Replaces ``train_loader`` in ``train.rnn.train_utils.create_dataloaders`` with
     a temperature-balanced ``WeightedRandomSampler`` ($w_i = N_{d(i)}^{-0.5}$)
     drawing ``IMUHOI_UNIFIED_STEPS_PER_EPOCH * batch_size`` windows per epoch
     (default 40 steps/epoch).
   - Attaches per-dataset deterministic validation loaders to ``test_loader`` and
     wraps ``BaseTrainer.evaluate``, ``VelocityContactTrainer.evaluate_all_losses``,
     and ``Stage3JointTrainer.evaluate`` so ``best.pt`` / ``best_joint.pt`` and
     early stopping optimize the unweighted 5-dataset macro-mean validation loss.
"""
from __future__ import annotations

import collections
import importlib.abc
import importlib.machinery
import importlib.util
import math
import os
import sys

_THIS_DIR = os.path.realpath(os.path.dirname(__file__))


def _chain_downstream_sitecustomize() -> None:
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
_UNIFIED_BALANCED = os.environ.get("IMUHOI_UNIFIED_BALANCED", "").strip().lower() in ("1", "true", "yes", "on")
_COMP_REPORTED = False

_TARGETS: set[str] = set()
if _NOISE_MODE in ("gp_paper", "gp_code"):
    _TARGETS.update(("dataset.dataset_IMUHOI", "Comparisons.common.dataset"))
elif _NOISE_MODE not in ("", "noitom"):
    raise ValueError(
        f"Unsupported IMUHOI_NOISE_MODEL={_NOISE_MODE!r}; expected 'gp_paper', 'gp_code', 'noitom', or unset."
    )

if _UNIFIED_BALANCED:
    _TARGETS.add("train.rnn.train_utils")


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


def _wrap_two_return_evaluate(cls, attr_name: str = "evaluate") -> None:
    orig_fn = getattr(cls, attr_name, None)
    if orig_fn is None or getattr(orig_fn, "_unified_macro_wrapped", False):
        return

    def _wrapped_eval(self, epoch, *args, **kwargs):
        orig_loader = getattr(self, "test_loader", None)
        per_ds = getattr(orig_loader, "_per_dataset_loaders", None) if orig_loader is not None else None
        if not per_ds:
            return orig_fn(self, epoch, *args, **kwargs)
        results = []
        all_keys: list[str] = []
        try:
            for ds_name, sub_loader in per_ds:
                self.test_loader = sub_loader
                loss_d, comps_d = orig_fn(self, epoch, *args, **kwargs)
                if loss_d is not None:
                    results.append((ds_name, float(loss_d), dict(comps_d or {})))
                    for k in (comps_d or {}):
                        if k not in all_keys:
                            all_keys.append(k)
        finally:
            self.test_loader = orig_loader
        if not results:
            return None, {}
        macro_loss = sum(x[1] for x in results) / len(results)
        macro_comps = {
            k: sum(x[2].get(k, 0.0) for x in results) / len(results)
            for k in all_keys
        }
        parts = " ".join(f"{name}={val:.4f}" for name, val, _ in results)
        print(f" [macro-val ep={epoch}: {parts} -> mean={macro_loss:.4f}]", flush=True)
        return macro_loss, macro_comps

    _wrapped_eval._unified_macro_wrapped = True  # type: ignore[attr-defined]
    setattr(cls, attr_name, _wrapped_eval)


def _wrap_vc_evaluate(cls) -> None:
    orig_fn = getattr(cls, "evaluate_all_losses", None)
    if orig_fn is None or getattr(orig_fn, "_unified_macro_wrapped", False):
        return

    def _wrapped_vc_eval(self, epoch, *args, **kwargs):
        orig_loader = getattr(self, "test_loader", None)
        per_ds = getattr(orig_loader, "_per_dataset_loaders", None) if orig_loader is not None else None
        if not per_ds:
            return orig_fn(self, epoch, *args, **kwargs)
        results = []
        all_keys: list[str] = []
        try:
            for ds_name, sub_loader in per_ds:
                self.test_loader = sub_loader
                u_loss, s_loss, comps_d = orig_fn(self, epoch, *args, **kwargs)
                results.append((ds_name, u_loss, s_loss, dict(comps_d or {})))
                for k in (comps_d or {}):
                    if k not in all_keys:
                        all_keys.append(k)
        finally:
            self.test_loader = orig_loader
        if not results:
            return None, None, {}
        n = len(results)
        macro_u = (
            None if any(r[1] is None for r in results)
            else sum(float(r[1]) for r in results) / n
        )
        macro_s = (
            None if any(r[2] is None for r in results)
            else sum(float(r[2]) for r in results) / n
        )
        macro_comps = {
            k: sum(r[3].get(k, 0.0) for r in results) / n
            for k in all_keys
        }
        shown_key = "u" if macro_u is not None else "s"
        parts = " ".join(
            f"{r[0]}={(r[1] if macro_u is not None else r[2]):.4f}"
            for r in results
            if (r[1] if macro_u is not None else r[2]) is not None
        )
        shown_mean = macro_u if macro_u is not None else (macro_s or 0.0)
        print(f" [macro-val-vc({shown_key}) ep={epoch}: {parts} -> mean={shown_mean:.4f}]", flush=True)
        return macro_u, macro_s, macro_comps

    _wrapped_vc_eval._unified_macro_wrapped = True  # type: ignore[attr-defined]
    cls.evaluate_all_losses = _wrapped_vc_eval


def _install_trainer_macro_wrappers(train_utils_mod) -> None:
    _wrap_two_return_evaluate(train_utils_mod.BaseTrainer, "evaluate")
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        vc_cls = getattr(mod, "VelocityContactTrainer", None)
        if isinstance(vc_cls, type):
            _wrap_vc_evaluate(vc_cls)
        ot_cls = getattr(mod, "Stage3JointTrainer", None)
        if isinstance(ot_cls, type):
            _wrap_two_return_evaluate(ot_cls, "evaluate")


def _patch_train_utils(module) -> None:
    if getattr(module, "_unified_balanced_patched", False):
        return

    orig_create_dataloaders = module.create_dataloaders

    def _balanced_create_dataloaders(cfg, project_root=None):
        _install_trainer_macro_wrappers(module)
        train_loader, test_loader = orig_create_dataloaders(cfg, project_root=project_root)

        if project_root is None:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(module.__file__))))

        train_dataset = train_loader.dataset
        seq_infos = getattr(train_dataset, "sequence_info", [])
        if len(seq_infos) > 0:
            dir_counts = collections.Counter(
                os.path.dirname(os.path.realpath(info["file_path"]))
                for info in seq_infos
            )
            if len(dir_counts) > 1:
                weights = [
                    1.0 / math.sqrt(float(dir_counts[os.path.dirname(os.path.realpath(info["file_path"]))]))
                    for info in seq_infos
                ]
                steps_target = int(os.environ.get("IMUHOI_UNIFIED_STEPS_PER_EPOCH", "40"))
                if getattr(cfg, "debug", False):
                    num_samples = max(int(cfg.batch_size) * 2, len(dir_counts) * 2)
                else:
                    num_samples = steps_target * int(cfg.batch_size)

                sampler = module.WeightedRandomSampler(
                    weights=weights,
                    num_samples=num_samples,
                    replacement=True,
                )
                pin_memory = bool(getattr(cfg, "dataloader_pin_memory", True))
                persistent_workers = (
                    int(cfg.num_workers) > 0
                    and os.environ.get("IMUHOI_PERSISTENT_WORKERS", "1").strip().lower()
                    not in {"0", "false", "no", "off"}
                )
                train_loader = module.DataLoader(
                    train_dataset,
                    batch_size=cfg.batch_size,
                    shuffle=False,
                    sampler=sampler,
                    num_workers=cfg.num_workers,
                    pin_memory=pin_memory,
                    drop_last=True,
                    persistent_workers=persistent_workers,
                )
                total_sqrt = sum(math.sqrt(float(c)) for c in dir_counts.values())
                shares = {
                    os.path.basename(os.path.dirname(d)): f"{c} seqs ({100.0 * math.sqrt(float(c)) / total_sqrt:.1f}%)"
                    for d, c in sorted(dir_counts.items())
                }
                print(
                    f"[IMUHOI_UNIFIED_BALANCED=1] Temperature-balanced sqrt(N) sampler active: "
                    f"num_samples={num_samples} ({len(train_loader)} steps/ep, batch={cfg.batch_size}) | {shares}",
                    flush=True,
                )

        # Build per-dataset deterministic validation loaders for equal-weight macro-mean selection
        train_datasets = getattr(cfg, "train_datasets", None) or list(cfg.datasets.keys())
        if test_loader is not None and len(train_datasets) > 1:
            resolve_bimanual = bool(getattr(cfg, "resolve_bimanual_contact_conflicts", False))
            test_window = int(getattr(cfg, "test_data_window", cfg.test.window))
            per_ds_loaders = []
            for ds_name in train_datasets:
                if ds_name not in cfg.datasets:
                    continue
                ds_cfg = cfg.datasets[ds_name]
                if not hasattr(ds_cfg, "test_path") or not ds_cfg.test_path:
                    continue
                tp = ds_cfg.test_path
                tp_full = tp if os.path.isabs(tp) else os.path.join(project_root, tp)
                if not os.path.exists(tp_full):
                    continue
                sub_ds = module.IMUDataset(
                    data_dir=[tp_full],
                    window_size=test_window,
                    debug=cfg.debug,
                    obj_points_sample_count=int(getattr(cfg, "mesh_downsample_points", 256)),
                    simulate_imu_noise=bool(getattr(cfg, "simulate_imu_noise", False)),
                    simulate_imu_noise_seed=int(getattr(cfg, "simulate_imu_noise_seed", 42)),
                    resolve_bimanual_contact_conflicts=resolve_bimanual,
                    require_canonical_skeleton=bool(getattr(cfg, "require_canonical_skeleton", False)),
                    random_window=not bool(getattr(cfg, "deterministic_test_windows", False)),
                    test_window_tile_frames=getattr(cfg, "test_window_tile_frames", None),
                )
                if len(sub_ds) > 0:
                    sub_loader = module.DataLoader(
                        sub_ds,
                        batch_size=min(int(cfg.batch_size), max(1, len(sub_ds))),
                        shuffle=False,
                        num_workers=0,
                        pin_memory=False,
                        drop_last=False,
                    )
                    per_ds_loaders.append((ds_name, sub_loader))
            if len(per_ds_loaders) > 1:
                test_loader._per_dataset_loaders = per_ds_loaders  # type: ignore[attr-defined]
                summary = ", ".join(f"{n}:{len(ld.dataset)}" for n, ld in per_ds_loaders)
                print(
                    f"[IMUHOI_UNIFIED_BALANCED=1] Equal-weight {len(per_ds_loaders)}-dataset macro-val active ({summary})",
                    flush=True,
                )

        return train_loader, test_loader

    module.create_dataloaders = _balanced_create_dataloaders
    module._install_trainer_macro_wrappers = lambda: _install_trainer_macro_wrappers(module)
    _wrap_two_return_evaluate(module.BaseTrainer, "evaluate")
    module._unified_balanced_patched = True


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
        elif self._fullname == "train.rnn.train_utils":
            _patch_train_utils(module)


class _CampaignMetaFinder(importlib.abc.MetaPathFinder):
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

if _TARGETS:
    sys.meta_path.insert(0, _CampaignMetaFinder())
