"""First-step diagnostics for the training comparison (imported by run_train.py when TRAINPAR_DUMP is set).

Records, for locating a mismatch between two code trees:
  * the first output dict of every model class in model.rnn (first 64 batch rows of each tensor),
  * the gradients handed to clip_grad_norm_ on the first step of each training stage.
The record is written once, at interpreter exit.
"""
import atexit
import functools
import importlib

import torch
import torch.nn.utils as nn_utils

MODULES = ("human_pose", "velocity_contact_v4", "velocity_contact_v5", "velocity_contact_IMUHOI",
           "object_trans", "object_trans_v2", "object_trans_IMUHOI")


def install(dump_path):
    record = {"forward": {}, "grads": {}}

    def keep(value):
        value = value.detach()
        if value.dim() >= 2 and value.shape[0] > 64:
            value = value[:64]
        return value.cpu().clone()

    def wrap(cls, method):
        original = cls.__dict__.get(method)
        if not callable(original):
            return

        @functools.wraps(original)
        def wrapper(self, *args, **kwargs):
            out = original(self, *args, **kwargs)
            key = f"{type(self).__name__}.{cls.__name__}.{method}"
            if key not in record["forward"] and isinstance(out, dict):
                record["forward"][key] = {name: keep(v) for name, v in out.items() if isinstance(v, torch.Tensor)}
            return out

        setattr(cls, method, wrapper)

    for name in MODULES:
        module = importlib.import_module(f"model.rnn.{name}")
        for cls in list(vars(module).values()):
            if isinstance(cls, type) and issubclass(cls, torch.nn.Module) and cls.__module__ == module.__name__:
                for method in ("forward", "inference"):
                    wrap(cls, method)

    native_clip = nn_utils.clip_grad_norm_
    state = {"count": None, "calls": 0}

    def clip(parameters, max_norm, *args, **kwargs):
        params = list(parameters)
        state["calls"] += 1
        if len(params) != state["count"]:  # first step of a stage: the set of trained parameters changes
            state["count"] = len(params)
            record["grads"][f"call{state['calls']}_{len(params)}params"] = [
                None if p.grad is None else p.grad.detach().cpu().clone() for p in params]
        return native_clip(params, max_norm, *args, **kwargs)

    nn_utils.clip_grad_norm_ = clip
    atexit.register(lambda: torch.save(record, dump_path))
