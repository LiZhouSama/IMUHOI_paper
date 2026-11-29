"""Validation curves of the HP learning-rate probes (selection score = pose_reduced + root_trans MSE)."""
import glob
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = sys.argv[1]
for run in sorted(glob.glob(f"{root}/w60_lr*/hp/*/tensorboard_logs")):
    ea = EventAccumulator(run, size_guidance={"scalars": 0})
    ea.Reload()
    pose = {e.step: e.value for e in ea.Scalars("test/pose_reduced")}
    root_t = {e.step: e.value for e in ea.Scalars("test/root_trans")}
    score = {k: pose[k] + root_t[k] for k in pose if k in root_t}
    best = min(score, key=score.get)
    curve = " ".join(f"{k}:{score[k]:.5f}" for k in sorted(score))
    print(f"{run.split('/')[-4]}: best {score[best]:.5f} @ epoch {best} "
          f"(pose {pose[best]:.5f}, root {root_t[best]:.5f})\n  {curve}")
