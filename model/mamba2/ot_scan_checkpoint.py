"""Rematerialize a full closed-loop OT training scan one frame segment at a time."""
from contextvars import ContextVar

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from torch.utils.checkpoint import checkpoint

from model.rnn.online import slice_time_value


# Local to this replay invocation (also safe across threads/async tasks).
# Do not toggle persistent flags on shared modules during autograd backward.
IN_OT_SEGMENT = ContextVar('in_ot_segment', default=False)
_TENSOR = object()


def _flatten(tree):
    """Separate tensor arguments from immutable metadata; keep no tensor in the spec."""
    leaves, structure = tree_flatten(tree)
    tensors = tuple(x for x in leaves if isinstance(x, torch.Tensor))
    metadata = tuple(_TENSOR if isinstance(x, torch.Tensor) else x for x in leaves)
    return tensors, (metadata, structure)


def _restore(tensors, spec):
    metadata, structure = spec
    tensors = iter(tensors)
    return tree_unflatten([next(tensors) if m is _TENSOR else m for m in metadata], structure)


# These tensors are read at [:, time_index] by the base/v2 step (including its
# helpers). Init vectors and sequence-level fields are intentionally excluded:
# a vector of width 3 is not a three-frame sequence. The optional dictionaries
# hold per-frame streams prepared before the scan, never module state.
_STEP_STREAMS = (
    'prediction_input', 'lhand_position', 'rhand_position', 'obj_rotm',
    'obj_vel_input', 'pred_hand_contact_prob', 'static_gate', 'closure',
    'state_trust', 'grasp', 'bigrasp', 'feedback_prev_obj_trans',
    'feedback_prev_prev_obj_trans', 'feedback_prev_obj_delta',
    'feedback_injection_mask', 'feedback_perturbation', 'v2_filter_known',
    'bigrasp_known', 'grasp_known', 'anchor_known',
)


def _segment(step, context, state, known):
    # This invocation owns its specs. Never close over a previous/next state
    # or the enclosing loop's changing time bounds: backward runs in reverse.
    args, in_spec = _flatten((state, context, known))
    out_spec = []

    def run_frames(*flat):
        current, ctx, hints = _restore(flat, in_spec)
        collected = {}
        for t in range(ctx['seq_len']):
            pred, current = step(ctx, t, current, **{k: v[:, t] for k, v in hints.items()})
            for key, value in pred.items():
                collected.setdefault(key, []).append(value)
        result = {k: torch.stack(values, dim=1) for k, values in collected.items()}
        tensors, spec = _flatten((result, current))
        if not out_spec:
            out_spec.append(spec)  # excludes all tensors, including SSM states
        return tensors

    def replay(*flat):
        token = IN_OT_SEGMENT.set(True)
        try:
            return run_frames(*flat)
        finally:
            IN_OT_SEGMENT.reset(token)

    # A reentrant segment runs its first forward under no_grad. In particular,
    # nested per-block checkpoints cannot accidentally keep *every frame's*
    # SSM inputs alive. Its differentiable replay saves only this segment's
    # per-frame activations, so the mixer need not be computed a third time.
    # Handle a frozen upstream/seed without marking physical inputs trainable.
    if not any(x.requires_grad for x in args):
        args += (args[0].new_empty(0, dtype=torch.float32, requires_grad=True),)
    flat = checkpoint(replay, *args, use_reentrant=True, preserve_rng_state=True)
    return _restore(flat, out_spec[0])


def checkpoint_ot_scan(step, context, state, known_pos, known_mask, known_weights,
                       known_weights_mask, segment_frames):
    """Run complete training windows only; the caller guards eval/prefix paths."""
    batch, length = context['batch_size'], context['seq_len']
    if segment_frames < 1 or length < 1:
        raise ValueError('Checkpointed OT scan needs a positive window and segment length')
    streams = {k: context[k] for k in _STEP_STREAMS if k in context}
    known = dict(known_obj_trans=known_pos, known_mask=known_mask,
                 known_weights=known_weights, known_weights_mask=known_weights_mask)
    chunks = {}
    for start in range(0, length, segment_frames):
        end = min(start + segment_frames, length)
        ctx = slice_time_value(streams, start, end, batch, length)
        ctx.update(seq_len=end - start, batch_size=batch, feedback_mode=context.get('feedback_mode', 'normal'))
        hints = {k: v[:, start:end] for k, v in known.items()}
        output, state = _segment(step, ctx, state, hints)
        for key, value in output.items():
            chunks.setdefault(key, []).append(value)
    return {k: torch.cat(values, 1) for k, values in chunks.items()}, state
