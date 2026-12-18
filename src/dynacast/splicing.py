"""Spliced and factual continuations for recurrent representation learning."""

import torch

from dynacast.bellman import bellman_targets
from dynacast.environment import factual_batch
from dynacast.objectives import (
    allowed_loss,
    boundary_invariance_loss,
    consistency_loss,
    recursive_metric_loss,
)
from dynacast.registers import RegisterState


def core_losses(model, target, env, rng, cfg, family):
    device = model.beta.device
    batch = factual_batch(env, cfg.pair_batch_size, rng, device)
    state = batch["state"]
    other = env.sample_states(cfg.pair_batch_size, rng)
    left = model.encode(batch["history"])
    right = model.encode(env.render_history(other, rng).to(device))
    targets = bellman_targets(model, target, env, state, other, rng, cfg)
    global_loss, typed = recursive_metric_loss(model, left, right, targets)

    # The donor and recipient agree on every coordinate outside the reset.
    reset = env.intervene(state, family)
    changed_history = env.render_history(reset, rng).to(device)
    changed_history[:, 4:] = batch["history"][:, 4:]
    changed = model.encode(changed_history)
    invariant = boundary_invariance_loss(model, left, changed, family)
    splice = RegisterState(
        *(
            y.detach() if i == int(family) else x
            for i, (x, y) in enumerate(zip(left.components(), changed.components()), 1)
        )
    )
    alignment = []
    for _ in range(cfg.depth):
        action = env.optimal_action(reset)
        reset, _ = env.step(reset, action)
        event = env.render_history(reset, rng, action).to(device)
        alignment.append(consistency_loss(model, event, splice, action.to(device)))
        splice = model.update(splice, event[:, :4], action.to(device))

    factual = factual_batch(env, cfg.batch_size, rng, device)
    z = model.encode(factual["history"])
    alignment.append(consistency_loss(model, factual["next_history"], z, factual["action"]))
    return torch.stack(
        [
            global_loss,
            allowed_loss(model, z, factual),
            torch.stack(alignment).mean(),
            typed,
            invariant,
        ]
    )
