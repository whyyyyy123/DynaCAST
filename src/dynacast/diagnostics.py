"""Paired intervention responses and component residuals for trained encoders."""

import torch

from dynacast.bellman import bellman_targets
from dynacast.environment import Intervention
from dynacast.tabular import enumerate_states


@torch.no_grad()
def intervention_responses(model, env, seed):
    """Hold observation noise fixed while changing one reset coordinate."""
    state = enumerate_states(env.config)
    device = model.beta.device

    def observe(s):
        return env.render_history(s, torch.Generator().manual_seed(seed)).to(device)

    history = observe(state)
    base = model.encode(history)
    action = model.readout(base)["policy"].argmax(-1)
    report = {}
    for family in Intervention:
        event = observe(env.intervene(state, family))
        changed = model.encode(event)
        distances = model.component_distances(base, changed)
        next_action = model.readout(changed)["policy"].argmax(-1)
        report[family.name] = {
            "observable_change_rate": float((history != event).any(-1).float().mean()),
            "action_change_rate": float((action != next_action).float().mean()),
            "mean_distance": dict(zip(("goal", "world", "plan"), distances.mean(0).tolist())),
        }
    return report


@torch.no_grad()
def residual_profile(model, env, config, seed):
    """Measure errors on fixed random pairs and count which controls maximize the backup."""
    rng = torch.Generator().manual_seed(seed)
    state = enumerate_states(env.config)
    other = state.index(torch.randperm(len(state.goal), generator=rng))
    left, right = [
        model.encode(env.render_history(s, rng).to(model.beta.device)) for s in (state, other)
    ]
    target = bellman_targets(model, model, env, state, other, rng, config)
    components = model.component_distances(left, right)
    delta = (components - target.component_target).abs()
    residual = (components @ model.beta - target.global_target).abs()
    counts = target.maximizing_control.bincount(minlength=len(env.controls)).tolist()
    return {
        "pairs": len(state.goal),
        "mean_absolute_residual": float(residual.mean()),
        "maximum_absolute_residual": float(residual.max()),
        "component_mae": dict(zip(("goal", "world", "plan"), delta.mean(0).tolist())),
        "maximizing_controls": {
            f"{c.intervention.name}/{c.action_class.name}": n for c, n in zip(env.controls, counts)
        },
    }
