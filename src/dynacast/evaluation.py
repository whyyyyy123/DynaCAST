"""Held-out prediction, metric and deployment measurements."""

import torch

from dynacast.bellman import bellman_targets
from dynacast.environment import Intervention, factual_batch
from dynacast.policy import rollout


@torch.no_grad()
def evaluate(model, environment, generator, device, cfg):
    model.eval()
    batch = factual_batch(environment, 64, generator, device)
    encoded = model.encode(batch["history"])
    output = model.readout(encoded)
    metrics = {
        key + "_accuracy": float(
            (output[key].argmax(-1) == batch[key if key != "policy" else "action"]).float().mean()
        )
        for key in ("goal", "world", "route", "policy")
    }
    state = batch["state"]
    donor = environment.sample_states(len(state.goal), generator)
    targets = bellman_targets(model, model, environment, state, donor, generator, cfg)
    distance = model.distance(
        encoded, model.encode(environment.render_history(donor, generator).to(device))
    )
    metrics["heldout_operator_residual"] = float((distance - targets.global_target).abs().mean())
    metrics["target_additivity_error"] = float(
        (targets.global_target - targets.component_target @ model.beta).abs().max()
    )
    for family, name in (
        (Intervention.GOAL, "goal"),
        (Intervention.WORLD, "world"),
        (Intervention.ROUTE, "route"),
    ):
        changed = environment.intervene(state, family)
        changed_output = model.readout(
            model.encode(environment.render_history(changed, generator).to(device))
        )
        metrics[f"{name}_intervention_accuracy"] = float(
            (changed_output[name].argmax(-1) == getattr(changed, name).to(device)).float().mean()
        )
    metrics["deployment_success"] = float(
        rollout(model, environment, state, generator, cfg.depth)[-1].mean()
    )
    return metrics
