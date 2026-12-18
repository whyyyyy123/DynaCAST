from __future__ import annotations

import torch
from torch import nn

from dynacast.bellman import BellmanTargets
from dynacast.environment import Intervention, PhysicalState
from dynacast.model import DynaCAST
from dynacast.registers import RegisterState


def allowed_loss(
    model: DynaCAST, encoded: RegisterState, batch: dict[str, torch.Tensor | PhysicalState]
) -> torch.Tensor:
    outputs = model.readout(encoded)
    return (
        nn.functional.cross_entropy(outputs["goal"], batch["goal"])
        + nn.functional.cross_entropy(outputs["world"], batch["world"])
        + nn.functional.cross_entropy(outputs["route"], batch["route"])
    )


def factual_loss(model, encoded, batch):
    pooled = [x.mean(1) for x in encoded.components()]
    effects = model.effect_head(torch.cat([*pooled, model.action_embedding(batch["action"])], -1))
    return (
        allowed_loss(model, encoded, batch)
        + nn.functional.cross_entropy(model.readout(encoded)["policy"], batch["action"])
        + nn.functional.binary_cross_entropy_with_logits(effects, batch["signal"])
    )


def consistency_loss(
    model: DynaCAST, next_history: torch.Tensor, state: RegisterState, action: torch.Tensor
) -> torch.Tensor:
    direct = model.encode(next_history)
    recurrent = model.update(state, next_history[:, :4], action)
    token = (
        sum(
            nn.functional.mse_loss(x, y)
            for x, y in zip(direct.components(), recurrent.components())
        )
        / 3.0
    )
    metric = model.distance(direct, recurrent).square().mean()
    direct_policy = model.readout(direct)["policy"].log_softmax(-1)
    recurrent_policy = model.readout(recurrent)["policy"].log_softmax(-1)
    midpoint = torch.logsumexp(torch.stack((direct_policy, recurrent_policy)), dim=0) - torch.log(
        torch.tensor(2.0, device=next_history.device)
    )
    policy = 0.5 * (
        nn.functional.kl_div(midpoint, direct_policy, log_target=True, reduction="batchmean")
        + nn.functional.kl_div(midpoint, recurrent_policy, log_target=True, reduction="batchmean")
    )
    return (token + metric + policy) / 3.0


def recursive_metric_loss(
    model: DynaCAST,
    left: RegisterState,
    right: RegisterState,
    targets: BellmanTargets,
) -> tuple[torch.Tensor, torch.Tensor]:
    component = model.component_distances(left, right)
    return (
        nn.functional.mse_loss(component @ model.beta, targets.global_target),
        nn.functional.mse_loss(component, targets.component_target),
    )


def boundary_invariance_loss(
    model: DynaCAST, base: RegisterState, changed: RegisterState, family: Intervention
) -> torch.Tensor:
    distances = model.component_distances(base, changed)
    preserved = {
        Intervention.GOAL: (1,),
        Intervention.WORLD: (0,),
        Intervention.ROUTE: (0, 1),
    }.get(family, (0, 1, 2))
    return distances[:, preserved].sum(-1).mean()
