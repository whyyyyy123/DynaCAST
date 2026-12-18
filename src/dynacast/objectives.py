from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from dynacast.config import TrainingConfig
from dynacast.environment import DeliverySCM, Intervention, PhysicalState
from dynacast.model import DynaCAST, RegisterState
from dynacast.transport import pairwise_l1, sinkhorn_coupling, witness_cost


@dataclass
class BellmanTargets:
    global_target: torch.Tensor
    component_target: torch.Tensor
    maximizing_control: torch.Tensor


def _pairwise_component_metric(
    model: DynaCAST, left: RegisterState, right: RegisterState
) -> torch.Tensor:
    return torch.stack(
        [
            (metric.net(x)[:, :, None] - metric.net(y)[:, None, :]).abs().mean((-2, -1))
            for x, y, metric in zip(left.components(), right.components(), model.metrics)
        ],
        -1,
    )


@torch.no_grad()
def bellman_targets(
    online: DynaCAST,
    target: DynaCAST,
    environment: DeliverySCM,
    left_state: PhysicalState,
    right_state: PhysicalState,
    generator: torch.Generator,
    train: TrainingConfig,
) -> BellmanTargets:
    device = next(online.parameters()).device
    partition = environment.signal_partition.to(device)
    beta = online.beta
    global_candidates = []
    typed_candidates = []
    for control in environment.controls:
        left = environment.execute(left_state, control, train.continuations, generator)
        right = environment.execute(right_state, control, train.continuations, generator)
        left_signal, right_signal = left.signal.to(device), right.signal.to(device)
        component_signal_cost = torch.stack(
            [pairwise_l1(left_signal, right_signal, partition[:, index]) for index in range(3)],
            dim=-1,
        )
        global_signal_cost = (component_signal_cost * beta).sum(dim=-1)
        signal_coupling = sinkhorn_coupling(
            global_signal_cost, train.sinkhorn_epsilon, train.sinkhorn_iterations
        )
        signal_parts = torch.stack(
            [
                witness_cost(signal_coupling, component_signal_cost[..., index])
                for index in range(3)
            ],
            dim=-1,
        )

        batch, samples, length = left.next_history.shape
        left_encoded = target.encode(left.next_history.to(device).reshape(batch * samples, length))
        right_encoded = target.encode(
            right.next_history.to(device).reshape(batch * samples, length)
        )
        left_encoded = RegisterState(
            *(x.reshape(batch, samples, *x.shape[1:]) for x in left_encoded.components())
        )
        right_encoded = RegisterState(
            *(x.reshape(batch, samples, *x.shape[1:]) for x in right_encoded.components())
        )
        component_next_cost = _pairwise_component_metric(target, left_encoded, right_encoded)
        global_next_cost = (component_next_cost * beta).sum(dim=-1)
        next_coupling = sinkhorn_coupling(
            global_next_cost, train.sinkhorn_epsilon, train.sinkhorn_iterations
        )
        next_parts = torch.stack(
            [witness_cost(next_coupling, component_next_cost[..., index]) for index in range(3)],
            dim=-1,
        )
        typed = (1.0 - online.config.gamma) * signal_parts + online.config.gamma * next_parts
        typed_candidates.append(typed)
        global_candidates.append(
            (1 - online.config.gamma) * witness_cost(signal_coupling, global_signal_cost)
            + online.config.gamma * witness_cost(next_coupling, global_next_cost)
        )

    global_stack = torch.stack(global_candidates, dim=1)
    typed_stack = torch.stack(typed_candidates, dim=1)
    maximizing = global_stack.argmax(dim=1)
    batch_index = torch.arange(global_stack.shape[0], device=device)
    typed = typed_stack[batch_index, maximizing]
    return BellmanTargets(global_stack[batch_index, maximizing], typed, maximizing)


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
