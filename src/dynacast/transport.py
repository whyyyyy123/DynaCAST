from __future__ import annotations

import math

import torch


def pairwise_l1(
    left: torch.Tensor, right: torch.Tensor, weights: torch.Tensor | None = None
) -> torch.Tensor:
    cost = (left.unsqueeze(-2) - right.unsqueeze(-3)).abs()
    if weights is not None:
        cost = cost * weights
    return cost.sum(dim=-1)


def sinkhorn_coupling(cost: torch.Tensor, epsilon: float, iterations: int) -> torch.Tensor:
    """Uniform entropic OT coupling; returned coupling is a stopped witness."""
    rows, cols = cost.shape[-2:]
    kernel = (cost.amin((-1, -2), keepdim=True) - cost) / epsilon
    v = torch.zeros_like(cost[..., 0, :])
    for _ in range(iterations):
        u = -math.log(rows) - (kernel + v.unsqueeze(-2)).logsumexp(-1)
        v = -math.log(cols) - (kernel + u.unsqueeze(-1)).logsumexp(-2)
    return (kernel + u.unsqueeze(-1) + v.unsqueeze(-2)).exp().detach()


def witness_cost(coupling: torch.Tensor, ground_cost: torch.Tensor) -> torch.Tensor:
    return (coupling * ground_cost).sum(dim=(-2, -1))
