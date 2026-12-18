"""Persistent register states, masked attention updates and bounded component distances."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class RegisterState:
    goal: torch.Tensor
    world: torch.Tensor
    plan: torch.Tensor

    def components(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.goal, self.world, self.plan

    def detach(self) -> "RegisterState":
        return RegisterState(*(value.detach() for value in self.components()))


class RegisterUpdate(nn.Module):
    def __init__(self, d_model: int, nhead: int, num_tokens: int):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.num_tokens = num_tokens

    def forward(self, register: torch.Tensor, parents: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attention(register, parents, parents, need_weights=False)
        value = self.norm1(register + attended)
        return self.norm2(value + self.mlp(value))


class ComponentMetric(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.Sigmoid()
        )

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return (self.net(left) - self.net(right)).abs().mean(dim=(-2, -1))
