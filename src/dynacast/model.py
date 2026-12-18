from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from dynacast.config import DynaCASTConfig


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


class DynaCAST(nn.Module):
    def __init__(self, config: DynaCASTConfig):
        super().__init__()
        self.config = config
        count = 3 * config.register_tokens
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Parameter(
            torch.empty(config.history_length + count, config.d_model)
        )
        self.register_seed = nn.Parameter(torch.empty(3, config.register_tokens, config.d_model))
        layer = nn.TransformerEncoderLayer(
            config.d_model,
            config.nhead,
            config.dim_feedforward,
            config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, config.num_layers, enable_nested_tensor=False)
        self.direct_norm = nn.LayerNorm(config.d_model)
        self.event_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.action_embedding = nn.Embedding(config.num_actions, config.d_model)
        self.goal_update = RegisterUpdate(config.d_model, config.nhead, config.register_tokens)
        self.world_update = RegisterUpdate(config.d_model, config.nhead, config.register_tokens)
        self.plan_update = RegisterUpdate(config.d_model, config.nhead, config.register_tokens)
        self.metrics = nn.ModuleList(ComponentMetric(config.d_model) for _ in range(3))
        self.goal_head = nn.Linear(config.d_model, config.num_goals)
        self.world_head = nn.Linear(config.d_model, config.num_worlds)
        self.route_head = nn.Linear(config.d_model, config.num_routes)
        self.register_buffer("beta", torch.tensor([0.25, 0.5, 0.25]))
        self.effect_head = nn.Linear(4 * config.d_model, 4)
        self.policy_head = nn.Linear(3 * config.d_model, config.num_actions)
        nn.init.normal_(self.position_embedding, std=0.02)
        nn.init.normal_(self.register_seed, std=0.02)

    def encode(self, history: torch.Tensor) -> RegisterState:
        batch = history.shape[0]
        seeds = self.register_seed.unsqueeze(0).expand(batch, -1, -1, -1).flatten(1, 2)
        values = torch.cat((seeds, self.token_embedding(history)), dim=1)
        values = self.direct_norm(self.encoder(values + self.position_embedding[: values.shape[1]]))
        n = self.config.register_tokens
        return RegisterState(values[:, :n], values[:, n : 2 * n], values[:, 2 * n : 3 * n])

    def update(
        self, state: RegisterState, event_tokens: torch.Tensor, action: torch.Tensor
    ) -> RegisterState:
        events = self.event_embedding(event_tokens)
        action_key = self.action_embedding(action).unsqueeze(1)
        goal = self.goal_update(state.goal, torch.cat((events[:, [0, 3]], action_key), dim=1))
        world = self.world_update(state.world, torch.cat((events[:, [1, 3]], action_key), dim=1))
        plan_parents = torch.cat((goal, world, events[:, -2:], action_key), dim=1)
        plan = self.plan_update(state.plan, plan_parents)
        return RegisterState(goal, world, plan)

    def component_distances(self, left: RegisterState, right: RegisterState) -> torch.Tensor:
        return torch.stack(
            [
                metric(x, y)
                for metric, x, y in zip(self.metrics, left.components(), right.components())
            ],
            dim=-1,
        )

    def distance(self, left: RegisterState, right: RegisterState) -> torch.Tensor:
        return self.component_distances(left, right) @ self.beta

    def readout(self, state: RegisterState) -> dict[str, torch.Tensor]:
        pooled = [component.mean(dim=1) for component in state.components()]
        return {
            "goal": self.goal_head(pooled[0]),
            "world": self.world_head(pooled[1]),
            "route": self.route_head(pooled[2]),
            "policy": self.policy_head(torch.cat(pooled, dim=-1)),
        }
