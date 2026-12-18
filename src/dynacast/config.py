from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class EnvironmentConfig:
    num_goals: int = 3
    history_length: int = 8
    noise_vocab_size: int = 8
    num_routes: ClassVar[int] = 2
    num_actions: ClassVar[int] = 4

    @property
    def num_worlds(self) -> int:
        return 4 * self.num_goals

    @property
    def vocab_size(self) -> int:
        return (
            1
            + self.num_goals
            + self.num_worlds
            + self.num_routes
            + self.num_actions
            + self.noise_vocab_size
        )

    def validate(self) -> None:
        if self.num_goals < 2 or self.history_length < 4 or self.noise_vocab_size < 1:
            raise ValueError("Delivery requires two destinations and four observation fields")


@dataclass(frozen=True)
class DynaCASTConfig:
    vocab_size: int
    num_goals: int
    num_worlds: int
    num_routes: int
    num_actions: int
    history_length: int
    d_model: int = 48
    register_tokens: int = 4
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 96
    dropout: float = 0.0
    gamma: float = 0.95

    def validate(self) -> None:
        if self.d_model % self.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        if self.register_tokens < 1 or self.num_layers < 1:
            raise ValueError("register_tokens and num_layers must be positive")
        if not 0.0 <= self.dropout < 1.0 or not 0.0 < self.gamma < 1.0:
            raise ValueError("dropout or gamma is outside its valid range")


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 17
    device: str = "auto"
    batch_size: int = 32
    pair_batch_size: int = 24
    depth: int = 4
    continuations: int = 16
    stage1_steps: int = 800
    stage2_steps: int = 1600
    stage3_steps: int = 600
    representation_lr: float = 2e-5
    policy_lr: float = 5e-6
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    ema_decay: float = 0.99
    sinkhorn_epsilon: float = 0.05
    sinkhorn_iterations: int = 50
    policy_group_size: int = 8
    policy_clip: float = 0.2

    def validate(self) -> None:
        if self.batch_size < 1 or self.continuations < 1:
            raise ValueError("batch_size and continuations must be positive")
        if min(self.stage1_steps, self.stage2_steps, self.stage3_steps) < 0:
            raise ValueError("training steps cannot be negative")
        if self.representation_lr <= 0 or self.policy_lr <= 0 or not 0.0 < self.ema_decay < 1.0:
            raise ValueError("learning rates must be positive and ema_decay in (0, 1)")
        if self.policy_group_size < 2 or not 0.0 < self.policy_clip < 1.0:
            raise ValueError("policy_group_size must be >=2 and policy_clip in (0, 1)")
