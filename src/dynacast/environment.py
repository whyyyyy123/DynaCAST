from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch

from dynacast.config import EnvironmentConfig


class Intervention(IntEnum):
    IDENTITY = 0
    GOAL = 1
    WORLD = 2
    ROUTE = 3


@dataclass(frozen=True)
class CanonicalControl:
    intervention: Intervention
    action_class: int


@dataclass
class PhysicalState:
    goal: torch.Tensor
    world: torch.Tensor
    route: torch.Tensor

    def index(self, index: torch.Tensor) -> "PhysicalState":
        return PhysicalState(self.goal[index], self.world[index], self.route[index])


@dataclass
class ContinuationBatch:
    next_history: torch.Tensor
    signal: torch.Tensor


class Action(IntEnum):
    INSPECT = 0
    UNLOCK = 1
    MOVE = 2
    DELIVER = 3


class DeliverySCM:
    """A courier chooses between a gated shortcut and an open detour.

    World codes pack location, key possession and the gate lock. Inspection
    obtains the key and reveals the lock. Both routes deliver to the same goal.
    """

    signal_partition = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]]
    )

    def __init__(self, config: EnvironmentConfig):
        self.config = config
        self.controls = tuple(CanonicalControl(j, a) for j in Intervention for a in Action)

    def sample_states(self, batch_size, generator):
        return PhysicalState(
            *(
                torch.randint(n, (batch_size,), generator=generator)
                for n in (self.config.num_goals, self.config.num_worlds, 2)
            )
        )

    def optimal_action(self, state):
        at_goal = state.world // 4 == state.goal
        blocked = (state.route == 0) & (state.world % 2 == 1)
        # An unseen gate must be inspected even if it happens to be open.
        inspect = (state.route == 0) & (state.world % 4 < 2)
        return torch.where(
            at_goal,
            int(Action.DELIVER),
            torch.where(
                inspect,
                int(Action.INSPECT),
                torch.where(blocked, int(Action.UNLOCK), int(Action.MOVE)),
            ),
        )

    def render_history(self, state, generator, action=None):
        cfg = self.config
        base = cfg.vocab_size - cfg.noise_vocab_size
        tokens = torch.randint(
            base, cfg.vocab_size, (len(state.goal), cfg.history_length), generator=generator
        )
        tokens[:, 0] = 1 + state.goal
        visible = torch.where(state.world % 4 < 2, state.world & ~1, state.world)
        tokens[:, 1] = 1 + cfg.num_goals + visible
        tokens[:, 2] = 1 + cfg.num_goals + cfg.num_worlds + state.route
        tokens[:, 3] = 0 if action is None else base - cfg.num_actions + action
        return tokens

    def intervene(self, state, family):
        if family == Intervention.GOAL:
            return PhysicalState((state.goal + 1) % self.config.num_goals, state.world, state.route)
        if family == Intervention.WORLD:
            return PhysicalState(state.goal, state.world ^ 1, state.route)
        if family == Intervention.ROUTE:
            return PhysicalState(state.goal, state.world, 1 - state.route)
        return state

    def step(self, state, action):
        world = state.world
        position, flags = world // 4, world % 4
        inspect = action == Action.INSPECT
        unlock = (action == Action.UNLOCK) & (flags == 3)
        # Frozen singleton binding: move to the requested destination by the
        # active route, unlock the gate, or deliver at the requested address.
        move = (action == Action.MOVE) & ((state.route == 1) | (flags % 2 == 0))
        success = (action == Action.DELIVER) & (position == state.goal)
        updated = torch.where(inspect, world | 2, world)
        updated = torch.where(unlock, world & ~1, updated)
        updated = torch.where(move, state.goal * 4 + flags, updated)
        feasible = inspect | unlock | move | success
        route_response = move & (state.route == 1)
        signal = torch.stack((success, feasible, updated != world, route_response), -1).float()
        return PhysicalState(state.goal, updated, state.route), signal

    def execute(self, state, control, continuations, generator):
        reset = self.intervene(state, control.intervention)
        action = torch.full_like(reset.goal, control.action_class)
        successor, signal = self.step(reset, action)
        idx = torch.arange(len(action)).repeat_interleave(continuations)
        history = self.render_history(successor.index(idx), generator, action[idx])
        return ContinuationBatch(
            history.view(len(action), continuations, -1),
            signal[:, None].expand(-1, continuations, -1),
        )

    def factual_batch(self, batch_size, generator):
        state = self.sample_states(batch_size, generator)
        action = self.optimal_action(state)
        successor, signal = self.step(state, action)
        return dict(
            state=state,
            history=self.render_history(state, generator),
            goal=state.goal,
            world=state.world,
            route=state.route,
            action=action,
            signal=signal,
            next_history=self.render_history(successor, generator, action),
        )


def factual_batch(env, n, rng, device):
    batch = env.factual_batch(n, rng)
    return {k: v if k == "state" else v.to(device) for k, v in batch.items()}
