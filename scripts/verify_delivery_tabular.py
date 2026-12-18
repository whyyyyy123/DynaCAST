"""Check the exact physical-state quotient of the finite delivery environment."""

import itertools
import json
from pathlib import Path

import torch

from dynacast.cli import load_config
from dynacast.environment import DeliverySCM, Intervention, PhysicalState


def main():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]
    cfg, _ = load_config(root / "configs/dynacast-delivery.yaml", smoke=True)
    env = DeliverySCM(cfg)
    coordinates = torch.tensor(
        list(itertools.product(range(cfg.num_goals), range(cfg.num_worlds), range(cfg.num_routes)))
    )
    physical = PhysicalState(*coordinates.unbind(dim=1))
    next_ids, signals = [], []
    for control in env.controls:
        reset = env.intervene(physical, control.intervention)
        successor, signal = env.step(reset, torch.full_like(reset.goal, control.action_class))
        next_ids.append(
            (successor.goal * cfg.num_worlds + successor.world) * cfg.num_routes + successor.route
        )
        signals.append(signal.double())
    next_ids = torch.stack(next_ids)
    signals = torch.stack(signals)
    immediate = (signals[:, :, None] - signals[:, None, :]).abs().mean(-1)
    gamma = 0.95
    distance = torch.zeros((len(coordinates), len(coordinates)), dtype=torch.float64)

    def backup(d):
        continuation = d[next_ids[:, :, None], next_ids[:, None, :]]
        return ((1 - gamma) * immediate + gamma * continuation).amax(0)

    for iteration in range(1000):
        updated = backup(distance)
        change = (updated - distance).abs().max().item()
        distance = updated
        if change < 1e-11:
            break
    residual = (backup(distance) - distance).abs().max().item()
    assert residual < 1e-10
    error = residual / (1 - gamma)
    reward = signals[0].mean(-1)
    next_policy = next_ids[0]
    identity = torch.tensor([c.intervention == Intervention.IDENTITY for c in env.controls])
    agent = torch.zeros_like(reward)

    def optimal_backup(v):
        return ((1 - gamma) * signals[identity].mean(-1) + gamma * v[next_ids[identity]]).amax(0)

    for _ in range(1000):
        updated = optimal_backup(agent)
        if (updated - agent).abs().max() < 1e-11:
            break
        agent = updated
    agent_violation = ((agent[:, None] - agent[None, :]).abs() - distance).max().item()
    assert agent_violation < 1e-8
    value = torch.zeros(len(coordinates), dtype=torch.float64)
    for _ in range(1000):
        updated = (1 - gamma) * reward + gamma * value[next_policy]
        change = (updated - value).abs().max().item()
        value = updated
        if change < 1e-11:
            break
    value_residual = ((1 - gamma) * reward + gamma * value[next_policy] - value).abs().max().item()
    gap = (value[:, None] - value[None, :]).abs()
    triangle = max(
        (distance - distance[:, k, None] - distance[k, None, :]).max().item()
        for k in range(len(coordinates))
    )
    violation = (gap - distance).clamp_min(0).max().item()
    symmetry = (distance - distance.T).abs().max().item()
    diagonal = distance.diag().abs().max().item()
    assert max(triangle, symmetry, diagonal) < 1e-9
    assert violation <= error + 2 * value_residual / (1 - gamma) + 1e-9
    record = {
        "scope": "DeliverySCM physical-state quotient; independent nuisance tokens omitted",
        "states": len(coordinates),
        "controls": len(env.controls),
        "state_control_pairs": len(coordinates) * len(env.controls),
        "gamma": gamma,
        "iterations": iteration + 1,
        "operator_residual_sup": residual,
        "numerical_fixed_point_error_bound": error,
        "symmetry_error": symmetry,
        "diagonal_error": diagonal,
        "triangle_violation": max(0, triangle),
        "fixed_policy": "identity intervention, action class zero",
        "optimal_agent_bound_violation": agent_violation,
        "value_residual_sup": value_residual,
        "maximum_value_gap": gap.max().item(),
        "maximum_value_bound_violation": violation,
    }
    output = root / "outputs/verification/delivery_tabular.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
