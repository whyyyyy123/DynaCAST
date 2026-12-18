import torch

from dynacast.config import EnvironmentConfig, TrainingConfig
from dynacast.diagnostics import intervention_responses, residual_profile
from dynacast.environment import DeliverySCM
from dynacast.tabular import enumerate_states, solve_delivery
from dynacast.train import build_model


def test_intervention_noise_is_paired():
    cfg = EnvironmentConfig()
    model = build_model(cfg).eval()
    report = intervention_responses(model, DeliverySCM(cfg), 12)
    assert report["IDENTITY"]["action_change_rate"] == 0
    assert sum(report["IDENTITY"]["mean_distance"].values()) == 0
    assert report["WORLD"]["observable_change_rate"] == 0.5
    assert report["ROUTE"]["observable_change_rate"] == 1
    assert report["GOAL"]["observable_change_rate"] == 1


def test_maximizers_cover_all_pairs():
    cfg = EnvironmentConfig(num_goals=2)
    model = build_model(cfg).eval()
    env = DeliverySCM(cfg)
    report = residual_profile(model, env, TrainingConfig(continuations=2, sinkhorn_iterations=5), 4)
    assert sum(report["maximizing_controls"].values()) == report["pairs"]
    bound = torch.tensor(list(report["component_mae"].values())) @ model.beta
    assert report["mean_absolute_residual"] <= float(bound) + 1e-6


def test_tabular_order_and_value_bounds():
    cfg = EnvironmentConfig(num_goals=2)
    states = enumerate_states(cfg)
    ids = (states.goal * cfg.num_worlds + states.world) * cfg.num_routes + states.route
    assert torch.equal(ids, torch.arange(len(ids)))
    result = solve_delivery(DeliverySCM(cfg), 0.8)
    assert result["triangle_violation"] < 1e-9
    assert result["optimal_agent_bound_violation"] < 1e-8
