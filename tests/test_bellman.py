import copy

import torch

from dynacast.bellman import bellman_targets
from dynacast.config import EnvironmentConfig, TrainingConfig
from dynacast.environment import DeliverySCM
from dynacast.objectives import recursive_metric_loss
from dynacast.train import build_model
from dynacast.transport import pairwise_l1, sinkhorn_coupling


def test_sinkhorn_coupling_has_uniform_marginals():
    left = torch.tensor([[[0.0], [1.0]]])
    right = torch.tensor([[[0.25], [0.75]]])
    coupling = sinkhorn_coupling(pairwise_l1(left, right), epsilon=0.1, iterations=80)
    expected = torch.full((1, 2), 0.5)
    torch.testing.assert_close(coupling.sum(-1), expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(coupling.sum(-2), expected, atol=1e-4, rtol=1e-4)


def test_shared_witness_component_targets_sum_to_global_target():
    config = EnvironmentConfig()
    environment = DeliverySCM(config)
    model = build_model(config)
    target = copy.deepcopy(model)
    generator = torch.Generator().manual_seed(9)
    left = environment.sample_states(3, generator)
    right = environment.sample_states(3, generator)
    settings = TrainingConfig(batch_size=3, continuations=2, sinkhorn_iterations=10, device="cpu")
    targets = bellman_targets(model, target, environment, left, right, generator, settings)
    torch.testing.assert_close(targets.global_target, targets.component_target @ model.beta)
    left_encoded = model.encode(environment.render_history(left, generator))
    right_encoded = model.encode(environment.render_history(right, generator))
    loss, typed = recursive_metric_loss(model, left_encoded, right_encoded, targets)
    assert torch.isfinite(loss)
    assert torch.isfinite(typed)
