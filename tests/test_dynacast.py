import copy

import torch

from dynacast.config import EnvironmentConfig, TrainingConfig
from dynacast.checkpoint import load_model
from dynacast.environment import DeliverySCM, Intervention
from dynacast.objectives import bellman_targets, recursive_metric_loss
from dynacast.train import build_model, grpo_loss, train
from dynacast.transport import pairwise_l1, sinkhorn_coupling


def test_sinkhorn_coupling_has_uniform_marginals():
    left = torch.tensor([[[0.0], [1.0]]])
    right = torch.tensor([[[0.25], [0.75]]])
    coupling = sinkhorn_coupling(pairwise_l1(left, right), epsilon=0.1, iterations=80)
    expected = torch.full((1, 2), 0.5)
    torch.testing.assert_close(coupling.sum(-1), expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(coupling.sum(-2), expected, atol=1e-4, rtol=1e-4)


def test_executable_interventions_preserve_declared_coordinates():
    environment = DeliverySCM(EnvironmentConfig())
    generator = torch.Generator().manual_seed(3)
    state = environment.sample_states(8, generator)
    changed_goal = environment.intervene(state, Intervention.GOAL)
    assert torch.equal(changed_goal.world, state.world)
    assert torch.equal(changed_goal.route, state.route)
    changed_world = environment.intervene(state, Intervention.WORLD)
    assert torch.equal(changed_world.goal, state.goal)
    assert torch.equal(changed_world.route, state.route)
    changed_route = environment.intervene(state, Intervention.ROUTE)
    assert torch.equal(changed_route.goal, state.goal)
    assert torch.equal(changed_route.world, state.world)


def test_factual_transition_produces_a_new_history():
    environment = DeliverySCM(EnvironmentConfig())
    generator = torch.Generator().manual_seed(5)
    batch = environment.factual_batch(4, generator)
    assert batch["next_history"].shape == batch["history"].shape
    assert not torch.equal(batch["next_history"], batch["history"])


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


def test_grpo_policy_loss_is_finite():
    logits = torch.randn(6, 5, requires_grad=True)
    loss = grpo_loss(logits, logits.detach(), torch.rand_like(logits), clip=0.2)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()


def test_end_to_end_smoke_writes_checkpoint(tmp_path):
    result = train(
        EnvironmentConfig(),
        TrainingConfig(
            batch_size=3,
            pair_batch_size=3,
            continuations=2,
            stage1_steps=1,
            stage2_steps=1,
            stage3_steps=1,
            sinkhorn_iterations=5,
            device="cpu",
        ),
        tmp_path,
    )
    assert (tmp_path / "model.pt").exists()
    assert (tmp_path / "metrics.json").exists()
    assert result["evaluation"]["target_additivity_error"] < 1e-6
    restored, environment, payload = load_model(tmp_path / "model.pt", "cpu")
    assert restored.config.num_goals == environment.num_goals
    assert payload["model_config"]["register_tokens"] == 4


def test_hidden_gate_and_valid_routes():
    from dynacast.environment import PhysicalState, Action

    env = DeliverySCM(EnvironmentConfig())
    state = PhysicalState(torch.tensor([1, 1]), torch.tensor([0, 1]), torch.tensor([0, 0]))
    tokens = env.render_history(state, torch.Generator())
    assert torch.equal(tokens[0, :4], tokens[1, :4])
    _, effects = env.step(state, torch.full((2,), Action.MOVE))
    assert effects[:, 1].tolist() == [1, 0]
    for reset in [state, env.intervene(state, Intervention.ROUTE)]:
        for _ in range(4):
            reset, effects = env.step(reset, env.optimal_action(reset))
        assert effects[:, 0].all()
        assert torch.equal(reset.world // 4, state.goal)


def test_metric_and_masked_updates():
    cfg = EnvironmentConfig()
    model = build_model(cfg)
    batch = DeliverySCM(cfg).factual_batch(3, torch.Generator())
    z = model.encode(batch["history"])
    assert not model.distance(z, z).any()
    event = batch["next_history"][:, :4].clone()
    baseline = model.update(z, event, batch["action"])
    event = event.clone()
    event[:, 0] = 0
    changed = model.update(z, event, batch["action"])
    torch.testing.assert_close(baseline.world, changed.world)
    assert not torch.equal(baseline.goal, changed.goal)
    model.distance(baseline, z).sum().backward()
    for layer in (model.goal_update, model.world_update, model.plan_update):
        assert layer.attention.in_proj_weight.grad.abs().sum() > 0
