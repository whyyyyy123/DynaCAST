import torch

from dynacast.checkpoint import load_model
from dynacast.config import EnvironmentConfig, TrainingConfig
from dynacast.environment import DeliverySCM
from dynacast.train import build_model, grpo_loss, train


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
