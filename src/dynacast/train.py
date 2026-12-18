"""Three-stage optimization and evaluation for DeliverySCM."""

import copy
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import nn

from dynacast.config import DynaCASTConfig, EnvironmentConfig, TrainingConfig
from dynacast.environment import DeliverySCM, Intervention, factual_batch
from dynacast.evaluation import evaluate
from dynacast.model import DynaCAST
from dynacast.objectives import factual_loss
from dynacast.policy import grpo_loss, rollout
from dynacast.registers import RegisterState
from dynacast.splicing import core_losses


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def build_model(environment):
    return DynaCAST(
        DynaCASTConfig(
            **{
                key: getattr(environment, key)
                for key in (
                    "vocab_size",
                    "num_goals",
                    "num_worlds",
                    "num_routes",
                    "num_actions",
                    "history_length",
                )
            }
        )
    )


def train(environment_config: EnvironmentConfig, train_config: TrainingConfig, output_dir: Path):
    cfg = train_config
    torch.manual_seed(cfg.seed)
    rng = torch.Generator().manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    env = DeliverySCM(environment_config)
    model = build_model(environment_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.representation_lr, weight_decay=cfg.weight_decay
    )
    total = cfg.stage1_steps + cfg.stage2_steps
    warmup = max(1, round(0.03 * total))

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)

    def update(loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()

    for _ in range(cfg.stage1_steps):
        batch = factual_batch(env, cfg.batch_size, rng, device)
        z = model.encode(batch["history"])
        recurrent = model.update(z, batch["next_history"][:, :4], batch["action"])
        next_state, _ = env.step(batch["state"], batch["action"].cpu())
        update(
            factual_loss(model, z, batch)
            + nn.functional.cross_entropy(
                model.readout(recurrent)["policy"], env.optimal_action(next_state).to(device)
            )
        )

    model.policy_head.requires_grad_(False)
    target = copy.deepcopy(model).eval().requires_grad_(False)
    families = (Intervention.GOAL, Intervention.WORLD, Intervention.ROUTE)
    with torch.no_grad():
        dev = torch.Generator().manual_seed(cfg.seed + 1)
        z = target.encode(factual_batch(env, 128, dev, device)["history"])
        d = target.distance(z, RegisterState(*(x.roll(1, 0) for x in z.components())))
        cfg = replace(cfg, sinkhorn_epsilon=0.05 * float(d[d > 0].median()))
        scales = (
            torch.stack([core_losses(model, target, env, dev, cfg, j) for j in families])
            .mean(0)
            .clamp_min(1e-8)
        )

    for step in range(cfg.stage2_steps):
        losses = core_losses(model, target, env, rng, cfg, families[step % 3]) / scales
        update(losses[:3].sum() + losses[3:].mean())
        with torch.no_grad():
            for dest, src in zip(target.parameters(), model.parameters()):
                dest.lerp_(src, 1 - cfg.ema_decay)

    model.requires_grad_(False)
    model.policy_head.requires_grad_(True)
    policy_optimizer = torch.optim.AdamW(model.policy_head.parameters(), lr=cfg.policy_lr)
    for _ in range(cfg.stage3_steps):
        state = env.sample_states(cfg.batch_size, rng)
        features, actions, active, rewards = rollout(
            model, env, state, rng, cfg.depth, cfg.policy_group_size
        )

        def trajectory_log_probs():
            logp = model.policy_head(features).log_softmax(-1)
            return (
                (logp.gather(-1, actions[..., None]).squeeze(-1) * active).sum(0).view_as(rewards)
            )

        old = trajectory_log_probs().detach()
        for _ in range(2):
            loss = grpo_loss(trajectory_log_probs(), old, rewards, cfg.policy_clip)
            policy_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.policy_head.parameters(), cfg.grad_clip)
            policy_optimizer.step()

    evaluation = evaluate(model, env, torch.Generator().manual_seed(cfg.seed + 2), device, cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "model.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": asdict(model.config),
            "environment_config": asdict(environment_config),
            "training_config": asdict(cfg),
        },
        checkpoint,
    )
    result = {"checkpoint": str(checkpoint), "evaluation": evaluation}
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
