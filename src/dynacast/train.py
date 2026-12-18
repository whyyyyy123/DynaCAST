"""Three-stage optimization and evaluation for DeliverySCM."""

import copy
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import nn

from dynacast.config import DynaCASTConfig, EnvironmentConfig, TrainingConfig
from dynacast.environment import DeliverySCM, Intervention
from dynacast.model import DynaCAST, RegisterState
from dynacast.objectives import (
    allowed_loss,
    bellman_targets,
    boundary_invariance_loss,
    consistency_loss,
    factual_loss,
    recursive_metric_loss,
)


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


def factual_batch(env, n, rng, device):
    batch = env.factual_batch(n, rng)
    return {k: v if k == "state" else v.to(device) for k, v in batch.items()}


def grpo_loss(log_probs, old_log_probs, rewards, clip):
    advantages = rewards - rewards.mean(1, keepdim=True)
    advantages = advantages / rewards.std(1, keepdim=True, unbiased=False).clamp_min(1e-4)
    ratio = (log_probs - old_log_probs).exp()
    clipped = ratio.clamp(1.0 - clip, 1.0 + clip)
    return -torch.minimum(ratio * advantages, clipped * advantages).mean()


@torch.no_grad()
def rollout(model, env, state, rng, depth, group_size=1):
    device = model.beta.device
    history = env.render_history(state, rng)
    index = torch.arange(len(state.goal)).repeat_interleave(group_size)
    state = state.index(index)
    z = model.encode(history[index].to(device))
    done = torch.zeros(len(index), dtype=torch.bool)
    features, actions, active = [], [], []
    for _ in range(depth):
        x = torch.cat([v.mean(1) for v in z.components()], -1)
        logits = model.policy_head(x)
        action = (
            logits.argmax(-1)
            if group_size == 1
            else torch.multinomial(logits.softmax(-1), 1).squeeze(1)
        )
        active.append(~done)
        features.append(x)
        actions.append(action)
        state, signals = env.step(state, action.cpu())
        done = done | signals[:, 0].bool()
        event = env.render_history(state, rng, action.cpu())
        z = model.update(z, event[:, :4].to(device), action)
    return (
        torch.stack(features),
        torch.stack(actions),
        torch.stack(active).to(device),
        done.view(-1, group_size).float().to(device),
    )


def core_losses(model, target, env, rng, cfg, family):
    device = model.beta.device
    batch = factual_batch(env, cfg.pair_batch_size, rng, device)
    state = batch["state"]
    other = env.sample_states(cfg.pair_batch_size, rng)
    left = model.encode(batch["history"])
    right = model.encode(env.render_history(other, rng).to(device))
    targets = bellman_targets(model, target, env, state, other, rng, cfg)
    global_loss, typed = recursive_metric_loss(model, left, right, targets)

    # The donor and recipient agree on every coordinate outside the reset.
    reset = env.intervene(state, family)
    changed_history = env.render_history(reset, rng).to(device)
    changed_history[:, 4:] = batch["history"][:, 4:]
    changed = model.encode(changed_history)
    invariant = boundary_invariance_loss(model, left, changed, family)
    splice = RegisterState(
        *(
            y.detach() if i == int(family) else x
            for i, (x, y) in enumerate(zip(left.components(), changed.components()), 1)
        )
    )
    alignment = []
    for _ in range(cfg.depth):
        action = env.optimal_action(reset)
        reset, _ = env.step(reset, action)
        event = env.render_history(reset, rng, action).to(device)
        alignment.append(consistency_loss(model, event, splice, action.to(device)))
        splice = model.update(splice, event[:, :4], action.to(device))

    factual = factual_batch(env, cfg.batch_size, rng, device)
    z = model.encode(factual["history"])
    alignment.append(consistency_loss(model, factual["next_history"], z, factual["action"]))
    return torch.stack(
        [
            global_loss,
            allowed_loss(model, z, factual),
            torch.stack(alignment).mean(),
            typed,
            invariant,
        ]
    )


@torch.no_grad()
def evaluate(model, environment, generator, device, cfg):
    model.eval()
    batch = factual_batch(environment, 64, generator, device)
    encoded = model.encode(batch["history"])
    output = model.readout(encoded)
    metrics = {
        key + "_accuracy": float(
            (output[key].argmax(-1) == batch[key if key != "policy" else "action"]).float().mean()
        )
        for key in ("goal", "world", "route", "policy")
    }
    state = batch["state"]
    donor = environment.sample_states(len(state.goal), generator)
    targets = bellman_targets(model, model, environment, state, donor, generator, cfg)
    distance = model.distance(
        encoded, model.encode(environment.render_history(donor, generator).to(device))
    )
    metrics["heldout_operator_residual"] = float((distance - targets.global_target).abs().mean())
    metrics["target_additivity_error"] = float(
        (targets.global_target - targets.component_target @ model.beta).abs().max()
    )
    for family, name in (
        (Intervention.GOAL, "goal"),
        (Intervention.WORLD, "world"),
        (Intervention.ROUTE, "route"),
    ):
        changed = environment.intervene(state, family)
        changed_output = model.readout(
            model.encode(environment.render_history(changed, generator).to(device))
        )
        metrics[f"{name}_intervention_accuracy"] = float(
            (changed_output[name].argmax(-1) == getattr(changed, name).to(device)).float().mean()
        )
    metrics["deployment_success"] = float(
        rollout(model, environment, state, generator, cfg.depth)[-1].mean()
    )
    return metrics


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
