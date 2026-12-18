"""Recurrent rollouts and group-relative policy updates."""

import torch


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
