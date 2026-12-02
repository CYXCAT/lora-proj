"""Flow-GRPO math (paper Eq. 4-5), framework-free so it can be unit-tested on CPU.

Flow-GRPO = GRPO where one "sample" is a whole multi-turn trajectory: the trajectory's single
final reward is broadcast to EVERY Planner turn, advantages are normalised within the group of
G trajectories for the same question, and the clipped objective is averaged per-token within a
turn, then over turns, then over trajectories.
"""
import torch


def group_advantages(rewards, eps=1e-6):
    """Rewards of the G rollouts of one question -> group-normalised advantages.
    All-equal rewards (all right or all wrong) give zero advantage: no learning signal."""
    r = torch.tensor(rewards, dtype=torch.float)
    if len(r) < 2 or r.std() < eps:
        return [0.0] * len(rewards)
    return ((r - r.mean()) / (r.std() + eps)).tolist()


def turn_loss(logp, old_logp, ref_logp, adv, clip_low=0.2, clip_high=0.3, kl_coef=0.001):
    """Loss for ONE Planner turn (1-D tensors over that turn's response tokens only).
    Clipped policy-ratio objective + k3 KL to the reference (= base model, LoRA disabled)."""
    ratio = torch.exp(logp - old_logp)
    pg = -torch.min(ratio * adv, ratio.clamp(1 - clip_low, 1 + clip_high) * adv)
    d = ref_logp - logp
    kl = (torch.exp(d) - d - 1).clamp(max=10.0)
    loss = (pg + kl_coef * kl).mean()  # 1/|a_t| token average
    clipped = ((ratio < 1 - clip_low) | (ratio > 1 + clip_high)).float().mean()
    return loss, {"kl": kl.mean().item(), "clip_frac": clipped.item()}
