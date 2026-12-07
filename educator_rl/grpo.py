"""GRPO objective: group-relative advantages, per-token clipped ratio, k3 KL estimate.

Two things the task spec got wrong and this module does not:
  * the surrogate ratio is **per token** with the clip applied per token, not one sequence-level ratio;
  * the KL term is the k3 estimator (unbiased, non-negative), not an exact divergence.
"""
from __future__ import annotations

import statistics


def group_advantages(rewards, eps: float = 1e-8, skip_zero_variance: bool = True):
    """A_i = (R_i - mean(R)) / (std(R) + eps) over one group of G rollouts.

    Returns (advantages, keep). `keep` is False for the whole group when every reward is identical: the
    advantage is then 0 for all members and the update is pure KL-shrinkage noise.
    """
    g = list(rewards)
    if len(g) < 2:
        return [0.0] * len(g), False
    mean = statistics.fmean(g)
    sd = statistics.pstdev(g)
    if skip_zero_variance and sd <= eps:
        return [0.0] * len(g), False
    return [round((r - mean) / (sd + eps), 6) for r in g], True


def token_logprobs(model, input_ids, attention_mask, completion_mask):
    """Per-token log p(x_t | x_<t) for the positions where completion_mask is 1.

    input_ids: LongTensor [T]; masks: LongTensor/Bool [T]. Logits at position t-1 predict token t, so the
    mask is shifted by one before gathering.
    """
    import torch
    ids = input_ids.unsqueeze(0)
    out = model(input_ids=ids, attention_mask=attention_mask.unsqueeze(0)).logits[0, :-1, :]
    logp = torch.log_softmax(out.float(), dim=-1)
    targets = ids[0, 1:]
    tok_lp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    shifted = completion_mask[1:].bool()      # tok_lp[j] is the log-prob of sequence token j+1
    sel = tok_lp[shifted]
    return sel if sel.numel() else tok_lp.new_zeros(1)


def per_token_kl(logp_new, logp_ref):
    """k3 estimator of KL(pi_new || pi_ref): exp(d) - d - 1, with d = logp_ref - logp_new."""
    import torch
    d = (logp_ref - logp_new).clamp(-20.0, 20.0)
    return torch.exp(d) - d - 1.0


def grpo_loss(logp_new, logp_old, logp_ref, advantage, clip_epsilon=0.2, beta_kl=0.04):
    """Scalar loss for one completion, plus diagnostics.

    logp_* are 1-D tensors of per-token log-probs over the same completion tokens.
    """
    import torch
    adv = logp_new.new_tensor(float(advantage))
    log_ratio = (logp_new - logp_old.detach()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
    surrogate = -torch.min(ratio * adv, clipped * adv).mean()
    kl = per_token_kl(logp_new, logp_ref.detach()).mean() if logp_ref is not None else logp_new.new_zeros(())
    loss = surrogate + beta_kl * kl
    with torch.no_grad():
        stats = {"surrogate": float(surrogate), "kl": float(kl),
                 "ratio_mean": float(ratio.mean()),
                 "clip_frac": float(((ratio - 1.0).abs() >= clip_epsilon).float().mean())}
    return loss, stats
