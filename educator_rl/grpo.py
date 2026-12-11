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


def _last_logits(model, ids, attn, keep):
    """Logits for the last `keep` positions only, or the full matrix when the model rejects the kwarg.

    A [T, vocab] logit matrix is what pushed MedGemma-2-E4B's update past 14.5 GB of T4: T~1280 positions x
    ~262k vocab, upcast to fp32 for the softmax, saved for backward. Only the completion-token logits are
    used, so ask the model to project just those positions (transformers calls the argument logits_to_keep
    or num_logits_to_keep depending on the release). The shape check also covers a wrapper that accepts the
    argument but ignores it: we slice the tail instead of trusting it.
    """
    for kw in ("logits_to_keep", "num_logits_to_keep"):
        try:
            out = model(input_ids=ids, attention_mask=attn, **{kw: keep}).logits[0]
        except TypeError:
            continue
        return out if out.shape[0] == keep else out[-keep:]
    return model(input_ids=ids, attention_mask=attn).logits[0, -keep:]


def token_logprobs(model, input_ids, attention_mask, completion_mask):
    """Per-token log p(x_t | x_<t) for the positions where completion_mask is 1.

    input_ids: LongTensor [T]; masks: LongTensor/Bool [T]. Logits at position t-1 predict token t, so the
    mask is shifted by one before gathering. Completion tokens are the tail of the sequence (_encode_pair),
    so logits are computed for the last c+1 positions only.
    """
    import torch
    ids = input_ids.unsqueeze(0)
    n_comp = int(completion_mask.sum())
    if n_comp == 0:
        return ids.new_zeros(1, dtype=torch.float32)
    keep = min(n_comp + 1, ids.shape[1])
    logits = _last_logits(model, ids, attention_mask.unsqueeze(0), keep)[:keep - 1, :]
    logp = torch.log_softmax(logits.float(), dim=-1)
    targets = ids[0, ids.shape[1] - (keep - 1):]          # the completion tokens, in order
    tok_lp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    tail = completion_mask[-(keep - 1):].bool()
    sel = tok_lp[tail]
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
