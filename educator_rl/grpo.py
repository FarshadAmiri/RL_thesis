"""Multi-turn GRPO objective (spec Section 8).

Advantages:
    A_i = R_i - mean(R_group)                     (no std normalisation by default)
    A_it optionally blends A_i with the centered return from turn t onward.
    group skipped when max(R) - min(R) < skip_group_if_range_below (0.02)

Loss for one rollout (summed over every educator token in every turn, fixed normaliser L = T * max_new_tokens):
    J = (1 / (G * B)) * sum_i (1 / L) * sum_tokens
            [ -min(rho * A_i, clip(rho, 1-eps, 1+eps) * A_i) + beta * KL_k3(pi || pi_ref) ]
Patient and prompt tokens are masked out by `completion_mask`, so only educator tokens receive gradient.
"""
from __future__ import annotations

import math
import statistics


def group_advantages(rewards, eps: float = 1e-8, skip_group_if_range_below: float = 0.02,
                     advantage_std_norm: bool = False):
    """Return (advantages, keep). `keep` is False when the group is too uniform to carry signal."""
    g = [float(r) for r in rewards]
    if len(g) < 2:
        return [0.0] * len(g), False
    if skip_group_if_range_below is not None and (max(g) - min(g)) < float(skip_group_if_range_below):
        return [0.0] * len(g), False
    mean = statistics.fmean(g)
    adv = [r - mean for r in g]
    if advantage_std_norm:
        sd = statistics.pstdev(g)
        denom = max(sd, 0.1) + eps
        adv = [a / denom for a in adv]
    return adv, True


def teaching_reward(reward):
    """Keep the safety override out of the group baselines and returns to go."""
    if not reward["safety_triggered"]:
        return reward["R"]
    return round(reward["S"] - reward["length_coef"] * reward["E"], 6)


def blend_turn_credit(members, snapshots, cfg):
    """Blend teaching credit first, then apply safety only to the responsible turns."""
    turns = cfg.max_turns
    traces = []
    for member, exams in zip(members, snapshots, strict=True):
        reward = member["reward"]
        if len(exams) != turns or exams[-1]["S"] != reward["S"]:
            raise ValueError("Turn replay must end at the original final score.")
        previous = 0.0
        trace = []
        for exam, excess in zip(exams, reward["turn_excess"], strict=True):
            change = exam["S"] - previous
            previous = exam["S"]
            trace.append({**exam, "delta_S": change, "increment": change - cfg.length_coef * excess / turns})
        # The logged excess is rounded to four decimals and the final reward to six.
        task_reward = teaching_reward(reward)
        residual = task_reward - math.fsum(t["increment"] for t in trace)
        if abs(residual) > cfg.length_coef * 0.00005 + 0.000001:
            raise ValueError("Turn increments disagree with the final reward.")
        trace[-1]["increment"] += residual
        remaining = 0.0
        for item in reversed(trace):
            remaining += item["increment"]
            item["return_to_go"] = remaining
        traces.append(trace)

    beta = cfg.turn_credit_beta
    for turn in range(turns):
        baseline = statistics.fmean(trace[turn]["return_to_go"] for trace in traces)
        for member, trace in zip(members, traces, strict=True):
            item = trace[turn]
            item["teaching_advantage"] = (1 - beta) * member["advantage"] + beta * (item["return_to_go"] - baseline)
    for member, trace in zip(members, traces, strict=True):
        reward = member["reward"]
        flagged = {event["turn"] for event in reward["safety_breaches"]}
        if bool(flagged) != reward["safety_triggered"] or any(not 0 <= t < turns for t in flagged):
            raise ValueError("Invalid safety turn attribution.")
        adjustment = (reward["R"] - teaching_reward(reward)) / len(flagged) if flagged else 0.0
        for index, item in enumerate(trace):
            item["safety_adjustment"] = adjustment if index in flagged else 0.0
            advantage = item["teaching_advantage"] + item["safety_adjustment"]
            # A strong quiz result must never reinforce an unsafe instruction.
            item["advantage"] = min(advantage, -0.1) if index in flagged else advantage
        member["turn_credit"] = trace


def _last_logits(model, ids, attn, keep):
    """Logits for the last `keep` positions only (or the full matrix when the model rejects the kwarg)."""
    for kw in ("logits_to_keep", "num_logits_to_keep"):
        try:
            out = model(input_ids=ids, attention_mask=attn, **{kw: keep}).logits[0]
        except TypeError:
            continue
        return out if out.shape[0] == keep else out[-keep:]
    return model(input_ids=ids, attention_mask=attn).logits[0, -keep:]


def token_logprobs(model, input_ids, attention_mask, completion_mask):
    """Per-token log p(x_t | x_<t) at positions where completion_mask is 1.

    input_ids: LongTensor [T]; masks: LongTensor/Bool [T]. Logits at position t-1 predict token t, so the
    completion tokens are the tail of the sequence and logits are computed only for the last c+1 positions.
    """
    import torch
    ids = input_ids.unsqueeze(0)
    n_comp = int(completion_mask.sum())
    if n_comp == 0:
        return ids.new_zeros(1, dtype=torch.float32)
    keep = min(n_comp + 1, ids.shape[1])
    logits = _last_logits(model, ids, attention_mask.unsqueeze(0), keep)[:keep - 1, :]
    logp = torch.log_softmax(logits.float(), dim=-1)
    targets = ids[0, ids.shape[1] - (keep - 1):]
    tok_lp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    tail = completion_mask[-(keep - 1):].bool()
    sel = tok_lp[tail]
    return sel if sel.numel() else tok_lp.new_zeros(1)


def pack_conversation(records, device, sliding_window):
    """Share only the exact common prompt prefix. Each remaining suffix is a separate causal branch."""
    import os
    import torch

    prompts, completions = [], []
    for record in records:
        ids = record["input_ids"]
        mask = record["completion_mask"]
        if not mask or not mask[-1] or not all(record["attention_mask"]):
            return None
        start = mask.index(1)
        if (not start or len(mask) != len(ids) or len(record["attention_mask"]) != len(ids)
                or not all(mask[start:])):
            return None
        prompts.append(ids[:start])
        completions.append(ids[start:])
    prefix = os.path.commonprefix(prompts)
    shared = len(prefix)
    if not shared or len(records) < 2:
        return None

    tokens = list(prefix)
    positions = list(range(shared))
    branches = [0] * shared
    predictors, targets, lengths = [], [], []
    for branch, (prompt, reply) in enumerate(zip(prompts, completions, strict=True), 1):
        # The final reply token is a target only. Its hidden state predicts nothing we score.
        suffix = prompt[shared:] + reply[:-1]
        tokens.extend(suffix)
        positions.extend(range(shared, shared + len(suffix)))
        branches.extend([branch] * len(suffix))
        predictors.extend(range(len(tokens) - len(reply), len(tokens)))
        targets.extend(reply)
        lengths.append(len(reply))
    if len(tokens) >= sum(len(r["input_ids"]) for r in records):
        return None

    pos = torch.tensor(positions, device=device, dtype=torch.long)
    branch = torch.tensor(branches, device=device, dtype=torch.long)
    distance = pos[:, None] - pos[None, :]
    causal = (distance >= 0) & ((branch[None, :] == 0) | (branch[:, None] == branch[None, :]))
    masks = {"full_attention": causal[None, None],
             "sliding_attention": (causal & (distance < sliding_window))[None, None]}
    return {"input_ids": torch.tensor(tokens, device=device, dtype=torch.long)[None, :],
            "position_ids": pos[None, :], "attention_mask": masks,
            "logits_to_keep": torch.tensor(predictors, device=device, dtype=torch.long),
            "targets": torch.tensor(targets, device=device, dtype=torch.long), "lengths": lengths}


def packed_logprobs(model, packed):
    """One differentiable forward, with the original next-token targets for each turn."""
    import torch

    logits = model(input_ids=packed["input_ids"], attention_mask=packed["attention_mask"],
                   position_ids=packed["position_ids"], logits_to_keep=packed["logits_to_keep"],
                   use_cache=False).logits[0]
    if logits.shape[0] != packed["targets"].numel():
        raise ValueError("The model did not return the requested token positions.")
    logp = torch.log_softmax(logits.float(), dim=-1)
    return logp.gather(-1, packed["targets"][:, None]).squeeze(-1).split(packed["lengths"])


def per_token_kl(logp_new, logp_ref):
    """k3 estimator of KL(pi_new || pi_ref): exp(d) - d - 1, with d = logp_ref - logp_new."""
    import torch
    d = (logp_ref - logp_new).clamp(-20.0, 20.0)
    return torch.exp(d) - d - 1.0


def grpo_loss(logp_new, logp_old, logp_ref, advantage, clip_epsilon: float = 0.2,
              beta_kl: float = 0.02, normalizer: float = None):
    """Clipped surrogate + k3 KL for one masked sequence, with diagnostics.

    `normalizer` is the fixed L of spec 8.3 (T * max_new_tokens). When omitted the token mean is returned,
    which is convenient for unit tests; the training loop always passes the fixed normalizer.
    """
    import torch
    adv = logp_new.new_tensor(float(advantage))
    log_ratio = (logp_new - logp_old.detach()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
    per_tok_surr = -torch.min(ratio * adv, clipped * adv)
    if logp_ref is not None:
        per_tok_kl = per_token_kl(logp_new, logp_ref.detach())
    else:
        per_tok_kl = torch.zeros_like(per_tok_surr)
    L = float(normalizer) if normalizer else float(max(1, logp_new.numel()))
    loss = (per_tok_surr.sum() + beta_kl * per_tok_kl.sum()) / L
    with torch.no_grad():
        stats = {"surrogate": float(per_tok_surr.mean()), "kl": float(per_tok_kl.mean()),
                 "ratio_mean": float(ratio.mean()),
                 "clip_frac": float(((ratio - 1.0).abs() >= clip_epsilon).float().mean()),
                 "tokens": int(logp_new.numel()), "normalizer": L}
    return loss, stats
