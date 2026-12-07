"""Policy construction, the GRPO update step, and the training loop.

No `trl` dependency: TRL's GRPOTrainer generates completions from dataset prompts, so it cannot run the
patient environment *between* the G rollouts of a group. The objective it implements is reproduced in
grpo.py and unit-tested offline instead.
"""
from __future__ import annotations

import json
import os
import time

from .config import assert_writable
from .grpo import grpo_loss, token_logprobs
from .rollout import run_group


def build_policy(cfg, model_id: str = None, use_lora: bool = True):
    """Load the educator. bf16 on CUDA, fp32 on CPU; LoRA only when peft is installed."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mid = model_id or cfg.educator_model_id
    device = "cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else cfg.device or "cpu"
    dtype = torch.bfloat16 if (cfg.bf16 and device == "cuda") else torch.float32
    kw = {"token": os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else {}  # gated: meta-llama
    tok = AutoTokenizer.from_pretrained(mid, **kw)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=dtype, **kw)
    model = model.to(device)
    model.config.pad_token_id = tok.pad_token_id
    wrapped = False
    if use_lora:
        try:
            from peft import LoraConfig, TaskType, get_peft_model
            model = get_peft_model(model, LoraConfig(
                r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                target_modules=list(cfg.lora_target_modules), bias="none", task_type=TaskType.CAUSAL_LM))
            wrapped = True
        except ImportError:
            print("[policy] peft not installed - training the full weights instead")
    model.train()
    return model, tok, {"device": device, "dtype": str(dtype), "lora": wrapped}


def _tensors(tok, rec, device):
    import torch
    ids = torch.tensor(rec["input_ids"], dtype=torch.long, device=device)
    attn = torch.tensor(rec["attention_mask"], dtype=torch.long, device=device)
    mask = torch.tensor(rec["completion_mask"], dtype=torch.long, device=device)
    return ids, attn, mask


def _logps(model, tok, rec, device, ctx=None):
    ids, attn, mask = _tensors(tok, rec, device)
    if ctx is not None:
        with ctx():
            return token_logprobs(model, ids, attn, mask)
    return token_logprobs(model, ids, attn, mask)


def _ref_context(model):
    """With LoRA the reference policy is the same weights with adapters switched off."""
    if hasattr(model, "disable_adapter"):
        return model.disable_adapter
    return None


def compute_old_logps(model, tok, members, cfg):
    """pi_thetaold log-probs, taken once from the policy snapshot that produced the rollouts."""
    import torch
    device = next(model.parameters()).device
    with torch.no_grad():
        for m in members:
            for r in m["records"]:
                r["logp_old"] = _logps(model, tok, r, device).detach().cpu().tolist()


def update_from_group(model, tok, members, cfg, optimizer, scaler_stats: dict) -> dict:
    """One GRPO update over a group; returns the summed diagnostics."""
    import torch
    device = next(model.parameters()).device
    ref_ctx = _ref_context(model)
    usable = [m for m in members if m.get("keep")]
    if not usable:
        scaler_stats["zero_variance_groups"] = scaler_stats.get("zero_variance_groups", 0) + 1
        return {"skipped": True}
    optimizer.zero_grad(set_to_none=True)
    micro, totals = 0, {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "n": 0}
    for inner in range(cfg.inner_epochs):
        for m in usable:
            for r in m["records"]:
                ids, attn, mask = _tensors(tok, r, device)
                logp_new = token_logprobs(model, ids, attn, mask)
                logp_old = torch.tensor(r["logp_old"], dtype=logp_new.dtype, device=device)
                if ref_ctx is not None:
                    with ref_ctx(), torch.no_grad():
                        logp_ref = token_logprobs(model, ids, attn, mask)
                else:
                    logp_ref = logp_old.clone()
                loss, st = grpo_loss(logp_new, logp_old, logp_ref, m["advantage"],
                                     cfg.clip_epsilon, cfg.beta_kl)
                (loss / max(1, cfg.gradient_accumulation_steps)).backward()
                micro += 1
                totals["loss"] += float(loss.detach())
                totals["kl"] += st["kl"]
                totals["clip_frac"] += st["clip_frac"]
                totals["n"] += 1
            if micro >= cfg.gradient_accumulation_steps:
                _clip_and_step(model, optimizer, scaler_stats)
                micro = 0
    if micro:
        _clip_and_step(model, optimizer, scaler_stats)
    n = max(1, totals["n"])
    return {"skipped": False, "loss": totals["loss"] / n, "kl": totals["kl"] / n,
            "clip_frac": totals["clip_frac"] / n, "records": totals["n"],
            "advantage": float(sum(m["advantage"] for m in usable) / len(usable)),
            "rewards": [m["reward"]["total"] for m in members],
            "proxy": bool(members[0]["reward"].get("proxy_outcome"))}


def _clip_and_step(model, optimizer, stats: dict):
    import torch
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    stats["steps"] = stats.get("steps", 0) + 1


def train(cfg, episodes, model, tok, on_log=None, epochs: int = 1):
    """Episode loop with memory hygiene. `on_log(step_dict)` receives one dict per episode."""
    import torch
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=cfg.learning_rate)
    info = []
    for epoch in range(epochs):
        for i, ep in enumerate(episodes):
            t0 = time.time()
            members = run_group(model, tok, ep, cfg)
            compute_old_logps(model, tok, members, cfg)
            stats = {"epoch": epoch, "step": i, "summary_id": ep.summary_id, "started": t0}
            stats.update(update_from_group(model, tok, members, cfg, optimizer, stats))
            stats["rewards"] = [m["reward"]["total"] for m in members]
            stats["mean_reward"] = sum(stats["rewards"]) / max(1, len(stats["rewards"]))
            stats["fkgl"] = members[0]["reward"]["fkgl"]
            stats["breaches"] = sum(len(m["reward"]["breaches"]) for m in members)
            stats["seconds"] = round(time.time() - t0, 2)
            info.append(stats)
            if on_log:
                on_log(stats)
            del members
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return info


def save_adapter(cfg, model, tok, name: str = "educator_llama3.2_3b_grpo_adapter") -> str:
    out = assert_writable(cfg.out_dir / name)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    try:
        tok.save_pretrained(str(out))
    except Exception:                                          # noqa: BLE001 - fake tokenizers in tests
        pass
    return str(out)


def write_metrics(cfg, info, path: str = "grpo_metrics.json") -> str:
    p = assert_writable(cfg.out_dir / path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info, indent=1), encoding="utf-8")
    return str(p)


def summarise(info) -> dict:
    """Aggregates for the notebook's charts. No real measurement while `proxy` rows dominate."""
    if not info:
        return {}
    run = [s for s in info if not s.get("skipped")]
    n_all = max(1, len(info))
    return {"episodes": len(info), "steps": len(run),
            "skipped_zero_variance": len(info) - len(run),
            "mean_reward": sum(s.get("mean_reward", 0) for s in run) / max(1, len(run)),
            "mean_fkgl": sum(s.get("fkgl", 0) for s in run) / max(1, len(run)),
            "total_breaches": sum(s.get("breaches", 0) for s in info),
            "mean_kl": sum(s.get("kl", 0) for s in run) / max(1, len(run)),
            "skip_rate": round(1 - len(run) / n_all, 3)}
