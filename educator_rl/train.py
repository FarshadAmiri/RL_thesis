"""Policy construction, resumable checkpoints, the GRPO update step, and the training loop.

No `trl` dependency: TRL's GRPOTrainer generates completions from dataset prompts, so it cannot run the
patient environment *between* the G rollouts of a group. The objective it implements is reproduced in
grpo.py and unit-tested offline instead.

Resumability matters on Kaggle, where a session is capped: `get_latest_checkpoint` prefers a mounted previous
adapter (PREV_CKPT_DIR) and otherwise the newest `checkpoints/checkpoint_step_*` in the working folder, and
`build_policy` loads it with `is_trainable=True` so training continues rather than restarts.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .config import assert_writable
from .grpo import grpo_loss, token_logprobs
from .rollout import run_group


def get_latest_checkpoint(cfg):
    """Where to resume from, or None for a fresh run. Mounted input wins over this session's checkpoints."""
    mounted = Path(cfg.previous_run_checkpoint) if cfg.previous_run_checkpoint else None
    if mounted and mounted.is_dir() and any(mounted.glob("adapter_model*")):
        return mounted
    cdir = Path(cfg.checkpoint_dir)
    if not cdir.is_dir():
        return None
    cands = [p for p in cdir.iterdir()
             if p.is_dir() and (p.name.startswith("checkpoint_step_") or p.name == "final_adapter")
             and any(p.glob("adapter_model*"))]
    if not cands:
        return None
    # Highest step number first, mtime only as a tie-break: two checkpoints written in the same clock tick
    # would otherwise resume from an arbitrary one, and a numbered step outranks the unnumbered final export.
    return max(cands, key=lambda p: (step_of_checkpoint(p), p.stat().st_mtime))


def step_of_checkpoint(path) -> int:
    """The step a checkpoint directory was written at, 0 when the name does not say."""
    import re
    m = re.search(r"checkpoint_step_(\d+)$", str(path or ""))
    return int(m.group(1)) if m else 0


# Checkpoints whose architecture this runtime cannot build yet, and the first transformers release that can.
MIN_TRANSFORMERS = {"gemma4": "5.5"}


def model_support(model_id: str, token: str = None) -> dict:
    """What the checkpoint asks for versus what this runtime offers, without downloading weights.

    Reads config.json from the hub (or from a local folder) so a 16 GB download is not the first thing that
    tells you the installed transformers has no `gemma4` module.
    """
    import json
    from pathlib import Path
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    import transformers

    local = Path(model_id) / "config.json"
    if local.is_file():
        conf = json.loads(local.read_text(encoding="utf-8"))
    else:
        from huggingface_hub import hf_hub_download
        got = hf_hub_download(model_id, "config.json", token=token or os.environ.get("HF_TOKEN"))
        conf = json.loads(Path(got).read_text(encoding="utf-8"))
    mtype = str(conf.get("model_type", ""))
    out = {"model_id": model_id, "model_type": mtype,
           "architectures": list(conf.get("architectures") or []),
           "declared_transformers": str(conf.get("transformers_version") or ""),
           "transformers": transformers.__version__,
           "supported": bool(mtype) and mtype in CONFIG_MAPPING,
           "needs_upgrade": MIN_TRANSFORMERS.get(mtype, ""),
           "weights_gb_bf16": 0.0}
    try:                                        # the hub reports the parameter count; a local folder does not
        from huggingface_hub import HfApi
        st = HfApi().model_info(model_id, token=token or os.environ.get("HF_TOKEN")).safetensors
        nparam = sum((st or {}).get("parameters", {}).values())
        out["weights_gb_bf16"] = round(nparam * 2 / 1e9, 2)      # 2 bytes per bf16 weight
    except Exception:                           # noqa: BLE001 - size is a convenience, not a requirement
        pass
    return out


def _load_hint(mid: str, exc: Exception) -> str:
    """Turn a model-load failure into the two sentences that say what to do next."""
    out = ["could not load %s (%s: %s)" % (mid, type(exc).__name__, str(exc).strip()[:180])]
    try:
        s = model_support(mid)
        if not s["supported"]:
            need = s["needs_upgrade"] or "newer than %s" % s["transformers"]
            out.append("this runtime has transformers %s with no '%s' architecture; the checkpoint needs %s "
                       "(its config declares %s). After upgrading: Restart -> Run All, because an imported "
                       "transformers cannot be hot-swapped inside a live kernel."
                       % (s["transformers"], s["model_type"], need, s["declared_transformers"] or "no version"))
    except Exception as exc2:                                # noqa: BLE001 - the hint must never mask the cause
        out.append("config.json was unreadable (%s), which usually means no access or no network."
                   % type(exc2).__name__)
    out.append("If the checkpoint is gated, HF_TOKEN must be in the environment - on Kaggle a Secret read by "
               "load_secrets() in cell 1, with the licence accepted on huggingface.co as the same account.")
    out.append("Elsewhere in the same family: 'google/medgemma-4b-it' or ungated 'qwen/Qwen2.5-3B-Instruct'.")
    return " | ".join(out)


def build_policy(cfg, model_id: str = None, use_lora: bool = True, resume: bool = None):
    """Load the educator. bf16 on CUDA, fp32 on CPU; LoRA only when peft is installed.

    `cfg.load_4bit` loads the base weights in int4 (bitsandbytes), which is how an 8B educator fits a 16 GB T4;
    the LoRA adapters still train in fp32/bf16, so the gradient path is unchanged.

    Returns (model, tokenizer, info). `info["resumed_from"]` names the adapter it continued from, which is
    the difference between a real resume and silently training a second copy from scratch.
    """
    import torch
    from pathlib import Path
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mid = model_id or cfg.educator_model_id
    device = "cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else cfg.device or "cpu"
    dtype = torch.bfloat16 if (cfg.bf16 and device == "cuda") else torch.float32
    kw = {"token": os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else {}  # gated: gemma, medgemma, llama
    try:
        tok = AutoTokenizer.from_pretrained(mid, **kw)
    except Exception as exc:                                       # noqa: BLE001 - HF raises many types
        raise RuntimeError(_load_hint(mid, exc)) from exc
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        if getattr(cfg, "load_4bit", False) and device == "cuda":
            from transformers import BitsAndBytesConfig
            base = AutoModelForCausalLM.from_pretrained(
                mid, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
                                                            bnb_4bit_use_double_quant=True,
                                                            bnb_4bit_quant_type="nf4"),
                device_map="auto", **kw)
        else:
            base = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=dtype, **kw).to(device)
    except Exception as exc:                                       # noqa: BLE001 - HF raises many types
        raise RuntimeError(_load_hint(mid, exc)) from exc
    base.config.pad_token_id = tok.pad_token_id
    want_resume = cfg.resume if resume is None else resume
    ckpt = get_latest_checkpoint(cfg) if want_resume else None
    wrapped, resumed = False, None
    if use_lora:
        try:
            from peft import LoraConfig, PeftModel, TaskType, get_peft_model
            if getattr(cfg, "load_4bit", False) and getattr(base, "quantization_method", None) is not None:
                try:
                    from peft import prepare_model_for_kbit_training
                    base = prepare_model_for_kbit_training(base)   # lays off the lm_head and fixes norms
                except ImportError:
                    print("[policy] quantised base but peft lacks prepare_model_for_kbit_training")
            if ckpt is not None:
                base = PeftModel.from_pretrained(base, str(ckpt), is_trainable=True)
                resumed = str(ckpt)
            else:
                base = get_peft_model(base, LoraConfig(
                    r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                    target_modules=list(cfg.lora_target_modules), bias="none", task_type=TaskType.CAUSAL_LM))
            wrapped = True
        except ImportError:
            print("[policy] peft not installed - training the full weights instead")
            ckpt = None
            resumed = None
    base.train()
    info = {"device": device, "dtype": str(dtype), "lora": wrapped, "resumed_from": resumed,
            "start_step": step_of_checkpoint(ckpt),
            "quantized": getattr(base, "quantization_method", None)}
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        info["vram_gb"], info["vram_free_gb"] = round(total / 1e9, 1), round(free / 1e9, 1)
    return base, tok, info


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


def _mean_component(members, key):
    vals = [m["reward"].get(key, 0.0) for m in members]
    return round(sum(vals) / max(1, len(vals)), 4)


def train(cfg, episodes, model, tok, on_log=None, epochs: int = 1, start_step: int = 0,
          log_dialogues: bool = True):
    """Episode loop with memory hygiene, periodic checkpoints and CSV/JSONL logging.

    `on_log(step_dict)` receives one dict per episode. Steps are numbered continuously through the epochs, and
    `start_step` continues a resumed run's numbering so the CSV joins cleanly to the previous session's rows.
    """
    import torch
    from .monitor import log_step
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg.learning_rate)
    info = []
    step = start_step
    for epoch in range(epochs):
        for ep in episodes:
            t0 = time.time()
            members = run_group(model, tok, ep, cfg)
            compute_old_logps(model, tok, members, cfg)
            stats = {"epoch": epoch, "step": step, "summary_id": ep.summary_id, "started": t0}
            stats.update(update_from_group(model, tok, members, cfg, optimizer, stats))
            stats["rewards"] = [m["reward"]["total"] for m in members]
            stats["mean_reward"] = sum(stats["rewards"]) / max(1, len(stats["rewards"]))
            for key in ("outcome", "readability", "length", "safety", "coverage", "fkgl", "words_per_turn"):
                stats[key] = _mean_component(members, key)
            # Which FKGL implementation produced the grade is a label, not a number - report the one used.
            stats["fkgl_engine"] = members[0]["reward"].get("fkgl_engine", "")
            stats["turns"] = sum(m["turns_taken"] for m in members) / max(1, len(members))
            stats["breaches"] = sum(len(m["reward"]["breaches"]) for m in members)
            stats["proxy"] = bool(members[0]["reward"].get("proxy_outcome"))
            stats["seconds"] = round(time.time() - t0, 2)
            log_step(cfg, stats, [m for m in members] if log_dialogues else None)
            info.append(stats)
            if on_log:
                on_log(stats)
            if cfg.save_every_steps and (step + 1) % cfg.save_every_steps == 0:
                stats["checkpoint"] = save_checkpoint(cfg, model, tok, step=step + 1)
            step += 1
            del members
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return info


def save_adapter(cfg, model, tok, name: str = "final_adapter") -> str:
    """Write an adapter (and tokenizer, when it is a real one) below cfg.out_dir and return its path.

    `name` is relative to the output root, so `save_checkpoint` passes `checkpoints/checkpoint_step_<n>` and
    the write guard still applies to every step checkpoint.
    """
    out = assert_writable(Path(cfg.out_dir) / name)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    try:
        tok.save_pretrained(str(out))
    except Exception:                                          # noqa: BLE001 - fake tokenizers in tests
        pass
    return str(out)


def save_checkpoint(cfg, model, tok, step: int) -> str:
    """`<out_dir>/checkpoints/checkpoint_step_<n>`, which is where get_latest_checkpoint looks."""
    return save_adapter(cfg, model, tok, name="checkpoints/checkpoint_step_%d" % step)


def write_metrics(cfg, info, path: str = "grpo_metrics.json") -> str:
    p = assert_writable(Path(cfg.out_dir) / path)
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
            "mean_outcome": sum(s.get("outcome", 0) for s in run) / max(1, len(run)),
            "mean_fkgl": sum(s.get("fkgl", 0) for s in run) / max(1, len(run)),
            "total_breaches": sum(s.get("breaches", 0) for s in info),
            "mean_kl": sum(s.get("kl", 0) for s in run) / max(1, len(run)),
            "proxy_rows": sum(1 for s in info if s.get("proxy")),
            "skip_rate": round(1 - len(run) / n_all, 3)}
