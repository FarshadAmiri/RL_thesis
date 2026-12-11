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

from .config import assert_writable, dtype_kw
from .grpo import grpo_loss, token_logprobs
from .rollout import run_group


def is_peft_checkpoint(path) -> bool:
    """A directory peft can actually load: adapter_config.json plus the adapter weights beside it.

    `adapter_model*` alone is not enough - a full-model dump written by `save_pretrained` on a plain model
    carries no adapter_config.json, and PeftModel.from_pretrained fails on it with "Can't find
    'adapter_config.json'". A directory that fails this test must be a fresh start, not a session-ending error.
    """
    p = Path(path)
    return (p / "adapter_config.json").is_file() and any(p.glob("adapter_model*"))


def get_latest_checkpoint(cfg):
    """Where to resume from, or None for a fresh run. Mounted input wins over this session's checkpoints."""
    mounted = Path(cfg.previous_run_checkpoint) if cfg.previous_run_checkpoint else None
    if mounted and mounted.is_dir():
        if is_peft_checkpoint(mounted):
            return mounted
        # A dataset built from output/ keeps its folder tree, so the checkpoint sits below the mount root.
        # Highest step first, same rule as the working-dir scan below.
        nested = [p.parent for p in mounted.rglob("adapter_model*") if is_peft_checkpoint(p.parent)]
        if nested:
            return max(nested, key=lambda p: (step_of_checkpoint(p), p.stat().st_mtime))
    cdir = Path(cfg.checkpoint_dir)
    if not cdir.is_dir():
        return None
    cands = [p for p in cdir.iterdir()
             if p.is_dir() and (p.name.startswith("checkpoint_step_") or p.name == "final_adapter")
             and is_peft_checkpoint(p)]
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
# The table lives in config.py because the local patient loader needs it too; re-exported here so the existing
# `train.MIN_TRANSFORMERS` references keep working.
from .config import MIN_TRANSFORMERS        # noqa: E402  (kept adjacent to its use in _load_hint)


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


def _kbit_split(model):
    """(parameters bitsandbytes quantised, parameters it left in fp16/bf16).

    bnb rewrites `nn.Linear` modules and nothing else, so an architecture that keeps a fused expert bank as one
    plain parameter - gemma4's MoE does - loads with that bank still in bf16. `prepare_model_for_kbit_training`
    then casts every remaining fp16/bf16 tensor to fp32, and for a multi-GB bank that cast is a single
    multi-GB allocation: measured on MedGemma-2-E4B in int4 it asked for 10.50 GiB on a 14.56 GiB T4.
    """
    import torch
    quantised = bf16 = 0
    for p in model.parameters():
        if p.__class__.__name__ == "Params4bit":
            quantised += p.numel()
        elif p.dtype in (torch.float16, torch.bfloat16):
            bf16 += p.numel()
    return quantised, bf16


def _kbit_cast_fits(bf16_numel, free_bytes):
    """Whether PEFT's fp32 cast fits: 4 bytes per element, and half the card kept for activations and KV."""
    return 4 * int(bf16_numel) <= max(0, int(free_bytes)) // 2


def _kbit_fallback(base):
    """What `prepare_model_for_kbit_training` does besides the fp32 cast: freeze the base, checkpoint gradients.

    The LoRA adapters are created in fp32 either way, so skipping the blanket cast leaves the gradient path
    unchanged; it only keeps the frozen bf16 bank in the dtype it was loaded in.
    """
    try:
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()          # checkpointing drops input grads, and LoRA needs them
    except Exception:                              # noqa: BLE001 - not every architecture implements both
        pass
    for p in base.parameters():
        p.requires_grad_(False)


def _lora_target_keys(model, leaf_names):
    """Full module keys peft can wrap for `leaf_names`, reaching inside architecture wrappers.

    Transformers 5.20's Gemma 4 names its projections q_proj/... but the module carrying that name is a
    `Gemma4ClippableLinear` (a wrapper with a `.linear` child). peft's LoRA only injects into nn.Linear, so the
    wrapper itself is rejected; the weight-bearing child is the module to adapt, and the wrapper's forward
    still calls it. Returns (keys, wrapper class names, leaf names that matched nothing).
    """
    import torch
    names = set(leaf_names)
    keys, wrappers, seen = [], [], {n: 0 for n in names}
    for path, mod in model.named_modules():
        leaf = path.rsplit(".", 1)[-1]
        if leaf not in names:
            continue
        if isinstance(mod, torch.nn.Linear):
            keys.append(path)
            seen[leaf] += 1
            continue
        inner = getattr(mod, "linear", None)
        inner_name = "linear" if isinstance(inner, torch.nn.Linear) else None
        if inner_name is None:
            kids = [(n, m) for n, m in mod.named_children() if isinstance(m, torch.nn.Linear)]
            inner_name = kids[0][0] if len(kids) == 1 else None
        if inner_name:
            keys.append(path + "." + inner_name)
            wrappers.append(type(mod).__name__)
            seen[leaf] += 1
    return keys, wrappers, [n for n, c in seen.items() if not c]


def _policy_classes():
    """Auto classes to try, in order. MedGemma checkpoints ship a vision tower and are registered as
    image-text-to-text, which AutoModelForCausalLM refuses; the fallback loads the same weights text-only."""
    from transformers import AutoModelForCausalLM
    classes = [AutoModelForCausalLM]
    try:
        from transformers import AutoModelForImageTextToText
        classes.append(AutoModelForImageTextToText)
    except ImportError:
        pass
    return classes


def _load_policy_base(mid, cfg, dtype, device, kw):
    quant = None
    if getattr(cfg, "load_4bit", False) and device.startswith("cuda"):
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
                                   bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
    last = None
    for cls in _policy_classes():
        try:
            if quant is not None:
                m = cls.from_pretrained(mid, quantization_config=quant, device_map={"": device},
                                        **dtype_kw(dtype), **kw)
            else:
                m = cls.from_pretrained(mid, **dtype_kw(dtype), **kw).to(device)
        except (ValueError, KeyError) as exc:       # this auto class does not accept the config; try the next
            last = exc
            continue
        if cls.__name__ != "AutoModelForCausalLM":
            print("[policy] %s is registered as %s; loaded through %s and used text-only"
                  % (mid, ", ".join(getattr(m.config, "architectures", []) or [cls.__name__]), cls.__name__))
        return m
    raise last or RuntimeError("no AutoModel class accepted %s" % mid)


def build_policy(cfg, model_id: str = None, use_lora: bool = True, resume: bool = None):
    """Load the educator. bf16 on CUDA, fp32 on CPU; LoRA only when peft is installed.

    `cfg.load_4bit` loads the base weights in int4 (bitsandbytes), which is how an 8B educator fits a 16 GB T4;
    the LoRA adapters still train in fp32/bf16, so the gradient path is unchanged.

    Returns (model, tokenizer, info). `info["resumed_from"]` names the adapter it continued from, which is
    the difference between a real resume and silently training a second copy from scratch.
    """
    import torch
    from pathlib import Path
    from transformers import AutoTokenizer

    mid = model_id or cfg.educator_model_id
    # Resolved to one explicit card: "cuda" plus device_map="auto" is how a quantised educator spreads across
    # both T4s and displaces the patient, which is the failure this whole layout exists to avoid.
    device = cfg.educator_device
    dtype = torch.bfloat16 if (cfg.bf16 and device.startswith("cuda")) else torch.float32
    kw = {"token": os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else {}  # gated: gemma, medgemma, llama
    try:
        tok = AutoTokenizer.from_pretrained(mid, **kw)
    except Exception as exc:                                       # noqa: BLE001 - HF raises many types
        raise RuntimeError(_load_hint(mid, exc)) from exc
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        base = _load_policy_base(mid, cfg, dtype, device, kw)
    except Exception as exc:                                       # noqa: BLE001 - HF raises many types
        raise RuntimeError(_load_hint(mid, exc)) from exc
    base.config.pad_token_id = tok.pad_token_id
    want_resume = cfg.resume if resume is None else resume
    ckpt = get_latest_checkpoint(cfg) if want_resume else None
    wrapped, resumed, prep, lora_modules, lora_wrappers = False, None, None, 0, []
    if use_lora:
        try:
            from peft import LoraConfig, PeftModel, TaskType, get_peft_model
            if getattr(cfg, "load_4bit", False) and getattr(base, "quantization_method", None) is not None:
                quantised, bf16_rest = _kbit_split(base)
                free = 0
                if device.startswith("cuda"):
                    idx = int(device.split(":")[1]) if ":" in device else torch.cuda.current_device()
                    free = torch.cuda.mem_get_info(idx)[0]
                try:
                    from peft import prepare_model_for_kbit_training
                    if _kbit_cast_fits(bf16_rest, free):
                        base = prepare_model_for_kbit_training(base)   # freezes the base, fp32 norms/heads
                        prep = "peft kbit prep (%d quantised params, %d bf16 params cast to fp32)" % (
                            quantised, bf16_rest)
                    else:
                        _kbit_fallback(base)
                        prep = ("peft kbit prep skipped its fp32 cast: %d of %d params are a bf16 remainder "
                                "(fused expert bank), and casting them needs %.1f GB of the %.1f GB free on %s; "
                                "base frozen, LoRA still trains in fp32"
                                % (bf16_rest, quantised + bf16_rest, 4 * bf16_rest / 1e9, free / 1e9, device))
                except ImportError:
                    _kbit_fallback(base)
                    prep = "quantised base but peft lacks prepare_model_for_kbit_training; frozen by hand"
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    _kbit_fallback(base)
                    prep = ("peft's fp32 cast ran out of VRAM even though it was predicted to fit; remainder "
                            "left in bf16 (frozen), adapters still fp32")
            if ckpt is not None:
                base = PeftModel.from_pretrained(base, str(ckpt), is_trainable=True)
                resumed = str(ckpt)
            else:
                # Exact module keys, not leaf names: on Gemma 4 the module named q_proj is a clipping wrapper
                # and peft refuses to replace it, so the key points at the wrapper's inner linear instead.
                targets, wrappers, unmatched = _lora_target_keys(base, cfg.lora_target_modules)
                if not targets:                       # nothing matched: let peft report the bad leaf names
                    targets = list(cfg.lora_target_modules)
                try:
                    base = get_peft_model(base, LoraConfig(
                        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                        target_modules=targets, bias="none", task_type=TaskType.CAUSAL_LM))
                except ValueError as exc:                               # noqa: BLE001 - one readable FIX
                    raise RuntimeError(
                        "peft could not inject LoRA into %s: %s. The architecture wraps its projections in a "
                        "module class this peft does not adapt; use an educator with plain nn.Linear "
                        "projections, or pin a peft release that supports the wrapper."
                        % (mid, str(exc).splitlines()[0])) from exc
                lora_modules = len(targets)
                lora_wrappers = sorted(set(wrappers))
                if lora_wrappers:
                    print("[policy] %s wraps its projections in %s; LoRA targets %d modules and reaches "
                          "inside the wrappers to their linear child"
                          % (mid, ", ".join(lora_wrappers), lora_modules))
                if unmatched:
                    print("FIX: LORA_TARGET_MODULES names %s, but no module with that name was found - those "
                          "layers stay frozen." % ", ".join(unmatched))
            wrapped = True
        except ImportError:
            print("[policy] peft not installed - training the full weights instead")
            ckpt = None
            resumed = None
    base.train()
    info = {"device": device, "dtype": str(dtype), "lora": wrapped, "resumed_from": resumed,
            "start_step": step_of_checkpoint(ckpt),
            "lora_modules": lora_modules, "lora_wrappers": lora_wrappers,
            "quantized": getattr(base, "quantization_method", None), "kbit_prep": prep}
    if device.startswith("cuda"):
        idx = int(device.split(":")[1]) if ":" in device else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(idx)
        info["vram_gb"], info["vram_free_gb"] = round(total / 1e9, 1), round(free / 1e9, 1)
        info["device_index"] = idx
        if prep:
            print("[policy] %s" % prep)
        if getattr(cfg, "load_4bit", False) and free < 1.5e9:
            print("FIX: int4 left only %.1f GB free on %s, and a rollout holds %d generations at once. Use the "
                  "4B educator (google/medgemma-4b-it, 8.6 GB bf16, LOAD_4BIT = False) - this MoE keeps its "
                  "expert bank in bf16 because bitsandbytes only rewrites nn.Linear." % (free / 1e9, device,
                                                                                       cfg.num_generations))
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
    # Sampled with dropout off (eval), so the reference log-probs are taken the same way; the update that
    # follows runs in train mode and the clip band absorbs the LoRA dropout difference.
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for m in members:
                for r in m["records"]:
                    r["logp_old"] = _logps(model, tok, r, device).detach().cpu().tolist()
    finally:
        if was_training:
            model.train()


def _truncate_prompts(members, keep_prompt: int) -> None:
    """Drop the oldest prompt tokens on every record; completion tokens are never touched.

    Used only on the OOM retry, so a too-long context costs a shorter prompt instead of the whole group's
    gradient. The caller recomputes logp_old afterwards, otherwise the ratio compares two contexts.
    """
    for m in members:
        for r in m["records"]:
            c = int(sum(r["completion_mask"]))
            keep_p = min(len(r["completion_mask"]) - c, max(64, int(keep_prompt)))
            r["input_ids"] = r["input_ids"][-(keep_p + c):]
            r["attention_mask"] = r["attention_mask"][-(keep_p + c):]
            r["completion_mask"] = [0] * keep_p + [1] * c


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
    grad_checked = False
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
                if not grad_checked:
                    # An adapter that is not on the forward path trains nothing and logs a flat curve; name
                    # that on the first update instead of spending the session on it.
                    if not any(p.grad is not None and float(p.grad.abs().sum()) > 0
                               for p in model.parameters() if p.requires_grad):
                        raise RuntimeError(
                            "no trainable parameter received a gradient on the first update: the adapted "
                            "modules are not on the forward path (an architecture wrapper may read the "
                            "weight directly instead of calling the module). Switch to an educator whose "
                            "projections peft can adapt, or set LOAD_4BIT=False / a different peft release.")
                    grad_checked = True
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


def build_scheduler(cfg, optimizer, total_steps: int = 0):
    """constant | linear | cosine over the run's optimiser steps, with optional warmup.

    A LambdaLR is returned even for "constant" so the checkpoint always contains a scheduler state dict: a
    resumed run then continues the decay curve it was on instead of silently restarting it at full lr.
    """
    import math
    import torch
    warm = max(0, int(cfg.warmup_steps or 0))
    horizon = max(1, int(total_steps or 1))

    def factor(step: int) -> float:
        if warm and step < warm:
            return (step + 1) / float(warm)
        done = (step - warm) / float(horizon) if cfg.lr_scheduler != "constant" else 0.0
        p = min(1.0, max(0.0, done))
        if cfg.lr_scheduler == "linear":
            return 1.0 - p
        if cfg.lr_scheduler == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * p))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)


def state_path(ckpt) -> Path:
    return Path(ckpt) / "optimizer_state.pt"


def meta_path(ckpt) -> Path:
    return Path(ckpt) / "training_state.json"


def save_run(cfg, model, tok, step: int, optimizer=None, scheduler=None, extra: dict = None,
             name: str = None) -> str:
    """Adapter + optimizer + scheduler + position, written to one directory `get_latest_checkpoint` finds.

    An adapter alone resumes the weights and nothing else: the run restarts Adam's moments, the schedule jumps
    back to full learning rate, and the episode loop starts again from document 0. The position is stored as the
    `sequential_id` of the next episode to train, which is stable across runs because the corpus order is.
    """
    import torch
    out = save_adapter(cfg, model, tok, name=name or ("checkpoints/checkpoint_step_%d" % step))
    meta = {"step": int(step), "saved_at": round(time.time(), 3),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta.update(extra or {})
    try:
        if optimizer is not None:
            torch.save({"optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict() if scheduler is not None else None,
                        "meta": meta}, state_path(out))
        meta_path(out).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    except Exception as exc:                                       # noqa: BLE001 - the adapter is still usable
        print("[ckpt] adapter written at %s but the optimiser state failed: %s" % (out, exc))
    return out


def load_run_state(cfg, ckpt, optimizer=None, scheduler=None) -> dict:
    """Restore optimiser and scheduler into the given objects; returns the recorded position.

    {} when the checkpoint predates this function (adapter-only), which is a weights resume, not a run resume -
    the caller says so out loud rather than pretending the episode index came back.
    """
    import torch
    p = state_path(ckpt)
    if ckpt is None or not Path(p).is_file():
        return {}
    try:
        blob = torch.load(p, map_location="cpu", weights_only=False)
    except Exception as exc:                                       # noqa: BLE001 - a torn file is no file
        print("[resume] optimizer_state.pt unreadable (%s): resuming weights only" % type(exc).__name__)
        return {}
    meta = dict(blob.get("meta") or {})
    if optimizer is not None and blob.get("optimizer"):
        try:
            optimizer.load_state_dict(blob["optimizer"])
            meta["optimizer_restored"] = True
        except Exception as exc:                                   # noqa: BLE001 - shape mismatch is worth naming
            meta["optimizer_restored"] = False
            meta["optimizer_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:160])
    if scheduler is not None and blob.get("scheduler"):
        try:
            scheduler.load_state_dict(blob["scheduler"])
            meta["scheduler_restored"] = True
        except Exception:                                          # noqa: BLE001 - a changed schedule restarts
            meta["scheduler_restored"] = False
    return meta


def train(cfg, episodes, model, tok, on_log=None, epochs: int = 1, start_step: int = 0,
          log_dialogues: bool = True, resume_state: dict = None, save_every_minutes: float = None):
    """Episode loop with memory hygiene, two save triggers, and CSV + JSONL logging.

    `on_log(step_dict)` receives one dict per episode. Steps are numbered continuously through the epochs and
    `start_step` continues a resumed run's numbering so the CSV joins cleanly to the previous session's rows.

    `resume_state` is what `load_run_state` returned: it carries `episode_index` and `epoch`, so a run that died
    at document 412 starts at document 412 rather than at document 0 with a warm optimiser.
    """
    import torch
    from .monitor import log_step
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg.learning_rate)
    horizon = max(1, len(episodes) * max(1, epochs) // max(1, cfg.gradient_accumulation_steps))
    scheduler = build_scheduler(cfg, optimizer, total_steps=horizon)
    if resume_state is None:
        # `resume_state=None` means "work it out from cfg.resume"; an explicit {} is a fresh optimiser on purpose.
        # The adapter itself was already restored inside build_policy - this is the other half of the resume.
        ck = get_latest_checkpoint(cfg) if cfg.resume else None
        resume_state = load_run_state(cfg, ck, optimizer, scheduler) if ck else {}
    resume_state = dict(resume_state or {})
    start_epoch = int(resume_state.get("epoch") or 0)
    want = resume_state.get("episode_index")
    skip_below = int(want) if want is not None else None
    cadence = float(cfg.save_every_minutes if save_every_minutes is None else save_every_minutes) * 60.0
    info, last_save, saved_at = [], time.time(), None
    step = start_step
    for epoch in range(start_epoch, max(1, epochs)):
        for ep in episodes:
            if skip_below is not None and epoch == start_epoch and ep.sequential_id < skip_below:
                continue
            t0 = time.time()
            members = run_group(model, tok, ep, cfg)
            compute_old_logps(model, tok, members, cfg)
            stats = {"epoch": epoch, "step": step, "summary_id": ep.summary_id,
                     "sequential_id": ep.sequential_id, "started": t0}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()          # the generation KV cache and the old-logp logits are done
            try:
                stats.update(update_from_group(model, tok, members, cfg, optimizer, stats))
            except torch.cuda.OutOfMemoryError as exc:
                # The update is the peak of the step. One retry on a shorter prompt salvages the episode's
                # gradient; only a second failure skips it, which is cheaper than losing the session.
                optimizer.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _truncate_prompts(members, 512)
                try:
                    compute_old_logps(model, tok, members, cfg)
                    stats.update(update_from_group(model, tok, members, cfg, optimizer, stats))
                    stats["oom_retry"] = "retried with the last 512 prompt tokens (%s)" % str(exc)[:120]
                except torch.cuda.OutOfMemoryError as exc2:
                    optimizer.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    stats.update({"skipped": True, "oom": "%s" % str(exc2)[:200]})
            # The schedule advances with the optimiser, not with the calendar: a skipped group moved no weights,
            # and stepping the scheduler there both warns (torch wants a step first) and burns decay budget.
            if not stats.get("skipped"):
                scheduler.step()
            stats["lr"] = optimizer.param_groups[0]["lr"]
            stats["rewards"] = [m["reward"]["total"] for m in members]
            stats["mean_reward"] = sum(stats["rewards"]) / max(1, len(stats["rewards"]))
            for key in ("outcome", "readability", "read_band", "length", "safety", "hallucination", "process",
                        "coverage", "jargon", "fkgl", "words_per_turn"):
                stats[key] = _mean_component(members, key)
            stats["weights"] = cfg.reward_weights()
            # Averaging is linear, so weighting the group means gives the same contributions as averaging the
            # per-member contributions - and keeps R_total == sum(R_*) true in an ablation run, where the raw
            # columns still show what a switched-off term would have charged.
            stats["contributions"] = {"outcome": stats["weights"]["outcome"] * stats["outcome"],
                                      "readability": stats["readability"],
                                      "length": stats["weights"]["length"] * stats["length"],
                                      "safety": stats["weights"]["safety"] * stats["safety"],
                                      "hallucination": stats["weights"]["hallucination"] * stats["hallucination"],
                                      "process": stats["weights"]["process"] * stats["process"]}
            # Which FKGL implementation produced the grade is a label, not a number - report the one used.
            stats["fkgl_engine"] = members[0]["reward"].get("fkgl_engine", "")
            stats["turns"] = sum(m["turns_taken"] for m in members) / max(1, len(members))
            stats["trajectory_ids"] = [m["trajectory_id"] for m in members]
            stats["breaches"] = sum(len(m["reward"]["breaches"]) for m in members)
            stats["hallu_concepts"] = sum(len(m["reward"].get("hallu_concepts") or []) for m in members)
            # A zero on an unmeasurable term is not a pass, so the group says which of its two guards were live.
            stats["safety_unmeasured"] = int(bool(members) and all(
                m["reward"].get("safety_unmeasured") for m in members))
            stats["hallucination_unmeasured"] = int(bool(members) and all(
                m["reward"].get("hallucination_unmeasured") for m in members))
            stats["proxy"] = bool(members[0]["reward"].get("proxy_outcome"))
            stats["seconds"] = round(time.time() - t0, 2)
            log_step(cfg, stats, [m for m in members] if log_dialogues else None, episode=ep)
            info.append(stats)
            if on_log:
                on_log(stats)
            step += 1
            due_count = bool(cfg.save_every_steps) and step % cfg.save_every_steps == 0
            due_clock = cadence > 0 and (time.time() - last_save) >= cadence
            if due_count or due_clock:
                saved_at = save_run(cfg, model, tok, step=step, optimizer=optimizer, scheduler=scheduler,
                                    extra={"episode_index": ep.sequential_id + 1, "epoch": epoch,
                                           "trigger": "episodes" if due_count else "minutes",
                                           "max_turns": cfg.max_turns, "num_generations": cfg.num_generations})
                stats["checkpoint"] = saved_at
                last_save = time.time()
            del members
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if info:
        # `final_adapter` is a resume point like any other: the index is the episode after the last one that
        # trained, so mounting it and reruning finishes the window instead of repeating it.
        last_seq = info[-1].get("sequential_id")
        saved_at = save_run(cfg, model, tok, step=step, optimizer=optimizer, scheduler=scheduler,
                            extra={"episode_index": (int(last_seq) + 1) if last_seq is not None else None,
                                   "epoch": max(0, epochs - 1), "trigger": "end of run",
                                   "max_turns": cfg.max_turns, "num_generations": cfg.num_generations},
                            name="final_adapter")
        info[-1]["checkpoint"] = saved_at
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


def save_checkpoint(cfg, model, tok, step: int, optimizer=None, scheduler=None, extra: dict = None) -> str:
    """`<out_dir>/checkpoints/checkpoint_step_<n>` - the same directory `save_run` writes during the loop."""
    return save_run(cfg, model, tok, step=step, optimizer=optimizer, scheduler=scheduler, extra=extra)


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
    n = max(1, len(run))

    def avg(key):
        return sum(s.get(key, 0) or 0 for s in run) / n

    weights = next((s.get("weights") for s in info if s.get("weights")), {})
    terms = ("outcome", "readability", "length", "safety", "hallucination", "process")
    out = {"episodes": len(info), "steps": len(run),
           "skipped_zero_variance": len(info) - len(run),
           "mean_reward": avg("mean_reward"), "mean_outcome": avg("outcome"),
           "mean_fkgl": avg("fkgl"), "mean_hallucination": avg("hallucination"),
           "total_hallu_concepts": sum(s.get("hallu_concepts", 0) for s in info),
           "total_breaches": sum(s.get("breaches", 0) for s in info),
           "rows_safety_unmeasured": sum(1 for s in info if s.get("safety_unmeasured")),
           "mean_kl": avg("kl"),
           "proxy_rows": sum(1 for s in info if s.get("proxy")),
           "skip_rate": round(1 - len(run) / n_all, 3)}
    # An ablation run has to report what the switched-off terms would have cost, or the comparison between two
    # runs is unfalsifiable: `reward_terms` are the unweighted per-term means, `ablated_terms` names the zeros.
    out["reward_weights"] = weights
    out["reward_terms"] = {k: round(avg(k), 4) for k in terms}
    out["ablated_terms"] = sorted(k for k, w in weights.items() if w == 0)
    return out
