"""Policy construction, resumable checkpoints, multi-turn GRPO update, and the training loop.

One episode = one summary with G rollouts sharing persona and seed (spec 8). `batch_notes` summaries are
accumulated before one optimiser step; the loss of each rollout is scaled by 1/(G * B) and each masked
sequence by the fixed normaliser L = T * max_new_tokens, with gradients flowing only on educator tokens.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .config import assert_writable, dtype_kw, MIN_TRANSFORMERS  # noqa: F401
from .grpo import grpo_loss, pack_conversation, packed_logprobs, token_logprobs
from .rollout import run_group


def is_peft_checkpoint(path) -> bool:
    p = Path(path)
    return (p / "adapter_config.json").is_file() and any(p.glob("adapter_model*"))


def step_of_checkpoint(path) -> int:
    import re
    m = re.search(r"checkpoint_step_(\d+)$", str(path or ""))
    return int(m.group(1)) if m else 0


def get_latest_checkpoint(cfg):
    """Where to resume from, or None for a fresh run. Mounted input wins over this session's checkpoints."""
    mounted = Path(cfg.previous_run_checkpoint) if cfg.previous_run_checkpoint else None
    if mounted and mounted.is_dir():
        if is_peft_checkpoint(mounted):
            return mounted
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
    return max(cands, key=lambda p: (step_of_checkpoint(p), p.stat().st_mtime))


def model_support(model_id: str, token: str = None) -> dict:
    import json as _json
    import transformers
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    local = Path(model_id) / "config.json"
    if local.is_file():
        conf = _json.loads(local.read_text(encoding="utf-8"))
    else:
        from huggingface_hub import hf_hub_download
        got = hf_hub_download(model_id, "config.json", token=token or os.environ.get("HF_TOKEN"))
        conf = _json.loads(Path(got).read_text(encoding="utf-8"))
    mtype = str(conf.get("model_type", ""))
    out = {"model_id": model_id, "model_type": mtype,
           "architectures": list(conf.get("architectures") or []),
           "declared_transformers": str(conf.get("transformers_version") or ""),
           "transformers": transformers.__version__,
           "supported": bool(mtype) and mtype in CONFIG_MAPPING,
           "needs_upgrade": MIN_TRANSFORMERS.get(mtype, ""),
           "weights_gb_bf16": 0.0}
    try:
        from huggingface_hub import HfApi
        st = HfApi().model_info(model_id, token=token or os.environ.get("HF_TOKEN")).safetensors
        nparam = sum((st or {}).get("parameters", {}).values())
        out["weights_gb_bf16"] = round(nparam * 2 / 1e9, 2)
    except Exception:                           # noqa: BLE001 - size is a convenience, not a requirement
        pass
    return out


def _load_hint(mid: str, exc: Exception) -> str:
    out = ["could not load %s (%s: %s)" % (mid, type(exc).__name__, str(exc).strip()[:180])]
    low = str(exc).lower()
    if any(t in low for t in ("bitsandbytes", "bitandbytes", "4bit", "4-bit", "quantiz", "libbitsandbytes")):
        out.append("LOAD_4BIT needs a working CUDA bitsandbytes build; verify `python -c \"import bitsandbytes as bnb; "
                   "print(bnb.__version__)\"` and reinstall the matching wheel for this torch/CUDA, then Restart -> "
                   "Run All. Without bitsandbytes an 8 GB card cannot hold the bf16 weights.")
    try:
        s = model_support(mid)
        if not s["supported"]:
            need = s["needs_upgrade"] or "newer than %s" % s["transformers"]
            out.append("this runtime has transformers %s with no '%s' architecture; the checkpoint needs %s "
                       "(its config declares %s). After upgrading: Restart -> Run All, because an imported "
                       "transformers cannot be hot-swapped inside a live kernel."
                       % (s["transformers"], s["model_type"], need, s["declared_transformers"] or "no version"))
    except Exception as exc2:                                # noqa: BLE001
        out.append("config.json was unreadable (%s), which usually means no access or no network."
                   % type(exc2).__name__)
    out.append("If the checkpoint is gated, HF_TOKEN must be in the environment - on Kaggle a Secret read by "
               "load_secrets() in cell 1, with the licence accepted on huggingface.co as the same account.")
    out.append("Elsewhere in the same family: 'google/medgemma-4b-it' or ungated 'Qwen/Qwen3.5-4B'.")
    return " | ".join(out)


def cuda_dtype(bf16_enabled: bool, capability: tuple):
    """bfloat16 only where tensor cores support it natively; T4-class cards fall back to float16."""
    import torch
    if not bf16_enabled:
        return torch.float16
    major, _minor = capability if capability else (0, 0)
    return torch.bfloat16 if int(major) >= 8 else torch.float16


def gemma3_fp16_error(model_id: str, model_type: str = "", dtype="") -> str:
    """Return a blocking message when a Gemma 3 checkpoint would run in float16; else None."""
    low = str(model_id or "").lower()
    mtype = str(model_type or "").lower()
    is_gemma3 = (mtype in ("gemma3", "gemma3_text") or "medgemma-4b-it" in low
                 or "gemma-3" in low or "gemma3" in low)
    d = str(dtype or "").lower().replace("torch.", "").strip()
    if not is_gemma3 or d not in ("float16", "fp16", "half"):
        return None
    return ("%s is a Gemma 3 checkpoint and this run resolved to float16. Gemma 3 activations overflow "
            "float16 (NaN, repeated or empty output on T4-class cards); vLLM --dtype float16 does not fix "
            "this, and float32 RMSNorm is already used inside transformers' Gemma3RMSNorm but does not "
            "protect the fp16 residual stream. On a Kaggle T4 keep USE_MEDGEMMA_4B = False (default "
            "Qwen/Qwen3.5-4B); run Gemma 3 / MedGemma 4B only on a bf16-capable GPU (Ampere+: RTX 3060 Ti, "
            "L4, A100) with BF16 = True." % model_id)


def policy_dtype(cfg, device: str):
    import torch
    if getattr(cfg, "fp32_compute", False) or not str(device).startswith("cuda"):
        return torch.float32
    try:
        idx = int(str(device).split(":")[1]) if ":" in str(device) else torch.cuda.current_device()
        cap = torch.cuda.get_device_capability(idx)
    except Exception:                                          # noqa: BLE001 - conservative fallback
        cap = (8, 0)
    return cuda_dtype(bool(getattr(cfg, "bf16", True)), cap)


def build_optimizer(model, cfg):
    """Paged 8-bit AdamW on CUDA when bitsandbytes is usable; plain AdamW on CPU/tests or on any failure."""
    import torch
    params = [p for p in model.parameters() if p.requires_grad]
    name = str(getattr(cfg, "optimizer", "adamw") or "adamw").lower()
    if name in ("paged_adamw_8bit", "adamw_8bit"):
        if any(p.is_cuda for p in params):
            try:
                import bitsandbytes as bnb
                cls = bnb.optim.PagedAdamW8bit if name.startswith("paged_") else bnb.optim.AdamW8bit
                return cls(params, lr=cfg.learning_rate)
            except Exception as exc:                           # noqa: BLE001 - fall back instead of failing
                print("WARN: %s unavailable (%s: %s); using torch.optim.AdamW."
                      % (name, type(exc).__name__, str(exc)[:160]), flush=True)
        else:
            print("[optim] %s requested but trainable parameters are on CPU; using torch.optim.AdamW." % name)
    return torch.optim.AdamW(params, lr=cfg.learning_rate)


def _unwrap_base(model):
    unwrap = getattr(model, "get_base_model", None)
    if callable(unwrap):
        try:
            inner = unwrap()
            if inner is not None and inner is not model:
                return inner
        except Exception:                                      # noqa: BLE001 - non-peft models lack this
            pass
    return model


def _enable_gradient_checkpointing(model):
    """Enable non-reentrant checkpointing on the base model and wire input grads for adapter training."""
    target = _unwrap_base(model)
    ok = False
    for obj in (target, model):
        if obj is None:
            continue
        try:
            obj.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            ok = True
        except TypeError:
            try:
                obj.gradient_checkpointing_enable()
                ok = True
            except Exception:                                  # noqa: BLE001
                pass
        except Exception:                                      # noqa: BLE001
            try:
                obj.gradient_checkpointing_enable()
                ok = True
                continue
            except Exception:
                continue
        if ok:
            break
    for obj in (target, model):
        if obj is None:
            continue
        try:
            obj.enable_input_require_grads()
        except Exception:                                      # noqa: BLE001 - not every module implements it
            pass
        try:
            conf = obj.config
            conf.use_cache = False
            text_conf = getattr(conf, "text_config", None)
            if text_conf is not None:
                text_conf.use_cache = False
        except Exception:                                      # noqa: BLE001
            pass
        if obj is target:
            break
    return ok


def _drop_vision(model):
    """Remove a multimodal model's unused vision/audio towers so their weights free VRAM in text-only RL."""
    inner = getattr(model, "model", None)
    roots = [inner, model] if inner is not None and inner is not model else [model]
    towers = ("visual", "vision_tower", "multi_modal_projector", "embed_vision",
              "audio_tower", "embed_audio")
    n = 0
    for root in roots:
        for name in towers:
            tower = getattr(root, name, None)
            if tower is None or not hasattr(tower, "parameters"):
                continue
            try:
                count = sum(int(p.numel()) for p in tower.parameters())
            except Exception:                                  # noqa: BLE001
                continue
            if count <= 0:
                continue
            try:
                setattr(root, name, None)
            except Exception:                                  # noqa: BLE001 - try deleteattr
                try:
                    delattr(root, name)
                except Exception:                              # noqa: BLE001
                    continue
            n += count
            del tower
    if n == 0:
        return 0
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:                                          # noqa: BLE001
        pass
    return n


def _kbit_split(model):
    import torch
    quantised = bf16 = 0
    for p in model.parameters():
        if p.__class__.__name__ == "Params4bit":
            quantised += p.numel()
        elif p.dtype in (torch.float16, torch.bfloat16):
            bf16 += p.numel()
    return quantised, bf16


def _kbit_cast_fits(bf16_numel, free_bytes):
    return 4 * int(bf16_numel) <= max(0, int(free_bytes)) // 2


def _kbit_fallback(base, gradient_checkpointing: bool = True):
    if gradient_checkpointing:
        _enable_gradient_checkpointing(base)
    for p in base.parameters():
        p.requires_grad_(False)


def _lora_target_keys(model, leaf_names):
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


def _policy_classes(mid=None, kw=None):
    from transformers import AutoModelForCausalLM
    classes = [AutoModelForCausalLM]
    try:
        from transformers import AutoModelForImageTextToText
        classes.append(AutoModelForImageTextToText)
    except ImportError:
        AutoModelForImageTextToText = None
    if mid and AutoModelForImageTextToText is not None:
        try:
            from transformers import AutoConfig
            conf = AutoConfig.from_pretrained(mid, **(kw or {}))
            if (getattr(conf, "vision_config", None) is not None
                    or any("ForConditionalGeneration" in a for a in (getattr(conf, "architectures", None) or []))):
                classes = [AutoModelForImageTextToText, AutoModelForCausalLM]
        except Exception:                                      # noqa: BLE001 - keep the compatibility order
            pass
    return classes


def _load_policy_base(mid, cfg, dtype, device, kw):
    quant = None
    if getattr(cfg, "load_4bit", False) and device.startswith("cuda"):
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
                                   bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
    last = None
    for cls in _policy_classes(mid, kw):
        try:
            if quant is not None:
                m = cls.from_pretrained(mid, quantization_config=quant, device_map={"": device},
                                        **dtype_kw(dtype), **kw)
            else:
                m = cls.from_pretrained(mid, **dtype_kw(dtype), **kw).to(device)
        except Exception as exc:                           # noqa: BLE001 - try the other auto class
            if isinstance(exc, (KeyboardInterrupt, SystemExit)) or "out of memory" in str(exc).lower():
                raise
            last = exc
            continue
        if cls.__name__ != "AutoModelForCausalLM":
            print("[policy] %s is registered as %s; loaded through %s and used text-only"
                  % (mid, ", ".join(getattr(m.config, "architectures", []) or [cls.__name__]), cls.__name__))
        return m
    raise last or RuntimeError("no AutoModel class accepted %s" % mid)


def build_policy(cfg, model_id: str = None, use_lora: bool = True, resume: bool = None):
    import torch
    mid = model_id or cfg.educator_model_id
    device = cfg.educator_device
    dtype = policy_dtype(cfg, device)
    guard = gemma3_fp16_error(mid, "", dtype)
    if guard:
        raise RuntimeError(guard)
    from transformers import AutoTokenizer

    kw = {"token": os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else {}
    try:
        tok = AutoTokenizer.from_pretrained(mid, **kw)
    except Exception as exc:                                       # noqa: BLE001
        raise RuntimeError(_load_hint(mid, exc)) from exc
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        base = _load_policy_base(mid, cfg, dtype, device, kw)
    except Exception as exc:                                       # noqa: BLE001
        raise RuntimeError(_load_hint(mid, exc)) from exc
    guard = gemma3_fp16_error(mid, getattr(base.config, "model_type", ""), dtype)
    if guard:
        raise RuntimeError(guard)
    base.config.pad_token_id = tok.pad_token_id
    vision_dropped = _drop_vision(base) if getattr(cfg, "offload_vision", True) else 0
    if vision_dropped:
        print("[policy] dropped unused vision tower (%d params) to free VRAM for text-only RL"
              % vision_dropped, flush=True)
    want_resume = cfg.resume if resume is None else resume
    ckpt = get_latest_checkpoint(cfg) if want_resume else None
    wrapped, resumed, prep, lora_modules, lora_wrappers = False, None, None, 0, []
    gc_enabled = False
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
                        base = prepare_model_for_kbit_training(base)
                        prep = "peft kbit prep (%d quantised params, %d bf16 params cast to fp32)" % (
                            quantised, bf16_rest)
                    else:
                        _kbit_fallback(base, bool(getattr(cfg, "gradient_checkpointing", True)))
                        prep = ("peft kbit prep skipped its fp32 cast: %d of %d params are a bf16 remainder, "
                                "and casting them needs %.1f GB of the %.1f GB free on %s; base frozen, LoRA "
                                "still trains in fp32"
                                % (bf16_rest, quantised + bf16_rest, 4 * bf16_rest / 1e9, free / 1e9, device))
                except ImportError:
                    _kbit_fallback(base, bool(getattr(cfg, "gradient_checkpointing", True)))
                    prep = "quantised base but peft lacks prepare_model_for_kbit_training; frozen by hand"
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    _kbit_fallback(base, bool(getattr(cfg, "gradient_checkpointing", True)))
                    prep = ("peft's fp32 cast ran out of VRAM; remainder left in bf16 (frozen), adapters fp32")
            if ckpt is not None:
                base = PeftModel.from_pretrained(base, str(ckpt), is_trainable=True)
                resumed = str(ckpt)
            else:
                targets, wrappers, unmatched = _lora_target_keys(base, cfg.lora_target_modules)
                if not targets:
                    targets = list(cfg.lora_target_modules)
                try:
                    base = get_peft_model(base, LoraConfig(
                        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                        target_modules=targets, bias="none", task_type=TaskType.CAUSAL_LM))
                except ValueError as exc:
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
    if getattr(cfg, "gradient_checkpointing", True):
        gc_enabled = _enable_gradient_checkpointing(base)
        if not gc_enabled:
            print("WARN: gradient_checkpointing_enable was not accepted by this model; continuing without it.",
                  flush=True)
    base.train()
    info = {"device": device, "dtype": str(dtype), "lora": wrapped, "resumed_from": resumed,
            "model_revision": getattr(base.config, "_commit_hash", None),
            "start_step": step_of_checkpoint(ckpt),
            "lora_modules": lora_modules, "lora_wrappers": lora_wrappers,
            "quantized": getattr(base, "quantization_method", None), "kbit_prep": prep,
            "optimizer": getattr(cfg, "optimizer", "adamw"),
            "gradient_checkpointing": gc_enabled, "rollout_micro_batch": int(cfg.rollout_micro_batch),
            "vision_params_dropped": vision_dropped}
    if device.startswith("cuda"):
        idx = int(device.split(":")[1]) if ":" in device else torch.cuda.current_device()
        info["device_index"] = idx
        if prep:
            print("[policy] %s" % prep)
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
    if hasattr(model, "disable_adapter"):
        return model.disable_adapter
    return None


def compute_old_logps(model, tok, members, cfg):
    """pi_thetaold log-probs from the policy snapshot that produced the rollouts."""
    import torch
    device = next(model.parameters()).device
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
    """Drop oldest prompt tokens on every record; completion tokens are never touched."""
    for m in members:
        for r in m["records"]:
            c = int(sum(r["completion_mask"]))
            keep_p = min(len(r["completion_mask"]) - c, max(64, int(keep_prompt)))
            r["input_ids"] = r["input_ids"][-(keep_p + c):]
            r["attention_mask"] = r["attention_mask"][-(keep_p + c):]
            r["completion_mask"] = [0] * keep_p + [1] * c


def reuse_policy_logps(model, cfg):
    """The rollout policy is still current for a single deterministic forward/backward pass."""
    import torch
    return (cfg.inner_epochs == 1 and cfg.lora_dropout == 0 and
            not any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in model.modules()) and
            not getattr(model.config, "attention_dropout", 0))


def _update_sequences(model, tok, member, cfg, device, use_packing):
    """Yield one sequence per conversation when possible, otherwise the original turn records."""
    records = member["records"]
    if use_packing:
        text = model.config.get_text_config()
        packed = pack_conversation(records, device, text.sliding_window)
        if packed is not None:
            yield records, lambda: packed_logprobs(model, packed)
            return
    for record in records:
        inputs = _tensors(tok, record, device)
        yield [record], lambda: (token_logprobs(model, *inputs),)


def update_from_group(model, tok, members, cfg, optimizer=None, scaler_stats: dict = None) -> dict:
    """Accumulate gradients for one summary's group (no optimizer step; the loop steps after B summaries).

    Each rollout contributes (1/(G*B*L)) * sum_tokens [ -min(rho*A, clip*rho*A) + beta*KL_k3 ], where the
    sum runs over every educator token of every turn (patient/prompt tokens masked by completion_mask).
    """
    import torch
    device = next(model.parameters()).device
    ref_ctx = _ref_context(model)
    usable = [m for m in members if m.get("keep")]
    if not usable:
        if scaler_stats is not None:
            scaler_stats["skipped_groups"] = scaler_stats.get("skipped_groups", 0) + 1
        return {"skipped": True}
    G = max(1, len(members))
    B = max(1, int(cfg.batch_notes))
    scale = 1.0 / float(G * B)
    epochs = max(1, int(cfg.inner_epochs))
    L = float(cfg.loss_normalizer)
    totals = {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "surrogate": 0.0, "n": 0}
    grad_checked = False
    packed_count = 0
    use_packing = (getattr(cfg, "packed_update", False) and cfg.batch_notes == 1
                   and getattr(model.config, "model_type", None) in ("gemma3", "gemma3_text")
                   and reuse_policy_logps(model, cfg))
    if use_packing:
        text = model.config.get_text_config()
        use_packing = (not getattr(text, "use_bidirectional_attention", False)
                       and getattr(text, "_attn_implementation", None) == "sdpa")
    for _inner in range(epochs):
        for m in usable:
            for records, score in _update_sequences(model, tok, m, cfg, device, use_packing):
                packed_count += int(len(records) > 1)
                if ref_ctx is not None:
                    with ref_ctx(), torch.no_grad():
                        reference = score()
                current = score()
                losses = []
                for i, (r, logp_new) in enumerate(zip(records, current, strict=True)):
                    logp_old = (torch.tensor(r["logp_old"], dtype=torch.float32, device=device)
                                if "logp_old" in r else logp_new.detach())
                    logp_ref = reference[i] if ref_ctx is not None else logp_old
                    advantage = m["turn_credit"][r["turn"]]["advantage"] if m.get("turn_credit") else m["advantage"]
                    loss, st = grpo_loss(logp_new, logp_old, logp_ref, advantage,
                                         clip_epsilon=cfg.clip_epsilon, beta_kl=cfg.beta_kl, normalizer=L)
                    losses.append(loss)
                    totals["loss"] += float(loss.detach())
                    totals["kl"] += st["kl"]
                    totals["clip_frac"] += st["clip_frac"]
                    totals["surrogate"] += st["surrogate"]
                    totals["n"] += 1
                (sum(losses) * (scale / epochs)).backward()
                if not grad_checked:
                    if not any(p.grad is not None and float(p.grad.abs().sum()) > 0
                               for p in model.parameters() if p.requires_grad):
                        raise RuntimeError(
                            "no trainable parameter received a gradient on the first update: the adapted "
                            "modules are not on the forward path. Switch to an educator whose projections peft "
                            "can adapt, or set LOAD_4BIT=False / a different peft release.")
                    grad_checked = True
    n = max(1, totals["n"])
    return {"skipped": False, "loss": totals["loss"] / n, "kl": totals["kl"] / n,
            "clip_frac": totals["clip_frac"] / n, "surrogate": totals["surrogate"] / n,
            "records": totals["n"], "packed_conversations": packed_count,
            "advantage": float(sum(m["advantage"] for m in usable) / len(usable)),
            "rewards": [m["reward"]["R"] for m in members],
            "proxy": bool(members[0]["reward"].get("proxy_outcome"))}


def _clip_and_step(model, optimizer, stats: dict):
    import torch
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    stats["grad_norm"] = float(grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    stats["steps"] = stats.get("steps", 0) + 1


def _mean_component(members, key, default: float = 0.0) -> float:
    vals = [m["reward"].get(key, default) for m in members]
    return round(sum(vals) / max(1, len(vals)), 4)


def build_scheduler(cfg, optimizer, total_steps: int = 0):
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
        raise RuntimeError(f"Cannot save training state at {out}") from exc
    return out


def load_run_state(cfg, ckpt, optimizer=None, scheduler=None) -> dict:
    import torch
    p = state_path(ckpt)
    if ckpt is None or not Path(p).is_file():
        return {}
    try:
        blob = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as exc:                                       # noqa: BLE001
        print("[resume] optimizer_state.pt unreadable (%s): resuming weights only" % type(exc).__name__)
        return {}
    meta = dict(blob.get("meta") or {})
    if optimizer is not None and blob.get("optimizer"):
        try:
            optimizer.load_state_dict(blob["optimizer"])
            meta["optimizer_restored"] = True
        except Exception as exc:                                   # noqa: BLE001
            meta["optimizer_restored"] = False
            meta["optimizer_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:160])
    if scheduler is not None and blob.get("scheduler"):
        try:
            scheduler.load_state_dict(blob["scheduler"])
            meta["scheduler_restored"] = True
        except Exception:                                          # noqa: BLE001
            meta["scheduler_restored"] = False
    return meta


def _memory_group_stats(members) -> dict:
    """Per-episode memory/monitoring numbers averaged over the group (spec 8.5)."""
    if not members:
        return {}
    per = []
    for m in members:
        turns = m.get("turns") or []
        nt = max(1, len(turns))
        incoming = kept = dropped = degraded = corrections = n_items = 0
        zero_turns = q_only = 0
        for t in turns:
            st = t.get("memory_stats") or {}
            inc = int(st.get("incoming") or 0)
            incoming += inc
            kept += int(st.get("kept") or 0)
            dropped += int(st.get("dropped") or 0)
            degraded += int(st.get("degraded") or 0)
            corrections += int(st.get("corrections") or 0)
            n_items += inc
            if inc == 0:
                zero_turns += 1
            decl = t.get("declaratives") or []
            qs = t.get("questions") or []
            if not decl and qs:
                q_only += 1
        per.append({
            "items_per_turn": n_items / nt,
            "mem_dropped": dropped / max(1, incoming),
            "mem_degraded": degraded / max(1, incoming),
            "corrections": corrections,
            "zero_item_frac": zero_turns / nt,
            "question_only_frac": q_only / nt,
        })
    keys = ("items_per_turn", "mem_dropped", "mem_degraded", "corrections", "zero_item_frac",
            "question_only_frac")
    return {k: round(sum(p[k] for p in per) / len(per), 4) for k in keys}


def train(cfg, episodes, model, tok, on_log=None, epochs: int = 1, start_step: int = 0,
          log_dialogues: bool = True, resume_state: dict = None, save_every_minutes: float = None,
          medication_ner=None):
    """Episode loop: G rollouts per summary, gradients accumulated over `batch_notes` summaries per step."""
    import torch
    from .monitor import log_step
    optimizer = build_optimizer(model, cfg)
    print("[train] optimizer %s | gradient_checkpointing %s | rollout_micro_batch %s | accumulate %d group(s)/step"
          % (type(optimizer).__name__, bool(getattr(cfg, "gradient_checkpointing", True)),
             int(getattr(cfg, "rollout_micro_batch", 1)), max(1, int(cfg.batch_notes))), flush=True)
    horizon = max(1, len(episodes) * max(1, epochs) // max(1, cfg.batch_notes))
    scheduler = build_scheduler(cfg, optimizer, total_steps=horizon)
    if resume_state is None:
        ck = get_latest_checkpoint(cfg) if cfg.resume else None
        resume_state = load_run_state(cfg, ck, optimizer, scheduler) if ck else {}
    resume_state = dict(resume_state or {})
    if cfg.resume and (not resume_state.get("optimizer_restored") or not resume_state.get("scheduler_restored")):
        raise RuntimeError("Resume requires a complete optimizer and scheduler checkpoint.")
    if cfg.resume and cfg.lr_scheduler == "constant" and not cfg.warmup_steps:
        # Restoring Adam and LambdaLR also restores the previous learning rate.
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] = cfg.learning_rate
        scheduler.base_lrs = [cfg.learning_rate] * len(optimizer.param_groups)
        scheduler._last_lr = list(scheduler.base_lrs)
        print(f"[resume] effective learning rate: {optimizer.param_groups[0]['lr']:g}", flush=True)
    start_epoch = int(resume_state.get("epoch") or 0)
    want = resume_state.get("episode_index")
    skip_below = int(want) if want is not None else None
    cadence = float(cfg.save_every_minutes if save_every_minutes is None else save_every_minutes) * 60.0
    info, last_save = [], time.time()
    step = start_step
    scaler_stats: dict = {"steps": int(resume_state.get("optimizer_steps", 0))}
    pending = 0

    def _flush_step():
        nonlocal pending
        if pending <= 0:
            return False
        _clip_and_step(model, optimizer, scaler_stats)
        scheduler.step()
        pending = 0
        return True

    for epoch in range(start_epoch, max(1, epochs)):
        for index, ep in enumerate(episodes):
            if skip_below is not None and epoch == start_epoch and ep.sequential_id < skip_below:
                continue
            t0 = time.time()
            torch.manual_seed(ep.seed + epoch * 1000003)
            members = run_group(model, tok, ep, cfg)
            rollout_end = time.perf_counter()
            stats = {"epoch": epoch, "step": step, "summary_id": ep.summary_id,
                     "sequential_id": ep.sequential_id, "started": t0}
            stats["rollout_seconds"] = round(time.time() - t0, 3)
            stats["patient_seconds"] = members[0]["patient_seconds"]
            stats["patient_micro_batch"] = cfg.patient_micro_batch
            retry_unpacked = False
            try:
                if any(m.get("keep") for m in members) and not reuse_policy_logps(model, cfg):
                    compute_old_logps(model, tok, members, cfg)
                stats["old_logps_seconds"] = round(time.perf_counter() - rollout_end, 3)
                stats.update(update_from_group(model, tok, members, cfg, optimizer, scaler_stats))
            except torch.cuda.OutOfMemoryError as exc:
                optimizer.zero_grad(set_to_none=True)
                if cfg.packed_update and cfg.batch_notes == 1:
                    # The packed pass may have contributed partial gradients. Retry the full group
                    # with the original inputs and no context shortening, after releasing its graph.
                    retry_unpacked = True
                    cfg.packed_update = False
                    stats["oom_retry"] = "packed update exceeded VRAM, retried per turn"
                    print("[GRPO] Packed update exceeded VRAM. Switching to per-turn updates.", flush=True)
                else:
                    pending = 0
                    if not cfg.max_prompt_len:
                        raise
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    _truncate_prompts(members, 512)
                    try:
                        compute_old_logps(model, tok, members, cfg)
                        stats.update(update_from_group(model, tok, members, cfg, optimizer, scaler_stats))
                        stats["oom_retry"] = "retried with the last 512 prompt tokens (%s)" % str(exc)[:120]
                    except torch.cuda.OutOfMemoryError as exc2:
                        optimizer.zero_grad(set_to_none=True)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        stats.update({"skipped": True, "oom": "%s" % str(exc2)[:200]})
            if retry_unpacked:
                torch.cuda.empty_cache()
                stats.update(update_from_group(model, tok, members, cfg, optimizer, scaler_stats))
            backward_end = time.perf_counter()
            stats["backward_seconds"] = round(backward_end - rollout_end - stats.get("old_logps_seconds", 0), 3)
            stepped = False
            if not stats.get("skipped"):
                pending += 1
            if pending >= max(1, int(cfg.batch_notes)) or index == len(episodes) - 1:
                stepped = _flush_step()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            stats["optimizer_seconds"] = round(time.perf_counter() - backward_end, 3) if stepped else 0.0
            stats["micro_batch"] = cfg.rollout_micro_batch
            print(f"[GRPO] doc {ep.sequential_id} | rollout {stats['rollout_seconds']}s | "
                  f"old logps {stats.get('old_logps_seconds', 0)}s | reference + backward "
                  f"{stats['backward_seconds']}s | optimizer {stats['optimizer_seconds']}s | "
                  f"packed={stats.get('packed_conversations', 0)} | updated={stepped}", flush=True)
            stats["lr"] = optimizer.param_groups[0]["lr"]
            stats["R"] = _mean_component(members, "R")
            stats["S"] = _mean_component(members, "S")
            stats["E"] = _mean_component(members, "E")
            stats["length_coef"] = float(cfg.length_coef)
            stats["rewards"] = [m["reward"]["R"] for m in members]
            pcats = {}
            for cat in ("warning", "medicine", "cause", "followup", "home"):
                vals = [m["reward"].get("per_category", {}).get(cat) for m in members]
                vals = [float(v) for v in vals if v is not None]
                if vals:
                    pcats[cat] = round(sum(vals) / len(vals), 4)
            stats["per_category"] = pcats
            for key in ("fkgl", "words_per_turn", "list_rate", "ngram_repetition"):
                stats[key] = _mean_component(members, key)
            stats["ngram_rep"] = stats.pop("ngram_repetition")
            stats["jargon"] = None
            stats["turns"] = round(sum(m["turns_taken"] for m in members) / max(1, len(members)), 2)
            stats["safety_rate"] = _mean_component(members, "safety_triggered")
            stats["safety_triggered"] = any(bool(m["reward"].get("safety_triggered")) for m in members)
            stats["breaches"] = sum(int(m["reward"].get("breach_count", 0)) for m in members)
            kept_m = [m for m in members if m.get("keep")]
            stats["advantage"] = (round(sum(abs(m["advantage"]) for m in kept_m) / len(kept_m), 4)
                                  if kept_m else 0.0)
            stats["patient_calls"] = sum(m["patient_calls"] for m in members)
            for key in ("credit_mode", "replay_seconds", "replay_exams", "replay_calls"):
                stats[key] = members[0][key]
            if stats["credit_mode"] == "blend":
                stats["mean_abs_turn_advantage"] = sum(
                    abs(turn["advantage"]) for m in members for turn in m["turn_credit"]
                ) / (len(members) * cfg.max_turns)
            else:
                stats["mean_abs_turn_advantage"] = stats["advantage"]
            questions = [q for m in members for q in m["reward"]["mcq_detail"]]
            stats["exam_counts"] = {
                "recall_unknown": sum(answer is None and i not in m["exam"]["recall_invalid"]
                                      for m in members for i, answer in enumerate(m["exam"]["recalled"])),
                "direct_e": sum(letter == "E" and bool(answer) for m in members
                                for letter, answer in zip(m["exam"]["raw_letters"], m["exam"]["recalled"])),
                "invalid_answers": sum(letter is None for m in members for letter in m["exam"].get("raw_letters", [])),
                "skipped_empty_memory": sum(m["exam"]["skipped_empty_memory"] for m in members),
                "recovered_turns": sum(bool(t["memorize"].get("recovered_instructions"))
                                       for m in members for t in m["turns"]),
                "questions": len(questions),
                "correct": sum(q["picked"] == q["gold"] for q in questions),
                "wrong": sum(q["s"] < 0 for q in questions),
                "unknown": sum(q["picked"] == "E" for q in questions),
                "all_e_dialogues": sum(all(q["picked"] == "E" for q in m["reward"]["mcq_detail"])
                                       for m in members),
            }
            stats["completion_tokens"] = sum(sum(r["completion_mask"]) for m in members for r in m["records"])
            stats["trajectory_ids"] = [m["trajectory_id"] for m in members]
            stats["proxy"] = bool(members[0]["reward"].get("proxy_outcome"))
            stats.update(_memory_group_stats(members))
            if medication_ner is not None:
                try:
                    stats["ner_seconds"] = medication_ner.annotate(members, ep.raw_text, cfg)
                    stats["ner_candidates"] = sum(bool(span.get("review")) for m in members
                                                  for t in m["turns"] for span in t["ner_entities"])
                except Exception as exc:
                    stats["ner_error"] = type(exc).__name__
                    print(f"[ner] Audit disabled: {type(exc).__name__}", flush=True)
                    medication_ner = None
            stats["seconds"] = round(time.time() - t0, 2)
            stats["grad_norm"] = scaler_stats.get("grad_norm") if stepped else None
            stats["optimizer_steps"] = scaler_stats.get("steps", 0)
            stats["weights_updated"] = stepped
            stats["stepped_this_episode"] = stepped
            log_step(cfg, stats, list(members) if log_dialogues else None, episode=ep, updated_weights=stepped)
            info.append(stats)
            if on_log:
                on_log(stats)
            step += 1
            due_count = bool(cfg.save_every_steps) and step % cfg.save_every_steps == 0
            due_clock = cadence > 0 and (time.time() - last_save) >= cadence
            if (due_count or due_clock) and pending == 0:
                saved_at = save_run(cfg, model, tok, step=step, optimizer=optimizer, scheduler=scheduler,
                                    extra={"optimizer_steps": scaler_stats["steps"], "episode_index": ep.sequential_id + 1, "epoch": epoch,
                                           "trigger": "episodes" if due_count else "minutes",
                                           "max_turns": cfg.max_turns, "num_generations": cfg.num_generations,
                                           "batch_notes": cfg.batch_notes, "pending_groups": pending})
                stats["checkpoint"] = saved_at
                last_save = time.time()
            del members
    _flush_step()
    if info:
        last_seq = info[-1].get("sequential_id")
        saved_at = save_run(cfg, model, tok, step=step, optimizer=optimizer, scheduler=scheduler,
                            extra={"optimizer_steps": scaler_stats["steps"], "episode_index": (int(last_seq) + 1) if last_seq is not None else None,
                                   "epoch": max(0, epochs - 1), "trigger": "end of run",
                                   "max_turns": cfg.max_turns, "num_generations": cfg.num_generations,
                                   "batch_notes": cfg.batch_notes},
                            name="final_adapter")
        info[-1]["checkpoint"] = saved_at
    return info


def save_adapter(cfg, model, tok, name: str = "final_adapter") -> str:
    out = assert_writable(Path(cfg.out_dir) / name)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    try:
        tok.save_pretrained(str(out))
    except Exception:                                          # noqa: BLE001 - fake tokenizers in tests
        pass
    return str(out)


def save_checkpoint(cfg, model, tok, step: int, optimizer=None, scheduler=None, extra: dict = None) -> str:
    return save_run(cfg, model, tok, step=step, optimizer=optimizer, scheduler=scheduler, extra=extra)


def write_metrics(cfg, info, path: str = "grpo_metrics.json") -> str:
    p = assert_writable(Path(cfg.out_dir) / path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info, indent=1), encoding="utf-8")
    return str(p)


def summarise(info) -> dict:
    """Aggregate monitoring numbers (spec 8.5)."""
    if not info:
        return {}
    run = [s for s in info if not s.get("skipped")]
    n_all = max(1, len(info))
    n = max(1, len(run))

    def avg(key):
        return sum(float(s.get(key, 0) or 0) for s in run) / n

    per_cat = {}
    for cat in ("warning", "medicine", "cause", "followup", "home"):
        vals = [float((s.get("per_category") or {}).get(cat)) for s in info
                if (s.get("per_category") or {}).get(cat) is not None]
        if vals:
            per_cat[cat] = round(sum(vals) / len(vals), 4)
    return {
        "episodes": len(info), "steps": len(run),
        "skipped_uniform_groups": len(info) - len(run),
        "skip_rate": round(1 - len(run) / n_all, 3),
        "mean_R": round(avg("R"), 4), "mean_S": round(avg("S"), 4), "mean_E": round(avg("E"), 4),
        "S_per_category": per_cat,
        "safety_gate_rate": round(sum(1 for s in info if s.get("safety_triggered")) / n_all, 4),
        "total_breaches": sum(int(s.get("breaches", 0) or 0) for s in info),
        "mean_words_per_turn": round(avg("words_per_turn"), 2),
        "zero_item_frac": round(avg("zero_item_frac"), 4),
        "question_only_frac": round(avg("question_only_frac"), 4),
        "list_rate": round(avg("list_rate"), 4),
        "ngram_repetition": round(avg("ngram_rep"), 4),
        "items_per_turn": round(avg("items_per_turn"), 4),
        "mem_dropped_share": round(avg("mem_dropped"), 4),
        "mem_degradation_share": round(avg("mem_degraded"), 4),
        "corrections": round(avg("corrections"), 4),
        "mean_fkgl": round(avg("fkgl"), 2),
        "mean_kl": round(avg("kl"), 6),
        "proxy_rows": sum(1 for s in info if s.get("proxy")),
    }
