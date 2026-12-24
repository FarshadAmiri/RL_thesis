"""One reproducible MedGemma v1 GRPO run on the frozen P5 corpus."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import torch
import yaml

from educator_rl import Config, build_drug_lexicon, run_rollout
from educator_rl.cohort import load_curated_episodes, MCQ_SCHEMA
from educator_rl.config import ALLOWED_WRITE_ROOT, PKG_ROOT
from educator_rl.data import write_manifest, episode_seed, persona_for
from educator_rl.rollout import chat_text, generate_turn, _record_tokens
from educator_rl.train import build_policy, train, write_metrics, update_from_group, compute_old_logps

MODEL = "google/medgemma-4b-it"


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def settings(run_name, previous=None, backend="api", precision="auto", provider=None, reward=None):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_name):
        raise ValueError("Use a short run name such as run_001.")
    root = ALLOWED_WRITE_ROOT / run_name
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Run already exists: {root}. Use a fresh name.")
    data = yaml.safe_load((PKG_ROOT / "config.yaml").read_text(encoding="utf-8"))
    g, m, r, p, t = (data[key] for key in ("grpo", "memory", "reward", "patient", "tutor"))
    if reward:
        if set(reward) - (r.keys() | {"word_budget"}):
            raise ValueError("Unknown reward parameter.")
        if "weights" in reward and set(reward["weights"]) != set(r["weights"]):
            raise ValueError("Provide all five category weights.")
        r.update(reward)
    if backend == "local" and torch.cuda.device_count() < 2:
        raise RuntimeError("The local patient needs a second GPU. Select PATIENT_BACKEND='api' on one GPU.")
    if provider:
        p["provider"] = provider
    if t["model"] != MODEL:
        raise ValueError("This experiment is for MedGemma 4B IT v1.")
    if not torch.cuda.is_available():
        raise RuntimeError("Need a CUDA GPU. Enable a GPU in Kaggle or run on your local NVIDIA card.")
    major, minor = torch.cuda.get_device_capability()
    fp32 = precision == "fp32" or (precision == "auto" and major < 8)
    if not fp32 and major < 8:
        raise RuntimeError("BF16 needs Ampere or newer. Use auto for the T4 FP32 path.")
    free, total = torch.cuda.mem_get_info()
    print(f"{torch.cuda.get_device_name()} CC {major}.{minor} | {free/2**30:.2f}/{total/2**30:.2f} GiB free")
    print("NF4 | compute", "FP32 (experimental on T4)" if fp32 else "BF16")
    return Config(educator_model_id=MODEL, device="cuda:0", load_4bit=True, offload_vision=True,
                  bf16=not fp32, fp32_compute=fp32, out_dir=root, rl_data_dir=PKG_ROOT / "RL_data",
                  summaries_subdir="MultisynDS_P5_CLEAN_en", mcq_subdir="MCQ_jsons",
                  patient_workers=p["workers"], patient_backend=backend, patient_provider=p["provider"], patient_model=p["model"],
                  patient_temp_memorize=p["temp"]["memorize"], patient_temp_dialogue=p["temp"]["dialogue"],
                  patient_temp_exam=p["temp"]["exam"], seed=data["seed"], max_turns=data["episode"]["turns"],
                  word_budget=r.get("word_budget", data["episode"]["word_budget"]), memory_capacity=m["capacity"],
                  memory_item_max_words=m["item_max_words"], memory_p_base=m["p_base"],
                  memory_p_step=m["p_step"], memory_p_max=m["p_max"], wrong_penalty=r["wrong_penalty"],
                  length_coef=r["length_coef"], unsafe_reward=r["unsafe_reward"], data_weights=r["weights"],
                  num_generations=g["group_size"], batch_notes=g["batch_notes"],
                  rollout_micro_batch=g["rollout_micro_batch"], learning_rate=g["learning_rate"],
                  beta_kl=g["kl_beta"], clip_epsilon=g["clip_eps"],
                  skip_group_if_range_below=g["skip_group_if_range_below"],
                  lora_r=g["lora_r"], lora_alpha=g["lora_alpha"], lora_dropout=0.0,
                  lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
                  max_summary_chars=0, max_prompt_len=0, max_completion_len=t["max_new_tokens"],
                  temperature=t["temperature"], top_p=t["top_p"], resume=previous is not None,
                  previous_run_checkpoint=previous or root / "no_previous",
                  save_every_steps=g["save_every_notes"], save_every_minutes=0)


def corpus(cfg, split):
    episodes = load_curated_episodes(cfg, cfg.mcq_dir, split)
    # Freeze the order across runs. Prefer the final prompt version, then include older quizzes.
    episodes.sort(key=lambda ep: ep.mcq_schema != MCQ_SCHEMA)
    for i, ep in enumerate(episodes):
        ep.sequential_id = i
        ep.seed = episode_seed(cfg.seed, i, ep.summary_id)
        ep.patient_profile = persona_for(ep.seed, ep.summary_id)
    if any(ep.mcq_is_proxy for ep in episodes):
        raise ValueError("A proxy exam entered the curated set.")
    return episodes


def probe(cfg, model, tok, ep):
    """Stress the longest training note with a synthetic history, without API calls or an update."""
    history = [{"educator": "Please tell me what you remember about the discharge plan. " * 7,
                "patient": "I want to understand the next step. " * 4} for _ in range(cfg.max_turns - 1)]
    prompt = chat_text(ep, history, cfg=cfg)
    model.eval()
    started = perf_counter()
    reply, pids, ids = generate_turn(model, tok, prompt, cfg, greedy=True)
    if not reply.strip() or not ids:
        raise RuntimeError("Empty model output. Verify the checkpoint and precision.")
    decode_seconds = perf_counter() - started
    # Exercise the largest loss tensor even when greedy decoding stops early.
    sampled = (ids * cfg.max_completion_len)[:cfg.max_completion_len]
    record = _record_tokens(pids, sampled)
    group = [{"records": [record], "keep": True, "advantage": 1.0, "reward": {"R": 1.0}}]
    model.train()
    compute_old_logps(model, tok, group, cfg)
    result = update_from_group(model, tok, group, cfg)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(grad).all() for grad in grads):
        raise RuntimeError("Non-finite or missing gradients.")
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    stats = {"doc_id": ep.summary_id, "prompt_tokens": len(pids), "generated_tokens": len(ids),
             "decode_seconds": round(decode_seconds, 2), "peak_vram_gib": round(torch.cuda.max_memory_allocated()/2**30, 2),
             "loss": result["loss"], "reply": reply}
    if cfg.patient_backend == "local":
        from educator_rl.memory import Memory
        from educator_rl.patient import make_patient
        from educator_rl.sentences import declarative_text
        patient = make_patient(cfg)
        patient.reset(ep)
        statements = declarative_text(reply) or "Please call your doctor if you have a fever."
        result = patient.memorize(statements, Memory(capacity=cfg.memory_capacity))
        stats["patient_memory_items"] = len(result["items"])
        print(f"Local patient memory JSON passed: {stats['patient_memory_items']} items", flush=True)
    print("GPU probe passed", stats)
    write_json(cfg.out_dir / "gpu_probe.json", stats)


def evaluate(cfg, model, tok, episodes, label):
    rows = []
    for ep in episodes:
        print(f"[{label}] {len(rows) + 1}/{len(episodes)} doc={ep.summary_id}", flush=True)
        sample = run_rollout(model, tok, ep, cfg, greedy=True)
        sample.pop("records")
        rows.append(sample)
    keys = ("S", "R", "E", "safety_triggered", "fkgl", "words_per_turn", "list_rate", "ngram_repetition")
    metrics = {k: mean(row["reward"][k] for row in rows) for k in keys}
    details = [q for row in rows for q in row["reward"]["mcq_detail"]]
    metrics["correct_rate"] = mean(q["s"] == 1 for q in details)
    metrics["abstention_rate"] = mean(q["picked"] == "E" for q in details)
    metrics["per_category"] = {cat: mean(q["s"] for q in details if q["category"] == cat)
                               for cat in sorted({q["category"] for q in details})}
    metrics["patient_calls"] = sum(row["patient_calls"] for row in rows)
    write_json(cfg.out_dir / f"{label}.json", {"metrics": metrics, "episodes": rows})
    print(label, metrics)
    return metrics


def run(run_name="run_001", notes=25, previous=None, eval_notes=5, mode="train", precision="auto",
        backend="api", provider=None, reward=None):
    if notes < 1 or eval_notes < 0 or mode not in ("train", "probe", "evaluate", "test"):
        raise ValueError("Check mode and note counts.")
    if previous:
        previous = Path(previous).resolve()
        if not (previous / "adapter_config.json").is_file():
            raise ValueError("Pass the exact path to the previous final_adapter or checkpoint_step_N.")
        if json.loads((previous / "adapter_config.json").read_text())["base_model_name_or_path"] != MODEL:
            raise ValueError("This adapter belongs to a different base model.")
    cfg = settings(run_name, previous, backend, precision, provider, reward)
    if mode != "probe" and backend == "api":
        key_name = "METIS_API_KEY" if cfg.patient_provider == "metis" else "OPENAI_API_KEY"
        if not os.getenv(key_name):
            raise RuntimeError(f"Missing {key_name}. Set it in Kaggle Secrets or the local environment.")
    if mode == "test" and not previous:
        raise ValueError("The final test requires a trained adapter.")
    if mode == "train" and previous and not (previous / "optimizer_state.pt").is_file():
        raise ValueError("Continuation requires the previous optimizer state.")
    train_set = corpus(cfg, "train")
    validation = corpus(cfg, "val")[:eval_notes]
    start, step = 0, 0
    if previous and mode == "train":
        state = json.loads((previous / "training_state.json").read_text())
        start, step = int(state["episode_index"]), int(state["step"])
        previous_run = previous.parent if previous.name == "final_adapter" else previous.parent.parent
        prior_settings = json.loads((previous_run / "run_settings.json").read_text())
        if prior_settings["config"]["seed"] != cfg.seed:
            raise ValueError("Keep the seed fixed when continuing a run.")
        if state["num_generations"] != cfg.num_generations or state["batch_notes"] != cfg.batch_notes:
            raise ValueError("GRPO group/batch mismatch with previous checkpoint.")
    selected = train_set[start:start + notes]
    if mode == "train" and not selected:
        raise ValueError("No training notes remain in this pass.")
    if mode == "train":
        write_manifest(cfg, selected)
    write_manifest(cfg, validation, "validation_manifest.json")
    torch.manual_seed(cfg.seed)
    torch.cuda.reset_peak_memory_stats()
    model, tok, info = build_policy(cfg)
    if not info["lora"] or not info["quantized"] or not info["gradient_checkpointing"]:
        raise RuntimeError("Expected NF4, LoRA and gradient checkpointing.")
    if previous and not info["resumed_from"]:
        raise RuntimeError("Previous adapter was not loaded.")
    metadata = {"config": asdict(cfg), "model": info, "mode": mode, "run_name": run_name,
                "previous": previous, "start": start, "selected_notes": len(selected),
                "split_sha256": hashlib.sha256((cfg.rl_data_dir / "pruning_results/p5_clean_split.json").read_bytes()).hexdigest(),
                "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                "git_commit": os.getenv("RL_GIT_COMMIT"), "lexicon_size": len(build_drug_lexicon(cfg))}
    write_json(cfg.out_dir / "run_settings.json", metadata)
    if mode == "probe":
        if backend == "local":
            from educator_rl.patient import make_patient
            patient = make_patient(cfg)
            print(f"Local patient loaded: {patient.model} on {patient.device}")
        probe(cfg, model, tok, max(train_set, key=lambda e: len(e.raw_text)))
        return cfg.out_dir
    if mode in ("evaluate", "test"):
        subset = corpus(cfg, "test") if mode == "test" else validation
        if not subset:
            raise ValueError("Evaluation needs a nonempty split.")
        write_manifest(cfg, subset, "evaluation_manifest.json")
        evaluate(cfg, model, tok, subset, mode)
        return cfg.out_dir
    if validation:
        before = evaluate(cfg, model, tok, validation, "validation_before")
    rows = train(cfg, selected, model, tok, start_step=step)
    write_metrics(cfg, rows)
    updates = sum(bool(x["weights_updated"]) for x in rows)
    metrics = {"notes": len(rows), "optimizer_updates": updates, "skipped_groups": sum(bool(x["skipped"]) for x in rows),
               "patient_calls": sum(x["patient_calls"] for x in rows), "seconds": sum(x["seconds"] for x in rows),
               "peak_vram_gib": round(torch.cuda.max_memory_allocated()/2**30, 2),
               "next_training_index": start + len(rows)}
    for k in ("R", "S", "E", "safety_rate", "fkgl", "words_per_turn", "advantage"):
        metrics[k] = mean(x[k] for x in rows)
    write_json(cfg.out_dir / "summary.json", metrics)
    if not updates:
        raise RuntimeError("No optimizer update. Review group rewards and safety events before continuing.")
    if validation:
        after = evaluate(cfg, model, tok, validation, "validation_after")
        metrics["validation_delta"] = {k: after[k] - before[k] for k in ("S", "R", "E", "safety_triggered", "fkgl")}
        write_json(cfg.out_dir / "summary.json", metrics)
    print("Completed", cfg.out_dir, metrics)
    return cfg.out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["probe", "train", "evaluate", "test"])
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--notes", type=int, default=25)
    parser.add_argument("--eval-notes", type=int, default=5)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp32"], default="auto")
    parser.add_argument("--backend", choices=["api", "local"], default="api")
    parser.add_argument("--provider", choices=["metis", "openai"])
    parser.add_argument("--reward", type=json.loads)
    run(**vars(parser.parse_args()))
