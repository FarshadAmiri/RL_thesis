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
import warnings

import torch
import yaml

from educator_rl import Config, build_drug_lexicon, run_rollout
from educator_rl.cohort import load_curated_episodes, MCQ_SCHEMA
from educator_rl.config import ALLOWED_WRITE_ROOT, PKG_ROOT
from educator_rl.data import write_manifest, episode_seed, persona_for
from educator_rl.rollout import chat_text, generate_turn, _record_tokens, _sample_batch
from educator_rl.train import (build_policy, train, write_metrics, update_from_group, compute_old_logps, reuse_policy_logps,
                               build_optimizer, _clip_and_step)

MODEL = "google/medgemma-4b-it"
REWARD_RULES = {"safety": "discharge_regimen_v4", "exam": "recall_then_match_v5",
                "educator_prompt": "specific_discharge_details_v3", "patient_memory": "retain_explanations_v4"}


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def settings(run_name, previous=None, backend="api", precision="auto", provider=None, reward=None,
             turn_credit_beta=None):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_name):
        raise ValueError("Use a short run name such as run_001.")
    root = ALLOWED_WRITE_ROOT / run_name
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Run already exists: {root}. Use a fresh name.")
    data = yaml.safe_load((PKG_ROOT / "config.yaml").read_text(encoding="utf-8"))
    g, m, r, p, t = (data[key] for key in ("grpo", "memory", "reward", "patient", "tutor"))
    if turn_credit_beta is None:
        turn_credit_beta = g.get("turn_credit_beta", 0.0)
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
    print(f"{torch.cuda.get_device_name()} CC {major}.{minor}")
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
                  turn_credit_beta=turn_credit_beta if backend == "local" else 0.0,
                  packed_update=g.get("packed_update", False),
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


def training_selection(cfg, train_set, start, notes):
    """Keep original indices and persona seeds when skipping unsuitable encounters."""
    path = cfg.rl_data_dir / "pruning_results/training_exclusions.json"
    exclusions = json.loads(path.read_text(encoding="utf-8"))
    known = {ep.summary_id for ep in train_set}
    if not isinstance(exclusions, dict) or not set(exclusions).issubset(known):
        raise ValueError("Invalid training exclusion list.")
    eligible = [ep for ep in train_set[start:] if ep.summary_id not in exclusions]
    return eligible[:notes], exclusions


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
             "decode_seconds": round(decode_seconds, 2),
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


def check_patient(cfg):
    """Run the same memory and exam path as training, with aligned, synthetic questions."""
    from educator_rl.config import Episode
    from educator_rl.episode import EpisodeRunner
    from educator_rl.patient import make_patient
    from educator_rl.rollout import _local_turn, _local_exam

    cases = [
        ("Call your doctor if you have a fever.", "When should you call your doctor?",
         ["If I have a fever", "Before breakfast", "After a walk", "On Monday"], "warning"),
        ("Take your medicine with breakfast.", "When should you take your medicine?",
         ["With breakfast", "At bedtime", "After lunch", "Before dinner"], "medicine"),
        ("Rest at home today.", "What should you do today?",
         ["Rest at home", "Run outside", "Go to work", "Go shopping"], "home"),
        ("Visit your doctor next week.", "When is your visit?",
         ["Next week", "Tomorrow", "Next year", "In a month"], "followup"),
        ("Take your medicine with breakfast.", "How many pills should you take?",
         ["One pill", "Two pills", "Three pills", "Four pills"], "medicine"),
        ("Watch for leg swelling.", "Which doctor should you visit?",
         ["A cardiologist", "A surgeon", "A dentist", "A dermatologist"], "followup"),
        ("You were admitted because you had trouble breathing.", "Why did you come to the hospital?",
         ["Shortness of breath", "A broken arm", "A headache", "A rash"], "cause"),
    ]
    runners = []
    for i, (message, question, options, category) in enumerate(cases):
        ep = Episode(summary_id=f"control_{i}", raw_text=message, seed=cfg.seed,
                     mcq_questions=[question], mcq_options=[options], mcq_categories=[category], gold_answers=[0])
        patient = make_patient(cfg)
        patient.memory_debug = []
        runners.append(EpisodeRunner(ep, patient, cfg))
    path = cfg.out_dir / "patient_check.json"
    try:
        _local_turn(runners, [case[0] for case in cases], cfg)
        _local_exam(runners, cfg)
    finally:
        rows = [{"message": case[0], "expect_unknown": i in (4, 5),
                 "memory_raw": r.patient.memory_debug, "memory": r.memory.all_items(),
                 "recovered": bool(r.turns and r.turns[0]["memorize"]["recovered_instructions"]),
                 "exam": r.exam, "score": r.reward["S"] if r.reward else None}
                for i, (case, r) in enumerate(zip(cases, runners))]
        write_json(path, {"effective_batch": cfg.patient_micro_batch, "cases": rows})
    print("[patient_check]", [row["score"] for row in rows], flush=True)
    for i, row in enumerate(rows, 1):
        exam = row.get("exam") or {}
        print("[patient_check] case", i, "message=", row["message"],
              "memory=", row["memory"], "memory_raw=", row["memory_raw"], "recovered=", row["recovered"],
              "raw_recall=", exam.get("raw_recall"), "raw_exam=", exam.get("raw"),
              "picked=", exam.get("picked_letters"), flush=True)
    return rows


def benchmark_patient(cfg, episode):
    from educator_rl.episode import EpisodeRunner
    from educator_rl.patient import make_patient
    from educator_rl.rollout import _local_turn, _local_exam

    messages = [
        "Call your doctor if you have a fever. What will you do?",
        "Take your medicine with breakfast. When will you take it?",
        "Rest at home and drink water. What do you remember?",
        "Visit your doctor next week. When is your visit?",
    ]
    results = []
    for size in (1, 2, 4):
        cfg.patient_micro_batch = size
        runners = [EpisodeRunner(episode, make_patient(cfg), cfg) for _ in messages]
        device = runners[0].patient.device
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        started = perf_counter()
        _local_turn(runners, messages, cfg)
        _local_exam(runners, cfg)
        torch.cuda.synchronize(device)
        seconds = perf_counter() - started
        row = {"micro_batch": size, "effective_batch": cfg.patient_micro_batch,
               "seconds": round(seconds, 3),
               "exams": sum(not r.exam["skipped_empty_memory"] for r in runners)}
        results.append(row)
        print("[benchmark] patient", row, flush=True)
    return results


def benchmark(cfg, model, tok, episode):
    """Compare equal token workloads and time one disposable synthetic update."""
    model.eval()
    prompt = chat_text(episode, [], cfg=cfg)
    prompts = [prompt] * 4
    results = []
    records = None
    for size in (1, 2, 4):
        torch.cuda.empty_cache()
        torch.manual_seed(cfg.seed)
        try:
            if size == 1:
                _sample_batch(model, tok, prompts[:1], cfg)
            torch.cuda.synchronize()
            started = perf_counter()
            samples = []
            for offset in range(0, 4, size):
                samples.extend(_sample_batch(model, tok, prompts[offset:offset + size], cfg, fixed_length=True))
            torch.cuda.synchronize()
            seconds = perf_counter() - started
        except torch.cuda.OutOfMemoryError:
            results.append({"micro_batch": size, "oom": True})
            print(f"[benchmark] batch={size} CUDA OOM", flush=True)
            if size == 1:
                raise
            continue
        records = [rec for _, rec in samples]
        tokens = sum(sum(rec["completion_mask"]) for rec in records)
        if tokens != 4 * cfg.max_completion_len:
            raise RuntimeError("Unequal generation workload. Check stop tokens.")
        row = {"micro_batch": size, "seconds": round(seconds, 3), "tokens": tokens,
               "speedup": round(results[0]["seconds"] / seconds, 2) if results else 1.0}
        results.append(row)
        print("[benchmark]", row, flush=True)
        write_json(cfg.out_dir / "benchmark.json", {"generation": results})
    members = [{"records": [rec.copy() for _ in range(cfg.max_turns)], "keep": True,
                "advantage": adv, "reward": {"R": adv}} for rec, adv in zip(records, (1., -1., 1., -1.))]
    model.train()
    optimizer = build_optimizer(model, cfg)
    torch.cuda.empty_cache()
    times = {}
    operations = [
        ("reference_and_backward", lambda: update_from_group(model, tok, members, cfg, optimizer)),
        ("optimizer_step", lambda: _clip_and_step(model, optimizer, {})),
    ]
    if reuse_policy_logps(model, cfg):
        times["old_logps"] = 0.0
    else:
        operations.insert(0, ("old_logps", lambda: compute_old_logps(model, tok, members, cfg)))
    for label, operation in operations:
        torch.cuda.synchronize()
        started = perf_counter()
        operation()
        torch.cuda.synchronize()
        times[label] = round(perf_counter() - started, 3)
    report = {"generation": results, "update_seconds": times,
              "prompt_tokens": records[0]["attention_mask"].count(1) - cfg.max_completion_len}
    write_json(cfg.out_dir / "benchmark.json", report)
    print("[benchmark] synthetic update", times, flush=True)
    if cfg.patient_backend == "local":
        report["patient"] = benchmark_patient(cfg, episode)
        write_json(cfg.out_dir / "benchmark.json", report)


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


def record_changes(cfg, run_name, previous, prior_settings, start, count, eval_notes, note, last_note=None):
    """Keep the chronological settings history alongside each resumable run."""
    fields = ("learning_rate", "batch_notes", "num_generations", "rollout_micro_batch",
              "patient_micro_batch", "patient_backend", "patient_local_model", "beta_kl",
              "length_coef", "word_budget", "unsafe_reward", "wrong_penalty", "data_weights",
              "max_completion_len", "max_turns", "memory_item_max_words")
    settings_now = {key: getattr(cfg, key) for key in fields}
    settings_now["eval_notes"] = eval_notes
    settings_now["turn_credit_beta"] = cfg.turn_credit_beta
    settings_now["safety_credit_rule"] = cfg.safety_credit_rule if cfg.turn_credit_beta else "episode"
    settings_now["packed_update"] = cfg.packed_update
    settings_now.update(REWARD_RULES)
    history = []
    if prior_settings:
        parent = previous.parent if previous.name == "final_adapter" else previous.parent.parent
        path = parent / "training_changes.json"
        if path.is_file():
            history = json.loads(path.read_text())
        else:
            old = prior_settings["config"]
            prior = {key: old.get(key) for key in fields}
            manifest = parent / "logs/validation_manifest.json"
            prior["eval_notes"] = len(json.loads(manifest.read_text())) if manifest.is_file() else None
            history.append({"run": prior_settings["run_name"], "first_note": prior_settings["start"] + 1,
                            "last_note": start, "settings": prior, "source": "previous run_settings.json"})
    before = history[-1]["settings"] if history else {}
    if history:
        before = {"turn_credit_beta": 0.0, "packed_update": False, **before}
        before.setdefault("safety_credit_rule", "group_fallback" if before["turn_credit_beta"] else "episode")
    if history:
        before = {"safety": "global_matching_v1", "exam": "letter_only_v1",
                  "educator_prompt": "v1", "patient_memory": "v1",
                  "memory_item_max_words": prior_settings["config"]["memory_item_max_words"], **before}
    changes = {key: {"from": before.get(key), "to": value} for key, value in settings_now.items()
               if key in before and before[key] != value}
    if "turn_credit_beta" in changes:
        description = f"Turn credit beta={cfg.turn_credit_beta:g}."
        note = f"{description} {note}".strip()
    if cfg.turn_credit_beta and "safety_credit_rule" in changes:
        note = f"Apply the safety adjustment only to flagged turns after blending. {note}".strip()
    history.append({"run": run_name, "first_note": start + 1, "last_note": last_note or start + count,
                    "notes": count,
                    "previous": previous, "settings": settings_now, "changes": changes, "note": note})
    write_json(cfg.out_dir / "training_changes.json", history)


def run(run_name="run_001", notes=25, previous=None, eval_notes=5, mode="train", precision="auto",
        backend="api", provider=None, reward=None, micro_batch=None, batch_notes=None, patient_micro_batch=1,
        learning_rate=None, change_note="", turn_credit_beta=None, packed_update=None):
    warnings.filterwarnings(
        "ignore", category=FutureWarning, module=r"^bitsandbytes\.backends\.cuda\.ops$",
        message=r"^_check_is_size will be removed in a future PyTorch release\b",
    )
    if notes < 1 or eval_notes < 0 or mode not in ("train", "probe", "benchmark", "patient_check", "evaluate", "test"):
        raise ValueError("Check mode and note counts.")
    if previous:
        previous = Path(previous)
        if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", str(previous)):
            inputs = Path("/kaggle/input") if Path("/kaggle/working").is_dir() else ALLOWED_WRITE_ROOT
            matches = [p for p in inputs.rglob("final_adapter") if p.parent.name == previous.name
                       and (p / "adapter_config.json").is_file()]
            if len(matches) != 1:
                raise ValueError(f"Expected one {previous}/final_adapter in {inputs}, found {len(matches)}. "
                                 "Attach the previous notebook output or specify the exact path.")
            previous = matches[0]
        previous = previous.resolve()
        print(f"[resume] {previous}", flush=True)
        if not (previous / "adapter_config.json").is_file():
            raise ValueError("Pass the exact path to the previous final_adapter or checkpoint_step_N.")
        if json.loads((previous / "adapter_config.json").read_text())["base_model_name_or_path"] != MODEL:
            raise ValueError("This adapter belongs to a different base model.")
    if mode == "benchmark" and previous:
        raise ValueError("Benchmark uses a disposable base model. Set PREVIOUS=None.")
    cfg = settings(run_name, previous, backend, precision, provider, reward, turn_credit_beta)
    if packed_update is not None:
        cfg.packed_update = packed_update
    if patient_micro_batch not in (1, 2, 4):
        raise ValueError("patient_micro_batch must be 1, 2 or 4")
    cfg.patient_micro_batch = patient_micro_batch
    if micro_batch is not None:
        cfg.rollout_micro_batch = micro_batch
    if batch_notes is not None:
        cfg.batch_notes = batch_notes
    if learning_rate is not None:
        if not 0 < learning_rate < 1:
            raise ValueError("Invalid learning rate.")
        cfg.learning_rate = learning_rate
    if mode == "patient_check":
        if backend != "local" or previous:
            raise ValueError("Set PATIENT_BACKEND='local' and PREVIOUS=None.")
        check_patient(cfg)
        return cfg.out_dir
    if mode not in ("probe", "benchmark") and backend == "api":
        key_name = "METIS_API_KEY" if cfg.patient_provider == "metis" else "OPENAI_API_KEY"
        if not os.getenv(key_name):
            raise RuntimeError(f"Missing {key_name}. Set it in Kaggle Secrets or the local environment.")
    if mode == "test" and not previous:
        raise ValueError("The final test requires a trained adapter.")
    if mode == "train" and previous and not (previous / "optimizer_state.pt").is_file():
        raise ValueError("Continuation requires the previous optimizer state.")
    if mode == "train" and backend == "local":
        controls = check_patient(cfg)
        if sum(row["score"] == 1 for row in controls[:4]) < 3:
            raise RuntimeError("Patient check failed: fewer than 3/4 simple instructions answered correctly. "
                               "See patient_check.json before training.")
        if any(row["exam"]["raw_letters"] != ["E"]
               for row in controls if row["expect_unknown"]):
            raise RuntimeError("Patient did not explicitly choose E for missing information. See patient_check.json.")
    train_set = corpus(cfg, "train")
    validation = corpus(cfg, "val")[:eval_notes] if eval_notes else []
    start, step = 0, 0
    prior_settings = None
    if previous and mode == "train":
        state = json.loads((previous / "training_state.json").read_text())
        start, step = int(state["episode_index"]), int(state["step"])
        previous_run = previous.parent if previous.name == "final_adapter" else previous.parent.parent
        prior_settings = json.loads((previous_run / "run_settings.json").read_text())
        if prior_settings["config"]["seed"] != cfg.seed:
            raise ValueError("Keep the seed fixed when continuing a run.")
        if prior_settings.get("split_sha256") != hashlib.sha256(
                (cfg.rl_data_dir / "pruning_results/p5_clean_split.json").read_bytes()).hexdigest():
            raise ValueError("The training split changed since the previous run. Check the corpus before resuming.")
        if state["num_generations"] != cfg.num_generations or state.get("pending_groups", 0):
            raise ValueError("Resume with the same group size from a completed optimizer step.")
    selected, exclusions = training_selection(cfg, train_set, start, notes) if mode == "train" else ([], {})
    if mode == "train" and not selected:
        raise ValueError("No training notes remain in this pass.")
    if mode == "train":
        write_manifest(cfg, selected)
        write_json(cfg.out_dir / "training_exclusions.json", exclusions)
        record_changes(cfg, run_name, previous, prior_settings, selected[0].sequential_id, len(selected),
                       eval_notes, change_note, last_note=selected[-1].sequential_id + 1)
        print(f"[train] {run_name} | {len(selected)} notes | original indices "
              f"{selected[0].sequential_id + 1}–{selected[-1].sequential_id + 1} | lr={cfg.learning_rate:g}", flush=True)
    write_manifest(cfg, validation, "validation_manifest.json")
    torch.manual_seed(cfg.seed)
    model, tok, info = build_policy(cfg)
    if not info["lora"] or not info["quantized"] or not info["gradient_checkpointing"]:
        raise RuntimeError("Expected NF4, LoRA and gradient checkpointing.")
    if previous and not info["resumed_from"]:
        raise RuntimeError("Previous adapter was not loaded.")
    metadata = {"config": asdict(cfg), "reward_rules": REWARD_RULES, "model": info, "mode": mode, "run_name": run_name,
                "previous": previous, "start": start, "selected_notes": len(selected),
                "split_sha256": hashlib.sha256((cfg.rl_data_dir / "pruning_results/p5_clean_split.json").read_bytes()).hexdigest(),
                "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                "git_commit": os.getenv("RL_GIT_COMMIT"), "lexicon_size": len(build_drug_lexicon(cfg))}
    write_json(cfg.out_dir / "run_settings.json", metadata)
    if mode == "benchmark":
        benchmark(cfg, model, tok, max(train_set, key=lambda e: len(e.raw_text)))
        return cfg.out_dir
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
        if before["abstention_rate"] == 1:
            raise RuntimeError("All validation answers were E. Inspect validation_before.json before training.")
    from educator_rl.medication_ner import MODEL as ner_model, REVISION, MedicationNER
    try:
        ner = MedicationNER()
        metadata["ner"] = {"model": ner_model, "revision": REVISION, "device": "cpu", "role": "audit_only"}
    except Exception as exc:
        ner = None
        metadata["ner"] = {"status": "unavailable", "error": type(exc).__name__}
        print(f"[ner] CPU audit unavailable: {type(exc).__name__}", flush=True)
    write_json(cfg.out_dir / "run_settings.json", metadata)
    rows = train(cfg, selected, model, tok, start_step=step, medication_ner=ner)
    write_metrics(cfg, rows)
    updates = sum(bool(x["weights_updated"]) for x in rows)
    metrics = {"notes": len(rows), "optimizer_updates": updates, "skipped_groups": sum(bool(x["skipped"]) for x in rows),
               "packed_conversations": sum(x.get("packed_conversations", 0) for x in rows),
               "patient_calls": sum(x["patient_calls"] for x in rows), "seconds": sum(x["seconds"] for x in rows),
               "next_training_index": rows[-1]["sequential_id"] + 1,
               "ner_seconds": sum(x.get("ner_seconds", 0) for x in rows),
               "ner_candidates": sum(x.get("ner_candidates", 0) for x in rows),
               "ner_groups": sum("ner_seconds" in x for x in rows)}
    for k in ("R", "S", "E", "safety_rate", "fkgl", "words_per_turn", "advantage"):
        metrics[k] = mean(x[k] for x in rows)
    metrics["exam_counts"] = {key: sum(row["exam_counts"][key] for row in rows)
                              for key in rows[0]["exam_counts"]}
    if cfg.turn_credit_beta:
        metrics["turn_credit"] = {
            "beta": cfg.turn_credit_beta,
            "blended_groups": sum(x["credit_mode"] == "blend" for x in rows),
            "safety_credit_rule": cfg.safety_credit_rule,
            "safety_fallback_groups": 0,
            "safety_blended_groups": sum(x["credit_mode"] == "blend" and x["safety_triggered"] for x in rows),
            "replay_seconds": sum(x["replay_seconds"] for x in rows),
            "replay_exams": sum(x["replay_exams"] for x in rows),
            "replay_calls": sum(x["replay_calls"] for x in rows),
            "mean_abs_turn_advantage": mean(x["mean_abs_turn_advantage"] for x in rows),
        }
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
    parser.add_argument("mode", choices=["probe", "benchmark", "patient_check", "train", "evaluate", "test"])
    parser.add_argument("--micro-batch", type=int, choices=[1, 2, 4])
    parser.add_argument("--patient-micro-batch", type=int, choices=[1, 2, 4], default=1)
    parser.add_argument("--batch-notes", type=int, choices=[1, 4, 8])
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--notes", type=int, default=25)
    parser.add_argument("--eval-notes", type=int, default=5)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--turn-credit-beta", type=float)
    parser.add_argument("--packed-update", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--change-note", default="")
    parser.add_argument("--precision", choices=["auto", "bf16", "fp32"], default="auto")
    parser.add_argument("--backend", choices=["api", "local"], default="api")
    parser.add_argument("--provider", choices=["metis", "openai"])
    parser.add_argument("--reward", type=json.loads)
    run(**vars(parser.parse_args()))
