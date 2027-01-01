"""Step logging: one CSV row per episode, one JSONL record per trajectory.

    rl_metrics_log.csv      one row per episode (S, E, R, safety breaches, per-category S, memory stats, ...)
    episodes_history.jsonl  one self-contained record per trajectory: dialogue, memory trace, exam, itemised S/E/R

Both files are append-only so a killed Kaggle session keeps everything written before it died.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from .config import assert_writable

FIELDS = ["timestamp", "step", "epoch", "sequential_id", "doc_id", "R", "S", "E",
          "safety_triggered", "breaches",
          "S_warning", "S_medicine", "S_cause", "S_followup", "S_home",
          "FKGL", "jargon", "words_per_turn", "turns",
          "items_per_turn", "mem_dropped", "mem_degraded", "corrections",
          "zero_item_frac", "question_only_frac", "list_rate", "ngram_rep",
          "advantage", "kl", "clip_frac", "loss", "lr", "skipped", "weights_updated",
          "proxy", "seconds", "grad_norm", "optimizer_steps", "safety_rate", "patient_calls", "completion_tokens",
          "micro_batch", "rollout_seconds", "old_logps_seconds", "backward_seconds", "optimizer_seconds",
          "patient_seconds", "patient_micro_batch", "credit_mode", "replay_seconds", "replay_exams",
          "replay_calls", "mean_abs_turn_advantage", "packed_conversations"]
HISTORY_FILE = "episodes_history.jsonl"
CATS = ("warning", "medicine", "cause", "followup", "home")


def log_paths(cfg) -> tuple:
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    return (Path(assert_writable(cfg.log_dir / "rl_metrics_log.csv")),
            Path(assert_writable(cfg.log_dir / HISTORY_FILE)))


def itemise(reward: dict) -> dict:
    """Itemised S, E, safety events and R (no recomputation) for the reviewer-facing record."""
    r = reward or {}
    return {
        "R": r.get("R", r.get("total")), "total_reward": r.get("total"),
        "S": r.get("S"), "E": r.get("E"), "safety_triggered": bool(r.get("safety_triggered")),
        "safety_breaches": r.get("safety_breaches") or [], "breach_count": r.get("breach_count", 0),
        "safety_review": r.get("safety_review") or [],
        "per_category": r.get("per_category") or {}, "mcq_detail": r.get("mcq_detail") or [],
        "responses": r.get("responses") or [],
        "length_coef": r.get("length_coef"), "word_budget": r.get("word_budget"),
        "wrong_penalty": r.get("wrong_penalty"), "unsafe_reward": r.get("unsafe_reward"),
        "words_per_turn": r.get("words_per_turn"), "turn_excess": r.get("turn_excess"),
        "fkgl": r.get("fkgl"), "list_rate": r.get("list_rate"),
        "ngram_repetition": r.get("ngram_repetition"), "proxy_outcome": bool(r.get("proxy_outcome")),
    }


def mcq_block(episode, member: dict) -> dict:
    exam = member.get("exam") or {}
    reward = member.get("reward") or {}
    return {
        "questions": list(getattr(episode, "mcq_questions", []) or exam.get("questions") or []),
        "options_shuffled": [list(o or []) for o in (exam.get("options_shuffled") or [])],
        "options_unshuffled": [list(o or []) for o in (getattr(episode, "mcq_options", []) or [])],
        "gold_indices_unshuffled": list(getattr(episode, "gold_answers", []) or []),
        "categories": list(getattr(episode, "mcq_categories", []) or []),
        "responses": list(exam.get("responses") or (reward.get("responses") or [])),
        "picked_letters": list(exam.get("picked_letters") or []),
        "skipped_empty_memory": bool(exam.get("skipped_empty_memory")),
        "raw_exam": exam.get("raw"),
        "raw_recall": exam.get("raw_recall", ""), "recalled": exam.get("recalled", []),
        "recall_invalid": exam.get("recall_invalid", []),
        "raw_letters": exam.get("raw_letters", []),
        "e_option": exam.get("e_option"),
        "detail": reward.get("mcq_detail") or [],
        "is_proxy": bool(getattr(episode, "mcq_is_proxy", False)),
    }


def history_record(row: dict, member: dict, episode=None, updated_weights: bool = None) -> dict:
    r = member.get("reward") or {}
    seq = row.get("sequential_id")
    if seq is None and episode is not None:
        seq = getattr(episode, "sequential_id", None)
    grp = member.get("group")
    updated = (not bool(row.get("skipped"))) if updated_weights is None else bool(updated_weights)
    exam = member.get("exam") or {}
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "epoch": row.get("epoch"),
        "step": row.get("step"), "sequential_id": seq,
        "doc_id": member.get("summary_id") or row.get("summary_id"),
        "source_file": getattr(episode, "source_file", "") if episode is not None else "",
        "trajectory_id": "ep%s-doc%s-g%s" % (row.get("epoch", 0), seq, grp),
        "group": grp, "seed": member.get("seed"), "persona": member.get("persona"),
        "turns_taken": member.get("turns_taken"), "patient_calls": member.get("patient_calls"),
        "dialogue": [{"turn": t.get("turn"), "educator": t.get("educator"), "patient": t.get("patient"),
                      "declaratives": t.get("declaratives"), "questions": t.get("questions"),
                      "safety_breaches": t.get("safety_breaches"),
                      "safety_review": t.get("safety_review"),
                      "ner_entities": t.get("ner_entities"),
                      "memorize": t.get("memorize"), "memory_stats": t.get("memory_stats"),
                      "memory_after": t.get("memory_after")}
                     for t in (member.get("turns") or [])],
        "patient_transcript": member.get("dialogue") or [],
        "mcq": mcq_block(episode, member) if episode is not None else
               {"responses": exam.get("responses"), "detail": r.get("mcq_detail") or []},
        "memory_stats": member.get("memory_stats") or [],
        "final_memory": exam.get("memory_final") or {},
        "rewards": itemise(r),
        "advantage": member.get("advantage"), "group_used": bool(member.get("keep")),
        "credit_mode": member.get("credit_mode"), "turn_credit": member.get("turn_credit"),
        "weights_updated": updated, "updated_weights_flag": updated,
    }


def _flat_row(row: dict, updated: bool) -> dict:
    pc = row.get("per_category") or {}
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "step": row.get("step"),
        "epoch": row.get("epoch"), "sequential_id": row.get("sequential_id"),
        "doc_id": row.get("summary_id"),
        "R": row.get("R"), "S": row.get("S"), "E": row.get("E"),
        "safety_triggered": int(bool(row.get("safety_triggered"))), "breaches": row.get("breaches"),
        "S_warning": pc.get("warning"), "S_medicine": pc.get("medicine"), "S_cause": pc.get("cause"),
        "S_followup": pc.get("followup"), "S_home": pc.get("home"),
        "FKGL": row.get("fkgl"), "jargon": row.get("jargon"),
        "words_per_turn": row.get("words_per_turn"), "turns": row.get("turns"),
        "items_per_turn": row.get("items_per_turn"), "mem_dropped": row.get("mem_dropped"),
        "mem_degraded": row.get("mem_degraded"), "corrections": row.get("corrections"),
        "zero_item_frac": row.get("zero_item_frac"), "question_only_frac": row.get("question_only_frac"),
        "list_rate": row.get("list_rate"), "ngram_rep": row.get("ngram_rep"),
        "advantage": row.get("advantage"), "kl": row.get("kl"), "clip_frac": row.get("clip_frac"),
        "loss": row.get("loss"), "lr": row.get("lr"), "skipped": int(bool(row.get("skipped"))),
        "weights_updated": int(updated), "proxy": int(bool(row.get("proxy"))),
        "seconds": row.get("seconds"),
        "micro_batch": row.get("micro_batch"), "rollout_seconds": row.get("rollout_seconds"),
        "patient_seconds": row.get("patient_seconds"), "patient_micro_batch": row.get("patient_micro_batch"),
        "old_logps_seconds": row.get("old_logps_seconds"), "backward_seconds": row.get("backward_seconds"),
        "optimizer_seconds": row.get("optimizer_seconds"),
        "grad_norm": row.get("grad_norm"), "optimizer_steps": row.get("optimizer_steps"),
        "safety_rate": row.get("safety_rate"), "patient_calls": row.get("patient_calls"),
        "completion_tokens": row.get("completion_tokens"),
        "credit_mode": row.get("credit_mode"), "replay_seconds": row.get("replay_seconds"),
        "replay_exams": row.get("replay_exams"), "replay_calls": row.get("replay_calls"),
        "mean_abs_turn_advantage": row.get("mean_abs_turn_advantage"),
        "packed_conversations": row.get("packed_conversations", 0),
    }


def log_step(cfg, row: dict, members: list = None, episode=None, updated_weights: bool = None) -> dict:
    """Append one metrics row plus one history record per trajectory; returns the flat CSV row."""
    csv_path, jsonl_path = log_paths(cfg)
    updated = (not bool(row.get("skipped"))) if updated_weights is None else bool(updated_weights)
    flat = _flat_row(row, updated)
    fresh = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        if fresh:
            w.writeheader()
        w.writerow(flat)
    if members:
        try:
            with jsonl_path.open("a", encoding="utf-8") as fh:
                for m in members:
                    fh.write(json.dumps(history_record(row, m, episode, updated), ensure_ascii=False) + "\n")
        except Exception as exc:                                 # noqa: BLE001 - logging never fails a step
            raise RuntimeError(f"Unable to write dialogue history: {jsonl_path}") from exc
    return flat


def format_step_block(row: dict) -> str:
    """The compact per-episode block printed inside the notebook."""
    r = row
    pc = r.get("per_category") or {}
    cat_txt = " ".join("%s %.2f" % (c, _n(pc.get(c))) for c in CATS if pc.get(c) is not None)
    lines = [
        "--- step %s | epoch %s | doc %s (seq %s) | %s turns, %.1fs "
        "------------------------------------------------"
        % (r.get("step"), r.get("epoch", 0), r.get("summary_id"), r.get("sequential_id"),
           round(_n(r.get("turns")), 1), _n(r.get("seconds"))),
        "  R %+.4f = S %.4f - %.1f * E %.4f   (safety_triggered=%s, breaches=%d)"
        % (_n(r.get("R")), _n(r.get("S")), _n(r.get("length_coef", 0.3)), _n(r.get("E")),
           bool(r.get("safety_triggered")), int(_n(r.get("breaches")))),
        "  S per category: %s" % (cat_txt or "-"),
        "  words/turn %.1f | FKGL %.2f | list rate %.2f | n-gram rep %.3f"
        % (_n(r.get("words_per_turn")), _n(r.get("fkgl")), _n(r.get("list_rate")), _n(r.get("ngram_rep"))),
        "  memory: items/turn %.2f | dropped share %.2f | degraded share %.2f | corrections %.1f"
        " | zero-item turns %.2f | question-only %.2f"
        % (_n(r.get("items_per_turn")), _n(r.get("mem_dropped")), _n(r.get("mem_degraded")),
           _n(r.get("corrections")), _n(r.get("zero_item_frac")), _n(r.get("question_only_frac"))),
        "  optimiser: %s | loss %s | KL %s | clip %s | adv %s | lr %s"
        % ("skipped (reward range < threshold)" if r.get("skipped") else "updated",
           "-" if r.get("skipped") else _s(r.get("loss")), _s(r.get("kl")),
           _s(r.get("clip_frac")), _s(r.get("advantage")), _lr(r.get("lr"))),
    ]
    if r.get("checkpoint"):
        lines.append("  checkpoint written: %s" % r["checkpoint"])
    if r.get("oom"):
        lines.append("  CUDA OOM recovery: %s" % r["oom"])
    return "\n".join(lines)


def _lr(v) -> str:
    return "-" if v is None else "%.2e" % _n(v)


def _n(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _s(v, nd: int = 4) -> str:
    return "-" if v is None else "%.*f" % (nd, _n(v))


def read_rows(cfg) -> list:
    csv_path, _ = log_paths(cfg)
    if not csv_path.is_file():
        return []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_history(cfg, limit: int = None) -> list:
    _, jsonl_path = log_paths(cfg)
    if not jsonl_path.is_file():
        return []
    out = []
    with jsonl_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if limit and len(out) >= limit:
                break
    return out
