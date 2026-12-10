"""Step logging: one CSV row per episode for the curves, one JSONL record per trajectory for the read-back.

The V2 spec rewrote a single `verbose_dialogues.json` on every step (read whole file, append, write whole
file). A Kaggle session that dies mid-write loses the entire transcript history, and the cost grows with the
run, so this writes append-only JSONL instead and keeps the CSV append that part of the spec got right.

Two files, two jobs:

    rl_metrics_log.csv    one row per episode, numeric, for pandas and the curves
    episodes_history.jsonl  one row per (episode, group member): the dialogue, the MCQ items with the patient's
                            answer and the gold beside it, and every reward term itemised

The history record is the artifact a reviewer reads without running anything, so its keys are the ones the
architecture directive names (`sequential_id`, `trajectory_id`, `total_reward`, `updated_weights_flag`) rather
than the shorter internal names `trajectory_reward` returns. `itemise` is the single mapping between them.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from .config import assert_writable

FIELDS = ["timestamp", "step", "epoch", "sequential_id", "doc_id", "R_total", "R_outcome", "R_readability",
          "R_length", "R_safety", "R_hallucination", "R_process", "coverage", "jargon", "FKGL", "fkgl_engine",
          "words_per_turn", "turns", "breaches", "hallu_concepts", "safety_unmeasured", "hallu_unmeasured",
          "advantage", "kl", "clip_frac", "loss", "lr", "skipped", "weights_updated",
          "proxy", "seconds"]
HISTORY_FILE = "episodes_history.jsonl"


def log_paths(cfg) -> tuple:
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    return (Path(assert_writable(cfg.log_dir / "rl_metrics_log.csv")),
            Path(assert_writable(cfg.log_dir / HISTORY_FILE)))


def itemise(reward: dict) -> dict:
    """The directive's names for the numbers `trajectory_reward` already returns. No recomputation."""
    r = reward or {}
    return {"total_reward": r.get("total"), "outcome_reward": r.get("outcome"),
            "readability_reward": r.get("readability"), "readability_band": r.get("read_band"),
            "length_penalty": r.get("length"), "safety_penalty": r.get("safety"),
            "safety_breaches": r.get("breaches") or [],
            "safety_unmeasured": bool(r.get("safety_unmeasured")),
            "hallucination_reward": r.get("hallucination"),
            "hallucinated_concepts": [h.get("drug") for h in (r.get("hallu_concepts") or [])],
            "hallucination_unmeasured": bool(r.get("hallucination_unmeasured")),
            "process_reward": r.get("process"),
            "coverage": r.get("coverage"), "jargon_density": r.get("jargon"), "fkgl": r.get("fkgl"),
            "fkgl_engine": r.get("fkgl_engine"), "words_per_turn": r.get("words_per_turn"),
            "proxy_outcome": bool(r.get("proxy_outcome")),
            # Which coefficients this run used, beside the numbers they produced: an ablation table is only
            # readable if every record states for itself whether a term was switched off or genuinely scored 0.
            "reward_weights": r.get("weights") or {}, "contributions": r.get("contributions") or {}}


def mcq_block(episode, comprehension: dict) -> dict:
    """The instrument, the patient's answers and the grading detail, in the order the questions were asked."""
    comp = comprehension or {}
    return {"questions": list(getattr(episode, "mcq_questions", []) or []),
            "options": [list(o or []) for o in (getattr(episode, "mcq_options", []) or [])],
            "gold": list(getattr(episode, "gold_answers", []) or []),
            "categories": list(getattr(episode, "mcq_categories", []) or []),
            "responses": comp.get("responses") or [d.get("picked") for d in (comp.get("detail") or [])],
            "detail": comp.get("detail") or [],
            "accuracy": comp.get("accuracy"), "source": comp.get("source"),
            "is_proxy": bool(getattr(episode, "mcq_is_proxy", False))}


def history_record(row: dict, member: dict, episode=None, updated_weights: bool = None) -> dict:
    """One trajectory, self-contained: id, dialogue, MCQ, itemised rewards, and whether it moved the weights."""
    r = member.get("reward") or {}
    seq = row.get("sequential_id")
    if seq is None and episode is not None:
        seq = getattr(episode, "sequential_id", None)
    grp = member.get("group")
    updated = (not bool(row.get("skipped"))) if updated_weights is None else bool(updated_weights)
    return {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "epoch": row.get("epoch"),
            "step": row.get("step"), "sequential_id": seq,
            "doc_id": member.get("summary_id") or row.get("summary_id"),
            "source_file": getattr(episode, "source_file", "") if episode is not None else "",
            "trajectory_id": "ep%s-doc%s-g%s" % (row.get("epoch", 0), seq, grp),
            "group": grp, "turns_taken": member.get("turns_taken"),
            "dialogue": [{"turn": t.get("turn"), "educator": t.get("educator"), "patient": t.get("patient")}
                         for t in (member.get("turns") or [])],
            "patient_transcript": member.get("dialogue") or [],
            "mcq": mcq_block(episode, member.get("comprehension")) if episode is not None else
                   {"accuracy": (member.get("comprehension") or {}).get("accuracy")},
            "rewards": itemise(r),
            "advantage": member.get("advantage"), "group_used": bool(member.get("keep")),
            "weights_updated": updated, "updated_weights_flag": updated}


def _flat_row(row: dict, updated: bool) -> dict:
    return {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "step": row.get("step"),
            "epoch": row.get("epoch"), "sequential_id": row.get("sequential_id"),
            "doc_id": row.get("summary_id"),
            "R_total": row.get("mean_reward"), "R_outcome": row.get("outcome"),
            "R_readability": row.get("readability"), "R_length": row.get("length"),
            "R_safety": row.get("safety"), "R_hallucination": row.get("hallucination"),
            "R_process": row.get("process"),
            "coverage": row.get("coverage"), "jargon": row.get("jargon"),
            "FKGL": row.get("fkgl"), "fkgl_engine": row.get("fkgl_engine"),
            "words_per_turn": row.get("words_per_turn"), "turns": row.get("turns"),
            "breaches": row.get("breaches"), "hallu_concepts": row.get("hallu_concepts"),
            "safety_unmeasured": int(bool(row.get("safety_unmeasured"))),
            "hallu_unmeasured": int(bool(row.get("hallucination_unmeasured"))),
            "advantage": row.get("advantage"),
            "kl": row.get("kl"), "clip_frac": row.get("clip_frac"), "loss": row.get("loss"),
            "lr": row.get("lr"), "skipped": int(bool(row.get("skipped"))),
            "weights_updated": int(updated), "proxy": int(bool(row.get("proxy"))),
            "seconds": row.get("seconds")}


def log_step(cfg, row: dict, members: list = None, episode=None, updated_weights: bool = None) -> dict:
    """Append one metrics row, plus one history record per trajectory. Returns the flat CSV row written.

    The history write is guarded: a logging failure must not kill a training step that already spent its GPU
    time, so an unwritable record degrades to a printed warning and the CSV row still lands.
    """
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
            print("[log] could not append %s (%s); the CSV row was still written." % (jsonl_path, exc))
    return flat


def format_step_block(row: dict) -> str:
    """The compact per-step block the notebook prints: identifiers, rewards itemised, then the optimiser."""
    br = row.get("breaches") or 0
    contrib = row.get("contributions") or {}
    weights = row.get("weights") or {}

    # The printed sum is the one that reached the gradient, so R_total always equals the line beneath it even in
    # an ablation run; the raw magnitudes stay visible on the "switched off" line rather than being overwritten.
    def term(name):
        return _n(contrib.get(name, row.get(name)))

    lines = ["--- step %s | epoch %s | doc %s (seq %s) | %s turns, %.1fs "
             "-----------------------------------------------------"
             % (row.get("step"), row.get("epoch", 0), row.get("summary_id"), row.get("sequential_id"),
                round(row.get("turns") or 0, 1), row.get("seconds") or 0.0),
             "  R_total %.4f = outcome %.4f + readability %.4f + length %.4f + safety %.4f + hallucination %.4f"
             " + process %.4f"
             % (_n(row.get("mean_reward")), term("outcome"), term("readability"), term("length"),
                term("safety"), term("hallucination"), term("process")),
             "  FKGL %.2f (%s) | %.0f words/turn | jargon %.3f | coverage %.3f | safety breaches %d"
             " | invented drugs %d"
             % (_n(row.get("fkgl")), row.get("fkgl_engine") or "?", _n(row.get("words_per_turn")),
                _n(row.get("jargon")), _n(row.get("coverage")), br, _n(row.get("hallu_concepts")))]
    # A zero from a guard that had nothing to check reads as a pass in the curve, so the block says which guard
    # was inert on this episode rather than leaving the reader to know that 981 of 1000 notes carry no
    # contraindicated CUI.
    inert = [name for flag, name in ((row.get("safety_unmeasured"), "safety"),
                                     (row.get("hallucination_unmeasured"), "hallucination")) if flag]
    if inert:
        lines.append("  unmeasurable this episode: %s (0.0 = no data to check, not a clean pass)"
                     % " and ".join(inert))
    # A term zeroed into the total is still scored, and the block has to distinguish the two: a flat safety curve
    # because the guard is off is indistinguishable from a flat one because the policy never trips it.
    off = sorted(k for k, v in weights.items() if not v) if weights else []
    if off:
        lines.append("  switched off for this run (scored above, not applied): %s"
                     % ", ".join("%s raw %.4f" % (k, _n(row.get("read_band" if k == "readability" else k)))
                                 for k in off))
    lines += ["  optimiser: %s | loss %s | KL %s | clip %s | adv %s | lr %s"
             % ("skipped (zero-variance group)" if row.get("skipped") else "updated",
                "-" if row.get("skipped") else _s(row.get("loss")), _s(row.get("kl")),
                _s(row.get("clip_frac")), _s(row.get("advantage")), _lr(row.get("lr")))]
    if row.get("checkpoint"):
        lines.append("  checkpoint written: %s" % row["checkpoint"])
    if row.get("oom"):
        lines.append("  CUDA OOM recovery: %s" % row["oom"])
    return "\n".join(lines)


def _lr(v) -> str:
    """5e-6 printed as 0.000005 reads as zero; learning rates get scientific notation."""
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
    """The trajectory history, read back for the notebook's inspection cell."""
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
            except json.JSONDecodeError:                          # a torn final line from a killed session
                continue
            if limit and len(out) >= limit:
                break
    return out
