"""Step logging: one CSV row per episode for the curves, one JSONL record for the transcripts.

The V2 spec rewrote a single `verbose_dialogues.json` on every step (read whole file, append, write whole
file). A Kaggle session that dies mid-write loses the entire transcript history, and the cost grows with the
run, so this writes append-only JSONL instead and keeps the CSV append that part of the spec got right.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from .config import assert_writable

FIELDS = ["timestamp", "step", "doc_id", "R_total", "R_outcome", "R_readability", "R_length", "R_safety",
          "coverage", "FKGL", "fkgl_engine", "words_per_turn", "turns", "breaches", "advantage", "kl",
          "clip_frac", "loss", "skipped", "proxy", "seconds"]


def log_paths(cfg) -> tuple:
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    return (Path(assert_writable(cfg.log_dir / "rl_metrics_log.csv")),
            Path(assert_writable(cfg.log_dir / "verbose_dialogues.jsonl")))


def log_step(cfg, row: dict, dialogues: list = None) -> dict:
    """Append one metrics row, plus the group's transcripts when given. Returns the flat row written."""
    csv_path, jsonl_path = log_paths(cfg)
    flat = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "step": row.get("step"), "doc_id": row.get("summary_id"),
            "R_total": row.get("mean_reward"), "R_outcome": row.get("outcome"),
            "R_readability": row.get("readability"), "R_length": row.get("length"),
            "R_safety": row.get("safety"), "coverage": row.get("coverage"),
            "FKGL": row.get("fkgl"), "fkgl_engine": row.get("fkgl_engine"),
            "words_per_turn": row.get("words_per_turn"), "turns": row.get("turns"),
            "breaches": row.get("breaches"), "advantage": row.get("advantage"),
            "kl": row.get("kl"), "clip_frac": row.get("clip_frac"), "loss": row.get("loss"),
            "skipped": int(bool(row.get("skipped"))), "proxy": int(bool(row.get("proxy"))),
            "seconds": row.get("seconds")}
    fresh = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        if fresh:
            w.writeheader()
        w.writerow(flat)
    if dialogues:
        with jsonl_path.open("a", encoding="utf-8") as fh:
            for d in dialogues:
                fh.write(json.dumps({"step": row.get("step"), "doc_id": row.get("summary_id"),
                                     "group": d.get("group"), "metrics": flat,
                                     "reward": d.get("reward"), "turns": d.get("turns")},
                                    ensure_ascii=False) + "\n")
    return flat


def read_rows(cfg) -> list:
    csv_path, _ = log_paths(cfg)
    if not csv_path.is_file():
        return []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))
