"""Frozen P5 CLEAN cohort and patient-source grouped split for the MedGemma experiment."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .config import PKG_ROOT
from .data import _episode_from_doc, doc_id_from_filename, read_mcq_file, read_summary

SPLIT_FILE = PKG_ROOT / "RL_data/pruning_results/p5_clean_split.json"
P5_OUTPUTS = PKG_ROOT.parents[1] / "code/pruning-zcode/p5-zcode/outputs"
SPLIT_SEED = 1234
MCQ_SCHEMA = "p5-direct-v6"


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_split(summaries_dir: Path, pruning_dir: Path = P5_OUTPUTS) -> dict:
    tiers = json.loads((pruning_dir / "document_tiers.json").read_text(encoding="utf-8"))
    counts = {key: len(tiers[key]) for key in ("CLEAN", "REVIEW", "PRUNE")}
    paths = {doc_id_from_filename(p.name): p for p in summaries_dir.glob("*_transformed_step1.txt")}
    ids = set().union(*(set(tiers[key]) for key in counts))
    if len(ids) != sum(counts.values()) or set(paths) != ids:
        raise ValueError("P5 tiers must be disjoint and cover the summary directory exactly")
    groups = sorted({did.split("_")[0] for did in tiers["CLEAN"]},
                    key=lambda group: fingerprint(f"{SPLIT_SEED}:{group}"))
    n_heldout = round(len(groups) * 0.1)
    val = set(groups[:n_heldout])
    test = set(groups[n_heldout:2 * n_heldout])
    rows = {}
    seen_texts = {}
    for did in sorted(tiers["CLEAN"]):
        group = did.split("_")[0]
        split = "val" if group in val else "test" if group in test else "train"
        digest = fingerprint(read_summary(paths[did]))
        if digest in seen_texts and seen_texts[digest] != split:
            raise ValueError(f"Exact duplicate summary crosses splits: {did}")
        seen_texts[digest] = split
        rows[did] = {"split": split, "summary_sha256": digest}
    return {"source": "P5 document_tiers.json / CLEAN only", "split_seed": SPLIT_SEED,
            "tier_counts": counts, "split_counts": dict(Counter(r["split"] for r in rows.values())),
            "documents": rows}


def read_split(path: Path = SPLIT_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["documents"]


def load_curated_episodes(cfg, mcq_dir: Path, split: str, limit: int = 0):
    """Load complete, source-matched MCQs for one partition. Each partition uses its own notes and quizzes."""
    from .mcqgen import read_summary_files, validate_quiz

    cohort = read_split()
    files = read_summary_files(cfg.summaries_dir, limit=limit, cohort=cohort, split=split)
    if not files:
        raise ValueError(f"No notes for split {split}")
    episodes = []
    run_signature = None
    for seq, (did, path) in enumerate(files):
        source = read_summary(path)
        digest = fingerprint(source)
        mcq_path = Path(mcq_dir) / f"{did}.json"
        if not mcq_path.is_file():
            raise FileNotFoundError(f"Missing MCQ file: {mcq_path}")
        payload = json.loads(mcq_path.read_text(encoding="utf-8"))
        schema = payload.get("schema")
        signature = payload.get("run_signature")
        if (schema not in (MCQ_SCHEMA, "p5-direct-v5", "p5-paired-single-v4") or payload.get("document_id") != did
                or payload.get("split") != split or payload.get("ok") is not True
                or not signature or digest != payload.get("summary_sha256")
                or digest != cohort[did]["summary_sha256"] or payload.get("attempts") != 1):
            raise ValueError(f"Invalid or stale MCQs: {mcq_path}")
        if schema == MCQ_SCHEMA:
            if run_signature is not None and signature != run_signature:
                raise ValueError(f"Mixed generation settings: {mcq_path}")
            run_signature = signature
        variant = "train_q" if split == "train" else "eval_q"
        mcq = read_mcq_file(mcq_path, doc=payload, variant=variant)
        questions = [{"question": q, "options": options, "category": cat,
                      "answer": "ABCD"[gold] if type(gold) is int and 0 <= gold < 4 else None}
                     for q, options, cat, gold in zip(mcq["questions"], mcq["options"],
                                                      mcq["categories"], mcq["gold"])]
        status = validate_quiz({"questions": questions})
        if not status["ok"] or status["rejected"]:
            raise ValueError(f"Invalid quiz structure: {mcq_path}")
        episode = _episode_from_doc(cfg, did, source, mcq, seq)
        episode.source_file = path.name
        episode.mcq_schema = schema
        episode.mcq_signature = signature
        episodes.append(episode)
    return episodes


if __name__ == "__main__":
    result = build_split(PKG_ROOT / "RL_data/MultisynDS_clean_en")
    SPLIT_FILE.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["tier_counts"], result["split_counts"])
