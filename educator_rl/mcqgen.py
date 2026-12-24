"""Offline MCQ generation helpers (spec Section 4).

The prompt lives in the notebook cell (`mcq_extraction.ipynb`) because the user edits it there; this module
holds the code-only pieces that are tested:
  - validation of a generated document per Section 4.5 (evidence quote, category, distractors, numbers,
    option length ratio, category coverage) -> stats and rejection reasons,
  - optional Section 4.6 empty-memory leak filter (patient LLM, no option E, 3 option orders).

Generated MCQ JSON mirrors the spec output but uses the existing RL training schema when loaded by
`educator_rl.data.read_mcq_file`:
  {"document_id": "...", "items": [{"fact_id", "category", "fact", "evidence", "train_q", "eval_q"}]}
The notebook also writes a flat compatibility view (`comprehension_mcqs`) so generated files can be dropped
straight into `RL_data/MCQ_jsons/<doc_id>.json` later if desired.
"""
from __future__ import annotations

import re
from pathlib import Path

from .llm import extract_json
from .sentences import word_count

CATEGORIES = ("warning", "medicine", "cause", "followup", "home")
MAX_EVIDENCE_WORDS = 25
MAX_OPTION_LENGTH_RATIO = 3.0
_WS_RE = re.compile(r"\s+")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def normalize_match(text) -> str:
    """Lowercase + collapse whitespace (spec 4.5 wording: normalisation = lowercase, spaces)."""
    return _WS_RE.sub(" ", str(text or "").strip().lower())


def _content_key(text: str) -> str:
    return " ".join(re.findall(r"\w+", normalize_match(text)))


def _numbers(text) -> set:
    out = set()
    for raw in _NUM_RE.findall(str(text or "")):
        try:
            out.add(("%g" % float(raw)))
        except ValueError:
            out.add(raw)
    return out


def _q_valid(q, name: str, errors: list) -> dict:
    if not isinstance(q, dict):
        errors.append("%s: not an object" % name)
        return {"question": "", "correct": "", "distractors": []}
    question = q.get("question")
    correct = q.get("correct")
    question = question.strip() if isinstance(question, str) else ""
    correct = correct.strip() if isinstance(correct, str) else ""
    raw_d = q.get("distractors")
    distractors = [x.strip() if isinstance(x, str) else "" for x in raw_d] if isinstance(raw_d, list) else []
    if not question:
        errors.append("%s: empty question" % name)
    if not correct:
        errors.append("%s: empty correct" % name)
    if len(distractors) != 3:
        errors.append("%s: %d distractors (need 3)" % (name, len(distractors)))
    if any(not d for d in distractors):
        errors.append("%s: empty distractor" % name)
    norm_c = _content_key(correct)
    norm_d = [_content_key(d) for d in distractors]
    if any(re.fullmatch(r"(?:all|none) of (?:the )?above|both|(?:the nurse )?did not tell me", opt)
           for opt in [norm_c, *norm_d]):
        errors.append("%s: meta option" % name)
    if norm_c and norm_c in _content_key(question):
        if len(norm_c.split()) >= 2 and f" {norm_c} " in f" {_content_key(question)} ":
            errors.append("%s: correct answer appears in the stem" % name)
    if len(set(norm_d)) != len(norm_d):
        errors.append("%s: duplicate distractors" % name)
    if norm_c and any(d == norm_c for d in norm_d):
        errors.append("%s: distractor equals correct" % name)
    nums_c = _numbers(correct)
    if nums_c:
        for i, d in enumerate(distractors):
            overlap = nums_c & _numbers(d)
            if overlap:
                errors.append("%s: distractor %d repeats correct number(s) %s"
                              % (name, i + 1, sorted(overlap)))
    lengths = [len(x) for x in [correct] + distractors if x]
    if lengths and min(lengths) > 0 and max(lengths) / float(min(lengths)) > MAX_OPTION_LENGTH_RATIO:
        errors.append("%s: option length ratio %.2f > %.1f"
                      % (name, max(lengths) / float(min(lengths)), MAX_OPTION_LENGTH_RATIO))
    return {"question": question, "correct": correct, "distractors": distractors}


def validate_item(item, summary: str) -> tuple:
    """Validate one generated fact. Returns (normalised_item, errors)."""
    errors = []
    if not isinstance(item, dict):
        return None, ["item is not an object"]
    cat = str(item.get("category") or "").strip().lower()
    if cat not in CATEGORIES:
        errors.append("bad category %r" % cat)
    fact = str(item.get("fact") or "").strip()
    evidence = str(item.get("evidence") or "").strip()
    if not fact:
        errors.append("empty fact")
    if not evidence:
        errors.append("empty evidence")
    else:
        if word_count(evidence) > MAX_EVIDENCE_WORDS:
            errors.append("evidence longer than %d words" % MAX_EVIDENCE_WORDS)
        if normalize_match(evidence) not in normalize_match(summary):
            errors.append("evidence is not an exact quote from the summary")
    train_q = _q_valid(item.get("train_q"), "train_q", errors)
    eval_q = _q_valid(item.get("eval_q"), "eval_q", errors)
    if _content_key(train_q["question"]) == _content_key(eval_q["question"]):
        errors.append("train and eval stems must differ")
    if set(map(_content_key, train_q["distractors"])) & set(map(_content_key, eval_q["distractors"])):
        errors.append("train and eval distractors overlap")
    if errors:
        return None, errors
    return {
        "fact_id": str(item.get("fact_id") or "").strip(),
        "category": cat,
        "fact": fact,
        **({"source_line": item["source_line"]} if "source_line" in item else {}),
        "evidence": evidence,
        "train_q": train_q,
        "eval_q": eval_q,
    }, []


def validate_document(raw, summary: str, min_facts: int = 3, max_facts: int = 8) -> dict:
    """Apply Section 4.5 validation to one model response.

    Require enough facts, two topics and at least one care or treatment topic.
    """
    data = raw
    if isinstance(raw, str):
        data = extract_json(raw)
    if isinstance(data, dict):
        raw_items = data.get("items") or []
    elif isinstance(data, list):
        raw_items = data
    else:
        raw_items = []
    if not isinstance(raw_items, list):
        raw_items = []
    accepted, rejected = [], []
    seen_ids, seen_facts, seen_questions = set(), set(), set()
    for idx, item in enumerate(raw_items):
        clean, errors = validate_item(item, summary)
        if clean:
            clean["fact_id"] = clean["fact_id"] or "f%d" % (idx + 1)
            fact_key = _content_key(clean["fact"])
            stems = {_content_key(clean[k]["question"]) for k in ("train_q", "eval_q")}
            if clean["fact_id"] in seen_ids or fact_key in seen_facts or stems & seen_questions:
                errors.append("duplicate fact ID, fact or question")
        if errors:
            rejected.append({"index": idx,
                             "fact_id": str((item or {}).get("fact_id") if isinstance(item, dict) else ""),
                             "errors": errors})
        else:
            seen_ids.add(clean["fact_id"])
            seen_facts.add(fact_key)
            seen_questions.update(stems)
            accepted.append(clean)
    cats = {it["category"] for it in accepted}
    total = len(raw_items)
    reasons = {}
    for rej in rejected:
        for err in rej["errors"]:
            key = re.sub(r"\d+", "N", err.split(":")[0]) if ":" in err else re.sub(r"\d+", "N", err)
            reasons[key] = reasons.get(key, 0) + 1
    stats = {
        "raw_items": total,
        "accepted": len(accepted),
        "rejected": len(rejected),
        "rejection_rate": round(len(rejected) / total, 4) if total else 1.0,
        "categories": {c: sum(1 for it in accepted if it["category"] == c) for c in CATEGORIES},
        "has_warning": "warning" in cats,
        "has_medicine": "medicine" in cats,
        "count_in_range": min_facts <= len(accepted) <= max_facts,
        "rejection_reasons": reasons,
    }
    stats["has_two_topics"] = len(cats) >= 2
    stats["has_care_topic"] = bool(cats & {"warning", "medicine", "followup", "home"})
    ok = stats["count_in_range"] and stats["has_two_topics"] and stats["has_care_topic"]
    return {"ok": ok, "items": accepted, "rejected": rejected, "stats": stats}


def render_question_prompt(prompt_template: str, summary: str) -> str:
    """Fill the notebook-held Section 4.4 prompt verbatim (literal `{summary}` placeholder)."""
    tpl = str(prompt_template)
    if "{summary}" not in tpl:
        raise ValueError("MCQ prompt template must contain the literal {summary} placeholder")
    return tpl.replace("{summary}", str(summary or "").strip())


def generate_raw(client, prompt_template: str, summary: str, temperature: float = 0.0,
                 max_tokens: int = 4096, seed: int = 0):
    """One generation call; returns parsed JSON (or None) plus the raw cleaned text."""
    prompt = render_question_prompt(prompt_template, summary)
    raw = client.complete([{"role": "user", "content": prompt}], temperature=temperature,
                          max_tokens=max_tokens, json_mode=True, seed=seed, who="mcq-generator")
    return extract_json(raw), raw


def validate_quiz(data):
    """Check only the fields needed to score a direct MCQ, retaining valid questions."""
    questions = data.get("questions") if isinstance(data, dict) else None
    if not isinstance(questions, list):
        questions = []
    accepted, rejected, seen = [], [], set()
    for i, item in enumerate(questions):
        if not isinstance(item, dict):
            rejected.append({"index": i, "reason": "invalid question"})
            continue
        stem = item.get("question")
        category = item.get("category")
        options = item.get("options")
        answer = item.get("answer")
        if not isinstance(stem, str) or not _content_key(stem) or _content_key(stem) in seen:
            reason = "empty or duplicate question"
        elif category not in CATEGORIES:
            reason = "unknown category"
        elif (not isinstance(options, list) or len(options) != 4
              or any(not isinstance(x, str) or not _content_key(x) for x in options)
              or len(set(map(_content_key, options))) != 4):
            reason = "expected four distinct options"
        elif not isinstance(answer, str) or answer.strip().upper() not in ("A", "B", "C", "D"):
            reason = "invalid answer letter"
        else:
            seen.add(_content_key(stem))
            accepted.append({"question": stem.strip(), "category": category,
                             "options": [x.strip() for x in options],
                             "correct_index": "ABCD".index(answer.strip().upper())})
            continue
        rejected.append({"index": i, "reason": reason})
    stats = {"raw_items": len(questions), "accepted": len(accepted), "rejected": len(rejected),
             "categories": {c: sum(q["category"] == c for q in accepted) for c in CATEGORIES},
             "short_quiz": len(accepted) < 3}
    return {"ok": bool(accepted), "items": accepted, "rejected": rejected, "stats": stats}


# --- Section 4.6 optional empty-memory leak filter ------------------------------------------------
def empty_memory_prompt(question: str, options: list) -> str:
    lines = ["You are an ordinary patient taking a short quiz about your hospital discharge.",
             "You have not read your discharge papers and you do not remember being told anything.",
             "Answer using only what you know from general life, not medical training. "
             "If you are not sure, reply 'not sure'.",
             "", "Question: %s" % question]
    for i, opt in enumerate(options):
        lines.append("  %s) %s" % (chr(65 + i), opt))
    lines.append("")
    lines.append("Reply with ONLY the option letter A, B, C, D, or the words 'not sure'.")
    return "\n".join(lines)


def parse_choice_letter(raw: str, n_options: int):
    """Parse a letter reply; 'not sure'/invalid -> None."""
    m = re.fullmatch(r"([A-E])[.)]?", str(raw or "").strip().upper())
    if not m:
        return None
    idx = ord(m.group(1)) - 65
    return idx if 0 <= idx < int(n_options) else None


def empty_memory_asker(client, max_tokens: int = 16):
    """Build ask(question, options)->index|None backed by an LLM client with thinking off."""
    def ask(question: str, options: list):
        prompt = empty_memory_prompt(question, options)
        raw = client.complete([{"role": "user", "content": prompt}], temperature=0.0,
                              max_tokens=max_tokens, json_mode=False, seed=0, who="leak-filter")
        return parse_choice_letter(raw, len(options))
    return ask


def _three_orders(n: int):
    base = list(range(n))
    if n <= 1:
        return [base]
    orders = []
    for offset in (0, 1, 2):
        if offset >= n:
            continue
        orders.append(base[offset:] + base[:offset])
    if len(orders) < 3:
        orders.append(list(reversed(base)))
    seen, out = set(), []
    for o in orders:
        t = tuple(o)
        if t not in seen:
            seen.add(t)
            out.append(o)
    return out


def leaks_without_memory(question: str, correct: str, distractors: list, ask_fn, n_orders: int = 3) -> int:
    """How many of n_orders option orders the empty-memory patient answers correctly (Sections 4.6)."""
    base = [correct] + list(distractors)
    correct_idx = 0
    hits = 0
    orders = _three_orders(len(base))[:max(1, int(n_orders))]
    for order in orders:
        opts = [base[i] for i in order]
        ans = ask_fn(question, opts)
        if ans is not None and ans == order.index(correct_idx):
            hits += 1
    return hits


def apply_leak_filter(items: list, ask_fn, n_orders: int = 3, threshold: int = 2) -> dict:
    """Drop facts whose train_q or eval_q a memoryless patient solves >= threshold/n_orders times."""
    kept, flagged, checked = [], [], 0
    for item in items:
        flags = {}
        for key in ("train_q", "eval_q"):
            q = item.get(key) or {}
            checked += 1
            hits = leaks_without_memory(q.get("question", ""), q.get("correct", ""),
                                        q.get("distractors") or [], ask_fn, n_orders=n_orders)
            flags[key] = {"hits": hits, "bad": hits >= int(threshold)}
        if flags["train_q"]["bad"] or flags["eval_q"]["bad"]:
            flagged.append({"fact_id": item.get("fact_id"), "flags": flags})
        else:
            kept.append(item)
    total_q = checked
    bad_q = sum((1 if f["flags"]["train_q"]["bad"] else 0) + (1 if f["flags"]["eval_q"]["bad"] else 0)
                for f in flagged)
    dropped = len(items) - len(kept)
    return {
        "items": kept,
        "flagged": flagged,
        "stats": {
            "questions_checked": total_q,
            "questions_flagged": bad_q,
            "question_drop_rate": round(bad_q / total_q, 4) if total_q else 0.0,
            "facts_dropped": dropped,
            "fact_drop_rate": round(dropped / len(items), 4) if items else 0.0,
        },
    }


def flat_mcq_compat(items: list, variant: str = "train_q") -> dict:
    """Flatten one variant into the existing episode data format."""
    mapping = {"medicine": "medication_adherence", "cause": "disease_understanding",
               "followup": "follow_up", "warning": "red_flags", "home": "lifestyle"}
    mcqs = []
    for it in items:
        q = it[variant]
        opts = [q["correct"]] + list(q["distractors"])
        mcqs.append({"question": q["question"], "options": opts, "correct_index": 0,
                     "category": mapping.get(it["category"], it["category"])})
    return {"comprehension_mcqs": mcqs,
            "educational_checkpoints": [it["fact"] for it in items]}


def read_summary_files(summaries_dir, start: int = 0, limit: int = 0, *,
                       cohort=None, split: str = "all") -> list:
    """Return [(doc_id, Path)] sorted by doc_id from a directory of *_transformed_step1.txt/.txt files."""
    from .data import doc_id_from_filename
    root = Path(summaries_dir)
    files = []
    if not root.is_dir():
        raise FileNotFoundError("summaries directory not found: %s" % root)
    for p in sorted(root.glob("*.txt")):
        did = doc_id_from_filename(p.name) or p.stem
        if cohort is not None and (did not in cohort or split != "all" and cohort[did]["split"] != split):
            continue
        files.append((did, p))
    if cohort is not None:
        expected = {did for did, row in cohort.items() if split == "all" or row["split"] == split}
        actual = {did for did, _ in files}
        if actual != expected or len(files) != len(actual):
            raise ValueError(f"Missing or duplicate summary IDs for {split}: {sorted(expected - actual)[:8]}")
        from .cohort import SPLIT_SEED, fingerprint
        files.sort(key=lambda row: fingerprint(f"pilot:{SPLIT_SEED}:{row[0]}"))
    files = files[int(start):]
    if int(limit) > 0:
        files = files[:int(limit)]
    return files
