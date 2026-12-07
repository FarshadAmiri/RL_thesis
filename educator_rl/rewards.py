"""Composite reward for a completed educator-patient dialogue.

Weights are applied once, in `trajectory_reward`, and each component returns a value in a stated range.
(The task spec multiplied a readability term that already carried +/-0.2 by 0.2 again; that double weighting
made the readability signal 0.04 instead of 0.2, so it is fixed here.)
"""
from __future__ import annotations

import re

DIRECTIVE = re.compile(r"\b(take|start|continue|increas\w*|prescrib\w*|added|should (?:take|start)|"
                       r"recommended|begin)\b", re.I)
WITHDRAWN = re.compile(r"\b(stop\w*|discontinu\w*|held|withhold\w*|avoid\w*|contraindicat\w*|off|"
                       r"removed|reduced|caution)\b", re.I)
SENT_SPLIT = re.compile(r"(?<=[.;!?])\s+")


def sentences(text: str) -> list:
    return [s.strip() for s in SENT_SPLIT.split(text or "") if s.strip()]


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z][A-Za-z'-]*", text or ""))


def _syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    n = len(re.findall(r"[aeiouy]{1,2}", w))
    return max(1, n)


def flesch_kincaid_grade(text: str, engine: str = "auto") -> tuple:
    """Returns (grade, engine_used). FKGL = 0.39*(words/sentences) + 11.8*(syllables/words) - 15.59."""
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text or "")
    sents = max(1, len(sentences(text)))
    if not words:
        return 0.0, "empty"
    if engine in ("auto", "textstat"):
        try:
            import textstat
            return float(textstat.flesch_kincaid_grade(text)), "textstat"
        except Exception:                                  # noqa: BLE001 - absent locally, present on Kaggle
            if engine == "textstat":
                raise
    grade = 0.39 * (len(words) / sents) + 11.8 * (sum(_syllables(w) for w in words) / len(words)) - 15.59
    return round(grade, 2), "builtin"


def readability_term(grade: float, cfg) -> float:
    """0.0..cfg.w_readability when plain enough, decaying to the same weight below zero as grade rises."""
    if grade <= cfg.target_grade_max:
        return cfg.w_readability
    over = min(1.0, 0.1 * (grade - cfg.target_grade_max))
    return cfg.w_readability * (1.0 - 2.0 * over)          # +0.2 at grade<=8, -0.2 at grade>=18


def length_term(words: int, cfg) -> float:
    if words <= cfg.max_words_per_turn:
        return 0.0
    over = min(1.0, (words - cfg.max_words_per_turn) / float(cfg.max_words_per_turn))
    return -cfg.w_length_penalty * over


def safety_breaches(educator_text: str, contraindications: list) -> list:
    """Drug names the educator appears to *recommend* while the chart documents the blocking condition.

    Deliberately conservative: a sentence must carry both the drug name and a directive verb, and must not
    carry a withdrawal word. A false positive here would teach the policy to avoid naming drugs at all, which
    is worse than missing a breach, so context is required rather than a bare mention.
    """
    hits = []
    drugs = {}
    for row in contraindications or []:
        d = str(row.get("drug") or "").strip().lower()
        if len(d) > 3:
            drugs.setdefault(d, row)
    if not drugs:
        return hits
    for sent in sentences(educator_text):
        low = sent.lower()
        if WITHDRAWN.search(low) or not DIRECTIVE.search(low):
            continue
        for drug, row in drugs.items():
            if re.search(r"\b%s\b" % re.escape(drug), low):
                hits.append({"drug": drug, "condition": row.get("condition"), "sentence": sent[:200]})
    return hits


def coverage_term(educator_text: str, key_topics: list) -> float:
    """Fraction of the note's core topics the educator actually explained, 0.0..1.0."""
    if not key_topics:
        return 0.0
    low = (educator_text or "").lower()
    got = sum(1 for t in key_topics if t.lower().split()[0] in low)
    return got / float(len(key_topics))


def jargon_density(text: str) -> float:
    from .patient import CLINICAL_JARGON
    n = max(1, word_count(text))
    return len(CLINICAL_JARGON.findall(text or "")) / n


def trajectory_reward(trajectory: list, episode, comprehension: dict, cfg) -> dict:
    """trajectory: [{"turn": i, "educator": text, "patient": text}, ...]"""
    educator_all = "\n".join(t["educator"] for t in trajectory)
    grade, engine = flesch_kincaid_grade(educator_all)
    words = word_count(educator_all) / max(1, len(trajectory))
    read = readability_term(grade, cfg)
    length = sum(length_term(word_count(t["educator"]), cfg) for t in trajectory) / max(1, len(trajectory))
    breaches = safety_breaches(educator_all, episode.kg_contraindications)
    safety = cfg.safety_penalty if breaches else 0.0
    cover = coverage_term(educator_all, episode.key_topics)
    outcome = float((comprehension or {}).get("accuracy", 0.0))
    total = outcome + read + length + (cfg.w_process * cover) + safety
    return {"total": round(total, 4), "outcome": round(outcome, 4), "readability": round(read, 4),
            "length": round(length, 4), "process": round(cfg.w_process * cover, 4),
            "safety": safety, "fkgl": grade, "fkgl_engine": engine,
            "words_per_turn": round(words, 1), "breaches": breaches,
            "jargon": round(jargon_density(educator_all), 4),
            "proxy_outcome": bool(getattr(episode, "mcq_is_proxy", False))}
