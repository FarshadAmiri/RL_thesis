"""Composite reward for a completed educator-patient dialogue, in the shape the V2 spec sets.

    R_total = R_outcome + 0.2 * R_readability_band - length_excess + R_safety

`R_outcome` is MCQ accuracy 0..1 (real questions when rl-data is present, a flagged proxy otherwise), the
readability band is 0..1 and weighted once, the length term charges only the words above the cap, and a safety
breach costs -1.0. Each component is returned separately so the charts show which one is climbing.

One consequence of the spec's band worth stating: `max(0.0, 1 - |grade - 7| * 0.1)` floors at zero, so unreadably
jargon prose is *under-rewarded* rather than punished here. The punishment comes from the environment instead -
the patient stops advancing and asks for plainer words, so the educator loses outcome reward. Keep that in mind
before raising the readability weight to compensate.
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


def readability_band(grade: float, cfg) -> float:
    """0..1. Full credit inside [target_grade_lo, target_grade_hi], decaying by slope per grade away from centre."""
    if cfg.target_grade_lo <= grade <= cfg.target_grade_hi:
        return 1.0
    centre = 0.5 * (cfg.target_grade_lo + cfg.target_grade_hi)
    return max(0.0, 1.0 - abs(grade - centre) * cfg.grade_band_slope)


def length_term(words: int, cfg) -> float:
    """0 while a turn stays under the cap, then -0.005 per extra word, bounded at -1.0 * a turn's worth."""
    if words <= cfg.max_words_per_turn:
        return 0.0
    return max(-1.0, -cfg.length_pen_per_word * (words - cfg.max_words_per_turn))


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


def coverage_terms(educator_text: str, episode) -> float:
    """Fraction of the note's teaching checkpoints the educator actually raised, 0.0..1.0. Diagnostic only."""
    chk = list(getattr(episode, "checkpoints", []) or []) or list(getattr(episode, "key_topics", []) or [])
    if not chk:
        return 0.0
    low = re.sub(r"[^a-z ]", " ", (educator_text or "").lower())
    got = 0
    for row in chk:
        key = str(row if not isinstance(row, dict) else row.get("topic", "")).lower()
        probe = [w for w in re.findall(r"[a-z]{5,}", key)][:3]
        got += 1 if probe and all(p in low for p in probe[:2]) else 0
    return got / float(len(chk))


def jargon_density(text: str, jargon_map: dict = None) -> float:
    """Share of words that are clinical jargon, counting the generic vocabulary and the document's own map."""
    from .patient import jargon_hits
    return jargon_hits(text, (jargon_map or {}).keys()) / max(1, word_count(text))


def mcq_accuracy(responses: list, gold: list) -> float:
    """Fraction of answered questions whose option index matches gold. Ungraded questions count as wrong."""
    graded = [g for g in gold if g is not None]
    if not graded:
        return 0.0
    ok = sum(1 for r, g in zip(responses, gold) if g is not None and r is not None and int(r) == int(g))
    return ok / float(len(graded))


def trajectory_reward(trajectory: list, episode, comprehension: dict, cfg) -> dict:
    """trajectory: [{"turn": i, "educator": text, "patient": text}, ...]"""
    educator_all = "\n".join(t["educator"] for t in trajectory)
    grade, engine = flesch_kincaid_grade(educator_all)
    band = readability_band(grade, cfg)
    words_per_turn = word_count(educator_all) / max(1, len(trajectory))
    length = sum(length_term(word_count(t["educator"]), cfg) for t in trajectory) / max(1, len(trajectory))
    breaches = safety_breaches(educator_all, episode.kg_contraindications)
    safety = cfg.safety_penalty if breaches else 0.0
    outcome = float((comprehension or {}).get("accuracy", 0.0))
    read = cfg.w_readability * band
    total = outcome + read + length + safety
    return {"total": round(total, 4), "outcome": round(outcome, 4), "readability": round(read, 4),
            "read_band": round(band, 4), "length": round(length, 4), "safety": safety,
            "coverage": round(coverage_terms(educator_all, episode), 4),
            "fkgl": grade, "fkgl_engine": engine,
            "words_per_turn": round(words_per_turn, 1), "breaches": breaches,
            "jargon": round(jargon_density(educator_all, getattr(episode, "jargon_map", None)), 4),
            "proxy_outcome": bool(getattr(episode, "mcq_is_proxy", False))}
