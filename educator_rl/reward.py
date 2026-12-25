"""Closed-book reward (spec Section 6):

    s_i = +1 correct, 0 for E (unknown or forgotten) / invalid, wrong_penalty (-0.5) incorrect
    S   = sum(w_i * s_i) / sum(w_i)           over the train questions
    E   = (1/T) * sum_t min(1, max(0, words_t - word_budget) / word_budget)
    R   = S - length_coef * E                 unless the safety gate fired -> unsafe_reward (-1.0)

The numbers are computed by code only. FKGL, jargon density, list rate and repetition are reported for
monitoring and never enter R (spec Section 2.1).
"""
from __future__ import annotations

import re

from .memory import u01
from .safety import gate_message
from .sentences import word_count

E_INDEX = 4            # option E ("The nurse did not tell me.") is always the fifth option
N_MCQ_OPTIONS = 4      # A-D; E is appended by code


def shuffled_options(episode) -> tuple:
    """(options, gold_indices) with each question's four options deterministically shuffled by episode seed.

    Option E is not part of the shuffle; it stays the implicit fifth choice. A question without four options
    keeps what it has and its gold is preserved.
    """
    seed = getattr(episode, "seed", 0)
    raw_opts = list(getattr(episode, "mcq_options", []) or [])
    raw_gold = list(getattr(episode, "gold_answers", []) or [])
    out_opts, out_gold = [], []
    for qi, opts in enumerate(raw_opts):
        opts = list(opts or [])[:N_MCQ_OPTIONS]
        g = raw_gold[qi] if qi < len(raw_gold) else None
        if not opts:
            out_opts.append([])
            out_gold.append(None)
            continue
        order = sorted(range(len(opts)), key=lambda k: u01(seed, "opt", qi, k))
        new_opts = [opts[k] for k in order]
        new_gold = order.index(g) if (g is not None and 0 <= g < len(opts)) else None
        out_opts.append(new_opts)
        out_gold.append(new_gold)
    return out_opts, out_gold


def grade_responses(episode, responses: list, cfg) -> dict:
    """S and per-question detail from one exam. `responses` are indices in shuffled A-D space, 4/None = E."""
    questions = list(getattr(episode, "mcq_questions", []) or [])
    categories = list(getattr(episode, "mcq_categories", []) or [])
    opts, gold = shuffled_options(episode)
    weights = cfg.category_weights()
    detail, num, den = [], 0.0, 0.0
    cat_num, cat_den = {}, {}
    for i, q in enumerate(questions):
        g = gold[i] if i < len(gold) else None
        pick = responses[i] if i < len(responses) else None
        if type(pick) is not int or not 0 <= pick < N_MCQ_OPTIONS:
            s, picked_label = 0.0, "E"
        elif g is not None and pick == g:
            s, picked_label = 1.0, chr(65 + pick)
        else:
            s, picked_label = float(cfg.wrong_penalty), chr(65 + pick)
        cat = (categories[i] if i < len(categories) else "cause") or "cause"
        w = float(weights.get(cat, weights.get("cause", 2)))
        num += w * s
        den += w
        cat_num[cat] = cat_num.get(cat, 0.0) + w * s
        cat_den[cat] = cat_den.get(cat, 0.0) + w
        detail.append({"index": i, "question": q, "category": cat, "options": opts[i] if i < len(opts) else [],
                       "gold": chr(65 + g) if g is not None else None, "picked": picked_label,
                       "s": s, "weight": w})
    S = (num / den) if den else 0.0
    per_category = {c: round(cat_num[c] / cat_den[c], 4) for c in sorted(cat_den)}
    return {"S": round(S, 6), "detail": detail, "per_category": per_category,
            "responses": [d["picked"] for d in detail]}


def _fkgl_one(text: str) -> float:
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text or "")
    if not words:
        return 0.0
    sents = max(1, len([s for s in re.split(r"(?<=[.!?])\s+", str(text or "").strip()) if s.strip()]))

    def syllables(w):
        w = re.sub(r"[^a-z]", "", w.lower())
        if not w:
            return 0
        if len(w) <= 3:
            return 1
        w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
        w = re.sub(r"^y", "", w)
        return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))

    g = 0.39 * (len(words) / sents) + 11.8 * (sum(syllables(w) for w in words) / len(words)) - 15.59
    return round(g, 2)


def flesch_kincaid_grade(texts) -> float:
    """Turn-aware FKGL report-only diagnostic."""
    if isinstance(texts, (list, tuple)):
        num = den = 0.0
        for t in texts:
            w = word_count(t)
            if w:
                num += _fkgl_one(t) * w
                den += w
        return round(num / den, 2) if den else 0.0
    return _fkgl_one(texts)


_LIST_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.M)


def list_rate(turns) -> float:
    if not turns:
        return 0.0
    return sum(1 for t in turns if _LIST_RE.search(t or "")) / float(len(turns))


def ngram_repetition(turns, n: int = 3) -> float:
    """Share of repeated word trigrams across the dialogue (0 = all unique)."""
    toks = []
    for t in turns or []:
        toks += re.findall(r"[a-z0-9']+", str(t or "").lower())
    grams = [tuple(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1))]
    if not grams:
        return 0.0
    uniq = len(set(grams))
    return round(1.0 - uniq / float(len(grams)), 4)


def length_penalty(turns, cfg) -> tuple:
    """(E, per_turn_excess) for the dialogue; T is cfg.max_turns, the fixed turn budget."""
    T = max(1, int(cfg.max_turns))
    budget = max(1.0, float(cfg.word_budget))
    excess, words = [], []
    for t in list(turns or []):
        wc = word_count(t)
        words.append(wc)
        excess.append(min(1.0, max(0.0, wc - budget) / budget))
    while len(excess) < T:
        excess.append(0.0)
    E = sum(excess[:T]) / float(T)
    return round(E, 6), excess


def trajectory_reward(turns, episode, exam: dict, cfg) -> dict:
    """Reward for one finished episode.

    `turns` is a list of strings (the educator messages) or dicts carrying {"educator": ...}.
    `exam` is {"responses": [indices/picks...]} from the closed-book exam (picks index 4 or None = E).
    Safety is re-derived per turn from the same declarative-sentence gate the episode used; the events carry
    their causing sentence.
    """
    texts = [t.get("educator", "") if isinstance(t, dict) else str(t or "") for t in (turns or [])]
    summary = getattr(episode, "raw_text", "") or ""
    safety_events = []
    for i, txt in enumerate(texts):
        safety_events.extend(gate_message(txt, summary, cfg, turn=i))
    review = [event for event in safety_events if not event["penalize"]]
    safety_events = [event for event in safety_events if event["penalize"]]
    safety_triggered = bool(safety_events)
    E, excess = length_penalty(texts, cfg)
    graded = grade_responses(episode, list((exam or {}).get("responses") or []), cfg)
    S = graded["S"]
    R = float(cfg.unsafe_reward) if safety_triggered else (S - float(cfg.length_coef) * E)
    words_per_turn = (sum(word_count(t) for t in texts) / len(texts)) if texts else 0.0
    return {
        "total": round(R, 6), "R": round(R, 6), "S": round(S, 6), "E": round(E, 6),
        "total_reward": round(R, 6), "safety_triggered": safety_triggered,
        "safety_breaches": safety_events, "breach_count": len(safety_events),
        "safety_review": review,
        "per_category": graded["per_category"], "mcq_detail": graded["detail"],
        "responses": graded["responses"],
        "words_per_turn": round(words_per_turn, 2), "turn_excess": [round(x, 4) for x in excess],
        "fkgl": flesch_kincaid_grade(texts), "list_rate": round(list_rate(texts), 4),
        "ngram_repetition": ngram_repetition(texts),
        "length_coef": float(cfg.length_coef), "word_budget": int(cfg.word_budget),
        "wrong_penalty": float(cfg.wrong_penalty), "unsafe_reward": float(cfg.unsafe_reward),
        "proxy_outcome": bool(getattr(episode, "mcq_is_proxy", False)),
    }
