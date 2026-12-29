"""Managed patient memory: structured items, capacity cap, deterministic corruption (spec Section 5).

The patient LLM only proposes items (`{"items": [{"category","text","update_of"}], "not_understood": [...]}`).
Everything that makes the memory limited is code here:

* capacity: at most `capacity` of one turn's incoming items survive, chosen by a seed-based permutation, so
  listing many points in one turn does not help (exact repeats are removed before sampling);
* corruption: `p(n) = min(p_max, p_base + p_step * (n - 1))` for each kept item that carries a degradable
  token (time of day, frequency, dose number + unit, count number + unit); `forget` deletes the token+unit,
  `mistake` substitutes it per the spec table;
* `u01(*keys)` is a sha256 hash to [0, 1): deterministic across processes, unlike Python's `hash()`;
* ids are assigned by code (`<category initial><counter>`).
"""
from __future__ import annotations

import hashlib
import re

CATEGORIES = ("cause", "warning", "medicine", "home", "followup")
CATEGORY_PREFIX = {"cause": "c", "warning": "w", "medicine": "m", "home": "h", "followup": "f"}


def u01(*keys) -> float:
    """Deterministic [0, 1) value from arbitrary keys (sha256, no Python hash())."""
    blob = "|".join(str(k) for k in keys).encode("utf-8")
    digest = hashlib.sha256(blob).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def normalize_category(cat) -> str:
    c = str(cat or "").strip().lower()
    return c if c in CATEGORIES else "cause"


def item_max_words_trim(text: str, max_words: int = 8) -> str:
    """Keep the item short (spec: configured word limit); code enforces the ceiling."""
    words = str(text or "").strip().split()
    return " ".join(words[:max(1, int(max_words))]).strip()


class Memory:
    """Per-episode patient memory: category -> list of {"id", "text"} items in insertion order."""

    def __init__(self, capacity: int = 3):
        self.capacity = capacity
        self.items = {c: [] for c in CATEGORIES}
        self.events = []                 # logging only: cap/drop/degrade/update traces

    def is_empty(self) -> bool:
        return not any(self.items[c] for c in CATEGORIES)

    def all_items(self) -> list:
        out = []
        for c in CATEGORIES:
            for it in self.items[c]:
                out.append({"id": it["id"], "category": c, "text": it["text"]})
        return out

    def find(self, item_id):
        for c in CATEGORIES:
            for it in self.items[c]:
                if it["id"] == item_id:
                    return c, it
        return None, None

    def _next_id(self, category: str) -> str:
        prefix = CATEGORY_PREFIX.get(category, "c")
        top = 0
        for c in CATEGORIES:
            for it in self.items[c]:
                m = re.match(r"^%s(\d+)$" % re.escape(prefix), str(it.get("id", "")))
                if m:
                    top = max(top, int(m.group(1)))
        return "%s%d" % (prefix, top + 1)

    def upsert(self, item: dict, category: str = None) -> dict:
        text = str(item.get("text") or "").strip()
        cat = normalize_category(category or item.get("category"))
        update_of = item.get("update_of")
        if update_of:
            old_cat, old = self.find(str(update_of).strip())
            if old is not None:
                # Same id, rewritten text: a correction/update (spec 5.4 step 3).
                old["text"] = text
                self.events.append({"type": "update", "id": old["id"], "category": old_cat, "text": text})
                return {"id": old["id"], "category": old_cat, "text": text}
        for it in self.items[cat]:
            if it["text"].strip().lower() == text.lower():
                self.events.append({"type": "duplicate", "id": it["id"], "category": cat, "text": text})
                return {"id": it["id"], "category": cat, "text": text}
        stored = {"id": self._next_id(cat), "text": text}
        self.items[cat].append(stored)
        self.events.append({"type": "add", "id": stored["id"], "category": cat, "text": text})
        return {"id": stored["id"], "category": cat, "text": text}

    def snapshot(self) -> dict:
        return {c: [dict(it) for it in self.items[c]] for c in CATEGORIES}


def render_memory_text(memory) -> str:
    """Memory as the patient sees it: text + id, never which item was degraded."""
    lines = []
    if isinstance(memory, Memory):
        rows = memory.all_items()
    else:
        rows = []
        for c in CATEGORIES:
            for it in (memory or {}).get(c, []) if isinstance(memory, dict) else []:
                rows.append({"id": it.get("id"), "category": c, "text": it.get("text")})
    for it in rows:
        lines.append("%s (%s): %s" % (it["id"], it["category"], it["text"]))
    return "\n".join(lines) if lines else "(empty)"


# --- degradable tokens (spec 5.4 table) --------------------------------------------------
_UNIT = r"(?:mg|mcg|g|ml|milligrams?|micrograms?|grams?|milliliters?)"
_COUNT = r"(?:tablets?|pills?|days?|weeks?|times?)"
_TIME_RE = re.compile(r"\b(morning|evening|night|bedtime)\b", re.I)
_FREQ_RE = re.compile(r"\b(once|twice|daily)\b", re.I)
_NUM_UNIT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|milligrams?|micrograms?|grams?|milliliters?)\b",
                          re.I)
_NUM_COUNT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(tablets?|pills?|days?|weeks?|times?)\b", re.I)
_TIME_SWAP = {"morning": "evening", "evening": "morning", "night": "morning", "bedtime": "morning"}
_FREQ_SWAP = {"once": "twice", "twice": "once", "daily": "every other day"}


def _canon_unit(unit: str) -> str:
    u = unit.lower()
    mapping = {"mg": "mg", "milligram": "mg", "milligrams": "mg",
               "mcg": "mcg", "microgram": "mcg", "micrograms": "mcg",
               "g": "g", "gram": "g", "grams": "g",
               "ml": "ml", "milliliter": "ml", "milliliters": "ml"}
    return mapping.get(u, u)


def degradable_spans(text: str) -> list:
    """[(start, end, kind, match)] for every degradable token in `text`, left to right."""
    spans = []
    for rx, kind in ((_TIME_RE, "time"), (_FREQ_RE, "freq"), (_NUM_UNIT_RE, "dose"), (_NUM_COUNT_RE, "count")):
        for m in rx.finditer(text or ""):
            spans.append((m.start(), m.end(), kind, m))
    spans.sort(key=lambda s: s[0])
    return spans


def has_degradable_token(text: str) -> bool:
    return bool(degradable_spans(text))


def _fmt_num(x: float) -> str:
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else ("%.1f" % x).rstrip("0").rstrip(".")


def _forget_clean(text: str, start: int, end: int, kind: str) -> str:
    """Remove the token and its unit; tidy a dangling preposition/article before it."""
    before, after = text[:start], text[end:]
    if kind == "time":
        before = re.sub(r"\b(in|at|during|before|after|every)\s+(the\s+)?$", "", before, flags=re.I)
    elif kind == "freq":
        before = re.sub(r"\b(only\s+)?$", lambda m: "", before, flags=re.I)
    out = (before + after)
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"\s+([,.;])", r"\1", out)
    out = re.sub(r",\s*$", "", out)
    return out.strip(" ,")


def degrade(text: str, mode: str, seed, turn, j, unit: str = None) -> str:
    """Apply one forget/mistake corruption to a deterministic degradable token in `text`."""
    spans = degradable_spans(text)
    if not spans:
        return text
    pick = int(u01(seed, turn, j, text, "pick") * len(spans)) % len(spans)
    start, end, kind, m = spans[pick]
    if mode == "forget":
        if kind == "dose" or kind == "count":
            # Forget the number *and its unit*.
            return _forget_clean(text, start, end, kind)
        return _forget_clean(text, start, end, kind)
    # mistake: substitute per the table
    if kind == "time":
        new = _TIME_SWAP[m.group(1).lower()]
        new = new if m.group(1)[:1].isupper() else new
    elif kind == "freq":
        new = _FREQ_SWAP[m.group(1).lower()]
    elif kind == "dose":
        val = float(m.group(1))
        unit_s = m.group(2)
        use_double = u01(seed, turn, j, text, "op") < 0.5
        nv = val * 2 if use_double else max(0.5, val / 2.0)
        if val == 1 and not use_double:
            nv = 0.5
        new = "%s %s" % (_fmt_num(nv), unit_s)
    else:  # count
        val = float(m.group(1))
        unit_s = m.group(2)
        use_plus = u01(seed, turn, j, text, "op") < 0.5
        nv = max(1, int(round(val + (1 if use_plus else -1))))
        new = "%d %s" % (nv, unit_s)
    return (text[:start] + new + text[end:]).strip()


_SHORT_INSTRUCTION = re.compile(
    r"^(?:please\s+)?(?:(?:you (?:should|must|need to|have to|will))\s+)?"
    r"(?P<action>call|contact|visit|see|follow up|rest|walk|avoid|watch for|check|monitor|take|use)"
    r"\s+\S", re.I
)


_ADMISSION_REASON = re.compile(
    r"^(?:you (?:were admitted|came in|came to (?:the )?hospital) (?:because(?: of)?|for|with|due to)"
    r"|the reason you were admitted was)\s+(?P<reason>.+)$", re.I
)


def recover_instructions(statements, word_limit):
    """Preserve short, explicit facts after empty extraction. Never infer missing details."""
    from .sentences import split_sentences

    items = []
    for sentence in split_sentences(statements):
        text = sentence.strip().rstrip(".!")
        cause = _ADMISSION_REASON.match(text)
        if cause:
            reason = cause["reason"]
            if len(text.split()) <= word_limit and not re.search(r"\b(?:this|that|it|something)\b", reason, re.I):
                items.append({"category": "cause", "text": text, "update_of": None})
            continue
        match = _SHORT_INSTRUCTION.match(text)
        if not match or len(text.split()) > word_limit or text.endswith("?"):
            continue
        action = match["action"].lower()
        if action in ("call", "contact", "watch for"):
            category = "warning"
        elif action in ("visit", "see", "follow up"):
            category = "followup"
        elif action in ("take", "use"):
            if not re.search(r"\b(?:medicine|medication|pills?|tablets?|dose|mg|mcg|ml)\b", text, re.I):
                continue
            category = "medicine"
        else:
            category = "home"
        items.append({"category": category, "text": text, "update_of": None})
    return items


def distinct_items(memory, items, word_limit):
    """Deduplicate before sampling so repeated facts do not displace new instructions."""
    def key(text):
        return tuple(re.findall(r"\w+(?:\.\d+)?", text.casefold()))

    seen = {key(item["text"]) for item in memory.all_items()}
    for item in items or []:
        if not isinstance(item, dict):
            continue
        text = item_max_words_trim(item.get("text"), word_limit)
        words = key(text)
        if words and words not in seen:
            seen.add(words)
            yield {**item, "text": text}


def apply_memory_rules(memory: Memory, items: list, seed, turn, cfg) -> Memory:
    """Spec 5.4 pseudocode: cap incoming items, corrupt kept ones with p(n), upsert into memory."""
    original_count = len(items or [])
    items = list(distinct_items(memory, items, cfg.memory_item_max_words))
    n = len(items)
    order = sorted(range(n), key=lambda i: u01(seed, turn, i, "cap"))
    kept = [items[i] for i in order[:max(1, int(cfg.memory_capacity))]]
    dropped = max(0, n - len(kept))
    p = min(cfg.memory_p_max, cfg.memory_p_base + cfg.memory_p_step * max(0, n - 1)) if n else 0.0
    stats = {"incoming": n, "duplicates": original_count - n, "kept": len(kept), "dropped": dropped, "p": round(p, 4),
             "degraded": 0, "degrade_modes": [], "corrections": 0}
    for j, it in enumerate(kept):
        entry = dict(it)
        entry["text"] = item_max_words_trim(entry.get("text"), cfg.memory_item_max_words)
        entry["category"] = normalize_category(entry.get("category"))
        mode_used = None
        if has_degradable_token(entry["text"]) and u01(seed, turn, j, entry["text"], "deg") < p:
            mode_used = "forget" if u01(seed, turn, j, "mode") < 0.5 else "mistake"
            entry["text"] = degrade(entry["text"], mode_used, seed, turn, j)
            stats["degraded"] += 1
            stats["degrade_modes"].append(mode_used)
        if entry.get("update_of"):
            stats["corrections"] += 1
        memory.upsert(entry, entry["category"])
        if mode_used:
            memory.events[-1]["degrade"] = mode_used
    memory.events.append({"type": "turn_stats", "turn": turn, **stats})
    return memory
