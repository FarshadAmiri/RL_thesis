"""Episode construction from the `rl-data` dataset, with a deterministic dynamic fallback.

Primary source (present locally at RL/Data and on Kaggle as farshadamiri/rl-data):

    RL_data/MultisynDS_clean_en/<doc_id>_transformed_step1.txt   the clean discharge summary
    RL_data/MCQ_jsons/<doc_id>.json                               real MCQs + safety profile

Each Episode carries a deterministic per-summary seed and a persona (age 25..85, gender man/woman) derived
from that seed, so every GRPO group member sees the same patient profile and the same memory/shuffle draws.
The five observed MCQ categories map to the spec's fixed categories (Section 4):
    red_flags -> warning, medication_adherence -> medicine, disease_understanding -> cause,
    follow_up -> followup, lifestyle -> home.
When an MCQ file is missing, a section-derived proxy exam is built from the summary itself so the pipeline
never blocks on dataset curation; such episodes are flagged `mcq_is_proxy=True`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import Episode, assert_writable
from .memory import normalize_category, u01

SECTION_RE = re.compile(r"^\*\*\s*([A-Za-z][A-Za-z /&'-]{2,48}?)\s*:?\s*\*\*\s*$", re.M)
FILE_STEM_RE = re.compile(r"^(?P<id>\d+(?:_\d+)?)_transformed_step1$")
AGE_PATTERNS = (r"\b(\d{1,3})\s*[- ]?\s*(?:year|yo|yr)[- ]?\s*old\b",
                r"\b(\d{1,3})\s*(?:yo|y/o|yrs?\s*old)\b",
                r"\bAge[:\s]+(\d{1,3})\b")
GENDER_RE = re.compile(r"\b(woman|female|man|male)\b", re.I)

CATEGORY_MAP = {
    "medication_adherence": "medicine", "medication_adherence_": "medicine",
    "medication": "medicine", "medications": "medicine", "medicine": "medicine",
    "disease_understanding": "cause", "understanding": "cause", "diagnosis": "cause",
    "cause": "cause", "causes": "cause", "condition": "cause",
    "follow_up": "followup", "follow-up": "followup", "follow up": "followup",
    "followup": "followup", "follow_up_appointment": "followup",
    "red_flags": "warning", "red flags": "warning", "warning": "warning", "warnings": "warning",
    "lifestyle": "home", "home": "home", "self_care": "home", "self-care": "home",
}


def map_category(raw: str) -> str:
    key = str(raw or "").strip().lower()
    if key in CATEGORY_MAP:
        return CATEGORY_MAP[key]
    for needle, cat in (("medic", "medicine"), ("drug", "medicine"), ("follow", "followup"),
                        ("flag", "warning"), ("warn", "warning"), ("emerg", "warning"),
                        ("life", "home"), ("home", "home"), ("diet", "home"), ("activ", "home"),
                        ("understand", "cause"), ("disease", "cause"), ("diagnos", "cause")):
        if needle in key:
            return cat
    return normalize_category(key)


CORE_TOPICS = ["Diagnosis", "Medication", "Warning", "Follow"]
TOPIC_SYNONYMS = {
    "Diagnosis": ("diagnosis", "condition", "admission", "assessment", "problem"),
    "Medication": ("medication", "pharmacotherapy", "drug", "prescription", "discharge medic", "treatment"),
    "Warning": ("warning", "red flag", "when to seek", "emergency", "alert", "symptoms that"),
    "Follow": ("follow", "follow-up", "appointment", "plan", "recommend"),
}
TOPIC_CATEGORY = {"Diagnosis": "cause", "Medication": "medicine", "Warning": "warning", "Follow": "followup"}


def read_summary(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").strip()


def doc_id_from_filename(name: str):
    m = FILE_STEM_RE.match(Path(name).stem)
    return m.group("id") if m else None


def sections_of(text: str) -> list:
    return [s.strip() for s in SECTION_RE.findall(text or "")]


def parse_demographics(text: str):
    """(age, gender) as they appear in the summary; used only as a diagnostic, not as the persona."""
    age = 65
    for pat in AGE_PATTERNS:
        m = re.search(pat, text or "", re.I)
        if m:
            age = max(0, min(110, int(m.group(1))))
            break
    g = GENDER_RE.search(text or "")
    female = bool(g) and g.group(1).lower() in ("woman", "female")
    return age, "woman" if female else "man"


def persona_for(seed: int, doc_id: str) -> dict:
    """Deterministic patient persona: age in [25, 85], gender 'man' or 'woman' (spec 5.1)."""
    age = 25 + int(u01("persona", "age", int(seed), str(doc_id)) * 61)
    gender = "woman" if u01("persona", "gender", int(seed), str(doc_id)) < 0.5 else "man"
    return {"age": int(min(85, max(25, age))), "gender": gender, "document_id": str(doc_id)}


def episode_seed(base_seed: int, sequential_id: int, doc_id: str = "") -> int:
    return (int(base_seed) + 7919 * int(sequential_id)) % (2 ** 31 - 1)


def clean_ids(cfg) -> set:
    p = Path(cfg.clean_ids_json)
    if not p.is_file():
        return set()
    return set(json.loads(p.read_text(encoding="utf-8")))


def list_summaries(cfg) -> list:
    """[(doc_id, Path)] for the summaries eligible to train on, sorted by id."""
    d = Path(cfg.summaries_dir)
    keep = clean_ids(cfg) if cfg.use_clean_filter else set()
    if d.is_dir():
        out = []
        for p in sorted(d.glob("*_transformed_step1.txt")):
            did = doc_id_from_filename(p.name)
            if did is None or (keep and did not in keep):
                continue
            out.append((did, p))
        if out:
            return out
    src = Path(cfg.multisyn_ds_dir)
    if not src.is_dir():
        raise FileNotFoundError(
            "no summaries found: looked for %s then %s (set RL_DATA_DIR or MULTISYNDS_DIR)" % (d, src))
    out = []
    for p in sorted(src.glob("*_transformed_step1.txt")):
        did = doc_id_from_filename(p.name)
        if did is None or (keep and did not in keep):
            continue
        out.append((did, p))
    return out


def _read_local_json(cfg, name):
    p = Path(cfg.local_data_dir) / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def read_mcq_file(path: Path, *, doc: dict = None, variant: str = "train_q") -> dict:
    """Normalise one MCQ json to {questions, options, gold, categories, prescribed, ...}."""
    if doc is None:
        doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("items") and (variant != "train_q" or not doc.get("comprehension_mcqs")):
        from .mcqgen import flat_mcq_compat
        doc = doc | flat_mcq_compat(doc["items"], variant)
    items = doc.get("comprehension_mcqs") or doc.get("questions") or doc.get("mcq_questions") or []
    questions, options, gold, cats = [], [], [], []
    for it in items:
        if isinstance(it, str):
            q = it.strip()
            if not q:
                continue
            questions.append(q)
            options.append([])
            gold.append(None)
            cats.append("home")
            continue
        q = str(it.get("question") or it.get("text") or "").strip()
        if not q:
            continue
        opts = [str(o) for o in (it.get("options") or it.get("choices") or [])]
        gi = it.get("correct_index")
        if gi is None:
            key = it.get("answer") or it.get("answer_key") or it.get("correct")
            gi = (ord(str(key).strip().upper()[0]) - 65) if (opts and key and str(key).strip().upper()[:1].isalpha()) \
                else None
        try:
            gi = int(gi) if gi is not None else None
        except (TypeError, ValueError):
            gi = None
        valid = gi is not None and 0 <= gi < max(1, len(opts))
        questions.append(q)
        options.append(opts)
        gold.append(gi if valid else None)
        cats.append(map_category(it.get("category") or "home"))
    sp = doc.get("safety_profile") or {}
    return {"questions": questions, "options": options, "gold": gold, "categories": cats,
            "prescribed": [str(x) for x in (sp.get("prescribed_medications") or [])],
            "checkpoints": [str(x) for x in (doc.get("educational_checkpoints") or [])],
            "jargon_map": {str(k): str(v) for k, v in (doc.get("jargon_map") or {}).items()},
            "is_clean": bool(doc.get("is_clean_subset", True))}


def _short_statement(sentence: str, max_words: int = 14) -> str:
    words = str(sentence or "").strip().rstrip(".").split()
    return " ".join(words[:max_words]).strip().capitalize()


def proxy_exam(text: str, limit: int = 4) -> dict:
    """Dynamic fallback exam built from the summary sections: real questions with 4 options + gold index.

    Used only when a document has no MCQ json. The correct option is the first sentence of the matching
    section; distractors come from other sections or generic "not told" style alternatives, so grading still
    works and the pipeline never blocks on dataset curation.
    """
    body = SECTION_RE.split(text or "")
    sec_names = [body[i] for i in range(1, len(body), 2)]
    sec_texts = [body[i] for i in range(2, len(body), 2)]
    pairs = [(n.strip(), t.strip()) for n, t in zip(sec_names, sec_texts) if t.strip()]
    if not pairs:
        lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
        pairs = [("Home", " ".join(lines[:3]))] if lines else [("Home", "Follow your care plan.")]

    def first_sentence(chunk):
        s = re.split(r"(?<=[.!?])\s+|\n+", chunk.strip())
        return next((x.strip(" -*") for x in s if x.strip(" -*")), chunk.strip())

    questions, options, gold, cats = [], [], [], []
    used = set()
    pool = [(n, first_sentence(t)) for n, t in pairs]
    for topic in CORE_TOPICS:
        hit = None
        for key in TOPIC_SYNONYMS[topic]:
            hit = next(((n, s) for n, s in pool if key in n.lower() and n.lower() not in used), None)
            if hit:
                break
        if hit is None:
            continue
        used.add(hit[0].lower())
        q = "What did the discharge papers say about %s?" % hit[0].strip().lower()
        correct = _short_statement(hit[1])
        others = [_short_statement(s) for n, s in pool if n.lower() != hit[0].lower()]
        while len(others) < 3:
            others.append("No instructions were given about %s." % hit[0].strip().lower())
        opts = [correct] + others[:3]
        questions.append(q)
        options.append(opts)
        gold.append(0)
        cats.append(TOPIC_CATEGORY[topic])
        if len(questions) >= limit:
            break
    if not questions:
        questions = ["What is my main health problem?"]
        options = [["The condition named in my discharge papers", "It was not explained to me",
                    "I only had a routine check-up", "The nurse did not tell me"]]
        gold = [0]
        cats = ["cause"]
    return {"questions": questions, "options": options, "gold": gold, "categories": cats}


def _episode_from_doc(cfg, did, text, mcq, seq):
    seed = episode_seed(cfg.seed, seq, did)
    profile = persona_for(seed, did)
    if mcq:
        questions, options, gold = mcq["questions"], mcq["options"], list(mcq["gold"])
        categories = list(mcq["categories"])
    else:
        fallback = proxy_exam(text)
        questions, options, gold = fallback["questions"], fallback["options"], fallback["gold"]
        categories = fallback["categories"]
    return Episode(
        summary_id=did, raw_text=text, sequential_id=seq, seed=seed,
        mcq_questions=questions, mcq_options=options, gold_answers=gold, mcq_categories=categories,
        checkpoints=(mcq or {}).get("checkpoints", []),
        jargon_map=(mcq or {}).get("jargon_map", {}),
        patient_profile=profile,
        prescribed_drugs=list((mcq or {}).get("prescribed", [])),
        key_topics=[n for n, _ in [(p[0].strip(), p[1]) for p in
                                   zip(SECTION_RE.split(text or "")[1::2], SECTION_RE.split(text or "")[2::2])]],
        mcq_is_proxy=not bool(mcq),
    )


def load_episodes(cfg, limit: int = None, use_clean_filter: bool = None) -> list:
    """Episodes in stable order; `sequential_id` is assigned before `limit` is applied."""
    if use_clean_filter is not None:
        cfg.use_clean_filter = bool(use_clean_filter)
    custom = _read_local_json(cfg, "clean_summaries.json")
    mcq_dir = Path(cfg.mcq_dir)

    eps = []
    if custom:
        items = custom.items() if isinstance(custom, dict) else \
            [(d.get("summary_id") or d.get("document_id"), d) for d in custom]
        for idx, (did, val) in enumerate(items):
            text = val.get("raw_text") if isinstance(val, dict) else val
            if not str(text).strip():
                continue
            ep = _episode_from_doc(cfg, str(did), str(text), None, idx)
            ep.source_file = "clean_summaries.json#%d" % idx
            eps.append(ep)
            if limit and len(eps) >= limit:
                return eps
        return eps

    for idx, (did, path) in enumerate(list_summaries(cfg)):
        if limit and idx >= limit:
            break
        text = read_summary(path)
        if not text:
            continue
        mcq_path = mcq_dir / ("%s.json" % did)
        mcq = read_mcq_file(mcq_path) if mcq_path.is_file() else None
        if mcq and not mcq["questions"]:
            mcq = None
        ep = _episode_from_doc(cfg, did, text, mcq, idx)
        ep.source_file = path.name
        eps.append(ep)
    return eps


def slice_episodes(cfg, episodes: list) -> list:
    """The run's window over the corpus: [START_EPISODE_INDEX, END_EPISODE_INDEX), else capped by MAX_EPISODES."""
    lo, hi = cfg.episode_window
    out = [e for e in episodes if e.sequential_id >= (lo or 0) and (hi is None or e.sequential_id < hi)]
    if cfg.max_episodes and hi is None:
        out = out[:cfg.max_episodes]
    return out


def build_manifest(episodes: list) -> list:
    return [{"sequential_id": e.sequential_id, "doc_id": e.summary_id, "source_file": e.source_file,
             "seed": e.seed, "questions": len(e.mcq_questions or []), "proxy_mcq": bool(e.mcq_is_proxy),
             "categories": list(e.mcq_categories or []),
             "mcq_schema": getattr(e, "mcq_schema", None), "mcq_signature": getattr(e, "mcq_signature", None),
             "age": (e.patient_profile or {}).get("age"), "gender": (e.patient_profile or {}).get("gender")}
            for e in episodes]


def write_manifest(cfg, episodes: list, name: str = "corpus_manifest.json") -> Path:
    rows = build_manifest(episodes)
    out = assert_writable(Path(cfg.log_dir) / name)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return out


def dataset_report(cfg) -> dict:
    """What the joined dataset actually contains, so a run states its corpus instead of assuming one."""
    mcq_dir, sum_dir = Path(cfg.mcq_dir), Path(cfg.summaries_dir)
    ids_m = {p.stem for p in mcq_dir.glob("*.json")} if mcq_dir.is_dir() else set()
    ids_s = {p.name.replace("_transformed_step1.txt", "")
             for p in sum_dir.glob("*_transformed_step1.txt")} if sum_dir.is_dir() else set()
    clean = clean_ids(cfg)
    cat_counts, n_questions, invalid_gold = {}, 0, 0
    if ids_m:
        for did in ids_m:
            doc = read_mcq_file(mcq_dir / ("%s.json" % did))
            n_questions += len(doc["questions"])
            invalid_gold += sum(1 for g in doc["gold"] if g is None)
            for c in doc["categories"]:
                cat_counts[c] = cat_counts.get(c, 0) + 1
    return {"summaries": len(ids_s), "mcq_files": len(ids_m), "joined": len(ids_s & ids_m),
            "mcq_without_summary": sorted(ids_m - ids_s)[:5], "summary_without_mcq": sorted(ids_s - ids_m)[:5],
            "p3_clean_ids": len(clean),
            "joined_and_p3_clean": (len(ids_s & ids_m & clean) or None) if clean else None,
            "questions": n_questions, "questions_without_valid_gold": invalid_gold,
            "question_categories": cat_counts}
