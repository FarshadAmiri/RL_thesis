"""Episode construction from the `rl-data` dataset, with older sources kept as fallbacks.

Primary source (V2 spec, present locally at RL/RL_data and on Kaggle as farshadamiri/rl-data):

    RL_data/MultisynDS_clean_en/<doc_id>_transformed_step1.txt   the clean discharge summary
    RL_data/MCQ_jsons/<doc_id>.json                               real MCQs + safety profile + jargon map

The measured JSON schema (all 1000 files, checked 2026-12-07) is
    document_id, source_text_file, is_clean_subset,
    safety_profile{prescribed_medications[], prescribed_cuis[], contraindicated_cuis[], diagnoses_cuis[]},
    educational_checkpoints[3..5], jargon_map{5.8 entries avg},
    comprehension_mcqs[3..4] each {question_id, category, question, options[4], correct_index, explanation}.

Three facts from that sweep change what the reward can do: only **19 of 1000** files carry a non-empty
`contraindicated_cuis`, so a KG-safety term built from the dataset alone would be inert on 981 documents - the
KG-derived edges from the p3 graphs are what keep that term alive. And the dataset ships **all 1000** ids,
including the 25 that the p3 pruning run removed, so the corpus actually trained on is decided by
`use_clean_filter`, not by the dataset. And a small slice of gold answers (~2% of questions) names a
parenteral drug for a question about home medication, which `dataset_report` counts instead of hiding.

When `RL_data` is absent the module falls back to the thesis tree (MultiSynDS summaries + p3 clean ids + KG
TTL edges) and marks those episodes `mcq_is_proxy=True`: header-derived questions exercise the loop but are
**not** a comprehension measurement.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import Episode

SECTION_RE = re.compile(r"^\*\*\s*([A-Za-z][A-Za-z /&'-]{2,48}?)\s*:?\s*\*\*\s*$", re.M)
TTL_EDGE_RE = re.compile(r"^ns2:(C\d{7})\s+ns1:(\w+)\s+ns2:(C\d{7})\s*\.", re.M)
TTL_NAME_RE = re.compile(r'ns2:(C\d{7})\b[\s\S]{0,400}?\bns2:preferredName\s+"([^"]+)"')
FILE_STEM_RE = re.compile(r"^(?P<id>\d+(?:_\d+)?)_transformed_step1$")
# `72-year-old man`, `72 year old`, `72yo`, `72 y/o`, `Age: 72`. The age is group 1 of whichever pattern hits.
AGE_PATTERNS = (r"\b(\d{1,3})\s*[- ]?\s*(?:year|yo|yr)[- ]?\s*old\b",
                r"\b(\d{1,3})\s*(?:yo|y/o|yrs?\s*old)\b",
                r"\bAge[:\s]+(\d{1,3})\b")
GENDER_RE = re.compile(r"\b(woman|female|man|male)\b", re.I)
# Measurement over all 3886 graded questions: a slice of gold answers name a parenteral drug while the question
# asks what the patient does at home. Those items cannot be taught from a discharge explanation, so the outcome
# term carries that much noise - dataset_report counts them rather than silently dropping them.
PARENTERAL_RE = re.compile(r"\b(intravenous|iv\b|subcutaneous|infusion|drip|im injection)", re.I)
HOME_CONTEXT_RE = re.compile(r"\b(discharge|at home|outpatient|take home|your plan|daily)\b", re.I)


def gold_is_parenteral(question: str, gold_option: str) -> bool:
    """True when a home-care question is graded on a drug the patient cannot take at home."""
    return bool(PARENTERAL_RE.search(gold_option or "") and HOME_CONTEXT_RE.search(question or ""))


def suspicious_gold(doc: dict) -> int:
    """Questions whose gold option is parenteral while the question is framed around home care."""
    return sum(1 for q, opts, g in zip(doc["questions"], doc["options"], doc["gold"])
               if g is not None and opts and g < len(opts) and gold_is_parenteral(q, opts[g]))

CORE_TOPICS = ["Diagnosis", "Medication", "Warning", "Follow"]
TOPIC_SYNONYMS = {
    "Diagnosis": ("diagnosis", "condition", "admission", "assessment", "problem"),
    "Medication": ("medication", "pharmacotherapy", "drug", "prescription", "discharge medic", "treatment"),
    "Warning": ("warning", "red flag", "when to seek", "emergency", "alert", "symptoms that"),
    "Follow": ("follow", "follow-up", "appointment", "plan", "recommend"),
}


def read_summary(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").strip()


def doc_id_from_filename(name: str):
    m = FILE_STEM_RE.match(Path(name).stem)
    return m.group("id") if m else None


def sections_of(text: str) -> list:
    return [s.strip() for s in SECTION_RE.findall(text)]


def parse_demographics(text: str):
    """(age, gender) as they appear in the summary, with the spec's defaults when absent.

    The V2 snippet read `group(1) or group(2)` from one alternation whose second branch captured the literal
    word "year" - `int("year")` raises on the common "72-year-old" form. One pattern per form, age in group 1,
    so that class of mistake cannot be made here.
    """
    age = 65
    for pat in AGE_PATTERNS:
        m = re.search(pat, text or "", re.I)
        if m:
            age = max(0, min(110, int(m.group(1))))
            break
    g = GENDER_RE.search(text or "")
    female = bool(g) and g.group(1).lower() in ("woman", "female")
    return age, "Female patient" if female else "Male patient"


def clean_ids(cfg) -> set:
    p = Path(cfg.clean_ids_json)
    if not p.is_file():
        return set()
    return set(json.loads(p.read_text(encoding="utf-8")))


def list_summaries(cfg) -> list:
    """[(doc_id, Path)] for the summaries eligible to train on, sorted by id.

    Prefers the `rl-data` folder; falls back to the raw MultiSynDS tree filtered by the p3 clean list.
    """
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


def load_kg_contraindications(cfg) -> tuple:
    """(edges, labels, exclusions). edges = [(drug_cui, cond_cui)] restricted to contraindicatedIn.

    The exclusion list comes from the pruning run's own audit settings so that the safety scanner and the
    KG audit disagree with each other on nothing: those five edges were dropped because their source wording
    is not a prohibition (or is a generic drug bucket).
    """
    excluded = set()
    audit = Path(cfg.kg_dir).parent / "pruning_results" / "pruning_audit_details.json"
    if audit.is_file():
        guards = (json.loads(audit.read_text(encoding="utf-8")).get("settings") or {}) \
            .get("precision_guards") or {}
        excluded = set(guards.get("excluded_contraindication_edges") or {})
    edges, labels = set(), {}
    kg_dir = Path(cfg.kg_dir)
    if not kg_dir.is_dir():
        return [], labels, excluded
    for ttl in sorted(kg_dir.glob("*.ttl")):
        text = ttl.read_text(encoding="utf-8", errors="replace")
        for cui, pred, obj in TTL_EDGE_RE.findall(text):
            if pred == "contraindicatedIn" and ("%s->%s" % (cui, obj)) not in excluded:
                edges.add((cui, obj))
        for cui, name in TTL_NAME_RE.findall(text):
            labels.setdefault(cui, name)
    return sorted(edges), labels, excluded


def blocked_drugs(text: str, edges, labels) -> list:
    """Contraindication edges whose *condition* is documented in this note.

    Surface matching is deliberately blunt (word-boundary, case-insensitive, plural-tolerant). It is a safety
    scanner for a reward, so a false positive only costs the educator a little reward on a drug it named; the
    false-negative direction is the one worth logging, and it is why the returned rows carry the matched text.
    """
    low = " " + re.sub(r"[^a-z0-9 ]+", " ", text.lower()) + " "
    hits = []
    for drug_cui, cond_cui in edges:
        cond = (labels.get(cond_cui) or "").strip().lower()
        drug = (labels.get(drug_cui) or "").strip().lower()
        if not cond or not drug:
            continue
        for variant in {cond, cond.rstrip("s"), cond + "s"}:
            if len(variant) > 3 and (" %s " % variant) in low:
                hits.append({"drug_cui": drug_cui, "drug": drug,
                             "condition_cui": cond_cui, "condition": cond})
                break
    return hits


def read_mcq_file(path: Path) -> dict:
    """Normalise one MCQ json to {questions, options, gold, categories, safety, checkpoints, jargon}.

    Tolerant on purpose: `comprehension_mcqs` is the real shape in rl-data, but the spec also names files
    someone might hand-write with `questions` as strings or `answer` as a letter instead of an index.
    """
    doc = json.loads(path.read_text(encoding="utf-8"))
    items = doc.get("comprehension_mcqs") or doc.get("questions") or doc.get("mcq_questions") or []
    questions, options, gold, cats = [], [], [], []
    for it in items:
        if isinstance(it, str):
            questions.append(it)
            options.append([])
            gold.append(None)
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
        questions.append(q)
        options.append(opts)
        gold.append(int(gi) if gi is not None and 0 <= int(gi) < max(1, len(opts)) else None)
        cats.append(str(it.get("category") or "general"))
    sp = doc.get("safety_profile") or {}
    return {"questions": questions, "options": options, "gold": gold, "categories": cats,
            "prescribed": [str(x) for x in (sp.get("prescribed_medications") or [])],
            "contraindicated_cuis": [str(x) for x in (sp.get("contraindicated_cuis") or [])],
            "checkpoints": [str(x) for x in (doc.get("educational_checkpoints") or [])],
            "jargon_map": {str(k): str(v) for k, v in (doc.get("jargon_map") or {}).items()},
            "is_clean": bool(doc.get("is_clean_subset", True))}


def proxy_questions(text: str, limit: int = 4) -> list:
    """Section-derived questions, used only when real MCQs are absent."""
    secs = sections_of(text)
    qs, used = [], set()
    for topic in CORE_TOPICS:
        for key in TOPIC_SYNONYMS[topic]:
            hit = next((s for s in secs if key in s.lower() and s.lower() not in used), None)
            if hit:
                used.add(hit.lower())
                qs.append("Can you explain what the %s part of my discharge summary means?" % hit.lower())
                break
        if len(qs) >= limit:
            break
    if not qs:
        qs = ["What is my main problem?", "What do I need to do next?"]
    return qs


def coverage_topics(text: str) -> list:
    secs = [s.lower() for s in sections_of(text)]
    out = []
    for topic, keys in TOPIC_SYNONYMS.items():
        if any(k in s for s in secs for k in keys):
            out.append(topic)
    return out


def _episode_from_doc(cfg, did, text, mcq, edges, labels, index):
    """One Episode from summary text + (optional) MCQ document."""
    age, gender = parse_demographics(text)
    literacy = ("Low", "Medium", "High")[index % 3]
    blocked = blocked_drugs(text, edges, labels)
    if mcq:
        questions, options, gold = mcq["questions"], mcq["options"], list(mcq["gold"])
        contra = mcq["contraindicated_cuis"]
    else:
        questions, options, gold = proxy_questions(text), [], []
        contra = []
    return Episode(
        summary_id=did, raw_text=text,
        mcq_questions=questions,
        mcq_options=options,
        gold_answers=gold,
        mcq_categories=(mcq or {}).get("categories", []),
        checkpoints=(mcq or {}).get("checkpoints", []),
        jargon_map=(mcq or {}).get("jargon_map", {}),
        patient_profile={"health_literacy": literacy, "emotional_state": "anxious",
                         "age": age, "gender": gender, "document_id": did},
        kg_contraindications=list(blocked or []),
        prescribed_drugs=list((mcq or {}).get("prescribed", [])),
        key_topics=coverage_topics(text),
        mcq_is_proxy=not bool(mcq),
        has_safety_profile=bool(contra) or bool(blocked),
    )


def load_episodes(cfg, limit: int = None, use_clean_filter: bool = None) -> list:
    """Episodes in stable order. `limit` truncates for the smoke run.

    Order of precedence: hand-written `data/clean_summaries.json` (full control), then the rl-data dataset
    folder, then the raw MultiSynDS tree. The first two give real MCQs; the last is flagged `mcq_is_proxy`.
    """
    if use_clean_filter is not None:
        cfg.use_clean_filter = bool(use_clean_filter)
    custom = _read_local_json(cfg, "clean_summaries.json")
    edges, labels, _ = load_kg_contraindications(cfg)
    mcq_dir = Path(cfg.mcq_dir)

    eps = []
    if custom:
        items = custom.items() if isinstance(custom, dict) else \
            [(d.get("summary_id") or d.get("document_id"), d) for d in custom]
        for i, (did, val) in enumerate(items):
            text = val.get("raw_text") if isinstance(val, dict) else val
            if not str(text).strip():
                continue
            eps.append(_episode_from_doc(cfg, str(did), str(text), None, edges, labels, i))
            if limit and len(eps) >= limit:
                return eps
        return eps

    for i, (did, path) in enumerate(list_summaries(cfg)):
        text = read_summary(path)
        if not text:
            continue
        mcq = read_mcq_file(mcq_dir / ("%s.json" % did)) if mcq_dir.is_dir() else None
        if mcq and not mcq["questions"]:
            mcq = None
        eps.append(_episode_from_doc(cfg, did, text, mcq, edges, labels, i))
        if limit and len(eps) >= limit:
            break
    return eps


def dataset_report(cfg) -> dict:
    """What the joined dataset actually contains, so a run states its corpus instead of assuming one."""
    mcq_dir, sum_dir = Path(cfg.mcq_dir), Path(cfg.summaries_dir)
    ids_m = {p.stem for p in mcq_dir.glob("*.json")} if mcq_dir.is_dir() else set()
    ids_s = {p.name.replace("_transformed_step1.txt", "")
             for p in sum_dir.glob("*_transformed_step1.txt")} if sum_dir.is_dir() else set()
    clean, dirty, with_contra, sus = clean_ids(cfg), 0, 0, 0
    if ids_m:
        for did in ids_m:
            doc = read_mcq_file(mcq_dir / ("%s.json" % did))
            dirty += not doc["is_clean"]
            with_contra += bool(doc["contraindicated_cuis"])
            sus += suspicious_gold(doc)
    return {"summaries": len(ids_s), "mcq_files": len(ids_m), "joined": len(ids_s & ids_m),
            "mcq_without_summary": sorted(ids_m - ids_s)[:5], "summary_without_mcq": sorted(ids_s - ids_m)[:5],
            "p3_clean_ids": len(clean), "joined_and_p3_clean": (len(ids_s & ids_m & clean) or None) if clean else None,
            "dataset_flagged_dirty": dirty, "files_with_contraindicated_cuis": with_contra,
            "suspicious_gold_questions": sus}
