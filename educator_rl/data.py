"""Episode construction.

Three input files are named in the task spec (`clean_summaries.json`, `mcq_questionnaires.json`,
`kg_safety_profiles.json`) and none of them exists in this workspace. Rather than invent data, this module
loads them when present under `noteaid_rl/data/` and otherwise builds episodes from what does exist:

  raw summaries   .. ../datasets/MultiSynDS/MultiSynDS_data/en/*_transformed_step1.txt   (read-only)
  clean ids       .. ../pruning/p3/pruning_results/clean_dataset_ids.json                 (975 of 1000)
  safety profile  .. ../pruning/p3/KGs/KG_*_v3.1.ttl contraindication edges, minus the five
                     edges the pruning run itself excluded (read from its audit settings)

Questions derived from section headers are marked `mcq_is_proxy=True`: they make the reward dense enough to
exercise the training loop, and they must not be reported as comprehension results.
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

# Section topics the educator is expected to cover for a discharge conversation.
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


def clean_ids(cfg) -> set:
    p = Path(cfg.clean_ids_json)
    if not p.is_file():
        return set()
    return set(json.loads(p.read_text(encoding="utf-8")))


def list_summaries(cfg) -> list:
    """[(doc_id, Path)] for the summaries eligible to train on, sorted by id."""
    d = Path(cfg.multisyn_ds_dir)
    if not d.is_dir():
        raise FileNotFoundError("discharge summary folder not found: %s" % d)
    keep = clean_ids(cfg)
    out = []
    for p in sorted(d.glob("*_transformed_step1.txt")):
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


def load_episodes(cfg, limit: int = None) -> list:
    """Episodes in stable order. `limit` truncates for the smoke run."""
    mcq = _read_local_json(cfg, "mcq_questionnaires.json")
    profiles = _read_local_json(cfg, "kg_safety_profiles.json")
    custom = _read_local_json(cfg, "clean_summaries.json")

    edges, labels, _ = load_kg_contraindications(cfg)
    summaries = []
    if custom:
        items = custom.items() if isinstance(custom, dict) else \
            [(d.get("summary_id") or d.get("document_id"), d) for d in custom]
        for did, val in items:
            text = val.get("raw_text") if isinstance(val, dict) else val
            summaries.append((str(did), str(text)))
    else:
        for did, path in list_summaries(cfg):
            summaries.append((did, read_summary(path)))

    literacy = ("Low", "Medium", "High")
    eps = []
    for i, (did, text) in enumerate(summaries):
        if not text.strip():
            continue
        q = None
        if mcq:
            entry = mcq.get(did) if isinstance(mcq, dict) else next(
                (m for m in mcq if str(m.get("summary_id")) == did), None)
            if entry:
                q = entry.get("questions") or entry.get("mcq_questions")
        profile = (profiles or {}).get(did) if isinstance(profiles, dict) else None
        blocked = profile.get("contraindications") if profile else blocked_drugs(text, edges, labels)
        questions = list(q or []) or proxy_questions(text)
        eps.append(Episode(
            summary_id=did, raw_text=text,
            mcq_questions=questions,
            gold_answers=(entry.get("answers") or []) if (mcq and q and entry.get("answers")) else [],
            patient_profile={"health_literacy": literacy[i % 3], "emotional_state": "anxious",
                             "document_id": did},
            kg_contraindications=list(blocked or []),
            key_topics=coverage_topics(text),
            mcq_is_proxy=not bool(q),
        ))
        if limit and len(eps) >= limit:
            break
    return eps
