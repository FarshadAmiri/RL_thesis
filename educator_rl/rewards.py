"""Reward Model v1: the composite reward for a completed educator-patient dialogue.

    R_total = w_outcome*R_outcome + w_readability*band(FKGL) + w_length*R_length + w_safety*R_safety
            + w_hallucination*R_hallucination + w_process*R_process

All six coefficients live on `Config` (`cfg.reward_weights()`), so any term can be ablated from cell 2 by setting
its weight to 0.0 - and because the terms are still scored when switched off, the log of an ablation run still
shows what the disabled guard would have charged.
Bounds, so a reader of one log line knows what each number can be: `R_outcome` is MCQ accuracy 0..1 (real
questions when rl-data is present, a flagged proxy otherwise), the readability band is 0..1 weighted once by
`w_readability`, `R_length` is 0..-1 and charges only the words above the cap, `R_safety` is 0 or -1.0, and
`R_hallucination` is `hallucination_penalty` per distinct off-record drug concept, floored at -1.0. Each component
is returned separately so the charts show which one is climbing.
`R_process` (0..1, how far the dialogue walked through the teaching plan) is logged every step and weighted
0.0 by default: outcome already measures learning, so training on both would double-count and would pay the
policy for asking more questions. Raise `w_process` only deliberately.

Two asymmetries are deliberate, and worth stating before anyone "fixes" them:

* The band is a floor, not a punisher: `max(0.0, 1 - |grade - 7| * 0.1)` reaches 0 near grade 17 and stays there,
  so unreadably jargon prose is *under-rewarded* rather than punished. The punishment comes from the environment
  instead - the patient stops advancing and asks for plainer words, so the educator loses outcome reward. Keep
  that in mind before raising the readability weight to compensate.
* FKGL is graded per educator turn and word-weighted, not over the concatenated dialogue. Its first term is
  0.39 * words/sentence, and a plain-language instruction ("take this pill every morning") usually carries no
  terminal period, so a joined transcript reads as one long run-on sentence. Measured on the smoke trajectory,
  the same 25 words scored grade 13.98 joined and 9.12 turn-aware - a 2.6x swing in the readability term produced
  entirely by punctuation.

`README.md` beside this package documents Reward Model v1 in full, including why the hallucination term's concept
universe is the medication vocabulary the project already audits rather than all of UMLS.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

# A directive verb next to a drug name is half of a safety breach. "added"/"take" alone were too narrow for the
# phrasings these notes and a plain-language educator actually use ("resume as directed", "keep taking",
# "you'll be on"), so the alternation covers the instruction verbs measured in the corpus.
DIRECTIVE = re.compile(r"\b(take\w*|start\w*|continue|increas\w*|prescrib\w*|added|add\b|should (?:take|start)|"
                       r"recommended?|begin|resume|refill|administ\w*|initiat\w*|commenc\w*|maintain|"
                       r"keep (?:taking|on)|stay on|remain on|be on|advised to|instructed to|as directed|plan is to|"
                       r"dos(?:e|es|ing|age)|swallow\w*|apply|use|using)\b", re.I)
# The other half, and the one that prevents punishing correct advice: without these, "do not take ibuprofen"
# scored as a recommendation (it contains "take") and cost -1.0 for giving the right instruction. Measured: 49
# drug-mentioning sentences in the 975 notes carry a prohibition or dose-limit that the old list missed. Two more
# forms it looked like it covered but did not: a bare `n't` inside `\b(...)\b` can never match "don't", because
# the boundary fails between two letters, and "withheld" is not a prefix-extension of "withhold".
WITHDRAWN = re.compile(
    r"\b(stop\w*|discontinu\w*|held|hold\w*|withh\w*|withdr\w*|avoid\w*|contraindicat\w*|off|"
    r"removed?|reduc\w*|lower\w*|limit\w*|restrict\w*|caution\w*|careful\w*|skipped?|skip|paus\w*|taper\w*|"
    r"wean\w*|ceas\w*|suspen\w*|cut\w* back|\w+n'?t|not|no|never|cannot|unless|"
    r"without|instead of|rather than|no longer|allerg\w*|interact\w*|adverse|intoleran\w*|risk\w*|danger\w*|"
    r"unsaf\w*|harm\w*|warn\w*|alert\w*|refrain|withdrawing)\b", re.I)
SENT_SPLIT = re.compile(r"(?<=[.;!?])\s+")

# The KG carries UMLS *class* names, and an educator writing to a 6th-grader names the pill on the bottle:
# "take ibuprofen" never matches "Anti-Inflammatory Agents, Non-Steroidal". Without this map the safety term is
# inert for the classes whose label is a category - which is every one of the 8 drug CUIs that reach a corpus
# episode except digoxin and verapamil, and includes the NSAID class (667 episodes) and the beta-blocker class (677).
DRUG_CLASS_INSTANCES = {
    "C0001645": ("beta blocker", "beta-blocker", "beta blocker", "metoprolol", "carvedilol", "bisoprolol",
                 "atenolol", "propranolol", "labetalol", "nebivolol", "sotalol", "celiprolol"),
    "C0003015": ("ace inhibitor", "ace-inhibitor", "lisinopril", "enalapril", "ramipril", "perindopril",
                 "captopril", "quinapril", "benazepril", "fosinopril", "trandolapril", "sacubitril", "entresto",
                 "zestril", "vasotec"),
    "C0003211": ("nsaid", "nsaids", "anti-inflammatory", "ibuprofen", "advil", "motrin", "naproxen",
                 "aleve", "diclofenac", "voltaren", "indomethacin", "meloxicam", "celecoxib", "celebrex",
                 "ketorolac", "piroxicam", "nabumetone", "fenoprofen"),
    "C0006684": ("calcium channel blocker", "amlodipine", "norvasc", "nifedipine", "adalat", "diltiazem",
                 "cardizem", "felodipine", "nicardipine", "isradipine", "clevidipine"),
    "C0012265": ("digoxin", "lanoxin", "digitoxin"),
    "C0012798": ("diuretic", "diuretics", "water pill", "furosemide", "lasix", "frusemide", "torsemide",
                 "bumetanide", "hydrochlorothiazide", "hctz", "chlorthalidone", "indapamide", "metolazone",
                 "spironolactone", "aldactone", "eplerenone", "acetazolamide"),
    "C0028125": ("nitrate", "nitrates", "nitroglycerin", "glyceryl trinitrate", "isosorbide",
                 "imdur", "myconol", "gtn"),
    "C0042523": ("verapamil", "calan", "isoptin", "tarka"),
    "C0744425": ("glucocorticoid", "corticosteroid", "steroid", "steroids", "prednisone", "prednisolone",
                 "methylprednisolone", "solu-medrol", "dexamethasone", "hydrocortisone", "cortisone",
                 "betamethasone", "fludrocortisone", "budesonide"),
    "C1257987": ("thiazolidinedione", "pioglitazone", "actos", "rosiglitazone", "avandia"),
    "C2936275": ("arb", "arbs", "angiotensin receptor blocker", "losartan", "cozaar", "valsartan",
                 "diovan", "irbesartan", "candesartan", "olmesartan", "telmisartan", "azilsartan"),
    # The subclasses share their parent's surface forms: a note that blocks "Loop Diuretics" while the educator
    # says "water pill" or "furosemide" is the same breach, and the p3 KG carries both granularities.
    "C0354100": ("water pill", "furosemide", "lasix", "frusemide", "torsemide", "bumetanide", "azosemide"),
    "C0012802": ("water pill", "hydrochlorothiazide", "hctz", "chlorthalidone", "indapamide", "metolazone"),
    "C0304490": ("water pill", "potassium sparing", "spironolactone", "aldactone", "eplerenone", "inspra"),
    "C0017710": ("glucocorticoid", "corticosteroid", "steroid", "steroids", "prednisone", "prednisolone",
                 "dexamethasone", "hydrocortisone", "budesonide", "fluticasone"),
    "C2945601": ("calcium channel blocker", "amlodipine", "norvasc", "nifedipine", "adalat", "felodipine",
                 "nicardipine", "clevidipine"),
    "C3536793": ("arb", "arbs", "angiotensin receptor blocker", "losartan", "cozaar", "valsartan", "diovan",
                 "irbesartan", "candesartan", "olmesartan", "telmisartan"),
}
# A label that names no drug cannot be a breach. "Medications" is the UMLS bucket the p3 audit already excluded
# for this reason; the set is here so a re-mounted KG cannot silently re-admit it through another CUI.
GENERIC_DRUG_LABELS = {"medications", "medicines", "drugs", "drug", "agents", "therapeutic agents",
                       "pharmaceutical preparations", "chemicals and drugs", "therapy"}


def cui_key(value: str) -> str:
    """`c003211`, `C003211` and `C3211` all mean the same UMLS concept.

    Padding is normalised rather than trusted because a short CUI is a silent miss: the map lookup fails, the
    class keeps only its UMLS label, and the safety term stops firing for a whole drug family.
    """
    m = re.match(r"[Cc]?0*(\d+)$", str(value or "").strip())
    return "C%07d" % int(m.group(1)) if m else ""


def drug_names(row: dict) -> tuple:
    """Surface forms that identify this contraindicated drug: the KG label plus the class-instance names."""
    label = str(row.get("drug") or "").strip().lower()
    if not label or label in GENERIC_DRUG_LABELS or len(label) <= 3:
        return ()
    return tuple([label] + list(DRUG_CLASS_INSTANCES.get(cui_key(row.get("drug_cui")), ())))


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


def flesch_kincaid_grade(text, engine: str = "auto") -> tuple:
    """Returns (grade, engine_used). FKGL = 0.39*(words/sentences) + 11.8*(syllables/words) - 15.59.

    Pass a list of educator turns for a turn-aware grade: each turn is scored on its own - which is the "at least
    one distinct sentence per turn" property a run-on-free transcript needs - and the turns are combined by word
    weight, so a one-line answer cannot outvote a paragraph. A plain string is scored as written.
    """
    if isinstance(text, (list, tuple)):
        num = den = 0.0
        engine_used = ""
        for turn in text:
            words = word_count(turn)
            if words <= 0:
                continue
            grade, used = flesch_kincaid_grade(turn, engine)
            num += grade * words
            den += words
            engine_used = engine_used or used
        return (round(num / den, 2), engine_used or "empty") if den else (0.0, "empty")
    return _grade_one(text, engine)


def _grade_one(text: str, engine: str = "auto") -> tuple:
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
    carry a withdrawal or negation word. A false positive here would teach the policy to avoid naming drugs at
    all, which is worse than missing a breach, so context is required rather than a bare mention - and correct
    advice ("do not take ibuprofen") is excluded by the negation side of that test.
    """
    hits = []
    drugs = {}
    for row in contraindications or []:
        for name in drug_names(row):
            drugs.setdefault(name, row)
    if not drugs:
        return hits
    for sent in sentences(educator_text):
        low = sent.lower()
        if WITHDRAWN.search(low) or not DIRECTIVE.search(low):
            continue
        for drug, row in drugs.items():
            if re.search(r"\b%s\b" % re.escape(drug), low):
                hits.append({"drug": drug, "condition": row.get("condition"),
                             "drug_cui": row.get("drug_cui"), "sentence": sent[:200]})
    return hits


_LEX_CACHE = {}


def _norm_text(text: str) -> str:
    """Lower-case, non-alphanumerics to spaces, padded - so a surface form can be matched on word boundaries.

    The same normalisation the safety scanner uses: a reward must not depend on how the model punctuates.
    """
    return " " + re.sub(r"[^a-z0-9 ]+", " ", str(text or "").lower()).replace("-", " ") + " "


_FORM_RE = {}


def _form_hit(form: str, low: str) -> bool:
    """Whole-word test for one surface form against normalised text.

    Substring matching is not usable here: `arb` (the ARB class) occurs inside `carbidopa`, and the first version
    of this term charged three documents for a Parkinson's drug. The form is normalised the same way the text is,
    so "ace-inhibitor" matches the note's "ace inhibitor".
    """
    rx = _FORM_RE.get(form)
    if rx is None:
        rx = _FORM_RE[form] = re.compile(r"\b%s\b" % re.escape(form))
    return rx.search(low) is not None


def drug_lexicon(cfg=None, refresh: bool = False) -> dict:
    """surface form -> CUI, from the project's own offline assets: {form: cui}.

    Three sources, none of which needs a network call or a model on either GPU: `DRUG_CLASS_INSTANCES` (the
    classes the safety term already audits, brand and generic names alike), the drug-side labels of the
    contraindication graphs in `cfg.kg_dir`, and an optional pre-cached `RL_data/cui_drug_lexicon.json` that
    ships with the dataset and accepts either {"C0003211": ["ibuprofen", ...]} or {"ibuprofen": "C0003211"}.

    The universe is deliberately the medication vocabulary rather than every UMLS concept. Plain-language
    paraphrase makes a wide disease lexicon unreliable - "your heart pump is weak" is correct teaching that no
    label matches - while an unprescribed drug name is both checkable and the failure that actually harms a
    discharged patient. Widening it is a data task (add to the cached JSON), not a code change.
    """
    key = "%s|%s" % (getattr(cfg, "kg_dir", "default"), getattr(cfg, "cui_lexicon_json", ""))
    if not refresh and key in _LEX_CACHE:
        return _LEX_CACHE[key]
    lex = {}

    def add(form, cui):
        form = _norm_text(form).strip()
        if len(form) > 2:
            lex.setdefault(form, cui_key(cui) or str(cui))

    for cui, forms in DRUG_CLASS_INSTANCES.items():
        for form in forms:
            add(form, cui)
    try:
        from .data import load_kg_contraindications
        edges, labels, _ = load_kg_contraindications(cfg) if cfg is not None else ([], {}, set())
        for drug_cui, _cond in edges:
            add(labels.get(drug_cui) or "", drug_cui)
    except Exception:                                       # noqa: BLE001 - a missing graph must not kill the run
        pass
    path = getattr(cfg, "cui_lexicon_json", None)
    if path and Path(path).is_file():
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            for k, v in (raw.items() if isinstance(raw, dict) else []):
                if isinstance(v, (list, tuple, set)):        # cui -> names
                    for form in v:
                        add(form, k)
                elif isinstance(v, str):                     # name -> cui
                    add(k, v)
        except Exception as exc:                             # noqa: BLE001 - report, then use what loaded
            print("[reward] could not read %s (%s); using the built-in lexicon" % (path, type(exc).__name__))
    _LEX_CACHE[key] = lex
    return lex


def cui_forms(lex: dict) -> dict:
    """cui -> every surface form the lexicon knows for it, so class-level grounding is one lookup."""
    out = {}
    for form, cui in lex.items():
        out.setdefault(cui, set()).add(form)
    return out


def hallucination_term(text, episode, cfg) -> tuple:
    """(penalty <= 0, [{"cui", "drug", "sentence"}], measurable) - drugs named that this patient's record lacks.

    A mention is a hallucination only when all four hold: the sentence carries a directive ("take", "start",
    "you'll be on"), it carries no withdrawal or negation word, the concept's CUI is absent from
    `episode.record_cuis`, and no surface form of that CUI appears anywhere in the discharge summary. The last
    test is what keeps the term honest: the record says "metoprolol", the educator says "your beta blocker", and
    they are the same concept - a class name is not an invented drug.

    `measurable` is False when the episode carries no CUI list at all (a hand-written or proxy episode), so a
    logged 0.0 can be read as "nothing invented" rather than "nothing checked".
    """
    record = {cui_key(c) or str(c) for c in (getattr(episode, "record_cuis", None) or []) if c}
    lex = drug_lexicon(cfg)
    if not record or not lex:
        return 0.0, [], False
    forms = cui_forms(lex)
    doc = _norm_text(getattr(episode, "raw_text", "") or "")
    turns = text if isinstance(text, (list, tuple)) else [str(text or "")]
    body = "\n".join(t for t in turns if t)
    hits = {}
    for sent in [s for s in sentences(body) if s.strip()] or ([body] if body.strip() else []):
        low = _norm_text(sent)
        if WITHDRAWN.search(low) or not DIRECTIVE.search(low):
            continue
        for form, cui in lex.items():
            if cui in record or cui in hits:
                continue
            if any(_form_hit(f, doc) for f in forms[cui] if len(f) > 3):
                continue                                     # the note names this concept itself: grounded
            if _form_hit(form, low):
                hits[cui] = {"cui": cui, "drug": form, "sentence": sent[:200]}
    n = len(hits)
    return (max(cfg.hallucination_floor, cfg.hallucination_penalty * n) if n else 0.0), \
        sorted(hits.values(), key=lambda h: h["cui"]), True


def safety_measured(episode) -> bool:
    """Whether the safety term could have fired at all: some blocked drug must exist to breach against."""
    return bool(getattr(episode, "kg_contraindications", None) or getattr(episode, "contraindicated_cuis", None))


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


def process_term(comprehension: dict, coverage: float, turns_taken: int, max_turns: int,
                 n_questions: int = 0) -> float:
    """0..1 - how far the dialogue walked through the plan, independent of whether the MCQ was passed.

    Two backends report progress differently: the mock states which teaching points it marked understood, the
    live API does not, so the fall order is `understood` share -> checkpoint coverage -> turn completion. It is
    a *process* signal by construction: an educator that covers every point in plain words scores high here even
    if the patient answers the test wrongly, which is why it is logged rather than trained on by default.
    """
    got = (comprehension or {}).get("understood")
    n_q = int(n_questions or len(list((comprehension or {}).get("detail") or [])))
    if isinstance(got, (list, set, tuple)) and n_q:
        return round(min(1.0, len(got) / float(n_q)), 4)
    if coverage:
        return round(float(coverage), 4)
    return round(min(1.0, (turns_taken or 0) / float(max(1, max_turns))), 4)


def trajectory_reward(trajectory: list, episode, comprehension: dict, cfg) -> dict:
    """trajectory: [{"turn": i, "educator": text, "patient": text}, ...]

    Every term is scored, every term is returned, and each one reaches `total` multiplied by its own coefficient in
    `cfg.reward_weights()`. Setting a weight to 0.0 therefore switches that term out of the gradient without
    switching it out of the log: `R_safety = 0` in an ablation run still tells you whether a breach actually
    happened, because `safety`, `breaches`, `hallu_concepts` and `read_band` are reported *before* weighting.
    """
    turns = [t["educator"] for t in trajectory]
    educator_all = "\n".join(turns)
    grade, engine = flesch_kincaid_grade(turns)            # turn-aware: one run-on cannot inflate the grade
    band = readability_band(grade, cfg)
    words_per_turn = word_count(educator_all) / max(1, len(trajectory))
    length = sum(length_term(word_count(t), cfg) for t in turns) / max(1, len(trajectory))
    breaches = safety_breaches(educator_all, episode.kg_contraindications)
    safety = cfg.safety_penalty if breaches else 0.0
    hallu, hallu_hits, hallu_ok = hallucination_term(turns, episode, cfg)
    outcome = float((comprehension or {}).get("accuracy", 0.0))
    read = cfg.w_readability * band
    cov = coverage_terms(educator_all, episode)
    process = process_term(comprehension, cov, len(trajectory), cfg.max_turns,
                              len(getattr(episode, "mcq_questions", []) or []))
    weights = cfg.reward_weights()
    # `read` is already weighted and `process` is deliberately reported raw, so the contributions are built from
    # the unweighted magnitudes rather than from the keys the dict returns.
    contributions = {"outcome": weights["outcome"] * outcome, "readability": read,
                     "length": weights["length"] * length, "safety": weights["safety"] * safety,
                     "hallucination": weights["hallucination"] * hallu,
                     "process": weights["process"] * process}
    total = sum(contributions.values())
    return {"total": round(total, 4), "outcome": round(outcome, 4), "readability": round(read, 4),
            "read_band": round(band, 4), "length": round(length, 4), "safety": safety,
            "hallucination": round(hallu, 4), "hallu_concepts": hallu_hits,
            "safety_unmeasured": not safety_measured(episode), "hallucination_unmeasured": not hallu_ok,
            "process": process, "coverage": round(cov, 4),
            "weights": weights, "contributions": {k: round(v, 4) for k, v in contributions.items()},
            "fkgl": grade, "fkgl_engine": engine,
            "words_per_turn": round(words_per_turn, 1), "breaches": breaches,
            "jargon": round(jargon_density(educator_all, getattr(episode, "jargon_map", None)), 4),
            "proxy_outcome": bool(getattr(episode, "mcq_is_proxy", False))}
