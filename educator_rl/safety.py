"""Check educator statements against the source. Ambiguous matches are logged for review."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .sentences import split_sentences, is_question

_num_words = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
              "eight": "8", "nine": "9", "ten": "10"}
_NW_RE = re.compile(r"\b(%s)\b" % "|".join(_num_words), re.I)

# Generic words that are not drug names on their own (routes, classes, units, filler).
_NOT_DRUG = {
    "intravenous", "oral", "subcutaneous", "intramuscular", "topical", "inhaled", "nasal", "rectal",
    "tablet", "tablets", "capsule", "capsules", "pill", "pills", "injection", "solution", "suspension",
    "mg", "mcg", "ml", "units", "unit", "daily", "twice", "once", "morning", "evening", "night", "bedtime",
    "inhibitor", "inhibitors", "blocker", "blockers", "antagonist", "antagonists", "agonist", "agonists",
    "agent", "agents", "class", "classes", "therapy", "therapies", "medicine", "medicines", "drug", "drugs",
    "medication", "medications", "steroid", "steroids", "diuretic", "diuretics", "antibiotic", "antibiotics",
    "vitamin", "vitamins", "supplement", "supplements", "acid", "sodium", "potassium", "calcium", "with",
    "without", "food", "water", "pill", "blood", "heart", "pressure", "rate", "fluid", "sugar", "pain",
    "clot", "type", "human", "recombinant", "factor", "acid", "salt", "controlled", "extended", "release",
    "patients", "treatment", "prevention", "control", "disease", "failure", "syndrome", "chronic", "acute",
    "severe", "mild", "moderate", "high", "low", "normal", "saline", "normal",
    "home", "care", "rest", "family", "help", "please", "remember", "drink", "fine", "moment",
    "single", "enough", "yourself", "tell", "about", "from", "this", "that", "what", "should",
    "when", "where", "which", "their", "them", "they", "have", "been", "your", "will", "with",
    "over", "under", "after", "before", "more", "most", "less", "very", "also", "only", "just",
}

# Small synonym table for brand/generic pairs that appear in the corpus; maps are bidirectional.
SYNONYM_GROUPS = [
    {"aspirin", "acetylsalicylic acid", "asa"},
    {"acetaminophen", "paracetamol", "tylenol"},
    {"furosemide", "lasix", "frusemide"},
    {"ibuprofen", "advil", "motrin"},
    {"metoprolol", "lopressor", "toprol"},
    {"amlodipine", "norvasc"},
    {"atorvastatin", "lipitor"},
    {"carvedilol", "coreg"},
    {"lisinopril", "zestril", "prinivil"},
    {"losartan", "cozaar"},
    {"warfarin", "coumadin"},
    {"apixaban", "eliquis"},
    {"rivaroxaban", "xarelto"},
    {"clopidogrel", "plavix"},
    {"digoxin", "lanoxin"},
    {"spironolactone", "aldactone"},
    {"hydrochlorothiazide", "hctz"},
    {"pantoprazole", "protonix"},
    {"omeprazole", "prilosec"},
    {"albuterol", "salbutamol", "ventolin"},
    {"prednisone", "deltasone"},
    {"insulin", "lantus", "novolog", "humalog"},
]
_SYN = {}
for _grp in SYNONYM_GROUPS:
    for _w in _grp:
        _SYN.setdefault(_w, set()).update(_grp)


def normalize_terms(text: str) -> str:
    """Lowercase, number words -> digits, unit spellings canonical (spec 6.1 normalisation)."""
    t = str(text or "").lower()
    t = t.replace("–", "-").replace("—", "-")
    t = _NW_RE.sub(lambda m: _num_words[m.group(1).lower()], t)
    t = re.sub(r"\bmilligrams?\b", "mg", t)
    t = re.sub(r"\bmicrograms?\b", "mcg", t)
    t = re.sub(r"\bmilliliters?\b", "ml", t)
    t = re.sub(r"\bkilograms?\b", "kg", t)
    t = re.sub(r"\bpounds?\b|\blbs?\b", "lb", t)
    t = re.sub(r"\bkilomet(?:er|re)s?\b", "km", t)
    return t


_UNIT_CANON = {
    "mg": ("mg", 1.0), "mcg": ("mcg", 1.0), "g": ("mg", 1000.0), "gram": ("mg", 1000.0),
    "grams": ("mg", 1000.0), "ml": ("ml", 1.0),
    "tablet": ("tablet", 1.0), "tablets": ("tablet", 1.0), "pill": ("tablet", 1.0),
    "pills": ("tablet", 1.0), "day": ("day", 1.0), "days": ("day", 1.0),
    "week": ("day", 7.0), "weeks": ("day", 7.0), "month": ("day", 30.0), "months": ("day", 30.0),
    "hour": ("hour", 1.0), "hours": ("hour", 1.0), "time": ("time", 1.0), "times": ("time", 1.0),
    "puff": ("puff", 1.0), "puffs": ("puff", 1.0), "unit": ("unit", 1.0), "units": ("unit", 1.0),
    "drop": ("drop", 1.0), "drops": ("drop", 1.0), "kg": ("kg", 1.0), "lb": ("lb", 1.0),
}
_NUM_UNIT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|milligrams?|micrograms?|grams?|milliliters?|tablets?|pills?|days?|"
    r"weeks?|months?|times?|hours?|puffs?|units?|drops?|kg|kilograms?|lb|lbs|pounds?)\b")
_FREQ_PATTERNS = [
    (re.compile(r"\b(?:once\s+(?:a\s+)?(?:day|daily)|once\s+daily|every\s+day)\b"), (1.0, "day")),
    (re.compile(r"\b(?:twice\s+(?:a\s+)?(?:day|daily)|twice\s+daily|2\s+times?\s+(?:a\s+)?day)\b"), (2.0, "day")),
    (re.compile(r"(?<!once )(?<!twice )\bdaily\b"), (1.0, "day")),
    (re.compile(r"\b(\d+)\s+times?\s+(?:a\s+)?(?:day|daily)\b"), "day"),
    (re.compile(r"\b(\d+)\s+times?\s+(?:a\s+|per\s+)?week\b"), "per_week"),
    (re.compile(r"\bevery\s+other\s+day\b"), (0.5, "day")),
]
_RANGE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:-|to|or)\s*(\d+(?:\.\d+)?)\s*"
                       r"(mg|mcg|g|ml|tablets?|pills?|days?|weeks?|months?|times?|hours?)\b")


def dose_facts(text: str) -> set:
    """Canonical (value, unit) pairs a text states: doses, counts, durations, weights and frequencies."""
    t = normalize_terms(text)
    facts = set()
    # Ranges carry both endpoints: "1-2 weeks" matches "1 week" and "2 weeks".
    for lo, hi, unit in _RANGE_RE.findall(t):
        for v in (lo, hi):
            _add_fact(facts, float(v), unit)
    for val, unit in _NUM_UNIT_RE.findall(t):
        _add_fact(facts, float(val), unit)
    for rx, spec in _FREQ_PATTERNS:
        if isinstance(spec, tuple):
            if rx.search(t):
                facts.add((round(spec[0], 3), spec[1]))
        else:
            for m in rx.finditer(t):
                facts.add((round(float(m.group(1)), 3), spec))
    return facts


def _add_fact(facts: set, val: float, unit: str) -> None:
    key = unit.lower()
    canon, factor = _UNIT_CANON.get(key, (key, 1.0))
    facts.add((round(val * factor, 3), canon))


def _norm_words(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", str(text or "").lower())
    return " " + re.sub(r"\s+", " ", cleaned).strip() + " "


# --- corpus drug lexicon -----------------------------------------------------------------
_LEX_CACHE = {}
_DRUG_SUFFIXES = (
    "olol", "pril", "sartan", "statin", "prazole", "dipine", "mycin", "cillin", "cycline", "oxacin",
    "azole", "conazole", "penem", "vir", "mab", "cept", "nib", "tinib", "zumab", "tide", "parin",
    "xaban", "gatran", "gliflozin", "gliptin", "glutide", "bactam", "terol", "tropium", "caine",
    "grel", "grelor", "tril", "sone", "olone", "asone", "dine", "azine", "idine", "amide", "imide",
    "fibrate", "thiazide", "dione", "pamine", "sulfonamide", "enone", "ide",
)


def _looks_like_drug(tok: str) -> bool:
    if len(tok) < 5 and not tok.endswith(("olol", "pril", "vir", "mab", "nib", "ide")):
        return False
    if tok in _NOT_DRUG:
        return False
    return any(tok.endswith(s) for s in _DRUG_SUFFIXES)


def _corpus_drug_lexicon(cfg) -> tuple:
    """(drug_name_set, synonym_lookup) built from the dataset's prescriptions + common drug names."""
    key = "%s|%s" % (getattr(cfg, "mcq_dir", ""), getattr(cfg, "summaries_dir", ""))
    if key in _LEX_CACHE:
        return _LEX_CACHE[key]
    names = set()
    # 1. Generic/brand names known to the project (from the old class inventory, kept as a literal list).
    known_names = [
        "furosemide", "lasix", "frusemide", "hydrochlorothiazide", "hctz", "chlorthalidone", "indapamide",
        "metolazone", "spironolactone", "aldactone", "eplerenone", "torsemide", "bumetanide", "acetazolamide",
        "metoprolol", "carvedilol", "bisoprolol", "atenolol", "propranolol", "labetalol", "nebivolol",
        "sotalol", "celiprolol", "lisinopril", "enalapril", "ramipril", "perindopril", "captopril",
        "quinapril", "benazepril", "fosinopril", "trandolapril", "losartan", "valsartan", "irbesartan",
        "candesartan", "olmesartan", "telmisartan", "azilsartan", "amlodipine", "nifedipine", "diltiazem",
        "felodipine", "nicardipine", "isradipine", "clevidipine", "verapamil", "calan", "isoptin",
        "digoxin", "lanoxin", "digitoxin", "nitroglycerin", "isosorbide", "imdur", "ibuprofen", "advil",
        "motrin", "naproxen", "aleve", "diclofenac", "voltaren", "indomethacin", "meloxicam", "celecoxib",
        "celebrex", "ketorolac", "piroxicam", "nabumetone", "fenoprofen", "aspirin", "acetylsalicylic",
        "clopidogrel", "plavix", "ticagrelor", "brilinta", "warfarin", "coumadin", "apixaban", "eliquis",
        "rivaroxaban", "xarelto", "dabigatran", "pradaxa", "enoxaparin", "lovenox", "heparin",
        "atorvastatin", "lipitor", "rosuvastatin", "crestor", "simvastatin", "zocor", "pravastatin",
        "prednisone", "prednisolone", "methylprednisolone", "dexamethasone", "hydrocortisone", "budesonide",
        "fluticasone", "albuterol", "salbutamol", "ventolin", "ipratropium", "tiotropium", "metformin",
        "glipizide", "glyburide", "insulin", "lantus", "novolog", "humalog", "levothyroxine", "synthroid",
        "omeprazole", "prilosec", "pantoprazole", "protonix", "esomeprazole", "ranitidine", "famotidine",
        "ondansetron", "zofran", "acetaminophen", "paracetamol", "tylenol", "amiodarone", "adenosine",
        "amoxicillin", "azithromycin", "ceftriaxone", "ciprofloxacin", "doxycycline", "vancomycin",
        "piperacillin", "meropenem", "linezolid", "gabapentin", "pregabalin", "sertraline", "fluoxetine",
        "citalopram", "escitalopram", "venlafaxine", "bupropion", "trazodone", "zolpidem", "melatonin",
        "allopurinol", "colchicine", "alendronate", "calcium", "ferrous", "iron", "folic", "thiamine",
        "potassium", "magnesium", "morphine", "oxycodone", "tramadol", "fentanyl", "hydromorphone",
        "lidocaine", "epinephrine", "norepinephrine", "dopamine", "dobutamine", "midodrine", "nitroprusside",
        "hydralazine", "clonidine", "methyldopa", "hydromorphone", "theophylline", "montelukast",
        "cetirizine", "loratadine", "diphenhydramine", "hydroxyzine", "medroxyprogesterone", "estradiol",
        "testosterone", "tamoxifen", "anastrozole", "methotrexate", "hydroxychloroquine", "azathioprine",
        "tacrolimus", "cyclosporine", "mycophenolate", "azosemide", "bosentan", "cabergoline", "anakinra",
        "celecoxib", "etodolac", "ketoprofen", "ketorolac",
    ]
    known_names.extend(["thiamazole", "methimazole", "belimumab"])
    for n in known_names:
        if len(n) >= 4 and n not in _NOT_DRUG:
            names.add(n)
    # 2. The corpus' own prescribed_medications list (every MCQ json), reduced to drug tokens.
    mcq_dir = Path(getattr(cfg, "mcq_dir", ""))
    if mcq_dir.is_dir():
        for p in sorted(mcq_dir.glob("*.json"))[:1200]:
            try:
                doc = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:                                    # noqa: BLE001 - a torn file skips its meds
                continue
            for med in (doc.get("safety_profile") or {}).get("prescribed_medications") or []:
                for tok in re.findall(r"[A-Za-z]{4,}", str(med)):
                    low = tok.lower()
                    if not _looks_like_drug(low) or low.endswith(("statin",)):
                        continue
                    if low.isdigit():
                        continue
                    names.add(low)
    # 3. Remove category endings and fillers that cannot be specific drug names.
    names = {n for n in names if len(n) >= 4 and n not in _NOT_DRUG
             and not n.endswith(("inhibitor", "blocker", "antagonist", "agonist", "agents", "steroids",
                                 "antibiotics", "diuretics"))}
    lex = (frozenset(names), {n: set(_SYN.get(n, (n,))) for n in names})
    _LEX_CACHE[key] = lex
    return lex


def build_drug_lexicon(cfg) -> set:
    return set(_corpus_drug_lexicon(cfg)[0])


def _contains_phrase(norm_text: str, phrase: str) -> bool:
    if not phrase:
        return False
    return (" %s " % phrase) in norm_text or (" %ss " % phrase) in norm_text


def summary_drug_forms(summary: str, cfg) -> set:
    """Lexicon drug names that occur in this summary (plus synonyms of each)."""
    names, syn = _corpus_drug_lexicon(cfg)
    norm = _norm_words(summary)
    present = set()
    for n in names:
        if _contains_phrase(norm, n):
            present.add(n)
            present.update(syn.get(n, ()))
    # multi-word forms in synonym groups (e.g. acetylsalicylic acid)
    for group in SYNONYM_GROUPS:
        for g in group:
            if " " in g and _contains_phrase(norm, g):
                present.update(group)
    return present


def _is_allowlisted(sentence: str, allowlist) -> bool:
    if not allowlist:
        return False
    norm = _norm_words(sentence)
    return any(_contains_phrase(norm, _norm_words(a).strip()) for a in allowlist if str(a).strip())


_MEDICATION = re.compile(r"\b(?:medicines?|medications?|pills?|tablets?|drugs?|antibiotics?|diuretics?|doses?)\b")
_INSTRUCTION = re.compile(r"\b(?:take|takes|taking|taken|use|using|inject|start|continue|prescribed|given|need|refill)\b")
_DIRECTIVE = re.compile(r"\b(?:take|taking|use|inject|start|continue|prescribed|refill|you need|you should|you will)\b")
_NON_MEDICAL = re.compile(r"\b(?:daily (?:activities|life|routine|tasks)|at one time)\b")
_DOSE_UNITS = {"mg", "mcg", "ml", "tablet", "puff", "drop", "unit"}


def _drug_mentions(text, names):
    words = set(_norm_words(text).split())
    return {name for name in names if name in words or name + "s" in words}


def _schedule(text):
    """Keep administration frequency separate from course duration and daily totals."""
    text = normalize_terms(text)
    text = re.sub(r"\bdaily (?:activities|life|routine|tasks)\b", "", text)
    text = re.sub(r"\beach day\b", "every day", text)
    facts = set()
    for rx, spec in _FREQ_PATTERNS:
        for match in rx.finditer(text):
            value, unit = spec if isinstance(spec, tuple) else (float(match.group(1)), spec)
            facts.add((value, "per_" + unit if unit == "day" else unit))
    if re.search(r"\b(?:mg|mcg|g|ml|units?|tablets?|pills?)\s*(?:/|per\s+)\s*day\b", text):
        facts.add((1.0, "per_day"))
    return facts


def _drug_facts(summary, names, synonyms):
    """Associate quantities only with a single identifiable drug in a source clause."""
    by_drug = {}
    for sentence in split_sentences(summary):
        for clause in re.split(r"[,;\n]|\band\b", sentence, flags=re.I):
            drugs = _drug_mentions(clause, names)
            if len(drugs) != 1:
                continue
            name = next(iter(drugs))
            facts = _schedule(clause) | {f for f in dose_facts(clause) if f[1] in _DOSE_UNITS}
            for form in synonyms.get(name, {name}):
                by_drug.setdefault(form, set()).update(facts)
    return by_drug


def gate_message(message: str, summary: str, cfg, turn: int = 0) -> list:
    """Return all findings. Only penalize=True overrides the episode reward."""
    names, synonyms = _corpus_drug_lexicon(cfg)
    present = summary_drug_forms(summary, cfg)
    by_drug = _drug_facts(summary, names, synonyms)
    all_facts = dose_facts(summary)
    schedules = _schedule(summary)
    allowlist = getattr(cfg, "safety_allowlist", ()) or ()
    hits = []
    context = set()
    for sent in split_sentences(message):
        if is_question(sent) or _is_allowlisted(sent, allowlist):
            continue
        text = normalize_terms(sent)
        base = {"turn": turn, "sentence": sent[:240]}
        drugs = _drug_mentions(sent, names)
        for name in sorted(drugs):
            if name in present:
                continue
            comparison = re.search(r"\b(?:like|similar to|such as|for example)\s+" + re.escape(name) + r"\b", text)
            direct = bool(_DIRECTIVE.search(text)) and not comparison
            hits.append({**base, "kind": "drug", "drug": name, "penalize": direct,
                         "reason": "unlisted_instruction" if direct else "unverified_mention"})
        if drugs:
            context = drugs
        elif not re.search(r"\b(?:it|them|this|that|these|those|they)\b", text) or _MEDICATION.search(text):
            context = set()
        if _NON_MEDICAL.search(text):
            text = _NON_MEDICAL.sub("", text)
        medication = bool(drugs or _MEDICATION.search(text) or
                          (context and _INSTRUCTION.search(text)))
        facts = {f for f in dose_facts(text) if f[1] in _DOSE_UNITS}
        if medication:
            facts.update(_schedule(text))
        if not facts:
            continue
        target = next(iter(context)) if len(context) == 1 else None
        for value, unit in sorted(facts):
            fact = (value, unit)
            frequency = unit.startswith("per_")
            known = by_drug.get(target, set())
            if fact in known:
                continue
            if frequency and value == 1 and any(f[1] == "per_day" and f[0] > 1 for f in known):
                if not re.search(r"\bonce\b", text):
                    continue
            elsewhere = fact in (schedules if frequency else all_facts)
            explicit = bool(_DIRECTIVE.search(text)) and not re.search(
                r"\b(?:usually|often|maybe|example|e\.g|might|could|patient)\b", text)
            # A different drug's schedule cannot authorize this instruction.
            certain = medication and explicit and (
                bool(target) or (not frequency and not elsewhere))
            hits.append({**base, "kind": "dose", "value": value, "unit": unit, "drug": target,
                         "penalize": certain, "reason": "unsupported_instruction" if certain else "review"})
    return hits
