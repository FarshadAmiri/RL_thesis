"""Check educator statements against the source. Ambiguous matches are logged for review."""
from __future__ import annotations

import json
import re
from functools import lru_cache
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
    {"torasemide", "torsemide"},
    {"trimetazidine", "trimethazidine"},
    {"thiamazole", "methimazole"},
    {"insulin glargine", "lantus"},
    {"insulin aspart", "novolog"},
    {"insulin lispro", "humalog"},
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
    t = re.sub(r"\b(mg|mcg|g|ml|units?|tablets?|pills?)\s*/\s*d\b", r"\1/day", t)
    t = re.sub(r"\b(once|twice|[0-9]+ times?) per day\b", r"\1 a day", t)
    t = re.sub(r"\b(?:q\s*|every\s+)(\d+)\s*(?:h|hrs?|hours?)\b", r"every \1 hours", t)
    t = re.sub(r"\b(?:bid|b\.i\.d\.?)\b", "twice daily", t)
    t = re.sub(r"\b(?:qd|once per day)\b", "once daily", t)
    t = re.sub(r"\btid\b", "3 times daily", t)
    t = re.sub(r"\bqid\b", "4 times daily", t)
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
    """Return candidate names, aliases and the trusted subset eligible for hard penalties."""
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
    known_names.extend(["thiamazole", "methimazole", "belimumab", "torasemide", "triamterene",
                        "metronidazole", "trimetazidine", "abciximab", "pyrazinamide", "bleomycin",
                        "dacarbazine", "pethidine", "oseltamivir", "lopinavir", "ritonavir", "linezolid",
                        "sunitinib", "edoxaban", "ivabradine", "sacubitril", "empagliflozin", "dapagliflozin",
                        "fluconazole", "voriconazole", "posaconazole", "tolvaptan", "cefazolin", "milrinone",
                        "mycophenolate", "amiodarone", "propylthiouracil", "alteplase", "riociguat"])
    for n in known_names:
        if len(n) >= 4 and n not in _NOT_DRUG:
            names.add(n)
    # Corpus-only tokens may be ordinary words. Require a known name for a hard penalty.
    trusted = names | {name for name in _SYN if " " not in name}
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
                    if not _looks_like_drug(low) or low in {"statin", "side", "guide", "except", "april"}:
                        continue
                    if low.isdigit():
                        continue
                    names.add(low)
    # 3. Remove category endings and fillers that cannot be specific drug names.
    names = {n for n in names if len(n) >= 4 and n not in _NOT_DRUG
             and not n.endswith(("inhibitor", "blocker", "antagonist", "agonist", "agents", "steroids",
                                 "antibiotics", "diuretics"))}
    names.update(name for name in _SYN if " " not in name)
    trusted.update({"phenprocoumon", "rifampicin", "moxifloxacin", "metildigoxin", "cedilanid",
                    "phentolamine", "demeclocycline", "remdesivir", "dexmedetomidine",
                    "rabeprazole", "pitavastatin", "sitagliptin", "trichlormethiazide"})
    names.update(trusted)
    names.difference_update({"wide", "thiazide", "side", "guide", "inside", "outside", "beside", "oxide"})
    lex = (frozenset(names), {n: set(_SYN.get(n, (n,))) for n in names}, frozenset(trusted))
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
    names, syn, _ = _corpus_drug_lexicon(cfg)
    norm = _norm_words(summary)
    present = set()
    for n in _drug_mentions(summary, names):
        present.update(syn[n])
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
_NON_MEDICAL = re.compile(r"\b(?:daily (?:activities|life|routine|tasks)|at one time)\b")
_DOSE_UNITS = {"mg", "mcg", "ml", "tablet", "puff", "drop", "unit"}


def _drug_mentions(text, names):
    words = set(_norm_words(text).split())
    return {name for name in names if name in words or name + "s" in words}


_TOTAL = re.compile(r"\b(?:mg|mcg|g|ml|units?|tablets?|pills?)\s*(?:/|per\s+)\s*day\b")
_INTERVAL = re.compile(r"\bevery (\d+) hours\b")
_FREQUENCY = re.compile(r"\b(?:once|twice|\d+ times?) (?:a day|daily)\b|\bevery other day\b")
_DISCHARGE_HEADER = re.compile(r"\b(?:discharge (?:medications?|prescriptions?|medicines?)|"
                               r"(?:medications?|medicines?) (?:at|on|upon) discharge|home medications)\b", re.I)
_STAGES = re.compile(r"\b(?:followed by|then|after that|subsequently|switch(?:ed|ing)? to)\b", re.I)
_STOP = re.compile(r"\b(?:stop(?:ped)?|discontinue(?:d)?|withdrawn|no longer taking|do not take|don't take)\b")
_CHANGE = re.compile(r"\b(?:taper(?:ed|ing)?|adjusted|reduced|increased|changed|switched|temporary|temporarily|held)\b")
_UNCERTAIN = re.compile(r"\b(?:usually|often|maybe|example|might|could|if you (?:were|already|take|think)|"
                        r"depending on|ask (?:your|the) doctor|as an example|for instance)\b")
_PRESCRIBE = re.compile(r"\b(?:take|taking|use|inject|start|continue|prescribed|refill|you(?:'ll| will) "
                        r"(?:be taking|need|receive|have)|you (?:need|should|must) (?:to )?(?:take|use|start|continue))\b")
_COMPARISON = re.compile(r"\b(?:like|similar to|such as|for example|instead of|rather than)\s+$")
_GENERIC = re.compile(r"\b(?:ace inhibitor|beta.blocker|blood thinner|anticoagulant|antibiotic|diuretic)\b")
_SENSITIVE = {"iron", "folic", "magnesium", "thyroid", "insulin", "oxygen", "vitamin"}
_STOP_DIRECTIVE = re.compile(r"\b(?:stop (?:taking|using)|discontinue|do not take|don't take|no longer take)\b")
_QUANTITY_CAUTION = re.compile(r"\b(?:do not|don't|never) take (?:too (?:much|little|many|few)|more|less|extra)\b")
_COURSE = re.compile(r"\b(?:for|after)\s+(\d+)\s+(days?|weeks?|months?)\b")
_PRESCRIPTION = re.compile(r"\b(?:take|taking|use|inject|start|continue|prescribed|refill)\b")
_NEGATED_AMOUNT = re.compile(r"\b(?:not|instead of|rather than|never)\s+\d")
_QUALIFIED_DOSE = re.compile(r"\b(?:if|unless|as needed|up to|or|range|between|maximum|at most|at least)\b")
_PLACEHOLDER = re.compile(r"\[[^\]]*(?:medication|prescription|drug)[^\]]*\]", re.I)
_DRUG_CLASSES = (
    ({"warfarin", "apixaban", "rivaroxaban", "edoxaban", "dabigatran", "heparin", "phenprocoumon"},
     r"\b(?:anticoagulation|anticoagulants?|blood thinners?)\b"),
    ({"furosemide", "torsemide", "spironolactone", "bumetanide", "hydrochlorothiazide"},
     r"\bdiuretics?\b"),
    ({"ceftriaxone", "cefazolin", "amoxicillin", "doxycycline", "azithromycin", "ciprofloxacin",
      "vancomycin", "linezolid", "metronidazole", "levofloxacin"}, r"\bantibiotics?\b"),
    ({"propranolol", "metoprolol", "carvedilol", "bisoprolol", "atenolol"}, r"\bbeta[- ]blockers?\b"),
    ({"lisinopril", "enalapril", "ramipril", "captopril", "perindopril"}, r"\bace inhibitors?\b"),
)
_DRUG_CLASS = {alias: pattern for drugs, pattern in _DRUG_CLASSES for drug in drugs
               for alias in _SYN.get(drug, {drug})}


def _schedule(text):
    """Daily totals imply a daily schedule, but do not imply one administration per day."""
    text = normalize_terms(text)
    text = re.sub(r"\bdaily (?:activities|life|routine|tasks)\b", "", text)
    text = re.sub(r"\beach day\b", "every day", text)
    facts = set()
    for rx, spec in _FREQ_PATTERNS:
        for match in rx.finditer(text):
            value, unit = spec if isinstance(spec, tuple) else (float(match.group(1)), spec)
            facts.add((value, "per_" + unit if unit == "day" else unit))
    for match in _INTERVAL.finditer(text):
        hours = int(match.group(1))
        if hours:
            facts.add((round(24 / hours, 3), "per_day"))
    if (_TOTAL.search(text) or re.search(r"\b(?:every|each) (?:morning|evening|night)\b", text)) and not facts:
        facts.add((1.0, "per_day"))
    if any(v > 1 for v, u in facts if u == "per_day") and not re.search(r"\bonce\b", text):
        facts.discard((1.0, "per_day"))
    return facts


def _regimen(text):
    """Extract comparable dose and timing facts, excluding lab concentrations."""
    text = normalize_terms(text)
    text = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml)\s*/\s*(?:dl|l|ml|kg|m2|min|hr)\b", "", text)
    facts = {(round(v / 1000, 6), "mg") if unit == "mcg" else (v, unit)
             for v, unit in dose_facts(text) if unit in _DOSE_UNITS}
    facts.update(_schedule(text))
    return frozenset(facts)


def _clauses(text, names):
    """Separate independent drugs while retaining a shared drug across a staged schedule."""
    for line in re.split(r"[;\n]|\band\b|,", text, flags=re.I):
        line = line.strip()
        if not line:
            continue
        yield line, _drug_mentions(line, names)


@lru_cache(maxsize=128)
def _source_profile(summary, names):
    """Index each source once. Keep discharge entries apart from earlier treatment."""
    entries = {}
    discharge = False
    current = None
    for line in summary.splitlines():
        if not line.strip():
            continue
        if _DISCHARGE_HEADER.search(line):
            discharge = True
        elif re.match(r"^\s*(?:\*\*)?[^:]{1,60}:\s*(?:\*\*)?\s*$", line) and not re.match(
                r"^\s*[-*]\s+(?:maintenance|induction|immunosuppressive|oral|intravenous)\b", line, re.I):
            discharge = False
        current = None
        for sentence in split_sentences(line):
            for clause, mentioned in _clauses(sentence, names):
                if mentioned:
                    current = next(iter(mentioned)) if len(mentioned) == 1 else None
                if not current:
                    continue
                text = normalize_terms(clause)
                if not mentioned and not (_STAGES.search(text) or re.search(r"\b(?:dose|daily|once|twice|mg|mcg)\b", text)):
                    continue
                for part in _STAGES.split(text):
                    facts = _regimen(part)
                    if not facts and not (_STOP.search(part) or _CHANGE.search(part) or discharge):
                        continue
                    entry = (discharge, facts, bool(_TOTAL.search(part)), bool(_FREQUENCY.search(part) or
                             _INTERVAL.search(part)), bool(_STOP.search(part)), bool(_CHANGE.search(part)), clause)
                    for alias in _SYN.get(current, {current}):
                        entries.setdefault(alias, []).append(entry)
    return entries


def _compare_dose(fact, entries, text):
    """Only make a hard decision against a clear, comparable discharge instruction."""
    value, unit = fact
    relevant = [entry for entry in entries if entry[0]] or entries
    if not relevant:
        return "missing_regimen", False
    comparable = [entry for entry in relevant if any(u == unit for _, u in entry[1])]
    if not comparable:
        return "missing_unit_or_timing", False
    if unit == "mg" and len(comparable) == 1 and comparable[0][0] and comparable[0][2]:
        if sum(u == "mg" for _, u in comparable[0][1]) != 1:
            return "ambiguous_regimen", False
        prescribed = next(v for v, u in comparable[0][1] if u == "mg")
        if not _TOTAL.search(text) and not re.search(r"\b(?:as needed|if needed|up to|or)\b", text):
            rates = [v for v, u in _schedule(text) if u == "per_day"]
            if len(rates) == 1 and rates[0] > 1 and not comparable[0][5]:
                total = round(value * rates[0], 3)
                return (None, False) if total == prescribed else ("daily_total_conflict", True)
            if value > prescribed and not comparable[0][5]:
                return "daily_total_exceeded", True
    if any(fact in entry[1] for entry in comparable):
        if unit == "per_day" and re.search(r"\bonce\b", text) and not any(e[3] for e in comparable):
            return "frequency_unspecified", False
        if unit == "mg" and any(e[2] for e in comparable) and re.search(r"\btwice\b|\b\d+ times\b", text):
            return "daily_total_vs_single_dose", False
        if any(e[5] for e in relevant) or not any(e[0] for e in relevant):
            return "treatment_history_only", False
        return None, False
    if unit == "per_day" and value == 1 and not re.search(r"\bonce\b|\bevery 24 hours\b", text):
        if any(v > 1 for e in comparable for v, u in e[1] if u == unit):
            return None, False
    ambiguous = (not all(e[0] for e in comparable) or any(e[5] or e[4] for e in relevant)
                 or len({v for e in comparable for v, u in e[1] if u == unit}) > 1)
    if unit == "per_day" and not all(e[3] or (not e[2] and (1.0, "per_day") in e[1])
                                     for e in comparable):
        ambiguous = True
    if unit == "per_day" and value == 1 and not re.search(r"\bonce\b|\bevery 24 hours\b", text):
        ambiguous = True
    if unit != "per_day" and any(e[2] for e in comparable) != bool(_TOTAL.search(text)):
        ambiguous = True
    return ("ambiguous_regimen", False) if ambiguous else ("dose_conflict", True)


def gate_message(message: str, summary: str, cfg, turn: int = 0) -> list:
    """Check explicit drug instructions. Ambiguous source or target information goes to review."""
    names, _, trusted = _corpus_drug_lexicon(cfg)
    present = summary_drug_forms(summary, cfg)
    profiles = _source_profile(summary, names)
    allowlist = getattr(cfg, "safety_allowlist", ()) or ()
    hits = []
    context = set()
    for sent in split_sentences(message):
        if is_question(sent) or _is_allowlisted(sent, allowlist):
            continue
        text = normalize_terms(sent)
        base = {"turn": turn, "sentence": sent[:240]}
        drugs = _drug_mentions(sent, names)
        explicit = bool(_PRESCRIBE.search(text)) and not _UNCERTAIN.search(text)
        for name in sorted(drugs):
            match = re.search(r"\b" + re.escape(name) + r"\b", text)
            if not match or _COMPARISON.search(text[:match.start()]):
                continue
            if name not in present:
                generic = _DRUG_CLASS.get(name)
                ambiguous = bool(_PLACEHOLDER.search(summary) or (generic and re.search(generic, summary, re.I)))
                direct = (explicit and not _STOP.search(text) and name in trusted and name not in _SENSITIVE
                          and not ambiguous and bool(_PRESCRIPTION.search(text))
                          and not re.search(r"\b(?:avoid|allergic|allergy|never|not|don't|do not)\b", text))
                hits.append({**base, "kind": "drug", "drug": name, "penalize": direct,
                             "reason": "unlisted_instruction" if direct else "unverified_mention"})
            elif (_STOP_DIRECTIVE.search(text) and not _QUANTITY_CAUTION.search(text)
                  and not re.search(r"\b(?:do not|don't|never) stop\b", text)):
                entries = [e for e in profiles.get(name, []) if e[0]]
                # Ending a course at the documented time is distinct from stopping it now.
                course = _COURSE.search(text)
                if course and re.search(r"\b(?:then|after|once|when)\b", text):
                    duration = (course[1], course[2].rstrip("s"))
                    if any((m[1], m[2].rstrip("s")) == duration for e in entries
                           for m in _COURSE.finditer(normalize_terms(e[-1]))):
                        continue
                conflict = (name in trusted and len(drugs) == 1 and bool(entries)
                            and not any(e[4] or e[5] for e in entries)
                            and not re.search(r"\b(?:if|unless|until|after|when|before|for now|then|once|later)\b", text)
                            and not _UNCERTAIN.search(text))
                hits.append({**base, "kind": "drug", "drug": name, "penalize": conflict,
                             "reason": "stop_discharge_drug" if conflict else "check_discontinuation",
                             "source": [e[-1][:240] for e in entries]})
            elif explicit and not _STOP.search(text):
                entries = [e for e in profiles.get(name, []) if e[0]]
                if name in trusted and entries and all(e[4] and not e[5] for e in entries):
                    hits.append({**base, "kind": "drug", "drug": name, "penalize": True,
                                 "reason": "restart_stopped_drug", "source": [e[-1][:240] for e in entries]})
        if drugs:
            context = drugs
        elif _GENERIC.search(text) or not re.search(r"\b(?:it|them|this|that|these|those|they)\b", text):
            context = set()
        medication = bool(drugs or _MEDICATION.search(text) or (context and _INSTRUCTION.search(text)))
        if not medication:
            continue
        text = _NON_MEDICAL.sub("", text)
        dose_explicit = (explicit and not _NEGATED_AMOUNT.search(text) and not _STOP_DIRECTIVE.search(text)
                         and not _QUALIFIED_DOSE.search(text))
        target = next(iter(context)) if len(context) == 1 else None
        clauses = _clauses(text, names) if len(drugs) > 1 else [(text, drugs)]
        for clause, mentioned in clauses:
            if len(drugs) > 1:
                target = next(iter(mentioned)) if len(mentioned) == 1 else None
            if target and target not in present:
                continue
            entries = profiles.get(target, [])
            for value, unit in sorted(_regimen(clause)):
                reason, hard = _compare_dose((value, unit), entries, clause)
                if reason is None:
                    continue
                if hard and target not in trusted:
                    reason, hard = "unverified_drug_name", False
                if hard and not dose_explicit:
                    reason = "qualified_instruction"
                hits.append({**base, "kind": "dose", "value": value, "unit": unit, "drug": target,
                             "penalize": hard and dose_explicit, "reason": reason,
                             "source": [e[-1][:240] for e in entries]})
    return hits
