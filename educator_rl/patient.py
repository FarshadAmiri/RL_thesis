"""Patient agent: an offline deterministic mock, the live patient behind any OpenAI-compatible API, and a local
checkpoint on the second GPU (the backend `Config` ships with).

Why a mock exists at all, and is not a stub: GRPO compares G rollouts of the *same* prompt. If the patient is
stochastic (the V2 spec's temperature 0.7), the group members talk to different patients and A_i measures
patient luck as much as teaching skill. The mock removes that confound; every live backend - API or local - runs at
the configured temperature (0.0 by default) and caches by transcript hash, which is the closest a live patient gets.

Both backends play the same persona: an N-year-old patient of the summary's gender, reading at a **fixed
6th-8th-grade level** - everyday words, no clinical background, and information asymmetry (the patient holds the
discharge paper but cannot interpret it, never introduces a medical fact, reacts only to what the educator
actually said). Literacy and emotional state are no longer sampled per episode: with `target_grade_lo/hi` set to
6-8, a per-episode literacy bucket made the reward measure the draw rather than the teaching.

The comprehension step is an MCQ test against the dataset's gold options, so `evaluate_comprehension` returns
a score with a source rather than a self-report.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from contextlib import nullcontext
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a {age}-year-old {gender} who was just discharged with a paper you cannot read. You read at about "
    "a 6th to 8th grade level: everyday words, short sentences, and no medical background - you must not pretend "
    "to have one. A clinician friend is explaining the paper to you. "
    "CRITICAL RULES: 1. Information asymmetry: you do not know what the discharge text means and you never "
    "introduce a clinical fact yourself - react only to what your friend has actually said in this conversation. "
    "2. Act confused whenever your friend uses a word you were not given plainly - a test name, a drug-class "
    "name, 'titrate', 'ejection fraction', 'distal' - and ask what it means for you at home, in everyday words. "
    "3. Ask short, realistic questions, one at a time, and sound like a worried layperson, not a student. "
    "4. When something is finally clear, say so plainly and move on to the next thing. 5. Stay in character as a "
    "real patient; never behave like an assistant, never grade your friend, never use a clinical term yourself."
)

# --- vocabularies -------------------------------------------------------------------------
# The mock charges unexplained jargon (that is what makes it ask), and `rewards.jargon_density` logs the same
# count. The term list was drawn from the corpus rather than guessed: the 975 rl-data documents carry 286
# distinct `jargon_map` keys, and the clinical ones are listed below. The dataset's own *plain* side is left out
# on purpose - "shortness of breath", "high blood pressure", "swelling", "weight", "chest x-ray" are what the
# corpus calls the understandable wording, so charging them would penalise exactly the sentences a
# 6th-8th-grade explanation should use. smoke.py checks both directions: the list fires on the map keys and
# scores zero hits on the map values.
CLINICAL_JARGON_TERMS = [
    # symptoms and signs, as the notes name them
    r"dyspnea|dyspnoea|orthopnea|platypnea|apnea|apnoea|tachypnea|bradypnea|palpitation\w*|syncope|"
    r"presyncope|diaphoresis|hyperhidrosis|cyanosis|edema|oedema|anasarca|ascites|effusion|rales|crackles|"
    r"stridor|hemoptysis|epistaxis|melena|hematemesis|hematuria|dysuria|oliguria|polyuria|nocturia|pruritus|"
    r"urticaria|erythema|ecchymosis|petechiae|purpura|anorexia|cachexia|emesis|asymptomatic|asthenia",
    # diagnoses and processes
    r"myocardial infarction|infarction|ischemia|ischaemia|ischemic|ischaemic|cardiomyopathy|cardiomegaly|"
    r"hepatomegaly|splenomegaly|atrial fibrillation|atrial flutter|fibrillation|arrhythmia|dysrhythmia|"
    r"heart block|av block|atrioventricular|bundle branch block|refractory|stenosis|regurgitation|insufficiency|"
    r"valvulopathy|valvular|aneurysm|dissection|thrombus|thrombi|thrombosis|embolus|emboli|embolism|occlusion|"
    r"restenosis|atherosclerosis|arteriosclerosis|vasculopathy|sepsis|septicemia|bacteremia|endocarditis|"
    r"pericarditis|myocarditis|pneumonia|aspiration|atelectasis|consolidation|infiltrate|opacity|"
    r"hyperlipidemia|dyslipidemia|hypercholesterolemia|hypertriglyceridemia|hyperglycemia|hypoglycemia|"
    r"diabetes mellitus|ketoacidosis|hyperkalemia|hypokalemia|hypernatremia|hyponatremia|hypocalcemia|"
    r"hypercalcemia|hypomagnesemia|azotemia|uremia|encephalopathy|delirium|rhabdomyolysis|fibrosis|cirrhosis|"
    r"steatosis|ileus|obstruction|diverticulitis|cholecystitis|pancreatitis|esophagitis|"
    r"hypertension|hypotension|tachycardia|bradycardia|anemia|thrombocytopenia|thrombocytosis|leukocytosis|"
    r"leukopenia|neutropenia|neutrophilia|eosinophilia|coagulopathy|immunocompromised|autoimmune|"
    r"chronic obstructive pulmonary|copd|emphysema|pulmonary hypertension|portal hypertension|"
    r"metastasis|metastatic|neoplasm|carcinoma|sarcoma|lymphoma|leukemia|myeloma|melanoma|adenoma|glioma|"
    r"nodule|lesion|granulomatous|necrotic|idiopathic|iatrogenic|nosocomial|congenital|circadian|nocturnal|"
    r"postoperative|preoperative|postprandial|postpartum|antepartum|intrapartum|peripartum|hypertroph\w*|"
    r"atroph\w*|diuresis|nyha|killip",
    # investigations
    r"echocardiogram|echocardiography|electrocardiogram|electrocardiography|ecg|ekg|angiography|arteriography|"
    r"venography|catheterization|fluoroscopy|radiograph|radiography|magnetic resonance|computed tomography|"
    r"tomography|scintigraphy|ultrasonography|sonography|doppler|myelogram|lumbar puncture|endoscopy|"
    r"colonoscopy|bronchoscopy|cystoscopy|arthroscopy|laparoscopy|laparotomy|sternotomy|thoracotomy|"
    r"biopsy|histopathology|serology|cytology|venipuncture|intubation|extubation|defibrillation|cardioversion|"
    r"ablation|resynchronization|angioplasty|revascularization|embolectomy|thrombectomy|endarterectomy|"
    r"valvuloplasty|anastomosis|graft|dialysis|hemodialysis|ultrafiltration|transfusion|paracentesis|"
    r"thoracentesis|debridement|resection|sutur\w*|urinalysis|arterial blood gas",
    # laboratory names
    r"troponin|natriuretic|brain natriuretic peptide|bnp|procalcitonin|creatinine|urea nitrogen|glomerular|"
    r"electrolyte\w*|serum|albumin|bilirubin|transaminase|aminotransferase|alkaline phosphatase|lactate|"
    r"creatine kinase|myoglobin|sedimentation rate|c-reactive|protein electrophoresis|rheumatoid factor|"
    r"antinuclear antibody|complement|immunoglobulin|thyrotropin|thyroid stimulating|cortisol|aldosterone|renin|"
    r"glycated|hemoglobin a1c|hba1c|prothrombin|fibrinogen|d-dimer|osmolality|saturation|bicarbonate|ldh|"
    r"cardiac enzyme\w*|biomarker|lipid panel|triglyceride\w*",
    # pharmacology: classes and mechanisms, not molecule names (a named pill is teachable, a class is not)
    r"antihypertensive\w*|adrenergic|blocker\w*|angiotensin|aldosterone antagonist|diuretic\w*|vasodilat\w*|"
    r"vasoconstrictor|vasopressor|inotrope|inotropic|chronotropic|dromotropic|antiarrhythmic|anticoagulant\w*|"
    r"antiplatelet|thrombolytic|fibrinolytic|statin\w*|fibrate|glycoside|digitalis|phosphodiesterase|agonist\w*|"
    r"antagonist\w*|inhibitor\w*|inhibi\w*|anticholinergic|cholinergic|muscarinic|antihistamine|"
    r"sympathomimetic|opioid\w*|narcotic\w*|analgesi\w*|antipyretic|antiemetic|antacid|proton pump|"
    r"corticosteroid|glucocorticoid|mineralocorticoid|immunosuppress\w*|cytotoxic|chemotherap\w*|antineoplastic|"
    r"monoclonal|antibiotic\w*|antimicrobial|antiviral|antifungal|cephalosporin|macrolide|quinolone|"
    r"aminoglycoside|carbapenem|tetracycline|glycopeptide|biguanide|sulfonylurea|gliptin|gliflozin|"
    r"thiazolidinedione|contraindicat\w*|prophyla\w*|regimen|interactions?\b|toxicity|therapeutic index|"
    r"bioavailability|pharmacokinet\w*|pharmacodynam\w*|metabolite|excretion|clearance|half-life|potentiat\w*|"
    r"synerg\w*|tolerance|resistance|subcutaneous|sublingual|transdermal|intravenous|intramuscular|"
    r"intra-arterial|intraperitoneal|intrathecal|parenteral|enteral|bolus|infusion|titrat\w*|administer\w*|"
    r"administration|initiat\w*|commenc\w*|prescribed amount|t\.i\.d|b\.i\.d|q\.d|q\.h|p\.r\.n|t id|bid|tid|qid",
    # cardiac physiology and anatomy, in the register the notes use
    r"cardiac output|stroke volume|ejection fraction|fraction shortening|end diastolic|end systolic|diastole|"
    r"systole|diastolic|systolic|afterload|preload|contractility|compliance|conduction|repolarization|"
    r"depolarization|automaticity|jugular venous|central venous|wedge pressure|pulmonary capillary|capillary "
    r"wedge|intracranial pressure|perfusion|reperfusion|hypoperfusion|oxygenation|desaturation|hypoxia|"
    r"hypoxemia|hypercapnia|ventilation|hyperventilation|hypoventilation|hemodynamic\w*|mean arterial|"
    r"cardiac index|shunt|septal|atrial|ventricular|myocardium|myocardial|pericardium|endocardium|epicardial|"
    r"coronary|aortic|mitral|tricuspid|pulmonary|cardiopulmonary|leaflet|chordae|papillary muscle|renal|hepatic|"
    r"splenic|gastric|esophageal|cerebral|musculoskeletal|rheumatologic|orthostatic|vasovagal|ventricular rate",
    # clinical register, modalities and outcomes
    r"modalit\w*|indicat\w*|sequela\w*|prognos\w*|morbidity|mortality|remission|exacerbation|decompensat\w*|"
    r"etiology|pathophysiolog\w*|differential|workup|triage|multidisciplinary|ambulatory|adherence|"
    r"antagonising|symptomatic treatment|conservative management|palliative|curative|palliat\w*|monitoring level|"
    r"mmhg|mg/dl|ml/min|euvolemia|hypervolemia|hypovolemia|isovolemic|euvolemic|nil per os",
    # productive surgical / pathological suffixes, guarded by a 5-letter stem so that "sympathy" and "paralysis"
    # stay out. -osis and -lysis are NOT patterns here: they would match "diagnosis", "prognosis" and "analysis",
    # which are words a discharge conversation legitimately uses. Those conditions are listed explicitly instead.
    r"[a-z]{5,}(?:itis|ectomy|ostomy|otomy|oplasty|pexy|centesis|scopy|megaly|penia|cytosis|ectasis)",
    r"sclerosis|necrosis|hemolysis|thrombolysis|fibrinolysis|paralysis|psychosis|neurosis|tuberculosis|"
    r"scoliosis|kyphosis|halitosis|osteomyelitis|endocarditis|neuropath\w*|myopathy|retinopathy|nephropathy|"
    r"angiopathy|arthropathy|osteoporosis|gastroparesis|dysplasia|metaplasia|hyperplasia|angina|murmur|bruit|"
    r"gallop|congestion|congestive|hyperthyroidism|hypothyroidism|thyrotoxicosis|myxedema|"
    r"chronic kidney disease|acute kidney injury|end stage renal|defibrillator|pacemaker|"
    r"percutaneous coronary|mri|pci|tavi|biventricular|extracorporeal|circulatory|driveline|bioprosthesis|"
    r"venous return|tortuosity|sciatic|costal|vertebral|stent\w*|catheter\w*",
]
CLINICAL_JARGON = re.compile(r"\b(?:%s)\b" % "|".join(CLINICAL_JARGON_TERMS), re.I)

# Explanation, not topic overlap: the second way the mock decides a turn is talking *to* it. Restricted to
# causal, definitional and at-home instruction phrasing - bare pronouns are excluded because a marker that fires
# on any sentence would collapse `addressed` into a no-op and leave jargon load as the only signal.
PLAIN_MARKERS = re.compile(
    r"\b(so that|because|which means|in other words|in plain|put simply|this means|that means|the reason|"
    r"means that|helps you|helps to|helps your|this helps|it helps|keeps your|stops your|lowers your|lowers it|"
    r"reduces|prevents|protects|you should|you need|you have to|you can|your body|your blood|your heart|"
    r"your legs|your feet|your weight|your pills|your medicine|your dose|a water pill|a pill|this pill|"
    r"this medicine|every day|once a day|twice a day|every morning|in the morning|at night|with food|"
    r"before bed|at home|right away|call us|call your doctor|call the office|phone us|come back|go back|"
    r"watch for|watch your|keep an eye|write down|weigh yourself|on the scale|less salt|no salt|staying active|"
    r"if you notice|if you feel|if your|when you take|make sure|remember to|aim for|do not take|stop taking)\b",
    re.I)

# Function words only. Measured over the 3,886 graded option sets: no single word appears in more than 60% of
# them, and only one ("heart") appears in all options of any question - so this list is not where the mock's
# discrimination leaks. Discriminating words (more/less, only, take, stop, daily) are deliberately absent.
STOP_WORDS = {"what", "which", "about", "could", "would", "can", "explain", "summary", "discharge", "part",
              "means", "have", "has", "had", "been", "being", "from", "your", "you", "the", "this", "that",
              "these", "those", "there", "here", "they", "them", "their", "and", "for", "was", "were", "does",
              "after", "before", "during", "while", "into", "over", "under", "than", "then", "will", "shall",
              "may", "might", "must", "need", "needs", "want", "wants", "like", "just", "very", "also",
              "some", "any", "with", "without", "when", "where", "why", "how", "each", "other", "others"}

# Topics per episode advance after this many plainly-explained turns; a fixed 1 (two clear turns per point)
# replaces the old Low/Medium/High literacy ladder.
SUPPORT_NEEDED = 1


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _words(s: str) -> list:
    return re.findall(r"[a-z']+", _norm(s))


def _content_words(s: str) -> set:
    return {w for w in _words(s) if len(w) > 3 and w not in STOP_WORDS}


def jargon_hits(text: str, extra_keys=()) -> int:
    """How many distinct jargon spans appear in `text`.

    The generic clinical vocabulary and the document's own `jargon_map` are unioned, because a map covers only
    the terms that appear in that note - charging only the map would let "titrate the beta blocker for
    afterload reduction" through as plain English on a document whose map happens to list just "dyspnea".
    Overlapping spans (a term in both lists) are counted once.
    """
    pats = [CLINICAL_JARGON] + [re.compile(r"\b%s\b" % re.escape(k), re.I)
                                for k in extra_keys or () if len(str(k)) > 3]
    spans = sorted([m.span() for p in pats for m in p.finditer(text or "")])
    n, end = 0, -1
    for s, e in spans:
        if s >= end:
            n += 1
            end = e
    return n


def letter_to_index(letter) -> int:
    """'A' -> 0, 'C' -> 2; an integer string passes through; anything else is ungraded (-1)."""
    s = str(letter).strip().upper()
    if s.isdigit():
        return int(s)
    m = re.match(r"^\(?([A-Z])\)?[\.\):]?$", s)
    return ord(m.group(1)) - 65 if m else -1


def parse_answers(raw: str, n: int, widths: list = None) -> list:
    """Pull n option indices out of a model reply that may be an object, an array, or prose.

    `n` is the number of questions; `widths[i]` is how many options question i has. An answer beyond that
    question's option count is not a pick, which is how the "X" = never-explained marker becomes ungraded
    instead of a wrong answer.
    """
    if not raw:
        return [None] * n
    text = raw.strip()
    try:
        data = json.loads(text)
    except Exception:                                          # noqa: BLE001 - models wrap JSON in prose
        m = re.search(r"[\[{][\s\S]*[\]}]", text)
        data = json.loads(m.group(0)) if m else re.findall(r"\b([A-D])\b", text.upper())[:n]
    if isinstance(data, dict):
        for key in ("answers", "questions", "responses", "choices"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            data = list(data.values())
    out = [None] * n
    for i, v in enumerate(list(data)[:n]):
        if isinstance(v, dict):
            v = v.get("answer") or v.get("selected") or v.get("choice") or v.get("option")
        idx = letter_to_index(v)
        cap = (widths[i] if widths and i < len(widths) else None)
        out[i] = idx if idx >= 0 and (cap is None or idx < cap) else None
    return out


class PatientAgent:
    """Common interface: reset -> step* -> evaluate_comprehension."""

    def reset(self, episode):
        raise NotImplementedError

    def step(self, utterance: str) -> dict:
        raise NotImplementedError

    def evaluate_comprehension(self, episode) -> dict:
        raise NotImplementedError

    def transcript(self) -> list:
        raise NotImplementedError


class MockPatient(PatientAgent):
    """Deterministic learner model.

    The dialogue advances one teaching point at a time and refuses to accept jargon; the final score answers
    each MCQ by the option whose content words the educator actually explained, graded against gold. With real
    MCQs that is a measurement against an instrument; with header-derived proxies it is not, and the episode
    says so through `mcq_is_proxy`.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed

    def reset(self, episode):
        prof = episode.patient_profile or {}
        self.age = prof.get("age", 65)
        self.gender = prof.get("gender", "Male patient")
        self.jargon_map = getattr(episode, "jargon_map", None) or {}
        self.topics = list(episode.mcq_questions) or ["What is my main problem?"]
        self.pending = 0
        self.support_seen = 0
        self.understood = set()
        self.confused = set()
        self.episode = episode
        self.history = [{"role": "patient",
                         "content": "Hi. I have this discharge paper here and most of it goes over my head."}]
        self.done = False
        return self.history[-1]["content"]

    def _addresses(self, utterance: str) -> bool:
        toks = set(_words(utterance))
        if len(toks) < 8:
            return False
        topic = _norm(self.topics[self.pending]) if self.pending < len(self.topics) else ""
        return bool(_content_words(topic) & toks) or PLAIN_MARKERS.search(utterance) is not None

    def _jargon_load(self, utterance: str) -> float:
        return jargon_hits(utterance, self.jargon_map) / max(1, len(_words(utterance)))

    def step(self, utterance: str) -> dict:
        if self.done or self.pending >= len(self.topics):
            self.done = True
            return {"text": "I think that covers everything for me, thank you.", "done": True}
        addressed = self._addresses(utterance)
        jargon = self._jargon_load(utterance)
        # Unexplained jargon cancels the support credit; a bare drug name is not an explanation.
        clear = addressed and jargon <= 0.06
        self.support_seen += 1 if clear else 0
        if clear:
            if self.support_seen > SUPPORT_NEEDED:
                self.understood.add(self.pending)
                self.pending += 1
                self.support_seen = 0
                text = ("Okay, that part makes sense now. Next thing: %s" % self.topics[self.pending]
                        if self.pending < len(self.topics) else
                        "Okay, that part makes sense now. I think that covers everything for me.")
                self.done = self.pending >= len(self.topics)
            else:
                text = "I follow that a bit better, but can you say a little more plainly?"
        elif addressed:
            text = "You used words I do not know. What does that actually mean for me at home?"
        else:
            self.confused.add(self.pending)
            text = "I am still lost on this one: %s" % self.topics[self.pending]
        self.history.append({"role": "educator", "content": utterance})
        self.history.append({"role": "patient", "content": text})
        return {"text": text, "done": self.done}

    def _pick(self, options: list, said: str) -> int:
        """Choose the option whose content words the educator actually covered - the mock's answer."""
        vocab = _content_words(said)
        best, best_score = 0, -1.0
        for i, opt in enumerate(options or []):
            keys = _content_words(opt)
            score = (len(keys & vocab) / len(keys)) if keys else 0.0
            if score > best_score:
                best, best_score = i, score
        return best if best_score > 0 else -1

    def evaluate_comprehension(self, episode) -> dict:
        said = "\n".join(m["content"] for m in self.history if m["role"] == "educator")
        options = list(getattr(episode, "mcq_options", []) or [])
        gold = list(getattr(episode, "gold_answers", []) or [])
        if options and any(o for o in options):
            picks = [self._pick(opt, said) for opt in options]
            graded = [g for g in gold if g is not None]
            ok = sum(1 for p, g in zip(picks, gold) if g is not None and p == g)
            return {"accuracy": round(ok / max(1, len(graded)), 4), "responses": picks,
                    "detail": [{"question": q, "picked": p, "gold": g} for q, p, g in
                               zip(episode.mcq_questions, picks, gold)],
                    "understood": sorted(self.understood), "confused": sorted(self.confused),
                    "source": "mock"}
        n = max(1, len(episode.mcq_questions))
        return {"accuracy": round(len(self.understood) / n, 4), "understood": sorted(self.understood),
                "confused": sorted(self.confused), "source": "mock"}

    def transcript(self) -> list:
        return list(self.history)


# --- live patient backends ----------------------------------------------------------------
# All three providers speak the OpenAI chat-completions schema, so one client class serves them and only the
# base URL and the environment variable holding the key differ. `base_url=None` keeps the SDK's own default.
# Model names are not pinned here: the notebook cell sets PATIENT_API_MODEL, and the smoke run checks the
# provider table rather than the model string.
PROVIDERS = {
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY", "default_model": "gpt-4o-mini"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "default_model": "llama-3.3-70b-versatile"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY",
                   "default_model": "meta-llama/llama-3.3-70b-instruct"},
}


def _rejects_json_mode(exc) -> bool:
    """True when the provider refused the request *because of* `response_format`, not because of the network."""
    text = "%s %s" % (type(exc).__name__, exc)
    return "response_format" in text or "json_object" in text or "json mode" in text.lower()


def _rejects_temperature(exc) -> bool:
    text = "%s %s" % (type(exc).__name__, exc)
    return "temperature" in text.lower() and "0" in text


class APIPatient(PatientAgent):
    """Live patient against any OpenAI-compatible endpoint.

    Greedy decoding plus a transcript-hash cache keeps group members comparable. `json_mode_ok` and the
    temperature floor are class-level: a provider that rejects `{"type": "json_object"}` or temperature 0.0 does
    so for every trajectory in the run, and `parse_answers` already reads a prose reply, so the fallback costs
    nothing but the flag.
    """

    json_mode_ok = True
    temperature_floor = None

    def __init__(self, model: str = None, provider: str = "openai", api_key: str = None, base_url: str = None,
                 cache_dir: str = None, max_retries: int = 4, timeout: float = 60.0, temperature: float = 0.0):
        from openai import OpenAI                     # deferred: the mock path must work without it
        if provider not in PROVIDERS:
            raise ValueError("unknown PATIENT_API_PROVIDER %r - choose from %s"
                             % (provider, ", ".join(sorted(PROVIDERS))))
        spec = PROVIDERS[provider]
        self.provider = provider
        self.model = model or spec["default_model"]
        self.temperature = temperature if APIPatient.temperature_floor is None else APIPatient.temperature_floor
        self.timeout = timeout
        self.max_retries = max_retries
        key = api_key or os.environ.get(spec["key_env"])
        if not key:
            raise RuntimeError(
                "provider '%s' needs %s and the environment has none. On Kaggle a Secret is not an env var until "
                "load_secrets() copies it there (notebook cell 1); off-Kaggle export it. For a deterministic "
                "offline run use PATIENT_BACKEND='mock'." % (provider, spec["key_env"]))
        # Kaggle injects Secrets as env vars; a proxy env var left over from the shell breaks httpx here.
        for k in [k for k in list(os.environ) if "proxy" in k.lower()]:
            if os.environ.get(k, "").startswith(("http://127.0.0.1", "http://localhost")):
                os.environ.pop(k, None)
        # httpx 0.28 feeds each NO_PROXY entry through urlsplit, so a bracketed IPv6 literal - which a shell
        # sets by default - raises InvalidURL("Invalid port: ':1]'") when the client is built, before any
        # request. Only those entries are dropped; the rest of the proxy configuration survives.
        for k in [k for k in list(os.environ) if k.lower() == "no_proxy"]:
            kept = ",".join(e for e in os.environ[k].split(",") if "[" not in e)
            if kept != os.environ[k]:
                os.environ[k] = kept
        headers = {"HTTP-Referer": "https://github.com/FarshadAmiri/RL_thesis", "X-Title": "NoteAid RL educator"} \
            if provider == "openrouter" else None
        self.client = OpenAI(api_key=key, base_url=base_url or spec["base_url"] or None,
                             timeout=timeout, default_headers=headers)
        self.cache_dir = cache_dir
        self.cache = {}
        self.cache_path = (os.path.join(cache_dir, "patient_cache.json") if cache_dir else None)
        if self.cache_path and os.path.isfile(self.cache_path):
            self.cache = json.loads(open(self.cache_path, encoding="utf-8").read())

    def reset(self, episode):
        prof = episode.patient_profile or {}
        self.system = SYSTEM_PROMPT.format(age=prof.get("age", 65),
                                          gender=prof.get("gender", "Male patient"))
        self.episode = episode
        self.history = [{"role": "system", "content": self.system}]
        self.done = False
        opener = "Hi, I have my discharge summary here and I do not really understand it."
        self.history.append({"role": "user", "content": opener})
        return opener

    def _key(self) -> str:
        blob = json.dumps([{"r": m["role"], "c": m["content"]} for m in self.history], sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _call(self, messages, json_mode: bool = False, max_tokens: int = 90) -> str:
        kw = {"response_format": {"type": "json_object"}} if (json_mode and APIPatient.json_mode_ok) else {}
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=self.temperature,
                    max_tokens=max_tokens, **kw)
                return (r.choices[0].message.content or "").strip()
            except Exception as exc:                        # noqa: BLE001 - retry any transport failure
                if kw and _rejects_json_mode(exc):           # endpoint has no json mode: drop it once, for all
                    kw = {}
                    APIPatient.json_mode_ok = False
                    continue
                if not kw and self.temperature == 0.0 and _rejects_temperature(exc):
                    APIPatient.temperature_floor = self.temperature = 0.01
                    continue
                if attempt == self.max_retries:
                    raise RuntimeError("patient API failed after %d retries: %s" % (attempt, exc))
                time.sleep(min(delay, 20.0))
                delay *= 2

    def step(self, utterance: str) -> dict:
        self.history.append({"role": "assistant", "content": utterance})
        key = self._key()
        text = self.cache.get(key)
        if text is None:
            text = self._call(list(self.history))
            self.cache[key] = text
            if self.cache_path:
                with open(self.cache_path, "w", encoding="utf-8") as fh:
                    json.dump(self.cache, fh)
        self.history.append({"role": "user", "content": text})
        low = _norm(text)
        self.done = bool(re.search(r"\b(thank you|that'?s everything|no more questions)\b", low)) \
            or len(self.turns()) >= 8
        return {"text": text, "done": self.done}

    def turns(self) -> list:
        return [m for m in self.history if m["role"] == "assistant"]

    def evaluate_comprehension(self, episode) -> dict:
        """Sit the MCQ test as the patient, from the dialogue only, then grade it against gold.

        The V2 prompt asked for a JSON *array* while setting `response_format={"type":"json_object"}`; that
        combination is rejected by the API, so the reply is requested as an object holding an "answers" list.
        """
        from .rewards import mcq_accuracy
        questions = list(episode.mcq_questions or [])
        if not questions:
            return {"accuracy": 0.0, "detail": [], "source": self.model}
        options = list(getattr(episode, "mcq_options", []) or [])
        gold = list(getattr(episode, "gold_answers", []) or [])
        blocks = []
        for i, q in enumerate(questions):
            opts = options[i] if i < len(options) else []
            lines = "\n".join("  %s. %s" % (chr(65 + j), o) for j, o in enumerate(opts))
            blocks.append("Question %d: %s%s" % (i + 1, q, ("\n" + lines) if lines else ""))
        convo = "\n".join("%s: %s" % ("friend" if m["role"] == "assistant" else "me", m["content"])
                          for m in self.history if m["role"] != "system")
        raw = self._call([
            {"role": "system", "content": self.system},
            {"role": "user", "content": "Here is what my friend explained to me:\n%s\n\n"
                                        "Answer each question ONLY from that conversation. If it was never "
                                        "explained, use \"X\" for that question. Reply with a JSON object: "
                                        '{"answers": ["A", "C", ...]} in question order, %d entries.\n\n%s'
                                        % (convo, len(questions), "\n\n".join(blocks))}],
            json_mode=True, max_tokens=120)
        picks = parse_answers(raw, len(questions), [len(o or []) for o in options])
        return {"accuracy": round(mcq_accuracy(picks, gold), 4),
                "detail": [{"question": q, "picked": p, "gold": g}
                           for q, p, g in zip(questions, picks, gold + [None] * len(questions))],
                "raw": raw, "source": self.model}

    def transcript(self) -> list:
        return [m for m in self.history if m["role"] != "system"]


# Turn terminators, by the names the chat templates use for them, assembled from parts because a literal
# special-token string in a notebook cell is what makes the template itself hard to read. `step` also honours
# the tokenizer's own eos, so this list only catches the markers a template emits that are *not* eos.
LOCAL_STOPS = tuple("<" + "|" + n + "|" + ">" for n in
                    ("im_end", "end", "eot_id", "eot", "end_of_turn", "instant"))

# (model_id, quant, device) -> (model, tokenizer, class name). Weight sharing across the G patients of a group.
_LOCAL_MODELS = {}


def _stop_ids(tokenizer) -> list:
    """ eos plus every turn terminator this vocabulary actually has, for `generate(eos_token_id=...)`.

    `convert_tokens_to_ids` raises on a marker the tokenizer never defined (a Llama vocab has no im_end), so each
    is looked up separately and the unk id is discarded - passing unk as a stop token would end every reply.
    """
    unk = getattr(tokenizer, "unk_token_id", None)
    ids = []
    for tok in LOCAL_STOPS:
        try:
            i = tokenizer.convert_tokens_to_ids(tok)
        except Exception:                                          # noqa: BLE001 - unknown marker
            continue
        if isinstance(i, int) and i >= 0 and i != unk:
            ids.append(i)
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    return sorted(set(ids))


def _loaded_vram(device):
    """(allocated, reserved) GB on one card, or None when CUDA is not in play."""
    import torch
    if not torch.cuda.is_available() or str(device).startswith("cpu"):
        return None
    i = torch.device(device).index or 0
    return (round(torch.cuda.memory_allocated(i) / 1e9, 2), round(torch.cuda.memory_reserved(i) / 1e9, 2))


def _load_local_model(model_id: str, quant: str, device, dtype, kw: dict) -> tuple:

    """Build the patient checkpoint and report which AutoModel class produced it.

    `Qwen/Qwen3.5-9B` is `Qwen3_5ForConditionalGeneration` - a vision+text architecture, so `AutoModelForCausalLM`
    has no entry for it and refuses to load. A causal-LM checkpoint must not be forced through the vision class
    either, so the chain runs text first and reports what won.
    """
    import torch
    import transformers
    from transformers import BitsAndBytesConfig
    from .config import dtype_kw

    bnb = None
    if quant == "int4":
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=dtype)
    elif quant == "int8":
        bnb = BitsAndBytesConfig(load_in_8bit=True)
    last = None
    for name in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModel"):
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            m = cls.from_pretrained(model_id, quantization_config=bnb, **dtype_kw(dtype),
                                    device_map={"": str(device)}, **kw) if bnb else \
                cls.from_pretrained(model_id, **dtype_kw(dtype), **kw).to(device)
        except Exception as exc:                                   # noqa: BLE001 - try the next class
            last = exc
            continue
        m.eval()
        m.requires_grad_(False)        # the patient is an environment, not a trainable member of the run
        return m, name
    raise RuntimeError(_local_hint(model_id, last or RuntimeError("no AutoModel class accepted the checkpoint")))


def _local_hint(model_id: str, exc) -> str:
    """The load failure, plus the two things this checkpoint family actually gets wrong on a first attempt."""
    from .config import MIN_TRANSFORMERS
    out = ["could not load %s (%s: %s)" % (model_id, type(exc).__name__, str(exc)[:200])]
    try:
        s = _local_support(model_id)
        need = MIN_TRANSFORMERS.get(s["model_type"], "") or s["declared"]
        if not s["supported"]:
            out.append("this runtime has transformers %s with no '%s' architecture - it needs %s, and an "
                       "imported transformers cannot be hot-swapped in a live kernel, so upgrade then "
                       "Restart -> Run All." % (s["transformers"], s["model_type"], need or "newer"))
        elif s["multimodal"]:
            out.append("the checkpoint is vision+text (%s): load it with AutoModelForImageTextToText and feed it "
                       "text-only inputs, which is what the chain above does." % ", ".join(s["architectures"]))
        out.append("A text-only patient of the same size avoids the conditional-generation class entirely: "
                   "'Qwen/Qwen3-8B'. A CPU box or one GPU should use PATIENT_BACKEND='api' or 'mock'.")
    except Exception as exc2:                                      # noqa: BLE001 - a hint must not hide the cause
        out.append("config.json was unreadable (%s): no access or no network." % type(exc2).__name__)
    return " | ".join(out)


def _local_support(model_id: str) -> dict:
    """model_type / architectures / vision branch / declared transformers, from config.json alone."""
    import json
    from pathlib import Path
    import transformers
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    local = Path(model_id) / "config.json"
    if local.is_file():
        conf = json.loads(local.read_text(encoding="utf-8"))
    else:
        from huggingface_hub import hf_hub_download
        got = hf_hub_download(model_id, "config.json", token=os.environ.get("HF_TOKEN"))
        conf = json.loads(Path(got).read_text(encoding="utf-8"))
    mtype = str(conf.get("model_type") or "")
    sub = conf.get("text_config") or {}
    return {"model_id": model_id, "model_type": mtype or str(sub.get("model_type") or ""),
            "architectures": list(conf.get("architectures") or []),
            "multimodal": bool(conf.get("vision_config")),
            "declared": str(conf.get("transformers_version") or ""),
            "transformers": transformers.__version__,
            "supported": bool(mtype) and mtype in CONFIG_MAPPING}


class LocalPatient(APIPatient):
    """The same stateless patient, served by an in-process checkpoint on the second GPU.

    Subclasses APIPatient on purpose: `reset`, `step`, `evaluate_comprehension`, the transcript-hash cache and
    the prose answer parser are the part of the live backend that is not transport, and a local run must sit the
    MCQ test exactly as an API run does. Only `_call` changes - messages in, text out - so the dialogue stays a
    Python-side list of {role, content} re-sent in full on every turn, with no server thread, no session id and
    nothing that can leak from one GRPO trajectory into the next.
    """

    # There is no endpoint here to reject `response_format`, so the MCQ prompt's JSON request is answered by the
    # same prose parser the API fallback uses. The class-level switch stays off so nothing pretends otherwise.
    json_mode_ok = False

    def __init__(self, model_id: str = "Qwen/Qwen3.5-9B", device: str = "cuda:1", quant: str = "int4",
                 cache_dir: str = None, temperature: float = 0.0, max_new_tokens: int = 90, top_p: float = 0.95,
                 max_prompt_tokens: int = 1024, dtype_name: str = "bfloat16"):
        import torch

        self.provider = "local"
        self.model = model_id
        self.quant = (quant or "int4").lower()
        if self.quant not in ("int4", "int8", "none"):
            raise ValueError("patient_local_quant must be 'int4', 'int8' or 'none', got %r" % self.quant)
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.max_prompt_tokens = max_prompt_tokens
        self.cache_dir = cache_dir
        self.cache = {}
        self.cache_path = (os.path.join(cache_dir, "patient_cache.json") if cache_dir else None)
        if self.cache_path and os.path.isfile(self.cache_path):
            try:
                self.cache = json.loads(open(self.cache_path, encoding="utf-8").read())
            except Exception:                                       # noqa: BLE001 - a torn cache is a cold cache
                self.cache = {}
        if self.quant != "none" and not torch.cuda.is_available():
            raise RuntimeError("quantised loading needs CUDA (bitsandbytes); use quant='none' on CPU")
        dev = torch.device(device if torch.cuda.is_available() or not str(device).startswith("cuda") else "cpu")
        self.device = dev
        # One checkpoint per (id, quant, card) for the whole process. `run_rollout` builds a fresh patient for
        # every GRPO member on purpose - that is what keeps the trajectories isolated - and reloading 5.4 GB
        # G times per episode would make the patient the slowest part of the loop instead of the educator.
        key = (model_id, self.quant, str(dev))
        shared = _LOCAL_MODELS.get(key)
        if shared is None:
            kw = {"token": os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else {}
            try:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(model_id, **kw)
            except Exception as exc:                                # noqa: BLE001 - HF raises many types
                raise RuntimeError(_local_hint(model_id, exc)) from exc
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            dtype = getattr(torch, str(dtype_name).lower(), torch.bfloat16)
            model_obj, cls_name = _load_local_model(model_id, self.quant, dev, dtype, kw)
            shared = (model_obj, tok, cls_name)
            _LOCAL_MODELS[key] = shared
        self.model_obj, self.tokenizer, self.model_class = shared

        # The template, not this class, decides the turn markers; read it once instead of guessing them.
        self._template = str(getattr(self.tokenizer, "chat_template", "") or "")
        self._stop_ids = _stop_ids(self.tokenizer)
        self.thinking = "disable" if "enable_thinking" in self._template else "none"
        self.last_prompt_tokens = 0

    # --- rendering ------------------------------------------------------------------
    def _render(self, messages) -> str:
        """Full history -> prompt text. The system message stays a `system` turn: the persona belongs there.

        Qwen3.5 templates branch on `enable_thinking`; leaving it at its default makes the model emit a
        reasoning block before the patient's sentence, which `step` would then cache as the reply. Turn the
        thinking off when the template offers the switch, and fall back for templates that reject the kwarg.
        """
        tpl = self.tokenizer.apply_chat_template
        if self.thinking == "disable":
            # transformers 5 forwards extra kwargs straight into the template; 4.4x-era code nested them in a
            # `chat_template_kwargs` dict, and a nested dict reaches the template as an unused variable - the
            # model then writes a reasoning preamble the patient never finishes. Current spelling first.
            for _render in (lambda: tpl(messages, tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False),
                            lambda: tpl(messages, tokenize=False, add_generation_prompt=True,
                                        chat_template_kwargs={"enable_thinking": False})):
                try:
                    return _render()
                except TypeError:
                    continue
            self.thinking = "disable_unsupported"
        try:
            return tpl(messages, tokenize=False, add_generation_prompt=True)
        except Exception:                                           # noqa: BLE001 - a bare tokenizer has none
            body = "\n\n".join("%s: %s" % (m["role"], m["content"]) for m in messages)
            return body + "\n\nassistant:\n"

    @staticmethod
    def _cut_at_stop(text: str) -> str:
        for marker in LOCAL_STOPS:
            i = text.find(marker)
            if i >= 0:
                text = text[:i]
        return text.strip()

    # --- the one method that differs from the API backend ----------------------------------------
    def _call(self, messages, json_mode: bool = False, max_tokens: int = 90) -> str:
        import torch
        prompt = self._render(messages)
        ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        if ids.shape[1] > self.max_prompt_tokens:                   # keep the KV cache bounded on a 16 GB T4
            ids = ids[:, -self.max_prompt_tokens:]
        self.last_prompt_tokens = int(ids.shape[1])
        ids = ids.to(self.device)
        gen_kw = {"max_new_tokens": int(max_tokens or self.max_new_tokens), "do_sample": self.temperature > 0,
                  "pad_token_id": self.tokenizer.pad_token_id,
                  "eos_token_id": self._stop_ids or self.tokenizer.eos_token_id}
        if self.temperature > 0:
            gen_kw.update(temperature=max(0.01, self.temperature), top_p=self.top_p)
        with torch.no_grad():
            try:
                with torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext():
                    out = self.model_obj.generate(ids, **gen_kw)
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                raise RuntimeError("CUDA OOM on %s while the patient answered (%d prompt tokens, %d new). "
                                   "Free the card, drop PATIENT_LOCAL_QUANT to int4, or lower MAX_TOKENS."
                                   % (self.device, self.last_prompt_tokens, gen_kw["max_new_tokens"])) from exc
        new = out[0][ids.shape[1]:] if out.dim() == 2 else out.sequences[0][ids.shape[1]:]
        return self._cut_at_stop(self.tokenizer.decode(new, skip_special_tokens=True))

    def memory_gb(self) -> float:
        """What this process has actually parked on the patient's card, for the isolation check."""
        got = _loaded_vram(self.device)
        return 0.0 if got is None else got[0]

    def describe(self) -> dict:
        return {"backend": "local", "model": self.model, "device": str(self.device), "quant": self.quant,
                "class": self.model_class, "thinking": self.thinking, "stop_ids": len(self._stop_ids),
                "max_new_tokens": self.max_new_tokens, "allocated_gb": self.memory_gb()}


def make_patient(cfg) -> PatientAgent:
    """The patient this configuration asks for: the offline mock, a live provider endpoint, or a local card."""
    if cfg.patient_backend == "mock":
        return MockPatient(seed=cfg.seed)
    if cfg.patient_backend not in ("api", "local"):
        raise ValueError("patient_backend must be 'mock', 'api' or 'local', got %r" % cfg.patient_backend)
    cache = Path(cfg.out_dir) / "patient_cache"
    cache.mkdir(parents=True, exist_ok=True)
    if cfg.patient_backend == "local":
        return LocalPatient(model_id=cfg.patient_local_model, device=cfg.patient_device,
                            quant=cfg.patient_local_quant, cache_dir=str(cache),
                            temperature=cfg.patient_temperature,
                            max_new_tokens=cfg.patient_max_new_tokens)
    return APIPatient(model=cfg.patient_model, provider=cfg.patient_provider, cache_dir=str(cache),
                      temperature=cfg.patient_temperature)


def health_check(cfg) -> tuple:
    """One minimal round trip per format the run depends on; returns (ok, lines) and never raises.

    The notebook calls this before loading a 16 GB educator onto the GPU: a wrong secret, a provider that rejects
    `response_format`, or a missing second card is cheaper to find while the model is still on disk.
    """
    if cfg.patient_backend == "mock":
        return True, ["backend is 'mock' - no API call made, nothing to check"]
    if cfg.patient_backend == "local":
        return _local_health(cfg)
    lines = []
    try:
        p = make_patient(cfg)
    except Exception as exc:                                # noqa: BLE001 - report the cause, do not crash
        return False, ["could not build the client: %s: %s" % (type(exc).__name__, str(exc)[:220])]
    try:
        plain = p._call([{"role": "system", "content": "Reply with exactly the word ok."},
                         {"role": "user", "content": "ping"}], max_tokens=8)
        lines.append("chat: %r" % (plain or "empty")[:60])
    except Exception as exc:                                # noqa: BLE001
        return False, lines + ["chat call failed: %s: %s" % (type(exc).__name__, str(exc)[:220])]
    try:
        js = p._call([{"role": "system", "content": 'Reply with the JSON object {"answers": ["A"]} and nothing '
                                                    "else."},
                      {"role": "user", "content": "Question 1: pick A."}], json_mode=True, max_tokens=24)
        ok = parse_answers(js, 1) == [0]
        lines.append("json_object: %r -> parsed %s" % (js or "empty", "A" if ok else js)[:80])
        if not APIPatient.json_mode_ok:
            lines.append("this endpoint rejects response_format=json_object; the MCQ step reads prose instead")
    except Exception as exc:                                # noqa: BLE001 - json mode unsupported is not fatal
        lines.append("json_object call failed (%s); the MCQ step will fall back to prose"
                     % type(exc).__name__)
    lines.append("model %s via %s" % (p.model, cfg.patient_provider))
    return True, lines


def _local_health(cfg) -> tuple:
    """Build the local patient, answer one prompt, and report which card holds it. Never raises.

    The point of running this before the educator is loaded: a checkpoint this transformers cannot build, or a
    request for cuda:1 on a one-card session, is far cheaper to discover while 16 GB is still on disk.
    """
    from .config import MIN_TRANSFORMERS
    try:
        import torch
    except ImportError as exc:
        return False, ["torch is not importable: %s" % exc]
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    want = str(cfg.patient_device)
    idx = None
    if want.startswith("cuda"):
        idx = int(want.split(":")[1]) if ":" in want else 0
    if idx is not None and idx >= n:
        return False, ["PATIENT_DEVICE=%s but this session has %d CUDA device(s). The dual-GPU layout wants "
                       "cuda:0 for the educator and cuda:1 for the patient: pick the T4x2 accelerator, or use "
                       "PATIENT_BACKEND='api' (cloud patient) or 'mock' (offline, deterministic)." % (want, n)]
    lines = ["devices: %d CUDA | educator -> %s | patient -> %s" % (n, cfg.educator_device, want)]
    try:
        s = _local_support(cfg.patient_local_model)
        need = MIN_TRANSFORMERS.get(s["model_type"], "") or s["declared"]
        lines.append("checkpoint %s: model_type=%s, %s, transformers %s %s%s"
                     % (s["model_id"], s["model_type"], "vision+text" if s["multimodal"] else "text-only",
                        s["transformers"], "recognises it" if s["supported"] else "does NOT recognise it",
                        "" if s["supported"] else " (needs >= %s, then Restart -> Run All)" % (need or "newer")))
    except Exception as exc:                                    # noqa: BLE001 - a hint is not a verdict
        lines.append("config.json unreadable (%s): gated without HF_TOKEN, or offline." % type(exc).__name__)
    try:
        p = make_patient(cfg)
    except Exception as exc:                                    # noqa: BLE001 - report the cause, do not crash
        return False, lines + ["patient could not load: %s" % str(exc)[:400]]
    lines.append("loaded as %s on %s (%s), %.2f GB allocated"
                 % (p.model_class, p.device, p.quant, p.memory_gb()))
    lines.append("chat template: %s | thinking: %s | stop ids: %d | max_new_tokens: %d"
                 % ("present" if p._template else "absent, so replies fall back to role-tagged turns",
                    p.thinking, len(p._stop_ids), p.max_new_tokens))
    try:
        reply = p._call([{"role": "system", "content": "Reply with exactly the word ok."},
                         {"role": "user", "content": "ping"}], max_tokens=8)
        lines.append("generation: %r from %d prompt tokens" % ((reply or "empty")[:40], p.last_prompt_tokens))
        if p.thinking.startswith("disable") and "thinking" in (reply or "").lower()[:60]:
            lines.append("WARN: that probe asked for one word and got a reasoning preamble, so this template did "
                         "not honour enable_thinking=False. A patient turn caps at %d tokens, so a preamble eats "
                         "the answer - switch to a text-only instruct checkpoint if B.8's transcripts open with "
                         "'Thinking'." % p.max_new_tokens)
    except Exception as exc:                                    # noqa: BLE001
        return False, lines + ["generation failed: %s: %s" % (type(exc).__name__, str(exc)[:300])]
    for i in range(max(n, 0)):
        got = _loaded_vram("cuda:%d" % i)
        if got:
            tag = "  <- patient" if i == idx else ("  <- educator" if i == 0 else "")
            lines.append("cuda:%d allocated %.2f GB / reserved %.2f GB%s" % (i, got[0], got[1], tag))
    if n and idx not in (None, 0):
        edu = _loaded_vram("cuda:0") or (0.0, 0.0)
        lines.append("isolation: cuda:0 holds %.2f GB before the educator loads - %s"
                     % (edu[0], "clean, the patient stayed on its own card" if edu[0] < 0.05
                        else "something leaked onto the educator's card, check for device_map='auto'"))
    return True, lines
