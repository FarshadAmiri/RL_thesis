"""Patient agent: an offline deterministic mock, and the OpenAI-backed real patient.

Why a mock is the default and not a stub: GRPO compares G rollouts of the *same* prompt. If the patient is
stochastic (the V2 spec's temperature 0.7), the group members talk to different patients and A_i measures
patient luck as much as teaching skill. The mock removes that confound; the OpenAI backend runs at the
configured temperature (0.0 by default) and caches by transcript hash, which is the closest a live API gets.

Both backends share the persona the spec asks for: an N-year-old patient of the summary's gender and literacy,
with **information asymmetry** - the patient has the discharge paper but no clinical background, never
introduces a medical fact, and reacts only to what the educator actually said.

The comprehension step is an MCQ test against the dataset's gold options, so `evaluate_comprehension` returns
a score with a source rather than a self-report.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a {age}-year-old {gender}, {literacy} health literacy, {emotion}, who has just been discharged "
    "with a summary you cannot read. A clinician friend is explaining it to you. You have NO medical "
    "background and you must not pretend to have one. "
    "CRITICAL RULES: 1. Information asymmetry: you do not know what the discharge text means and you never "
    "introduce a clinical fact yourself - react only to what your friend has actually said in this "
    "conversation. 2. Act confused when your friend uses words you were not given plainly. 3. Ask short, "
    "realistic questions, one at a time, and show worry where it fits. 4. When something is finally clear, say "
    "so plainly and move on. 5. Stay in character as a real patient; never behave like an assistant."
)

CLINICAL_JARGON = re.compile(
    r"\b(ejection fraction|afterload|preload|diuresis|titrat\w*|inotrope|NYHA|BNP|creatinine clearance|"
    r"tachycardia|bradycardia|hypertrophy|stenosis|regurgitation|antagonist|inhibitor|beta[- ]blocker\w*|"
    r"diuretic|vasodilat\w*|arrhythmia|myocardial|ischemic|ischaemic|exacerbation|modalit\w+)\b", re.I)
PLAIN_MARKERS = re.compile(r"\b(so that|because|which means|in other words|this helps|you should|your heart|"
                           r"a water pill|a pill|every day|at home|call us|come back)\b", re.I)
STOP_WORDS = {"what", "which", "about", "could", "would", "can", "explain", "summary", "discharge", "part",
              "means", "have", "from", "your", "the", "and", "for", "was", "were", "does", "after", "before"}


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
        self.literacy = prof.get("health_literacy", "Medium")
        self.emotion = prof.get("emotional_state", "anxious")
        self.jargon_map = getattr(episode, "jargon_map", None) or {}
        # Low-literacy patients need more support before a topic counts as understood.
        self.support_needed = {"Low": 2, "Medium": 1, "High": 0}.get(self.literacy, 1)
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
            if self.support_seen > self.support_needed:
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


class OpenAIPatient(PatientAgent):
    """Live patient. Greedy decoding plus a transcript-hash cache keeps group members comparable."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str = None, base_url: str = None,
                 cache_dir: str = None, max_retries: int = 4, timeout: float = 60.0,
                 temperature: float = 0.0):
        from openai import OpenAI                     # deferred: the mock path must work without it
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        # Kaggle injects Secrets as env vars; a proxy env var left over from the shell breaks httpx here.
        for k in [k for k in list(os.environ) if "proxy" in k.lower()]:
            if os.environ.get(k, "").startswith(("http://127.0.0.1", "http://localhost")):
                os.environ.pop(k, None)
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"),
                             base_url=base_url or None, timeout=timeout)
        self.cache_dir = cache_dir
        self.cache = {}
        self.cache_path = (os.path.join(cache_dir, "patient_cache.json") if cache_dir else None)
        if self.cache_path and os.path.isfile(self.cache_path):
            self.cache = json.loads(open(self.cache_path, encoding="utf-8").read())

    def reset(self, episode):
        prof = episode.patient_profile or {}
        self.system = SYSTEM_PROMPT.format(age=prof.get("age", 65),
                                           gender=prof.get("gender", "Male patient"),
                                           literacy=str(prof.get("health_literacy", "Medium")).lower(),
                                           emotion=str(prof.get("emotional_state", "anxious")))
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
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                kw = {"response_format": {"type": "json_object"}} if json_mode else {}
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=self.temperature,
                    max_tokens=max_tokens, **kw)
                return (r.choices[0].message.content or "").strip()
            except Exception as exc:                        # noqa: BLE001 - retry any transport failure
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


def make_patient(cfg) -> PatientAgent:
    if cfg.patient_backend == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError(
                "PATIENT_BACKEND='openai' but OPENAI_API_KEY is not in the environment. On Kaggle a Secret is "
                "not an env var until load_secrets() copies it there (notebook cell 1); off-Kaggle export it. "
                "For a deterministic offline run use PATIENT_BACKEND='mock'.")
        cache = Path(cfg.out_dir) / "patient_cache"
        cache.mkdir(parents=True, exist_ok=True)
        return OpenAIPatient(model=cfg.patient_model, cache_dir=str(cache),
                             temperature=cfg.patient_temperature)
    return MockPatient(seed=cfg.seed)
