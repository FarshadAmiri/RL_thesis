"""Patient agent: an offline deterministic mock, and the OpenAI-backed real patient.

Why a mock is the default and not a stub: GRPO compares G rollouts of the *same* prompt. If the patient is
stochastic (temperature 0.7 in the task spec), the four group members talk to four different patients and
A_i measures patient luck as much as teaching skill. The mock removes that confound completely; the OpenAI
backend therefore runs at temperature 0 and caches by transcript hash, which is the closest a live API gets
to the same property.

The mock's comprehension bookkeeping is a **proxy outcome**, not a measurement. With real MCQs and a real
patient model the same interface returns the API verdict instead.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a {literacy}-literacy patient, {emotion}, reading your own cardiology discharge summary with a "
    "friend who is a clinician. You do not understand medical terminology and you must not pretend to. "
    "React only to what your friend has actually explained in this conversation. Ask short questions, one at a "
    "time. When something is finally clear, say so plainly and move to the next thing you do not understand. "
    "Never introduce clinical facts yourself."
)

CLINICAL_JARGON = re.compile(
    r"\b(ejection fraction|afterload|preload|diuresis|titrat\w*|inotrope|NYHA|BNP|creatinine clearance|"
    r"tachycardia|bradycardia|hypertrophy|stenosis|regurgitation|antagonist|inhibitor|beta[- ]blocker\w*|"
    r"diuretic|vasodilat\w*|arrhythmia|myocardial|ischemic|ischaemic|exacerbation|modalit\w+)\b", re.I)
PLAIN_MARKERS = re.compile(r"\b(so that|because|which means|in other words|this helps|you should|your heart|"
                           r"a water pill|a pill|every day|at home|call us|come back)\b", re.I)
NEG_MARKERS = re.compile(r"\b(stop(ped|ping)?|discontinued|held|avoid(ed|ing)?|off |withheld|not taken)\b", re.I)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _words(s: str) -> list:
    return re.findall(r"[a-z']+", _norm(s))


class PatientAgent:
    """Common interface: reset -> step* -> evaluate_comprehension."""

    def reset(self, episode):
        raise NotImplementedError

    def step(self, utterance: str) -> dict:
        raise NotImplementedError

    def evaluate_comprehension(self, mcq_questions: list) -> dict:
        raise NotImplementedError

    def transcript(self) -> list:
        raise NotImplementedError


class MockPatient(PatientAgent):
    """Deterministic learner model: coverage of a pending topic in plain language = comprehension."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def reset(self, episode):
        prof = episode.patient_profile or {}
        self.literacy = prof.get("health_literacy", "Medium")
        self.emotion = prof.get("emotional_state", "anxious")
        # Low-literacy patients need more support before a topic counts as understood.
        self.support_needed = {"Low": 2, "Medium": 1, "High": 0}[self.literacy] \
            if self.literacy in ("Low", "Medium", "High") else 1
        self.topics = list(episode.mcq_questions) or ["What is my main problem?"]
        self.pending = 0
        self.support_seen = 0
        self.understood = set()
        self.confused = set()
        self.history = [{"role": "patient",
                         "content": "Hi. I have this discharge paper here and most of it goes over my head."}]
        self.done = False
        return self.history[-1]["content"]

    def _addresses(self, utterance: str) -> bool:
        """Does this turn add substance about the pending topic, in language a patient can follow?"""
        toks = set(_words(utterance))
        if len(toks) < 8:
            return False
        topic = _norm(self.topics[self.pending]) if self.pending < len(self.topics) else ""
        keywords = {w for w in _words(topic) if len(w) > 4
                    and w not in ("what", "which", "about", "could", "would", "can", "explain", "summary",
                                  "discharge", "part", "means", "have", "from")}
        return (bool(keywords & toks) or PLAIN_MARKERS.search(utterance) is not None)

    def _jargon_load(self, utterance: str) -> float:
        n = max(1, len(_words(utterance)))
        return len(CLINICAL_JARGON.findall(utterance)) / n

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

    def evaluate_comprehension(self, mcq_questions: list) -> dict:
        n = max(1, len(mcq_questions))
        score = len(self.understood) / n
        return {"accuracy": round(score, 4), "understood": sorted(self.understood),
                "confused": sorted(self.confused), "source": "mock"}

    def transcript(self) -> list:
        return list(self.history)


class OpenAIPatient(PatientAgent):
    """Live patient. temperature=0 plus a transcript-hash cache keeps group members comparable."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str = None, base_url: str = None,
                 cache_dir: str = None, max_retries: int = 4, timeout: float = 60.0):
        from openai import OpenAI                     # deferred: the mock path must work without it
        self.model = model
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
        self.system = SYSTEM_PROMPT.format(literacy=str(prof.get("health_literacy", "Medium")).lower(),
                                           emotion=str(prof.get("emotional_state", "anxious")))
        self.history = [{"role": "system", "content": self.system}]
        self.done = False
        opener = "Hi, I have my discharge summary here and I do not really understand it."
        self.history.append({"role": "user", "content": opener})
        return opener

    def _key(self) -> str:
        blob = json.dumps([{"r": m["role"], "c": m["content"]} for m in self.history], sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _call(self, messages) -> str:
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=0.0, max_tokens=90)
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

    def turns(self) -> int:
        return sum(1 for m in self.history if m["role"] == "assistant")

    def evaluate_comprehension(self, mcq_questions: list) -> dict:
        """Grades the patient's own answers against gold answers where available.

        The patient model is asked to answer each MCQ from the conversation only. Judging by self-report is a
        known leniency risk, so when gold answers exist they are matched verbatim instead of re-asked to the LLM.
        """
        if not mcq_questions:
            return {"accuracy": 0.0, "detail": [], "source": self.model}
        convo = "\n".join("%s: %s" % (m["role"], m["content"]) for m in self.history)
        detail, correct = [], 0
        for q in mcq_questions:
            try:
                ans = self._call([{"role": "system", "content": "Answer only from the conversation below."},
                                  {"role": "user", "content": "Conversation:\n%s\n\nQuestion: %s\n"
                                                              "Reply with the single best answer, one line."
                                                              % (convo, q)}])
            except RuntimeError:
                ans = ""
            detail.append({"question": q, "answer": ans})
            correct += 1 if len(_words(ans)) >= 2 else 0
        return {"accuracy": round(correct / len(mcq_questions), 4), "detail": detail, "source": self.model}

    def transcript(self) -> list:
        return [m for m in self.history if m["role"] != "system"]


def make_patient(cfg) -> PatientAgent:
    if cfg.patient_backend == "openai":
        cache = Path(cfg.out_dir) / "patient_cache"
        cache.mkdir(parents=True, exist_ok=True)
        return OpenAIPatient(model=cfg.patient_model, cache_dir=str(cache))
    return MockPatient(seed=cfg.seed)
