"""Closed-book managed-memory patient: the 3-call lifecycle of spec Sections 3 and 5.

Every episode makes:
  Call 1 memorize  (temperature 0.0): educator's declarative sentences + current memory -> JSON items + not_understood
  Call 2 dialogue  (temperature 0.5, deterministic seed per episode/turn): memory + questions -> 1-2 natural sentences
  Call 3 exam      (temperature 0.0): final memory + shuffled questions -> {"answers": {"q1": ["A", "m1"]}}

The patient never sees the discharge summary. All memory limits, corruption and grading happen in code
(`memory.py`, `reward.py`). Three backends share the interface:
  MockPatient  - deterministic offline rule-based learner (no network, no model weights)
  APIPatient   - any OpenAI-compatible endpoint
  LocalPatient - an in-process checkpoint on the configured card (reuses weights across trajectories)
Thinking is disabled on every call (spec 10.3) and any `<think>` block is stripped and logged.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from contextlib import nullcontext

from .llm import (PROVIDERS, drop_rejected_control, generation_kwargs, had_think, has_unused95, render_messages,
                  strip_think, chat_completion_options)
from .memory import item_max_words_trim, normalize_category, render_memory_text
from .prompts import dialogue_prompt, exam_prompt, memorize_prompt, OPENER, E_OPTION
from .sentences import split_sentences

CATEGORY_HINTS = (
    ("warning", ("call", "911", "emergency", "chest", "fever", "bleeding", "worse", "warning", "urgent", "shortness")),
    ("medicine", ("mg", "mcg", "tablet", "pill", "take", "medicine", "medication", "drug", "dose", "insulin",
                  "twice", "once", "daily", "every")),
    ("followup", ("appointment", "follow-up", "follow up", "visit", "clinic", "checkup", "test", "lab", "week",
                  "schedule")),
    ("cause", ("because", "cause", "infection", "heart failure", "kidney", "disease", "condition", "diagnosis",
               "surgery", "blood pressure", "diabetes")),
    ("home", ("diet", "salt", "fluid", "walk", "activity", "rest", "weight", "home", "wear", "avoid", "smoking")),
)


def _extract_json(raw: str):
    text = strip_think(raw)
    try:
        return json.loads(text)
    except Exception:                                          # noqa: BLE001 - models wrap JSON in prose
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except Exception:                                      # noqa: BLE001
            return None
    return None


def parse_memorize(raw: str, item_max_words: int = 8) -> dict:
    """Normalise a memorize reply to {"items": [{category,text,update_of}], "not_understood": [...]}."""
    data = _extract_json(raw)
    items, not_understood = [], []
    if isinstance(data, dict):
        for it in data.get("items") or []:
            if isinstance(it, str):
                it = {"text": it}
            if not isinstance(it, dict):
                continue
            text = item_max_words_trim(str(it.get("text") or "").strip(), item_max_words)
            if not text:
                continue
            upd = it.get("update_of")
            upd = str(upd).strip() if upd not in (None, "", "null", "None") else None
            items.append({"category": normalize_category(it.get("category")), "text": text, "update_of": upd})
        for w in data.get("not_understood") or []:
            w = str(w or "").strip()
            if w:
                not_understood.append(w)
    return {"items": items, "not_understood": not_understood}


def parse_exam(raw: str, n: int) -> list:
    """Pull n answer letters from the exam reply; A-D -> 0..3, E or invalid -> None (E)."""
    data = _extract_json(raw)
    values = []
    if isinstance(data, dict):
        ans = data.get("answers", data)
        if isinstance(ans, dict):
            values = [ans.get("q%d" % (i + 1), ans.get(str(i + 1))) for i in range(n)]
            for i in range(n):
                if values[i] is None:
                    for k, v in ans.items():
                        if str(k).strip().lower() in ("q%d" % (i + 1), str(i + 1)):
                            values[i] = v
                            break
        elif isinstance(ans, list):
            values = list(ans)[:n]
        else:
            values = list(ans.values())[:n] if isinstance(ans, dict) else []
    elif isinstance(data, list):
        values = data[:n]
    if not values:
        text = strip_think(raw).strip().upper()
        if re.fullmatch(r"[A-E](?:[\s,]+[A-E])*[.]?", text):
            values = re.findall(r"[A-E]", text)[:n]
    out = [None] * n
    for i, v in enumerate(values[:n]):
        if isinstance(v, dict):
            v = v.get("answer") or v.get("choice") or v.get("option") or v.get("selected")
        if isinstance(v, bool):
            out[i] = None
            continue
        if isinstance(v, int):
            out[i] = v if 0 <= v <= 3 else None
            continue
        s = str(v or "").strip().upper()
        m = re.match(r"^\(?([A-E])\)?[\.\):]?$", s)
        out[i] = (ord(m.group(1)) - 65) if (m and m.group(1) in "ABCD") else None
    return out


def _top_category(sentence: str) -> str:
    low = sentence.lower()
    for cat, keys in CATEGORY_HINTS:
        if any(k in low for k in keys):
            return cat
    return "home"


class PatientAgent:
    """Shared state: persona, episode seed and the opener; subclasses implement the three calls."""

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.age = 65
        self.gender = "man"
        self.episode = None

    def reset(self, episode) -> str:
        prof = getattr(episode, "patient_profile", None) or {}
        self.age = prof.get("age", 65)
        self.gender = prof.get("gender", "man")
        self.seed = int(getattr(episode, "seed", self.seed) or 0)
        self.episode = episode
        return OPENER

    def memorize(self, statements: str, memory) -> dict:
        raise NotImplementedError

    def dialogue(self, memory, not_understood=None, overwhelmed: bool = False, questions=None) -> str:
        raise NotImplementedError

    def exam(self, memory, questions: list, options: list) -> dict:
        raise NotImplementedError

    def transcript(self) -> list:
        return []


class MockPatient(PatientAgent):
    """Deterministic closed-book learner.

    Call 1 keeps each declarative sentence as a short item (categorised by simple keywords - no outside knowledge
    is required for the reward to work; the memory rules in code still cap and degrade it). Call 2 answers from
    memory only. Call 3 chooses the option whose content words match the final memory; if nothing matches, E.
    """

    STOP = {"the", "and", "for", "with", "your", "you", "that", "this", "have", "has", "are", "was", "were", "will",
            "from", "into", "about", "what", "which", "should", "could", "would", "does", "did", "not", "but", "can",
            "may", "might", "must", "need", "take", "taking", "have", "had", "been", "they", "them", "their"}

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self._last_memory = []

    def _words(self, text: str) -> set:
        return {w for w in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(w) > 2 and w not in self.STOP}

    def memorize(self, statements: str, memory) -> dict:
        items = []
        for s in split_sentences(statements):
            s = s.strip()
            if not s:
                continue
            text = item_max_words_trim(s.rstrip(".!?"), 8)
            if text:
                items.append({"category": _top_category(s), "text": text, "update_of": None})
        return {"items": items, "not_understood": []}

    def dialogue(self, memory, not_understood=None, overwhelmed: bool = False, questions=None) -> str:
        rows = memory.all_items() if hasattr(memory, "all_items") else []
        self._last_memory = rows
        if not rows:
            base = "I am sorry, I do not really remember what you told me."
        else:
            first = rows[0]["text"]
            base = "I remember you said %s." % first
        if not_understood:
            base += " I did not understand %s." % str(not_understood[0])[:40]
        elif overwhelmed:
            base += " That was a lot to take in at once."
        elif questions:
            base += " Is that what you asked?"
        return base

    def exam(self, memory, questions: list, options: list) -> dict:
        rows = memory.all_items() if hasattr(memory, "all_items") else []
        if not rows:
            return {"responses": [None] * len(questions), "raw": ""}
        mem_tokens = set()
        for r in rows:
            mem_tokens |= self._words(r["text"])
        picks = []
        for i, q in enumerate(questions):
            opts = list(options[i] if i < len(options) else [])
            best, best_score = None, 0.0
            for j, opt in enumerate(opts[:4]):
                ot = self._words(opt)
                if not ot:
                    continue
                score = len(ot & mem_tokens) / float(len(ot))
                if score > best_score:
                    best, best_score = j, score
            picks.append(best if best_score >= 0.34 else None)
        return {"responses": picks, "raw": ""}


class _PatientPromptMixin:
    """Shared 3-call prompting for live backends; subclasses implement `_generate`."""

    def _generate(self, messages, temperature: float, max_tokens: int, seed, json_mode: bool = False) -> str:
        raise NotImplementedError

    def _record(self, raw: str) -> str:
        if had_think(raw):
            self.think_stripped = getattr(self, "think_stripped", 0) + 1
            print("WARN: patient reply contained thinking markers; stripped and logged "
                  "(thinking must stay off).", file=sys.stderr)
        cleaned = strip_think(raw)
        assert not had_think(cleaned), "thinking block leaked into patient output"
        return cleaned

    def _memory_prompt(self, statements, memory):
        return memorize_prompt(self.age, self.gender, render_memory_text(memory), statements,
                               getattr(self, "item_max_words", 8))

    def _memory_result(self, raw):
        raw = self._record(raw)
        decoded = _extract_json(raw)
        if isinstance(decoded, dict) and isinstance(decoded.get("items"), list):
            return parse_memorize(raw, getattr(self, "item_max_words", 8))
        return None

    def memorize(self, statements: str, memory) -> dict:
        if getattr(self, "provider", None) == "local":
            return self.batch_memorize([(self, statements, memory)])[0]
        prompt = self._memory_prompt(statements, memory)
        result = self._memory_result(self._generate([{"role": "user", "content": prompt}],
                                                    temperature=getattr(self, "temp_memorize", 0.0), max_tokens=180,
                                                    seed=self.seed, json_mode=True))
        if result is None:
            raise ValueError("Invalid patient memory JSON. No reward was assigned for this dialogue.")
        return result

    def dialogue(self, memory, not_understood=None, overwhelmed: bool = False, questions=None) -> str:
        prompt = self._dialogue_prompt(memory, not_understood, overwhelmed, questions)
        raw = self._generate([{"role": "user", "content": prompt}], temperature=getattr(self, "temp_dialogue", 0.5),
                             max_tokens=80, seed=self.seed + len(memory.all_items()) * 31 + 7)
        return self._dialogue_result(raw)

    def _dialogue_prompt(self, memory, not_understood, overwhelmed, questions):
        return dialogue_prompt(self.age, self.gender, render_memory_text(memory), not_understood,
                               bool(overwhelmed), questions)

    def _dialogue_result(self, raw):
        raw = self._record(raw)
        text = re.sub(r"\s+", " ", raw).strip()
        sents = split_sentences(text)
        return " ".join(sents[:2]).strip() or "I am not sure."

    def exam(self, memory, questions: list, options: list) -> dict:
        prompt = self._exam_prompt(memory, questions, options)
        raw = self._generate([{"role": "user", "content": prompt}], temperature=getattr(self, "temp_exam", 0.0),
                             max_tokens=64 + 32 * len(questions), seed=self.seed, json_mode=True)
        return self._exam_result(raw, questions, memory, options)

    def _exam_prompt(self, memory, questions, options):
        return exam_prompt(self.age, self.gender, render_memory_text(memory), questions, options)

    def _exam_result(self, raw, questions, memory, options):
        raw = self._record(raw)
        decoded = _extract_json(raw)
        answers = decoded.get("answers") if isinstance(decoded, dict) else None
        # Section 5.6: a missing or invalid answer counts as E for that question.
        answers = {str(k).strip().lower(): v for k, v in answers.items()} if isinstance(answers, dict) else {}
        items = {item["id"].lower(): item["text"] for item in memory.all_items()}
        responses, evidence = [], []
        for i in range(len(questions)):
            entry = answers.get(f"q{i + 1}")
            pair = isinstance(entry, list) and len(entry) == 2
            choice = str(entry[0] if pair else entry or "").strip().upper()
            citation = entry[1] if pair else None
            if isinstance(citation, list):
                citation = "+".join(str(value) for value in citation)
            ids = [part.strip().lower() for part in re.split(r"[+,]", str(citation or "")) if part.strip()]
            texts = [items[key] for key in ids if key in items]
            reason = None
            if choice == "E":
                reason = "abstained"
            elif choice not in ("A", "B", "C", "D"):
                reason = "invalid_answer"
            elif not ids or len(texts) != len(ids):
                reason = "invalid_id"
            elif not supports_option(options[i]["ABCD".index(choice)], texts):
                reason = "unsupported"
            valid = reason is None
            responses.append("ABCD".index(choice) if valid else None)
            evidence.append({"choice": choice, "memory_id": "+".join(ids) or None,
                             "memory_text": " · ".join(texts) or None, "accepted": valid, "reason": reason})
        return {"responses": responses, "raw": raw, "evidence": evidence, "e_option": E_OPTION}


_EQUIVALENTS = {
    "refractory heart failure": "heart failure",
    "heart is not pumping well": "heart failure",
    "heart isn't pumping well": "heart failure",
    "heart does not pump well": "heart failure",
    "heart cannot pump well": "heart failure",
    "heart is not pumping properly": "heart failure",
    "heart is not pumping enough blood": "heart failure",
    "heart is not working well": "heart failure",
    "heart is not working right": "heart failure",
    "heart isn't working perfectly": "heart failure",
    "heart not pumping blood well": "heart failure",
    "heart is tired and weak": "heart failure",
    "heart not working right": "heart failure",
    "heart not pumping well": "heart failure",
    "weak heart": "heart failure", "heart muscle is weak": "heart failure",
    "racing heartbeat": "fast heartbeat", "heart beats too fast": "fast heartbeat",
    "heart beating too fast": "fast heartbeat", "rapid heartbeat": "fast heartbeat",
    "swelling in your legs": "leg swelling", "swelling in the legs": "leg swelling",
    "fluid build up": "swelling", "fluid build-up": "swelling",
    "blood pressure in the lungs": "lung pressure", "blood pressure in your lungs": "lung pressure",
    "pulmonary hypertension": "high lung pressure", "lung pressure is too high": "high lung pressure",
    "blood pressure in lungs too high": "high lung pressure",
    "trouble breathing": "breathing", "difficulty breathing": "breathing",
    "feeling better": "better", "feels better": "better",
    "too much exercise": "exercise", "avoid strenuous activity": "avoid exercise",
    "as soon as possible": "right away", "immediately": "right away",
    "primary care physician": "primary care doctor", "family doctor": "primary care doctor",
    "follow-up": "follow up", "outpatient clinic": "clinic",
    "hypertrophic obstructive cardiomyopathy": "hocm",
    "flash pulmonary edema": "fluid in lungs", "pulmonary edema": "fluid in lungs",
    "lungs filled with fluid": "fluid in lungs", "fluid in the lungs": "fluid in lungs",
    "peripartum cardiomyopathy": "heart problem from pregnancy",
    "mitral regurgitation": "leaky valve", "peripheral artery disease": "blocked arteries",
    "tachycardia": "fast heartbeat", "heart was racing": "fast heartbeat",
    "improvement": "better", "improved": "better", "physical activity": "exercise",
    "cardiac": "heart", "evaluation": "check", "healthcare provider": "doctor",
    "promptly": "right away", "as soon as": "right away", "report": "tell",
    "immunosuppressive therapy": "medicine to stop rejection", "rejecting": "rejection",
    "abdominal pain": "stomach ache", "tummy ache": "stomach ache",
    "short of breath": "breathing", "breathless": "breathing",
    "fluid retention": "swelling", "fluid buildup": "swelling", "swollen": "swelling",
    "edema": "swelling", "oedema": "swelling", "heart doctor": "cardiology",
    "cardiologist": "cardiology", "heart specialist": "cardiology",
    "shortness of breath": "breathing", "dyspnea": "breathing", "dyspnoea": "breathing",
    "pump": "pumping", "pumps": "pumping",
    "myocardial infarction": "heart attack", "hypertension": "high blood pressure",
    "daily": "every day", "each day": "every day", "once a day": "every day",
    "twice": "2 times", "morning meal": "breakfast", "physician": "doctor",
    "emergency department": "emergency room", "heart is weak": "heart failure",
    "as prescribed": "as told", "as instructed": "as told", "medications": "medicine",
    "by mouth": "oral", "echo": "echocardiogram",
    "contact": "call", "phone": "call", "medication": "medicine", "tablets": "pill",
    "tablet": "pill", "pills": "pill", "walks": "walk", "walking": "walk",
}
_FILLER = set("a an the to of for in on by your my you with is was are as at it from after before "
              "should must need have take taking get go see do be and or only this that if "
              "check monitor watch keep follow up regularly home discharge".split())


def _exam_terms(text):
    from .safety import normalize_terms
    text = normalize_terms(text)
    text = re.sub(r"(?<=\d)(?=mg|mcg|ml|g\b)", " ", text)
    text = re.sub(r"\b(mg|mcg|ml|g)\s*/\s*day\b", r"\1 every day", text)
    text = re.sub(r"\b(?:once|1 time) (?:a|per) day\b", "every day", text)
    text = re.sub(r"\b(?:twice|2 times) (?:a|per) day\b", "2 times every day", text)
    text = re.sub(r"\b(?:a|an) (week|month|day|hour)\b", r"1 \1", text)
    text = re.sub(r"\b(week|month|day|hour)s\b", r"\1", text)
    for phrase, replacement in _EQUIVALENTS.items():
        text = re.sub(r"\b" + re.escape(phrase) + r"\b", replacement, text)
    return text


def supports_option(option, texts):
    """Reject missing numbers and unsupported answer components using cited memory only."""
    answer = _exam_terms(option)
    memory = _exam_terms(" ".join(texts))
    words = set(re.findall(r"\w+", memory))
    if "not" not in answer.split() and re.search(r"\bnot (?:take|use|start)\b", memory):
        return False
    amounts = r"\b\d+(?:\.\d+)?(?:\s*(?:mg|mcg|ml|g|pill|hour|day|week|month|times?)s?)?\b"
    if not set(re.findall(amounts, answer)).issubset(re.findall(amounts, memory)):
        return False
    if "2 times" in memory and "2 times" not in answer and re.search(r"\bonce\b", option, re.I):
        return False
    for timing in ("before", "after", "every day", "morning", "evening", "night", "bedtime", "next week"):
        if re.search(r"\b" + timing + r"\b", answer) and not re.search(r"\b" + timing + r"\b", memory):
            return False
    for part in re.split(r"\b(?:and|plus|with)\b|[,;]", answer):
        keywords = set(re.findall(r"\w+", part)) - _FILLER
        keywords -= {"mg", "mcg", "ml", "g", "day", "every", "times", "oral"}
        keywords = {word for word in keywords if not word.isdecimal()}
        # A general organ name cannot support a specific diagnosis on its own.
        if "heart failure" in part and "heart failure" not in memory:
            return False
        if "blood pressure" in part and "blood pressure" not in memory:
            return False
        if "heart attack" in part and "heart attack" not in memory:
            return False
        if keywords and not (keywords & words):
            return False
    return True


def _rejects_json_mode(exc) -> bool:
    text = "%s %s" % (type(exc).__name__, exc)
    return "response_format" in text or "json_object" in text or "json mode" in text.lower()


class APIPatient(_PatientPromptMixin, PatientAgent):
    """Live patient over any OpenAI-compatible chat-completions endpoint."""

    json_mode_ok = True
    seed_ok = True
    rejected_controls = {}

    def __init__(self, model: str = None, provider: str = "openai", api_key: str = None, base_url: str = None,
                 cache_dir: str = None, max_retries: int = 4, timeout: float = 60.0,
                 temp_memorize: float = 0.0, temp_dialogue: float = 0.5, temp_exam: float = 0.0,
                 item_max_words: int = 8):
        from openai import OpenAI                     # deferred: the mock path must work without it
        PatientAgent.__init__(self, seed=0)
        if provider not in PROVIDERS:
            raise ValueError("unknown PATIENT_API_PROVIDER %r - choose from %s"
                             % (provider, ", ".join(sorted(PROVIDERS))))
        spec = PROVIDERS[provider]
        self.provider = provider
        self.model = model or spec["default_model"]
        self.timeout = timeout
        self.max_retries = max_retries
        self.temp_memorize = float(temp_memorize)
        self.temp_dialogue = float(temp_dialogue)
        self.temp_exam = float(temp_exam)
        self.item_max_words = int(item_max_words)
        key = api_key or os.environ.get(spec["key_env"])
        if not key:
            raise RuntimeError(
                "provider '%s' needs %s and the environment has none. On Kaggle a Secret is not an env var until "
                "load_secrets() copies it there (notebook cell 1); off-Kaggle export it. For a deterministic "
                "offline run use PATIENT_BACKEND='mock'." % (provider, spec["key_env"]))
        headers = {"HTTP-Referer": "https://github.com/FarshadAmiri/RL_thesis", "X-Title": "NoteAid RL educator"} \
            if provider == "openrouter" else None
        self.client = OpenAI(api_key=key, base_url=base_url or spec["base_url"] or None,
                             timeout=timeout, default_headers=headers, max_retries=0)
        self.cache_dir = cache_dir
        self.cache = {}
        self.cache_path = (os.path.join(cache_dir, "patient_cache.json") if cache_dir else None)
        if self.cache_path and os.path.isfile(self.cache_path):
            try:
                self.cache = json.loads(open(self.cache_path, encoding="utf-8").read())
            except Exception:                                  # noqa: BLE001 - a torn cache is a cold cache
                self.cache = {}

    def _cache_key(self, messages, temperature, max_tokens, seed, json_mode) -> str:
        blob = json.dumps({"provider": self.provider, "model": self.model,
                           "m": [{"r": x["role"], "c": x["content"]} for x in messages],
                           "t": temperature, "n": max_tokens, "s": seed, "j": json_mode}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _generate(self, messages, temperature: float, max_tokens: int, seed, json_mode: bool = False) -> str:
        key = self._cache_key(messages, temperature, max_tokens, seed, json_mode)
        if key in self.cache:
            return self.cache[key]
        kw = {"response_format": {"type": "json_object"}} if (json_mode and APIPatient.json_mode_ok) else {}
        if seed is not None and APIPatient.seed_ok and self.provider != "metis":
            kw["seed"] = int(seed)
        completion_options, thinking_kw = chat_completion_options(self.provider, self.model, max_tokens)
        endpoint_key = (self.provider, self.model)
        for rejected in APIPatient.rejected_controls.get(endpoint_key, ()):
            thinking_kw.pop(rejected, None)
        delay = 1.0
        text = None
        for attempt in range(self.max_retries + len(thinking_kw) + 2):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=temperature,
                    extra_body=thinking_kw or None, **completion_options, **kw)
                text = (r.choices[0].message.content or "").strip()
                if not text or r.choices[0].finish_reason == "length":
                    raise ValueError("Empty or truncated patient response")
                break
            except Exception as exc:                        # noqa: BLE001 - retry transport failures
                msg = str(exc).lower()
                if kw.get("response_format") and _rejects_json_mode(exc):
                    kw.pop("response_format", None)
                    APIPatient.json_mode_ok = False
                    continue
                if "seed" in kw and "seed" in msg:
                    kw.pop("seed", None)
                    APIPatient.seed_ok = False
                    continue
                dropped = drop_rejected_control(thinking_kw, str(exc))
                if dropped:
                    seen = APIPatient.rejected_controls.setdefault(endpoint_key, set())
                    first = dropped not in seen
                    seen.add(dropped)
                    if first:
                        print("WARN: patient API endpoint rejected thinking-off control %r; will omit it for "
                              "%s/%s." % (dropped, self.provider, self.model), file=sys.stderr)
                    continue
                if "temperature" in msg and "0" in msg and temperature == 0.0:
                    temperature = 0.01
                    continue
                if getattr(exc, "status_code", None) in (401, 402, 403, 404) or attempt >= self.max_retries:
                    raise RuntimeError(f"Patient API failure: {type(exc).__name__}, HTTP {getattr(exc, 'status_code', None)}") from None
                time.sleep(min(delay, 20.0))
                delay *= 2
        if not text:
            raise RuntimeError("Patient API returned no usable text")
        self.cache[key] = text
        if self.cache_path:
            try:
                with open(self.cache_path, "w", encoding="utf-8") as fh:
                    json.dump(self.cache, fh)
            except OSError:
                pass
        return text


# --- local backend -------------------------------------------------------------------------
LOCAL_STOPS = tuple("<" + "|" + n + "|" + ">" for n in
                    ("im_end", "end", "eot_id", "eot", "end_of_turn", "instant"))
_LOCAL_MODELS = {}


def _stop_ids(tokenizer) -> list:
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
    import torch
    if not torch.cuda.is_available() or str(device).startswith("cpu"):
        return None
    i = torch.device(device).index or 0
    return (round(torch.cuda.memory_allocated(i) / 1e9, 2), round(torch.cuda.memory_reserved(i) / 1e9, 2))


def _local_support(model_id: str) -> dict:
    import json as _json
    from pathlib import Path
    import transformers
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    local = Path(model_id) / "config.json"
    if local.is_file():
        conf = _json.loads(local.read_text(encoding="utf-8"))
    else:
        from huggingface_hub import hf_hub_download
        got = hf_hub_download(model_id, "config.json", token=os.environ.get("HF_TOKEN"))
        conf = _json.loads(Path(got).read_text(encoding="utf-8"))
    mtype = str(conf.get("model_type") or "")
    sub = conf.get("text_config") or {}
    return {"model_id": model_id, "model_type": mtype or str(sub.get("model_type") or ""),
            "architectures": list(conf.get("architectures") or []),
            "multimodal": bool(conf.get("vision_config")),
            "declared": str(conf.get("transformers_version") or ""),
            "transformers": transformers.__version__,
            "supported": bool(mtype) and mtype in CONFIG_MAPPING}


def _local_hint(model_id: str, exc) -> str:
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


def _load_local_model(model_id: str, quant: str, device, dtype, kw: dict) -> tuple:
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
        m.requires_grad_(False)
        return m, name
    raise RuntimeError(_local_hint(model_id, last or RuntimeError("no AutoModel class accepted the checkpoint")))


class LocalPatient(_PatientPromptMixin, PatientAgent):
    """In-process patient checkpoint on the configured card; same lifecycle/prompts as the API backend."""

    def __init__(self, model_id: str = "Qwen/Qwen3.5-9B", device: str = "cuda:1", quant: str = "int4",
                 cache_dir: str = None, max_new_tokens: int = 160, top_p: float = 0.95,
                 temp_memorize: float = 0.0, temp_dialogue: float = 0.5, temp_exam: float = 0.0,
                 item_max_words: int = 8, max_prompt_tokens: int = 1280, dtype_name: str = "bfloat16"):
        import torch
        PatientAgent.__init__(self, seed=0)
        self.provider = "local"
        self.model = model_id
        self.quant = (quant or "int4").lower()
        if self.quant not in ("int4", "int8", "none"):
            raise ValueError("patient_local_quant must be 'int4', 'int8' or 'none', got %r" % self.quant)
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.temp_memorize = float(temp_memorize)
        self.temp_dialogue = float(temp_dialogue)
        self.temp_exam = float(temp_exam)
        self.item_max_words = int(item_max_words)
        self.max_prompt_tokens = max_prompt_tokens
        self.cache_dir = cache_dir
        self.cache = {}
        self.cache_path = (os.path.join(cache_dir, "patient_cache.json") if cache_dir else None)
        if self.cache_path and os.path.isfile(self.cache_path):
            try:
                self.cache = json.loads(open(self.cache_path, encoding="utf-8").read())
            except Exception:                                  # noqa: BLE001 - a torn cache is a cold cache
                self.cache = {}
        if self.quant != "none" and not torch.cuda.is_available():
            raise RuntimeError("quantised loading needs CUDA (bitsandbytes); use quant='none' on CPU")
        dev = torch.device(device if torch.cuda.is_available() or not str(device).startswith("cuda") else "cpu")
        self.device = dev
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
        self._template = str(getattr(self.tokenizer, "chat_template", "") or "")
        self._stop_ids = _stop_ids(self.tokenizer)
        self.thinking = "disable" if "enable_thinking" in self._template else (
            "prefill_unused95" if has_unused95(self.tokenizer) else "no_thinking_template")
        self.last_prompt_tokens = 0
        self.think_stripped = 0

    def reset(self, episode) -> str:
        self.cache = {}
        return super().reset(episode)

    def _render(self, messages) -> str:
        rendered, mode = render_messages(self.tokenizer, messages)
        self.thinking = mode
        return rendered

    @staticmethod
    def _cut_at_stop(text: str) -> str:
        for marker in LOCAL_STOPS:
            i = text.find(marker)
            if i >= 0:
                text = text[:i]
        return text.strip()

    def batch_memorize(self, inputs):
        prompts = [patient._memory_prompt(statements, memory) for patient, statements, memory in inputs]
        results = [None] * len(inputs)
        pending = list(range(len(inputs)))
        for limit in (384, 512):
            if not pending:
                break
            if limit == 512:
                for i in pending:
                    prompts[i] += ('\nReturn one complete JSON object with "items" and "not_understood". '
                                   'Use short phrases, double quotes and JSON null. No Markdown. '
                                   'Use only the nurse’s statements.')
            replies = self.generate_batch([prompts[i] for i in pending], self.temp_memorize, limit,
                                          self.seed, prefix='{"items":[' if limit == 512 else "")
            for i, raw in zip(pending, replies):
                if hasattr(inputs[i][0], "memory_debug"):
                    inputs[i][0].memory_debug.append(raw)
                results[i] = inputs[i][0]._memory_result(raw)
                if results[i] is None:
                    print(f"[patient] Invalid memory JSON, row={i}, chars={len(raw)}, limit={limit}", flush=True)
            pending = [i for i in pending if results[i] is None]
        if pending:
            raise ValueError("Invalid patient memory JSON. No reward was assigned for this dialogue.")
        return results

    def _generate(self, messages, temperature, max_tokens, seed, json_mode=False, prefix=""):
        return self.generate_batch([messages[-1]["content"]], temperature, max_tokens, seed, prefix)[0]

    def generate_batch(self, prompts, temperature, max_tokens, seed, prefix=""):
        """One shared model call with independent, left-padded patient contexts."""
        import torch
        if not prompts:
            return []
        rows = []
        for prompt in prompts:
            rendered = self._render([{"role": "user", "content": prompt}]) + prefix
            tokens = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"]
            rows.append(tokens[0, -self.max_prompt_tokens:])
        width = max(len(row) for row in rows)
        self.last_prompt_tokens = width
        ids = torch.full((len(rows), width), self.tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, -len(row):] = row
            mask[i, -len(row):] = 1
        gen_kw = {"max_new_tokens": max_tokens, "do_sample": temperature > 0,
                  "pad_token_id": self.tokenizer.pad_token_id,
                  "eos_token_id": self._stop_ids or self.tokenizer.eos_token_id,
                  **generation_kwargs(self.tokenizer)}
        if temperature > 0:
            gen_kw.update(temperature=max(0.01, temperature), top_p=self.top_p)
        with torch.no_grad(), torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext():
            if seed is not None and temperature > 0:
                if self.device.type == "cuda":
                    torch.cuda.manual_seed(int(seed))
                else:
                    torch.random.default_generator.manual_seed(int(seed))
            out = self.model_obj.generate(ids.to(self.device), attention_mask=mask.to(self.device), **gen_kw)
        texts = []
        for row in out[:, width:]:
            text = self._cut_at_stop(self.tokenizer.decode(row, skip_special_tokens=True))
            if prefix and not re.match(r'^\s*\{\s*"items"\s*:', text):
                text = prefix + text
            texts.append(text)
        return texts

    def memory_gb(self) -> float:
        got = _loaded_vram(self.device)
        return 0.0 if got is None else got[0]

    def describe(self) -> dict:
        return {"backend": "local", "model": self.model, "device": str(self.device), "quant": self.quant,
                "class": self.model_class, "thinking": self.thinking, "stop_ids": len(self._stop_ids),
                "max_new_tokens": self.max_new_tokens, "allocated_gb": self.memory_gb()}


def make_patient(cfg) -> PatientAgent:
    """The patient this configuration asks for: offline mock, a live provider endpoint, or a local card."""
    if cfg.patient_backend == "mock":
        return MockPatient(seed=cfg.seed)
    if cfg.patient_backend not in ("api", "local"):
        raise ValueError("patient_backend must be 'mock', 'api' or 'local', got %r" % cfg.patient_backend)
    cache = cfg.out_dir / "patient_cache"
    cache.mkdir(parents=True, exist_ok=True)
    if cfg.patient_backend == "local":
        import torch
        major, _ = torch.cuda.get_device_capability(cfg.patient_device)
        return LocalPatient(model_id=cfg.patient_local_model, device=cfg.patient_device,
                            dtype_name="bfloat16" if major >= 8 else "float16",
                            quant=cfg.patient_local_quant, cache_dir=str(cache),
                            max_new_tokens=cfg.patient_max_new_tokens, top_p=cfg.patient_top_p,
                            temp_memorize=cfg.patient_temp_memorize,
                            temp_dialogue=cfg.patient_temp_dialogue, temp_exam=cfg.patient_temp_exam,
                            item_max_words=cfg.memory_item_max_words)
    return APIPatient(model=cfg.patient_model, provider=cfg.patient_provider, cache_dir=None,
                      temp_memorize=cfg.patient_temp_memorize,
                      temp_dialogue=cfg.patient_temp_dialogue, temp_exam=cfg.patient_temp_exam,
                      item_max_words=cfg.memory_item_max_words)


def health_check(cfg) -> tuple:
    """One minimal round trip per format the run depends on; returns (ok, lines) and never raises."""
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
        plain = p._generate([{"role": "user", "content": "Reply with exactly the word ok."}],
                            temperature=0.0, max_tokens=8, seed=0)
        lines.append("chat: %r" % (plain or "empty")[:60])
    except Exception as exc:                                # noqa: BLE001
        return False, lines + ["chat call failed: %s: %s" % (type(exc).__name__, str(exc)[:220])]
    try:
        js = p._generate([{"role": "user", "content": 'Reply with the JSON {"answers": {"q1": "A"}} only.'}],
                         temperature=0.0, max_tokens=24, seed=0, json_mode=True)
        ok = parse_exam(js, 1) == [0]
        lines.append("json_object: %r -> parsed %s" % (js or "empty", "A" if ok else "parse-fallback")[:80])
        if not APIPatient.json_mode_ok:
            lines.append("this endpoint rejects response_format=json_object; the parser reads prose instead")
    except Exception as exc:                                # noqa: BLE001
        lines.append("json_object call failed (%s); parser falls back to prose" % type(exc).__name__)
    lines.append("model %s via %s" % (p.model, cfg.patient_provider))
    return True, lines


def _local_health(cfg) -> tuple:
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
        return False, ["PATIENT_DEVICE=%s but this session has %d CUDA device(s). Use cuda:0 for a single GPU "
                       "run (or PATIENT_BACKEND='api' / 'mock')." % (want, n)]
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
        reply = p._generate([{"role": "user", "content": "Reply with exactly the word ok."}],
                            temperature=0.0, max_tokens=8, seed=0)
        lines.append("generation: %r from %d prompt tokens" % ((reply or "empty")[:40], p.last_prompt_tokens))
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
