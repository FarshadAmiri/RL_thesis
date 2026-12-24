"""Shared LLM helpers: OpenAI-compatible calls with thinking disabled, and chat-template rendering.

Thinking must stay off for every model (spec Section 10.3): the educator (local LoRA policy), the patient
(API or local), and the offline generators (MCQ extraction, SFT teacher/filter). This module centralises the
layers that enforce it:
  1. request-level switches (chat_template_kwargs.enable_thinking / reasoning_effort / OpenRouter reasoning),
  2. local chat-template rendering with enable_thinking=False, or an immediate `<unused95>` prefill for
     reasoning models such as MedGemma 1.5 whose template has no enable_thinking toggle,
  3. generation-time banning of reasoning marker token ids (`bad_words_ids`) in local generate calls,
  4. post-generation stripping of `<think>`, `<unused94>`...`<unused95>` and channel blocks plus a hard
     assertion that no reasoning marker leaks into any parser or log.
"""
from __future__ import annotations

import json
import os
import re
import time

PROVIDERS = {
    "metis": {"base_url": "https://api.metisai.ir/openai/v1", "key_env": "METIS_API_KEY", "default_model": "gpt-4o-mini"},
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY", "default_model": "gpt-4o-mini"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "default_model": "llama-3.3-70b-versatile"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY",
                   "default_model": "meta-llama/llama-3.3-70b-instruct"},
    "vllm": {"base_url": "http://localhost:8002/v1", "key_env": "VLLM_API_KEY", "default_model": "local"},
}


THINK_SPANS = (("<think>", "</think>"), ("<unused94>", "<unused95>"),
               ("<|channel>", "<channel|>"))
THINK_TOKENS = ("<think>", "</think>", "<|channel>", "<channel|>", "<unused94>", "<unused95>")


def thinking_token_ids(tokenizer) -> list:
    """Vocabulary ids of reasoning/channel markers that generation must never emit."""
    cached = getattr(tokenizer, "_thinking_bad_ids_cache", None)
    if cached is not None:
        return list(cached)
    vocab = None
    try:
        got = tokenizer.get_vocab()
        vocab = got if isinstance(got, dict) else None
    except Exception:                                        # noqa: BLE001 - not every fake tokenizer has one
        vocab = None
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    unk = getattr(tokenizer, "unk_token_id", None)
    ids = set()
    for tok in THINK_TOKENS:
        found = vocab.get(tok) if vocab is not None else None
        if found is None and callable(conv):
            try:
                found = conv(tok)
            except Exception:                                # noqa: BLE001
                found = None
        if isinstance(found, int) and found >= 0 and found != unk:
            ids.add(int(found))
    out = sorted(ids)
    try:
        tokenizer._thinking_bad_ids_cache = tuple(out)
    except Exception:                                        # noqa: BLE001 - frozen tokenizer
        pass
    return out


def generation_kwargs(tokenizer) -> dict:
    """HF generate kwargs that hard-ban thinking tokens and keep KV caching on while training uses gc."""
    kw = {"use_cache": True}
    ids = thinking_token_ids(tokenizer)
    if ids:
        kw["bad_words_ids"] = [[i] for i in ids]
    return kw


def strip_think(text: str) -> str:
    """Remove any reasoning block (`<think>` or MedGemma `<unused94>`...`<unused95>`) from a completion."""
    cleaned = str(text or "")
    for start_tag, end_tag in THINK_SPANS:
        cleaned = re.sub(re.escape(start_tag) + r"[\s\S]*?" + re.escape(end_tag) + r"\s*", "",
                         cleaned, flags=re.I)
    for start_tag, end_tag in THINK_SPANS:
        if start_tag in cleaned.lower():
            cleaned = re.split(re.escape(start_tag), cleaned, flags=re.I)[0]
        if end_tag in cleaned.lower():
            cleaned = re.split(re.escape(end_tag), cleaned, flags=re.I)[-1]
    return cleaned.strip()


def had_think(text: str) -> bool:
    low = str(text or "").lower()
    return any(tag in low for pair in THINK_SPANS for tag in pair)


def clean_output(raw: str, who: str = "model") -> str:
    """Strip reasoning markers, warn if any appeared, and assert none remain."""
    if had_think(raw):
        print("WARN: %s reply contained thinking markers; stripped (thinking must stay off)." % who, flush=True)
    out = strip_think(raw)
    assert not had_think(out), "thinking block leaked into %s output" % who
    return out


def has_unused95(tokenizer) -> bool:
    """True when the tokenizer vocabulary has MedGemma's thought-end token `<unused95>`."""
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    unk = getattr(tokenizer, "unk_token_id", None)
    if callable(conv):
        try:
            i = conv("<unused95>")
            if isinstance(i, int) and i >= 0 and i != unk:
                return True
        except Exception:                                      # noqa: BLE001 - fall through to get_vocab
            pass
    vocab = getattr(tokenizer, "get_vocab", None)
    if callable(vocab):
        try:
            return "<unused95>" in vocab()
        except Exception:                                      # noqa: BLE001
            pass
    return False


def _prefill_if_needed(tokenizer, rendered: str, mode: str):
    """Append `<unused95>` immediately to a rendered assistant prompt to close MedGemma's thought channel."""
    checkpoint = str(getattr(tokenizer, "name_or_path", "")).lower().rstrip("/")
    is_medgemma_v1 = checkpoint.endswith("/medgemma-4b-it") or checkpoint == "medgemma-4b-it"
    if not is_medgemma_v1 and has_unused95(tokenizer):
        return rendered + "<unused95>", "prefill_unused95"
    return rendered, mode


def extract_json(raw: str):
    """Parse JSON, tolerating a fenced code block or prose around the object."""
    text = strip_think(raw)
    try:
        return json.loads(text)
    except Exception:                                          # noqa: BLE001 - fall through to brace slicing
        pass
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.I)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip())
        except Exception:                                      # noqa: BLE001
            pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except Exception:                                      # noqa: BLE001
            return None
    start, end = text.find("["), text.rfind("]")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except Exception:                                      # noqa: BLE001
            return None
    return None


def thinking_controls(provider: str) -> dict:
    """Provider-specific request fields that switch thinking/reasoning off (spec 10.3)."""
    p = (provider or "openai").strip().lower()
    fields = {"chat_template_kwargs": {"enable_thinking": False}}
    if p in ("openai", "groq"):
        fields["reasoning_effort"] = "none"
    elif p == "openrouter":
        fields["reasoning"] = {"enabled": False}
    return fields


def chat_completion_options(provider: str, model: str, max_tokens: int) -> tuple[dict, dict]:
    """Use native OpenAI request fields for current reasoning-capable models."""
    if provider in ("openai", "metis") and model.startswith("gpt-4o"):
        return {"max_completion_tokens": max_tokens}, {}
    if provider == "openai" and model.startswith(("gpt-5", "gpt-6")):
        return {"max_completion_tokens": max_tokens, "reasoning_effort": "none"}, {}
    return {"max_tokens": max_tokens}, thinking_controls(provider)


def drop_rejected_control(controls: dict, error_message: str) -> str:
    """Pop one thinking-control field an endpoint rejected; returns its name ('' if none matched)."""
    low = str(error_message or "").lower()
    if not controls:
        return ""
    for key in list(controls):
        k = key.lower()
        hit = k in low
        if key == "chat_template_kwargs" and ("chat_template" in low or "enable_thinking" in low):
            hit = True
        if key == "reasoning" and "reasoning" in low:
            hit = True
        if hit:
            controls.pop(key)
            return key
    if "extra" in low and "not permitted" in low:
        key = next(iter(controls))
        controls.pop(key)
        return key
    if any(tag in low for tag in ("unsupported", "unknown", "unrecognized", "invalid parameter",
                                  "not permitted", "extra fields")):
        key = next(iter(controls))
        controls.pop(key)
        return key
    return ""


def render_chat_prompt(tokenizer, prompt: str):
    """Render one user prompt through the tokenizer's chat template with thinking disabled.

    Returns (rendered_text, mode). Plain tokenizers without a chat template get the prompt unchanged.
    """
    text = str(prompt or "")
    tpl = str(getattr(tokenizer, "chat_template", "") or "")
    apply = getattr(tokenizer, "apply_chat_template", None)
    if not tpl or not callable(apply):
        return text, "plain"
    messages = [{"role": "user", "content": text}]
    if "enable_thinking" in tpl:
        for kwargs in ({"enable_thinking": False},
                       {"chat_template_kwargs": {"enable_thinking": False}}):
            try:
                out = apply(messages, tokenize=False, add_generation_prompt=True, **kwargs)
                if isinstance(out, str) and out.strip():
                    return out, "disable"
            except Exception:                                  # noqa: BLE001 - try the next call shape
                continue
        try:
            out = apply(messages, tokenize=False, add_generation_prompt=True)
            if isinstance(out, str) and out.strip():
                return _prefill_if_needed(tokenizer, out, "disable_unsupported")
        except Exception:                                      # noqa: BLE001
            pass
        return text, "plain"
    try:
        out = apply(messages, tokenize=False, add_generation_prompt=True)
        if isinstance(out, str) and out.strip():
            return _prefill_if_needed(tokenizer, out, "no_thinking_template")
    except Exception:                                          # noqa: BLE001
        pass
    return text, "plain"


def render_messages(tokenizer, messages):
    """Render a chat message list with thinking disabled; returns (text, mode)."""
    tpl = str(getattr(tokenizer, "chat_template", "") or "")
    apply = getattr(tokenizer, "apply_chat_template", None)
    if not tpl or not callable(apply):
        body = "\n\n".join("%s: %s" % (m["role"], m["content"]) for m in messages)
        return body + "\n\nassistant:\n", "plain"
    if "enable_thinking" in tpl:
        for kwargs in ({"enable_thinking": False},
                       {"chat_template_kwargs": {"enable_thinking": False}}):
            try:
                out = apply(messages, tokenize=False, add_generation_prompt=True, **kwargs)
                if isinstance(out, str) and out.strip():
                    return out, "disable"
            except Exception:                                  # noqa: BLE001
                continue
        try:
            out = apply(messages, tokenize=False, add_generation_prompt=True)
            if isinstance(out, str) and out.strip():
                return _prefill_if_needed(tokenizer, out, "disable_unsupported")
        except Exception:                                      # noqa: BLE001
            pass
        return str(messages[-1].get("content", "")), "plain"
    try:
        out = apply(messages, tokenize=False, add_generation_prompt=True)
        if isinstance(out, str) and out.strip():
            return _prefill_if_needed(tokenizer, out, "no_thinking_template")
    except Exception:                                          # noqa: BLE001
        pass
    body = "\n\n".join("%s: %s" % (m["role"], m["content"]) for m in messages)
    return body + "\n\nassistant:\n", "plain"


class ChatClient:
    """Minimal OpenAI-compatible chat client with thinking switched off and retry/fallback handling."""

    def __init__(self, provider: str = "openai", model: str = None, api_key: str = None,
                 base_url: str = None, timeout: float = 120.0, max_retries: int = 4):
        from openai import OpenAI
        self.provider = (provider or "openai").strip().lower()
        if self.provider not in PROVIDERS:
            raise ValueError("unknown provider %r - choose from %s"
                             % (provider, ", ".join(sorted(PROVIDERS))))
        spec = PROVIDERS[self.provider]
        self.model = model or spec["default_model"]
        key = api_key or os.environ.get(spec["key_env"]) or ("local" if self.provider == "vllm" else None)
        if not key:
            raise RuntimeError("provider '%s' needs %s; set the environment variable / Kaggle secret."
                               % (self.provider, spec["key_env"]))
        headers = {"HTTP-Referer": "https://github.com/FarshadAmiri/RL_thesis",
                   "X-Title": "NoteAid RL educator"} if self.provider == "openrouter" else None
        self.client = OpenAI(api_key=key, base_url=base_url or spec["base_url"] or None,
                             timeout=timeout, default_headers=headers)
        self.timeout = timeout
        self.max_retries = max_retries
        self.json_mode_ok = True
        self.seed_ok = True
        self.thinking_dropped = []

    def complete(self, messages, temperature: float = 0.0, max_tokens: int = 1024,
                 json_mode: bool = False, seed: int = None, who: str = "model") -> str:
        kw = {}
        if json_mode and self.json_mode_ok:
            kw["response_format"] = {"type": "json_object"}
        if seed is not None and self.seed_ok:
            kw["seed"] = int(seed)
        completion_options, controls = chat_completion_options(self.provider, self.model, max_tokens)
        delay = 1.0
        text = None
        for attempt in range(self.max_retries + 8):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=temperature,
                    extra_body=controls or None, **completion_options, **kw)
                text = (r.choices[0].message.content or "").strip()
                break
            except Exception as exc:                           # noqa: BLE001 - provider errors are text
                msg = str(exc)
                low = msg.lower()
                if kw.get("response_format") and ("response_format" in low or "json_object" in low
                                                   or "json mode" in low):
                    kw.pop("response_format", None)
                    self.json_mode_ok = False
                    continue
                if "seed" in kw and ("seed" in low or "unknown" in low or "unsupported" in low):
                    kw.pop("seed", None)
                    self.seed_ok = False
                    continue
                dropped = drop_rejected_control(controls, msg)
                if dropped:
                    self.thinking_dropped.append(dropped)
                    print("WARN: endpoint %s rejected thinking-off control %r; retrying without it."
                          % (self.provider, dropped), flush=True)
                    continue
                if "temperature" in low and "0" in low and temperature == 0.0:
                    temperature = 0.01
                    continue
                if attempt >= self.max_retries:
                    raise RuntimeError("%s API failed after %d attempts: %s"
                                       % (self.provider, attempt + 1, msg[:400]))
                if "rate" in low or "429" in low or "timeout" in low or "connection" in low:
                    time.sleep(min(delay, 20.0))
                    delay *= 2
                    continue
                delay = min(delay * 2, 20.0)
                time.sleep(delay)
        return clean_output(text or "", who=who)
