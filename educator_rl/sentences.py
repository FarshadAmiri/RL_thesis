"""Sentence splitting and the declarative / question classification the episode loop uses.

Spec Section 3: a question sentence ends with `?` or starts with tell me / can you / could you / explain /
repeat; everything else is declarative. Only declarative sentences are memorized and safety-checked.
"""
from __future__ import annotations

import re

_SENT_RE = re.compile(r"(?:[^.!?]|\.(?=\d))+(?:[.!?]+|$)", re.S)
_QUESTION_START = re.compile(r"^\s*(tell me|can you|could you|explain|repeat)\b", re.I)
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")


def split_sentences(text: str) -> list:
    """Split a message into sentences, keeping their terminal punctuation."""
    out = []
    for m in _SENT_RE.finditer(str(text or "")):
        s = m.group(0).strip()
        if s:
            out.append(s)
    return out


def is_question(sentence: str) -> bool:
    s = str(sentence or "").strip()
    if not s:
        return False
    if s.endswith("?"):
        return True
    return _QUESTION_START.search(s) is not None


def split_message(text: str) -> tuple:
    """(declaratives, questions) as lists of sentence strings."""
    decl, qs = [], []
    for s in split_sentences(text):
        (qs if is_question(s) else decl).append(s)
    return decl, qs


def declarative_text(text: str) -> str:
    return " ".join(split_message(text)[0])


def word_count(text: str) -> int:
    """Words as the reward's length budget counts them (plain whitespace-free token runs)."""
    return len(_WORD_RE.findall(str(text or "")))
