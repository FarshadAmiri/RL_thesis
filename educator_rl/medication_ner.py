"""CPU-only medication entity audit. Predictions never enter the reward calculation."""
from __future__ import annotations

import re
from time import perf_counter

from .safety import build_drug_lexicon, summary_drug_forms

MODEL = "d4data/biomedical-ner-all"
REVISION = "015a4050c9ac99722e61c547aa9b4282bcbedc7f"
LABELS = {"Medication", "Dosage", "Frequency", "Duration", "Administration"}


class MedicationNER:
    def __init__(self, path=MODEL):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path, revision=REVISION, use_fast=True)
        self.model = AutoModelForTokenClassification.from_pretrained(
            path, revision=REVISION, use_safetensors=True).to("cpu").eval()
        self.labels = self.model.config.id2label
        if not self.tokenizer.is_fast or "B-Medication" not in self.labels.values():
            raise ValueError("Expected medication labels and a tokenizer with character offsets.")

    def extract(self, texts):
        results = []
        for start in range(0, len(texts), 4):
            batch = texts[start:start + 4]
            inputs = self.tokenizer(batch, padding=True, truncation=True, max_length=512,
                                    return_offsets_mapping=True, return_tensors="pt")
            offsets = inputs.pop("offset_mapping").tolist()
            words = [inputs.word_ids(i) for i in range(len(batch))]
            with self.torch.inference_mode():
                logits = self.model(**inputs).logits
                scores, ids = logits.softmax(-1).max(-1)
            for text, spans, word_ids, tokens, confidence in zip(batch, offsets, words, ids.tolist(), scores.tolist()):
                entities = []
                previous = None
                for i, ((left, right), token, score) in enumerate(zip(spans, tokens, confidence)):
                    # The model often labels only the first wordpiece of a drug name.
                    if word_ids[i] is not None and i and word_ids[i] == word_ids[i - 1]:
                        if previous:
                            entities[-1]["end"] = right
                        continue
                    prefix, _, label = self.labels[token].partition("-")
                    if left == right or label not in LABELS:
                        previous = None
                        continue
                    if prefix == "I" and previous == label:
                        entity = entities[-1]
                        entity["end"] = right
                        entity["score"] = min(entity["score"], round(score, 4))
                    else:
                        entities.append({"label": label, "start": left, "end": right, "score": round(score, 4)})
                    previous = label
                for entity in entities:
                    entity["text"] = text[entity["start"]:entity["end"]]
                results.append(entities)
        return results

    def annotate(self, members, summary, cfg):
        turns = [turn for member in members for turn in member["turns"]]
        start = perf_counter()
        entities = self.extract([turn["educator"] for turn in turns])
        known = build_drug_lexicon(cfg)
        present = summary_drug_forms(summary, cfg)
        for turn, spans in zip(turns, entities, strict=True):
            turn["ner_entities"] = spans
            for span in spans:
                name = span["text"].casefold().strip()
                if span["label"] != "Medication" or span["score"] < 0.9:
                    continue
                if not re.fullmatch(r"[a-z][a-z-]{3,}", name) or name in known or name in present:
                    continue
                if name in {"medicine", "medicines", "medications", "medication", "pills", "pill",
                            "drug", "drugs", "tablet", "tablets", "antibiotic", "antibiotics",
                            "diuretic", "diuretics", "steroid", "steroids", "vitamin", "vitamins",
                            "beta-blocker", "blocker", "immunosuppressant", "immunosuppressants"}:
                    continue
                if not re.search(r"\b" + re.escape(name) + r"\b", summary, re.I):
                    span["review"] = "unlisted_ner_candidate"
        return round(perf_counter() - start, 4)
