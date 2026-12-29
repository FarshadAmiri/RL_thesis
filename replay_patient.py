"""Replay a fixed sample locally with Ollama. No educator generation or weight updates."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.request import Request, urlopen

from educator_rl.config import Config, Episode, PKG_ROOT, load_config_yaml
from educator_rl.episode import EpisodeRunner
from educator_rl.memory import Memory, render_memory_text
from educator_rl.patient import PatientAgent, _PatientPromptMixin, parse_exam
from educator_rl.prompts import exam_prompt
from educator_rl.reward import grade_responses


SAMPLE = {
    "train_012": [("34121486", 1), ("34121486", 0), ("30633209", 1), ("32687096", 1),
                  ("27980283", 2), ("31277136", 3)],
    "train_013": [("33442925", 2), ("33442925", 0), ("28707292", 1), ("28883252", 1),
                  ("29602943", 0), ("38241553_1", 1)],
}


class OllamaPatient(_PatientPromptMixin, PatientAgent):
    def _generate(self, messages, temperature, max_tokens, seed, json_mode=False):
        body = {"model": "qwen3.5:9b", "messages": messages, "stream": False, "think": False,
                "options": {"seed": seed, "temperature": temperature, "num_predict": max_tokens}}
        if json_mode:
            body["format"] = "json"
        request = Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=300) as response:
            return json.load(response)["message"]["content"]


def replay(row, cfg, patient):
    quiz = row["mcq"]
    episode = Episode(summary_id=row["doc_id"], raw_text="", seed=row["seed"],
                      patient_profile=row["persona"], mcq_questions=quiz["questions"],
                      mcq_options=quiz["options_unshuffled"], gold_answers=quiz["gold_indices_unshuffled"],
                      mcq_categories=quiz["categories"])
    patient.reset(episode)
    old = Memory(cfg.memory_capacity)
    old.items = row["final_memory"]
    questions, options = quiz["questions"], quiz["options_shuffled"]

    def evaluate(memory, baseline=False):
        if memory.is_empty():
            exam = {"responses": [None] * len(questions), "skipped_empty_memory": True}
        elif baseline:
            prompt = exam_prompt(patient.age, patient.gender, render_memory_text(memory), questions, options)
            raw = patient._generate([{"role": "user", "content": prompt}], 0.0,
                                    64 + 32 * len(questions), patient.seed, json_mode=True)
            exam = {"responses": parse_exam(raw, len(questions)), "raw": raw}
        else:
            exam = patient.exam(memory, questions, options)
        return {**exam, "grade": grade_responses(episode, exam["responses"], cfg)}

    baseline = evaluate(old, baseline=True)
    new_exam = evaluate(old)
    runner = EpisodeRunner(episode, patient, cfg)
    for turn in row["dialogue"]:
        statements = " ".join(turn["declaratives"])
        record = {"declaratives": turn["declaratives"], "questions": turn["questions"]}
        runner._apply_memory(record, patient.memorize(statements, runner.memory))
        runner.turn_index += 1
    return {"doc_id": row["doc_id"], "group": row["group"], "old_memory": old.snapshot(),
            "new_memory": runner.memory.snapshot(), "baseline": baseline, "new_exam": new_exam,
            "new_memory_and_exam": evaluate(runner.memory)}


def main():
    settings = load_config_yaml()["memory"]
    cfg = Config(memory_capacity=settings["capacity"], memory_item_max_words=settings["item_max_words"],
                 memory_p_base=settings["p_base"], memory_p_step=settings["p_step"],
                 memory_p_max=settings["p_max"])
    patient = OllamaPatient()
    patient.item_max_words = cfg.memory_item_max_words
    output = PKG_ROOT / "output" / "patient_replay"
    output.mkdir(parents=True, exist_ok=True)
    for run, cases in SAMPLE.items():
        path = next((PKG_ROOT / "output" / run / "logs").glob("episodes_history.jsonl*"))
        with path.open() as stream:
            rows = {(row["doc_id"], row["group"]): row for row in map(json.loads, stream)}
        for doc, group in cases:
            result = replay(rows[doc, group], cfg, patient)
            target = output / f"{run}_{doc}_{group}.json"
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2, ensure_ascii=False))
            temp.replace(target)
            print(target.name, *(round(result[key]["grade"]["S"], 3)
                                 for key in ("baseline", "new_exam", "new_memory_and_exam")), flush=True)


if __name__ == "__main__":
    main()
