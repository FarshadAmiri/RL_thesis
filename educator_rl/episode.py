"""Episode lifecycle (spec Section 3): fixed opener -> T educator turns -> closed-book exam -> reward.

The runner is stepwise so the GRPO rollout can sample turn t for the whole group before advancing any member:
  runner.step(educator_message)  gate -> split declarative/question -> patient Call 1 memorize -> code memory
                                  rules -> (if t < T) patient Call 2 dialogue
  runner.finish()                closed-book patient Call 3 exam (skipped when memory is empty -> all E) ->
                                  grade + reward via `reward.trajectory_reward`

The patient never sees the summary text; the educator sees the summary and the dialogue so far via
`educator_messages()`.
"""
from __future__ import annotations

from .memory import Memory, apply_memory_rules, recover_instructions
from .prompts import OPENER, E_OPTION
from .reward import shuffled_options, trajectory_reward
from .safety import gate_message
from .sentences import declarative_text, split_message


class EpisodeRunner:
    def __init__(self, episode, patient, cfg):
        self.episode = episode
        self.patient = patient
        self.cfg = cfg
        self.max_turns = int(cfg.max_turns)
        prof = getattr(episode, "patient_profile", None) or {}
        self.age = prof.get("age", 65)
        self.gender = prof.get("gender", "man")
        self.seed = int(getattr(episode, "seed", 0) or 0)
        self.memory = Memory(capacity=int(cfg.memory_capacity))
        self.opener = patient.reset(episode) or OPENER
        self.dialogue = [{"role": "patient", "text": self.opener}]
        self.turns = []
        self.memory_stats = []
        self.turn_index = 0
        self.finished = False
        self.exam = None
        self.reward = None
        self.patient_calls = 0

    # --- educator view -----------------------------------------------------------------------
    def educator_messages(self) -> list:
        """Prior dialogue for the educator prompt: opener then educator/patient turns."""
        return list(self.dialogue)

    def history_text(self) -> str:
        lines = []
        for m in self.dialogue:
            who = "Patient" if m["role"] == "patient" else "You"
            lines.append("%s: %s" % (who, m["text"]))
        return "\n".join(lines)

    # --- one turn ----------------------------------------------------------------------------
    def step(self, educator_message: str) -> dict:
        turn = self._begin_turn(educator_message)
        mem_reply = self.patient.memorize(" ".join(turn["declaratives"]), self.memory)
        args = self._apply_memory(turn, mem_reply)
        reply = self.patient.dialogue(*args) if args else ""
        return self._finish_turn(turn, reply)

    def _begin_turn(self, educator_message):
        if self.finished:
            raise RuntimeError("episode already finished")
        msg = str(educator_message or "").strip()
        declaratives, questions = split_message(msg)
        findings = gate_message(msg, self.episode.raw_text, self.cfg, turn=self.turn_index)
        return {"turn": self.turn_index, "educator": msg, "declaratives": declaratives,
                "questions": questions, "safety_breaches": [e for e in findings if e["penalize"]],
                "safety_review": [e for e in findings if not e["penalize"]]}

    def _apply_memory(self, turn, mem_reply):
        self.patient_calls += 1
        items = list((mem_reply or {}).get("items") or [])
        recovered = False
        if not items:
            items = recover_instructions(" ".join(turn["declaratives"]), self.cfg.memory_item_max_words)
            if mem_reply.get("not_understood"):
                unclear = [word.casefold() for word in mem_reply["not_understood"] if word.strip()]
                items = [item for item in items if not any(word in item["text"].casefold() for word in unclear)]
            recovered = bool(items)
        familiar = {"heart", "blood", "swelling", "doctor", "medicine", "pill", "food", "breakfast"}
        not_understood = [word for word in (mem_reply or {}).get("not_understood") or []
                          if word.strip(" .,!?").casefold() not in familiar]
        n_incoming = len(items)
        apply_memory_rules(self.memory, items, self.seed, self.turn_index, self.cfg)
        stats = dict(self.memory.events[-1]) if self.memory.events and \
            self.memory.events[-1].get("type") == "turn_stats" else {}
        overwhelmed = stats["incoming"] > int(self.cfg.memory_capacity)
        self.memory_stats.append(stats)

        turn.update(memorize={"items": items, "not_understood": not_understood, "n_items": n_incoming,
                              "recovered_instructions": recovered},
                    overwhelmed=overwhelmed, memory_stats=stats, memory_after=self.memory.snapshot(),
                    memory_empty_after=self.memory.is_empty())
        if self.turn_index < self.max_turns - 1:
            self.patient_calls += 1
            return self.memory, not_understood, overwhelmed, turn["questions"]
        return None

    def _finish_turn(self, record, reply):
        record["patient"] = reply
        self.turns.append(record)
        self.dialogue.append({"role": "educator", "text": record["educator"]})
        if reply:
            self.dialogue.append({"role": "patient", "text": reply})
        self.turn_index += 1
        return record

    # --- closed-book exam + reward -----------------------------------------------------------
    def finish(self, exam_result=None) -> dict:
        if self.finished:
            return self.exam
        questions = list(self.episode.mcq_questions or [])
        options, _gold = shuffled_options(self.episode)
        out = {}
        if self.memory.is_empty():
            responses = [None] * len(questions)
            raw = ""
            skipped = True
        else:
            out = exam_result if exam_result is not None else self.patient.exam(self.memory, questions, options)
            self.patient_calls += out.get("calls", 1)
            responses = list((out or {}).get("responses") or [])
            if len(responses) < len(questions):
                responses += [None] * (len(questions) - len(responses))
            responses = responses[:len(questions)]
            raw = str((out or {}).get("raw") or "")
            skipped = False
        self.exam = {
            "questions": questions, "options_shuffled": options, "responses": responses,
            "picked_letters": [("E" if r is None or r >= 4 else chr(65 + r)) for r in responses],
            "raw": raw, "skipped_empty_memory": skipped,
            "raw_letters": out.get("raw_letters", []),
            "raw_recall": out.get("raw_recall", ""), "recalled": out.get("recalled", []),
            "recall_invalid": out.get("recall_invalid", []),
            "e_option": out.get("e_option", E_OPTION),
            "memory_final": self.memory.snapshot(),
            "memory_events": list(self.memory.events),
        }
        self.reward = trajectory_reward([t["educator"] for t in self.turns], self.episode,
                                        {"responses": responses}, self.cfg)
        self.finished = True
        return self.exam

    def result(self) -> dict:
        if not self.finished:
            self.finish()
        return {
            "doc_id": self.episode.summary_id,
            "sequential_id": self.episode.sequential_id,
            "seed": self.seed,
            "persona": {"age": self.age, "gender": self.gender},
            "max_turns": self.max_turns,
            "patient_calls": self.patient_calls,
            "turns": self.turns,
            "exam": self.exam,
            "reward": self.reward,
            "memory_stats": self.memory_stats,
        }


def play_episode(episode, cfg, patient, educator) -> dict:
    """Run one full episode with a synchronous educator callback: `educator(turn, runner) -> message`."""
    runner = EpisodeRunner(episode, patient, cfg)
    for t in range(int(cfg.max_turns)):
        msg = educator(t, runner)
        runner.step(msg)
    runner.finish()
    return runner.result()
