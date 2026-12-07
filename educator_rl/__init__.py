"""NoteAid Educator Agent - multi-turn GRPO training with LoRA.

Offline-importable: `config`, `data`, `patient.MockPatient`, `rewards`, `grpo.group_advantages` need no GPU,
no peft and no trl. `train.build_policy` and `rollout.generate_turn` need torch + a real checkpoint.
"""
from .config import ALLOWED_WRITE_ROOT, Config, Episode, assert_writable
from .data import (blocked_drugs, clean_ids, coverage_topics, list_summaries, load_episodes,
                   load_kg_contraindications, proxy_questions, read_summary, sections_of)
from .grpo import group_advantages, grpo_loss, per_token_kl, token_logprobs
from .patient import MockPatient, OpenAIPatient, PatientAgent, make_patient
from .rewards import (flesch_kincaid_grade, length_term, readability_term, safety_breaches,
                      trajectory_reward, word_count)
from .rollout import chat_text, run_group, run_rollout

__all__ = [
    "ALLOWED_WRITE_ROOT", "Config", "Episode", "assert_writable",
    "blocked_drugs", "clean_ids", "coverage_topics", "list_summaries", "load_episodes",
    "load_kg_contraindications", "proxy_questions", "read_summary", "sections_of",
    "group_advantages", "grpo_loss", "per_token_kl", "token_logprobs",
    "MockPatient", "OpenAIPatient", "PatientAgent", "make_patient",
    "flesch_kincaid_grade", "length_term", "readability_term", "safety_breaches",
    "trajectory_reward", "word_count",
    "chat_text", "run_group", "run_rollout",
]
