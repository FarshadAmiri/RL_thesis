"""NoteAid Educator Agent - multi-turn GRPO training with LoRA.

Offline-importable: `config`, `data`, `patient.MockPatient`, `rewards`, `grpo.group_advantages`, `monitor` need
no GPU, no peft and no trl. `train.build_policy` and `rollout.generate_turn` need torch + a real checkpoint.
"""
from .config import ALLOWED_WRITE_ROOT, Config, Episode, assert_writable
from .data import (blocked_drugs, build_manifest, clean_ids, coverage_topics, dataset_report,
                   doc_id_from_filename, list_summaries, load_episodes, load_kg_contraindications,
                   parse_demographics, proxy_questions, read_mcq_file, read_summary, sections_of,
                   slice_episodes, suspicious_gold, gold_is_parenteral, write_manifest)
from .grpo import group_advantages, grpo_loss, per_token_kl, token_logprobs
from .monitor import format_step_block, history_record, itemise, log_paths, log_step, read_history, read_rows
from .patient import (LOCAL_STOPS, PROVIDERS, APIPatient, LocalPatient, MockPatient, PatientAgent,
                      health_check, jargon_hits, letter_to_index, make_patient, parse_answers)
from .rewards import (cui_forms, drug_lexicon, flesch_kincaid_grade, hallucination_term, length_term,
                      mcq_accuracy, readability_band, safety_breaches, safety_measured, trajectory_reward,
                      word_count)
from .rollout import chat_text, run_group, run_rollout

__all__ = [
    "ALLOWED_WRITE_ROOT", "Config", "Episode", "assert_writable",
    "blocked_drugs", "clean_ids", "coverage_topics", "dataset_report", "doc_id_from_filename",
    "list_summaries", "load_episodes", "load_kg_contraindications", "parse_demographics",
    "proxy_questions", "read_mcq_file", "read_summary", "sections_of", "suspicious_gold",
    "gold_is_parenteral", "build_manifest", "slice_episodes", "write_manifest",
    "group_advantages", "grpo_loss", "per_token_kl", "token_logprobs",
    "log_paths", "log_step", "read_rows", "read_history", "itemise", "history_record",
    "format_step_block",
    "MockPatient", "APIPatient", "LocalPatient", "LOCAL_STOPS", "PatientAgent", "PROVIDERS",
    "health_check", "make_patient",
    "parse_answers", "letter_to_index", "jargon_hits",
    "flesch_kincaid_grade", "length_term", "mcq_accuracy", "readability_band", "safety_breaches",
    "trajectory_reward", "word_count", "drug_lexicon", "cui_forms", "hallucination_term", "safety_measured",
    "chat_text", "run_group", "run_rollout",
]
