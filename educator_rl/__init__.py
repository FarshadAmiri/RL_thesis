"""NoteAid Educator Agent - closed-book managed-memory multi-turn GRPO training with LoRA.

Offline-importable: `config`, `data`, `prompts`, `sentences`, `memory`, `safety`, `reward`, `episode`,
`patient.MockPatient`, `grpo`, `monitor` need no GPU/peft/transformers. `train.build_policy` and
`rollout.generate_turn` need torch + a real checkpoint.
"""
from .config import (ALLOWED_WRITE_ROOT, Config, Episode, assert_writable, config_yaml_path,
                     dtype_kw, load_config_yaml)
from .data import (build_manifest, clean_ids, dataset_report, doc_id_from_filename, episode_seed,
                   list_summaries, load_episodes, map_category, parse_demographics, persona_for,
                   proxy_exam, read_mcq_file, read_summary, sections_of, slice_episodes, write_manifest)
from .episode import EpisodeRunner, play_episode
from .grpo import group_advantages, grpo_loss, per_token_kl, token_logprobs
from .memory import (CATEGORIES, Memory, apply_memory_rules, degrade, has_degradable_token,
                     item_max_words_trim, normalize_category, render_memory_text, u01)
from .monitor import (format_step_block, history_record, itemise, log_paths, log_step, read_history,
                      read_rows)
from .patient import (LOCAL_STOPS, PROVIDERS, APIPatient, LocalPatient, MockPatient, PatientAgent,
                      health_check, make_patient, parse_exam, parse_memorize, strip_think)
from .prompts import (OPENER, dialogue_prompt, educator_prompt, exam_prompt, exam_questions_block,
                      memorize_prompt)
from .reward import (flesch_kincaid_grade, grade_responses, length_penalty, list_rate, ngram_repetition,
                     shuffled_options, trajectory_reward)
from .rollout import chat_text, prompt_text, run_group, run_rollout
from .safety import build_drug_lexicon, dose_facts, gate_message, normalize_terms
from .sentences import declarative_text, is_question, split_message, split_sentences, word_count

__all__ = [
    "ALLOWED_WRITE_ROOT", "Config", "Episode", "assert_writable", "config_yaml_path", "load_config_yaml",
    "dtype_kw", "build_manifest", "clean_ids", "dataset_report", "doc_id_from_filename", "episode_seed",
    "list_summaries", "load_episodes", "map_category", "parse_demographics", "persona_for", "proxy_exam",
    "read_mcq_file", "read_summary", "sections_of", "slice_episodes", "write_manifest",
    "EpisodeRunner", "play_episode", "group_advantages", "grpo_loss", "per_token_kl", "token_logprobs",
    "CATEGORIES", "Memory", "apply_memory_rules", "degrade", "has_degradable_token",
    "item_max_words_trim", "normalize_category", "render_memory_text", "u01",
    "format_step_block", "history_record", "itemise", "log_paths", "log_step", "read_history", "read_rows",
    "LOCAL_STOPS", "PROVIDERS", "APIPatient", "LocalPatient", "MockPatient", "PatientAgent", "health_check",
    "make_patient", "parse_exam", "parse_memorize", "strip_think",
    "OPENER", "dialogue_prompt", "educator_prompt", "exam_prompt", "exam_questions_block", "memorize_prompt",
    "flesch_kincaid_grade", "grade_responses", "length_penalty", "list_rate", "ngram_repetition",
    "shuffled_options", "trajectory_reward", "chat_text", "prompt_text", "run_group", "run_rollout",
    "build_drug_lexicon", "dose_facts", "gate_message", "normalize_terms",
    "declarative_text", "is_question", "split_message", "split_sentences", "word_count",
]
