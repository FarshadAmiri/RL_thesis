"""Central configuration for the NoteAid educator GRPO training notebook.

Every value is env-overridable so the same module runs as a 20-episode smoke test on a laptop CPU and as the
full Kaggle T4 run without editing code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# PKG_ROOT resolves from __file__ when imported as a module and from the working directory when this source is
# inlined into the notebook (a .ipynb cell has no __file__). On Kaggle the cwd is /kaggle/working.
PKG_ROOT = (Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd())
CODE_QODER = PKG_ROOT.parent                                # code_Qoder

# --- write guard ---------------------------------------------------------------
# The user's standing rule is that this agent writes only inside code_Qoder, and the subfolder for this task
# was set to code_Qoder/noteaid_rl. Paths resolving upward by folder-name matching is how a previous harness
# climbed into another agent's tree, so every write goes through assert_writable().
ALLOWED_WRITE_ROOT = Path(os.environ.get("NOTEAID_OUT_DIR", PKG_ROOT / "output")).resolve()


def assert_writable(path) -> Path:
    p = Path(path).resolve()
    if ALLOWED_WRITE_ROOT != p and ALLOWED_WRITE_ROOT not in p.parents:
        raise PermissionError("refusing to write outside %s: %s" % (ALLOWED_WRITE_ROOT, p))
    return p


def _env(name, default, cast=None):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return cast(raw) if cast else raw


@dataclass
class Config:
    # --- models ---------------------------------------------------------------
    educator_model_id: str = _env("EDUCATOR_MODEL", "meta-llama/Llama-3.2-3B-Instruct")
    patient_model: str = _env("PATIENT_MODEL", "gpt-4o-mini")
    patient_backend: str = _env("PATIENT_BACKEND", "mock")        # mock | openai

    # --- LoRA -----------------------------------------------------------------
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj")

    # --- GRPO -----------------------------------------------------------------
    num_generations: int = int(_env("GRPO_GROUP_SIZE", 8))      # G, rollouts per prompt (spec said 4: std too noisy)
    max_turns: int = int(_env("MAX_DIALOGUE_TURNS", 5))
    learning_rate: float = float(_env("GRPO_LR", 5e-6))
    beta_kl: float = float(_env("GRPO_BETA", 0.04))                # KL(pi_theta || pi_ref) weight
    clip_epsilon: float = 0.2
    max_prompt_len: int = 1024
    max_completion_len: int = 256
    gradient_accumulation_steps: int = 4
    inner_epochs: int = int(_env("GRPO_INNER_EPOCHS", 1))          # optimisation passes per rollout batch
    temperature: float = 0.9                                       # policy sampling during rollout
    top_p: float = 0.95
    adv_eps: float = 1e-8
    # A group whose rewards are identical carries no relative signal: A_i = 0 for every member.
    skip_zero_variance_groups: bool = True

    # --- reward shape ---------------------------------------------------------
    target_grade_max: float = 8.0        # Flesch-Kincaid grade ceiling for patient-facing prose
    max_words_per_turn: int = 150
    w_readability: float = 0.2
    w_length_penalty: float = 0.1
    w_process: float = 0.1
    safety_penalty: float = -1.0

    # --- data -----------------------------------------------------------------
    # Env overrides exist because the notebook runs on Kaggle, where none of the thesis tree is present:
    # attach the summaries as a dataset and point MULTISYNDS_DIR at its .../en folder.
    multisyn_ds_dir: Path = Path(_env("MULTISYNDS_DIR", CODE_QODER.parent / "datasets/MultiSynDS/MultiSynDS_data/en"))
    clean_ids_json: Path = Path(_env("CLEAN_IDS_JSON", CODE_QODER / "pruning/p3/pruning_results/clean_dataset_ids.json"))
    kg_dir: Path = Path(_env("KG_DIR", CODE_QODER / "pruning/p3/KGs"))
    local_data_dir: Path = Path(_env("NOTE_AID_DATA_DIR", PKG_ROOT / "data"))   # optional user-supplied overrides
    out_dir: Path = Path(_env("OUTPUT_DIR", ALLOWED_WRITE_ROOT))

    # --- runtime --------------------------------------------------------------
    seed: int = int(_env("SEED", 1234))
    max_episodes: int = int(_env("MAX_EPISODES", 20))             # 20-unit smoke is the project rule
    device: str = _env("DEVICE", "auto")
    bf16: bool = _env("BF16", "1") not in ("0", "false", "False")
    log_every: int = 1

    def __post_init__(self):
        self.multisyn_ds_dir = Path(self.multisyn_ds_dir)
        self.clean_ids_json = Path(self.clean_ids_json)
        self.kg_dir = Path(self.kg_dir)
        self.local_data_dir = Path(self.local_data_dir)
        self.out_dir = assert_writable(self.out_dir)
        if self.num_generations < 2:
            raise ValueError("GRPO needs num_generations >= 2 to form a group")

    @property
    def is_mock(self) -> bool:
        return self.patient_backend == "mock"


@dataclass
class Episode:
    """One training episode: a discharge summary plus everything the reward function needs."""
    summary_id: str
    raw_text: str
    mcq_questions: list = field(default_factory=list)
    gold_answers: list = field(default_factory=list)
    patient_profile: dict = field(default_factory=dict)
    kg_contraindications: list = field(default_factory=list)
    key_topics: list = field(default_factory=list)
    mcq_is_proxy: bool = False
