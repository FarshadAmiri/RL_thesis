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


def _first_existing(*cands):
    """First path that exists, else the first candidate (so the error message names the intended location)."""
    for c in cands:
        if Path(c).exists():
            return Path(c)
    return Path(cands[0])


# --- write guard ---------------------------------------------------------------
# The user's standing rule is that this agent writes only inside code_Qoder, and the subfolder for this task
# is code_Qoder/RL. Paths resolving upward by folder-name matching is how a previous harness climbed into
# another agent's tree, so every write goes through assert_writable().
ALLOWED_WRITE_ROOT = Path(os.environ.get("RL_OUT_DIR", PKG_ROOT / "output")).resolve()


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
    # V2 spec defaults the educator to Gemma-2-4B-it. It is a gated checkpoint, so an HF_TOKEN secret is
    # needed; EDUCATOR_MODEL=meta-llama/Llama-3.2-3B-Instruct or qwen/Qwen2.5-3B-Instruct swap it out.
    educator_model_id: str = _env("EDUCATOR_MODEL", "google/gemma-2-4b-it")
    patient_model: str = _env("PATIENT_MODEL", "gpt-4o-mini")
    patient_backend: str = _env("PATIENT_BACKEND", "mock")        # mock | openai
    # GRPO compares the G members of one group, so they must face the same patient. The V2 spec asked for 0.7;
    # that makes A_i partly a measure of patient luck, so the default is greedy + a transcript cache.
    patient_temperature: float = float(_env("PATIENT_TEMPERATURE", 0.0))

    # --- LoRA -----------------------------------------------------------------
    lora_r: int = int(_env("LORA_R", 16))
    lora_alpha: int = int(_env("LORA_ALPHA", 32))
    lora_dropout: float = float(_env("LORA_DROPOUT", 0.05))
    lora_target_modules: tuple = tuple(
        s.strip() for s in _env("LORA_TARGETS", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj").split(","))

    # --- GRPO -----------------------------------------------------------------
    num_generations: int = int(_env("GRPO_GROUP_SIZE", 4))      # G, rollouts per episode (V2 spec: 4)
    max_turns: int = int(_env("MAX_DIALOGUE_TURNS", 5))
    learning_rate: float = float(_env("GRPO_LR", 5e-6))
    beta_kl: float = float(_env("GRPO_BETA", 0.04))                # KL(pi_theta || pi_ref) weight
    clip_epsilon: float = float(_env("GRPO_CLIP", 0.2))
    max_prompt_len: int = int(_env("MAX_PROMPT_LEN", 1024))
    max_completion_len: int = int(_env("MAX_COMPLETION_LEN", 256))
    gradient_accumulation_steps: int = int(_env("GRAD_ACCUM", 4))
    inner_epochs: int = int(_env("GRPO_INNER_EPOCHS", 1))          # optimisation passes per rollout batch
    temperature: float = 0.9                                       # policy sampling during rollout
    top_p: float = 0.95
    adv_eps: float = 1e-8
    # A group whose rewards are identical carries no relative signal: A_i = 0 for every member.
    skip_zero_variance_groups: bool = True

    # --- reward shape (V2: outcome + 0.2*readability_band - length_excess - safety breach) ---
    target_grade_lo: float = 6.0       # FKGL inside [lo, hi] scores readability 1.0
    target_grade_hi: float = 8.0
    grade_band_slope: float = 0.1      # 1.0 - |grade - centre| * slope, floored at 0
    max_words_per_turn: int = 200      # V2 penalises only the excess over this, 0.005 per word
    length_pen_per_word: float = 0.005
    w_readability: float = 0.2         # applied once, to a term already bounded 0..1
    safety_penalty: float = -1.0

    # --- data -----------------------------------------------------------------
    # RL_data/<doc_id>_transformed_step1.txt + MCQ_jsons/<doc_id>.json, joined on doc_id. Locally it sits next
    # to this package; on Kaggle it is the attached dataset farshadamiri/rl-data under /kaggle/input/rl-data.
    rl_data_dir: Path = Path(_env("RL_DATA_DIR", _first_existing(PKG_ROOT / "RL_data", "/kaggle/input/rl-data")))
    summaries_subdir: str = _env("SUMMARIES_SUBDIR", "MultisynDS_clean_en")
    mcq_subdir: str = _env("MCQ_SUBDIR", "MCQ_jsons")
    # The dataset ships 1000 ids but p3 pruning removed 25 of them; this decides whether that filter applies.
    use_clean_filter: bool = _env("USE_CLEAN_FILTER", "1") not in ("0", "false", "False")
    multisyn_ds_dir: Path = Path(_env("MULTISYNDS_DIR", CODE_QODER.parent / "datasets/MultiSynDS/MultiSynDS_data/en"))
    clean_ids_json: Path = Path(_env("CLEAN_IDS_JSON", CODE_QODER / "pruning/p3/pruning_results/clean_dataset_ids.json"))
    kg_dir: Path = Path(_env("KG_DIR", CODE_QODER / "pruning/p3/KGs"))
    local_data_dir: Path = Path(_env("RL_EXTRA_DATA_DIR", PKG_ROOT / "data"))   # optional hand-written overrides
    out_dir: Path = ALLOWED_WRITE_ROOT
    checkpoint_dir: Path = ALLOWED_WRITE_ROOT / "checkpoints"
    log_dir: Path = ALLOWED_WRITE_ROOT / "logs"
    # Optional mount of a previous run's adapter, so training resumes across Kaggle sessions instead of restarting.
    previous_run_checkpoint: Path = Path(_env("PREV_CKPT_DIR", "/kaggle/input/rl-educator-previous-checkpoint"))
    repo_url: str = _env("RL_THESIS_REPO", "")       # cell 1 clones it only when a URL is given

    # --- runtime --------------------------------------------------------------
    seed: int = int(_env("SEED", 1234))
    max_episodes: int = int(_env("MAX_EPISODES", 20))             # 20-unit smoke is the project rule
    save_every_steps: int = int(_env("SAVE_EVERY_STEPS", 50))     # checkpoint cadence, in episodes
    resume: bool = _env("RESUME", "1") not in ("0", "false", "False")
    device: str = _env("DEVICE", "auto")
    bf16: bool = _env("BF16", "1") not in ("0", "false", "False")
    log_every: int = 1

    def __post_init__(self):
        for attr in ("rl_data_dir", "multisyn_ds_dir", "clean_ids_json", "kg_dir", "local_data_dir",
                     "out_dir", "checkpoint_dir", "log_dir", "previous_run_checkpoint"):
            setattr(self, attr, Path(getattr(self, attr)))
        self.out_dir = assert_writable(self.out_dir)
        self.checkpoint_dir = assert_writable(self.checkpoint_dir)
        self.log_dir = assert_writable(self.log_dir)
        if self.num_generations < 2:
            raise ValueError("GRPO needs num_generations >= 2 to form a group")
        if self.target_grade_lo > self.target_grade_hi:
            raise ValueError("target_grade_lo must not exceed target_grade_hi")

    @property
    def is_mock(self) -> bool:
        return self.patient_backend == "mock"

    @property
    def summaries_dir(self) -> Path:
        return self.rl_data_dir / self.summaries_subdir

    @property
    def mcq_dir(self) -> Path:
        return self.rl_data_dir / self.mcq_subdir


@dataclass
class Episode:
    """One training episode: a discharge summary plus everything the reward function needs."""
    summary_id: str
    raw_text: str
    mcq_questions: list = field(default_factory=list)     # question strings
    mcq_options: list = field(default_factory=list)       # [[opt, ...], ...] aligned with mcq_questions
    gold_answers: list = field(default_factory=list)      # option indices, aligned with mcq_questions
    mcq_categories: list = field(default_factory=list)
    checkpoints: list = field(default_factory=list)       # educational_checkpoints, for the coverage diagnostic
    jargon_map: dict = field(default_factory=dict)        # jargon -> plain, per document
    patient_profile: dict = field(default_factory=dict)   # health_literacy, emotional_state, age, gender
    kg_contraindications: list = field(default_factory=list)
    prescribed_drugs: list = field(default_factory=list)
    key_topics: list = field(default_factory=list)
    mcq_is_proxy: bool = False
    has_safety_profile: bool = False
