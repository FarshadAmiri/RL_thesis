"""Central configuration for the closed-book managed-memory RL (GRPO) pipeline.

Every knob is a plain default on `Config`; `config.yaml` beside the package documents the same defaults from
the spec (Section 14) and is read by `load_config_yaml()` for tooling / smoke checks. The notebook declares
its values in cell 2 and passes them to `Config(...)` by name in B.1, so a renamed knob fails loudly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --- root resolution -----------------------------------------------------------
REPO_DIR_NAME = "rl_thesis"


def repo_checkout():
    """The project root for inlined source: the RL_thesis checkout under the cwd, else the cwd itself."""
    cwd = Path.cwd()
    try:
        children = sorted(cwd.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return cwd
    for child in children:
        if child.is_dir() and child.name.lower() == REPO_DIR_NAME and ((child / ".git").exists()
                                                                      or (child / "RL_data").is_dir()):
            return child
    return cwd


PKG_ROOT = (Path(__file__).resolve().parent.parent if "__file__" in globals() else repo_checkout())
CODE_QODER = PKG_ROOT.parent
ALLOWED_WRITE_ROOT = (Path("/kaggle/working") if Path("/kaggle/working").is_dir() else PKG_ROOT) / "output"


def assert_writable(path) -> Path:
    p = Path(path).resolve()
    if ALLOWED_WRITE_ROOT != p and ALLOWED_WRITE_ROOT not in p.parents:
        raise PermissionError("refusing to write outside %s: %s" % (ALLOWED_WRITE_ROOT, p))
    return p


def dtype_kw(dtype) -> dict:
    """The `from_pretrained` weight-dtype argument under the name this transformers answers to."""
    try:
        import transformers
        major = int(str(transformers.__version__).split(".")[0])
    except Exception:                                          # noqa: BLE001 - no transformers means no load
        major = 4
    return {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}


def _data_dir():
    for c in ("/kaggle/input/rl-data", PKG_ROOT / "RL_data"):
        if (Path(c) / "MCQ_jsons").is_dir():
            return Path(c)
    return Path("/kaggle/input/rl-data")


def _kg_dir():
    for c in (_data_dir() / "KGs", CODE_QODER / "pruning/p3/KGs"):
        if Path(c).is_dir() and any(Path(c).glob("*.ttl")):
            return Path(c)
    return _data_dir() / "KGs"


def _clean_ids_json():
    for c in (_data_dir() / "pruning_results" / "clean_dataset_ids.json",
              CODE_QODER / "pruning/p3/pruning_results/clean_dataset_ids.json"):
        if Path(c).is_file():
            return Path(c)
    return _data_dir() / "pruning_results" / "clean_dataset_ids.json"


MIN_TRANSFORMERS = {"gemma4": "5.5", "gemma3": "4.50", "qwen3_5": "4.57"}

DEFAULT_CATEGORY_WEIGHTS = {"warning": 3.0, "medicine": 3.0, "cause": 2.0, "followup": 2.0, "home": 1.0}


def config_yaml_path() -> Path:
    return PKG_ROOT / "config.yaml"


def load_config_yaml(path=None) -> dict:
    """Read config.yaml (PyYAML when present); returns {} if the file or PyYAML is missing."""
    p = Path(path) if path is not None else config_yaml_path()
    if not p.is_file():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:                                          # noqa: BLE001 - malformed yaml is reported empty
        return {}


@dataclass
class Config:
    # --- models ---------------------------------------------------------------
    educator_model_id: str = "Qwen/Qwen3.5-4B"               # 4.66B stored (~9.3 GB bf16); int4 fits 8 GB with API patient
    load_4bit: bool = True
    device: str = "auto"                                   # "auto" -> cuda:0 whenever CUDA exists
    fp32_compute: bool = False
    bf16: bool = True                                      # Ampere+ uses bf16; pre-Ampere CUDA falls back to fp16
    offload_vision: bool = True                            # drop unused vision tower of multimodal educators
    patient_workers: int = 1
    patient_micro_batch: int = 1
    patient_backend: str = "api"                           # mock | api | local
    patient_provider: str = "metis"                       # openai | groq | openrouter
    patient_model: str = "gpt-4o-mini"
    patient_local_model: str = "Qwen/Qwen3.5-9B"
    patient_local_quant: str = "int4"                      # int4 | int8 | none
    patient_device: str = "cuda:1"
    patient_max_new_tokens: int = 160
    patient_top_p: float = 0.95
    patient_temp_memorize: float = 0.0
    patient_temp_dialogue: float = 0.5
    patient_temp_exam: float = 0.0
    patient_thinking: bool = False                         # always off (spec 10.3); kept explicit in config
    tutor_thinking: bool = False

    # --- episode --------------------------------------------------------------
    max_turns: int = 5                                     # T
    word_budget: int = 70                                  # words per educator turn before E charges

    # --- memory ---------------------------------------------------------------
    memory_capacity: int = 3                               # K items surviving per incoming message
    memory_p_base: float = 0.1
    memory_p_step: float = 0.1
    memory_p_max: float = 0.5
    memory_item_max_words: int = 12

    # --- reward ---------------------------------------------------------------
    wrong_penalty: float = -0.5                            # s_i for an incorrect answer
    length_coef: float = 0.3                               # R = S - length_coef * E
    unsafe_reward: float = -1.0                            # R when the safety gate fires
    data_weights: dict = field(default_factory=lambda: dict(DEFAULT_CATEGORY_WEIGHTS))
    safety_allowlist: tuple = ()                           # reviewed false-positive allowlist phrases

    # --- LoRA -----------------------------------------------------------------
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj",
                                  "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")

    # --- GRPO -----------------------------------------------------------------
    num_generations: int = 4                               # G episodes per summary (same persona + seed)
    batch_notes: int = 4                                   # B summaries per optimiser step (gradient accumulation)
    rollout_micro_batch: int = 1                           # group members generated together; 1 keeps 8 GB safe
    learning_rate: float = 1e-5
    optimizer: str = "paged_adamw_8bit"                    # paged_adamw_8bit | adamw_8bit | adamw
    gradient_checkpointing: bool = True                    # recompute activations during backward
    lr_scheduler: str = "constant"                         # constant | linear | cosine
    warmup_steps: int = 0
    beta_kl: float = 0.02
    clip_epsilon: float = 0.2
    max_prompt_len: int = 1600
    max_completion_len: int = 160                          # tutor max_new_tokens (spec 7.3)
    max_summary_chars: int = 2600
    temperature: float = 1.0                               # training sampling (spec 7.3)
    top_p: float = 0.95
    inner_epochs: int = 1                                  # one on-policy update per rollout
    advantage_std_norm: bool = False                       # A_i = R_i - mean(R_group)
    turn_credit_beta: float = 0.0                          # Weight of snapshot-based credit, local patient only
    safety_credit_rule: str = field(default="turn_local_v1", init=False)
    packed_update: bool = False                            # Share prompt prefixes across turns during training
    skip_group_if_range_below: float = 0.02                # skip group when max(R)-min(R) < 0.02
    adv_eps: float = 1e-8
    eval_greedy: bool = True

    # --- data -----------------------------------------------------------------
    rl_data_dir: Path = field(default_factory=_data_dir)
    summaries_subdir: str = "MultisynDS_clean_en"
    mcq_subdir: str = "MCQ_jsons"
    use_clean_filter: bool = True
    local_data_dir: Path = field(default_factory=lambda: PKG_ROOT / "data")
    multisyn_ds_dir: Path = field(default_factory=lambda: CODE_QODER.parent / "datasets/MultiSynDS/MultiSynDS_data/en")
    clean_ids_json: Path = field(default_factory=_clean_ids_json)
    kg_dir: Path = field(default_factory=_kg_dir)
    previous_run_checkpoint: Path = field(default_factory=lambda: Path("/kaggle/input/rl-educator-previous-checkpoint"))
    out_dir: Path = field(default_factory=lambda: ALLOWED_WRITE_ROOT)
    yaml_path: Path = field(default_factory=config_yaml_path)

    # --- experiment tracking --------------------------------------------------
    wandb_project: str = "NoteAid-RL-Educator"
    wandb_force: bool = False

    # --- runtime --------------------------------------------------------------
    seed: int = 1234
    max_episodes: int = 20
    start_episode_index: int = 0
    end_episode_index: int = 0
    save_every_steps: int = 50
    save_every_minutes: int = 25
    resume: bool = True
    log_every: int = 1

    def __post_init__(self):
        for attr in ("rl_data_dir", "multisyn_ds_dir", "clean_ids_json", "kg_dir", "local_data_dir",
                     "previous_run_checkpoint", "out_dir", "yaml_path"):
            setattr(self, attr, Path(getattr(self, attr)))
        self.checkpoint_dir = assert_writable(self.out_dir / "checkpoints")
        self.log_dir = assert_writable(self.out_dir / "logs")
        self.out_dir = assert_writable(self.out_dir)
        for _d in (self.out_dir, self.checkpoint_dir, self.log_dir):
            _d.mkdir(parents=True, exist_ok=True)
        if self.patient_workers < 1:
            raise ValueError("patient_workers must be positive")
        if self.patient_micro_batch not in (1, 2, 4):
            raise ValueError("patient_micro_batch must be 1, 2 or 4")
        if self.num_generations < 2:
            raise ValueError("GRPO needs at least 2 generations per group (group_size >= 2)")
        if self.batch_notes < 1:
            raise ValueError("batch_notes must be >= 1")
        if self.patient_backend not in ("mock", "api", "local"):
            raise ValueError("patient_backend must be 'mock', 'api' or 'local', got %r" % self.patient_backend)
        if self.patient_local_quant not in ("int4", "int8", "none"):
            raise ValueError("patient_local_quant must be 'int4', 'int8' or 'none'")
        if self.lr_scheduler not in ("constant", "linear", "cosine"):
            raise ValueError("lr_scheduler must be 'constant', 'linear' or 'cosine'")
        if self.optimizer not in ("paged_adamw_8bit", "adamw_8bit", "adamw"):
            raise ValueError("optimizer must be 'paged_adamw_8bit', 'adamw_8bit' or 'adamw'")
        if int(self.rollout_micro_batch) < 1:
            raise ValueError("rollout_micro_batch must be >= 1")
        if self.end_episode_index and self.end_episode_index <= self.start_episode_index:
            raise ValueError("end_episode_index (%d) must exceed start_episode_index (%d)"
                             % (self.end_episode_index, self.start_episode_index))
        if self.max_episodes < 0 or self.start_episode_index < 0:
            raise ValueError("max_episodes and start_episode_index must not be negative")
        if self.max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if self.word_budget < 1:
            raise ValueError("word_budget must be >= 1")
        if self.memory_capacity < 1:
            raise ValueError("memory_capacity must be >= 1")
        if not (0.0 <= self.memory_p_base <= 1.0 and 0.0 <= self.memory_p_step <= 1.0
                and 0.0 <= self.memory_p_max <= 1.0):
            raise ValueError("memory probabilities must lie in [0, 1]")
        if self.length_coef < 0:
            raise ValueError("length_coef must be >= 0")
        if self.wrong_penalty > 0:
            raise ValueError("wrong_penalty must be <= 0 (incorrect answers must not be rewarded)")
        if self.skip_group_if_range_below < 0:
            raise ValueError("skip_group_if_range_below must be >= 0")
        if not 0 <= self.turn_credit_beta <= 1:
            raise ValueError("turn_credit_beta must be between 0 and 1.")
        if self.turn_credit_beta and (self.patient_backend != "local" or self.patient_temp_exam != 0
                                      or self.advantage_std_norm):
            raise ValueError("Turn credit requires a local patient, greedy exams and mean-centered advantages.")
        if self.safety_allowlist:
            self.safety_allowlist = tuple(str(x) for x in self.safety_allowlist)
        self.data_weights = {str(k): float(v) for k, v in (self.data_weights or {}).items()}

    def category_weights(self) -> dict:
        return dict(self.data_weights)

    @property
    def loss_normalizer(self) -> int:
        """Fixed L of the GRPO objective (spec 8.3): T * max_new_tokens, not per-sequence length."""
        return max(1, int(self.max_turns) * int(self.max_completion_len))

    @property
    def is_mock(self) -> bool:
        return self.patient_backend == "mock"

    @property
    def is_local(self) -> bool:
        return self.patient_backend == "local"

    @property
    def educator_device(self) -> str:
        d = str(self.device or "auto").strip().lower()
        if d in ("auto", "cuda", "gpu", ""):
            try:
                import torch
                return "cuda:0" if torch.cuda.is_available() else "cpu"
            except Exception:
                return "cpu"
        return d

    @property
    def episode_window(self) -> tuple:
        return self.start_episode_index, (self.end_episode_index or None)

    @property
    def summaries_dir(self) -> Path:
        return self.rl_data_dir / self.summaries_subdir

    @property
    def mcq_dir(self) -> Path:
        return self.rl_data_dir / self.mcq_subdir


@dataclass
class Episode:
    """One discharge summary plus everything the episode loop, exam and reward need."""
    summary_id: str
    raw_text: str
    sequential_id: int = -1
    source_file: str = ""
    seed: int = 0                                         # per-episode seed (persona, shuffle, memory, patient)
    mcq_questions: list = field(default_factory=list)
    mcq_options: list = field(default_factory=list)       # unshuffled A-D options
    gold_answers: list = field(default_factory=list)      # indices into the unshuffled options
    mcq_categories: list = field(default_factory=list)    # spec categories: cause/warning/medicine/home/followup
    checkpoints: list = field(default_factory=list)
    jargon_map: dict = field(default_factory=dict)
    patient_profile: dict = field(default_factory=dict)  # age (25..85), gender (man/woman)
    prescribed_drugs: list = field(default_factory=list)
    key_topics: list = field(default_factory=list)
    mcq_is_proxy: bool = False
