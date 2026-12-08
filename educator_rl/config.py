"""Central configuration for the NoteAid educator GRPO training notebook.

Every knob is a plain default on `Config` - no environment indirection. The notebook declares its values in
cell 2 and passes them to `Config(...)` by name in B.1, so a renamed knob fails loudly at construction instead
of silently falling back to a default. Paths are the exception in kind, not in mechanism: they are resolved when
a `Config` is built, so one class works on a laptop checkout and inside a Kaggle session.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# PKG_ROOT is this package's parent when imported, or the working directory when the source is inlined into a
# notebook cell (a cell has no __file__). On Kaggle that cwd is /kaggle/working.
PKG_ROOT = (Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd())
CODE_QODER = PKG_ROOT.parent                                # code_Qoder

# --- write guard ---------------------------------------------------------------
# The standing rule for this project: this agent writes only inside code_Qoder/RL/output. Matching folders by
# name is how a previous harness climbed into another agent's tree, so every write goes through assert_writable.
ALLOWED_WRITE_ROOT = (PKG_ROOT / "output").resolve()


def assert_writable(path) -> Path:
    p = Path(path).resolve()
    if ALLOWED_WRITE_ROOT != p and ALLOWED_WRITE_ROOT not in p.parents:
        raise PermissionError("refusing to write outside %s: %s" % (ALLOWED_WRITE_ROOT, p))
    return p


def _first_existing(*cands):
    """First path that exists, else the first candidate (so an error message names the intended location)."""
    for c in cands:
        if Path(c).exists():
            return Path(c)
    return Path(cands[0])


def _data_dir():
    """rl-data: the Kaggle dataset mount, the RL_thesis clone, or the local checkout - whichever has the MCQs."""
    for c in ("/kaggle/input/rl-data", "./RL_thesis/RL_data", PKG_ROOT / "RL_data"):
        if (Path(c) / "MCQ_jsons").is_dir():
            return Path(c)
    return Path("/kaggle/input/rl-data")


@dataclass
class Config:
    # --- models ---------------------------------------------------------------
    educator_model_id: str = "google/medgemma-2-E4B-it"   # gated; needs HF_TOKEN and transformers >= 5.5
    load_4bit: bool = False                    # int4 base weights, so an 8B educator fits a 16 GB T4
    patient_model: str = "gpt-4o-mini"
    patient_backend: str = "mock"                         # mock | openai
    # The G members of a GRPO group must face the same patient, so the patient runs greedy with a transcript
    # cache. The V2 spec's 0.7 would make A_i partly a measure of patient luck.
    patient_temperature: float = 0.0

    # --- LoRA -----------------------------------------------------------------
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj")

    # --- GRPO -----------------------------------------------------------------
    num_generations: int = 4                              # G, rollouts per episode
    max_turns: int = 5
    learning_rate: float = 5e-6
    beta_kl: float = 0.04                                 # KL(pi_theta || pi_ref) weight
    clip_epsilon: float = 0.2
    max_prompt_len: int = 1024
    max_completion_len: int = 256
    gradient_accumulation_steps: int = 4
    inner_epochs: int = 1                                 # optimisation passes per rollout batch
    temperature: float = 0.9                              # policy sampling during rollout
    top_p: float = 0.95
    adv_eps: float = 1e-8
    skip_zero_variance_groups: bool = True                # equal rewards in a group carry no relative signal

    # --- reward shape: outcome + 0.2*readability_band - length_excess + safety -
    target_grade_lo: float = 6.0                          # FKGL inside [lo, hi] scores readability 1.0
    target_grade_hi: float = 8.0
    grade_band_slope: float = 0.1                         # 1.0 - |grade - centre| * slope, floored at 0
    max_words_per_turn: int = 200                         # only the excess is penalised
    length_pen_per_word: float = 0.005
    w_readability: float = 0.2                            # applied once, to a term already bounded 0..1
    safety_penalty: float = -1.0

    # --- data -----------------------------------------------------------------
    # RL_data/<doc_id>_transformed_step1.txt joined with MCQ_jsons/<doc_id>.json on doc_id.
    rl_data_dir: Path = field(default_factory=_data_dir)
    summaries_subdir: str = "MultisynDS_clean_en"
    mcq_subdir: str = "MCQ_jsons"
    use_clean_filter: bool = True                         # the dataset ships 1000 ids; p3 pruning removed 25
    local_data_dir: Path = field(default_factory=lambda: PKG_ROOT / "data")   # hand-written episode overrides
    # MultiSynDS fallback: raw summaries plus the p3 id list, used when rl-data has no MCQ for a document.
    multisyn_ds_dir: Path = field(default_factory=lambda: CODE_QODER.parent / "datasets/MultiSynDS/MultiSynDS_data/en")
    clean_ids_json: Path = field(default_factory=lambda: CODE_QODER / "pruning/p3/pruning_results/clean_dataset_ids.json")
    kg_dir: Path = field(default_factory=lambda: CODE_QODER / "pruning/p3/KGs")
    # Mount a previous run's adapter here so training resumes across Kaggle sessions instead of restarting.
    previous_run_checkpoint: Path = field(default_factory=lambda: Path("/kaggle/input/rl-educator-previous-checkpoint"))
    out_dir: Path = field(default_factory=lambda: ALLOWED_WRITE_ROOT)

    # --- runtime --------------------------------------------------------------
    seed: int = 1234
    max_episodes: int = 20                                # the project rule: smoke at 20 units first
    save_every_steps: int = 50                            # checkpoint cadence, in episodes
    resume: bool = True
    device: str = "auto"
    bf16: bool = True
    log_every: int = 1

    def __post_init__(self):
        for attr in ("rl_data_dir", "multisyn_ds_dir", "clean_ids_json", "kg_dir", "local_data_dir",
                     "previous_run_checkpoint", "out_dir"):
            setattr(self, attr, Path(getattr(self, attr)))
        self.checkpoint_dir = assert_writable(self.out_dir / "checkpoints")
        self.log_dir = assert_writable(self.out_dir / "logs")
        self.out_dir = assert_writable(self.out_dir)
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
