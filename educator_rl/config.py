"""Central configuration for the NoteAid educator GRPO training notebook.

Every knob is a plain default on `Config` - no environment indirection. The notebook declares its values in
cell 2 and passes them to `Config(...)` by name in B.1, so a renamed knob fails loudly at construction instead
of silently falling back to a default. Paths are the exception in kind, not in mechanism: they are resolved when
a `Config` is built, so one class works on a laptop checkout and inside a Kaggle session.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --- root resolution -----------------------------------------------------------
# A notebook cell has no `__file__`, so the package's home is wherever the kernel sits. On Kaggle that cwd is
# /kaggle/working, and cell 1 clones this project *into* it, so the checkout - with output/, RL_data/ and the
# checkpoints inside - is the subfolder. Resolving to the clone keeps read and write on one tree: a run that
# clones into RL_thesis must not then log beside it. The name is matched case-folded because Kaggle's own
# repository attach capitalises the folder (RL_Thesis) while `git clone` writes the name from the URL (RL_thesis),
# and the two spellings must not become two roots.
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
CODE_QODER = PKG_ROOT.parent                                # code_Qoder

# --- write guard ---------------------------------------------------------------
# The standing rule for this project: everything a run produces lands in the output/ folder of this checkout -
# code_Qoder/RL/output on a laptop, /kaggle/working/RL_thesis/output on Kaggle, because that is the folder the
# clone cell created and the one holding RL_data. Matching folders by name is how a previous harness climbed into
# another agent's tree, so every write goes through assert_writable.
ALLOWED_WRITE_ROOT = (PKG_ROOT / "output").resolve()


def assert_writable(path) -> Path:
    p = Path(path).resolve()
    if ALLOWED_WRITE_ROOT != p and ALLOWED_WRITE_ROOT not in p.parents:
        raise PermissionError("refusing to write outside %s: %s" % (ALLOWED_WRITE_ROOT, p))
    return p


def dtype_kw(dtype) -> dict:
    """The `from_pretrained` weight-dtype argument under the name this transformers answers to.

    transformers 5 renamed `torch_dtype` to `dtype` and warns on the old spelling on every load; 4.x only knows
    the old one. Choosing the name from the installed major version keeps both quiet without pinning either.
    """
    try:
        import transformers
        major = int(str(transformers.__version__).split(".")[0])
    except Exception:                                          # noqa: BLE001 - no transformers means no load
        major = 4
    return {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}


def _first_existing(*cands):
    """First path that exists, else the first candidate (so an error message names the intended location)."""
    for c in cands:
        if Path(c).exists():
            return Path(c)
    return Path(cands[0])


def _data_dir():
    """rl-data: the Kaggle dataset mount if attached, else the RL_data folder travelling with this checkout."""
    for c in ("/kaggle/input/rl-data", PKG_ROOT / "RL_data"):
        if (Path(c) / "MCQ_jsons").is_dir():
            return Path(c)
    return Path("/kaggle/input/rl-data")


def _kg_dir():
    """The contraindication graphs, preferring the copy that travels with the dataset.

    `RL_data/KGs` and `pruning/p3/KGs` hold the same four graphs byte for byte, but only the p3 tree carries the
    pruning audit next to them - which is why the loader looks for the exclusion file on both sides. The dataset
    copy wins so a Kaggle session that mounts only rl-data still gets a live safety term; on Kaggle the p3 path
    does not exist, and without this order the term is silently zero.
    """
    for c in (_data_dir() / "KGs", CODE_QODER / "pruning/p3/KGs"):
        if Path(c).is_dir() and any(Path(c).glob("*.ttl")):
            return Path(c)
    return _data_dir() / "KGs"


def _clean_ids_json():
    """The p3 clean-id list, preferring the copy inside rl-data for the same reason as the graphs above.

    Without it `use_clean_filter` cannot fire on Kaggle and the run trains on all 1000 ids instead of 975 - the
    same silent-corpus-substitution the kg path would have caused, so both resolve the same way.
    """
    for c in (_data_dir() / "pruning_results" / "clean_dataset_ids.json",
              CODE_QODER / "pruning/p3/pruning_results/clean_dataset_ids.json"):
        if Path(c).is_file():
            return Path(c)
    return _data_dir() / "pruning_results" / "clean_dataset_ids.json"


def _cui_lexicon_json():
    """Optional pre-cached concept-name -> CUI table for the hallucination term, inside the dataset mount.

    Deliberately not required: the detector's default universe is the drug vocabulary the project already audits
    (the safety classes plus the contraindication graphs' drug labels). A wider lexicon is an asset the dataset
    can ship, not a lookup the training loop may perform - on Kaggle there is no UMLS service to call.
    """
    return _data_dir() / "cui_drug_lexicon.json"


# Checkpoints whose architecture the installed transformers cannot build yet, and the first release that can.
# Kept here because both the educator loader (train.py) and the local patient (patient.py) need it, and neither
# should import the other to get the answer.
MIN_TRANSFORMERS = {"gemma4": "5.5", "gemma3": "4.50", "qwen3_5": "4.57"}


@dataclass
class Config:
    # --- models ---------------------------------------------------------------
    # 1.5-4b is Gemma 3 dense 4B (model_type gemma3, transformers >= 4.50): int4 weights plus a bf16 remainder
    # bnb cannot touch both fit one T4 with room for the GRPO update's logits, and decode is ~2-3x the E4B's.
    # google/medgemma-2-E4B-it stays a drop-in alternative on transformers >= 5.5.
    educator_model_id: str = "google/medgemma-1.5-4b-it"   # gated; needs HF_TOKEN
    load_4bit: bool = True                       # int4 base weights (~2.5 GB); the update is what needs the headroom
    # "local" is the default the notebook ships with: a second GPU serves the patient from an instruct
    # checkpoint, which needs no provider key and no per-turn billing. "mock" is the offline deterministic learner
    # the CPU suite runs on, and "api" drives any OpenAI-compatible endpoint (patient_provider picks which one -
    # see educator_rl.patient.PROVIDERS for the base URL and key name).
    patient_backend: str = "local"                       # mock | api | local
    patient_provider: str = "openai"                     # openai | groq | openrouter
    patient_model: str = "gpt-4o-mini"
    # Qwen3.5-9B is `qwen3_5`: a conditional-generation (vision+text) architecture that needs transformers >= 4.57
    # and 9.65B weights - about 5.4 GB in int4, which is what leaves room for the KV cache on a 16 GB T4. A
    # text-only equivalent (Qwen/Qwen3-8B) is the lighter choice when the vision tower is not wanted.
    patient_local_model: str = "Qwen/Qwen3.5-9B"
    patient_local_quant: str = "int4"                    # int4 | int8 | none
    # The patient speaks in short turns: 90 tokens is the same ceiling the API backend bills for, and a smaller
    # one is what keeps the KV cache on the patient's card well inside a 16 GB T4 next to a 9B checkpoint.
    patient_max_new_tokens: int = 90
    # The educator is pinned to cuda:0 by `educator_device`, so the patient gets its own card and neither
    # allocator can spill onto the other. On a single-GPU box (or CPU) this stays unused.
    patient_device: str = "cuda:1"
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
    # "constant" is the GRPO default for a short run; the other two decay toward zero over the episode range and
    # both are saved into the checkpoint, so a resumed run continues the decay curve instead of resetting it.
    lr_scheduler: str = "constant"                        # constant | linear | cosine
    warmup_steps: int = 0                                 # optimizer steps spent ramping to learning_rate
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

    # --- reward shape (Reward Model v1) ----------------------------------------
    # Every term has its own coefficient, and 0.0 switches that term off without touching the code: the term is
    # still computed and still lands in the CSV/JSONL, so an ablation run shows what the disabled guard would have
    # charged instead of silently dropping the column. README.md documents the defaults and the reasoning.
    w_outcome: float = 1.0
    w_readability: float = 0.2                            # applied once, to a term already bounded 0..1
    w_length: float = 1.0
    w_safety: float = 1.0
    w_hallucination: float = 1.0
    # R_process = how far the dialogue advanced the patient through the teaching points, 0..1. It is logged
    # every step so the curve is visible, and weighted 0.0 by default because outcome already measures whether
    # the patient learned: with a live API the two would double-count, and setting it above 0 turns "asking
    # more questions" into a reward in its own right.
    w_process: float = 0.0
    target_grade_lo: float = 6.0                          # FKGL inside [lo, hi] scores readability 1.0
    target_grade_hi: float = 8.0
    grade_band_slope: float = 0.1                         # 1.0 - |grade - centre| * slope, floored at 0
    # 45 words is what a 6th-8th grade instruction actually is: two short sentences. The v0 cap of 200 was
    # measured to be inert - the trajectories it graded ran 12-18 words per turn, so the term never fired and
    # the length component in the logs was a constant zero rather than a constraint.
    max_words_per_turn: int = 45                          # only the excess is penalised
    length_pen_per_word: float = 0.005
    safety_penalty: float = -1.0
    # R_hallucination: -0.5 per distinct drug concept the educator recommends that the patient's own record does
    # not carry, floored at -1.0 so one bad run cannot dominate the group the way an unbounded term would.
    hallucination_penalty: float = -0.5
    hallucination_floor: float = -1.0
    # Extra surface-form -> CUI mappings for the off-record detector, shipped as a static asset with the dataset
    # so the term never needs an API call or a model. The built-in lexicon (the drug classes the safety term
    # already audits, plus the contraindication graphs' own drug labels) is used when this file is absent.
    cui_lexicon_json: Path = field(default_factory=_cui_lexicon_json)

    # --- data -----------------------------------------------------------------
    # RL_data/<doc_id>_transformed_step1.txt joined with MCQ_jsons/<doc_id>.json on doc_id.
    rl_data_dir: Path = field(default_factory=_data_dir)
    summaries_subdir: str = "MultisynDS_clean_en"
    mcq_subdir: str = "MCQ_jsons"
    use_clean_filter: bool = True                         # the dataset ships 1000 ids; p3 pruning removed 25
    local_data_dir: Path = field(default_factory=lambda: PKG_ROOT / "data")   # hand-written episode overrides
    # MultiSynDS fallback: raw summaries plus the p3 id list, used when rl-data has no MCQ for a document.
    multisyn_ds_dir: Path = field(default_factory=lambda: CODE_QODER.parent / "datasets/MultiSynDS/MultiSynDS_data/en")
    clean_ids_json: Path = field(default_factory=_clean_ids_json)
    kg_dir: Path = field(default_factory=_kg_dir)
    # Mount a previous run's adapter here so training resumes across Kaggle sessions instead of restarting.
    previous_run_checkpoint: Path = field(default_factory=lambda: Path("/kaggle/input/rl-educator-previous-checkpoint"))
    out_dir: Path = field(default_factory=lambda: ALLOWED_WRITE_ROOT)

    # --- experiment tracking --------------------------------------------------
    wandb_project: str = "NoteAid-RL-Educator"
    # A mock run is a plumbing check, so it stays local unless this is raised deliberately.
    wandb_force: bool = False

    # --- runtime --------------------------------------------------------------
    seed: int = 1234
    max_episodes: int = 20                                # the project rule: smoke at 20 units first
    # A zero-indexed window into the corpus, counted in `sequential_id` (the stable order data.py assigns before
    # any slicing). end_episode_index = 0 means "through the last episode"; max_episodes then caps the count.
    start_episode_index: int = 0
    end_episode_index: int = 0
    save_every_steps: int = 50                            # checkpoint cadence, in episodes
    save_every_minutes: int = 25                          # ...and in wall-clock, whichever fires first
    resume: bool = True
    device: str = "auto"
    bf16: bool = True
    log_every: int = 1

    def __post_init__(self):
        for attr in ("rl_data_dir", "multisyn_ds_dir", "clean_ids_json", "kg_dir", "local_data_dir",
                     "previous_run_checkpoint", "cui_lexicon_json", "out_dir"):
            setattr(self, attr, Path(getattr(self, attr)))
        self.checkpoint_dir = assert_writable(self.out_dir / "checkpoints")
        self.log_dir = assert_writable(self.out_dir / "logs")
        self.out_dir = assert_writable(self.out_dir)
        # Create the tree here rather than at the first write: the notebook's earliest write is B.2's manifest,
        # long before any log_step, and on a fresh /kaggle/working none of these directories exist yet.
        for _d in (self.out_dir, self.checkpoint_dir, self.log_dir):
            _d.mkdir(parents=True, exist_ok=True)
        if self.num_generations < 2:
            raise ValueError("GRPO needs num_generations >= 2 to form a group")
        if self.target_grade_lo > self.target_grade_hi:
            raise ValueError("target_grade_lo must not exceed target_grade_hi")
        if self.patient_backend not in ("mock", "api", "local"):
            raise ValueError("patient_backend must be 'mock', 'api' or 'local', got %r" % self.patient_backend)
        if self.patient_local_quant not in ("int4", "int8", "none"):
            raise ValueError("patient_local_quant must be 'int4', 'int8' or 'none'")
        if self.lr_scheduler not in ("constant", "linear", "cosine"):
            raise ValueError("lr_scheduler must be 'constant', 'linear' or 'cosine'")
        if self.end_episode_index and self.end_episode_index <= self.start_episode_index:
            raise ValueError("end_episode_index (%d) must exceed start_episode_index (%d)"
                             % (self.end_episode_index, self.start_episode_index))
        if self.max_episodes < 0 or self.start_episode_index < 0:
            raise ValueError("max_episodes and start_episode_index must not be negative")
        # A positive length/hallucination coefficient would reward verbosity and invent drugs; the terms are
        # penalties by construction, so the sign is part of the contract rather than a style choice.
        if self.max_words_per_turn < 1:
            raise ValueError("max_words_per_turn must be at least 1, got %r" % self.max_words_per_turn)
        if self.length_pen_per_word < 0 or self.hallucination_penalty > 0:
            raise ValueError("length_pen_per_word must be >= 0 and hallucination_penalty <= 0")
        if not (self.hallucination_floor <= self.hallucination_penalty <= 0):
            raise ValueError("hallucination_floor (%.2f) must not exceed hallucination_penalty (%.2f)"
                             % (self.hallucination_floor, self.hallucination_penalty))
        # Each term already carries its own sign (outcome and readability are credits, length/safety/
        # hallucination are penalties), so a coefficient has to be non-negative: a negative weight would flip the
        # preference and pay the policy for inventing drugs. 0.0 is the documented "switch this term off" value.
        negative = {k: v for k, v in self.reward_weights().items() if v < 0}
        if negative:
            raise ValueError("reward weights must be >= 0 (0.0 switches a term off); got %s" % negative)

    def reward_weights(self) -> dict:
        """The six coefficients of Reward Model v1, in the order the total adds them."""
        return {"outcome": self.w_outcome, "readability": self.w_readability, "length": self.w_length,
                "safety": self.w_safety, "hallucination": self.w_hallucination, "process": self.w_process}

    def disabled_rewards(self) -> list:
        """Which terms are switched off for this run - the ablation set, so a log line can say so out loud."""
        return sorted(k for k, w in self.reward_weights().items() if w == 0.0)

    @property
    def is_mock(self) -> bool:
        return self.patient_backend == "mock"

    @property
    def is_local(self) -> bool:
        return self.patient_backend == "local"

    @property
    def educator_device(self) -> str:
        """`device` resolved to one explicit card.

        A bare "cuda" is what lets a `device_map="auto"` resolution spread the educator across both T4s and onto
        the patient's card, so "auto"/"cuda"/"gpu" all collapse to cuda:0 whenever CUDA is present.
        """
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
        """(start, stop) over `sequential_id`, with stop = None meaning "to the end of the corpus"."""
        return self.start_episode_index, (self.end_episode_index or None)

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
    sequential_id: int = -1                               # position in the sorted corpus, set by load_episodes
    source_file: str = ""                                 # summary filename, so a log line names its own file
    mcq_questions: list = field(default_factory=list)     # question strings
    mcq_options: list = field(default_factory=list)       # [[opt, ...], ...] aligned with mcq_questions
    gold_answers: list = field(default_factory=list)      # option indices, aligned with mcq_questions
    mcq_categories: list = field(default_factory=list)
    checkpoints: list = field(default_factory=list)       # educational_checkpoints, for the coverage diagnostic
    jargon_map: dict = field(default_factory=dict)        # jargon -> plain, per document
    patient_profile: dict = field(default_factory=dict)  # age, gender, document_id; the reading level is fixed
    kg_contraindications: list = field(default_factory=list)
    prescribed_drugs: list = field(default_factory=list)
    # The UMLS concepts this patient's record actually carries (prescribed + contraindicated + diagnoses CUIs).
    # The hallucination term's whole job is to answer "is this concept in the record", so the answer travels with
    # the episode instead of being re-derived from the MCQ json inside the reward function.
    record_cuis: list = field(default_factory=list)
    contraindicated_cuis: list = field(default_factory=list)
    key_topics: list = field(default_factory=list)
    mcq_is_proxy: bool = False
    has_safety_profile: bool = False
