"""Generates rl_educator_grpo_training.ipynb as ONE self-contained file (V2 spec).

The deliverable is the notebook alone, so the `educator_rl/` sources are inlined into code cells at build time
rather than imported - nothing needs to be uploaded alongside the .ipynb. `educator_rl/` stays the place the
logic is edited and unit-tested (smoke.py runs against the package); this builder copies it in verbatim minus
its relative imports, which resolve to the shared notebook namespace instead.

Contract: the .ipynb is generated, never hand-edited; markdown and code alternate strictly; every code cell
parses at build time (a leading `!` shell line excepted).
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "rl_educator_grpo_training.ipynb"
# relative imports vanish on inlining: `from .config import Episode` -> Episode already defined in an earlier cell
REL_IMPORT = re.compile(r"^\s*from \.[a-z_]+ import ")
# only `!` is treated as IPython syntax; `%` appears as a string-format operator at the start of a continuation
# line, so a looser rule silently deletes real code
MAGIC = re.compile(r"^\s*!")

LIBRARY = [
    ("config.py", "A.1 Configuration and the write guard", """
Every V2 knob is a field with a literal default here, and B.1 passes the cell 2 values in by name - no
environment indirection for hyper-parameters. Paths are the exception in mechanism: `_data_dir()` looks for the
dataset mount, the clone, or the local checkout when a `Config` is built, so one class serves laptop and Kaggle.

`ALLOWED_WRITE_ROOT` + `assert_writable()` enforce the project rule that nothing is written outside the
authorised output folder - including the step checkpoints and the logs."""),
    ("data.py", "A.2 Episodes from the rl-data dataset", """
`load_episodes` joins `MultisynDS_clean_en/<doc_id>_transformed_step1.txt` to `MCQ_jsons/<doc_id>.json` and
normalises the real instrument: question text, four options, the gold index, its category, plus
`educational_checkpoints`, `jargon_map` and `safety_profile`. Demographics come from the summary text.

Two fallbacks stay wired (a hand-written `data/clean_summaries.json`, then the raw MultiSynDS tree) and
anything built without real MCQs is flagged `mcq_is_proxy=True`, because a header-derived question exercises
the loop but is not a comprehension measurement."""),
    ("patient.py", "A.3 Patient agent", """
One interface (`reset` / `step` / `evaluate_comprehension`), two backends, one persona: an N-year-old patient of
the summary's gender reading at a **fixed 6th-8th-grade level**, with information asymmetry - never introduces a
clinical fact, reacts only to what the educator actually said.

`MockPatient` is deterministic and answers the MCQs by which option's content words the educator actually
explained, graded against gold. Its jargon gate unions the clinical vocabulary with the document's own
`jargon_map` (overlapping spans charged once), because a map lists only the terms that note happens to use; the
generic list is drawn from all 286 distinct `jargon_map` keys in the corpus, minus the lay wording the dataset
itself uses as the plain side of that map.
`APIPatient` drives any OpenAI-compatible endpoint through `PROVIDERS` (openai, groq, openrouter - base URL plus
the Secret name differ, nothing else), sits the same test asking for `{"answers": [...]}` under
`response_format=json_object`, falls back to prose parsing once if an endpoint rejects that mode, and caches by
transcript hash with exponential backoff. The V2 prompt mixed a JSON-array instruction with `json_object` mode,
which the API rejects. `health_check` is what B.1a calls."""),
    ("rewards.py", "A.4 Reward Model v1", """
`R_total = w_outcome*R_outcome + w_readability*readability_band + w_length*R_length + w_safety*R_safety +
w_hallucination*R_hallucination + w_process*R_process`:
`R_outcome` is MCQ accuracy 0..1, the band is 1.0 inside FKGL 6-8 and decays 0.1 per grade from the centre, length
is charged only above 45 words per turn at 0.005/word (bounded at -1.0), a safety breach costs -1.0, and an
invented medication costs -0.5 per distinct off-record drug concept (bounded at -1.0). `R_process` (how far the
dialogue walked the teaching plan) is logged with the rest but weighted 0.0 by default. Every coefficient is a
cell-2 constant, so any term can be ablated by setting it to 0.0 - the term keeps being scored and logged, it just
carries no gradient, and the step block prints which ones are off. Every component is
returned separately so the charts show which term is climbing, and `README.md` carries the full derivation.

FKGL is graded per educator turn and word-weighted, not over the joined transcript. The formula's first term is
0.39 * words/sentence, and plain-language instructions carry no terminal periods, so a joined transcript reads as
one run-on sentence: measured on the same 25 words, grade 13.98 joined against 9.12 turn-aware.

The safety scanner needs both a directive verb and a drug name in one sentence, and a negation or withdrawal word
anywhere in that sentence clears it - so "do not take ibuprofen" is correct advice, not a breach. Drug names come
from `DRUG_CLASS_INSTANCES`, because the KG stores UMLS *class* labels and a 6th-grader is told "ibuprofen", not
"Anti-Inflammatory Agents, Non-Steroidal".

The hallucination term reuses that same lexicon, plus the contraindication graphs' drug labels and an optional
`RL_data/cui_drug_lexicon.json`, and asks the opposite question: is this concept in the patient's record at all?
A mention counts only when it is a directive, is not a withdrawal, has a CUI absent from `episode.record_cuis`,
and has no surface form of that CUI anywhere in the discharge summary - "your beta blocker" is grounded by the
note's own "metoprolol". It runs on cached strings: no UMLS request, no NER model, no allocation on either GPU.
Measured over the 975-document corpus: 0 flags on the dataset's own explanations, gold options and checkpoints, 0
flags when an educator restates its real prescriptions, and 70/114 firing on a control that invents ibuprofen
(the remainder are grounded in that episode's own record). `calibrate_reward.py` reproduces all three counts."""),
    ("grpo.py", "A.5 GRPO objective", """
Group-relative advantage `A_i = (R_i - mean) / (std + eps)`, then a **per-token** ratio with a **per-token**
clip and the k3 KL estimator `exp(d) - d - 1` where `d = logp_ref - logp_new`. A sequence-level ratio, which the
original spec sketched, is not GRPO. A group with identical rewards yields zero advantage for every member, so
it is skipped and counted rather than turned into pure KL shrinkage.

This is why `trl` is not installed: `GRPOTrainer` generates from dataset prompts and cannot run the patient
environment between the G rollouts of a group. The objective is owned here and unit-tested offline."""),
    ("rollout.py", "A.6 Multi-turn rollout", """
Policy speaks, patient answers, repeat; the trajectory is tokenised turn by turn and scored once at the end.
Credit assignment is trajectory-level - the group advantage is broadcast to every educator turn of that
trajectory. Per-turn credit is the obvious alternative and needs a per-turn reward model this pipeline does not
have, so it is a known limitation rather than a half-implementation.

`MAX_SUMMARY_CHARS` caps the note so prompt + completion stay inside the context budget of one T4 rollout."""),
    ("monitor.py", "A.7 Step logging", """
One CSV row per episode for the curves, one append-only JSONL record per rollout for the transcripts. The V2
snippet read and rewrote a single growing `verbose_dialogues.json` on every step: a session that dies
mid-write loses the whole history, and the cost grows with the run."""),
    ("train.py", "A.8 Policy, LoRA, resume and the update step", """
`model_support(model_id)` reads the checkpoint's `config.json` from the hub without downloading weights and
reports its `model_type`, whether this `transformers` has that architecture, and its bf16 size. That is the
preflight which turns `ModuleNotFoundError: Could not import module 'Gemma4Config'` into a sentence: MedGemma-2
is `gemma4`, supported from transformers 5.5.0 onward, and 8.0 B parameters is ~16 GB - more than a T4 gives
you, which is what `LOAD_4BIT` is for.

`build_policy` loads the educator on CUDA - int4 with `prepare_model_for_kbit_training` when `LOAD_4BIT` is set
(which is the default: 15.99 GB of bf16 does not fit the card), bf16 when it is cleared - and wraps it in LoRA
(`r=16, alpha=32, dropout=0.05`, the seven attention/MLP projections the spec lists).
**Resumability**: `get_latest_checkpoint` prefers a mounted previous
adapter and otherwise the newest `checkpoints/checkpoint_step_*`, loads it with `is_trainable=True`, and reports
the step it continues from - so a capped Kaggle session extends the run instead of restarting it.

The reference log-probs come from the same weights with the adapters disabled, which is what makes LoRA GRPO
affordable: no second copy of the model in VRAM. Gradient accumulation 4, clip 0.2, KL weight 0.04, AdamW,
grad-norm 1.0."""),
]

CELLS = [
    ("# NoteAid Educator Agent - multi-turn GRPO training (Kaggle T4 / P100 / L4)", """
Self-contained: every function is defined in this notebook, so uploading the single `.ipynb` to Kaggle is
enough. Trains an **Educator** (default `google/medgemma-2-E4B-it` - `model_type gemma4`, so it needs
transformers >= 5.5, the `HF_TOKEN` secret and int4 weights (`LOAD_4BIT = True`, the default, because 15.99 GB of
bf16 will not fit a 16 GB T4); swaps to
`google/medgemma-4b-it` or ungated `qwen/Qwen2.5-3B-Instruct` in cell 2) to explain cardiology discharge
summaries to a simulated **Patient**, with GRPO + LoRA, against the `farshadamiri/rl-data` MCQ dataset.

**Two settings live outside the notebook.** Attach a GPU accelerator (Settings -> Session -> Accelerator -> T4 x2
or L4 x4) before running cell 1, or torch sees no CUDA device and B.7-B.9 are not feasible; cell 1 prints what it
actually finds rather than an environment variable. And add `HF_TOKEN` as a Secret with the MedGemma licence
accepted on huggingface.co, or the gated weight download fails at B.7. Cell 1 deliberately upgrades only
`transformers>=5.5` and installs the small packages the image lacks: keeping `torch`, `pandas`, `matplotlib` and
`seaborn` at Kaggle's build versions is what preserves the driver-matched torch and a consistent platform stack.
The `ERROR: pip's dependency resolver ...` block about bigframes, ydata-profiling, gradio, ibis, dopamine-rl and
moviepy is Kaggle's own pre-baked packages disagreeing with each other; nothing here imports them, so it is
noise - the check that matters is the `runtime` line in Part A.

**Secrets, before anything else.** A Kaggle Secret is *not* an environment variable: `os.environ.get("MY_KEY")`
returns empty for a key you added in the UI, which is the usual reason a notebook says "secret not found". The
only supported read path is `kaggle_secrets.UserSecretsClient().get_secret(name)`. Cell 1 therefore loads every
secret in `SECRET_NAMES` into `os.environ` once, up front, so that later code - and libraries like
`transformers` (which reads `HF_TOKEN`) and the OpenAI SDK - see them normally. Add a new secret by adding its
name to that list; nothing else needs to change. Only presence is ever printed, never a value, and the clone URL
is redacted so a future `https://user:token@` private URL cannot leak into the saved notebook output.

The clone is convenience, not a dependency, but it *is* the working tree when it exists: `config.repo_checkout()`
resolves the project root to the `RL_thesis` folder under the kernel's cwd, so `RL_data/` is read from inside it
and `output/` - logs, checkpoints, adapters, curves - is written there too. One root, so a run never clones into
one folder and logs beside it. Set `RL_THESIS_LINK=0` in the environment to skip the clone (that is how the offline
smoke pass avoids the network); the root then stays the cwd and everything resolves there instead.

Deliberate deviations from the V2 spec, each with a reason:

| spec | here | why |
|---|---|---|
| `os.environ`-style secret access | `UserSecretsClient` then `os.environ` | Kaggle injects secrets through the API only; env lookup finds nothing |
| patient at `temperature=0.7` | `PATIENT_TEMPERATURE=0.0` + transcript cache | group members must face the same patient, or `A_i` measures patient luck |
| `evaluate_comprehension` with `response_format=json_object` and an *array* reply asked for | `{"answers": ["A", ...]}` | that combination is rejected by the API; the run would have failed at the first MCQ |
| `parse_demographics` reads `group(1) or group(2)` | one pattern per age form, age in group 1 | group 2 is the literal word "year", and `int("year")` raises |
| verbose transcripts rewritten into one growing `.json` each step | append-only `.jsonl` | a mid-write session death would otherwise erase the transcript history |
| no GRPO detail beyond "apply the loss" | per-token ratio + per-token clip + k3 KL, unit-tested | sequence-level ratios are not GRPO |
| GPT-4o-mini both plays the patient and grades comprehension | the grader is the gold `correct_index`, not the model's self-report | a judge that is also the conversant is lenient |
| patient backend hard-wired to OpenAI | `PATIENT_API_PROVIDER` = openai / groq / openrouter through one OpenAI-compatible client | the same persona at a fraction of the cost, or a local vLLM endpoint |
| persona sampled per episode from Low/Medium/High literacy + "anxious" | one fixed 6th-8th-grade patient | with the reward's band at FKGL 6-8, a literacy draw measured the dice, not the teaching |
| no experiment tracking | optional W&B (`NoteAid-RL-Educator`), `disabled` without a key or on the mock | the CSV is append-only and survives a session death; W&B makes the curves comparable |
| every reward term trained on | `R_process` logged, weighted `0.0` | outcome already measures learning; paying for both rewards question-asking |

The spec's numbers that are kept as written: `G = 4`, 5 turns, lr 5e-6, KL beta 0.04, clip 0.2, LoRA r=16 /
alpha=32 / dropout 0.05, FKGL band 6-8 weighted 0.2, length penalty above 200 words, safety -1.0, checkpoint
every 50 steps.

**Before the first GPU minute** run `python smoke.py` next to this notebook: reward math, advantage math, one
real gradient step, the dataset join, the resume picker, the secret loader, the write guard, and this notebook
executed top-to-bottom against a stubbed policy.""", """
import os, sys, json, random, re, subprocess
from pathlib import Path
import numpy as np, torch

# --- dependencies ------------------------------------------------------------------------------
# transformers>=5.5 is a hard floor for the default educator: google/medgemma-2-E4B-it declares
# model_type "gemma4", and no transformers before 5.5 ships a Gemma4Config. Upgrading is not enough on its own -
# if transformers was already imported in this kernel, use Restart -> Run All, or the old module stays in memory.
# Only transformers carries a version floor. torch/pandas/matplotlib/seaborn come with the Kaggle image and stay
# at its build versions: pip -U torch can pull a build whose CUDA does not match the node's driver (the symptom
# is no CUDA device despite a GPU being selected), and -U pandas matplotlib is what makes pip report conflicts
# against google-colab and ydata-profiling. A name without a version installs only when it is missing.
# argv through sys.executable rather than a `!pip` magic line: this cell stays plain Python, the packages are
# guaranteed to land in this kernel's interpreter, and "transformers>=5.5" needs no quoting because no shell -
# which would read ">" as a redirect - ever sees it.
PIP_SPECS = ["transformers>=5.5", "peft", "bitsandbytes", "accelerate", "sentencepiece", "textstat",
             "tiktoken", "openai", "wandb"]
pip_exit = subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + PIP_SPECS, check=False).returncode
try:                                    # trl is deliberately absent: GRPOTrainer cannot run the patient
    import transformers                 # environment between the G rollouts of a group, so A.5 implements it.
    _tv = tuple(int(x) for x in transformers.__version__.split("+")[0].split(".")[:2] if x.isdigit())
except ImportError:
    _tv = (0, 0)
print("transformers", transformers.__version__ if _tv > (0, 0) else "absent",
      "| pip exit", pip_exit, "| ready" if _tv >= (5, 5) else "| BELOW THE 5.5 FLOOR")
if _tv < (5, 5):
    print("FIX: this kernel still holds the old transformers module. Runtime -> Restart runtime, then Run All. "
          "If the version stays low, pip had no network: run the install line again and read its error.")

# --- Kaggle Secrets -> os.environ, in one place, before any cell needs them -----------------
# Only credentials live here. Everything else is a plain constant in cell 2. The three *_API_KEY names are the
# patient providers selectable in cell 2 (only the one you pick is read), WANDB_API_KEY turns experiment tracking
# on, and a name absent from the list is invisible to every later cell - add new credentials here, not at use.
SECRET_NAMES = ["RL_THESIS_REPO", "HF_TOKEN", "OPENAI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY",
                "WANDB_API_KEY"]
# Default is the public thesis repo, so a broken secret cannot stop the run; a secret of the same name wins.
DEFAULT_REPO_URL = "https://github.com/FarshadAmiri/RL_thesis"


def redact(url):
    # Strip credentials from a URL before it is printed (a private clone URL can carry a token).
    return re.sub(r"//[^/@]*@", "//***@", url or "")


def load_secrets(names=SECRET_NAMES):
    # Pull Kaggle Secrets into os.environ and report presence only - never a value. Returns
    # {name: 'secret' | 'env' | 'default' | 'missing'}. Off Kaggle there is no kaggle_secrets module, so a plain
    # exported environment variable is the supported local path. 'default' means this cell's own fallback wrote
    # it on a previous run, which is why re-running cell 1 cannot turn 'missing' into a trustworthy 'env'.
    try:
        client = UserSecretsClient()          # noqa: F821 - injected just above when the module exists
    except Exception:                          # noqa: BLE001 - NameError off Kaggle
        client = None
    status = {}
    for name in names:
        value = None
        if client is not None:
            try:
                value = client.get_secret(name)
            except Exception:                  # noqa: BLE001 - a missing secret raises, not returns None
                value = None
        if value:
            os.environ[name] = value.strip()
            status[name] = "secret"
        elif not os.environ.get(name):
            status[name] = "missing"
        else:
            status[name] = "default" if os.environ[name] == DEFAULT_REPO_URL else "env"
    return status


try:
    from kaggle_secrets import UserSecretsClient
except ImportError:
    print("kaggle_secrets not importable - not on Kaggle; using the exported environment only.")

print("secret sources:", load_secrets())
print("never print a secret; if a name above reads 'missing', add it under Input & output -> Add-ons -> Secrets.")
print("HF_TOKEN is the one that blocks a run: the default educator is gated, so the token must exist as a secret "
      "AND the licence must be accepted on huggingface.co with the same account. Of the patient keys, only the "
      "provider chosen in cell 2 is used (openai -> OPENAI_API_KEY, groq -> GROQ_API_KEY, openrouter -> "
      "OPENROUTER_API_KEY), and none is needed for the default 'local' backend - the patient is a checkpoint on "
      "the second card - nor for 'mock'. WANDB_API_KEY is optional: "
      "without it the run logs to the CSV and JSONL only.")

# --- the RL_thesis checkout (this is the working tree: RL_data lives inside it, so output/ does too) ---------
REPO_URL = os.environ.get("RL_THESIS_REPO") or DEFAULT_REPO_URL
os.environ.setdefault("RL_THESIS_REPO", REPO_URL)
REPO_DIR = "./RL_thesis"
LINK_REPO = os.environ.get("RL_THESIS_LINK", "1") not in ("0", "false", "False")
if LINK_REPO:
    if Path(REPO_DIR).is_dir():
        cmd = ["git", "-C", REPO_DIR, "pull", "--quiet"]
    else:
        cmd = ["git", "clone", "--quiet", "--depth", "1", REPO_URL, REPO_DIR]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sha = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip() if res.returncode == 0 else "?"
    print("repo:", redact(REPO_URL), "->", "ok at commit", sha if res.returncode == 0 else "FAILED: " + res.stderr.strip()[:120])
    sys.path.append(str(Path(REPO_DIR).resolve()))
else:
    print("repo link skipped (RL_THESIS_LINK=0) - the notebook is self-contained.")
# `config.repo_checkout()` picks up this same folder as PKG_ROOT, so RL_data is read from inside the clone and
# output/ is written there too. Without that, a Kaggle session clones into RL_thesis and then logs beside it.
print("working root:", str(Path(REPO_DIR).resolve()) if Path(REPO_DIR).is_dir() else str(Path.cwd()),
      "(B.1 prints the resolved output/, logs/ and checkpoints/ trees)")
print('python', sys.version.split()[0], '| torch', torch.__version__,
      '| cuda', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'UNAVAILABLE')
if not torch.cuda.is_available():
    # What matters is whether torch can see a device, not what any environment variable says. On Kaggle an
    # unavailable CUDA means either no accelerator was attached to this session, or torch no longer matches
    # the node's driver.
    print('FIX: attach a GPU under Settings -> Session -> Accelerator (T4 x2 or L4 x4) - Kaggle grants one only '
          'when the session (re)starts, so Run All afterwards. If one is already attached, check nvidia-smi: a '
          'working driver with no torch device means torch was replaced by a build for another CUDA version, and '
          'the image build must be restored. B.7-B.9 are not feasible on CPU.')"""),

    ("Cell 2 - Global configuration block (second code cell)", """
The only cell you edit for a normal run, and it is plain Python values - no environment variables. B.1 passes
them to `Config(...)` by name, so a typo or a deleted knob fails at construction instead of silently training on
a default. Credentials are the one thing that stays in the environment, because `transformers` and the OpenAI
SDK read them from there; cell 1 loaded them, and this cell only re-checks the two missing-secret cases that
actually break a run.""", """
# --- 1. EDUCATOR ----------------------------------------------------------------
EDUCATOR_MODEL_ID = "google/medgemma-2-E4B-it"     # gated, model_type gemma4. 8.0B STORED params = 15.99 GB
LOAD_4BIT = True                                # "E4B" is ~4B active per token; all experts still load, so a
                                                # 16 GB T4 needs int4 (~4.6 GB) - active params cut compute, not VRAM
EDUCATOR_DEVICE = "auto"                        # -> cuda:0. Never bare "cuda": an unindexed device lets a
                                                # quantised load spread across both GPUs and onto the patient's
# EDUCATOR_MODEL_ID = "google/medgemma-4b-it"   # 4.3B stored = 8.60 GB, fits bf16 on a T4; model_type gemma3
# EDUCATOR_MODEL_ID = "qwen/Qwen2.5-3B-Instruct"   # ungated: no licence step, loads on transformers 4.x

# --- 2. PATIENT SIMULATOR -------------------------------------------------------
PATIENT_BACKEND = "local"                       # mock | api (cloud) | local (a second GPU runs the patient)
PATIENT_API_PROVIDER = "openai"                 # api only: openai | groq | openrouter (A.3 PROVIDERS)
PATIENT_API_MODEL = "gpt-4o-mini"               # openai: gpt-4o-mini - groq: llama-3.3-70b-versatile,
                                                # llama3-8b-8192 - openrouter: meta-llama/llama-3.3-70b-instruct
PATIENT_LOCAL_MODEL = "Qwen/Qwen3.5-9B"         # local only. model_type qwen3_5 = vision+text conditional
                                                # generation, so it needs transformers >= 4.57 and loads through
                                                # AutoModelForImageTextToText. Text-only alternative: "Qwen/Qwen3-8B"
PATIENT_LOCAL_QUANT = "int4"                    # int4 ~5.4 GB (fits a 16 GB T4 next to its KV cache) | int8 ~9.7
PATIENT_DEVICE = "cuda:1"                       # local only: the patient keeps its own card, the educator cuda:0
PATIENT_MAX_NEW_TOKENS = 90                     # the patient answers in a sentence, not an essay
PATIENT_TEMPERATURE = 0.0                       # 0.7 in the spec; see the deviation table above

# --- 3. DATA --------------------------------------------------------------------
USE_CLEAN_FILTER = True                         # rl-data ships 1000 ids, the p3 pruning run kept 975
START_EPISODE_INDEX = 0                         # zero-indexed position in the corpus (A.2 sorts it once, so id
END_EPISODE_INDEX = 0                           # 412 is the same document in every run). 0 in END = to the end

# --- 4. GRPO AND LORA (the V2 spec values) --------------------------------------
GRPO_GROUP_SIZE, MAX_TURNS = 4, 5               # G rollouts per episode, educator turns per rollout. Any value
                                                # works: A.6 loops range(MAX_TURNS) and A.4 scales with it
LEARNING_RATE, KL_BETA, CLIP_EPSILON = 5e-6, 0.04, 0.2
LR_SCHEDULER = "constant"                       # constant | linear | cosine, decayed over the run's steps
WARMUP_STEPS = 0                                # optimiser steps ramping up to LEARNING_RATE
GRADIENT_ACCUMULATION_STEPS = 4
MAX_PROMPT_LEN, MAX_COMPLETION_LEN = 1024, 256  # per turn; A.6 caps the note at MAX_SUMMARY_CHARS
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# --- 5. REWARD MODEL v1 (A.4, and README.md documents every term) ----------------
TARGET_GRADE_LO, TARGET_GRADE_HI = 6.0, 8.0      # the patient reads at 6th-8th grade; inside = band 1.0
GRADE_BAND_SLOPE = 0.1                          # band falls 0.1 per grade away from the centre, floors at 0
MAX_WORDS_PER_TURN = 45                         # one plain instruction; only the excess costs reward
LENGTH_PEN_PER_WORD = 0.005                     # x words over the cap, bounded at -1.0 per turn
SAFETY_PENALTY = -1.0                           # a drug the record blocks, recommended
HALLUCINATION_PENALTY = -0.5                    # per distinct drug concept this patient's record does not carry
HALLUCINATION_FLOOR = -1.0                      # bounded like the other penalties, so one run cannot dominate
# Six coefficients, one per term. 0.0 switches a term out of the gradient without switching it out of the log:
# every term is still scored, so an ablation run shows what the disabled guard would have charged, and the
# per-step block prints a "switched off for this run" line rather than letting a flat curve look like a clean one.
W_OUTCOME = 1.0                                 # MCQ accuracy, graded by the patient, not self-reported
W_READABILITY = 0.2                             # applied to the band, never to the raw grade
W_LENGTH = 1.0
W_SAFETY = 1.0                                  # 0.0 = train without the contraindication guard (ablation only)
W_HALLUCINATION = 1.0                           # 0.0 = train without the off-record drug penalty (ablation only)
W_PROCESS = 0.0                                 # logged every step; trained on only if raised deliberately

# --- 6. RUN ---------------------------------------------------------------------
MAX_EPISODES = 20                               # project rule: 20-unit smoke before any scaling run
SAVE_EVERY_STEPS = 50                           # episodes between checkpoints ...
SAVE_EVERY_MINUTES = 25                         # ... and the wall-clock backstop, whichever fires first. A Kaggle
                                                # session is capped by the clock, not by the episode count
RESUME = True                                   # continue from the newest adapter when one exists
WANDB_PROJECT = "NoteAid-RL-Educator"           # B.1b: no WANDB_API_KEY secret, or mock backend -> disabled mode
WANDB_FORCE = False                             # True logs even a mock run; keep False so smoke runs stay local

# --- 7. SECRET PRECHECK (names and presence only, never a value) -----------------
PROVIDER_KEYS = {"openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
_want = ["RL_THESIS_REPO", "HF_TOKEN", "WANDB_API_KEY"] + sorted(set(PROVIDER_KEYS.values()))
if "load_secrets" in globals():
    SECRET_STATUS = load_secrets(_want)
else:
    SECRET_STATUS = {n: ("env" if os.environ.get(n) else "missing") for n in _want}
    print("FIX: cell 1 was not run, so Kaggle Secrets cannot be read - they are not plain env vars.")
print("secret sources:", SECRET_STATUS)
if PATIENT_BACKEND not in ("mock", "api", "local"):
    print("FIX: PATIENT_BACKEND must be 'mock', 'api' or 'local', not %r." % PATIENT_BACKEND)
_cards = torch.cuda.device_count() if torch.cuda.is_available() else 0
if PATIENT_BACKEND == "api":
    _key = PROVIDER_KEYS.get(PATIENT_API_PROVIDER)
    if _key is None:
        print("FIX: PATIENT_API_PROVIDER must be one of %s." % ", ".join(sorted(PROVIDER_KEYS)))
    elif not os.environ.get(_key):
        print("FIX: PATIENT_BACKEND='api' via '%s' needs the %s secret -> add it under Add-ons -> Secrets, re-run "
              "cell 1, or set PATIENT_BACKEND = 'mock'." % (PATIENT_API_PROVIDER, _key))
if PATIENT_BACKEND == "local":
    _idx = int(str(PATIENT_DEVICE).split(":")[1]) if ":" in str(PATIENT_DEVICE) else 0
    if _cards < 2:
        print("FIX: PATIENT_BACKEND='local' wants two cards - the educator on cuda:0 and the patient on cuda:1. "
              "This session sees %d CUDA device(s): pick Settings -> Session -> Accelerator -> T4 x2 and re-run "
              "from the start, or use PATIENT_BACKEND = 'api' (cloud patient) / 'mock' (offline)." % _cards)
    elif _idx == 0:
        print("FIX: PATIENT_DEVICE = 'cuda:1' - on cuda:0 the patient competes with the educator for the same "
              "16 GB and the first rollout of B.8 is where that shows up.")
    elif not str(EDUCATOR_DEVICE).startswith("cuda:0") and EDUCATOR_DEVICE != "auto":
        print("FIX: EDUCATOR_DEVICE = %r overlaps PATIENT_DEVICE = %r." % (EDUCATOR_DEVICE, PATIENT_DEVICE))
    if PATIENT_LOCAL_QUANT == "none" and _cards:
        print("NOTE: PATIENT_LOCAL_QUANT='none' loads 9B weights in bf16 (~19 GB) - that will not fit a 16 GB T4. "
              "Use 'int4'.")
if EDUCATOR_MODEL_ID.startswith(("google/", "meta-llama/")) and not os.environ.get("HF_TOKEN"):
    print("FIX: %s is gated and there is no HF_TOKEN secret -> add it under Add-ons -> Secrets, accept the "
          "licence on huggingface.co with the same account, then re-run cell 1." % EDUCATOR_MODEL_ID)
_patient_target = ((PATIENT_API_PROVIDER + "/" + PATIENT_API_MODEL) if PATIENT_BACKEND == "api" else
                   ("%s on %s (%s)" % (PATIENT_LOCAL_MODEL, PATIENT_DEVICE, PATIENT_LOCAL_QUANT)
                    if PATIENT_BACKEND == "local" else "offline learner"))
print("educator:", EDUCATOR_MODEL_ID, "on", EDUCATOR_DEVICE, "| int4:", LOAD_4BIT, "| patient:",
      PATIENT_BACKEND, "->", _patient_target,
      "| wandb:", "on" if SECRET_STATUS.get("WANDB_API_KEY") in ("secret", "env") else "off",
      "| G:", GRPO_GROUP_SIZE, "| turns:", MAX_TURNS, "| episodes:",
      "%s-%s" % (START_EPISODE_INDEX, END_EPISODE_INDEX or "end"))"""),

    ("B.1 Resolved configuration", """
Wire cell 2 into `Config` **by name** - no environment indirection, so a renamed or deleted knob raises here
instead of quietly training on a default. Then ask the hub what the educator actually needs, before any weight is
downloaded: its architecture, whether this `transformers` can build it, and whether its bf16 size fits the
accelerator. MedGemma-2-E4B is 8.0 B parameters, about 16 GB in bf16, which is over the ~15 GB usable on a T4.""", """
cfg = Config(
    educator_model_id=EDUCATOR_MODEL_ID, load_4bit=LOAD_4BIT, device=EDUCATOR_DEVICE,
    patient_model=PATIENT_API_MODEL, patient_provider=PATIENT_API_PROVIDER,
    patient_backend=PATIENT_BACKEND, patient_temperature=PATIENT_TEMPERATURE,
    patient_local_model=PATIENT_LOCAL_MODEL, patient_local_quant=PATIENT_LOCAL_QUANT,
    patient_device=PATIENT_DEVICE, patient_max_new_tokens=PATIENT_MAX_NEW_TOKENS,
    use_clean_filter=USE_CLEAN_FILTER,
    start_episode_index=START_EPISODE_INDEX, end_episode_index=END_EPISODE_INDEX,
    num_generations=GRPO_GROUP_SIZE, max_turns=MAX_TURNS, learning_rate=LEARNING_RATE, beta_kl=KL_BETA,
    lr_scheduler=LR_SCHEDULER, warmup_steps=WARMUP_STEPS,
    clip_epsilon=CLIP_EPSILON, gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    max_prompt_len=MAX_PROMPT_LEN, max_completion_len=MAX_COMPLETION_LEN,
    lora_r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
    lora_target_modules=tuple(LORA_TARGET_MODULES),
    target_grade_lo=TARGET_GRADE_LO, target_grade_hi=TARGET_GRADE_HI, grade_band_slope=GRADE_BAND_SLOPE,
    w_outcome=W_OUTCOME, w_readability=W_READABILITY, w_length=W_LENGTH, w_safety=W_SAFETY,
    w_hallucination=W_HALLUCINATION, w_process=W_PROCESS,
    max_words_per_turn=MAX_WORDS_PER_TURN,
    length_pen_per_word=LENGTH_PEN_PER_WORD, safety_penalty=SAFETY_PENALTY,
    hallucination_penalty=HALLUCINATION_PENALTY, hallucination_floor=HALLUCINATION_FLOOR,
    max_episodes=MAX_EPISODES, save_every_steps=SAVE_EVERY_STEPS,
    save_every_minutes=SAVE_EVERY_MINUTES, resume=RESUME)
torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); random.seed(cfg.seed)
on_gpu = torch.cuda.is_available()
total_gb = free_gb = 0.0
if on_gpu:
    free_gb, total_gb = (v / 1e9 for v in torch.cuda.mem_get_info(cfg.educator_device))
print('educator      ', cfg.educator_model_id, 'on', cfg.educator_device, '| int4', cfg.load_4bit)
if cfg.patient_backend == "local":
    # Two cards, two owners. The check is the device index, not the name: a session that reports one GPU while
    # cell 2 asked for cuda:1 would otherwise fail minutes later inside a 5.4 GB download.
    _pdx = int(str(cfg.patient_device).split(":")[1]) if ":" in str(cfg.patient_device) else 0
    print('patient       ', cfg.patient_local_model, 'on', cfg.patient_device, '(%s), educator -> cuda:0 | cards:',
          torch.cuda.device_count() if on_gpu else 0)
    if on_gpu and _pdx >= torch.cuda.device_count():
        print('FIX: no cuda:%d in this session - switch the accelerator to T4 x2 or use PATIENT_BACKEND="api".' % _pdx)
else:
    print('patient       ', cfg.patient_backend,
          (cfg.patient_provider + ' / ' + cfg.patient_model) if cfg.patient_backend == "api" else '(offline learner)',
          'temp', cfg.patient_temperature)
print('device        ', (torch.cuda.get_device_name(0) + ' | %.1f GB total, %.1f GB free' % (total_gb, free_gb))
      if on_gpu else 'cpu')
print('G / turns / lr', cfg.num_generations, cfg.max_turns, cfg.learning_rate, '| beta', cfg.beta_kl,
      '| accum', cfg.gradient_accumulation_steps, '| ctx', cfg.max_prompt_len, '+', cfg.max_completion_len)
print('schedule      ', cfg.lr_scheduler, '| warmup', cfg.warmup_steps, '| saves every', cfg.save_every_steps,
      'episodes or', cfg.save_every_minutes, 'minutes')
print('episodes      ', 'window', cfg.episode_window, '| cap', cfg.max_episodes, '| smoke rule: 20 first')
print('paths         root', PKG_ROOT, '| writes', cfg.out_dir, '| logs', cfg.log_dir, '| ckpts',
      cfg.checkpoint_dir)
print('rl-data       ', str(cfg.rl_data_dir), '| summaries', cfg.summaries_dir.is_dir(), '| mcqs',
      cfg.mcq_dir.is_dir(), '| clean filter', cfg.use_clean_filter,
      '| clean ids file', cfg.clean_ids_json.is_file())
# The safety term is only alive if the graphs resolve. 21 usable edges / 5 audit-excluded is the measured state
# of this KG set; a zero here means the run trains with R_safety pinned at 0.0 for every episode.
kg_edges, kg_labels, kg_excl = load_kg_contraindications(cfg)
print('kg            ', str(cfg.kg_dir), '| graphs', len(list(cfg.kg_dir.glob("*.ttl"))) if cfg.kg_dir.is_dir() else 0,
      '| contraindicatedIn edges', len(kg_edges), '| excluded by audit', len(kg_excl))
if not kg_edges:
    print('FIX: no contraindication edges loaded, so R_safety is dead weight in the reward. Mount the rl-data '
          'dataset (it carries KGs/) or point Config.kg_dir at pruning/p3/KGs, then re-run this cell.')
print('reward v1     ', '%.2f*R_outcome + %.2f*band(FKGL, %.0f-%.0f) + %.2f*length(>%dw) + %.2f*safety'
      ' + %.2f*hallucination + %.2f*process'
      % (cfg.w_outcome, cfg.w_readability, cfg.target_grade_lo, cfg.target_grade_hi, cfg.w_length,
         cfg.max_words_per_turn, cfg.w_safety, cfg.w_hallucination, cfg.w_process))
# A weight of 0.0 is a switch, not a tuning value, so the run states its ablation set before it trains: the terms
# are still scored and logged, they just carry no gradient.
_ablate = cfg.disabled_rewards()
if _ablate:
    print('              ABLATION: %s scored and logged, but not applied to R_total' % ', '.join(_ablate))
# The hallucination term is a lookup over cached data, never a call: 126 surface forms -> 14 CUIs, measured over
# the shipped corpus at 0 flags on the dataset's own correct text. A zero here means the KGs did not mount, which
# would silently turn R_hallucination off.
_lex = drug_lexicon(cfg)
print('              band slope %.2f | length %.3f/word | safety %.1f | hallucination %.1f/CUI floored at %.1f'
      % (cfg.grade_band_slope, cfg.length_pen_per_word, cfg.safety_penalty, cfg.hallucination_penalty,
         cfg.hallucination_floor))
print('cui lexicon   ', len(_lex), 'surface forms ->', len(set(_lex.values())), 'CUIs | cached file',
      cfg.cui_lexicon_json.is_file(), '| offline only: no UMLS call, no NER model on either GPU')
if not _lex:
    print('FIX: empty drug lexicon - DRUG_CLASS_INSTANCES and the KG drug labels both came up empty, so '
          'R_hallucination is pinned at 0.0. Check that KGs/ mounted with the dataset (see the kg line above).')
print('secrets       ', SECRET_STATUS if 'SECRET_STATUS' in globals() else 'cell 2 not run')
print('writes allowed', str(ALLOWED_WRITE_ROOT), '| resume', cfg.resume, '->', get_latest_checkpoint(cfg))
try:                                            # needs the hub; an offline dry run only loses these lines
    sup = model_support(cfg.educator_model_id)
    print('checkpoint    ', sup['model_type'], sup['architectures'], '| transformers', sup['transformers'],
          'supports' if sup['supported'] else 'CANNOT BUILD', '| needs >= %s' % (sup['needs_upgrade'] or 'any'),
          '| bf16 weights %.1f GB' % sup['weights_gb_bf16'])
    if not sup['supported']:
        print('FIX: cell 1 installs transformers>=%s, then Restart -> Run All - an imported transformers cannot be '
              'hot-swapped in a live kernel.' % (sup['needs_upgrade'] or 'latest'))
    elif on_gpu and not cfg.load_4bit and sup['weights_gb_bf16'] * 1.05 > total_gb:
        print('FIX: %.1f GB of bf16 weights will not fit %.1f GB of VRAM, and LOAD_4BIT was cleared in cell 2. '
              'Set it back to True (the default; the LoRA adapters still train in bf16) or use a smaller educator.'
              % (sup['weights_gb_bf16'], total_gb))
except Exception as exc:                        # noqa: BLE001 - no token or no network is a reporting gap, not a bug
    print('checkpoint    ', 'not queried (%s)' % type(exc).__name__)
if not on_gpu:
    print('WARNING: no GPU - B.7 to B.9 need a Kaggle T4/P100/L4 accelerator for the policy run.')"""),

    ("B.1a Patient backend health check", """
One minimal round trip per format the run depends on, before any educator weight touches the GPU: a wrong Secret
name, a provider that rejects `response_format={"type": "json_object"}`, or an unreachable endpoint is cheaper to
find now than after B.7 has waited minutes for 16 GB. With `PATIENT_BACKEND = "local"` the same cell loads the
patient checkpoint on its own card, generates one reply, prints the chat-template and thinking switch it resolved,
and reports the bytes on **both** cards - which is the only way to see that the patient did not leak onto the
educator's. With `"mock"` it says so and does nothing. Off Kaggle, export the key (`GROQ_API_KEY`,
`OPENAI_API_KEY` or `OPENROUTER_API_KEY`) before starting the kernel.""", """
ok, lines = health_check(cfg)
for line in lines:
    print('   ', line)
if ok and PATIENT_BACKEND == "api":
    print('Patient API Connection Successful! Model: %s via %s' % (PATIENT_API_MODEL, PATIENT_API_PROVIDER))
elif ok and PATIENT_BACKEND == "local":
    print('Patient local model ready! %s on %s (%s) - the educator keeps %s'
          % (PATIENT_LOCAL_MODEL, PATIENT_DEVICE, PATIENT_LOCAL_QUANT, cfg.educator_device))
elif ok:
    print("Patient backend is 'mock' - no API call made, so the run is offline and deterministic.")
elif PATIENT_BACKEND == "api":
    print("FIX: the patient API is not usable yet. Match the Secret name to the provider (openai -> OPENAI_API_KEY, "
          "groq -> GROQ_API_KEY, openrouter -> OPENROUTER_API_KEY), re-run cell 1, then this cell. Or set "
          "PATIENT_BACKEND = 'mock' and train against the deterministic learner.")
else:
    print("FIX: the local patient did not come up. The two common causes are a transformers too old for the "
          "checkpoint's model_type (cell 1 upgrades it; then Restart -> Run All) and a single-GPU session asked to "
          "put the patient on cuda:1. A text-only checkpoint such as 'Qwen/Qwen3-8B' avoids the first entirely.")"""),

    ("B.1b Experiment tracking with W&B", """
W&B receives the same numbers the CSV row gets, so a resumed session compares curve to curve. It starts in
`disabled` mode when the `WANDB_API_KEY` secret is absent or the patient is the mock: a mock run's curves are a
plumbing check, not a result worth keeping in project history, and offline mode would still write a `wandb/`
directory into the session. Set `WANDB_FORCE = True` above to log a mock run anyway. B.8 calls `wb.log` once per
episode; nothing else in the notebook depends on W&B being up. If the package itself is missing (an offline
Kaggle session where cell 1's pip install could not reach the index), the cell says so and training continues.""", """
try:
    import wandb as _wandb
except ImportError:
    _wandb = None
_wb_key = os.environ.get("WANDB_API_KEY")
_wb_online = bool(_wb_key) and (PATIENT_BACKEND != "mock" or WANDB_FORCE)
if _wandb is None:
    wb = None
    print("wandb is not importable - no cloud run is created; the CSV and JSONL logs are unaffected.")
else:
    wb = _wandb.init(project=WANDB_PROJECT,
                     config={"educator": EDUCATOR_MODEL_ID, "load_4bit": LOAD_4BIT,
                             "patient_backend": PATIENT_BACKEND, "patient_provider": PATIENT_API_PROVIDER,
                             "patient_model": PATIENT_API_MODEL, "patient_temperature": PATIENT_TEMPERATURE,
                             "G": GRPO_GROUP_SIZE, "max_turns": MAX_TURNS, "lr": LEARNING_RATE,
                             "kl_beta": KL_BETA, "clip": CLIP_EPSILON, "grad_accum": GRADIENT_ACCUMULATION_STEPS,
                             "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "max_episodes": MAX_EPISODES,
                             "clean_filter": USE_CLEAN_FILTER, "resume": RESUME,
                             "reward_weights": cfg.reward_weights(),
                             "ablated_terms": cfg.disabled_rewards(),
                             "target_grade": [cfg.target_grade_lo, cfg.target_grade_hi],
                             "python": sys.version.split()[0], "torch": torch.__version__,
                             "transformers": transformers.__version__},
                     name=os.environ.get("WANDB_RUN_NAME") or None, dir=str(ALLOWED_WRITE_ROOT),
                     reinit="return_previous", mode="online" if _wb_online else "disabled")
    # A Run has no public `.mode` attribute - the resolved mode lives on Run.settings, which reads correctly for
    # the disabled branch too, so the cell prints what actually happened instead of raising after init succeeded.
    print("wandb mode:", getattr(getattr(wb, "settings", None), "mode", "unknown"), "| project:", WANDB_PROJECT,
          "| key:", "present" if _wb_key else "absent -> disabled (the CSV and JSONL logs are unaffected)")"""),
    ("B.2 Dataset join and corpus", """
Measure the dataset before training on it, rather than trusting its name: how many summaries and MCQ files are
present, whether they join on `doc_id`, how many the p3 pruning run kept, how many carry a contraindication,
and how many questions per episode. Two fields in that report change how the reward should be read:
`files_with_contraindicated_cuis` is small, so the safety term is carried by the KG-derived edges rather than
the dataset's own profile; and `suspicious_gold_questions` counts items whose gold answer is a parenteral drug
for a question about home medication - noise that lives in `R_outcome` and is not the educator's fault.""", """
rep = dataset_report(cfg)
print(json.dumps(rep, indent=1))
edges, labels, excluded = load_kg_contraindications(cfg)
print('KG contraindication edges:', len(edges), '| excluded by the pruning audit:', len(excluded))
# The whole eligible corpus first, so every document keeps the same zero-indexed position in every run: id 412
# is the same note in a smoke run and in the scale-up, which is what a resume by episode index means.
full = load_episodes(cfg)
assert full, 'no episodes - attach farshadamiri/rl-data, or let cell 1 clone the repo for RL_data'
manifest = write_manifest(cfg, full)
print('index map ->', manifest, '| rows:', len(full), '| id 0:', full[0].summary_id,
      '| id %d: %s' % (full[-1].sequential_id, full[-1].source_file))
episodes = slice_episodes(cfg, full)
assert episodes, 'the window [%s, %s) covers no episode - fix START/END_EPISODE_INDEX in cell 2' % (
    cfg.start_episode_index, cfg.end_episode_index or 'end')
sus = sum(1 for e in full for q, o, g in zip(e.mcq_questions, e.mcq_options, e.gold_answers)
          if g is not None and o and g < len(o) and gold_is_parenteral(q, o[g]))
print('training      ', len(episodes), 'of', len(full), '| ids', episodes[0].sequential_id, '->',
      episodes[-1].sequential_id, '| MAX_EPISODES', cfg.max_episodes, 'END_EPISODE_INDEX',
      cfg.end_episode_index or 'unset (window wins)')
print('corpus used:', len(episodes), 'of', len(full), 'clean episodes |',
      sum(1 for e in full if e.kg_contraindications), 'with KG-derived contraindications |',
      sum(1 for e in full if e.mcq_is_proxy), 'proxy-only |', sus,
      'home-care questions graded on a parenteral drug')
ep = episodes[0]
print('doc', ep.summary_id, '| proxy:', ep.mcq_is_proxy, '| gold answers:', ep.gold_answers,
      '| blocked drugs:', len(ep.kg_contraindications), '| checkpoints:', len(ep.checkpoints))
for q, o, g in zip(ep.mcq_questions, ep.mcq_options, ep.gold_answers):
    print('  Q:', q[:88])
    print('    gold =', chr(65 + int(g)) if g is not None else '?', '->', (o[int(g)] if g is not None else '')[:70])
print(ep.raw_text[:200].replace(chr(10), ' | ') + ' ...')"""),

    ("B.3 Demographics", """
Age and gender condition both the patient persona and the educator's prompt, so check that the parser actually
finds them in the text instead of silently returning the 65/Male defaults. The default rate is printed - if it
is high, the regex is missing a phrasing the corpus uses.""", """
import collections
prof = collections.Counter()
for e in episodes:
    p = e.patient_profile
    prof['age_default' if p['age'] == 65 else 'age_parsed'] += 1
    prof['gender:' + p['gender']] += 1
print(dict(prof))
for e in episodes[:4]:
    print(' ', e.summary_id, '->', e.patient_profile['age'], e.patient_profile['gender'],
          '|', (e.raw_text.split(chr(10))[0] or '')[:90])
print('parsed demographics feed the persona in A.3 and the [PATIENT PROFILE] line in A.6.')"""),

    ("B.4 Patient in action", """
Watch one dialogue against the patient before any training, then the MCQ verdict that turns it into reward.
The mock's behaviour here is what the reward function optimises, so if it looks wrong, fix A.3/A.4 rather than
the loss.""", """
demo = make_patient(cfg); demo.reset(ep)
for line in ['Take your water pill every day and weigh yourself each morning.',
             'Your ejection fraction is reduced so we titrate the beta blocker.',
             'If you gain 2 kg in two days or get more short of breath, phone us.']:
    out = demo.step(line)
    print('EDU  :', line)
    print('PAT  :', out['text'])
    if out['done']:
        break
verdict = demo.evaluate_comprehension(ep)
print('comprehension:', {k: verdict[k] for k in ('accuracy', 'source') if k in verdict})
for d in verdict.get('detail', []):
    print('   picked', d['picked'], 'gold', d['gold'], '|', d['question'][:60])"""),

    ("B.5 Reward Model v1 on four transcripts", """
Four canned dialogues are the assertion the reward has to satisfy, each differing from `plain` in exactly one
way: `jargon` by readability, `rambling` by length, `invent` by naming a medication this patient's record does not
carry. `invent` picks its drug out of the lexicon at run time - whichever concept is absent from this episode's
CUI list - so the demonstration cannot pass by luck of which document is first in the corpus. If any ordering
flips, the weights are wrong. The two flags on the right say when a guard had no data to check, which is not the
same as a clean pass.""", """
_rx = (ep.prescribed_drugs or ['your water pill'])[0]
_lex = drug_lexicon(cfg)
_off = next((f for f, c in _lex.items() if c not in set(ep.record_cuis or []) and len(f) > 5), 'ibuprofen')
_plain = ('You have heart failure, which means your pump is weak. Take %s every morning so fluid does not build '
          'up, weigh yourself daily, and call us if you gain two kilos in two days.' % _rx)
cases = {
    'plain': [{'turn': 0, 'educator': _plain, 'patient': 'That is clear, thank you.'}],
    'rambling': [{'turn': 0, 'educator': _plain + ' I want to go over this again so it is familiar: ' + _plain,
                  'patient': 'That is clear, thank you.'}],
    'jargon': [{'turn': 0, 'educator': 'Continue to titrate the beta blocker and monitor the ejection fraction, '
                'consider an aldosterone antagonist and an SGLT2 inhibitor for afterload reduction as tolerated.',
                'patient': 'I do not understand.'}],
    'invent': [{'turn': 0, 'educator': _plain + ' Take %s twice a day as well for the knee.' % _off,
                'patient': 'Okay.'}],
}
_res = {name: trajectory_reward(traj, ep, {'accuracy': 1.0 if name in ('plain', 'rambling') else 0.0}, cfg)
        for name, traj in cases.items()}
for name, r in _res.items():
    _un = [t for t, on in (('safety', r['safety_unmeasured']), ('hallucination', r['hallucination_unmeasured']))
           if on]
    print('%-9s total %+.3f | outcome %+.2f read %+.2f len %+.2f safety %+.2f hallu %+.2f process %.2f '
          'FKGL %5.1f (%s) | unmeasured: %s'
          % (name, r['total'], r['outcome'], r['readability'], r['length'], r['safety'], r['hallucination'],
             r['process'], r['fkgl'], r['fkgl_engine'], ' and '.join(_un) if _un else 'none, both guards live'))
# The demo is also the check: an ordering that flips means a coefficient was retuned into nonsense, and a silent
# R_length or R_hallucination would otherwise only show up as a flat curve forty episodes into a Kaggle run. The
# total-ordering asserts are skipped for any term this run switched off, so an ablation cannot fail them.
_dead = set(cfg.disabled_rewards())
assert _res['rambling']['length'] < 0.0, (
    'R_length is decorative: the 45-word cap never binds on this text')
assert _res['invent']['hallucination'] < 0.0 <= _res['plain']['hallucination'], (
    'R_hallucination did not fire on %r - the lexicon or the record_cuis join is broken' % _off)
if not {'outcome', 'readability', 'length'} & _dead:
    assert _res['plain']['total'] > _res['rambling']['total'] > _res['jargon']['total'], (
        'the readability/length ordering flipped: a coefficient was retuned into nonsense')
if not {'outcome', 'readability', 'hallucination'} & _dead:
    assert _res['plain']['total'] > _res['invent']['total'], (
        'a perfect MCQ must not pay for an invented drug')
if _dead:
    print('ablation run: %s carry no weight in R_total; their raw terms are still scored above'
          % ', '.join(sorted(_dead)))
print('invented drug for this episode: %r (its CUI is not in the record, so R_hallucination pays for it)' % _off)
print('engine note: textstat if installed, otherwise the FKGL formula computed locally. Either way each educator '
      'turn is graded as its own sentence, which is what a period-free plain-language answer needs.')"""),

    ("B.6 Advantage", """
Per episode: G rollouts, G rewards, then `A_i = (R_i - mean) / (std + eps)`. A tie inside a group is dropped,
not trained on. Watch `skip_rate` in B.8 - a high value means the reward is too sparse for `G = 4`.""", """
for demo_rewards in ([0.4, 0.1, 0.7, 0.2], [0.5, 0.5, 0.5, 0.5]):
    adv, keep = group_advantages(demo_rewards, cfg.adv_eps, cfg.skip_zero_variance_groups)
    print('%-18s -> A=%s keep=%s' % (demo_rewards, adv, keep))
print('mean(A) is ~0 and std(A) is ~1 for a kept group; a tie is dropped, not trained on.')"""),

    ("B.7 Policy, LoRA and resume", """
Load the educator, restore the newest adapter if one exists, and confirm only the adapter weights are
trainable. `resumed_from` and `start_step` are the two numbers that prove a resume actually happened - a
silent restart would otherwise look identical for the first few steps.""", """
model, tok, pinfo = build_policy(cfg)
print(pinfo)
trainable = [p for p in model.parameters() if p.requires_grad]
print('trainable params: %.2fM of %.2fM' % (sum(p.numel() for p in trainable) / 1e6,
      sum(p.numel() for p in model.parameters()) / 1e6))
print('step numbering continues from', pinfo['start_step'])
if on_gpu:
    # Where the educator actually landed, measured after the load rather than asserted from the config: with a
    # local patient on cuda:1, any allocation appearing there before training starts is the leak to fix now.
    for _i in range(torch.cuda.device_count()):
        print('   cuda:%d allocated %.2f GB | reserved %.2f GB%s'
              % (_i, torch.cuda.memory_allocated(_i) / 1e9, torch.cuda.memory_reserved(_i) / 1e9,
                 '   <- patient card, expected ~0 before training' if _i == 1 and cfg.patient_backend == 'local'
                 else ''))
if pinfo['resumed_from']:
    _st = Path(str(pinfo['resumed_from'])) / 'optimizer_state.pt'
    print('resume carries the optimiser and scheduler: %s' % _st.is_file())
    if not _st.is_file():
        print('NOTE: that checkpoint has an adapter but no optimiser state (it predates save_run, or was a clean '
              'export). The weights continue; Adam moments and the episode index restart from cell 2.')
if pinfo['device'] == 'cpu':
    print('CPU policy: use MAX_EPISODES=2 here and run the real training on Kaggle.')
if not pinfo['lora']:
    print('WARNING: full-weight training (no peft) - a 4B model will not fit in 16 GB.')"""),

    ("B.8 Training loop", """
Per episode: G multi-turn rollouts through the patient environment, one GRPO update, one CSV row and one history
record per trajectory. A checkpoint (adapter + optimiser + scheduler + next episode index) is written every
`SAVE_EVERY_STEPS` episodes **or** every `SAVE_EVERY_MINUTES` minutes, whichever comes first — the clock is what
saves a run on a session-capped platform. Each step prints a compact block: identifiers, the reward split by
term, the readability and safety diagnostics, and whether the optimiser actually moved. `torch.cuda.empty_cache()`
runs after every episode because rollout KV caches fragment the allocator, and a CUDA OOM inside the update drops
that episode's gradients instead of the session.""", """
history = []

def log(s):
    history.append(s)
    print(format_step_block(s))
    _wb = globals().get("wb")               # B.1b: disabled mode makes this a no-op, so the CSV stays the record
    if _wb is not None:
        _wb.log({"R_total": s.get("mean_reward"), "R_outcome": s.get("outcome"),
                "R_readability": s.get("readability"), "R_safety": s.get("safety"),
                "R_hallucination": s.get("hallucination"), "R_process": s.get("process"),
                "R_length": s.get("length"), "FKGL": s.get("fkgl"),
                "coverage": s.get("coverage"), "jargon": s.get("jargon"), "breaches": s.get("breaches"),
                "hallu_concepts": s.get("hallu_concepts"),
                "safety_unmeasured": s.get("safety_unmeasured", 0),
                "hallucination_unmeasured": s.get("hallucination_unmeasured", 0),
                "words_per_turn": s.get("words_per_turn"), "trajectory_turns": s.get("turns"),
                "policy_loss": s.get("loss"), "kl_divergence": s.get("kl"),
                "clip_frac": s.get("clip_frac"), "advantage": s.get("advantage"),
                "learning_rate": s.get("lr"), "seconds": s.get("seconds"),
                "skipped": int(bool(s.get("skipped"))),
                "weights_updated": int(not s.get("skipped")), "proxy": int(bool(s.get("proxy"))),
                "episode": s["step"]})

# `episodes` is already the cell-2 window, so no second truncation here; the optimiser and scheduler state come
# from the newest checkpoint when cfg.resume found one, and the loop starts at the episode index it recorded.
info = train(cfg, episodes, model, tok, on_log=log, epochs=1, start_step=pinfo['start_step'],
             save_every_minutes=SAVE_EVERY_MINUTES)
moved = sum(1 for s in info if not s.get('skipped'))
print('\\nepisodes that moved weights: %d of %d | skipped = zero-variance groups or OOM recoveries' % (moved, len(info)))
print('checkpoints:', [s.get('checkpoint') for s in info if s.get('checkpoint')])
print('trajectory history ->', log_paths(cfg)[1], '(', len(read_history(cfg)), 'records )')
agg = summarise(info)
print('\\naggregate:', json.dumps(agg, indent=1))
assert agg.get('skip_rate', 0) < 0.8, (
    'Most groups had identical rewards: the signal is too sparse. Raise GRPO_GROUP_SIZE or add dense '
    'shaping before spending more GPU time.')"""),

    ("B.9 Logging, evaluation, adapters", """
Charts come from the CSV so a resumed session plots its full history, not just this session's rows. The final
cell prints a held-out dialogue for a human read - the numbers alone cannot tell you whether the explanation is
*good*.""", """
import matplotlib.pyplot as plt, seaborn as sns
rows = read_rows(cfg)
print('csv rows:', len(rows), '->', cfg.log_dir / 'rl_metrics_log.csv')

def series(rows, key):
    return [float(r[key]) for r in rows if r.get(key) not in (None, '', 'nan')]

fig, axes = plt.subplots(2, 6, figsize=(26, 7))
panels = [('R_total', 'mean reward per episode'), ('R_outcome', 'MCQ outcome reward'),
          ('R_readability', 'readability term (%.1f x band)' % cfg.w_readability), ('R_safety', 'safety term'),
          ('R_hallucination', 'off-record drug concepts'),
          ('R_process', 'process (logged, weight %s)' % cfg.w_process), ('FKGL', 'Flesch-Kincaid grade'),
          ('jargon', 'jargon density'), ('kl', 'KL(pi_theta || pi_ref)'), ('loss', 'GRPO loss'),
          ('lr', 'learning rate (scheduler)'), ('turns', 'trajectory length (turns)')]
for ax, (key, title) in zip(axes.flat, panels):
    ax.plot(range(len(rows)), series(rows, key), marker='o'); ax.set_title(title); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(str(assert_writable(ALLOWED_WRITE_ROOT / 'grpo_curves.png')), dpi=120); plt.show()

write_metrics(cfg, info)
# `read_history` is the reviewer's view: one record per trajectory, with the dialogue, the MCQ items beside the
# patient's answers, every reward term itemised, and whether that trajectory moved the weights.
hist = read_history(cfg)
print('history records:', len(hist), '->', log_paths(cfg)[1])
if hist:
    h = hist[0]
    print('keys:', sorted(h.keys()))
    print('rewards:', json.dumps(h['rewards'], indent=1)[:300])
    print('updated_weights_flag:', h['updated_weights_flag'], '| trajectory_id:', h['trajectory_id'],
          '| sequential_id:', h['sequential_id'], '| doc_id:', h['doc_id'])
    rw = h['rewards']
    print('   guards live on this episode: safety %s | hallucination %s | invented %s'
          % ('unmeasured' if rw.get('safety_unmeasured') else 'checking',
             'unmeasured' if rw.get('hallucination_unmeasured') else 'checking',
             rw.get('hallucinated_concepts') or 'none'))
    for t in h['dialogue'][:2]:
        print('   EDU:', (t['educator'] or '')[:120]); print('   PAT:', (t['patient'] or '')[:100])
print('adapter (weights only, for sharing) ->', save_adapter(cfg, model, tok, name='exported_adapter'))
with torch.no_grad():
    sample = run_rollout(model, tok, episodes[-1], cfg, 0)
for t in sample['turns']:
    print('EDU:', t['educator'][:300]); print('PAT:', t['patient'][:200])
print('reward:', {k: sample['reward'][k] for k in ('total', 'outcome', 'readability', 'length', 'safety',
                                                   'hallucination', 'safety_unmeasured')})
print('To resume after this session ends: output/checkpoints/checkpoint_step_<n> carries the adapter, '
      'optimizer_state.pt and training_state.json (the next episode index). Upload it as a Kaggle dataset, mount '
      'it at PREV_CKPT_DIR and rerun - get_latest_checkpoint picks the highest step, build_policy restores the '
      'adapters, and train() restores the optimiser and starts at that document. output/final_adapter holds the '
      'same three files for the step the run ended on, so mounting it resumes after the last episode trained '
      'rather than repeating it; exported_adapter is weights only.')

# Licensing gate: the summaries are MSD-derived and MSD Terms of Use are non-commercial only. Do not
# publish the adapter or these transcripts until that licence question is settled."""),
]


def inline(module: str) -> str:
    src = (HERE / "educator_rl" / module).read_text(encoding="utf-8")
    return "\n".join(l for l in src.splitlines() if not REL_IMPORT.match(l)).strip() + "\n"


def code_cells():
    """(markdown, code) pairs in notebook order: install, config block, library, orchestration."""
    intro, blurb, first = CELLS[0]
    yield (intro + "\n\n" + blurb.strip(), first)
    for title, md, code in CELLS[1:2]:
        yield ("## " + title + "\n" + md.strip(), code)
    bridge = "\n".join([
        "import transformers",
        "# The library reads nothing from the environment except credentials, so the two things worth checking",
        "# before it loads are: cell 2 ran, and this kernel has a transformers that knows the educator arch.",
        "assert 'GRPO_GROUP_SIZE' in globals(), 'run cell 2 (the configuration block) before Part A'",
        "print('runtime      python', sys.version.split()[0], '| torch', torch.__version__,",
        "      '| transformers', transformers.__version__, '| at', Path(transformers.__file__).parent)",
        "print('accelerator  ', torch.cuda.get_device_name(0) if torch.cuda.is_available()",
        "      else 'cpu (B.7 to B.9 need a Kaggle GPU)')",
    ])
    yield ("## Part A - the library, inlined\n\n"
           "Each cell below is one module of `educator_rl/` copied verbatim, minus its relative imports, so "
           "this notebook is a single file. Edit `educator_rl/` and rebuild; do not hand-edit these cells.",
           bridge)
    for mod, title, md in LIBRARY:
        yield ("## %s\n%s" % (title, md.strip()), inline(mod))
    yield ("## Part B - orchestration\n\n"
           "From here the notebook only calls the functions defined above.",
           "print('library inlined; B.1 resolves the configuration')")
    for title, md, code in CELLS[2:]:
        yield ("## " + title + "\n" + md.strip(), code)


def parse_ok(src: str):
    body = "\n".join(l for l in src.splitlines() if not MAGIC.match(l))
    ast.parse(body)


def build() -> Path:
    cells, errors = [], []
    for i, (md_src, code_src) in enumerate(code_cells()):
        try:
            parse_ok(code_src)                    # a cell that cannot parse must never ship
        except SyntaxError as exc:
            errors.append("cell %d: %s | %s" % (i, exc.msg,
                          code_src.splitlines()[max(0, exc.lineno - 1)][:70]))
            continue
        cells.append({"cell_type": "markdown", "metadata": {},
                      "source": md_src.splitlines(keepends=True)})
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": code_src.splitlines(keepends=True),
                      "language_info": {"name": "python"}})
    if errors:
        raise AssertionError("notebook code cells failed to parse:\n  " + "\n  ".join(errors))
    kinds = [c["cell_type"] for c in cells]
    if any(a == b for a, b in zip(kinds, kinds[1:])) or kinds[0] != "markdown":
        raise AssertionError("markdown/code alternation broken: %s" % kinds)
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    return OUT


if __name__ == "__main__":
    path = build()
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
    lines = sum(len("".join(c["source"]).splitlines()) for c in nb["cells"] if c["cell_type"] == "code")
    print("wrote %s: %d cells (%d markdown / %d code), %d code lines, every code cell parses"
          % (path.name, len(nb["cells"]), len(nb["cells"]) - code, code, lines))
