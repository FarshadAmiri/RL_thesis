"""Generates rl_educator_grpo_training.ipynb: a thin driver around the `educator_rl` package.

The notebook imports the package from the `RL_thesis` clone cell 1 creates - it carries no library code of its
own. Its cells do three things: the parameter sheet (cell 2), the feedback cells that call `preflight`, and the
run cells that call `train`/`report`. `educator_rl/` is the single place the logic is edited and tested
(smoke.py runs against the package); this builder holds only the cell sources.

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
# only `!` is treated as IPython syntax; `%` appears as a string-format operator at the start of a continuation
# line, so a looser rule silently deletes real code
MAGIC = re.compile(r"^\s*!")

CELLS = [
    ("# NoteAid Educator Agent - multi-turn GRPO training (Kaggle T4 / P100 / L4)", """
A thin driver, not a copy of the library: cell 1 clones `FarshadAmiri/RL_thesis` and imports `educator_rl`
from it, so the logic lives in files you can edit, lint and test - this notebook only sets parameters and
prints feedback. Trains an **Educator** (default `google/medgemma-1.5-4b-it`, int4) to explain cardiology
discharge summaries to a simulated **Patient** with GRPO + LoRA, against `farshadamiri/rl-data`.

Where things live:

- **cell 2** - every knob you tune: educator/patient models, LoRA, GRPO, the six reward weights, data window,
  save cadence, resume, W&B. Plain values, no environment indirection.
- **B.1** - builds `Config` from those names and prints the resolved plan, the data/KG paths, the
  **ablation set** (any reward weight left at 0.0) and the **resume point** it would continue from.
- **B.1a / B.1b** - patient round trip and experiment tracking, before any GPU weight is loaded.
- **B.2-B.6** - the corpus, demographics, one patient dialogue, the reward orderings and the advantage math.
- **B.7-B.9** - load the policy (and resume), train, then plot, inspect and export the adapter.

**Two settings live outside the notebook.** Attach a GPU (Settings -> Session -> Accelerator -> T4 x2) before
running cell 1; cell 1 prints what torch actually sees. Add `HF_TOKEN` as a Secret with the MedGemma licence
accepted, or the gated download fails at B.7. A Kaggle Secret is *not* an environment variable - cell 1 reads
them through `UserSecretsClient` into `os.environ`, which is the only path `transformers` and the OpenAI SDK
see.

**Reproducible edits.** Change `educator_rl/*.py`, run `python smoke.py`, then `python build_rl_notebook.py`.
Hand edits to the generated `.ipynb` are lost at the next build. Diagnostics for a failed start are in
`preflight.py`; the loop wrapper and charts are in `report.py`.

**Before the first GPU minute** run `python smoke.py`: reward math, advantage math, one real gradient step,
the dataset join, the resume picker, the secret loader, the write guard, and this notebook executed
top-to-bottom against a stubbed policy.""", """
import os, sys, subprocess
from pathlib import Path

# --- dependencies ------------------------------------------------------------------------------
# transformers>=5.5 clears the floor for every educator in cell 2: google/medgemma-1.5-4b-it is model_type
# "gemma3" (needs 4.50), and the google/medgemma-2-E4B-it alternative declares "gemma4" (needs 5.5). Upgrading is
# not enough on its own - if transformers was already imported in this kernel, use Restart -> Run All.
# Only transformers carries a version floor. torch/pandas/matplotlib/seaborn come with the Kaggle image and
# stay at its build versions: pip -U torch can pull a build whose CUDA does not match the node's driver.
PIP_SPECS = ["transformers>=5.5", "peft", "bitsandbytes", "accelerate", "sentencepiece", "textstat",
             "tiktoken", "openai", "wandb"]
pip_exit = subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + PIP_SPECS, check=False).returncode

DEFAULT_REPO_URL = "https://github.com/FarshadAmiri/RL_thesis"


def kaggle_secret(name):
    # One secret read before the package exists: a private clone URL may carry a token. Off Kaggle the value
    # can only come from the exported environment.
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


REPO_URL = kaggle_secret("RL_THESIS_REPO") or os.environ.get("RL_THESIS_REPO") or DEFAULT_REPO_URL
os.environ.setdefault("RL_THESIS_REPO", REPO_URL)
REPO_DIR = "./RL_thesis"
LINK_REPO = os.environ.get("RL_THESIS_LINK", "1") not in ("0", "false", "False")
clone_ok, sha, clone_err = True, "?", ""
if LINK_REPO:
    cmd = (["git", "-C", REPO_DIR, "pull", "--quiet"] if Path(REPO_DIR).is_dir()
           else ["git", "clone", "--quiet", "--depth", "1", REPO_URL, REPO_DIR])
    res = subprocess.run(cmd, capture_output=True, text=True)
    clone_ok, clone_err = res.returncode == 0, res.stderr.strip()
    if clone_ok:
        sha = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
else:
    print("repo link skipped (RL_THESIS_LINK=0) - the notebook imports the package from the cwd.")

# The clone IS the working tree: config.repo_checkout() resolves the same folder, so RL_data is read from
# inside it and output/ - logs, checkpoints, adapters - is written there too.
sys.path.insert(0, str(Path(REPO_DIR).resolve()))
import educator_rl         # noqa: E402
from educator_rl import boot   # noqa: E402

boot.load_secrets()
boot.report(repo_dir=REPO_DIR, repo_url=REPO_URL, sha=sha, pip_exit=pip_exit,
            clone_ok=clone_ok, clone_err=clone_err, link_repo=LINK_REPO)"""),

    ("Cell 2 - Global configuration block (second code cell)", """
The only cell you edit for a normal run, and it is plain Python values - no environment variables. B.1 wires
them to `Config` **by name**, so a typo or a deleted knob fails at construction instead of silently training
on a default. Re-run B.1 after any change here: it prints the resolved plan and the FIX for anything this
machine cannot satisfy.""", """
# --- 1. EDUCATOR ----------------------------------------------------------------
EDUCATOR_MODEL_ID = "google/medgemma-1.5-4b-it"  # gated, model_type gemma3, 4B dense. int4 ~2.5 GB on one T4
LOAD_4BIT = True                                # int4 keeps the whole card free for the update's logits
EDUCATOR_DEVICE = "auto"                        # -> cuda:0. Never bare "cuda": an unindexed device lets a
                                                # quantised load spread across both GPUs and onto the patient's
# EDUCATOR_MODEL_ID = "google/medgemma-2-E4B-it"          # older default: 8.0B STORED params = 15.99 GB, and a
#                                                          # bf16 remainder bnb cannot quantise; needs transformers>=5.5
# EDUCATOR_MODEL_ID = "google/medgemma-4b-it"   # v1 4B, 8.60 GB bf16; model_type gemma3
# EDUCATOR_MODEL_ID = "qwen/Qwen2.5-3B-Instruct"   # ungated: no licence step, loads on transformers 4.x

# --- 2. PATIENT SIMULATOR -------------------------------------------------------
PATIENT_BACKEND = "local"                       # mock | api (cloud) | local (a second GPU runs the patient)
PATIENT_API_PROVIDER = "openai"                 # api only: openai | groq | openrouter
PATIENT_API_MODEL = "gpt-4o-mini"               # openai: gpt-4o-mini - groq: llama-3.3-70b-versatile,
                                                # llama3-8b-8192 - openrouter: meta-llama/llama-3.3-70b-instruct
PATIENT_LOCAL_MODEL = "Qwen/Qwen3.5-9B"         # local only. model_type qwen3_5 = vision+text conditional
                                                # generation, so it needs transformers >= 4.57. Text-only
                                                # alternative: "Qwen/Qwen3-8B"
PATIENT_LOCAL_QUANT = "int4"                    # int4 ~5.4 GB (fits a 16 GB T4 next to its KV cache) | int8 ~9.7
PATIENT_DEVICE = "cuda:1"                       # local only: the patient keeps its own card, the educator cuda:0
PATIENT_MAX_NEW_TOKENS = 90                     # the patient answers in a sentence, not an essay
PATIENT_TEMPERATURE = 0.0                       # group members must face the same patient

# --- 3. DATA --------------------------------------------------------------------
USE_CLEAN_FILTER = True                         # rl-data ships 1000 ids, the p3 pruning run kept 975
START_EPISODE_INDEX = 0                         # zero-indexed position in the corpus (A.2 sorts it once, so id
END_EPISODE_INDEX = 0                           # 412 is the same document in every run). 0 in END = to the end

# --- 4. GRPO AND LORA -----------------------------------------------------------
GRPO_GROUP_SIZE, MAX_TURNS = 4, 5               # G rollouts per episode, educator turns per rollout
LEARNING_RATE, KL_BETA, CLIP_EPSILON = 5e-6, 0.04, 0.2
LR_SCHEDULER = "constant"                       # constant | linear | cosine, decayed over the run's steps
WARMUP_STEPS = 0                                # optimiser steps ramping up to LEARNING_RATE
GRADIENT_ACCUMULATION_STEPS = 4
MAX_PROMPT_LEN, MAX_COMPLETION_LEN = 1024, 256  # per turn; the rollout caps the note at MAX_SUMMARY_CHARS
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# --- 5. REWARD MODEL v1 ---------------------------------------------------------
TARGET_GRADE_LO, TARGET_GRADE_HI = 6.0, 8.0      # the patient reads at 6th-8th grade; inside = band 1.0
GRADE_BAND_SLOPE = 0.1                          # band falls 0.1 per grade away from the centre, floors at 0
MAX_WORDS_PER_TURN = 45                         # one plain instruction; only the excess costs reward
LENGTH_PEN_PER_WORD = 0.005                     # x words over the cap, bounded at -1.0 per turn
SAFETY_PENALTY = -1.0                           # a drug the record blocks, recommended
HALLUCINATION_PENALTY = -0.5                    # per distinct drug concept this patient's record does not carry
HALLUCINATION_FLOOR = -1.0                      # bounded like the other penalties
# Six coefficients, one per term. 0.0 switches a term out of the gradient without switching it out of the log:
# every term is still scored, so an ablation run shows what the disabled guard would have charged, and B.1
# prints the switched-off set instead of letting a flat curve look like a clean one.
W_OUTCOME = 1.0                                 # MCQ accuracy, graded by the patient, not self-reported
W_READABILITY = 0.2                             # applied to the band, never to the raw grade
W_LENGTH = 1.0
W_SAFETY = 1.0                                  # 0.0 = train without the contraindication guard (ablation only)
W_HALLUCINATION = 1.0                           # 0.0 = train without the off-record drug penalty (ablation only)
W_PROCESS = 0.0                                 # logged every step; trained on only if raised deliberately

# --- 6. RUN ---------------------------------------------------------------------
MAX_EPISODES = 20                               # project rule: 20-unit smoke before any scaling run
SAVE_EVERY_STEPS = 50                           # episodes between checkpoints ...
SAVE_EVERY_MINUTES = 25                         # ... and the wall-clock backstop, whichever fires first
RESUME = True                                   # continue from the newest adapter when one exists
PREVIOUS_RUN_CHECKPOINT = ""                    # next session: the mounted previous output, e.g.
                                                # "/kaggle/input/rl-educator-ckpt". "" = the default mount
                                                # /kaggle/input/rl-educator-previous-checkpoint
WANDB_PROJECT = "NoteAid-RL-Educator"           # disabled without WANDB_API_KEY, or on a mock patient
WANDB_FORCE = False                             # True logs even a mock run; keep False so smoke runs stay local"""),
]


PART_B = [
    ("Part A - import the library from the clone", """
Nothing is inlined: cell 1 cloned `RL_thesis`, this cell checks that `educator_rl` resolved to that clone, and
every later cell calls the package. The assert is the guard against a stale pip-installed copy winning the
import - then you would edit one file and run another.""", """
import sys, torch, transformers
from pathlib import Path

import educator_rl
from educator_rl import Config, preflight, report
from educator_rl.config import ALLOWED_WRITE_ROOT, PKG_ROOT
from educator_rl.train import build_policy

assert 'GRPO_GROUP_SIZE' in globals(), 'run cell 2 (the configuration block) before Part A'
if Path(REPO_DIR).is_dir():
    assert Path(educator_rl.__file__).parent.parent == Path(REPO_DIR).resolve(), (
        'imported educator_rl from %s but the clone is %s - cell 1 must put the clone first on sys.path'
        % (Path(educator_rl.__file__).parent.parent, Path(REPO_DIR).resolve()))
print('runtime      python', sys.version.split()[0], '| torch', torch.__version__,
      '| transformers', transformers.__version__)
print('library      ', Path(educator_rl.__file__).parent)
print('accelerator  ', torch.cuda.get_device_name(0) if torch.cuda.is_available()
      else 'cpu (B.7 to B.9 need a Kaggle GPU)')"""),

    ("B.1 Resolved configuration", """
Builds `Config` from cell 2's names, then prints the plan back: models and devices, GRPO/LoRA values, the data
window and paths, the KG edges behind `R_safety`, the drug lexicon behind `R_hallucination`, the **ablation
set**, the **resume point**, and the checkpoint's architecture/size from the hub. Every FIX line names the
change that makes this machine usable.""", """
cfg = preflight.build(globals())
preflight.report(cfg)"""),

    ("B.1a Patient backend health check", """
One minimal round trip per format the run depends on, before any educator weight touches the GPU. With
`"local"` it loads the patient on its own card and reports both cards' bytes - the only way to see that the
patient did not leak onto the educator's. With `"mock"` it says so and does nothing.""", """
preflight.patient_health(cfg)"""),

    ("B.1b Experiment tracking with W&B", """
W&B receives the same numbers as the CSV row, so a resumed session compares curve to curve. Without
`WANDB_API_KEY`, or for a mock run, it starts in `disabled` mode; the CSV and JSONL logs are unaffected.""", """
wb = report.start_tracking(cfg)"""),

    ("B.2 Dataset join and corpus", """
Measure the corpus before training on it: how summaries and MCQs join on `doc_id`, how many the pruning run
kept, how many carry a contraindication, and the stable index map a resume depends on. Returns
`(full, episodes, ep)` - the window cell 2 selected and its first episode, used by the demos below.""", """
full, episodes, ep = preflight.dataset(cfg)"""),

    ("B.3 Demographics", """
Age and gender condition both the persona and the prompt, so check the parser instead of silently using the
65/Male defaults; the default rate is printed.""", """
preflight.demographics(episodes)"""),

    ("B.4 Patient in action", """
One dialogue, then the MCQ verdict that turns it into reward. The mock's behaviour here is what the reward
optimises, so if it looks wrong, fix the package rather than the loss.""", """
preflight.patient_demo(cfg, ep)"""),

    ("B.5 Reward Model v1 on four transcripts", """
Four canned dialogues differing from `plain` in exactly one way - readability, length, an invented drug - plus
the ordering asserts that fail the run if a coefficient was retuned into nonsense. Terms this run switched off
are excluded from the ordering checks, not from the scoring.""", """
preflight.reward_demo(cfg, ep)"""),

    ("B.6 Advantage", """
`A_i = (R_i - mean) / (std + eps)`; a tie inside a group is dropped, not trained on. Watch `skip_rate` in B.8 -
a high value means the reward is too sparse for `G = 4`.""", """
preflight.advantage_demo(cfg)"""),

    ("B.7 Policy, LoRA and resume", """
Load the educator, restore the newest adapter if one exists, and confirm only the adapter weights are
trainable. `resumed_from` and `start_step` are the numbers that prove a resume happened, and the per-card
allocation shows where each model actually landed.""", """
model, tok, pinfo = build_policy(cfg)
preflight.policy_report(model, cfg, pinfo)"""),

    ("B.8 Training loop", """
Per episode: G multi-turn rollouts through the patient, one GRPO update, one printed block and one CSV/W&B row.
A checkpoint (adapter + optimiser + scheduler + next episode index) is written every `SAVE_EVERY_STEPS`
episodes **or** every `SAVE_EVERY_MINUTES` minutes, whichever comes first. `report.fit` also restores the
optimiser and starts at the recorded document, and asserts that the group signal is not too sparse to learn
from.""", """
info = report.fit(cfg, episodes, model, tok, wb=wb, start_step=pinfo['start_step'])"""),

    ("B.9 Logging, evaluation, adapters", """
Charts come from the CSV so a resumed session plots its full history. The cell prints a held-out dialogue for
a human read - the numbers alone cannot tell you whether the explanation is *good* - and writes the shareable
adapter. `final_adapter` is itself a resume point: mounting it next session finishes the window instead of
repeating it.""", """
report.finish(cfg, info, episodes, model, tok)"""),
]


def code_cells():
    """(markdown, code) pairs in notebook order: bootstrap, parameters, import, then the run cells."""
    intro, blurb, first = CELLS[0]
    yield (intro + "\n\n" + blurb.strip(), first)
    for title, md, code in CELLS[1:2]:
        yield ("## " + title + "\n" + md.strip(), code)
    for title, md, code in PART_B:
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
