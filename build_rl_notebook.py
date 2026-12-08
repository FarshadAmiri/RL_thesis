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
One interface (`reset` / `step` / `evaluate_comprehension`), two backends, one persona: an N-year-old patient
of the summary's gender and literacy, with information asymmetry - never introduces a clinical fact, reacts
only to what the educator actually said.

`MockPatient` is deterministic and answers the MCQs by which option's content words the educator actually
explained, graded against gold. Its jargon gate unions the clinical vocabulary with the document's own
`jargon_map` (overlapping spans charged once), because a map lists only the terms that note happens to use.
`OpenAIPatient` sits the same test through the API, asks for
`{"answers": [...]}` under `response_format=json_object`, and caches by transcript hash with exponential
backoff. The V2 prompt mixed a JSON-array instruction with `json_object` mode, which the API rejects."""),
    ("rewards.py", "A.4 Composite reward", """
`R_total = R_outcome + 0.2 * readability_band - length_excess + R_safety`, per the V2 shape: `R_outcome` is MCQ
accuracy 0..1, the band is 1.0 inside FKGL 6-8 and decays 0.1 per grade from the centre, length is charged only
above 200 words per turn at 0.005/word, and a safety breach costs -1.0. Every component is returned separately
so the charts show which term is climbing.

The band floors at 0, so unreadable prose is under-rewarded rather than punished - the punishment arrives
through the environment, because the patient stops advancing and the outcome term falls."""),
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

`build_policy` loads the educator in bf16 on CUDA (or int4 when `LOAD_4BIT` is set, with
`prepare_model_for_kbit_training`) and wraps it in LoRA (`r=16, alpha=32, dropout=0.05`, the seven
attention/MLP projections the spec lists). **Resumability**: `get_latest_checkpoint` prefers a mounted previous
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
transformers >= 5.5, the `HF_TOKEN` secret and either a 24 GB L4 or `LOAD_4BIT = True`; swaps to
`google/medgemma-4b-it` or ungated `qwen/Qwen2.5-3B-Instruct` in cell 2) to explain cardiology discharge
summaries to a simulated **Patient**, with GRPO + LoRA, against the `farshadamiri/rl-data` MCQ dataset.

**Secrets, before anything else.** A Kaggle Secret is *not* an environment variable: `os.environ.get("MY_KEY")`
returns empty for a key you added in the UI, which is the usual reason a notebook says "secret not found". The
only supported read path is `kaggle_secrets.UserSecretsClient().get_secret(name)`. Cell 1 therefore loads every
secret in `SECRET_NAMES` into `os.environ` once, up front, so that later code - and libraries like
`transformers` (which reads `HF_TOKEN`) and the OpenAI SDK - see them normally. Add a new secret by adding its
name to that list; nothing else needs to change. Only presence is ever printed, never a value, and the clone URL
is redacted so a future `https://user:token@` private URL cannot leak into the saved notebook output.

The clone is convenience, not a dependency: the repo carries `educator_rl/` and `RL_data/`, but this notebook
defines its own copy of every module in Part A and only reads the data folder from the clone. Set
`RL_THESIS_LINK=0` in the environment to skip it (that is how the offline smoke pass avoids the network).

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

The spec's numbers that are kept as written: `G = 4`, 5 turns, lr 5e-6, KL beta 0.04, clip 0.2, LoRA r=16 /
alpha=32 / dropout 0.05, FKGL band 6-8 weighted 0.2, length penalty above 200 words, safety -1.0, checkpoint
every 50 steps.

**Before the first GPU minute** run `python smoke.py` next to this notebook: reward math, advantage math, one
real gradient step, the dataset join, the resume picker, the secret loader, the write guard, and this notebook
executed top-to-bottom against a stubbed policy.""", """
# transformers>=5.5 is a hard floor for the default educator: google/medgemma-2-E4B-it declares
# model_type "gemma4", and no transformers before 5.5 ships a Gemma4Config. Upgrading is not enough on its own -
# if transformers was already imported in this kernel, use Restart -> Run All, or the old module stays in memory.
!pip install -q -U "transformers>=5.5" torch peft bitsandbytes datasets accelerate sentencepiece textstat openai tiktoken pandas matplotlib seaborn
# trl is intentionally NOT required: GRPOTrainer cannot run the patient environment between the G rollouts of
# a group, so the objective is implemented in section A.5 and tested offline.
import os, sys, json, random, re, subprocess
from pathlib import Path
import numpy as np, torch

# --- Kaggle Secrets -> os.environ, in one place, before any cell needs them -----------------
# Only credentials live here. Everything else is a plain constant in cell 2.
SECRET_NAMES = ["RL_THESIS_REPO", "HF_TOKEN", "OPENAI_API_KEY"]
# Default is the public thesis repo, so a broken secret cannot stop the run; a secret of the same name wins.
DEFAULT_REPO_URL = "https://github.com/FarshadAmiri/RL_thesis"


def redact(url):
    # Strip credentials from a URL before it is printed (a private clone URL can carry a token).
    return re.sub(r"//[^/@]*@", "//***@", url or "")


def load_secrets(names=SECRET_NAMES):
    # Pull Kaggle Secrets into os.environ and report presence only - never a value. Returns
    # {name: 'secret' | 'env' | 'missing'}. Off Kaggle there is no kaggle_secrets module, so a plain exported
    # environment variable is the supported local path.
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
        status[name] = "secret" if value else ("env" if os.environ.get(name) else "missing")
    return status


try:
    from kaggle_secrets import UserSecretsClient
except ImportError:
    print("kaggle_secrets not importable - not on Kaggle; using the exported environment only.")

print("secret sources:", load_secrets())
print("never print a secret; if a name above reads 'missing', add it under Input & output -> Add-ons -> Secrets.")

# --- optional link to the RL_thesis repo (data + prior art live there; this notebook does not need them) -----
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
print('python', sys.version.split()[0], '| torch', torch.__version__,
      '| cuda', os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'))"""),

    ("Cell 2 - Global configuration block (second code cell)", """
The only cell you edit for a normal run, and it is plain Python values - no environment variables. B.1 passes
them to `Config(...)` by name, so a typo or a deleted knob fails at construction instead of silently training on
a default. Credentials are the one thing that stays in the environment, because `transformers` and the OpenAI
SDK read them from there; cell 1 loaded them, and this cell only re-checks the two missing-secret cases that
actually break a run.""", """
# --- 1. EDUCATOR ----------------------------------------------------------------
EDUCATOR_MODEL_ID = "google/medgemma-2-E4B-it"     # gated; model_type gemma4; 8.0B params = ~16 GB of bf16
LOAD_4BIT = False                               # True -> int4 base weights, which fits a 16 GB T4
# EDUCATOR_MODEL_ID = "google/medgemma-4b-it"   # same family on the older code path: gemma3, 4.3B, ~8.6 GB
# EDUCATOR_MODEL_ID = "qwen/Qwen2.5-3B-Instruct"   # ungated: no licence step, loads on transformers 4.x

# --- 2. PATIENT SIMULATOR -------------------------------------------------------
PATIENT_MODEL = "gpt-4o-mini"                   # swappable: any chat model that follows a persona prompt
PATIENT_BACKEND = "mock"                        # mock = offline and deterministic, openai = live API
PATIENT_TEMPERATURE = 0.0                       # 0.7 in the spec; see the deviation table above

# --- 3. DATA --------------------------------------------------------------------
USE_CLEAN_FILTER = True                         # rl-data ships 1000 ids, the p3 pruning run kept 975

# --- 4. GRPO AND LORA (the V2 spec values) --------------------------------------
GRPO_GROUP_SIZE, MAX_TURNS = 4, 5               # G rollouts per episode, educator turns per rollout
LEARNING_RATE, KL_BETA, CLIP_EPSILON = 5e-6, 0.04, 0.2
GRADIENT_ACCUMULATION_STEPS = 4
MAX_PROMPT_LEN, MAX_COMPLETION_LEN = 1024, 256  # per turn; A.6 caps the note at MAX_SUMMARY_CHARS
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# --- 5. RUN ---------------------------------------------------------------------
MAX_EPISODES = 20                               # project rule: 20-unit smoke before any scaling run
SAVE_EVERY_STEPS = 50                           # episodes between adapter checkpoints
RESUME = True                                   # continue from the newest adapter when one exists

# --- 6. SECRET PRECHECK (names and presence only, never a value) -----------------
if "load_secrets" in globals():
    SECRET_STATUS = load_secrets()
else:
    SECRET_STATUS = {n: ("env" if os.environ.get(n) else "missing")
                     for n in ["RL_THESIS_REPO", "HF_TOKEN", "OPENAI_API_KEY"]}
    print("FIX: cell 1 was not run, so Kaggle Secrets cannot be read - they are not plain env vars.")
print("secret sources:", SECRET_STATUS)
if PATIENT_BACKEND == "openai" and not os.environ.get("OPENAI_API_KEY"):
    print("FIX: PATIENT_BACKEND='openai' with no OPENAI_API_KEY secret -> use 'mock', or add the secret and "
          "re-run cell 1.")
if EDUCATOR_MODEL_ID.startswith(("google/", "meta-llama/")) and not os.environ.get("HF_TOKEN"):
    print("FIX: %s is gated and there is no HF_TOKEN secret -> add it under Add-ons -> Secrets, accept the "
          "licence on huggingface.co with the same account, then re-run cell 1." % EDUCATOR_MODEL_ID)
print("educator:", EDUCATOR_MODEL_ID, "| int4:", LOAD_4BIT, "| patient:", PATIENT_BACKEND, PATIENT_MODEL,
      "| G:", GRPO_GROUP_SIZE)"""),

    ("B.1 Resolved configuration", """
Wire cell 2 into `Config` **by name** - no environment indirection, so a renamed or deleted knob raises here
instead of quietly training on a default. Then ask the hub what the educator actually needs, before any weight is
downloaded: its architecture, whether this `transformers` can build it, and whether its bf16 size fits the
accelerator. MedGemma-2-E4B is 8.0 B parameters, about 16 GB in bf16, which is over the ~15 GB usable on a T4.""", """
cfg = Config(
    educator_model_id=EDUCATOR_MODEL_ID, load_4bit=LOAD_4BIT,
    patient_model=PATIENT_MODEL, patient_backend=PATIENT_BACKEND, patient_temperature=PATIENT_TEMPERATURE,
    use_clean_filter=USE_CLEAN_FILTER,
    num_generations=GRPO_GROUP_SIZE, max_turns=MAX_TURNS, learning_rate=LEARNING_RATE, beta_kl=KL_BETA,
    clip_epsilon=CLIP_EPSILON, gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    max_prompt_len=MAX_PROMPT_LEN, max_completion_len=MAX_COMPLETION_LEN,
    lora_r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
    lora_target_modules=tuple(LORA_TARGET_MODULES),
    max_episodes=MAX_EPISODES, save_every_steps=SAVE_EVERY_STEPS, resume=RESUME)
torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); random.seed(cfg.seed)
on_gpu = torch.cuda.is_available()
total_gb = free_gb = 0.0
if on_gpu:
    free_gb, total_gb = (v / 1e9 for v in torch.cuda.mem_get_info())
print('educator      ', cfg.educator_model_id, '| int4', cfg.load_4bit)
print('patient       ', cfg.patient_backend, cfg.patient_model, 'temp', cfg.patient_temperature)
print('device        ', (torch.cuda.get_device_name(0) + ' | %.1f GB total, %.1f GB free' % (total_gb, free_gb))
      if on_gpu else 'cpu')
print('G / turns / lr', cfg.num_generations, cfg.max_turns, cfg.learning_rate, '| beta', cfg.beta_kl,
      '| accum', cfg.gradient_accumulation_steps, '| ctx', cfg.max_prompt_len, '+', cfg.max_completion_len)
print('rl-data       ', str(cfg.rl_data_dir), '| summaries', cfg.summaries_dir.is_dir(), '| mcqs',
      cfg.mcq_dir.is_dir(), '| clean filter', cfg.use_clean_filter)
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
        print('FIX: %.1f GB of bf16 weights will not fit %.1f GB of VRAM. Set LOAD_4BIT = True in cell 2 (the '
              'LoRA adapters still train in bf16) or use a smaller educator.'
              % (sup['weights_gb_bf16'], total_gb))
except Exception as exc:                        # noqa: BLE001 - no token or no network is a reporting gap, not a bug
    print('checkpoint    ', 'not queried (%s)' % type(exc).__name__)
if not on_gpu:
    print('WARNING: no GPU - B.7 to B.9 need a Kaggle T4/P100/L4 accelerator for the policy run.')"""),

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
episodes = load_episodes(cfg, limit=cfg.max_episodes)
assert episodes, 'no episodes - attach farshadamiri/rl-data, or let cell 1 clone the repo for RL_data'
full = load_episodes(cfg)
sus = sum(1 for e in full for q, o, g in zip(e.mcq_questions, e.mcq_options, e.gold_answers)
          if g is not None and o and g < len(o) and gold_is_parenteral(q, o[g]))
print('corpus used:', len(episodes), 'of', len(full), 'clean episodes |',
      sum(1 for e in full if e.kg_contraindications), 'with KG-derived contraindications |',
      sum(1 for e in full if e.mcq_is_proxy), 'proxy-only |', sus,
      'home-care questions graded on a parenteral drug')
del full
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

    ("B.5 Reward on two transcripts", """
The reward must rank plain prose above jargon, and must cost a recommended contraindicated drug the full -1.0.
These two canned trajectories are the assertion for that; if the ordering flips, the weights are wrong.""", """
good = [{'turn': 0, 'educator': 'You have heart failure, which means your pump is weak. Take your water pill '
         'every morning so fluid does not build up, weigh yourself daily, and call us if you gain two kilos in two days.',
         'patient': 'That is clear, thank you.'}]
bad = [{'turn': 0, 'educator': 'Continue to titrate the beta blocker and monitor the ejection fraction, '
        'consider an aldosterone antagonist and an SGLT2 inhibitor for afterload reduction as tolerated.',
        'patient': 'I do not understand.'}]
for name, traj in (('plain', good), ('jargon', bad)):
    r = trajectory_reward(traj, ep, {'accuracy': 1.0 if name == 'plain' else 0.0}, cfg)
    print('%-7s total %+.3f | outcome %+.2f read %+.2f len %+.2f safety %+.2f coverage %.2f | FKGL %.1f (%s)'
          % (name, r['total'], r['outcome'], r['readability'], r['length'], r['safety'],
             r['coverage'], r['fkgl'], r['fkgl_engine']))
print('engine note: textstat if installed, otherwise the FKGL formula computed locally.')"""),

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
if pinfo['device'] == 'cpu':
    print('CPU policy: use MAX_EPISODES=2 here and run the real training on Kaggle.')
if not pinfo['lora']:
    print('WARNING: full-weight training (no peft) - a 4B model will not fit in 16 GB.')"""),

    ("B.8 Training loop", """
Per episode: G multi-turn rollouts through the patient environment, then one GRPO update, one CSV row and one
JSONL transcript block. Checkpoints land in `<out>/checkpoints/checkpoint_step_<n>` every
`SAVE_EVERY_STEPS` episodes. `torch.cuda.empty_cache()` runs after each episode because rollout KV caches
fragment the allocator.""", """
history = []

def log(s):
    history.append(s)
    print('ep %3d %s | R %+.3f %s | A %+.2f | out %.2f | FKGL %.1f | turns %.1f | breaches %d | kl %.3f%s'
          % (s['step'], s['summary_id'], s.get('mean_reward', 0.0),
             ['%+.2f' % r for r in s.get('rewards', [])], s.get('advantage', 0.0),
             s.get('outcome', 0.0), s.get('fkgl', 0.0), s.get('turns', 0.0), s.get('breaches', 0),
             s.get('kl', 0.0), '  [skipped: zero variance]' if s.get('skipped') else ''))

info = train(cfg, episodes[:cfg.max_episodes], model, tok, on_log=log, epochs=1,
             start_step=pinfo['start_step'])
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

fig, axes = plt.subplots(2, 3, figsize=(16, 7))
panels = [('R_total', 'mean reward per episode'), ('R_outcome', 'MCQ outcome reward'),
          ('FKGL', 'Flesch-Kincaid grade'), ('kl', 'KL(pi_theta || pi_ref)'),
          ('loss', 'GRPO loss'), ('R_safety', 'safety term')]
for ax, (key, title) in zip(axes.flat, panels):
    ax.plot(range(len(rows)), series(rows, key), marker='o'); ax.set_title(title); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(str(assert_writable(ALLOWED_WRITE_ROOT / 'grpo_curves.png')), dpi=120); plt.show()

write_metrics(cfg, info)
print('adapter ->', save_adapter(cfg, model, tok, name='final_adapter'))
with torch.no_grad():
    sample = run_rollout(model, tok, episodes[-1], cfg, 0)
for t in sample['turns']:
    print('EDU:', t['educator'][:300]); print('PAT:', t['patient'][:200])
print('reward:', {k: sample['reward'][k] for k in ('total', 'outcome', 'readability', 'length', 'safety')})
print('To resume after this session ends: the periodic adapters are in output/checkpoints/checkpoint_step_<n>, '
      'the exported one in output/final_adapter. Upload either as a Kaggle dataset, mount it at PREV_CKPT_DIR, '
      'and rerun - get_latest_checkpoint finds it and build_policy continues from that step.')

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
