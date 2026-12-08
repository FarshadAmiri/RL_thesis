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
Every knob in the V2 spec is a field here, env-overridable, so the same notebook drives a 20-episode smoke and
the full run without editing code. Cell 2 above writes the plain constants into the environment, which is what
this dataclass reads, so there is exactly one place to change a value.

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

`MAX_SUMMARY_CHARS` caps the note so prompt + completion stay inside the context of a 4B model on a 16 GB T4."""),
    ("monitor.py", "A.7 Step logging", """
One CSV row per episode for the curves, one append-only JSONL record per rollout for the transcripts. The V2
snippet read and rewrote a single growing `verbose_dialogues.json` on every step: a session that dies
mid-write loses the whole history, and the cost grows with the run."""),
    ("train.py", "A.8 Policy, LoRA, resume and the update step", """
`build_policy` loads the educator in bf16 on CUDA and wraps it in LoRA (`r=16, alpha=32, dropout=0.05`, the
seven attention/MLP projections the spec lists). **Resumability**: `get_latest_checkpoint` prefers a mounted
previous adapter (`PREV_CKPT_DIR`) and otherwise the newest `checkpoints/checkpoint_step_*`, loads it with
`is_trainable=True`, and reports the step it continues from - so a capped Kaggle session extends the run
instead of restarting it.

The reference log-probs come from the same weights with the adapters disabled, which is what makes LoRA GRPO
affordable: no second 4B model in VRAM. Gradient accumulation 4, clip 0.2, KL weight 0.04, AdamW, grad-norm 1.0."""),
]

CELLS = [
    ("# NoteAid Educator Agent - multi-turn GRPO training (Kaggle T4 / P100 / L4)", """
Self-contained: every function is defined in this notebook, so uploading the single `.ipynb` to Kaggle is
enough. Trains an **Educator** (default `google/gemma-2-4b-it`, swappable to `meta-llama/Llama-3.2-3B-Instruct`
or `qwen/Qwen2.5-3B-Instruct`) to explain cardiology discharge summaries to a simulated **Patient**, with GRPO +
LoRA, against the `farshadamiri/rl-data` MCQ dataset.

Deliberate deviations from the V2 spec, each with a reason:

| spec | here | why |
|---|---|---|
| patient at `temperature=0.7` | `PATIENT_TEMPERATURE=0.0` + transcript cache | group members must face the same patient, or `A_i` measures patient luck |
| `evaluate_comprehension` with `response_format=json_object` and an *array* reply asked for | `{"answers": ["A", ...]}` | that combination is rejected by the API; the run would have failed at the first MCQ |
| `parse_demographics` reads `group(1) or group(2)` | group 1, or group 3 for `Age: n` | group 2 is the literal word "year", and `int("year")` raises |
| verbose transcripts rewritten into one growing `.json` each step | append-only `.jsonl` | a mid-write session death would otherwise erase the whole transcript history |
| no GRPO detail beyond "apply the loss" | per-token ratio + per-token clip + k3 KL, unit-tested | sequence-level ratios are not GRPO |
| GPT-4o-mini both plays the patient and grades comprehension | the grader is the gold `correct_index`, not the model's self-report | a judge that is also the conversant is lenient |

The spec's numbers that are kept as written: `G = 4`, 5 turns, lr 5e-6, KL beta 0.04, clip 0.2, LoRA r=16 /
alpha=32 / dropout 0.05, FKGL band 6-8 weighted 0.2, length penalty above 200 words, safety -1.0, checkpoint
every 50 steps.

**Before the first GPU minute** run `python smoke.py` next to this notebook: reward math, advantage math, one
real gradient step, the dataset join, the resume picker, the write guard, and this notebook executed
top-to-bottom against a stubbed policy.""", """
!pip install -q -U torch transformers peft datasets accelerate sentencepiece textstat openai tiktoken pandas matplotlib seaborn
# trl is intentionally NOT required: GRPOTrainer cannot run the patient environment between the G rollouts of
# a group, so the objective is implemented in section A.5 and tested offline.
import os, sys, json, random
from pathlib import Path
import numpy as np, torch

# Optional: link the RL_thesis repo if it holds extra prompts or loaders. Left empty = skipped, because this
# notebook does not need it to run. Set RL_THESIS_REPO to a clone URL to enable.
REPO_URL = os.environ.get("RL_THESIS_REPO", "")
REPO_DIR = "./RL_thesis"
if REPO_URL:
    !git clone $REPO_URL $REPO_DIR 2>/dev/null || (cd $REPO_DIR && git pull)
    sys.path.append(REPO_DIR)
    print("RL_thesis linked:", REPO_DIR)
else:
    print("RL_thesis not linked (RL_THESIS_REPO unset) - the notebook is self-contained.")
print('python', sys.version.split()[0], '| torch', torch.__version__,
      '| cuda', os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'))"""),

    ("Cell 2 - Global configuration block (second code cell)", """
One place controls the educator model, the patient API, the dataset location and every GRPO/LoRA
hyper-parameter. The values are written into the environment because the `Config` dataclass in A.1 reads its
defaults from there - change them here and only here.

The API key comes from **Add-ons -> Secrets**; it is put into the environment and never printed.""", """
# --- 1. EDUCATOR MODEL ----------------------------------------------------------
EDUCATOR_MODEL_ID = "google/gemma-2-4b-it"      # gated: needs an HF_TOKEN secret
# EDUCATOR_MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"   # gated, smaller
# EDUCATOR_MODEL_ID = "qwen/Qwen2.5-3B-Instruct"           # ungated

# --- 2. PATIENT SIMULATOR API ---------------------------------------------------
PATIENT_API_PROVIDER = "openai"
PATIENT_API_MODEL = "gpt-4o-mini"               # swappable: claude-3-haiku, gpt-4o-mini, ...
PATIENT_BACKEND = "mock"                        # mock = offline + deterministic, openai = live
PATIENT_TEMPERATURE = 0.0                       # 0.7 in the spec; see the deviation table

# --- 3. DATA --------------------------------------------------------------------
RL_DATA_DIR = "/kaggle/input/rl-data" if Path("/kaggle/input/rl-data").is_dir() else str(Path.cwd() / "RL_data")
USE_CLEAN_FILTER = True                         # the dataset ships 1000 ids; p3 pruned 25 of them
PREV_CKPT_DIR = "/kaggle/input/rl-educator-previous-checkpoint"   # mount a previous adapter here to resume

# --- 4. GRPO & LORA -------------------------------------------------------------
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GRPO_GROUP_SIZE = 4                             # G trajectories per episode
MAX_TURNS = 5
LEARNING_RATE = 5e-6
KL_BETA = 0.04
CLIP_EPSILON = 0.2
GRADIENT_ACCUMULATION_STEPS = 4
MAX_PROMPT_LEN, MAX_COMPLETION_LEN = 1024, 256
SAVE_EVERY_STEPS = 50
MAX_EPISODES = 20                               # smoke first, then raise
RESUME = True                                   # continue from the newest checkpoint when one exists

for _k, _v in {"EDUCATOR_MODEL": EDUCATOR_MODEL_ID, "PATIENT_MODEL": PATIENT_API_MODEL,
               "PATIENT_BACKEND": PATIENT_BACKEND, "PATIENT_TEMPERATURE": PATIENT_TEMPERATURE,
               "RL_DATA_DIR": RL_DATA_DIR, "USE_CLEAN_FILTER": int(USE_CLEAN_FILTER),
               "PREV_CKPT_DIR": PREV_CKPT_DIR,
               "LORA_R": LORA_R, "LORA_ALPHA": LORA_ALPHA, "LORA_DROPOUT": LORA_DROPOUT,
               "LORA_TARGETS": ",".join(LORA_TARGET_MODULES),
               "GRPO_GROUP_SIZE": GRPO_GROUP_SIZE, "MAX_DIALOGUE_TURNS": MAX_TURNS,
               "GRPO_LR": LEARNING_RATE, "GRPO_BETA": KL_BETA, "GRPO_CLIP": CLIP_EPSILON,
               "GRAD_ACCUM": GRADIENT_ACCUMULATION_STEPS,
               "MAX_PROMPT_LEN": MAX_PROMPT_LEN, "MAX_COMPLETION_LEN": MAX_COMPLETION_LEN,
               "MAX_EPISODES": MAX_EPISODES, "SAVE_EVERY_STEPS": SAVE_EVERY_STEPS,
               "RESUME": int(RESUME)}.items():
    os.environ[_k] = str(_v)

# --- 5. SECRETS (never printed) -------------------------------------------------
try:
    from kaggle_secrets import UserSecretsClient
    for _s in ("OPENAI_API_KEY", "HF_TOKEN"):
        try:
            os.environ[_s] = UserSecretsClient().get_secret(_s)
        except Exception:
            pass
except ImportError:
    pass
print("OPENAI_API_KEY set:", bool(os.environ.get("OPENAI_API_KEY")),
      "| HF_TOKEN set:", bool(os.environ.get("HF_TOKEN")))
print("educator:", EDUCATOR_MODEL_ID, "| patient:", PATIENT_API_MODEL, "via", PATIENT_API_PROVIDER,
      "| data:", RL_DATA_DIR)"""),

    ("B.1 Resolved configuration", """
Build `Config` from the block above and assert that what it resolved equals what cell 2 declared - if a knob
stops flowing through the environment, this cell fails loudly instead of quietly training on the default. Then
print what the run will actually do, including the folder it is allowed to write to.""", """
cfg = Config()
torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); random.seed(cfg.seed)
assert (cfg.educator_model_id, cfg.patient_model, cfg.patient_backend) == \\
    (EDUCATOR_MODEL_ID, PATIENT_API_MODEL, PATIENT_BACKEND), 'cell 2 did not reach Config'
assert (cfg.num_generations, cfg.max_turns, cfg.learning_rate, cfg.beta_kl, cfg.clip_epsilon) == \\
    (GRPO_GROUP_SIZE, MAX_TURNS, float(LEARNING_RATE), float(KL_BETA), float(CLIP_EPSILON)), 'cell 2 did not reach Config'
assert (cfg.lora_r, cfg.lora_alpha, tuple(cfg.lora_target_modules)) == \\
    (LORA_R, LORA_ALPHA, tuple(LORA_TARGET_MODULES)), 'cell 2 did not reach Config'
print('educator      ', cfg.educator_model_id)
print('patient       ', cfg.patient_backend, cfg.patient_model, 'temp', cfg.patient_temperature)
print('device        ', 'cuda' if torch.cuda.is_available() else 'cpu',
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
print('G / turns / lr', cfg.num_generations, cfg.max_turns, cfg.learning_rate, '| beta', cfg.beta_kl,
      '| accum', cfg.gradient_accumulation_steps, '| ctx', cfg.max_prompt_len, '+', cfg.max_completion_len)
print('rl-data       ', cfg.summaries_dir.name, cfg.summaries_dir.is_dir(), '|',
      cfg.mcq_dir.name, cfg.mcq_dir.is_dir(), '| clean filter', cfg.use_clean_filter)
print('writes allowed', str(ALLOWED_WRITE_ROOT))
print('resume        ', cfg.resume, '| would continue from', get_latest_checkpoint(cfg))
if not torch.cuda.is_available():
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
assert episodes, 'no episodes - set RL_DATA_DIR in cell 2'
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
    yield ("## Part A - the library, inlined\n\n"
           "Each cell below is one module of `educator_rl/` copied verbatim, minus its relative imports, so "
           "this notebook is a single file. Edit `educator_rl/` and rebuild; do not hand-edit these cells.",
           "# cell 2 above wrote the knobs into os.environ; the dataclass below reads them as defaults.")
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
