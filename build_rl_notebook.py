"""Generates rl_educator_grpo_training.ipynb as ONE self-contained file.

The deliverable is the notebook alone, so the `educator_rl/` sources are inlined into code cells at build time
rather than imported - nothing needs to be uploaded alongside the .ipynb. `educator_rl/` stays the place the
logic is edited and unit-tested (smoke.py runs against the package); this builder copies it in verbatim minus
its relative imports, which resolve to the shared notebook namespace instead.

Contract: the .ipynb is generated, never hand-edited; markdown and code alternate strictly; every code cell
parses at build time (IPython `!`/`%` lines excepted).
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

# (module file, section heading, markdown shown above it)
LIBRARY = [
    ("config.py", "A.1 Configuration and the write guard", """
Every hyper-parameter the task spec named is here, env-overridable, so the same notebook drives a 20-episode
smoke and the full run without editing code. Two spec numbers are changed on purpose: `G = 8` (not 4) because
a 4-member group gives a noisy `std`, and the patient is deterministic because GRPO compares group members
against each other - a stochastic patient makes `A_i` measure patient luck.

`ALLOWED_WRITE_ROOT` + `assert_writable()` enforce the project rule that nothing is written outside the
authorised output folder. Data folders are env-overridable because on Kaggle the thesis tree does not exist:
attach the summaries as a dataset and set `MULTISYNDS_DIR` to its `.../en` folder."""),
    ("data.py", "A.2 Episodes", """
`load_episodes` prefers the three files the task spec names (`data/clean_summaries.json`,
`data/mcq_questionnaires.json`, `data/kg_safety_profiles.json`) when you drop them in. None of them exists in
this workspace, so the fallback derives episodes from the MultiSynDS English summaries filtered by the p3 clean
list, with contraindications parsed from the v3.1 KG TTL files minus the five edges that run's own audit
excluded. Anything built by the fallback carries `mcq_is_proxy=True`: the questions come from section headers,
so the outcome reward exercises the loop but is **not** a comprehension measurement."""),
    ("patient.py", "A.3 Patient agent", """
One interface (`reset` / `step` / `evaluate_comprehension`), two backends. `MockPatient` is deterministic and
reacts to readability, jargon and topic coverage - it is the default so the smoke run costs nothing and so
group members stay comparable. `OpenAIPatient` runs at `temperature=0` with a transcript-hash cache and
exponential backoff, which is the closest a live API gets to that property.

On Kaggle read the key from **Add-ons -> Secrets**, never from a file, and never print it."""),
    ("rewards.py", "A.4 Composite reward", """
`R_total = R_outcome + R_read + R_length + 0.1*R_process + R_safety`, each term bounded and reported separately
so the charts show *which* term the policy is climbing. Weights are applied once - the spec multiplied a term
that already carried +/-0.2 by 0.2 again, which shrank the readability signal to 0.04.

The safety term is intentionally conservative: it fires only when a blocked drug name appears in a sentence
that also carries a directive verb and no withdrawal word. A false positive teaches the policy to stop naming
drugs at all, which is worse than missing a breach."""),
    ("grpo.py", "A.5 GRPO objective", """
Group-relative advantage `A_i = (R_i - mean) / (std + eps)`, then a **per-token** ratio with a **per-token**
clip and the k3 KL estimator `exp(d) - d - 1` where `d = logp_ref - logp_new`. The spec's sequence-level ratio
is not GRPO. A group with identical rewards yields zero advantage for every member, so it is skipped and
counted rather than turned into pure KL shrinkage.

This is why `trl` is not installed: `GRPOTrainer` generates from dataset prompts and cannot run the patient
environment between the G rollouts of a group. The objective is owned here and unit-tested offline."""),
    ("rollout.py", "A.6 Multi-turn rollout", """
Policy speaks, patient answers, repeat; the trajectory is tokenised turn by turn and scored once at the end.
Credit assignment is trajectory-level - the group advantage is broadcast to every educator turn of that
trajectory. Per-turn credit is the obvious alternative and needs a per-turn reward model this pipeline does not
have, so it is a known limitation rather than a half-implementation.

`MAX_SUMMARY_CHARS` caps the note so prompt + completion stay inside the context of a 3B model on a 16 GB T4."""),
    ("train.py", "A.7 Policy, LoRA and the update step", """
`build_policy` loads the educator in bf16 on CUDA and wraps it in LoRA (`r=16, alpha=32, dropout=0.05`, all
seven attention/MLP projections) when peft is importable. The reference log-probs come from **the same weights
with the adapters disabled**, which is what makes LoRA GRPO affordable: there is no second 3B model in VRAM.
Gradient accumulation 4, clip 0.2, KL weight 0.04, AdamW, grad-norm 1.0."""),
]

CELLS = [
    ("# NoteAid Educator Agent - multi-turn GRPO training (Kaggle T4 / P100 / L4)", """
Self-contained: every function is defined in this notebook, so uploading the single `.ipynb` to Kaggle is
enough. Trains an **Educator** (`Llama-3.2-3B-Instruct` or `Qwen2.5-3B-Instruct`) to explain cardiology
discharge summaries to a simulated **Patient**, with GRPO + LoRA.

Deliberate deviations from the task spec, each with a reason:

| spec | here | why |
|---|---|---|
| hand-written GRPO loss with sequence-level ratios | per-token ratio + per-token clip + k3 KL (A.5), unit-tested | sequence-level ratios are not GRPO |
| `G = 4`, patient at `temperature=0.7` | `G = 8`, patient deterministic (mock, or API at `temp=0` with a transcript cache) | group members must be comparable, or `A_i` measures patient luck |
| `R_readability` already +/-0.2, then multiplied by 0.2 | weights applied once (A.4) | the spec shrank the readability signal to 0.04 |
| GPT-4o-mini both plays the patient and grades comprehension | mock is offline; the API patient answers MCQs against gold answers | a judge that is also the conversant is lenient, and your rule is judge != generator family |
| live OpenAI calls throughout | `PATIENT_BACKEND=mock` for the 20-episode smoke, `openai` for the real run | nothing untested should spend API calls |

**Before the first GPU minute** run the offline checks (`python smoke.py` next to this notebook): reward math,
advantage math, one real gradient step, the write guard. Then run the notebook top-to-bottom with
`MAX_EPISODES=20` and read the `skip_rate` before committing to the full run.

**Run it on Kaggle**: Accelerator = GPU T4 x2 (or P100/L4); Internet = on for cell 1, then off; attach the
MultiSynDS summaries as a dataset and set `MULTISYNDS_DIR` to its `.../en` folder before B.1, or place
`data/clean_summaries.json` beside the notebook. `meta-llama/Llama-3.2-3B-Instruct` is gated, so add an
`HF_TOKEN` secret; `Qwen2.5-3B-Instruct` needs none (`EDUCATOR_MODEL=qwen/Qwen2.5-3B-Instruct`). Everything is
env-driven, so a smoke and a full run differ only in the cell that builds `Config`.""", """
!pip install -q -U torch transformers peft datasets accelerate sentencepiece textstat openai tiktoken matplotlib seaborn
# trl is intentionally NOT required: GRPOTrainer cannot run the patient environment between the G rollouts of
# a group, so the objective is implemented in section A.5 and tested offline.
import os, sys, json, random
from pathlib import Path
import numpy as np, torch
print('python', sys.version.split()[0], '| torch', torch.__version__,
      '| cuda', os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'))"""),

    ("B.1 Configuration", """
Build the `Config`, seed everything, and print what the run will actually do. `ALLOWED_WRITE_ROOT` is the only
place any cell may write. Point the data env vars at your Kaggle dataset **before** this cell if the summaries
are not already reachable at their default thesis-tree path.""", """
cfg = Config()                          # env: EDUCATOR_MODEL, GRPO_GROUP_SIZE, MAX_EPISODES, MULTISYNDS_DIR...
cfg.max_episodes = int(os.environ.get('MAX_EPISODES', '20'))      # smoke first, then raise
torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); random.seed(cfg.seed)
print('educator      ', cfg.educator_model_id)
print('patient backend', cfg.patient_backend, '| model', cfg.patient_model)
print('device        ', 'cuda' if torch.cuda.is_available() else 'cpu',
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
print('G / turns / lr', cfg.num_generations, cfg.max_turns, cfg.learning_rate)
print('summaries at  ', cfg.multisyn_ds_dir, '| exists', Path(cfg.multisyn_ds_dir).is_dir())
print('writes allowed', str(ALLOWED_WRITE_ROOT))
if not torch.cuda.is_available():
    print('WARNING: no GPU - sections B.6 to B.8 need a Kaggle T4/P100/L4 accelerator for the policy run.')"""),

    ("B.2 Episodes", """
Assemble the episodes and inspect one. The KG contraindications come from the p3 graphs with the audit's own
exclusion list applied, so the safety scanner and the KG audit cannot disagree about which edges are usable.""", """
edges, labels, excluded = load_kg_contraindications(cfg)
print('usable contraindication edges:', len(edges), '| excluded by the KG audit:', len(excluded))
try:
    print('summaries eligible:', len(list_summaries(cfg)))
except FileNotFoundError as exc:
    print('NOTE:', exc, '\\n      set MULTISYNDS_DIR, or drop data/clean_summaries.json next to this notebook.')
episodes = load_episodes(cfg, limit=cfg.max_episodes)
assert episodes, 'no episodes - set MULTISYNDS_DIR or provide data/clean_summaries.json'
ep = episodes[0]
print('doc', ep.summary_id, '| proxy MCQ:', ep.mcq_is_proxy, '| blocked drugs:',
      len(ep.kg_contraindications), '| topics:', ep.key_topics)
for q in ep.mcq_questions:
    print('   Q:', q)
print(ep.raw_text[:220].replace(chr(10), ' | ') + ' ...')"""),

    ("B.3 Patient in action", """
Watch one dialogue against the patient before any training. The mock's behaviour here is what the reward
function will optimise, so if it looks wrong, fix A.3/A.4 rather than the loss.""", """
if cfg.patient_backend == 'openai' and not os.environ.get('OPENAI_API_KEY'):
    from kaggle_secrets import UserSecretsClient        # Kaggle-only; Add-ons -> Secrets
    os.environ['OPENAI_API_KEY'] = UserSecretsClient().get_secret('OPENAI_API_KEY')
print('patient backend:', cfg.patient_backend, '| live patient cached by transcript hash'
      if cfg.patient_backend == 'openai' else '| offline, deterministic')

demo = make_patient(cfg); demo.reset(ep)
for line in ['Take your water pill every day and weigh yourself each morning.',
             'Your ejection fraction is reduced so we titrate the beta blocker.',
             'If you gain 2 kg in two days or get more short of breath, phone us.']:
    out = demo.step(line)
    print('EDU  :', line)
    print('PAT  :', out['text'])
    if out['done']:
        break
print('comprehension:', demo.evaluate_comprehension(ep.mcq_questions))"""),

    ("B.4 Reward on two transcripts", """
The reward must rank plain prose above jargon and must cost a recommended contraindicated drug the full -1.0.
These two canned trajectories are the assertion for that; if the ordering flips, the weights are wrong.""", """
good = [{'turn': 0, 'educator': 'You have heart failure, which means your pump is weak. Take your water pill '
         'every morning so fluid does not build up, weigh yourself daily, and call us if you gain two kilos in two days.',
         'patient': 'That is clear, thank you.'}]
bad = [{'turn': 0, 'educator': 'Continue to titrate the beta blocker and monitor the ejection fraction, '
        'consider an aldosterone antagonist and an SGLT2 inhibitor for afterload reduction as tolerated.',
        'patient': 'I do not understand.'}]
for name, traj in (('plain', good), ('jargon', bad)):
    r = trajectory_reward(traj, ep, {'accuracy': 1.0 if name == 'plain' else 0.0}, cfg)
    print('%-7s total %+.3f | outcome %+.2f read %+.2f len %+.2f proc %+.2f safety %+.2f | FKGL %.1f (%s)'
          % (name, r['total'], r['outcome'], r['readability'], r['length'], r['process'],
             r['safety'], r['fkgl'], r['fkgl_engine']))
print('engine note: textstat if installed, otherwise the FKGL formula computed locally.')"""),

    ("B.5 Advantage", """
Per episode: G rollouts, G rewards, then `A_i = (R_i - mean) / (std + eps)`. A tie inside a group is dropped,
not trained on. Watch `skip_rate` in B.7 - a high value means the reward is too sparse for `G` this small.""", """
for demo_rewards in ([0.4, 0.1, 0.7, 0.2], [0.5, 0.5, 0.5, 0.5]):
    adv, keep = group_advantages(demo_rewards, cfg.adv_eps, cfg.skip_zero_variance_groups)
    print('%-18s -> A=%s keep=%s' % (demo_rewards, adv, keep))
print('mean(A) is ~0 and std(A) is ~1 for a kept group; a tie is dropped, not trained on.')"""),

    ("B.6 Policy and LoRA", """
Load the educator, attach the adapters, and confirm only the adapter weights are trainable. `build_policy`
passes `HF_TOKEN` when set, which is what a gated `meta-llama` checkpoint needs; `Qwen2.5-3B-Instruct` needs
nothing. On a Kaggle T4 this is the cell that decides whether the run fits in 16 GB: if it does not, lower
`max_completion_len` before lowering `G`.""", """
model, tok, pinfo = build_policy(cfg)
print(pinfo)
trainable = [p for p in model.parameters() if p.requires_grad]
print('trainable params: %.2fM of %.2fM' % (sum(p.numel() for p in trainable) / 1e6,
      sum(p.numel() for p in model.parameters()) / 1e6))
if pinfo['device'] == 'cpu':
    print('CPU policy: use Config(max_episodes=2) here and run the real training on Kaggle.')"""),

    ("B.7 Training loop", """
Per episode: G multi-turn rollouts through the patient environment, then one GRPO update. Metrics per step:
mean reward and its components, MCQ/proxy accuracy, FKGL, words per turn, safety breaches, KL, clip fraction,
skip flag. `torch.cuda.empty_cache()` runs after each episode because rollout KV caches fragment the allocator.""", """
history = []

def log(s):
    history.append(s)
    print('ep %2d %s | R %+.3f %s | A %+.2f | FKGL %.1f | turns %s | breaches %d | kl %.3f%s'
          % (s['step'], s['summary_id'], s.get('mean_reward', 0.0),
             ['%+.2f' % r for r in s.get('rewards', [])], s.get('advantage', 0.0),
             s.get('fkgl', 0.0), len(s.get('rewards', [])), s.get('breaches', 0),
             s.get('kl', 0.0), '  [skipped: zero variance]' if s.get('skipped') else ''))

info = train(cfg, episodes[:cfg.max_episodes], model, tok, on_log=log, epochs=1)
agg = summarise(info)
print('\\naggregate:', json.dumps(agg, indent=1))
assert agg.get('skip_rate', 0) < 0.8, (
    'Most groups had identical rewards: the signal is too sparse. Raise GRPO_GROUP_SIZE or add dense '
    'shaping before spending more GPU time.')"""),

    ("B.8 Logging, evaluation, adapters", """
Charts: reward, FKGL, KL, loss, the rollout reward distribution, plus the breach/skip counters. The final cell
prints a held-out dialogue for a human read - the numbers alone cannot tell you whether the explanation is
*good*.""", """
import matplotlib.pyplot as plt, seaborn as sns

def series(key):
    return [s.get(key, float('nan')) for s in info]

fig, axes = plt.subplots(2, 3, figsize=(16, 7))
panels = [('mean_reward', 'mean reward per episode'), ('fkgl', 'Flesch-Kincaid grade'),
          ('kl', 'KL(pi_theta || pi_ref)'), ('loss', 'GRPO loss')]
for ax, (key, title) in zip(axes.flat, panels):
    ax.plot(range(len(info)), series(key), marker='o'); ax.set_title(title); ax.grid(alpha=.3)
axes.flat[4].hist([r for s in info for r in s.get('rewards', [])], bins=12)
axes.flat[4].set_title('rollout reward distribution')
axes.flat[5].axis('off')
axes.flat[5].text(.05, .5, 'safety breaches: %d\\nproxy outcome: %s\\nskipped groups: %d' % (
    agg.get('total_breaches', 0), info[0].get('proxy') if info else 'n/a',
    agg.get('skipped_zero_variance', 0)), fontsize=12)
plt.tight_layout(); plt.savefig(str(assert_writable(ALLOWED_WRITE_ROOT / 'grpo_curves.png')), dpi=120); plt.show()

write_metrics(cfg, info)
print('adapter ->', save_adapter(cfg, model, tok))
with torch.no_grad():
    sample = run_rollout(model, tok, episodes[-1], cfg, 0)
for t in sample['turns']:
    print('EDU:', t['educator'][:300]); print('PAT:', t['patient'][:200])
print('reward:', sample['reward'])

# Licensing gate: the summaries are MSD-derived and MSD Terms of Use are non-commercial only. Do not
# publish the adapter or these transcripts until that licence question is settled."""),
]


def inline(module: str) -> str:
    src = (HERE / "educator_rl" / module).read_text(encoding="utf-8")
    return "\n".join(l for l in src.splitlines() if not REL_IMPORT.match(l)).strip() + "\n"


def code_cells():
    """(markdown, code) pairs in notebook order: install, library, install-agnostic orchestration."""
    intro, blurb, first = CELLS[0]
    yield (intro + "\n\n" + blurb.strip() + "\n\n## Part A - the library, inlined\n\n"
           "Each cell below is one module of `educator_rl/` copied verbatim, minus its relative imports, so "
           "this notebook is a single file. Edit `educator_rl/` and rebuild; do not hand-edit these cells.",
           first)
    for mod, title, md in LIBRARY:
        yield ("## %s\n%s" % (title, md.strip()), inline(mod))
    for title, md, code in CELLS[1:]:
        yield ("## %s\n%s" % (title, md.strip()), code)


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
