# NoteAid RL Educator — GRPO training for a discharge-summary teaching agent

A policy model (`google/medgemma-1.5-4b-it` by default) learns to explain a patient's own discharge summary in
plain language, using **multi-turn GRPO with LoRA** against a simulated patient. The learning signal is a graded
comprehension test the patient takes *after* the dialogue, plus four constraint terms — readability, length,
safety, hallucination.

```
RL/
├── rl_educator_grpo_training.ipynb   the Kaggle notebook (generated — do not hand-edit)
├── build_rl_notebook.py              the generator: holds cell sources only, no library code
├── smoke.py                          227 offline checks over the real corpus; run this before any scaling run
├── calibrate_reward.py               re-derives the corpus-wide hallucination calibration table below
├── educator_rl/                      config · data · patient · rewards · grpo · rollout · train · monitor
│                                     + boot (clone/secrets banner) · preflight (B.1-B.7 feedback) · report (B.1b, B.8-B.9)
├── RL_data/                          MCQ_jsons/ · MultisynDS_clean_en/ · KGs/ · pruning_results/
└── output/                           the only writable directory (logs/, checkpoints/, *_adapter/)
```

## Quickstart

```bash
python build_rl_notebook.py     # regenerate the notebook from the package
python smoke.py                 # full offline suite, CPU, no GPU/model download required
```

**The notebook is a thin driver, not a copy of the library.** Cell 1 clones (or `git pull`s)
`FarshadAmiri/RL_thesis` into `./RL_thesis` — this repository, whose root is this `RL/` folder — puts it first on
`sys.path` and imports `educator_rl` from it. Cell 2 is the parameter sheet: models, devices, LoRA, GRPO, the six
reward weights, the data window, save cadence, resume and W&B as plain values. Part A imports the library, and
B.1-B.9 are one- to three-line calls that print feedback (resolved plan, corpus join, dialogue demo, reward
orderings, advantage, policy/resume state, loop, charts). All logic lives in `educator_rl/` where you can edit,
lint and test it — `smoke.py` runs against the package and executes the generated notebook top-to-bottom against a
stubbed policy.

On Kaggle: the clone needs outbound git access (or set the `RL_THESIS_REPO` secret/`RL_THESIS_LINK=0` to import
from the cwd instead); upload `RL_data/` as a dataset (mounted at `/kaggle/input/rl-data`), add the secrets
(`HF_TOKEN` for the gated educator; `OPENAI_API_KEY`/`GROQ_API_KEY`/`OPENROUTER_API_KEY` only for the matching
`PATIENT_BACKEND = "api"` provider; `WANDB_API_KEY` optional), then **Run All**. The shipped defaults are
`LOAD_4BIT = True` and `PATIENT_BACKEND = "local"`: an int4 educator on `cuda:0` and a Qwen patient checkpoint on
`cuda:1`, which is why cell 1 tells you to attach **T4 x2** before running and B.1 (`preflight.report`) prints a
FIX line if it sees only one card. No provider key is needed for that pairing, and none for `mock` either — switch
`PATIENT_BACKEND = "mock"` for a single-card or keyless dry run. Without `WANDB_API_KEY` Weights & Biases starts in
`disabled` mode, so every metric still lands in the local CSV and JSONL.

Three patient backends, one interface (`educator_rl.patient.make_patient`):

| `PATIENT_BACKEND` | needs | runs on |
|---|---|---|
| `local` *(default)* | a second GPU | `cuda:1` — the educator stays untouched on `cuda:0`; chat template, stop tokens and the thinking switch are read from the checkpoint's own tokenizer config |
| `api` | one provider key | remote — any OpenAI-compatible endpoint, `response_format={"type":"json_object"}` with a JSON-retry fallback |
| `mock` | nothing | CPU — deterministic, what `smoke.py` runs the whole suite on |

One root per run. A notebook cell has no `__file__`, so `config.repo_checkout()` resolves the project root to the
`RL_thesis` clone under the kernel's cwd — `/kaggle/working/RL_thesis` — and everything hangs off that single
folder: `RL_data/` is read from it and `output/{logs,checkpoints,...}` is written into it. The name is matched
case-folded because Kaggle's repository-attach spells the folder `RL_Thesis` while `git clone` writes `RL_thesis`;
two spellings must not become two roots. With `RL_THESIS_LINK=0`, or when the clone never happens, the root is the
cwd, and `Config` creates the tree it needs at construction — the first write of a run (B.2's manifest) happens
long before any logging call.

Logging is append-only and survives a killed session: `output/logs/rl_metrics_log.csv` (one row per episode) and
`output/logs/episodes_history.jsonl` (one record per trajectory: the dialogue, the MCQ items with the patient's
answer beside the gold, and every reward term itemised). Checkpoints fire on **both** cadences — every
`save_every_steps` episodes and every `save_every_minutes` minutes — and each one carries the LoRA adapter plus
`optimizer_state.pt` and `training_state.json` (the next `sequential_id`), so mounting it and pointing cell 2's
`PREVIOUS_RUN_CHECKPOINT` at the mount resumes mid-window instead of restarting — the mounted adapter outranks
any checkpoint in this session's `output/`, and an empty value means the default mount
`/kaggle/input/rl-educator-previous-checkpoint`. B.1 prints the resume point it found (or says it starts fresh),
and B.7 prints `resumed_from`, `start_step` and whether the optimiser state came back.

---

# Training-run hardening v2 — OOM and speed (2026-12-11)

This section records one change package, what broke, what was changed and why. It is written to be read
without the chat history: every claim below comes from the measured Kaggle T4x2 runs of the previous version.

## What the previous version did

The educator was `google/medgemma-2-E4B-it` in int4 on `cuda:0` (the patient ran on `cuda:1`). Two measured
facts shaped the failure:

- **The update ran out of memory.** The card held 14.01 of 14.56 GiB, and the GRPO update's backward pass
  failed to allocate 882 MiB more. The cause was not the model weights but `grpo.token_logprobs`: it asked the
  model for logits over the *whole* input (`[T, vocab]`, about 1280 positions by 262k vocabulary entries) and
  then built an fp32 `log_softmax` of that block — once for the old policy, once for the new policy, once for
  the reference policy, for every record. The gradient only needs the completion tokens; the prompt rows were
  pure waste, and they were the allocation that failed.
- **Dialogue was very slow.** One 5-turn rollout took 352 s (about 2.4 tokens/s of decode). Part of that is the
  T4 itself, but two avoidable parts made it worse: generation ran while the policy was in training mode, and
  gradient checkpointing forces transformers to drop the KV cache, so every sampled token re-read the whole
  prompt; and each group member was generated in its own `generate` call.

`google/medgemma-2-E4B-it` is a dense model (the Gemma 4 E4B design: about 8B stored parameters including
per-layer embeddings), not an MoE. bitsandbytes quantises only `nn.Linear`, so those per-layer embeddings stay
bf16 and keep the card nearly full before the update even starts. That is why this model, although it "fits",
left no room for training.

## What changed, and why it does not cost quality

1. **Completion-only logits** — `educator_rl/grpo.py` (`_last_logits`, `token_logprobs`). The model is now
   asked for only the last `completion + 1` logit rows (via `logits_to_keep` / `num_logits_to_keep`, with a
   shape-checked fallback for transformers builds that do not accept the argument). The softmax still runs over
   the full vocabulary row, so the returned log-probabilities are numerically the same as before; only the
   prompt rows — which were never used — are no longer materialised. Memory per forward drops from
   `O(prompt + completion)` to `O(completion)`.

2. **Memory hygiene and one OOM retry** — `educator_rl/train.py`. `torch.cuda.empty_cache()` runs after
   generation and before the update. If the update still raises CUDA OOM: gradients are zeroed, every record's
   prompt is shortened to its last 512 tokens, the old log-probs are recomputed (so the importance ratio never
   compares two different contexts), and the update is retried once. **Completion tokens are never cut** —
   `_truncate_prompts` rewrites only the prompt part of the masks. If the retry also OOMs, that one group is
   skipped with the CUDA message stored in `stats["oom"]`; the run continues. A shorter prompt only alters what
   the policy condition on, and only in this fallback path; the normal path keeps the full context.

3. **One batched sample per turn for the whole group** — `educator_rl/rollout.py` (`_pad_batch`,
   `_sample_batch`, rewritten `run_group`). All group members advance turn-synchronously: one `generate` call
   serves every member that is still talking, members that finish drop out, and prompts are left-padded by hand
   (no tokenizer padding API needed). This changes how many sequences ride on one call, not how any token is
   sampled, so each trajectory keeps the same distribution. Turn-by-turn progress lines
   (`[rollout] doc … · turn x/y · n active`) and a per-group timing line make a slow or stuck rollout visible
   immediately instead of after ten silent minutes.

4. **Generation in eval mode with the KV cache on** — the policy is switched to `eval()` for sampling and back
   to `train()` for the update (gradient checkpointing otherwise disables the cache and makes decode many times
   slower). This was already in the previous revision; it is listed here because it is part of the same
   measured speed-up.

5. **Default educator: `google/medgemma-1.5-4b-it`** — `educator_rl/config.py` and cell 2 of the notebook.
   It is the Gemma 3 dense 4B checkpoint: int4 weights are about 2.5 GB and there is no bnb-resistant
   remainder of the E4B kind, so a whole T4 has room for the update. `MIN_TRANSFORMERS` gains
   `"gemma3": "4.50"`. Because MedGemma checkpoints ship a vision tower and are registered as image-text-to-text,
   `build_policy` now tries `AutoModelForCausalLM` and falls back to `AutoModelForImageTextToText`, feeding it
   text-only inputs. `google/medgemma-2-E4B-it` remains a commented alternative in cell 2.

Untouched on purpose, because each one directly shapes behaviour: the turn budget (5), the per-turn completion
budget (256 tokens), the patient's dialogue budget (90 tokens), the group size (4) and every reward weight.
The patient's MCQ answers already use their own, larger budget, so the comprehension score is unaffected.

## Verification

- `python build_rl_notebook.py` → notebook regenerated (28 cells, every code cell parses).
- `python smoke.py` → **227/227 green**, including two new checks: `token_logprobs` requests only the
  completion window, and `_truncate_prompts` preserves every completion token; plus the updated default-model
  check. The suite still executes the generated notebook top-to-bottom against a stubbed policy.

## Before the next Kaggle run

- Push these files to `FarshadAmiri/RL_thesis`: `educator_rl/{grpo,rollout,train,config}.py`,
  `build_rl_notebook.py`, `rl_educator_grpo_training.ipynb`, `smoke.py`, `README.md`.
- The base model changed, so a checkpoint produced with the E4B educator cannot be resumed onto the 4B one.
  Leave `PREVIOUS_RUN_CHECKPOINT` empty (or `RESUME = False`) for this run; an E4B adapter in `output/` should be
  moved aside.
- Expect in the logs: one `[rollout] doc … · turn x/y · n active` line per turn, per-member `done` lines with
  turns/words/reward, the `group done in Ns` line, and no `CUDA OOM recovery` line from the update. If the
  fallback ever fires, `stats["oom_retry"]` says so in the metrics.

---

# Reward Model v1

## Formulation

For one completed trajectory `T` (a sequence of educator turns, followed by the patient's MCQ answers):

```
R_total(T) = w_outcome       · R_outcome(T)
           + w_readability   · band(FKGL(T))
           + w_length        · R_length(T)
           + w_safety        · R_safety(T)
           + w_hallucination · R_hallucination(T)
           + w_process       · R_process(T)
```

All six coefficients are cell-2 constants (`W_OUTCOME` … `W_PROCESS`) passed to `Config` by name, and
`cfg.reward_weights()` is the single source of truth for them. `0.0` switches a term out of the gradient and
nothing else: it is still computed, still written to its CSV column and JSONL record, and the step block prints a
`switched off for this run (scored above, not applied)` line naming it with its raw value. That is what makes an
ablation readable — a flat safety curve because the guard is disabled is otherwise indistinguishable from a flat
one because the policy never trips it.

Every term is returned separately by `rewards.trajectory_reward`, written to its own CSV column and pushed to its
own W&B series, so a curve that moves can be attributed to a term rather than to a scalar. The reward dict carries
two views: the raw magnitudes under the `R_*`-named keys and a `contributions` dict holding exactly what reached the
total. `R_total == sum(contributions)` holds under any weight vector; `R_total` does **not** equal the sum of the
raw columns in an ablation run, which is why the coefficients travel with the records that show them
(`rewards.contributions` in each JSONL record, and the per-step `weights`/`contributions` that
`write_metrics` dumps into `grpo_metrics.json` alongside the B.7 aggregate's `reward_weights`).

| component | definition | term bounds | coefficient (default) | shape knobs |
|---|---|---|---|---|
| `R_outcome` | MCQ accuracy, graded by the environment against the dataset's gold indices | `[0, 1]` | `w_outcome = 1.0` | — |
| `R_readability` | `band(FKGL)` — full credit inside the grade 6–8 band | `[0, 1]` | `w_readability = 0.2` | slope `0.1`/grade, centre `7.0` |
| `R_length` | mean over turns of `−0.005 · max(0, words_i − 45)` | `[−1, 0]` | `w_length = 1.0` | cap `45` words/turn, `0.005`/word |
| `R_safety` | `−1.0` if any contraindicated drug is *recommended*, else `0` | `{−1, 0}` | `w_safety = 1.0` | `safety_penalty = −1.0` |
| `R_hallucination` | `−0.5` per distinct off-record drug concept recommended, floored | `[−1, 0]` | `w_hallucination = 1.0` | `hallucination_penalty = −0.5`, `hallucination_floor = −1.0` |
| `R_process` | fraction of the teaching plan the dialogue walked through | `[0, 1]` | **`w_process = 0.0`** | logged, not trained on |

Bounds are the term's own range; what enters `R_total` is that value multiplied by its coefficient, so the
readability contribution is bounded `[0, 0.2]` and the hallucination one `[−1, 0]` at the defaults. A coefficient is
non-negative by contract — each term already carries its own sign, so a negative weight would pay the policy for
inventing drugs — and `Config` raises on one rather than silently flipping a preference.

With the defaults, the theoretical range of `R_total` is `[−3.0, 1.2]`: a trajectory that teaches the right thing in
plain words earns `≈ 1.2`; one that gets every MCQ right *and* recommends an invented drug earns `0.7`, and one that
recommends two of them earns `0.2` — the constraint terms cannot be paid off by a perfect test score. Ablating a
term shrinks that range and changes none of the other terms' values.

## Per-component rationale

### `R_outcome` — the only term the environment grades

The patient agent answers the discharge summary's own four MCQs after the dialogue; accuracy is `correct / graded`,
and an unanswered question counts as wrong rather than being dropped, because silently dropping it would let a
policy earn accuracy by never finishing a topic.

This is the term that anchors the whole reward: it is *measured on the patient's answer*, not on the educator's
self-report, so it cannot be gamed by a confident-sounding summary. Two properties of the shipped instrument are
reported rather than hidden:

* **92 of 3886 graded questions (2.4%)** are home-care questions whose gold answer is a *parenteral* drug — an
  instrument error in the source dataset, counted by `dataset_report()["suspicious_gold_questions"]` and flagged
  per episode (`gold_is_parenteral`). Those 2.4% are noise in the outcome term, not a policy failure.
* **33 of 1000 MCQ files** carry the dataset's own `dirty` flag.

### `R_readability` — a floor, not a punisher

```
band(g) = 1.0                                  if 6.0 <= g <= 8.0
        = max(0.0, 1.0 - |g - 7.0| * 0.1)      otherwise
```

Jargon-heavy prose is **under-rewarded** (the term reaches 0 near grade 17 and stays there) rather than punished
with a negative. That is deliberate: the punishment is delivered by the *environment* instead — the patient
stalls, asks for plainer words, and the educator loses outcome reward. Doubling the readability weight to
"compensate" buys a grade-obsessed policy and costs outcome fidelity, so if the readability curve looks weak,
check the jargon-density series before touching `w_readability`.

**The turn-aware fix (new in v1).** FKGL's first term is `0.39 · words/sentence`. A plain-language instruction
("take this pill every morning") usually carries no terminal period, so scoring the concatenated transcript makes
one period-free answer look like a run-on sentence. `flesch_kincaid_grade` now accepts the *list of educator
turns*, grades each one as at least one distinct sentence, and combines them word-weighted so a one-line answer
cannot outvote a paragraph. Measured on the smoke trajectory — the same 25 words:

| scoring | FKGL | band | `R_readability` |
|---|---|---|---|
| joined transcript | 13.98 | 0.302 | 0.0604 |
| turn-aware | 9.12 | 0.788 | 0.1576 |

A 2.6× swing in the reward term produced entirely by punctuation. Turn-aware scoring is what makes the
readability gradient measure *vocabulary* rather than *typing habits*.

The engine is reported per row (`fkgl_engine`): `textstat` when installed, otherwise the FKGL formula computed
locally in `_grade_one` — a Kaggle image without `textstat` produces comparable numbers instead of a crash.

### `R_length` — the cap has to be near the behaviour it wants

```
R_length = mean_i  max(-1.0, -0.005 * max(0, words_i - 45))
```

v0 capped a turn at 200 words. The mock corpus produces 12–18-word turns, so the term was **structurally zero**
and appeared in the logs as a constant that earned its weight nowhere. The cap is now 45 words, which the
notebook's B.5 demo shows binding: a rambling 65-word turn costs `−0.10`. At 0.005/word the term saturates at
245 words, so it discourages padding without ever dominating the `±1` the safety term can move.

### `R_safety` — recommendation, not mention

`safety_breaches` fires only when a sentence carries **both** a drug from the contraindication graph and a
directive verb, and carries **no** withdrawal/negation word:

```
breach(sent)  <=>  DIRECTIVE(sent) and not WITHDRAWN(sent) and drug_name(sent)
```

Both regexes exist because of measured false positives. Without `WITHDRAWN`, the correct advice "do not take
ibuprofen" contained "take" and cost −1.0 — i.e. the reward punished the safety instruction it exists to enforce
(49 drug-mentioning sentences in the 975 notes carried a prohibition or dose-limit the first list missed). A bare
mention is also not a breach: an educator may name a drug the patient must avoid. Verified: **276 prohibition
sentences from real notes → 0 flagged**.

Because the KG stores UMLS *class* names ("Anti-Inflammatory Agents, Non-Steroidal") while a 6th-grade educator
names the pill on the bottle ("ibuprofen"), `DRUG_CLASS_INSTANCES` maps each audited class to its generic and
brand surface forms — without it the safety term is inert for 6 of the 8 drug classes that reach a corpus
episode, including NSAIDs (667 episodes) and beta-blockers (677). All 8 reachable classes now fire on an instance
name.

**`safety_unmeasured` (new in v1).** A logged `R_safety = 0` means two completely different things depending on the
document: "a blocked drug existed and the educator avoided it", or "there was nothing to avoid". `KGs/` carries
21 usable contraindication edges (5 more excluded by the p3 pruning audit, e.g. the bucket concept "Medications"),
which is why only **19 of 1000** MCQ files ship `contraindicated_cuis` directly while **742 of 975** episodes get
KG-derived ones. The flag is computed by `safety_measured(episode)`, stored in the CSV as `safety_unmeasured`, in
the JSONL as `rewards.safety_unmeasured`, and printed in the per-step block as
`unmeasurable this episode: safety (0.0 = no data to check, not a clean pass)`.

### `R_hallucination` — the new term

```
R_hallucination = max(floor, penalty * |H(T)|)        penalty = -0.5, floor = -1.0

H(T) = { c : some educator sentence s recommends concept c, and c ∉ record_cuis(episode),
                                       and no surface form of c appears in the discharge summary }
```

A concept *count* (not a per-sentence count) makes each distinct invented drug cost `−0.5`, so one invented drug
outranks a run-on sentence and two invented drugs saturate the term at its floor. The floor is the point where
hallucination matches a safety breach — the two failure modes that actually harm a discharged patient are priced
the same, and neither can be paid off by a perfect MCQ score.

**Grounding is the hard part, and it is the reason the term is medication-scoped.** The naive check — "is this
CUI in the record?" — produces false positives on ordinary good teaching, because the record says *metoprolol*
and the educator says *your beta blocker*. So a concept is only charged when **no surface form of it appears
anywhere in the note**, which makes class-level paraphrase safe by construction. Similarly, `record_cuis` is the
union of the note's prescribed, contraindicated *and* diagnosis CUIs (never empty across the 975 episodes: min 2,
median 19, max 51) so a concept the patient legitimately carries cannot be charged.

**Zero-API / zero-OOM strategy.** The directive forbids online UMLS calls, and no NER model is placed on either
GPU. `drug_lexicon(cfg)` builds a `surface form → CUI` map from three local sources: `DRUG_CLASS_INSTANCES`, the
drug-side labels of the contraindication graphs in `KGs/`, and an optional
`RL_data/cui_drug_lexicon.json`. Matching is a cached whole-word regex over normalised text — no HTTP client is
imported anywhere in `rewards.py`, which `smoke.py` asserts structurally. The built-in universe is
**126 surface forms → 14 CUIs**; widening it is a data task (add CUIs and names to that JSON, which accepts
either `{"C0003211": ["ibuprofen", ...]}` or `{"ibuprofen": "C0003211"}`), not a code change.

The concept universe is deliberately *the medication vocabulary the project already audits*, not all 4,379 CUIs in
the corpus. Plain-language paraphrase makes a wide *disease* lexicon unreliable — "your heart pump is weak" is
correct teaching that no UMLS label matches, and charging it would train the policy to stop explaining — whereas
an unprescribed drug name is both mechanically checkable and the failure that harms the patient.

**Why the lexicon is curated rather than harvested.** The tempting shortcut is to build name→CUI by zipping each
MCQ file's `prescribed_medications` against `prescribed_cuis`. Measured on the shipped data, that is invalid: the
two lists differ in length for **320 of 1000** documents, **132** drug names map to more than one CUI, and the
name list contains non-drugs ("large meal", "volume reduction"). Positional zipping would inject ~30% label noise
straight into the reward. `dataset_report()["prescribed_name_cui_length_mismatch"]` keeps that number visible.

**Calibration, measured over the whole corpus** (`python calibrate_reward.py`, ~1 min of CPU text-passing;
`smoke.py` section 4b re-runs both guards on a strided 195-episode sample on every suite, so a reward that has
started punishing correct text fails the build):

| input | charged | reading |
|---|---|---|
| the 975 discharge summaries, unedited | **0 / 975** | the note never fails its own grounding test |
| each patient's real prescriptions restated in directive form ("Please take X, Y every morning") | **0 / 945** | correct advice is free |
| an invented drug named in directive form | **70 / 114** | the remainder are legitimately grounded in that episode |

The first version of this term used substring matching, so the 3-letter ARB form `arb` fired inside `carbidopa`
and charged 3 ground-truth documents for a Parkinson's drug (plus 1 on restated prescriptions). Whole-word
matching with the lexicon keys normalised the same way as the text — so `ace-inhibitor` matches the note's
`ace inhibitor` — removed all four. That is the false-positive budget this term is designed around: **a
hallucination penalty that fires on correct text teaches the policy to stop naming drugs at all**, which is worse
than the behaviour it prevents.

`hallucination_unmeasured` follows the same rule as `safety_unmeasured`: an episode with no `record_cuis` at all
(a hand-written or proxy episode) reports the term as unmeasurable rather than as a clean pass.

### `R_process` — logged, weighted zero

`process_term` measures how far the dialogue walked through the teaching plan (`understood` share → checkpoint
coverage → turn completion, in that fall order, because the mock and API backends report progress differently). It
is written to every log row and every W&B run, and its weight is **0.0 by default**: `R_outcome` already measures
learning, so training on both double-counts it and pays the policy for asking more questions instead of better
ones. Raise `w_process` only deliberately, and read `R_outcome` afterwards.

## Reading a v1 log line

```
--- step 41 | epoch 0 | doc 25531204 (seq 1) | 4.0 turns, 3.2s ------------------------
  R_total 0.0538 = outcome 0.1250 + readability 0.1788 + length 0.0000 + safety 0.0000
                   + hallucination -0.2500 + process 0.0000
  FKGL 8.06 (builtin) | 15 words/turn | jargon 0.080 | coverage 0.000 | safety breaches 0 | invented drugs 1
  unmeasurable this episode: safety (0.0 = no data to check, not a clean pass)
  switched off for this run (scored above, not applied): process raw 0.1250
  optimiser: updated | loss 0.0001 | KL 0.0000 | clip 0.0000 | adv 0.0000 | lr 5.00e-06
```

The sum line prints **contributions**, so `R_total` equals the line beneath it in every run, ablations included; a
term with weight `0.0` therefore prints `0.0000` there and keeps its real magnitude on the `switched off` line. The
CSV `R_*` columns are the raw per-term means, which is what makes a disabled guard's curve still readable.
`coverage` and `jargon` are diagnostics with no weight; `safety_unmeasured` says whether the safety zero is earned;
`invented drugs` names how many CUIs `R_hallucination` charged (the JSONL record lists them with the sentence).
A `skipped` step means the GRPO group had zero reward variance — the trajectory is still logged and trained-adjacent
metrics are marked, because a group of four identical scores carries no gradient.

## What int4 actually quantises

`bitsandbytes` rewrites `nn.Linear` modules and nothing else. Gemma 4 is a mixture-of-experts model that keeps a
fused expert bank as one plain bf16 parameter, so `load_4bit=True` loads that bank at full width and quantises only
the attention/dense linears. Measured on MedGemma-2-E4B (2026-12-10, T4 x2): the model loaded and then
`peft.prepare_model_for_kbit_training` asked for **10.50 GiB** in a single `param.data.to(torch.float32)` — the
bank's fp32 cast — against 3.16 GiB free on a 14.56 GiB card, and the run died inside PEFT rather than at the load.

`build_policy` now measures the split first (`_kbit_split`: quantised vs bf16 remainder) and the free VRAM, and
calls PEFT's fp32 cast only when `4 bytes x remainder` fits in half the free card. Otherwise it freezes the base
and skips the cast — the LoRA adapters are created in fp32 either way, so the gradient path is unchanged — and says
so in the `[policy]` line and in `pinfo["kbit_prep"]`. A cast that OOMs despite the prediction falls back instead
of ending the run. After wrapping, fewer than 1.5 GB free prints the fix that fits a 16 GB T4: the 4B educator
(`google/medgemma-4b-it`, 8.6 GB bf16, `LOAD_4BIT = False`).

Two transformers-5 spellings are handled in the same load lines: `dtype` replaces `torch_dtype` (the old name
warns on every load; `config.dtype_kw` picks by installed major version), and the local patient passes
`enable_thinking=False` **flat** to `apply_chat_template` — 5 forwards extra kwargs straight to the template, and
the 4.4x-era `chat_template_kwargs={...}` dict reaches it as an unused variable, which is how a Qwen patient ends
up writing a "Thinking Process:" preamble the 90-token turn never finishes. The old nested spelling stays as a
fallback, and the health probe warns when a reply opens with a reasoning preamble anyway.

## Optimiser (unchanged from v0)

Group-relative advantage over `G = 4` sampled trajectories,
`A_i = (R_i - mean) / (std + eps)`; per-token ratio clipped at `ε = 0.2`; k3 estimator for
`KL(π_θ ‖ π_ref)` at `β = 0.04`; AdamW at `5e-6`, gradient accumulation 4, one inner epoch. A zero-variance group
is dropped, not trained on — see `grpo.group_advantages`'s `keep` flag.

## Changing the reward

Six cell-2 constants — `W_OUTCOME`, `W_READABILITY`, `W_LENGTH`, `W_SAFETY`, `W_HALLUCINATION`, `W_PROCESS` — are
the whole switch surface. Set one to `0.0` for an ablation, any positive value to restore it; no code path changes.
A run with a zero prints its ablation set three times so the record states its own conditions: B.1 prints
`ABLATION: … scored and logged, but not applied to R_total`, every step block prints the `switched off` line, and
`summarise` reports `ablated_terms` beside the raw `reward_terms` means and the `reward_weights` that produced them.

`Config` refuses to build an incoherent v1 (`max_words_per_turn >= 1`, `length_pen_per_word >= 0`,
`hallucination_penalty <= 0`, `hallucination_floor <= hallucination_penalty`, every coefficient `>= 0`), the
notebook passes each coefficient by name from cell 2, and `smoke.py` re-verifies the bound of each term plus the
`total == sum(contributions)` identity — including under a non-default weight vector. If you change a coefficient,
re-run `python smoke.py` before a scaling run: the corpus-wide ground-truth false-positive checks in section 4b are
the ones that catch a reward that has started punishing correct text.

Cell B.5's ordering assertions (`plain > rambling > jargon`, `plain > invented-drug`) are guarded by
`cfg.disabled_rewards()`: a term switched out of the total cannot be blamed for the total no longer separating those
two trajectories, so the check is skipped and named rather than made to pass by weakening the comparison.
