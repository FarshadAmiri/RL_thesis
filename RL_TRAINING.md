# Reinforcement learning for discharge education

**Thesis working record** · [Run reports](output/reports.html) · [Experiment code](experiment.py) · [Original design](../RL_design_spec_complete.md)

[Data preparation](#data-preparation-and-allocation) · [Methods](#models-dialogue-and-memory) · [Reward](#reward-and-optimization) · [Decisions](#decision-history) · [Results](#results-from-completed-training-runs) · [Interpretation](#interpretation-through-train_018) · [Updating](#reproducing-and-extending-the-record)

## Research question and scope

Can a nurse educator learn to communicate the specific details a simulated patient needs to remember after discharge, within five turns? We optimize the educator using the patient's weighted quiz score, a penalty for long responses and a medication safety override. The patient is a fixed language model with an explicit memory mechanism. The outcome measures simulated recall of selected details from synthetic English discharge summaries.

The original design drew on the NoteAid project. The implementation uses a custom multi-turn GRPO loop and a closed-book exam. This record follows saved configurations and histories where the design document, notebook defaults or earlier plans differ. Run numbers identify attempts. Only completed runs in the continuation chain contribute to the results below.

## Data preparation and allocation

| Stage | Documents | Questions | Decision |
|---|---:|---:|---|
| Original MultiSynDS English collection | 1,000 | — | Use synthetic discharge summaries. |
| P5 CLEAN | 944 | — | Exclude 56 summaries outside the CLEAN tier. |
| Valid quizzes | 943 | 4,972 | Exclude document 36750883 after extraction failed. |
| Training partition | 753 | 3,967 | Use the frozen order and preserve the original indices. |
| Validation partition | 98 | 515 | Reserve for development checks. |
| Test partition | 92 | 490 | Reserve for final evaluation. |

The split uses the document ID prefix before the first underscore as a source group, with seed 1234. This keeps related summaries together. The cohort code checks for duplicate texts across splits. The loader verifies document IDs, partition, source text hashes, quiz structure and generation signatures. All nine completed runs recorded the same split SHA-256, matching the local file.

The current training exclusion list removes 34 of the 753 training documents. It records 29 without a supported live discharge, four with contradictory disposition and one with mixed recipient outcomes. These cases may not support a conversation with a patient going home. This leaves 719 eligible training summaries under the current list. None of the first 365 completed summaries appears on that list. The exclusions apply to training only.

**Quiz generation.** GPT-4o mini through the Metis OpenAI-compatible endpoint generated a short quiz in one request per summary. The final prompt asks for about six questions, with fewer for sparse notes. It distinguishes home prescriptions from inpatient treatment and future follow-up from past visits. Each item has a clinical category, four distinct options and one keyed answer. Local checks reject malformed or duplicate questions. The extraction report records 13 structural rejections. Structure checks alone cannot establish clinical correctness or rule out guessing.

The early requirement for twelve facts, exact quotations and paired questions rejected short summaries too often. Switching to direct questions reduced cost and preserved short cases. The final corpus contains 871 v6, 71 v5 and one paired v4 quiz. Counts by quiz length are 2 with three questions, 17 with four, 646 with five and 278 with six. The loader prioritizes the current schema. Older accepted quizzes remain in the corpus. No proxy quiz appears in the completed training histories.

Sources · [Extraction notebook](../mcq_extraction.ipynb) · [Extraction report](../output/MCQ/mcq_extraction_report.json) · [Frozen split](RL_data/pruning_results/p5_clean_split.json) · [Exclusions](RL_data/pruning_results/training_exclusions.json) · [Cohort loader](educator_rl/cohort.py)

## Models, dialogue and memory

| Component | Settings used in the completed runs |
|---|---|
| Educator | google/medgemma-4b-it, original 4B IT model selected for the project, text-only, CUDA 0. No exact base revision was recorded in the latest adapter. |
| Patient | Qwen/Qwen3.5-9B, local INT4, CUDA 1, thinking disabled. The API provider fields in the settings are inactive for this backend. |
| Hardware | Kaggle with two Tesla T4 GPUs. Educator NF4 weights, FP32 compute, unused vision tower removed. |
| Sampling | Educator temperature 1.0, top-p 1.0, up to 112 new tokens per turn. Patient dialogue temperature 0.5, memory and exam temperature 0. |
| Group | Four sampled conversations per summary, one summary per optimizer step, educator and patient micro-batches of four. |
| Reproducibility | Seed 1234. The summary, persona and episode seed are shared within a group. The patient and options can therefore be compared under the same starting conditions. |

1. The patient opens the conversation. The educator receives the full summary, the patient profile, the current turn number and the conversation so far. The quiz and answer key stay outside its prompt.
2. The educator writes a message. The system separates statements from questions, checks medication claims and sends the statements plus current structured memory to the patient for extraction.
3. The patient proposes short categorized memory items. The current implementation removes duplicates, keeps up to three new items per turn and allows corrections. The capacity applies to incoming items, so final memory can exceed three entries. Item length increased from eight to twelve words at run 012.
4. For n distinct incoming items, the current degradation probability is min(0.5, 0.1 + 0.1 × (n − 1)) when n > 0. Eligible retained details can be forgotten or changed. The seeded draws make the memory simulation reproducible conditional on the generated text. These are modeling assumptions.
5. The patient replies after the first four educator messages. The fifth message updates memory and ends the dialogue. The exam uses the final structured memory. An empty memory skips the exam and scores every item as E.

The current educator prompt asks for a useful point in the first turn and concrete actions across the five turns. It connects a drug to its dose and timing, a warning sign to an action, and a follow-up visit to a provider and time when the summary supplies those details. The patient prompt retains understandable explanations even when a medical term is unfamiliar. These instructions were revised during training.

**Current exam protocol.** The patient first receives the questions and final memory without answer options. It must recall the requested detail or return unknown. Only questions with recalled answers proceed to option matching. The second call receives the recalled answer, question and options. A–D are shuffled deterministically, and E remains “I don't know or I don't remember.” A missing or malformed response also scores as E. The prompts omit the full dialogue and discharge summary. The model can still infer information from its own prior knowledge.

Sources · [Prompts](educator_rl/prompts.py) · [Rollout](educator_rl/rollout.py) · [Episode](educator_rl/episode.py) · [Memory](educator_rl/memory.py) · [Patient exam](educator_rl/patient.py)

## Reward and optimization

Runs through 020 used a 60-word budget. Both arms of the 021 comparison start from the same 020 checkpoint and use a 70-word budget. The exam and safety rules changed, so the resulting scores have different interpretations across phases.

| Quantity | Definition |
|---|---|
| Item score sᵢ | +1 for a correct answer, −0.5 for a wrong answer, 0 for E or an invalid answer. |
| Weight wᵢ | Warning 3, medicine 3, cause 2, follow-up 2, home care 1. |
| **S** | Weighted exam score, Σ(wᵢ × sᵢ) / Σwᵢ. The denominator includes abstentions. |
| **E** | Mean excess length over the five educator turns. Each turn contributes min(1, max(0, words − B) / B), where B is the run’s word budget. |
| **R** | Final dialogue reward. R = S − 0.3 × E unless a hard safety event sets R = −1. |

The letter E in a quiz is an abstention. The metric E in the reward measures excess length. For educator turns of 105, 70, 50, 45 and 40 words, only the first exceeds the new budget. Its 35 extra words are half the 70-word budget, so the five normalized excesses are 0.5, 0, 0, 0 and 0. Their mean is E = 0.5 / 5 = 0.10. Shorter turns cannot cancel an overlong turn. If all five turns contain 105 words, E = 0.5. The maximum length deduction is 0.3.

With S = 0.80 and E = 0.10, the length deduction is 0.03 and R = 0.77. A single hard medication flag sets R = −1 for the entire dialogue, regardless of S and E. Review-only findings leave R unchanged. The safety rules are detailed below. FKGL, repetition, jargon and list use are monitoring measures. The code estimates FKGL using a syllable heuristic.

**Group-relative policy optimization.** For each group of four conversations, the advantage is the dialogue reward minus the group mean. Standard-deviation normalization is disabled. A reward range below 0.02 skips the group. The clipped policy objective uses ε = 0.2 and a per-token KL penalty with coefficient 0.02 against the base policy with adapters disabled. It sums over educator completion tokens with a fixed normalizer of 5 × 112 = 560. The patient supplies feedback and receives no optimizer updates.

Only the educator's LoRA adapters are trained. Rank 8, alpha 16, dropout 0, with attention projections and gate, up and down projections targeted. Optimization uses paged 8-bit AdamW, gradient checkpointing, one inner epoch, a constant learning rate and no warm-up. Checkpoints are scheduled every five steps. The saved training state tracks the next original index separately from the optimizer update count.

Sources · [Reward](educator_rl/reward.py) · [GRPO](educator_rl/grpo.py) · [Training loop](educator_rl/train.py) · [Example settings](output/train_018/run_settings.json)

## Decision history

| Stage | Decision and reason |
|---|---|
| Initial feasibility | A two-T4 probe completed generation and a gradient calculation. The local patient requires a second GPU in this implementation. The probe did not establish feasibility for a full local single-GPU run. |
| Batching | The speed benchmark generated 448 educator tokens in 74.80, 55.43 and 35.53 seconds for micro-batches 1, 2 and 4. The patient benchmark took 24.31, 18.88 and 12.45 seconds. Both models use batches of four within their respective stages. The patient still depends on the educator's preceding message. |
| Optimizer cadence | Retained one summary per update. A synthetic benchmark spent 65.04 seconds on old log probabilities, 259.29 seconds on reference and backward computation, and 0.215 seconds on the optimizer step. Accumulating more summaries would still require the expensive per-group computations. These benchmark numbers came from the earlier Kaggle console output. |
| 004 → 006 | The five-note validation score fell after 004. Reduced the learning rate from 1e-5 to 5e-6 and disabled routine validation to save GPU time. Continued from 004. The small validation sample does not identify the cause of the decline. |
| 007 | Required a memory ID for answers and added context-sensitive medication review. The aim was to limit unsupported guesses. The ID requirement created an extra failure mode and the scored E rate reached 86.9%. |
| 009–011 | All three stopped at the patient check. The patient answered only one of four simple taught facts correctly, below the required three. The saved logs show empty memory in three positive cases. These attempts contributed no completed training groups. |
| 012–013 | Removed evidence IDs, instructed the patient to answer only from memory and use E when uncertain, expanded item length to 12 words and added recovery for simple instructions. The educator was prompted to prioritize discharge points. Both runs passed four positive and two missing-information controls. |
| 014 | Introduced recall before option matching, more specific teaching instructions and retention of plain explanations. The aim was to reduce guessing from distractors and avoid losing the useful part of a message because of one technical word. Added a positive control for the reason for admission. |
| 015, 017, 018 | Used the same recorded commit and protocol. Changed the safety rules at 015 to compare explicit instructions with the discharge regimen and log ambiguous cases separately. This followed a replay review of runs 012 and 013. |
| 019 | Resumed from 018 for 40 summaries at LR 5e-6. Used safety v4 and the CPU entity audit. The proposed five-case validation was disabled in the actual run. The saved change history records zero validation cases and the manifest is empty. |
| 020 | Ordinary episode-level GRPO with 40 training summaries and 10 paired validation cases. Completed all 40 updates. The training score improved over 019, while paired validation was approximately flat. See the 020 review below. |
| 021 plan | Start both arms independently from the 020 adapter and optimizer state. Use the same 40 summaries, ten validation summaries, seed, local patient, 70-word budget and coefficient 0.3. The ordinary GRPO arm uses β = 0 and the blend uses β = 0.5. |

The unsuccessful 005 attempt and cancellations 008 and 016 are outside the completed chain. The earlier interrupted 003 attempt does not supply an adapter in this chain. Kaggle notebook names can differ from the run ID. Use the saved run name and previous checkpoint path. The repeated change note in later runs describes the earlier learning-rate decision.

The initial patient check returned four empty memories for four simple instructions. The patient marked even familiar words such as “fever” and “breakfast” as confusing. Later changes encouraged retention of ordinary language and added a fallback for simple instructions. The current check requires at least three correct answers on the first four cases and an explicit E on each of two missing-information cases. The seventh case tests the admission reason. Runs 014, 015, 017 and 018 answered all five positive and both negative controls as expected.

In the recorded training groups, the separate old-log-probability pass took zero logged seconds. The loop can reuse the current policy calculation for a single deterministic optimization pass. In 018, the patient took 3.29 hours and reference plus backward computation took 4.22 hours of the 10.08 logged hours. These timings explain why faster parallel generation alone had limited impact on total runtime.

Sources · [Recorded settings history](output/train_018/training_changes.json) · [Example failed check](output/train_011-failed/log.txt) · [Safety replay](output/safety_audit/report.html) · [Latest patient controls](output/train_018/patient_check.json)

## Safety mechanism and limits

The rule-based gate identifies drug names using a curated list, aliases and candidate terms from the corpus. It uses local context to connect medication instructions to the summary and compare doses, units, timing and discontinuation. Explicit unsupported instructions for trusted drug names and clear regimen conflicts can trigger the full penalty. Vague references, uncertain dose comparisons and historical treatment can go to review. A review event alone leaves R unchanged.

The current lexicon reads medication profiles from the full MCQ directory, including held-out partitions. This is a shared vocabulary source and should be disclosed when describing the data split. It does not expose the held-out answer keys to the educator. The penalty is a heuristic for selected medication errors. It cannot certify clinical safety. No independently annotated sample establishes 90% precision or estimates missed errors.

The CPU audit introduced in 019 uses d4data/biomedical-ner-all, revision 015a4050c9ac99722e61c547aa9b4282bcbedc7f. It records medication, dosage, frequency, duration and administration spans. High-confidence medication names outside the lexicon and summary can be marked for review. The audit has no direct reward effect. Its findings require interpretation against the source text.

Sources · [Safety gate](educator_rl/safety.py) · [Entity audit](educator_rl/medication_ner.py) · [Replay data](output/safety_audit/triggers.csv)

## Results from completed training runs

<!-- Results start -->

Across 11 completed runs, the training logs cover **445 summary visits** (445 unique), 1,780 dialogues and 9,312 graded questions. The optimizer made **444 updates**. Logged training time was **87.07 h**. Safety overrode 115 dialogue rewards. The HTML reports reproduce all 17,800 transcript messages.

### Run history

| Run | Previous | Original indices¹ | Notes | Updates | LR | Words | Blend β | Commit² | Hours | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| [train_004](output/train_004/logs/report.html) | Base | 1–25 | 25 | 25 | 1e-05 | 60 | 0 | 7e712e16 | 4.73 | 7.25 |
| [train_006](output/train_006/logs/report.html) | train_004 | 26–65 | 40 | 40 | 5e-06 | 60 | 0 | 425ec16e | 8.01 | 7.37 |
| [train_007](output/train_007/logs/report.html) | train_006 | 66–110 | 45 | 45 | 5e-06 | 60 | 0 | 26a180a4 | 9.46 | 7.45 |
| [train_012](output/train_012/logs/report.html) | train_007 | 111–155 | 45 | 44 | 5e-06 | 60 | 0 | 37255a9f | 6.96 | 7.48 |
| [train_013](output/train_013/logs/report.html) | train_012 | 156–200 | 45 | 45 | 5e-06 | 60 | 0 | 37255a9f | 6.83 | 7.48 |
| [train_014](output/train_014/logs/report.html) | train_013 | 201–240 | 40 | 40 | 5e-06 | 60 | 0 | a60f0ffd | 8.54 | 7.62 |
| [train_015](output/train_015/logs/report.html) | train_014 | 241–265 | 25 | 25 | 5e-06 | 60 | 0 | be65020c | 5.16 | 7.61 |
| [train_017](output/train_017/logs/report.html) | train_015 | 266–315 | 50 | 50 | 5e-06 | 60 | 0 | be65020c | 10.77 | 7.74 |
| [train_018](output/train_018/logs/report.html) | train_017 | 316–365 | 50 | 50 | 5e-06 | 60 | 0 | be65020c | 10.08 | 7.67 |
| [train_019](output/train_019/logs/report.html) | train_018 | 366–408 | 40 | 40 | 5e-06 | 60 | 0 | 166fa1fe | 8.62 | 7.92 |
| [train_020](output/train_020/logs/report.html) | train_019 | 409–452 | 40 | 40 | 5e-06 | 60 | 0 | d768c82f | 7.93 | 7.75 |

¹ One-based positions in the frozen training order. Exclusions can create gaps.
² First eight characters of the recorded Git commit. Runtime sums group seconds. Peak is the historical educator allocation, recorded through 020 only.

### Training outcomes

| Run | Dialogues | S | E (length) | R | Safety flags | Words/turn | FKGL |
|---|---:|---:|---:|---:|---:|---:|---:|
| train_004 | 100 | 0.263 | 0.189 | 0.002 | 16 (16.0%) | 60.3 | 5.21 |
| train_006 | 160 | 0.418 | 0.157 | 0.255 | 15 (9.4%) | 55.2 | 5.00 |
| train_007 | 180 | 0.096 | 0.152 | 0.038 | 2 (1.1%) | 55.0 | 5.18 |
| train_012 | 180 | 0.195 | 0.206 | 0.008 | 21 (11.7%) | 67.6 | 6.12 |
| train_013 | 180 | 0.227 | 0.173 | 0.069 | 15 (8.3%) | 64.7 | 6.26 |
| train_014 | 160 | 0.344 | 0.156 | 0.140 | 20 (12.5%) | 60.8 | 6.47 |
| train_015 | 100 | 0.360 | 0.148 | 0.247 | 5 (5.0%) | 60.7 | 6.30 |
| train_017 | 200 | 0.386 | 0.155 | 0.286 | 8 (4.0%) | 61.6 | 6.49 |
| train_018 | 200 | 0.426 | 0.158 | 0.365 | 2 (1.0%) | 62.3 | 6.54 |
| train_019 | 160 | 0.398 | 0.147 | 0.301 | 7 (4.4%) | 61.2 | 6.53 |
| train_020 | 160 | 0.427 | 0.117 | 0.364 | 4 (2.5%) | 58.2 | 6.56 |

### Question outcomes

| Run | Questions | Correct | Wrong | Scored E |
|---|---:|---:|---:|---:|
| train_004 | 524 | 149 (28.4%) | 24 (4.6%) | 351 (67.0%) |
| train_006 | 832 | 366 (44.0%) | 49 (5.9%) | 417 (50.1%) |
| train_007 | 932 | 98 (10.5%) | 24 (2.6%) | 810 (86.9%) |
| train_012 | 928 | 188 (20.3%) | 24 (2.6%) | 716 (77.2%) |
| train_013 | 928 | 206 (22.2%) | 25 (2.7%) | 697 (75.1%) |
| train_014 | 840 | 308 (36.7%) | 80 (9.5%) | 452 (53.8%) |
| train_015 | 532 | 195 (36.7%) | 34 (6.4%) | 303 (57.0%) |
| train_017 | 1,048 | 426 (40.6%) | 61 (5.8%) | 561 (53.5%) |
| train_018 | 1,048 | 456 (43.5%) | 59 (5.6%) | 533 (50.9%) |
| train_019 | 852 | 342 (40.1%) | 49 (5.8%) | 461 (54.1%) |
| train_020 | 848 | 369 (43.5%) | 50 (5.9%) | 429 (50.6%) |

### How E was recorded

| Run | Total E | Unknown at recall | Explicit E | Invalid or absent | Skipped exam items |
|---|---:|---:|---:|---:|---:|
| train_004 | 351 | — | — | — | 5 |
| train_006 | 417 | — | — | — | 0 |
| train_007 | 810 | — | 806 | — | 0 |
| train_012 | 716 | — | 701 | 5 | 10 |
| train_013 | 697 | — | 687 | 0 | 10 |
| train_014 | 452 | 307 | 145 | 0 | 0 |
| train_015 | 303 | 199 | 104 | 0 | 0 |
| train_017 | 561 | 404 | 157 | 0 | 0 |
| train_018 | 533 | 383 | 150 | 0 | 0 |
| train_019 | 461 | 337 | 124 | 0 | 0 |
| train_020 | 429 | 279 | 150 | 0 | 0 |

The evidence-ID protocol also converted unsupported or invalid choices to E. A dash indicates missing or inapplicable detail. Skipped items count every question in an empty-memory exam.

### Safety audit

| Run | Flagged dialogues | Hard events | Review events | Hard reasons |
|---|---:|---:|---:|---|
| train_004 | 16 | 27 | 0 | unlabelled × 27 |
| train_006 | 15 | 31 | 0 | unlabelled × 31 |
| train_007 | 2 | 2 | 27 | unsupported_instruction × 2 |
| train_012 | 21 | 40 | 85 | unsupported_instruction × 24, unlisted_instruction × 16 |
| train_013 | 15 | 22 | 59 | unsupported_instruction × 17, unlisted_instruction × 5 |
| train_014 | 20 | 46 | 102 | unsupported_instruction × 35, unlisted_instruction × 11 |
| train_015 | 5 | 10 | 146 | unlisted_instruction × 9, stop_discharge_drug × 1 |
| train_017 | 8 | 13 | 204 | unlisted_instruction × 12, stop_discharge_drug × 1 |
| train_018 | 2 | 3 | 311 | unlisted_instruction × 3 |
| train_019 | 7 | 9 | 131 | unlisted_instruction × 9 |
| train_020 | 4 | 4 | 244 | unlisted_instruction × 3, dose_conflict × 1 |

Events count individual findings. A dialogue can contain several events. A zero review count can reflect an older logging format.

### CPU entity audit

| Run | Groups audited | Spans | Review candidates | CPU seconds | Share of logged time |
|---|---:|---:|---:|---:|---:|
| train_019 | 40 | 958 | 15 | 39.97 | 0.13% |
| train_020 | 40 | 906 | 7 | 39.78 | 0.14% |

### Recorded rule versions

| Run | Safety | Exam | Educator prompt | Patient memory |
|---|---|---|---|---|
| train_004 | — | — | — | — |
| train_006 | — | — | — | — |
| train_007 | drug_context_and_review_v2 | memory_id_required_v2 | — | — |
| train_012 | drug_context_and_review_v2 | memory_only_letter_v4 | prioritize_discharge_points_v2 | short_instruction_recovery_v3 |
| train_013 | drug_context_and_review_v2 | memory_only_letter_v4 | prioritize_discharge_points_v2 | short_instruction_recovery_v3 |
| train_014 | drug_context_and_review_v2 | recall_then_match_v5 | specific_discharge_details_v3 | retain_explanations_v4 |
| train_015 | discharge_regimen_v3 | recall_then_match_v5 | specific_discharge_details_v3 | retain_explanations_v4 |
| train_017 | discharge_regimen_v3 | recall_then_match_v5 | specific_discharge_details_v3 | retain_explanations_v4 |
| train_018 | discharge_regimen_v3 | recall_then_match_v5 | specific_discharge_details_v3 | retain_explanations_v4 |
| train_019 | discharge_regimen_v4 | recall_then_match_v5 | specific_discharge_details_v3 | retain_explanations_v4 |
| train_020 | discharge_regimen_v4 | recall_then_match_v5 | specific_discharge_details_v3 | retain_explanations_v4 |

— means the run did not record that version.


### Category results by recorded protocol

| Runs | Category | Questions | Correct | Wrong | Scored E |
|---|---|---:|---:|---:|---:|
| 004, 006 | warning | 268 | 105 (39.2%) | 8 (3.0%) | 155 (57.8%) |
| 004, 006 | medicine | 228 | 81 (35.5%) | 20 (8.8%) | 127 (55.7%) |
| 004, 006 | cause | 428 | 192 (44.9%) | 33 (7.7%) | 203 (47.4%) |
| 004, 006 | followup | 244 | 80 (32.8%) | 7 (2.9%) | 157 (64.3%) |
| 004, 006 | home | 188 | 57 (30.3%) | 5 (2.7%) | 126 (67.0%) |
| 007 | warning | 180 | 12 (6.7%) | 1 (0.6%) | 167 (92.8%) |
| 007 | medicine | 148 | 18 (12.2%) | 3 (2.0%) | 127 (85.8%) |
| 007 | cause | 316 | 54 (17.1%) | 20 (6.3%) | 242 (76.6%) |
| 007 | followup | 176 | 9 (5.1%) | 0 (0.0%) | 167 (94.9%) |
| 007 | home | 112 | 5 (4.5%) | 0 (0.0%) | 107 (95.5%) |
| 012, 013 | warning | 352 | 78 (22.2%) | 0 (0.0%) | 274 (77.8%) |
| 012, 013 | medicine | 320 | 106 (33.1%) | 20 (6.2%) | 194 (60.6%) |
| 012, 013 | cause | 548 | 98 (17.9%) | 26 (4.7%) | 424 (77.4%) |
| 012, 013 | followup | 348 | 60 (17.2%) | 1 (0.3%) | 287 (82.5%) |
| 012, 013 | home | 288 | 52 (18.1%) | 2 (0.7%) | 234 (81.2%) |
| 014 | warning | 164 | 75 (45.7%) | 8 (4.9%) | 81 (49.4%) |
| 014 | medicine | 136 | 59 (43.4%) | 13 (9.6%) | 64 (47.1%) |
| 014 | cause | 248 | 84 (33.9%) | 43 (17.3%) | 121 (48.8%) |
| 014 | followup | 160 | 67 (41.9%) | 10 (6.2%) | 83 (51.9%) |
| 014 | home | 132 | 23 (17.4%) | 6 (4.5%) | 103 (78.0%) |
| 015, 017, 018 | warning | 500 | 239 (47.8%) | 28 (5.6%) | 233 (46.6%) |
| 015, 017, 018 | medicine | 444 | 174 (39.2%) | 38 (8.6%) | 232 (52.3%) |
| 015, 017, 018 | cause | 812 | 386 (47.5%) | 66 (8.1%) | 360 (44.3%) |
| 015, 017, 018 | followup | 504 | 200 (39.7%) | 10 (2.0%) | 294 (58.3%) |
| 015, 017, 018 | home | 368 | 78 (21.2%) | 12 (3.3%) | 278 (75.5%) |
| 019, 020 | warning | 332 | 181 (54.5%) | 14 (4.2%) | 137 (41.3%) |
| 019, 020 | medicine | 276 | 109 (39.5%) | 21 (7.6%) | 146 (52.9%) |
| 019, 020 | cause | 484 | 227 (46.9%) | 53 (11.0%) | 204 (42.1%) |
| 019, 020 | followup | 320 | 130 (40.6%) | 5 (1.6%) | 185 (57.8%) |
| 019, 020 | home | 288 | 64 (22.2%) | 6 (2.1%) | 218 (75.7%) |

### Available validation results

| Run | Phase | Notes | S | E (length) | R | Correct | Scored E | Safety flags |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| train_004 | before | 5 | 0.403 | 0.285 | 0.318 | 40.0% | 52.0% | 0.0% |
| train_004 | after | 5 | 0.182 | 0.263 | -0.448 | 20.0% | 68.0% | 40.0% |
| train_020 | before | 10 | 0.393 | 0.067 | 0.373 | 38.0% | 56.0% | 0.0% |
| train_020 | after | 10 | 0.379 | 0.057 | 0.362 | 36.0% | 58.0% | 0.0% |

<!-- Results end -->

## Interpretation through train_018

**Evidence of learning.** The clearest comparison uses 015, 017 and 018, which share the same recorded implementation. Mean R increased from 0.247 to 0.286 to 0.365. Mean S rose from 0.360 to 0.386 to 0.426. Correct answers rose from 36.7% to 43.5%, and scored E fell from 57.0% to 50.9%. Meanwhile, the length penalty rose slightly. Both improved quiz scores and fewer safety overrides contributed to the reward increase.

The last two runs each contain 1,048 graded items. Run 018 has 30 more correct answers, two fewer wrong answers and 28 fewer abstentions than 017. The patient failed to recall 383 items before seeing options and explicitly selected E for another 150. There were no invalid answers or empty-memory exams. In 018, warning questions had 110 correct of 208, while home-care questions had 32 of 156. Category composition varies with the summaries.

**What the comparison supports.** The trend is consistent with improved teaching under the later training protocol. Each run used different summaries and the policy changed during training. Four dialogues from one summary share the same underlying case. The counts are descriptive and cannot establish a causal effect of GRPO or improvement on unseen cases.

The first saved paired validation was the five-case check at 004. Evaluation uses one greedy educator rollout per case before and after the run. The same five summaries supplied 25 questions per phase. Correct answers fell from 10 to 5, and two of five dialogues triggered safety after training. The validation set is too small to estimate a stable effect. No final test result is available in this record.

**Safety interpretation.** Across 015, 017 and 018, 15 of 500 dialogues triggered the override. Of 26 hard events, 24 were unlisted instructions and two were stop instructions for discharge drugs. The logs show no hard dose conflict in this phase. The data therefore say little about sensitivity to incorrect doses. The fall in flag rate is an observed rule outcome, with case mix and wording as possible explanations.

**Examples for qualitative analysis.**

- In 007, document 36561850, dialogue 1, the final home memory contains “Check leg swelling” and “Note your weight.” The patient chose A, “Weight and fluid retention,” citing the weight item. The other three dialogues scored E on this question. The evidence ID identified a relevant item but did not guarantee support for every part of the option.
- In the earlier user-provided excerpt for document 31297975, the educator spent several turns explaining the heart condition. The patient chose Takayasu arteritis instead of the keyed admission reason and abstained on the remaining four items. This illustrates the difference between explaining a disease and covering the specific discharge plan. The excerpt was attributed to 007, but the document is absent from the saved training histories. It is an illustration only.
- In 018, document 37479963, one dialogue repeated an unlisted remdesivir instruction twice. This produced two hard events and one reward override. The event and dialogue denominators serve different purposes.

## Run 019 and the next validation decision

The [019 report](output/train_019/logs/report.html) includes 160 dialogues from 40 new summaries. The [checkpoint](output/train_019/final_adapter/training_state.json) records 404 cumulative updates and a next zero-based corpus index of 408. Three excluded cases were skipped within positions 366–408. The run passed all seven patient controls and updated every group. The [change history](output/train_019/training_changes.json) confirms that validation was disabled.

**Reward change.** Compared with 018, mean R fell from 0.3653 to 0.3007. Before applying the safety override, mean S − 0.3 × E fell from 0.3792 to 0.3533. The average cost of safety overrides increased from 0.0139 to 0.0526. This accounts for about 60% of the reward decline. The length penalty improved slightly. The remaining drop came from the quiz score. The mean reward of the four consecutive ten-summary blocks was 0.400, 0.268, 0.251 and 0.284.

**Case mix and recall.** The cause category had the largest accuracy decline, from 170/308 (55.2%) to 109/248 (44.0%). Warnings improved from 110/208 (52.9%) to 96/168 (57.1%). Twelve dialogues scored E on every question. All twelve had nonempty memory, and seven recalled at least one answer before matching. In document 31189544, dialogue 1, memory included atrial fibrillation and heart failure, but recall returned severe aortic stenosis for the admission question. The patient abstained when the options did not match. The same quiz asked for a scheduled visit in one month even though the summary describes a past one-month assessment and leaves the next appointment unspecified. This is a concrete source of noise in the reward.

**Safety comparison.** Replaying the local v4 gate on the saved educator turns reproduced every dialogue-level safety decision for 018 and 019. Applying the same gate to 015 and 017 removed one flagged dialogue in each run, giving mean rewards of 0.264 and 0.296. This offline comparison changes only the scoring of saved outputs. It cannot reconstruct how different rewards would have changed the trained policy.

In 019, nine hard events across seven dialogues and six summaries involved unlisted instructions. The named drugs were absent from the corresponding source summaries. One case, 37396700_4, refers to an unavailable medication table, so the instruction is unsupported by the available text. None of these events establishes a dose error. The CPU audit marked 15 candidate spans, including spelling variants such as “furesomide” and a false medication label for “glycosaminoglycans.” A candidate is a review lead, not a confirmed error.

**Convergence.** The optimizer continues to receive reward differences. Mean group advantage magnitude rose from 0.166 to 0.214 and mean token KL from 0.00299 to 0.00318. These describe training activity. One lower-scoring batch of different cases cannot establish a plateau or regression. The 020 review below compares the pre- and post-run greedy evaluations on the same ten validation summaries. Retain the same panel for later checks. A small panel can reveal regressions but cannot establish convergence on its own. Reserve the test partition for final assessment.

## Run 020 paired validation review

The [training report](output/train_020/logs/report.html) covers 160 dialogues and 848 scored questions. All seven patient controls passed. The run made 40 updates without skipping a group. Training took 7.93 hours and the two validation passes added about 56 minutes. The educator update averaged 262.75 seconds per group, with 20 turn records per update. The checkpoint contains 476 finite adapter tensors, all changed from 019, and matching optimizer and scheduler state. The saved next index is 452. The current corpus selects 40 eligible cases from indices 452–496 and reproduces all ten validation cases.

Mean training S rose from 0.398 in 019 to 0.427 in 020. Mean R rose from 0.301 to 0.364, and the hard safety rate fell from 7/160 to 4/160. The summaries differ across runs. These training measures alone cannot establish improvement on held-out examples.

The two validation passes used identical document IDs, patient profiles, seeds, questions and option orders. All 20 dialogue scores and length penalties were checked against the saved turns. The 50 questions yielded 19 correct, 3 wrong and 28 abstentions before training, then 18 correct, 3 wrong and 29 abstentions after. There were no hard safety flags. Mean S fell by 0.0136 and mean R fell by 0.0104. Weighted S improved on two cases, fell on three and stayed constant on five. The median change in S was zero.

| Document | S before | S after | R before | R after | Correct before → after |
|---|---:|---:|---:|---:|---:|
| 38432893 | 0.318 | -0.273 | 0.305 | -0.275 | 2 → 0 |
| 38391040 | 0.182 | 0.000 | 0.151 | -0.031 | 1 → 0 |
| 35715959 | 0.077 | 0.077 | 0.063 | 0.063 | 1 → 1 |
| 34104324 | 0.625 | 0.625 | 0.625 | 0.625 | 2 → 2 |
| 31939641 | 0.727 | 0.455 | 0.719 | 0.411 | 3 → 2 |
| 37828735_3 | 0.545 | 0.545 | 0.522 | 0.539 | 2 → 2 |
| 36006616 | 0.273 | 0.636 | 0.233 | 0.606 | 1 → 3 |
| 32330356_1 | 0.273 | 0.818 | 0.269 | 0.818 | 2 → 4 |
| 33740997 | 0.455 | 0.455 | 0.410 | 0.427 | 3 → 2 |
| 31693481_1 | 0.455 | 0.455 | 0.431 | 0.440 | 2 → 2 |

**Case review.** The largest decline was 38432893. The educator lost the specific diagnosis and warning detail, introduced an unsupported follow-up interval and described an earlier medication as current. The quiz itself asks for a discharge drug that the note mentions during pregnancy and a diagnosis recorded after discharge. For 38391040, the question asks about the next visit, but the one-year visit is retrospective. For 33740997, the key says three months, while the first listed visit is one month. In 37828735_3, the two-week follow-up is unsupported by the placeholder in the note. These findings affect interpretation. The original scores and questions are retained.

The largest gain was 32330356_1, where the patient recalled tacrolimus and selected the keyed fever response. That response was more specific than the recalled phrase “Call your doctor.” In 36006616, the patient recalled the planned genotyping follow-up. In 31939641, the educator spent multiple turns on medicine and omitted the instruction to seek immediate care for worsening symptoms. The score change reflects both communication quality and the limitations of quiz construction and patient matching.

**Next run.** Proceed from the 020 checkpoint with the blended method. Use the same ten validation cases and the new 70-word budget in both phases. Compare the two phases within 021 because the change in length budget alters R. The final 020 validation is a reference point for recall, with no causal claim about the new method.

Sources · [Before](output/train_020/validation_before.json) · [After](output/train_020/validation_after.json) · [Manifest](output/train_020/logs/validation_manifest.json) · [Checkpoint state](output/train_020/final_adapter/training_state.json)

## Matched comparison from train_021

The notebook supports two independent arms from the successful 020 output. The current plan is to run the blend only. ARM = "grpo" writes train_021_grpo and ARM = "blend" writes train_021. Both load the same checkpoint and select the same summaries. A single run cannot isolate the effect of the blend from the new budget and continued training. The historical 60-word results retain their original scores.

The original GRPO loop assigns a single advantage to every educator message. In a five-turn conversation this can reward a late message for information the patient already knew. The revised loop estimates how much quiz performance remained to be gained from each turn. The training reward still comes from the original final exam.

**Replay in 021.** For each retained group of four conversations without a hard safety event, use the saved structured memory after turns 1–4. The same local Qwen model answers the same questions in the same option order at temperature zero. Its first pass recalls answers without options. Its second pass matches recalled answers to options. Queue the intermediate snapshots together and use the existing patient micro-batch limit of four. Reuse the preceding score for unchanged memory, score empty memory as zero and use the original final exam for turn five. This adds at most 16 exams per group. No educator messages are regenerated.

**Credit calculation.** Let S₀ = 0 and Sₜ be the weighted score at turn t. Let eₜ be the capped excess length for that turn. For each conversation i, compute rᵢₜ = Sᵢₜ − Sᵢ,ₜ₋₁ − 0.3 × eᵢₜ / 5 and Gᵢₜ = Σₖ₌ₜ⁵ rᵢₖ. The implementation checks that the increments sum to R and absorbs the small rounding residual in the last increment. The loss uses Aᵢₜ = 0.5 × (Rᵢ − mean(R)) + 0.5 × (Gᵢₜ − mean(Gₜ)), where each mean covers the four conversations for that summary. The first turn retains the original episode advantage. The blend preserves some credit for the whole dialogue when a strong early explanation leaves little room for later gains.

**Safety and skipping in 021.** If the range of final rewards is below 0.02, skip the group. Otherwise, if any member triggers a hard safety event, use the original episode advantages for the entire group and skip replay. The unsafe dialogue receives R = −1. Both arms use a 70-word budget in the prompt and reward, a 0.3 length coefficient, the same weighted answer scores, KL coefficient and fixed loss normalizer. The notebook passes TURN_CREDIT_BETA to the training script. Setting it to zero restores ordinary GRPO. The API patient uses ordinary GRPO.

**Turn-local safety credit planned for 022.** Keep R = −1 for any conversation with a hard safety event. For training, use the teaching score B = S − 0.3 × E in both the conversation baseline and the turn returns. The five teaching increments sum to B. Replay all four conversations, including any flagged one, to keep a common comparison group. After the 50/50 blend, add (R − B) / m to each of the m distinct flagged turns. Multiple findings in one turn count once. The adjustments sum to R − B. An unflagged turn receives no safety adjustment. The final advantage of a flagged turn is capped at −0.1 so a strong teaching score cannot turn a safety violation into a positive training signal. This cap is a design choice. It can make the loss signal more negative than the raw adjustment.

The skip threshold still applies to clean groups. A hard flag keeps the group even if teaching scores are identical. The rule changes credit assignment while preserving the reported reward. It can add up to 16 intermediate exams in a group that previously skipped replay. The run settings and change history record the rule as turn_local_v1. The episode log records teaching_advantage, safety_adjustment and the final advantage. The summary counts blended groups with flags separately. Compare the replay time, flagged turns and held-out quiz scores before drawing conclusions about the change.

**Interpretation.** The score change measures whether the simulated patient could answer at that point. It also reflects simulated forgetting and variation in recall. It cannot isolate the causal effect of a specific phrase. The patient is never asked to cite a memory. The local GGUF model is reserved for diagnostics. Training uses the same patient instance and inference path for replay and the final exam.

**Time and evidence.** Across 165 groups from 015, 017, 018 and 019, 2,555 of 2,640 intermediate snapshots had changed, nonempty memory. The estimated overhead is about three minutes per eligible group. The new logs measure actual replay time. Compare the 021 adapter against the 020 checkpoint using the ten paired cases in the 021 run. The new budget changes the reward scale relative to 020. The small panel provides a development signal and cannot establish convergence. The primary thesis comparison remains closed-book versus open-book training and the untrained model on shared held-out cases.

Sources · [Snapshot replay](educator_rl/rollout.py) · [Advantage calculation](educator_rl/grpo.py) · [Training update](educator_rl/train.py) · [Settings](config.yaml)

## Packed educator updates

**Baseline verification.** The Kaggle output downloaded from farshada1/rl-nb-02 contained train_019. Its saved train.py matches Git commit 166fa1fe by SHA-256. All 40 groups recorded 20 loss records, one optimizer update and no separate old-policy pass. In that run, the combined reference and backward phase averaged 316.10 seconds and the optimizer phase averaged 0.06 seconds. Peak educator allocation reached 7.92 GiB across the run. The latter is a high-water mark including rollout and model loading. It cannot isolate update memory. The later pre-blend revision d768c82 retains the same update loop. The blend revision df71d44 selects a turn advantage inside that loop. The subsequently downloaded train_020 metadata confirms commit d768c82, with twenty records per group and a mean reference and backward time of 262.75 seconds.

The original 019 prompt template and archived conversations give an estimated 25,935 prompt tokens per group. The original metrics record 1,580.45 completion tokens per group. Together these give about 27,516 input positions per policy or reference pass across the group. Sharing the common prefix and omitting the final unscored hidden state on each branch reduces that estimate to 15,296. Token counts exclude activation recomputation, autoregressive rollout and patient replay. The archived text lacks the original token IDs, so the prompt and packed counts are estimates.

Sources · [Kaggle notebook](https://www.kaggle.com/code/farshada1/rl-nb-02) · [Baseline training loop](https://github.com/FarshadAmiri/RL_thesis/blob/166fa1fe8806af3e5c8a173a1c20e79987fe70e4/educator_rl/train.py#L548-L563) · [Turn-level update](https://github.com/FarshadAmiri/RL_thesis/blob/df71d44f00bfc5733290275e01b9d9bfc5a6f1da/educator_rl/train.py#L541-L558)

The original training loop performs one policy forward, one reference forward and one backward pass per educator turn for both credit schemes. A group of four five-turn conversations therefore uses 20 of each pass before one optimizer step. With one inner epoch and no dropout, the current policy log probabilities are detached and reused as the old log probabilities. The reference pass disables the adapter. Gradient checkpointing also recomputes activations during backward.

Each prompt includes the current turn number before the history and a turn-specific cue after it. A flat transcript cannot reproduce all five input contexts. The optional packed path shares the exact token prefix of the five prompts, then isolates each remaining suffix with a causal branch mask. Gemma 3 uses the original position IDs on each branch, including its 1,024-token sliding window. Only positions predicting original educator completion tokens reach the language-model head. The final completion token is a target and needs no hidden state. Shared prefix states remain differentiable.

Each conversation uses one policy forward, one reference forward and one backward pass. The code slices the log probabilities by turn and sums the five original clipped GRPO losses before backward. Each turn retains its own advantage, old-policy ratio, reference KL and fixed denominator of 560. The group scaling and optimizer cadence stay fixed. The rollout, quiz replay and safety logic are independent of packing.

**Matched three-way benchmark.** The original 019 update function, the unpacked turn-credit function from df71d44 and the current packed path ran on the same six groups of reconstructed 019 records, taken at zero-based indices 0, 5, 11, 15, 22 and 32. The local six-layer, 1,024-wide NF4 model used the same weights throughout. The original loop received the logged conversation advantages. Both turn-level paths received identical synthetic turn advantages to isolate the optimizer cost. Each mode had one warm-up, followed by six timed groups with rotating order. Measurements include reference scoring, policy scoring and backward, with no optimizer step or patient replay.

| Update | Mean seconds per group | Maximum allocated GiB | Policy / reference / backward passes |
|---|---:|---:|---:|
| Conversation credit | 6.863 | 1.644 | 20 / 20 / 20 |
| Unpacked turn credit | 6.794 | 1.648 | 20 / 20 / 20 |
| Packed turn credit | 4.996 | 2.725 | 4 / 4 / 4 |

The two unpacked timings differed by 1%, within the observed timing variation. Packing saved 27.2% against the conversation-credit baseline and added 1.08 GiB in peak allocation. The two turn-level paths agreed within 2.4 × 10⁻¹¹ on mean loss and 5.4 × 10⁻⁹ on individual gradient entries. These are proxy measurements on the RTX 3060 Ti. The four-minute reference update would project to approximately 175 seconds with the same relative savings.

**Earlier local benchmark.** The 160 archived dialogues from 019 were retokenized using the current prompt, the cached MedGemma tokenizer and the saved replies, with a 112-token completion limit. The mean number of sequence positions per conversation fell from 6,875 to 3,825. These are reconstructed inputs, since the archive saved text and no original token IDs. Dense attention still covers a larger square matrix, so token savings alone overestimate the speedup.

The following measurements include the reference pass, policy pass and backward computation. Tests used a local RTX 3060 Ti, PyTorch 2.10.0, Transformers 4.57.6, PEFT 0.18.1, random six-layer Gemma 3 models with NF4 projections, FP32 compute, a 262,208-token vocabulary, rank-8 LoRA and gradient checkpointing. Each pair used identical inputs and weights, with one warm-up per mode and alternating execution order. No optimizer step was taken. The local cache contains the tokenizer and configuration but lacks the full MedGemma weights.

| Hidden size | Conversations | Per-turn update | Packed update | Time saved | Peak allocated VRAM |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 8 | 1.635 s | 1.296 s | 20.8% | 1.68 → 2.71 GiB |
| 2,560 | 4 | 6.024 s | 4.147 s | 31.2% | 3.77 → 4.65 GiB |

The wider test used the first four conversations of 019 and the smaller test used conversations 1–4, 45, 56, 71 and 100. The wider test's maximum absolute log-probability difference on the first conversation was 0.000028. The largest absolute gradient difference across its four conversations was 0.000000016. A separate small-model check covered non-unit ratios, clipping, nonzero KL, different positive and negative turn advantages and gradient agreement. Changing the final branch did not affect earlier branches.

At four minutes for updates in a 13-minute group, applying the measured 21–31% savings to the update alone would save about 50–75 seconds. This is a projection. The full 34-layer MedGemma on a Kaggle T4 has different throughput and memory limits.

**Activation.** Set PACKED_UPDATE = True in the notebook or use --packed-update. The default is off. Packing requires Gemma 3 with causal SDPA, deterministic single-epoch updates and one summary per optimizer step. Unsupported inputs use per-turn processing. If the packed update runs out of GPU memory, the loop clears partial gradients and retries the original group per turn without truncating the prompts. The per-group log reports packed_conversations, normally four when active. The run summary totals this field.

Sources · [Packed masks and scoring](educator_rl/grpo.py) · [Optimizer](educator_rl/train.py) · [Notebook](rl_educator_grpo_training.ipynb)

## Reproducing and extending the record

The tables use the completed local outputs under [output](output/). R, S, length E, words per turn and FKGL are means of per-summary group metrics. Question percentages pool graded items, including E. Safety percentages use dialogues. Training time sums logged group seconds and excludes queue time, model downloads, startup and separate validation. Through 020, the training chain covers 445 distinct summaries and 444 optimizer updates. The final saved state confirms the next zero-based index is 452.

For another run, retain the successful output's final adapter, optimizer state, training state and run settings. Use a fresh run ID and the previous successful run as the Kaggle input. The code checks the split fingerprint and resumes at the stored index. Keep the new output under the same local folder structure. Run the following from the repository root to regenerate all reports and update the marked results section.

```bash
python3 update_rl_records.py
```

The updater checks manifest order, group sizes, scored choices, weighted exam scores, reward overrides, CSV means and optimizer counts. It compares all rendered transcript messages and questions with the original history. It preserves the prose outside the results markers. Record the reasoning for new decisions in this file and in the run's change note. Each report also has an independent versioned Python generator in its logs directory.

| Artifact | Use |
|---|---|
| run_settings.json and training_changes.json | Effective parameters, rule versions, parent checkpoint, code revision and decision notes. |
| logs/corpus_manifest.json | Document order, source identifiers, quiz signatures and seeds. |
| logs/episodes_history.jsonl or episodes_history.json | Individual messages, memory updates, answers, rewards, advantages and safety events. From 021, turn_credit records the snapshot source, answer letters, score, score change, increment, remaining return and applied advantage. |
| summary.json and grpo_metrics.json | The turn-credit summary records the blend, group counts, replay time, exam count and logical calls. Per-group metrics distinguish blended, safety fallback and skipped groups. The original patient_calls count covers the ordinary rollout. |
| logs/rl_metrics_log.csv and summary.json | Group-level metrics and run aggregates. |
| patient_check.json | Patient controls using simple taught and missing details. |
| validation_before.json and validation_after.json | Paired development results when validation was enabled. |
| final_adapter/training_state.json | Continuation index and cumulative optimizer steps. |

**Monitoring change.** Starting with 021, the training process omits GPU sampling, peak VRAM fields and the separate GPU report. Earlier records retain their historical measurements. The repeated bitsandbytes warning about _check_is_size is filtered by its module, category and message. The model still runs on the configured devices.

A report audit found that 012 and 014 stored line-delimited JSON with a .json extension. The old viewer read only .jsonl and showed metrics without conversations. Run 013 lacked a report. Viewer v2.0 reads both formats, and the regenerated reports include the stored transcripts. The audit did not change the training data or rewards.
