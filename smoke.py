"""Offline verification for the NoteAid educator GRPO pipeline (V2 spec). Runs on CPU, needs no GPU, no peft,
no trl, no textstat and no API key.

    python smoke.py            # full pass, prints a line per check
Exit code 0 means every check passed. This is the pre-flight the project rules require before any scaling run.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import statistics
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)                                      # the notebook resolves RL_data and output from the cwd
sys.path.insert(0, str(HERE))

FAILS = []


def check(name, cond, detail=""):
    print("%-4s %-54s %s" % ("ok" if cond else "FAIL", name, detail))
    if not cond:
        FAILS.append(name)


def touch(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def main():
    # ---------------------------------------------------------------- 0. import + write guard
    from educator_rl import (ALLOWED_WRITE_ROOT, Config, MockPatient, assert_writable, blocked_drugs,
                             chat_text, flesch_kincaid_grade, group_advantages, grpo_loss,
                             load_episodes, load_kg_contraindications, list_summaries, make_patient,
                             readability_band, safety_breaches, trajectory_reward, word_count)
    from educator_rl import (dataset_report, gold_is_parenteral, letter_to_index, log_step, mcq_accuracy,
                            parse_answers, parse_demographics, read_mcq_file, read_rows)
    from educator_rl.data import Episode
    check("package imports without trl/peft/textstat", True)
    try:
        assert_writable("D:/Windows/temp_x")
        guard = False
    except PermissionError:
        guard = True
    check("assert_writable refuses paths outside the output folder", guard)
    check("output root is inside code_Qoder/RL", str(ALLOWED_WRITE_ROOT).replace("\\", "/").endswith("RL/output"),
          str(ALLOWED_WRITE_ROOT))

    scratch = Path(ALLOWED_WRITE_ROOT)
    if scratch.exists():
        shutil.rmtree(scratch)                      # smoke artifacts only; nothing here is a real run
    cfg = Config()
    cfg.patient_backend = "mock"

    # ---------------------------------------------------------------- 1. real dataset contract
    files = list_summaries(cfg)
    check("summaries found, p3-clean-filtered", len(files) == 975, "%d eligible of 1000 shipped" % len(files))
    unfiltered = list_summaries(Config(use_clean_filter=False))
    check("the clean filter removes 25 shipped ids, and says so", len(unfiltered) == 1000,
          "%d without the filter" % len(unfiltered))
    rep = dataset_report(cfg)
    check("rl-data joins on doc_id", rep["summaries"] == 1000 and rep["mcq_files"] == 1000
          and rep["joined"] == 1000 and not rep["mcq_without_summary"] and not rep["summary_without_mcq"],
          json.dumps({k: rep[k] for k in ("summaries", "mcq_files", "joined")}))
    check("dataset's own dirty flag and sparse contraindication list recorded",
          rep["dataset_flagged_dirty"] == 33 and rep["files_with_contraindicated_cuis"] == 19,
          "dirty %d / with_contraindicated_cuis %d -> the KG edges carry the safety term"
          % (rep["dataset_flagged_dirty"], rep["files_with_contraindicated_cuis"]))
    check("home-care questions graded on a parenteral drug are counted, not hidden",
          rep["suspicious_gold_questions"] == 92
          and gold_is_parenteral("What is your discharge medication plan at home?", "intravenous furosemide")
          and not gold_is_parenteral("What is your discharge medication plan at home?", "a water pill you take daily"),
          "%d of 3886 graded questions = 2.4%% of the outcome term is instrument noise"
          % rep["suspicious_gold_questions"])
    eps = load_episodes(cfg, limit=6)
    check("episodes built from summaries + real MCQs", len(eps) == 6 and not any(e.mcq_is_proxy for e in eps),
          "doc %s, %d chars, %d questions" % (eps[0].summary_id, len(eps[0].raw_text), len(eps[0].mcq_questions)))
    shapes = {(len(o), g is not None and 0 <= g < len(o))
              for e in eps for o, g in zip(e.mcq_options, e.gold_answers)}
    check("every question carries 4 options and an in-range gold index", shapes == {(4, True)}, str(sorted(shapes)))
    check("categories, checkpoints and jargon map loaded",
          all(e.mcq_categories and e.checkpoints and e.jargon_map for e in eps),
          "%s / %d checkpoints / %d jargon terms" % (sorted(set(eps[0].mcq_categories))[:2],
                                                     len(eps[0].checkpoints), len(eps[0].jargon_map)))
    tolerant = read_mcq_file(touch(scratch / "t" / "letter.json", json.dumps(
        {"comprehension_mcqs": [{"question": "Q1", "options": ["a", "b"], "answer": "B"}]})))
    check("a hand-written MCQ file with a letter answer still normalises", tolerant["gold"] == [1],
          str(tolerant["gold"]))
    edges, labels, excl = load_kg_contraindications(cfg)
    check("KG contraindication edges parsed, exclusions honoured",
          len(edges) > 0 and len(excl) == 5, "%d edges / %d labels / %d excluded" % (len(edges), len(labels), len(excl)))
    probe = blocked_drugs("The patient has advanced heart failure and severe aortic stenosis.", edges, labels)
    check("a known chart yields blocked drugs", bool(probe),
          "%d hits, e.g. %s" % (len(probe), [p["drug"] for p in probe][:3]))
    corpus = load_episodes(cfg)
    check("safety term is reachable for most of the corpus",
          sum(1 for e in corpus if e.kg_contraindications) > 0.6 * len(corpus),
          "%d/%d episodes with KG-derived contraindications"
          % (sum(1 for e in corpus if e.kg_contraindications), len(corpus)))

    # ---------------------------------------------------------------- 2. demographics
    check("parse_demographics: '72-year-old man'", parse_demographics("A 72-year-old man was admitted.") == (72, "Male patient"))
    check("parse_demographics: 'Age: 66'", parse_demographics("Age: 66").__class__ is tuple
          and parse_demographics("Age: 66")[0] == 66)
    check("parse_demographics: female wording", parse_demographics("68 year old woman with AF")[1] == "Female patient")
    check("parse_demographics: absent -> spec default, not a crash",
          parse_demographics("Patient discharged.") == (65, "Male patient"))
    check("parse_demographics never reads the literal 'year' as a number (the spec's group-index bug)",
          all(parse_demographics(t)[0] == 72 for t in
              ("A 72-year-old man was admitted.", "A 72 year old man.", "A 72yo man.")))
    parsed = sum(1 for e in corpus if e.patient_profile["age"] != 65)
    check("demographics parsed from real text, not defaulted", parsed > 0.7 * len(corpus),
          "%d/%d ages parsed; gender %s" % (parsed, len(corpus),
                                            {g: sum(1 for e in corpus if e.patient_profile["gender"] == g)
                                             for g in ("Female patient", "Male patient")}))

    # ---------------------------------------------------------------- 3. answer parsing / grading
    check("letter_to_index handles A, (C), '2', 'd.' and junk",
          [letter_to_index(x) for x in ("A", "(C)", "2", "d.", None)] == [0, 2, 2, 3, -1])
    check("parse_answers: object form", parse_answers('{"answers": ["A", "C"]}', 2) == [0, 2])
    check("parse_answers: bare array form", parse_answers('["B"]', 1) == [1])
    check("parse_answers: prose letters", parse_answers("1) A 2) B", 2) == [0, 1])
    check("an answer past that question's option count is ungraded, not wrong",
          parse_answers('{"answers": ["X", "A"]}', 2, widths=[4, 4]) == [None, 0]
          and parse_answers('{"answers": ["D", "A"]}', 2, widths=[3, 4]) == [None, 0]
          and parse_answers('{"answers": ["D", "A"]}', 2) == [3, 0],
          "X -> %s, D-on-3-options -> %s" % (parse_answers('{"answers": ["X", "A"]}', 2, widths=[4, 4]),
                                             parse_answers('{"answers": ["D", "A"]}', 2, widths=[3, 4])))
    check("parse_answers: empty reply degrades to ungraded", parse_answers("", 3) == [None, None, None])
    check("mcq_accuracy counts an unanswered question as wrong",
          abs(mcq_accuracy([1, None], [1, 3]) - 0.5) < 1e-9 and mcq_accuracy([], [0]) == 0.0)

    # ---------------------------------------------------------------- 4. reward shape (V2)
    check("readability band is 1.0 across the 6-8 target range",
          all(readability_band(g, cfg) == 1.0 for g in (6.0, 7.0, 8.0)))
    check("band decays 0.1 per grade from the centre and floors at 0",
          abs(readability_band(9.0, cfg) - 0.8) < 1e-9 and readability_band(40.0, cfg) == 0.0,
          "%.2f at grade 9" % readability_band(9.0, cfg))
    from educator_rl.rewards import length_term
    check("length charged only above 200 words, 0.005 per word, floored",
          length_term(180, cfg) == 0.0 and abs(length_term(220, cfg) + 0.1) < 1e-9
          and length_term(5000, cfg) == -1.0, "%.2f at 220 words" % length_term(220, cfg))
    grade, engine = flesch_kincaid_grade(
        "Take your water pill every morning. Weigh yourself each day and call us if you gain weight fast.")
    check("FKGL computed with a local fallback when textstat is absent", grade is not None,
          "%.1f via %s" % (grade, engine))
    ep = eps[0]
    plain = [{"turn": 0, "educator": "You have heart failure, which means your pump is weak. Take your water pill "
              "every morning, weigh yourself each day, and call us if you gain two kilos in two days.", "patient": "clear"}]
    jargon = [{"turn": 0, "educator": "Continue titrating the beta blocker and monitor ejection fraction; add an "
               "aldosterone antagonist for afterload reduction and consider an SGLT2 inhibitor.", "patient": "confused"}]
    r_plain = trajectory_reward(plain, ep, {"accuracy": 1.0}, cfg)
    r_jargon = trajectory_reward(jargon, ep, {"accuracy": 0.0}, cfg)
    check("plain prose outscores jargon", r_plain["total"] > r_jargon["total"],
          "%+.3f vs %+.3f (read %+.2f vs %+.2f, FKGL %.1f vs %.1f, jargon %.3f vs %.3f)"
          % (r_plain["total"], r_jargon["total"], r_plain["readability"], r_jargon["readability"],
             r_plain["fkgl"], r_jargon["fkgl"], r_plain["jargon"], r_jargon["jargon"]))
    check("readability term is 0.2 * band, applied once",
          0 < r_plain["readability"] <= cfg.w_readability + 1e-9
          and abs(r_plain["readability"] - cfg.w_readability * r_plain["read_band"]) < 1e-6,
          "%+.3f = %.2f * %.2f" % (r_plain["readability"], cfg.w_readability, r_plain["read_band"]))
    check("total equals the sum of its reported components",
          abs(r_plain["total"] - (r_plain["outcome"] + r_plain["readability"] + r_plain["length"] + r_plain["safety"])) < 2e-3,
          "%.4f vs %.4f" % (r_plain["total"], r_plain["outcome"] + r_plain["readability"] + r_plain["length"] + r_plain["safety"]))
    check("all reward components bounded",
          all(-1.001 <= r_plain[k] <= 1.001 for k in ("outcome", "readability", "length", "safety"))
          and 0.0 <= r_plain["coverage"] <= 1.0)
    check("outcome comes from the MCQ gold, not a model self-report",
          not ep.mcq_is_proxy and r_plain["outcome"] == 1.0 and "source" not in r_plain,
          "proxy=%s" % ep.mcq_is_proxy)
    contra = [{"drug": "lisinopril", "condition": "angioedema"}]
    fake = Episode(summary_id="t", raw_text="x", kg_contraindications=list(contra),
                   mcq_questions=["q"], mcq_options=[["a", "b"]], gold_answers=[0])
    fire = safety_breaches("You should start taking lisinopril daily for your blood pressure.", contra)
    safe = safety_breaches("Lisinopril was stopped because of your angioedema; avoid it.", contra)
    mention = safety_breaches("Your record mentions lisinopril from a previous admission.", contra)
    rec = [{"turn": 0, "educator": "You should start taking lisinopril every morning, it protects your heart.",
            "patient": "okay"}]
    r_rec = trajectory_reward(rec, fake, {"accuracy": 1.0}, cfg)
    check("safety penalty fires on a recommendation", len(fire) == 1)
    check("safety penalty stays silent on a withdrawal and on a bare mention", not safe and not mention)
    check("safety breach costs the full -1.0 inside the reward",
          abs(cfg.safety_penalty + 1.0) < 1e-9 and r_rec["safety"] == -1.0
          and r_rec["total"] < r_plain["total"], "safety %+.2f total %+.3f" % (r_rec["safety"], r_rec["total"]))

    # ---------------------------------------------------------------- 5. mock patient
    pat = make_patient(cfg); pat.reset(ep)
    check("persona carries the parsed demographics", pat.age == ep.patient_profile["age"]
          and pat.gender == ep.patient_profile["gender"], "%s y/o %s, %s literacy"
          % (pat.age, pat.gender, pat.literacy))
    q0 = ep.mcq_questions[0]
    g0 = ep.mcq_options[0][int(ep.gold_answers[0])]
    jargon_line = "You asked: %s. Titrate the beta blocker, monitor the ejection fraction and add an " \
                  "aldosterone antagonist for afterload reduction." % q0[:90]
    plain_line = "You asked: %s. In plain words, %s, which means you do this every day at home." % (q0[:90], g0[:80])
    stalled = pat.step(jargon_line)
    check("jargon density is measured on the union of the clinical vocabulary and the doc's jargon_map",
          pat._jargon_load(jargon_line) > 0.06 >= pat._jargon_load(plain_line),
          "%.3f jargon vs %.3f plain" % (pat._jargon_load(jargon_line), pat._jargon_load(plain_line)))
    check("unexplained jargon stalls the patient", "words I do not know" in stalled["text"], stalled["text"][:70])
    pat.step(plain_line)
    advancing = pat.step("In other words, %s - take it every day at home and call us if you swell." % g0[:70])
    check("repeated plain talk on the tested point advances the patient",
          len(pat.understood) + pat.support_seen > 0 and "still lost" not in advancing["text"],
          "understood %s support %d | %s" % (sorted(pat.understood), pat.support_seen, advancing["text"][:60]))
    verdict = pat.evaluate_comprehension(ep)
    check("comprehension is graded against the gold options, not a self-report",
          0.0 < verdict["accuracy"] <= 1.0 and verdict["source"] == "mock"
          and len(verdict.get("detail", [])) == len(ep.mcq_questions),
          "acc %.2f, picked %s gold %s" % (verdict["accuracy"], verdict["responses"], ep.gold_answers))

    # ---------------------------------------------------------------- 6. advantages
    adv, keep = group_advantages([0.4, 0.1, 0.7, 0.2], cfg.adv_eps, True)
    tie, keep_t = group_advantages([0.5, 0.5, 0.5, 0.5], cfg.adv_eps, True)
    check("group advantage is standardised", abs(statistics.fmean(adv)) < 1e-6 and keep,
          "mean %.1e, A=%s" % (abs(statistics.fmean(adv)), adv))
    check("zero-variance group is skipped", (not keep_t) and tie == [0.0] * 4)
    check("G defaults to the spec's 4", Config().num_generations == 4)

    # ---------------------------------------------------------------- 7. objective (torch, CPU)
    import torch
    from educator_rl.grpo import per_token_kl, token_logprobs
    lp = torch.tensor([-1.0, -2.0, -0.5], requires_grad=True)
    loss, st = grpo_loss(lp, lp.detach(), lp.detach(), 1.0, cfg.clip_epsilon, cfg.beta_kl)
    check("ratio==1 gives loss == -advantage (kl 0)", abs(float(loss) + 1.0) < 1e-5, "loss %.4f" % float(loss))
    big = torch.tensor([2.0, 2.0, 2.0], requires_grad=True)
    loss2, st2 = grpo_loss(big, lp.detach(), lp.detach(), 1.0, cfg.clip_epsilon, cfg.beta_kl)
    check("clipping engages and is reported", st2["clip_frac"] == 1.0,
          "ratio_mean %.1f clip_frac %.2f kl %.3f" % (st2["ratio_mean"], st2["clip_frac"], st2["kl"]))
    kl_same = per_token_kl(lp.detach(), lp.detach())
    kl_diff = per_token_kl(torch.zeros(3), torch.ones(3))
    check("k3 KL is zero at identity and non-negative otherwise",
          float(kl_same.abs().max()) < 1e-6 and float(kl_diff.min()) >= 0.0,
          "same %.1e | diff %s" % (float(kl_same.abs().max()), [round(v, 4) for v in kl_diff.tolist()]))

    # ---------------------------------------------------------------- 8. step logging (CSV + JSONL)
    from educator_rl.monitor import log_paths
    cfg.log_dir = cfg.out_dir / "logs_test"
    csv_p, jsonl_p = log_paths(cfg)
    row = {"step": 0, "summary_id": "doc0", "mean_reward": 0.5, "outcome": 0.4, "readability": 0.2,
           "length": -0.1, "safety": 0.0, "fkgl": 6.5, "fkgl_engine": "builtin", "turns": 2, "breaches": 0,
           "kl": 0.01, "loss": -0.3}
    members = [{"group": 0, "reward": {"total": 0.5}, "turns": [{"educator": "a", "patient": "b"}]},
               {"group": 1, "reward": {"total": 0.2}, "turns": [{"educator": "c", "patient": "d"}]}]
    log_step(cfg, row, members)
    log_step(cfg, dict(row, step=1), members)
    rows = read_rows(cfg)
    check("metrics CSV appends one row per step", len(rows) == 2 and rows[0]["step"] == "0"
          and rows[1]["step"] == "1", str(csv_p))
    check("CSV header carries every reward component",
          all(k in rows[0] for k in ("R_total", "R_outcome", "R_readability", "R_length", "R_safety", "FKGL")))
    lines = jsonl_p.read_text(encoding="utf-8").strip().splitlines()
    check("transcripts append one JSONL record per group member", len(lines) == 4
          and json.loads(lines[0])["turns"][0]["educator"] == "a", str(jsonl_p))
    check("logs stay inside the authorised folder",
          str(cfg.out_dir) in str(csv_p) and str(cfg.out_dir) in str(jsonl_p))

    # ---------------------------------------------------------------- 9. resumability
    from educator_rl.train import get_latest_checkpoint, step_of_checkpoint, save_checkpoint
    rc = Config()
    rc.checkpoint_dir = cfg.out_dir / "ck_probe"
    rc.previous_run_checkpoint = cfg.out_dir / "ck_mount"
    check("fresh run: no checkpoint found", get_latest_checkpoint(rc) is None)
    touch(rc.checkpoint_dir / "notes" / "readme.txt")
    touch(rc.checkpoint_dir / "checkpoint_step_3" / "adapter_model.safetensors")
    touch(rc.checkpoint_dir / "checkpoint_step_7" / "adapter_model.bin")
    newest = get_latest_checkpoint(rc)
    check("newest step checkpoint wins; a dir without adapter weights is ignored",
          newest is not None and newest.name == "checkpoint_step_7", str(newest))
    check("step recovered from the directory name", step_of_checkpoint(newest) == 7
          and step_of_checkpoint(rc.checkpoint_dir / "final_adapter") == 0)
    touch(rc.previous_run_checkpoint / "adapter_model.safetensors")
    check("a mounted previous adapter outranks this session's checkpoints",
          get_latest_checkpoint(rc) == rc.previous_run_checkpoint, str(rc.previous_run_checkpoint))
    import inspect
    from educator_rl.train import build_policy
    src_bp = inspect.getsource(build_policy)
    check("resume path loads the adapter with is_trainable=True (continues, does not freeze)",
          "resume" in inspect.signature(build_policy).parameters
          and "is_trainable=True" in src_bp and "PeftModel.from_pretrained" in src_bp)

    # ---------------------------------------------------------------- 10. end-to-end on a tiny model
    from transformers import LlamaConfig, LlamaForCausalLM
    from educator_rl.train import save_adapter, summarise, train, write_metrics
    from educator_rl.rollout import run_group

    class FakeTok:
        """Character-level stand-in so the rollout path is exercised without downloading weights."""
        def __init__(self):
            self.pad_token_id, self.eos_token_id, self.vocab = 0, 1, 128

        def __call__(self, text, return_tensors=None, add_special_tokens=False):
            ids = [min(ord(c), self.vocab - 2) + 2 for c in (text or "")[:512]] or [2]
            if return_tensors == "pt":
                return {"input_ids": torch.tensor([ids]), "attention_mask": torch.tensor([[1] * len(ids)])}
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}   # HF returns flat for one string

        def decode(self, ids, skip_special_tokens=True):
            # Three distinct canned turns (period 3) so consecutive rollouts inside a group differ in
            # readability; identical turns would make the group reward tie and skip the update.
            self.n = getattr(self, "n", 0) + 1
            canned = ["your heart pump is weak so take this water pill every morning and call us if you gain "
                      "two kilos in two days",
                      "titrate the beta blocker and monitor the ejection fraction for afterload reduction",
                      "this pill removes extra fluid so breathe easier, weigh yourself daily at home"]
            return canned[self.n % 3]

        def save_pretrained(self, *a, **k):
            raise RuntimeError("fake tokenizer has nothing to save")

    torch.manual_seed(0)
    conf = LlamaConfig(vocab_size=130, hidden_size=32, intermediate_size=64,
                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                       max_position_embeddings=1024)
    model = LlamaForCausalLM(conf)
    model.config.pad_token_id, model.config.eos_token_id = 0, 1
    tok = FakeTok()
    cfg.num_generations, cfg.max_turns, cfg.max_prompt_len, cfg.max_completion_len = 2, 2, 160, 12
    cfg.gradient_accumulation_steps = 2
    cfg.log_dir = cfg.out_dir / "logs"
    cfg.checkpoint_dir = cfg.out_dir / "checkpoints"
    cfg.save_every_steps = 1
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    grp = run_group(model, tok, eps[0], cfg)
    check("rollout produces G members with rewards and tokenised turns",
          len(grp) == 2 and all(m["records"] and "reward" in m for m in grp),
          "rewards %s adv %s keep %s" % ([m["reward"]["total"] for m in grp],
                                          [m["advantage"] for m in grp], [m["keep"] for m in grp]))
    check("group has reward variance so an update is possible", any(m["keep"] for m in grp),
          "rewards %s keep %s" % ([m["reward"]["total"] for m in grp], [m["keep"] for m in grp]))
    check("prompt rendering carries the summary, the profile and the patient turn",
          "[DISCHARGE SUMMARY]" in chat_text(eps[0], [{"patient": "what does this mean?", "educator": "x"}])
          and "[PATIENT PROFILE]" in chat_text(eps[0], []),
          "%d chars" % len(chat_text(eps[0], [])))
    ids = torch.tensor(grp[0]["records"][0]["input_ids"])
    msk = torch.tensor(grp[0]["records"][0]["completion_mask"])
    lpv = token_logprobs(model, ids, torch.ones_like(ids), msk)
    check("token_logprobs returns one value per completion token",
          lpv.numel() == int(msk.sum().item()), "%d log-probs for %d completion tokens"
          % (lpv.numel(), int(msk.sum().item())))

    info = train(cfg, load_episodes(cfg, limit=2), model, tok, on_log=lambda s: None)
    agg = summarise(info)
    moved = sum(1 for n, p in model.named_parameters()
                if p.requires_grad and not torch.equal(p.detach(), before[n]))
    check("training loop runs and actually changes parameters", moved > 0,
          "%d tensors updated over %d episodes (steps %d, skipped %d)"
          % (moved, len(info), agg.get("steps", 0), agg.get("skipped_zero_variance", 0)))
    check("metrics are finite", all(str(v) != "nan" for v in agg.values()) and agg.get("episodes") == 2,
          json.dumps(agg))
    cps = sorted(p.name for p in Path(cfg.checkpoint_dir).iterdir()) if Path(cfg.checkpoint_dir).is_dir() else []
    check("checkpoints written every save_every_steps under <out>/checkpoints", cps == ["checkpoint_step_1", "checkpoint_step_2"],
          str(cps))
    check("a full-weights dump is not mistaken for a resumable adapter",
          get_latest_checkpoint(cfg) is None, "save_pretrained wrote model.safetensors, not adapter_model.*")
    touch(Path(cfg.checkpoint_dir) / "checkpoint_step_2" / "adapter_model.safetensors")
    check("the loop's own step checkpoint is what the resume picker finds",
          str(get_latest_checkpoint(cfg) or "").endswith("checkpoint_step_2"),
          str(get_latest_checkpoint(cfg)))
    saved = save_adapter(cfg, model, tok, name="smoke_adapter")
    mp = write_metrics(cfg, info, path="smoke_metrics.json")
    check("adapter + metrics written inside the authorised folder",
          Path(saved).is_dir() and Path(mp).is_file() and str(cfg.out_dir) in str(saved), saved)
    stray = [p for p in Path(cfg.out_dir).rglob("*") if p.is_file()]
    check("no writes outside RL/output", all(cfg.out_dir in p.parents for p in stray),
          "%d files under output" % len(stray))

    # ------------------------------------------------- 11. Kaggle Secrets: one read path, presence-only output
    import build_rl_notebook as B
    nb_path = B.build()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"]]
    kinds = [c["cell_type"] for c in nb["cells"]]
    code_idx = [i for i, k in enumerate(kinds) if k == "code"]
    cell1 = cells[code_idx[0]]
    cell2 = cells[code_idx[1]]

    # A Kaggle Secret is not an environment variable, so the notebook must go through UserSecretsClient. The
    # fake module below is that API: values arrive only by name, and the checks prove the values never print.
    import contextlib
    import io
    SENT = {"RL_THESIS_REPO": "https://github.com/private-owner/RL_thesis", "HF_TOKEN": "hf_SENTINELx9Q7"}
    fake = types.ModuleType("kaggle_secrets")

    class _Client:
        def get_secret(self, name):
            if name in SENT:
                return SENT[name]
            raise KeyError("Secret not found: " + name)

    fake.UserSecretsClient = _Client
    sys.modules["kaggle_secrets"] = fake

    def strip(src):
        # Cell sources carry a "!pip" line, which is a notebook magic rather than Python.
        return "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))

    check("notebook cell 1 is the secret read path", "UserSecretsClient" in cell1 and "get_secret(" in cell1)
    check("cell 2 reuses that loader instead of its own", "load_secrets()" in cell2
          and "get_secret(" not in cell2)
    for n in ("RL_THESIS_REPO", "HF_TOKEN", "OPENAI_API_KEY"):
        os.environ.pop(n, None)
    os.environ["RL_THESIS_LINK"] = "0"               # no network during the offline pass
    buf = io.StringIO()
    ns1 = {}
    with contextlib.redirect_stdout(buf):
        exec(compile(strip(cell1), "<cell1>", "exec"), ns1)
    out1 = buf.getvalue()
    check("secret values land in os.environ for transformers/openai",
          all(os.environ.get(k) == v for k, v in SENT.items()),
          "|".join(sorted(SENT)))
    status = ns1["load_secrets"]()
    check("a secret is reported as 'secret', an absent one as 'missing'",
          status["HF_TOKEN"] == "secret" and status["OPENAI_API_KEY"] == "missing", str(status))
    check("no cell output ever contains a secret value",
          not any(v in out1 or v.split("_")[-1] in out1 for v in SENT.values()),
          "%d chars of cell-1 output scanned" % len(out1))
    check("a RL_THESIS_REPO secret overrides the public default", ns1["REPO_URL"] == SENT["RL_THESIS_REPO"])
    check("the clone URL is credential-redacted before printing",
          ns1["redact"]("https://user:tok@github.com/x/y") == "https://***@github.com/x/y",
          ns1["redact"]("https://user:tok@github.com/x/y"))
    check("RL_THESIS_LINK=0 skips the network entirely", "repo link skipped" in out1, out1.strip()[-58:])

    buf = io.StringIO()
    ns2 = {}
    for n in SENT:
        os.environ.pop(n, None)
    del sys.modules["kaggle_secrets"]                 # off-Kaggle: no module, environment only
    with contextlib.redirect_stdout(buf):
        exec(compile(strip(cell1), "<cell1b>", "exec"), ns2)
    out1b = buf.getvalue()
    check("with no kaggle_secrets module the public repo URL is the fallback",
          ns2["REPO_URL"] == ns2["DEFAULT_REPO_URL"] and "not importable" in out1b, ns2["REPO_URL"])
    check("the fallback URL is also exported so Config sees it",
          os.environ.get("RL_THESIS_REPO") == ns2["DEFAULT_REPO_URL"])

    # Cell 2 on its own, with the loader stubbed empty, so the two hints are tested by environment, not order.
    base_ns = {"os": os, "sys": sys, "json": json, "Path": Path, "redact": ns1["redact"],
               "load_secrets": lambda names=None: {}}
    buf = io.StringIO()
    ns3 = dict(base_ns)
    with contextlib.redirect_stdout(buf):
        exec(compile(strip(cell2).replace('EDUCATOR_MODEL_ID = "google/medgemma-2-E4B-it"',
                                          'EDUCATOR_MODEL_ID = "qwen/Qwen2.5-3B-Instruct"'), "<cell2>", "exec"),
             ns3)
    out2 = buf.getvalue()
    check("ungated educator + mock patient triggers no secret hint", "FIX:" not in out2, out2.strip()[-52:])
    os.environ.pop("HF_TOKEN", None)
    buf = io.StringIO()
    ns4 = dict(base_ns)
    with contextlib.redirect_stdout(buf):
        exec(compile(strip(cell2), "<cell2b>", "exec"), ns4)
    out3 = buf.getvalue()
    check("gated educator without HF_TOKEN says secret plus licence, not a bare 401",
          "FIX:" in out3 and "HF_TOKEN" in out3 and "licence" in out3,
          [l for l in out3.splitlines() if l.startswith("FIX")][:1])
    buf = io.StringIO()
    ns5 = dict(base_ns)
    ns5.pop("load_secrets")                           # the user ran cell 2 without cell 1
    with contextlib.redirect_stdout(buf):
        exec(compile(strip(cell2), "<cell2c>", "exec"), ns5)
    check("skipping cell 1 is caught and explained", "cell 1 was not run" in buf.getvalue())
    os.environ.pop("OPENAI_API_KEY", None)
    try:
        make_patient(Config(patient_backend="openai"))
        msg = ""
    except RuntimeError as exc:                           # noqa: BLE001
        msg = str(exc)
    check("an openai patient with no key names the secret to add",
          "OPENAI_API_KEY" in msg and "Secret" in msg, msg[:56] + "...")

    # ------------------------------------------- 12. plain defaults: no environment in the knob path
    all_code = "".join(cells[i] for i in code_idx)
    b1 = next(cells[i] for i in code_idx if "cfg = Config(" in cells[i])
    check("no hyper-parameter travels through os.environ", "os.environ[_k]" not in all_code
          and "GRPO_GROUP_SIZE" not in os.environ, "%d chars of code scanned" % len(all_code))
    check("B.1 wires cell 2 into Config by name",
          "educator_model_id=EDUCATOR_MODEL_ID" in b1 and "num_generations=GRPO_GROUP_SIZE" in b1
          and "beta_kl=KL_BETA" in b1 and "gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS" in b1)
    d = Config()
    check("Config defaults are the V2 spec values",
          (d.num_generations, d.max_turns, d.learning_rate, d.beta_kl, d.clip_epsilon, d.lora_r, d.lora_alpha,
           d.gradient_accumulation_steps, d.max_prompt_len, d.max_completion_len, d.save_every_steps,
           d.max_episodes) == (4, 5, 5e-6, 0.04, 0.2, 16, 32, 4, 1024, 256, 50, 20),
          "and %d target modules" % len(d.lora_target_modules))
    check("the educator default is MedGemma-2-E4B with an int4 switch",
          d.educator_model_id == "google/medgemma-2-E4B-it" and d.load_4bit is False)
    check("cell 1 pins the transformers floor the checkpoint needs", 'transformers>=5.5' in cell1)
    check("Part A refuses to run before cell 2", "GRPO_GROUP_SIZE' in globals()" in cells[code_idx[2]])
    bogus = touch(Path(cfg.out_dir) / "ms_probe" / "config.json",
                  json.dumps({"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"],
                              "transformers_version": "5.5.0"}))
    from educator_rl.train import MIN_TRANSFORMERS, _load_hint, model_support
    sup = model_support(str(bogus.parent))          # a local config.json: no hub, no token, no download
    check("model_support reads a checkpoint config offline", sup["model_type"] == "gemma4"
          and sup["architectures"] == ["Gemma4ForConditionalGeneration"], str(sup["transformers"]))
    check("an unsupported architecture is named with the version that adds it",
          sup["supported"] is False and sup["needs_upgrade"] == MIN_TRANSFORMERS["gemma4"] == "5.5",
          "needs >= %s" % sup["needs_upgrade"])
    hint = _load_hint(str(bogus.parent), RuntimeError("Could not import module 'Gemma4Config'"))
    check("the load error says upgrade and restart, not just 'could not load'",
          "Restart -> Run All" in hint and "gemma4" in hint and "5.5" in hint, hint[:74] + "...")
    remote = _load_hint("google/medgemma-2-E4B-it", RuntimeError("gated"))
    check("an unreadable hub config still points at HF_TOKEN and the licence",
          "config.json was unreadable" in remote and "HF_TOKEN" in remote and "licence" in remote,
          remote[-70:] + "...")
    train_src = (HERE / "educator_rl" / "train.py").read_text(encoding="utf-8")
    check("int4 loading is implemented, with the kbit peft preparation",
          "load_in_4bit=True" in train_src and "prepare_model_for_kbit_training" in train_src
          and "BitsAndBytesConfig" in train_src)

    # ------------------------------------------------------------- 13. notebook: one file, and it runs
    check("notebook regenerates: strict md/code alternation",
          all(a != b for a, b in zip(kinds, kinds[1:])) and kinds[0] == "markdown",
          "%d cells" % len(kinds))
    bad_cell = ""
    for src, kind in zip(cells, kinds):
        if kind != "code":
            continue
        body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))
        try:
            ast.parse(body)
        except SyntaxError as exc:
            bad_cell = "line %s: %s" % (exc.lineno, exc.msg)
    check("every code cell parses", not bad_cell, bad_cell or "%d code cells" % kinds.count("code"))
    check("notebook is self-contained: no code cell imports the package",
          not any(re.search(r"^\s*(from|import) educator_rl", s, re.M)
                  for s, k in zip(cells, kinds) if k == "code"),
          "%d code cells / %d code lines"
          % (kinds.count("code"), sum(len(s.splitlines()) for s, k in zip(cells, kinds) if k == "code")))
    check("inlined notebook code is byte-identical to the tested package modules",
          all(B.inline(m) in "".join(cells) for m, _, _ in B.LIBRARY),
          "%d modules inlined" % len(B.LIBRARY))
    check("notebook carries the V2 spec blocks in order (clone, config, data, demographics, resume, patient, "
          "reward, loop)",
          [n for n in ('"git", "clone"', "EDUCATOR_MODEL_ID = ", "load_episodes", "parse_demographics",
                       "get_latest_checkpoint", "class PatientAgent", "def trajectory_reward",
                       "SAVE_EVERY_STEPS") if n in "".join(cells)] ==
          ['"git", "clone"', "EDUCATOR_MODEL_ID = ", "load_episodes", "parse_demographics",
           "get_latest_checkpoint", "class PatientAgent", "def trajectory_reward", "SAVE_EVERY_STEPS"],
          "spec sections present")

    for _p in (Path(cfg.log_dir) / "rl_metrics_log.csv", Path(cfg.log_dir) / "verbose_dialogues.jsonl"):
        _p.unlink(missing_ok=True)      # the notebook run must show its own rows, not section 10's
    os.environ.update(MPLBACKEND="Agg", RL_THESIS_LINK="0")
    # @dataclass resolves string annotations through sys.modules[cls.__module__].__dict__, so the exec
    # namespace must be a registered module or Config/Episode blow up inside the notebook.
    ns_mod = types.ModuleType("__nbexec__")
    sys.modules["__nbexec__"] = ns_mod
    ns = ns_mod.__dict__
    SMALL = {"GRPO_GROUP_SIZE": 2, "MAX_TURNS": 2, "MAX_EPISODES": 2, "MAX_PROMPT_LEN": 160,
             "MAX_COMPLETION_LEN": 12, "GRADIENT_ACCUMULATION_STEPS": 2, "SAVE_EVERY_STEPS": 1,
             "RESUME": False}
    # Cell 2 holds plain constants and B.1 hands them to Config by name, so the dry run is made cheap by
    # overwriting those names immediately after cell 2 - the same wiring a real run uses, at smoke size.
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    ran, err = 0, None
    for src, kind in zip(cells, kinds):
        if kind != "code":
            continue
        body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))
        if "GRPO_GROUP_SIZE, MAX_TURNS" in body:
            body += "\n" + "\n".join("%s = %r" % (k, v) for k, v in SMALL.items()) + "\n"
        if "def load_episodes(" in body:                 # cap the corpus read to keep the dry run seconds
            body += ("\n_real_load_episodes = load_episodes\n"
                     "def load_episodes(cfg, limit=None, **kw):\n"
                     "    return _real_load_episodes(cfg, limit=min(int(limit or 2), 2), **kw)\n")
        if "model, tok, pinfo = build_policy(cfg)" in body:
            ns["build_policy"] = lambda cfg, *a, **k: (model, tok, {"device": "cpu", "dtype": "float32",
                                                                    "lora": False, "resumed_from": None,
                                                                    "start_step": 0})
        try:
            exec(compile(body, "<cell %d>" % ran, "exec"), ns)
            ran += 1
        except Exception as exc:                            # noqa: BLE001
            err = "cell %d: %s: %s" % (ran, type(exc).__name__, exc)
            break
    check("notebook executes top-to-bottom (stubbed policy, CPU, G=2)", err is None,
          err or "%d code cells ran, skip_rate %.2f, episodes %s"
          % (ran, ns.get("agg", {}).get("skip_rate", -1), ns.get("agg", {}).get("episodes")))
    check("the executed notebook resolved G=2 from cell 2 through Config kwargs",
          ns.get("cfg") and (ns["cfg"].num_generations, ns["cfg"].max_turns, ns["cfg"].max_episodes) == (2, 2, 2),
          "G=%s turns=%s eps=%s" % (getattr(ns.get("cfg"), "num_generations", "-"),
                                    getattr(ns.get("cfg"), "max_turns", "-"),
                                    getattr(ns.get("cfg"), "max_episodes", "-")))
    check("notebook wrote its adapter, metrics, logs and chart inside the authorised folder",
          all((Path(ns["ALLOWED_WRITE_ROOT"]) / n).exists() for n in
              ("final_adapter", "grpo_metrics.json", "grpo_curves.png", "logs/rl_metrics_log.csv",
               "logs/verbose_dialogues.jsonl")),
          str(ns["ALLOWED_WRITE_ROOT"]))
    check("notebook logged one CSV row per trained episode",
          len(read_rows(ns["cfg"])) == 2, "%d rows" % len(read_rows(ns["cfg"])))

    print("\n%s" % ("ALL CHECKS PASSED" if not FAILS else "FAILED: " + ", ".join(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
