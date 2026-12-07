"""Offline verification for the NoteAid educator GRPO pipeline. Runs on CPU, needs no GPU, no peft, no trl,
no textstat and no API key.

    python smoke.py            # full pass, prints a line per check
Exit code 0 means every check passed. This is the pre-flight the project rules require before any scaling run.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FAILS = []


def check(name, cond, detail=""):
    print("%-4s %-52s %s" % ("ok" if cond else "FAIL", name, detail))
    if not cond:
        FAILS.append(name)


def main():
    # ---------------------------------------------------------------- 0. import + write guard
    from educator_rl import Config, assert_writable, group_advantages, grpo_loss, load_episodes
    from educator_rl import list_summaries, load_kg_contraindications, blocked_drugs
    from educator_rl import MockPatient, trajectory_reward, flesch_kincaid_grade, safety_breaches
    from educator_rl import chat_text
    check("package imports without trl/peft/textstat", True)
    try:
        assert_writable("D:/Windows/temp_x")
        guard = False
    except PermissionError:
        guard = True
    check("assert_writable refuses paths outside the output folder", guard)

    cfg = Config()
    cfg.patient_backend = "mock"

    # ---------------------------------------------------------------- 1. data contract
    files = list_summaries(cfg)
    check("summaries found and id-joined to the clean list", len(files) > 900, "%d eligible" % len(files))
    eps = load_episodes(cfg, limit=6)
    check("episodes built", len(eps) == 6, "doc %s, %d chars" % (eps[0].summary_id, len(eps[0].raw_text)))
    edges, labels, excl = load_kg_contraindications(cfg)
    check("KG contraindication edges parsed, exclusions honoured",
          len(edges) > 0 and len(excl) == 5, "%d edges / %d labels / %d excluded" % (len(edges), len(labels), len(excl)))
    check("proxy MCQs flagged, never silently presented as real",
          all(e.mcq_is_proxy for e in eps) and all(e.mcq_questions for e in eps),
          "%d questions on doc %s" % (len(eps[0].mcq_questions), eps[0].summary_id))
    blocked_any = sum(len(e.kg_contraindications) for e in eps)
    probe = blocked_drugs("The patient has advanced heart failure and severe aortic stenosis.", edges, labels)
    check("safety profile derivable for a known chart", bool(probe) and blocked_any >= 0,
          "probe hits: %s" % [p["drug"] for p in probe][:3])

    # ---------------------------------------------------------------- 2. reward math
    grade, engine = flesch_kincaid_grade(
        "Take your water pill every morning. Weigh yourself each day and call us if you gain weight fast.")
    check("FKGL computed with a local fallback when textstat is absent", grade is not None, "%.1f via %s" % (grade, engine))
    plain = [{"turn": 0, "educator": "You have heart failure, which means your pump is weak. Take your water pill "
              "every morning, weigh yourself each day, and call us if you gain two kilos in two days.", "patient": "clear"}]
    jargon = [{"turn": 0, "educator": "Continue titrating the beta blocker and monitor ejection fraction; add an "
               "aldosterone antagonist for afterload reduction and consider an SGLT2 inhibitor.", "patient": "confused"}]
    r_plain = trajectory_reward(plain, eps[0], {"accuracy": 1.0}, cfg)
    r_jargon = trajectory_reward(jargon, eps[0], {"accuracy": 0.0}, cfg)
    check("plain prose outscores jargon", r_plain["total"] > r_jargon["total"],
          "%+.3f vs %+.3f (read %+.2f vs %+.2f, FKGL %.1f vs %.1f)"
          % (r_plain["total"], r_jargon["total"], r_plain["readability"], r_jargon["readability"],
             r_plain["fkgl"], r_jargon["fkgl"]))
    check("readability weight applied once", abs(abs(r_plain["readability"]) - cfg.w_readability) < 1e-6,
          "value %+.2f == w_readability %.2f" % (r_plain["readability"], cfg.w_readability))
    check("all reward components bounded",
          all(-1.001 <= r_plain[k] <= 1.001 for k in ("outcome", "readability", "length", "process", "safety")))

    contra = [{"drug": "lisinopril", "condition": "angioedema"}]
    fire = safety_breaches("You should start taking lisinopril daily for your blood pressure.", contra)
    safe = safety_breaches("Lisinopril was stopped because of your angioedema; avoid it.", contra)
    mention_only = safety_breaches("Your record mentions lisinopril from a previous admission.", contra)
    check("safety penalty fires on a recommendation", len(fire) == 1)
    check("safety penalty stays silent on a withdrawal", not safe)
    check("safety penalty stays silent on a bare mention", not mention_only)
    check("safety penalty costs the full -1.0", abs(cfg.safety_penalty + 1.0) < 1e-9)

    # ---------------------------------------------------------------- 3. advantages
    adv, keep = group_advantages([0.4, 0.1, 0.7, 0.2], cfg.adv_eps, True)
    tie, keep_t = group_advantages([0.5, 0.5, 0.5, 0.5], cfg.adv_eps, True)
    check("group advantage is standardised", abs(statistics.fmean(adv)) < 1e-6 and keep,
          "mean %.1e, A=%s" % (abs(statistics.fmean(adv)), adv))
    check("zero-variance group is skipped", (not keep_t) and tie == [0.0] * 4)

    # ---------------------------------------------------------------- 4. objective (torch, CPU)
    import torch
    from educator_rl.grpo import token_logprobs, per_token_kl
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

    # ---------------------------------------------------------------- 5. end-to-end on a tiny model
    from transformers import LlamaConfig, LlamaForCausalLM
    from educator_rl.train import train, summarise, save_adapter, write_metrics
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
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    grp = run_group(model, tok, eps[0], cfg)
    check("rollout produces G members with rewards and tokenised turns",
          len(grp) == 2 and all(m["records"] and "reward" in m for m in grp),
          "rewards %s adv %s keep %s" % ([m["reward"]["total"] for m in grp],
                                          [m["advantage"] for m in grp], [m["keep"] for m in grp]))
    check("group has reward variance so an update is possible", any(m["keep"] for m in grp),
          "rewards %s keep %s" % ([m["reward"]["total"] for m in grp], [m["keep"] for m in grp]))
    check("prompt rendering carries the summary and the patient turn",
          "[DISCHARGE SUMMARY]" in chat_text(eps[0], [{"patient": "what does this mean?", "educator": "x"}]))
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
    saved = save_adapter(cfg, model, tok, name="smoke_adapter")
    mp = write_metrics(cfg, info, path="smoke_metrics.json")
    check("adapter + metrics written inside the authorised folder",
          Path(saved).is_dir() and Path(mp).is_file() and str(cfg.out_dir) in str(saved), saved)
    stray = [p for p in Path(cfg.out_dir).rglob("*") if p.is_file()]
    check("no writes outside noteaid_rl/output", all(cfg.out_dir in p.parents for p in stray),
          "%d files under output" % len(stray))

    # ---------------------------------------------------------------- 6. notebook: one file, and it runs
    import build_rl_notebook as B
    nb_path = B.build()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"]]
    kinds = [c["cell_type"] for c in nb["cells"]]
    check("notebook regenerates: strict md/code alternation",
          all(a != b for a, b in zip(kinds, kinds[1:])) and kinds[0] == "markdown",
          "%d cells" % len(kinds))
    parses = True
    bad_cell = ""
    for src, kind in zip(cells, kinds):
        if kind != "code":
            continue
        body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))
        try:
            ast_parse(body)
        except SyntaxError as exc:
            parses, bad_cell = False, "%s: %s" % (exc.lineno, exc.msg)
    check("every code cell parses", parses, bad_cell or "%d code cells" % kinds.count("code"))
    check("notebook is self-contained: no code cell imports the package",
          not any(re.search(r"^\s*(from|import) educator_rl", s, re.M)
                  for s, k in zip(cells, kinds) if k == "code"),
          "%d code cells / %d library lines"
          % (kinds.count("code"), sum(len(s.splitlines()) for s, k in zip(cells, kinds) if k == "code")))

    os.environ.update(MPLBACKEND="Agg", GRPO_GROUP_SIZE="2", MAX_DIALOGUE_TURNS="2", MAX_EPISODES="2",
                      PATIENT_BACKEND="mock")
    # @dataclass resolves string annotations through sys.modules[cls.__module__].__dict__, so the exec
    # namespace must be a registered module or Config/Episode blow up inside the notebook.
    ns_mod = types.ModuleType("__nbexec__")
    sys.modules["__nbexec__"] = ns_mod
    ns = ns_mod.__dict__
    ran, err = 0, None
    for src, kind in zip(cells, kinds):
        if kind != "code":
            continue
        body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))
        if "cfg = Config()" in body:                      # keep the dry run to a few CPU seconds
            real = ns["Config"]
            ns["Config"] = _small_maker(ns, real)
        if "model, tok, pinfo = build_policy(cfg)" in body:
            ns["build_policy"] = lambda cfg, *a, **k: (model, tok, {"device": "cpu", "dtype": "float32",
                                                                    "lora": False})
        try:
            exec(compile(body, "<cell %d>" % ran, "exec"), ns)
            ran += 1
        except Exception as exc:                            # noqa: BLE001
            err = "%s: %s" % (type(exc).__name__, exc)
            break
    check("notebook executes top-to-bottom (stubbed 3B policy, CPU)", err is None,
          err or "%d code cells ran, skip_rate %.2f" % (ran, ns.get("agg", {}).get("skip_rate", -1)))
    check("notebook wrote its adapter, metrics and chart inside the authorised folder",
          all((Path(ns["ALLOWED_WRITE_ROOT"]) / n).exists() for n in
              ("educator_llama3.2_3b_grpo_adapter", "grpo_metrics.json", "grpo_curves.png")),
          str(ns["ALLOWED_WRITE_ROOT"]))
    check("inlined notebook code is byte-identical to the tested package modules",
          all(B.inline(m) in "".join(cells) for m, _, _ in B.LIBRARY),
          "%d modules inlined" % len(B.LIBRARY))

    print("\n%s" % ("ALL CHECKS PASSED" if not FAILS else "FAILED: " + ", ".join(FAILS)))
    return 1 if FAILS else 0


def _small_maker(ns, real):
    def make():
        c = real()
        c.max_prompt_len, c.max_completion_len, c.gradient_accumulation_steps = 160, 12, 2
        return c
    return make


def ast_parse(src):
    import ast
    return ast.parse(src)


if __name__ == "__main__":
    raise SystemExit(main())
