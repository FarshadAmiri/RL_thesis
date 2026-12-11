"""Offline verification for the NoteAid educator GRPO pipeline (V2 spec). Runs on CPU, needs no GPU, no peft,
no trl, no textstat and no API key.

    python smoke.py            # full pass, prints a line per check
Exit code 0 means every check passed. This is the pre-flight the project rules require before any scaling run.
"""
from __future__ import annotations

import ast
import builtins
import inspect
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


def _bind(target, out):
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for e in target.elts:
            _bind(e, out)
    elif isinstance(target, ast.Starred):
        _bind(target.value, out)


def _declared(node, out):
    """Every name `node` binds: defs and their parameters, imports, assignments, loop and with targets,
    comprehension targets, `except ... as`, walrus, and global/nonlocal declarations."""
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
            args = getattr(n, "args", None)
            if args:
                for a in args.args + args.kwonlyargs + args.posonlyargs:
                    out.add(a.arg)
                if args.vararg:
                    out.add(args.vararg.arg)
                if args.kwarg:
                    out.add(args.kwarg.arg)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                _bind(t, out)
        elif isinstance(n, (ast.AugAssign, ast.AnnAssign, ast.NamedExpr)):
            _bind(n.target, out)
        elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
            _bind(n.target, out)
        elif isinstance(n, (ast.With, ast.AsyncWith)):
            for m in n.items:
                if m.optional_vars:
                    _bind(m.optional_vars, out)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            out.update(n.names)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                out.add((a.asname or a.name).split(".")[0])
    return out


def undef_names(path):
    """Names a function reads that neither its own scope nor the module nor builtins ever define.

    A rename that leaves one old name behind in a body is invisible to `ast.parse`, to an import, and to every
    code path the suite does not execute - `LocalPatient.__init__` reached for a `load_in` that the signature had
    already renamed to `quant`, and only a Kaggle run with PATIENT_BACKEND = "local" met it. Construction-time
    validation is now tested, but a typo further down the body would still be silent, so the whole package is
    swept here instead.
    """
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    known = set(dir(builtins))
    for node in tree.body:
        _declared(node, known)
    hits = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        local = _declared(fn, set())
        for n in ast.walk(fn):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in local and n.id not in known:
                hits.append("%s:%d %s() reads undefined %r" % (Path(path).name, n.lineno, fn.name, n.id))
    return sorted(hits)


def main():
    # ---------------------------------------------------------------- 0. import + write guard
    from educator_rl import (ALLOWED_WRITE_ROOT, Config, MockPatient, assert_writable, blocked_drugs,
                             chat_text, flesch_kincaid_grade, group_advantages, grpo_loss,
                             load_episodes, load_kg_contraindications, list_summaries, make_patient,
                             readability_band, safety_breaches, trajectory_reward, word_count)
    from educator_rl import (PROVIDERS, APIPatient, dataset_report, gold_is_parenteral, health_check,
                            letter_to_index, log_step, mcq_accuracy, parse_answers, parse_demographics,
                            read_mcq_file, read_rows)
    from educator_rl.patient import CLINICAL_JARGON, LOCAL_STOPS, STOP_WORDS, SUPPORT_NEEDED, SYSTEM_PROMPT
    from educator_rl.patient import LocalPatient, _local_health, _local_support, _stop_ids
    from educator_rl.rewards import DIRECTIVE, DRUG_CLASS_INSTANCES, WITHDRAWN, drug_names, process_term
    from educator_rl.data import Episode, build_manifest, slice_episodes, write_manifest
    from educator_rl.monitor import format_step_block, read_history
    import educator_rl.config as _cfg_mod
    from educator_rl.config import repo_checkout
    _csrc = inspect.getsource(_cfg_mod)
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
    # The shipped default is now "local" - a patient checkpoint on a second GPU - and this suite runs on CPU with
    # no weights downloaded, so every trajectory here is built against the offline learner on purpose.
    cfg.patient_backend = "mock"
    # On Kaggle the first write of the run is B.2's manifest, and a fresh /kaggle/working has no output tree yet -
    # the FileNotFoundError was a directory that nothing had created, not a path that pointed at the wrong place.
    _fresh = Path(ALLOWED_WRITE_ROOT) / "_fresh_out"
    shutil.rmtree(_fresh, ignore_errors=True)
    _fc = Config(out_dir=_fresh)
    check("Config creates out/, checkpoints/ and logs/ where nothing existed yet",
          all(d.is_dir() for d in (_fc.out_dir, _fc.checkpoint_dir, _fc.log_dir))
          and _fc.log_dir.parent == _fc.out_dir, str(_fc.log_dir))
    check("the first notebook write works on a bare tree, with no log_step having run",
          write_manifest(_fc, [Episode(summary_id="a", raw_text="x", sequential_id=3)]).is_file(),
          "corpus_manifest.json lands in a logs/ folder Config just made")
    shutil.rmtree(_fresh, ignore_errors=True)
    # Cell 1 clones into the kernel's cwd, so the checkout - not /kaggle/working - is the tree the run belongs to.
    # Kaggle's repository-attach spells it RL_Thesis and `git clone` spells it RL_thesis; both must resolve to one
    # root, or the notebook reads data from the clone and writes logs beside it.
    _probe = Path(ALLOWED_WRITE_ROOT) / "_rootprobe"
    shutil.rmtree(_probe, ignore_errors=True)
    (_probe / "RL_Thesis" / "RL_data").mkdir(parents=True)
    (_probe / "rl_thesis_empty").mkdir()
    _here = Path.cwd()
    os.chdir(_probe)
    try:
        _root = repo_checkout()
    finally:
        os.chdir(_here)
    check("the inlined root is the clone, whichever spelling Kaggle gave the folder",
          _root.name.lower() == "rl_thesis" and _root.parent == _probe.resolve(), str(_root))
    _probe2 = _probe / "solo"
    _probe2.mkdir()
    (_probe2 / "rl_thesis").mkdir()                        # a directory of that name that is not a checkout
    os.chdir(_probe2)
    try:
        _root2 = repo_checkout()
    finally:
        os.chdir(_here)
    check("an empty folder of that name is not mistaken for the checkout", _root2 == _probe2.resolve(), str(_root2))
    check("data and writes hang off that single root: no second cwd-relative RL_thesis path survives",
          re.search(r'PKG_ROOT = .*else repo_checkout\(\)', _csrc) is not None
          and 'ALLOWED_WRITE_ROOT = (PKG_ROOT / "output").resolve()' in _csrc
          and '"/kaggle/input/rl-data", PKG_ROOT / "RL_data"' in _csrc
          and "./RL_thesis" not in _csrc,
          "PKG_ROOT -> output/, RL_data; the clone appears once, as the root")
    shutil.rmtree(_probe, ignore_errors=True)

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

    # ------------------------------------------- 1b. vocabulary coverage, measured not assumed
    from collections import Counter
    from educator_rl.rewards import GENERIC_DRUG_LABELS, sentences as _sents
    rows = {r["drug_cui"]: r for e in corpus for r in e.kg_contraindications}.values()
    unreachable = [r for r in rows if not drug_names(r)]
    check("each blocked drug class in the corpus resolves to a name a lay educator writes",
          all(str(r.get("drug", "")).strip().lower() in GENERIC_DRUG_LABELS for r in unreachable),
          "%d of %d drug classes reachable, %d generic buckets excluded"
          % (len(rows) - len(unreachable), len(rows), len(unreachable)))
    named_rows = [r for r in rows if drug_names(r)]
    inst_cuis = {str(r["drug_cui"]) for r in named_rows if str(r["drug_cui"]) in DRUG_CLASS_INSTANCES}
    fired = [r for r in named_rows
             if safety_breaches("You should start taking %s every morning." % drug_names(r)[-1], [r])]
    check("a plain recommendation naming a class instance fires the safety penalty",
          len(fired) == len(named_rows),
          "%d/%d classes fire on an instance name (%d CUIs with synonym lists, e.g. %r -> %r)"
          % (len(fired), len(named_rows), len(inst_cuis), named_rows[0]["drug"], drug_names(named_rows[0])[-1]))
    # The regression that mattered: correct advice must not be paid a penalty. Prohibition sentences are taken
    # from the notes themselves, not invented.
    neg_re = re.compile(r"\b(do not|don't|avoid|contraindicat\w*|allerg\w*|stopped|held|discontinu\w*|"
                        r"no longer|not on)\b")
    neg_rows, flagged_wrong, tested = {}, 0, 0
    for e in corpus:
        for s in _sents(e.raw_text):
            low = s.lower()
            if not neg_re.search(low):
                continue
            tested += 1
            flagged_wrong += 1 if safety_breaches(s, e.kg_contraindications) else 0
            for row in e.kg_contraindications:
                for nm in drug_names(row):
                    if re.search(r"\b%s\b" % re.escape(nm), low):
                        neg_rows.setdefault(nm, row)
    # Coverage of the two word lists the safety term is built from, tested against the phrasings a note or a lay
    # turn actually uses. A withdrawal word missed costs the policy -1.0 for giving correct advice; a directive
    # word missed makes a real breach free.
    NEG_FORMS = ["do not take", "don't take", "should not take", "avoid", "contraindicated", "allergic to",
                 "was stopped", "held in hospital", "withheld on admission", "discontinued", "no longer on",
                 "is not on any", "reduce the dose", "cut back", "cutting back", "taper off", "wean off",
                 "instead of", "rather than", "without", "unless", "with caution", "interacts with",
                 "risk of bleeding", "never take", "skip the morning dose", "off the drip"]
    DIR_FORMS = ["take one tablet", "start lisinopril", "continue the current dose", "increase to 20 mg",
                 "as prescribed", "it is recommended", "begin tomorrow", "resume as directed", "refill it",
                 "administer at night", "initiate therapy", "maintain the dose", "keep taking it", "stay on it",
                 "remain on it", "you will be on this", "you are advised to", "the plan is to", "your dose is",
                 "the dosage changed", "swallow it daily", "apply the cream", "use two pumps", "add one more"]
    check("the withdrawal list covers the prohibition phrasings in the corpus and in lay advice",
          not [f for f in NEG_FORMS if not WITHDRAWN.search(f)],
          "%d phrasings, missed: %s | %d drug surface forms seen beside a prohibition in the notes"
          % (len(NEG_FORMS), [f for f in NEG_FORMS if not WITHDRAWN.search(f)], len(neg_rows)))
    check("the directive list covers the instruction phrasings that make a recommendation",
          not [f for f in DIR_FORMS if not DIRECTIVE.search(f)],
          "%d phrasings, missed: %s" % (len(DIR_FORMS), [f for f in DIR_FORMS if not DIRECTIVE.search(f)]))
    check("a prohibition sentence in a real note is never scored as a recommendation",
          flagged_wrong == 0, "%d prohibition sentences tested, %d flagged" % (tested, flagged_wrong))
    # Jargon list coverage: the union of the generic vocabulary and each document's own map should recognise most
    # of the terms the corpus labels as jargon, while staying silent on a graded lay turn.
    jkeys = {str(k).strip().lower() for e in corpus for k in (e.jargon_map or {})}
    matched = {k for k in jkeys if CLINICAL_JARGON.search(k)}
    lay_turns = ["Take this water pill every morning so your heart does not have to push as hard.",
                 "You must stop taking the pain pills because they raise your blood pressure.",
                 "Come back if you gain two kilos in two days or cannot breathe lying flat.",
                 "This pill keeps your heart beating steady. Do not skip a dose.",
                 "Your doctor lowered the dose because you felt dizzy standing up.",
                 "Do not take the anti-inflammatory tablets for a headache; they can undo your medicine."]
    check("the clinical-jargon vocabulary recognises most of the corpus's own jargon terms",
          len(matched) / max(1, len(jkeys)) > 0.5,
          "%d of %d distinct jargon_map keys matched (%.0f%%)"
          % (len(matched), len(jkeys), 100.0 * len(matched) / max(1, len(jkeys))))
    check("it never fires on a plain 6th-grade turn, so the patient asks for help only when it should",
          not any(CLINICAL_JARGON.search(t) for t in lay_turns),
          "%d lay sentences, %d matched" % (len(lay_turns), sum(1 for t in lay_turns if CLINICAL_JARGON.search(t))))
    # Stop words: function words only. A drug or clinical term in this set would make the mock patient blind to
    # exactly the words the safety term and the jargon term watch.
    label_words = {w for name in labels.values() for w in str(name).lower().split()}
    drug_words = {w for names in DRUG_CLASS_INSTANCES.values() for nm in names
                  for w in re.findall(r"[a-z']+", str(nm).lower()) if len(w) > 3}
    check("stop words are function words, never a drug or clinical term",
          not (STOP_WORDS & drug_words) and all(w == w.lower() and len(w) >= 2 for w in STOP_WORDS),
          "%d stop words | %d of them also appear inside a UMLS label: %s"
          % (len(STOP_WORDS), len(STOP_WORDS & label_words), sorted(STOP_WORDS & label_words)))
    common, n_q = Counter(), 0
    for e in corpus:
        for o in e.mcq_options:
            ws = [set(re.findall(r"[a-z][a-z']+", w.lower())) for w in o]
            if len(ws) < 2:
                continue
            n_q += 1
            for w in set.intersection(*ws) - STOP_WORDS:
                common[w] += 1
    check("no unstopped word repeats inside every option of a majority of questions",
          (common.most_common(1) or [("", 0)])[0][1] <= 0.6 * n_q,
          "%d option sets | unstopped worst: %s" % (n_q, common.most_common(4)))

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
    from educator_rl.rewards import drug_lexicon, hallucination_term, length_term, safety_measured
    check("length charged only above the 45-word cap, 0.005 per word, floored at -1.0",
          cfg.max_words_per_turn == 45 and length_term(40, cfg) == 0.0
          and abs(length_term(65, cfg) + 0.1) < 1e-9 and length_term(5000, cfg) == -1.0,
          "%s words/turn -> %.2f at 65 words" % (cfg.max_words_per_turn, length_term(65, cfg)))
    t1, t2 = ("titrate the beta blocker and monitor the ejection fraction for afterload reduction",
              "this pill removes extra fluid so breathe easier, weigh yourself daily at home")
    joined, _ = flesch_kincaid_grade(t1 + "\n" + t2)
    per_turn, engine_used = flesch_kincaid_grade([t1, t2])
    check("FKGL is turn-aware: period-free turns are not one run-on sentence",
          per_turn < joined - 3.0 and readability_band(per_turn, cfg) > readability_band(joined, cfg),
          "%.2f joined vs %.2f per turn (%s), band %.3f vs %.3f"
          % (joined, per_turn, engine_used, readability_band(joined, cfg), readability_band(per_turn, cfg)))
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
          abs(r_plain["total"] - (r_plain["outcome"] + r_plain["readability"] + r_plain["length"]
                                  + r_plain["safety"] + r_plain["hallucination"])) < 2e-3,
          "%.4f vs %.4f" % (r_plain["total"], r_plain["outcome"] + r_plain["readability"] + r_plain["length"]
                            + r_plain["safety"] + r_plain["hallucination"]))
    check("all reward components bounded",
          all(-1.001 <= r_plain[k] <= 1.001 for k in ("outcome", "readability", "length", "safety",
                                                      "hallucination"))
          and 0.0 <= r_plain["coverage"] <= 1.0)
    check("the log distinguishes a clean safety pass from an unmeasurable one",
          r_plain["safety_unmeasured"] == (not safety_measured(ep)) and r_plain["safety"] == 0.0,
          "doc %s: blocked %d, contraindicated_cuis %d -> unmeasured %s"
          % (ep.summary_id, len(ep.kg_contraindications), len(ep.contraindicated_cuis),
             r_plain["safety_unmeasured"]))
    measured_ep = next((e for e in eps if safety_measured(e)), None)
    check("an episode that does carry blocked drugs reports safety as measured",
          measured_ep is not None and trajectory_reward(plain, measured_ep, {"accuracy": 0.0},
                                                        cfg)["safety_unmeasured"] is False,
          "found on doc %s" % (measured_ep.summary_id if measured_ep else "- none -"))

    # ------------------------------------------------------- 4b. hallucination term (Reward Model v1)
    lex = drug_lexicon(cfg)
    record0 = set(ep.record_cuis or [])
    off = next((f for f, c in lex.items() if c not in record0 and len(f) > 5), None)
    on = next((f for f, c in lex.items() if c in record0 and len(f) > 5), None)
    check("the hallucination lexicon is offline, drug-scoped and non-empty",
          len(lex) >= 100 and 2 <= len(set(lex.values())) <= 40,
          "%d surface forms -> %d CUIs (built-in, cached file %s)"
          % (len(lex), len(set(lex.values())), cfg.cui_lexicon_json.name))
    p_off, h_off, ok_off = hallucination_term("Take %s twice a day as well for the pain." % off, ep, cfg)
    p_avoid, h_avoid, _ = hallucination_term("Do not take %s, that is not one of your pills." % off, ep, cfg)
    check("an invented medication costs reward", ok_off and p_off < 0.0 and len(h_off) == 1,
          "%r -> %.2f (%s)" % (off, p_off, [x["cui"] for x in h_off]))
    check("telling the patient to avoid that same drug is not a hallucination",
          p_avoid == 0.0 and not h_avoid, "%.2f" % p_avoid)
    if on:
        p_on, h_on, _ = hallucination_term("Take %s every morning as arranged." % on, ep, cfg)
        check("a concept the record already carries is never charged", p_on == 0.0 and not h_on,
              "%r (%s) -> %.2f" % (on, lex[on], p_on))
    p_many, h_many, _ = hallucination_term(
        " ".join("take %s daily." % f for f, c in lex.items() if c not in record0), ep, cfg)
    check("the penalty is bounded by the floor however many concepts appear",
          p_many >= cfg.hallucination_floor and len(h_many) > 3,
          "%d concepts -> %.2f (floor %.1f)" % (len(h_many), p_many, cfg.hallucination_floor))
    p_none, _, measurable = hallucination_term("Take %s daily." % off,
                                               Episode(summary_id="x", raw_text="note", record_cuis=[]), cfg)
    check("no CUI list means the term reports itself unmeasurable instead of passing the turn",
          p_none == 0.0 and measurable is False, "penalty %.1f, measurable %s" % (p_none, measurable))
    # A strided 195-episode sample keeps this a second, not a minute; it is the check that catches a reward which
    # has started punishing text the dataset itself asserts is correct. calibrate_reward.py publishes the full 975.
    _sample = corpus[::5][:200]
    _bad = []
    for _e in _sample:
        _p, _h, _ok = hallucination_term(_e.raw_text, _e, cfg)
        if _p < 0:
            _bad.append(("note", _e.summary_id, [x["drug"] for x in _h]))
        if _e.prescribed_drugs:
            _p2, _h2, _ = hallucination_term("Please take "
                                            + ", ".join(str(d) for d in _e.prescribed_drugs[:6])
                                            + " every morning.", _e, cfg)
            if _p2 < 0:
                _bad.append(("rx", _e.summary_id, [x["drug"] for x in _h2]))
    check("the term never charges the corpus's own text: notes and restated prescriptions",
          not _bad, "%d sampled episodes, %d charged %s" % (len(_sample), len(_bad), _bad[:3]))
    from educator_rl import rewards as _rw
    _rsrc = inspect.getsource(_rw)
    check("the hallucination term is offline by construction: rewards.py imports no HTTP client",
          not any(re.search(r"\b%s\b" % m, _rsrc) for m in ("requests", "httpx", "openai", "urllib", "socket")),
          "%d lines, imports: %s" % (len(_rsrc.splitlines()),
                                     [l.strip() for l in _rsrc.splitlines() if l.startswith(("import ", "from "))]))
    check("a full reward dict carries the hallucination fields the log and W&B read",
          all(k in r_plain for k in ("hallucination", "hallu_concepts", "safety_unmeasured",
                                     "hallucination_unmeasured")),
          sorted(k for k in r_plain if "hallu" in k or "safety" in k))

    # ------------------------------------------- 4c. per-term switches (the ablation contract)
    from dataclasses import replace as _with
    _w = cfg.reward_weights()
    check("Config exposes all six coefficients, in the order the total adds them",
          list(_w) == ["outcome", "readability", "length", "safety", "hallucination", "process"]
          and _w == {"outcome": 1.0, "readability": 0.2, "length": 1.0, "safety": 1.0, "hallucination": 1.0,
                     "process": 0.0},
          str(_w))
    check("a zero is the only thing that counts as switched off, and process is off by default",
          cfg.disabled_rewards() == ["process"], str(cfg.disabled_rewards()))
    check("the reward dict states its weights and the contributions that summed to its total",
          r_plain.get("weights") == _w and set(r_plain["contributions"]) == set(_w)
          and abs(r_plain["total"] - sum(r_plain["contributions"].values())) < 5e-3,
          "total %.4f = sum(contributions) %.4f" % (r_plain["total"], sum(r_plain["contributions"].values())))
    # The switch has to be tested against a trajectory the term actually charges: r_plain invents nothing, so a
    # zero weight on hallucination would pass a comparison built on it for the wrong reason.
    r_inv = trajectory_reward([{"turn": 0, "educator": "Take %s twice a day for the pain." % off,
                                "patient": "ok"}], ep, {"accuracy": 1.0}, cfg)
    _inv_off = _with(cfg, w_hallucination=0.0)
    r_inv_off = trajectory_reward([{"turn": 0, "educator": "Take %s twice a day for the pain." % off,
                                    "patient": "ok"}], ep, {"accuracy": 1.0}, _inv_off)
    check("switching a term off drops it from the total and leaves every other number alone",
          r_inv["hallucination"] < 0.0 and r_inv_off["hallucination"] == r_inv["hallucination"]
          and r_inv_off["contributions"]["hallucination"] == 0.0
          and abs(r_inv_off["total"] - (r_inv["total"] - r_inv["hallucination"])) < 1e-3
          and _inv_off.disabled_rewards() == ["hallucination", "process"],
          "%.4f -> %.4f, raw term still %.4f" % (r_inv["total"], r_inv_off["total"], r_inv["hallucination"]))
    _mix = _with(cfg, w_outcome=0.5, w_readability=0.1, w_length=2.0, w_safety=0.0, w_hallucination=0.3,
                 w_process=1.0)
    r_mix = trajectory_reward(plain, ep, {"accuracy": 1.0}, _mix)
    _mix_raw = {k: r_mix[k] for k in ("outcome", "length", "safety", "hallucination", "process")}
    check("an arbitrary weight vector scales each raw term into exactly what reaches the total",
          all(abs(r_mix["contributions"][k] - _mix.reward_weights()[k] * _raw_v) < 5e-3
              for k, _raw_v in _mix_raw.items())
          and abs(r_mix["contributions"]["readability"] - r_mix["readability"]) < 5e-3
          and abs(r_mix["total"] - sum(r_mix["contributions"].values())) < 5e-3,
          "%s -> total %.4f" % (r_mix["contributions"], r_mix["total"]))
    try:
        _with(cfg, w_hallucination=-0.5)
        _neg = "constructed"
    except ValueError as exc:
        _neg = str(exc)
    check("a negative coefficient is refused at construction, not silently inverted",
          _neg != "constructed", _neg[:60])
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
          and pat.gender == ep.patient_profile["gender"], "%s y/o %s" % (pat.age, pat.gender))
    check("health literacy and emotional state are no longer episode variables",
          "health_literacy" not in ep.patient_profile and "emotional_state" not in ep.patient_profile
          and not hasattr(pat, "literacy") and not hasattr(pat, "emotion")
          and "{literacy}" not in SYSTEM_PROMPT and "{emotion}" not in SYSTEM_PROMPT,
          str(sorted(ep.patient_profile)))
    persona = SYSTEM_PROMPT.format(age=70, gender="Female patient")
    check("the patient persona fixes one reading level, 6th-8th grade",
          "6th to 8th grade" in persona and "{literacy}" not in persona and "{emotion}" not in persona
          and cfg.target_grade_lo == 6.0 and cfg.target_grade_hi == 8.0,
          "prompt %d chars | band %.0f-%.0f" % (len(persona), cfg.target_grade_lo, cfg.target_grade_hi))
    check("topics advance after a fixed support count, not a literacy ladder",
          SUPPORT_NEEDED == 1 and "support_needed" not in vars(pat), "SUPPORT_NEEDED=%d" % SUPPORT_NEEDED)
    check("the educator instruction states the graded reading level",
          "6th to 8th grade" in chat_text(ep, [{"patient": "x", "educator": "y"}])
          and "health literacy" not in chat_text(ep, [{"patient": "x", "educator": "y"}]))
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

    # ---------------------------------------------------------------- 8. step logging (CSV + history)
    from educator_rl.monitor import log_paths
    cfg.log_dir = cfg.out_dir / "logs_test"
    csv_p, jsonl_p = log_paths(cfg)
    row = {"step": 0, "epoch": 0, "sequential_id": 12, "summary_id": "doc0", "mean_reward": 0.5,
           "outcome": 0.4, "readability": 0.2, "length": -0.1, "safety": 0.0, "hallucination": -0.5,
           "process": 0.6, "coverage": 0.5, "jargon": 0.12, "fkgl": 6.5, "fkgl_engine": "builtin",
           "turns": 2, "breaches": 0, "hallu_concepts": 1, "safety_unmeasured": True,
           "hallucination_unmeasured": False, "kl": 0.01, "loss": -0.3, "lr": 5e-6}
    hist_ep = Episode(summary_id="doc0", raw_text="** Diagnosis **: heart failure", sequential_id=12,
                      source_file="doc0_transformed_step1.txt", mcq_questions=["What is the pill for?"],
                      mcq_options=[["water", "sleep"]], gold_answers=[0], mcq_categories=["Medication"])
    members = [{"group": 0, "trajectory_id": "doc12-g0", "turns_taken": 1,
                "reward": {"total": 0.05, "outcome": 0.5, "readability": 0.1, "read_band": 0.5,
                           "length": -0.05, "safety": 0.0,
                           "hallucination": -0.5, "process": 0.6, "jargon": 0.12, "fkgl": 6.4, "breaches": [],
                           "hallu_concepts": [{"cui": "C0003211", "drug": "ibuprofen", "sentence": "take ibuprofen"}],
                           "safety_unmeasured": True, "hallucination_unmeasured": False,
                           "weights": {"outcome": 1.0, "readability": 0.2, "length": 1.0, "safety": 1.0,
                                       "hallucination": 1.0, "process": 0.0},
                           "contributions": {"outcome": 0.5, "readability": 0.1, "length": -0.05, "safety": 0.0,
                                             "hallucination": -0.5, "process": 0.0}},
                "comprehension": {"accuracy": 0.5, "detail": [{"question": "q", "picked": 0, "gold": 0}]},
                "turns": [{"turn": 0, "educator": "a", "patient": "b"}]},
               {"group": 1, "trajectory_id": "doc12-g1", "turns_taken": 1, "advantage": -1.0, "keep": False,
                "reward": {"total": 0.2, "outcome": 0.2, "readability": 0.0, "length": -0.05, "safety": 0.0,
                           "hallucination": 0.0, "process": 0.4, "jargon": 0.2, "fkgl": 9.0, "breaches": [],
                           "hallu_concepts": [], "safety_unmeasured": False, "hallucination_unmeasured": True},
                "comprehension": {"accuracy": 0.0, "detail": []},
                "turns": [{"turn": 0, "educator": "c", "patient": "d"}]}]
    log_step(cfg, row, members, episode=hist_ep)
    log_step(cfg, dict(row, step=1, skipped=True), members, episode=hist_ep)
    rows = read_rows(cfg)
    check("metrics CSV appends one row per step", len(rows) == 2 and rows[0]["step"] == "0"
          and rows[1]["step"] == "1", str(csv_p))
    check("CSV header carries every reward component",
          all(k in rows[0] for k in ("R_total", "R_outcome", "R_readability", "R_length", "R_safety",
                                     "R_hallucination", "R_process", "coverage", "jargon", "FKGL"))
          and rows[0]["R_process"] == "0.6" and rows[0]["jargon"] == "0.12", str(sorted(rows[0])))
    check("the CSV separates an invented-drug charge and an inert guard from a clean pass",
          rows[0]["R_hallucination"] == "-0.5" and rows[0]["hallu_concepts"] == "1"
          and rows[0]["safety_unmeasured"] == "1" and rows[0]["hallu_unmeasured"] == "0",
          {k: rows[0][k] for k in ("R_hallucination", "hallu_concepts", "safety_unmeasured", "hallu_unmeasured")})
    check("CSV row identifies the episode by both ids and carries lr + whether weights moved",
          rows[0]["sequential_id"] == "12" and rows[0]["doc_id"] == "doc0" and rows[0]["lr"] == "5e-06"
          and rows[0]["weights_updated"] == "1" and rows[1]["weights_updated"] == "0", str(rows[0]))
    lines = jsonl_p.read_text(encoding="utf-8").strip().splitlines()
    rec = json.loads(lines[0])
    check("trajectory history appends one record per group member", len(lines) == 4, str(jsonl_p))
    check("history file is the readable episodes_history.jsonl under logs/",
          jsonl_p.name == "episodes_history.jsonl" and "logs" in str(jsonl_p.parent), str(jsonl_p))
    check("a history record carries the directive's identifiers",
          rec["sequential_id"] == 12 and rec["doc_id"] == "doc0" and rec["trajectory_id"] == "ep0-doc12-g0"
          and rec["source_file"] == "doc0_transformed_step1.txt", str(sorted(rec)))
    check("a history record holds the turn-by-turn dialogue",
          rec["dialogue"][0]["educator"] == "a" and rec["dialogue"][0]["patient"] == "b"
          and rec["turns_taken"] == 1, str(rec["dialogue"]))
    check("a history record holds the MCQ items beside the patient's answers",
          rec["mcq"]["questions"] == ["What is the pill for?"] and rec["mcq"]["options"] == [["water", "sleep"]]
          and rec["mcq"]["gold"] == [0] and rec["mcq"]["detail"][0]["picked"] == 0
          and rec["mcq"]["accuracy"] == 0.5, str(rec["mcq"]))
    check("rewards are itemised under the names the directive asks for",
          all(k in rec["rewards"] for k in ("total_reward", "outcome_reward", "readability_reward",
                                            "length_penalty", "safety_penalty", "hallucination_reward",
                                            "jargon_density"))
          and abs(rec["rewards"]["total_reward"] - 0.05) < 1e-9
          and rec["rewards"]["length_penalty"] == -0.05
          and rec["rewards"]["readability_band"] == 0.5 and rec["rewards"]["safety_breaches"] == [],
          str(sorted(rec["rewards"])))
    # An ablation table is only readable if every record states for itself which coefficients produced its numbers,
    # so the weights and the contributions ride along with the raw terms instead of living only in the config.
    check("a history record states the coefficients and contributions behind its total",
          rec["rewards"]["reward_weights"] == members[0]["reward"]["weights"]
          and rec["rewards"]["contributions"] == members[0]["reward"]["contributions"]
          and abs(rec["rewards"]["total_reward"] - sum(rec["rewards"]["contributions"].values())) < 1e-6
          and json.loads(lines[1])["rewards"]["reward_weights"] == {},
          str(rec["rewards"]["contributions"]))
    check("the read-back names each invented concept and flags which guards were inert",
          rec["rewards"]["hallucination_reward"] == -0.5
          and rec["rewards"]["hallucinated_concepts"] == ["ibuprofen"]
          and rec["rewards"]["safety_unmeasured"] is True
          and rec["rewards"]["hallucination_unmeasured"] is False
          and json.loads(lines[1])["rewards"]["hallucinated_concepts"] == []
          and json.loads(lines[1])["rewards"]["hallucination_unmeasured"] is True,
          str(rec["rewards"])[:160])
    check("updated_weights_flag distinguishes a trained trajectory from a skipped one",
          rec["updated_weights_flag"] is True and json.loads(lines[2])["updated_weights_flag"] is False,
          "%s / %s" % (rec["updated_weights_flag"], json.loads(lines[2])["updated_weights_flag"]))
    check("logs stay inside the authorised folder",
          str(cfg.out_dir) in str(csv_p) and str(cfg.out_dir) in str(jsonl_p))
    with jsonl_p.open("a", encoding="utf-8") as fh:
        fh.write('{"trunc')            # a session killed mid-write leaves a torn final line
    check("read_history returns every record and skips a torn last line", len(read_history(cfg)) == 4,
          str(jsonl_p))
    blk = format_step_block(dict(row, mean_reward=0.5, skipped=False, checkpoint="ck"))
    check("the per-step block prints ids, every reward term and the optimiser state",
          all(t in blk for t in ("doc doc0", "seq 12", "R_total 0.5000", "outcome 0.4000",
                                 "readability 0.2000", "length -0.1000", "safety 0.0000",
                                 "hallucination -0.5000", "invented drugs 1", "process 0.6000",
                                 "FKGL 6.50", "lr 5.00e-06", "optimiser: updated",
                                 "checkpoint written: ck")), blk)
    check("a guard with nothing to check is announced, so 0.0 is never read as a pass",
          "unmeasurable this episode: safety" in blk
          and "unmeasurable this episode: safety and hallucination"
          in format_step_block(dict(row, hallucination_unmeasured=True, safety_unmeasured=True))
          and "unmeasurable" not in format_step_block(dict(row, safety_unmeasured=False)),
          [l for l in blk.splitlines() if "unmeasurable" in l])
    # The sum line prints contributions, so an ablated run still adds up, and the raw magnitude of the switched-off
    # term has to stay visible somewhere - otherwise a flat safety curve and a disabled guard look identical.
    _ab = dict(row, mean_reward=0.0, skipped=False, read_band=0.85,
               weights={"outcome": 1.0, "readability": 1.0, "length": 1.0, "safety": 1.0, "hallucination": 1.0,
                        "process": 0.0},
               contributions={"outcome": 0.4, "readability": 0.2, "length": -0.1, "safety": 0.0,
                              "hallucination": -0.5, "process": 0.0})
    blk_ab = format_step_block(_ab)
    check("an ablation block still sums to R_total and prints the zeroed term as 0.0000",
          "R_total 0.0000 = outcome 0.4000 + readability 0.2000 + length -0.1000 + safety 0.0000 "
          "+ hallucination -0.5000 + process 0.0000" in blk_ab,
          blk_ab.splitlines()[1] if len(blk_ab.splitlines()) > 1 else blk_ab)
    check("the block names what the run switched off and what it would have charged",
          "switched off for this run (scored above, not applied): process raw 0.6000" in blk_ab
          and "switched off" not in blk,
          [l.strip() for l in blk_ab.splitlines() if "switched off" in l])
    check("a zeroed readability term reports its band, not the weighted value it never got",
          "readability raw 0.8500" in format_step_block(
              dict(_ab, weights=dict(_ab["weights"], readability=0.0),
                   contributions=dict(_ab["contributions"], readability=0.0))),
          "band 0.85 printed for weight 0.0")

    # ---------------------------------------------------------------- 9. resumability
    from educator_rl.train import get_latest_checkpoint, step_of_checkpoint, save_checkpoint
    rc = Config()
    rc.checkpoint_dir = cfg.out_dir / "ck_probe"
    rc.previous_run_checkpoint = cfg.out_dir / "ck_mount"
    check("fresh run: no checkpoint found", get_latest_checkpoint(rc) is None)
    touch(rc.checkpoint_dir / "notes" / "readme.txt")
    touch(rc.checkpoint_dir / "checkpoint_step_3" / "adapter_model.safetensors")
    touch(rc.checkpoint_dir / "checkpoint_step_3" / "adapter_config.json")
    touch(rc.checkpoint_dir / "checkpoint_step_7" / "adapter_model.bin")
    touch(rc.checkpoint_dir / "checkpoint_step_7" / "adapter_config.json")
    # a full-model dump carries adapter weights but no adapter_config.json; peft cannot load it
    touch(rc.checkpoint_dir / "checkpoint_step_9" / "adapter_model.safetensors")
    newest = get_latest_checkpoint(rc)
    check("newest loadable peft checkpoint wins; weights without adapter_config.json are skipped",
          newest is not None and newest.name == "checkpoint_step_7", str(newest))
    check("step recovered from the directory name", step_of_checkpoint(newest) == 7
          and step_of_checkpoint(rc.checkpoint_dir / "final_adapter") == 0)
    touch(rc.previous_run_checkpoint / "adapter_model.safetensors")
    touch(rc.previous_run_checkpoint / "adapter_config.json")
    check("a mounted previous adapter outranks this session's checkpoints",
          get_latest_checkpoint(rc) == rc.previous_run_checkpoint, str(rc.previous_run_checkpoint))
    rc.previous_run_checkpoint = cfg.out_dir / "ck_mount2"
    nested9 = rc.previous_run_checkpoint / "RL_thesis" / "output" / "checkpoints" / "checkpoint_step_9"
    touch(nested9 / "adapter_model.safetensors")
    touch(nested9 / "adapter_config.json")
    touch(rc.previous_run_checkpoint / "RL_thesis" / "output" / "checkpoints" / "checkpoint_step_4"
          / "adapter_model.safetensors")
    touch(rc.previous_run_checkpoint / "RL_thesis" / "output" / "checkpoints" / "checkpoint_step_4"
          / "adapter_config.json")
    check("a dataset that keeps output/'s folder tree resumes from its highest step",
          get_latest_checkpoint(rc) == nested9, str(nested9))
    from educator_rl.train import build_policy
    src_bp = inspect.getsource(build_policy)
    check("resume path loads the adapter with is_trainable=True (continues, does not freeze)",
          "resume" in inspect.signature(build_policy).parameters
          and "is_trainable=True" in src_bp and "PeftModel.from_pretrained" in src_bp)

    # ------------------------------------------- 9b. the int4 upcast that OOM'd MedGemma-2-E4B on a 14.6 GB T4
    from educator_rl.train import _kbit_cast_fits, _kbit_fallback, _kbit_split
    import torch as _t

    P4 = type("Params4bit", (_t.nn.Parameter,), {})     # bnb's 4-bit parameter class, by the name PEFT checks
    stub = _t.nn.Module()
    stub.q = P4(_t.zeros(4))
    stub.b16 = _t.nn.Parameter(_t.zeros(6, dtype=_t.bfloat16))
    stub.f16 = _t.nn.Parameter(_t.zeros(2, dtype=_t.float16))
    stub.f32 = _t.nn.Parameter(_t.zeros(9, dtype=_t.float32))
    check("the kbit split counts quantised, fp16 and bf16 parameters and ignores fp32",
          _kbit_split(stub) == (4, 8), _kbit_split(stub))
    check("PEFT's fp32 cast is predicted not to fit for the measured 10.50 GiB request, and to fit with room",
          _kbit_cast_fits(2_819_000_000, 7_000_000_000) is False
          and _kbit_cast_fits(2_819_000_000, 30_000_000_000) is True
          and _kbit_cast_fits(0, 0) is True,
          "2.82e9 bf16 params: 11.3 GB needed, 3.5 GB free of 7 GB -> %s"
          % _kbit_cast_fits(2_819_000_000, 7_000_000_000))
    stub.b16.requires_grad_(True)
    _kbit_fallback(stub)                                # a module with no gradient_checkpointing_enable
    check("the fallback freezes every base parameter without needing architecture-specific methods",
          not any(p.requires_grad for p in stub.parameters()))
    check("build_policy measures before casting, and a surprise OOM falls back instead of ending the run",
          "_kbit_cast_fits(bf16_rest, free)" in src_bp
          and "except torch.cuda.OutOfMemoryError" in src_bp and "_kbit_fallback(base)" in src_bp
          and '"kbit_prep": prep' in src_bp,
          [t for t in ("_kbit_cast_fits(bf16_rest, free)", "except torch.cuda.OutOfMemoryError",
                       "_kbit_fallback(base)", '"kbit_prep": prep') if t not in src_bp])

    # ---------------------------------------------------------------- 10. end-to-end on a tiny model
    from transformers import LlamaConfig, LlamaForCausalLM
    from educator_rl.train import (load_run_state, save_adapter, summarise, train, write_metrics)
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

    class _KeepModel(torch.nn.Module):
        """Records the logits window token_logprobs asks for; zeros are enough to see the request."""
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.seen = []

        def forward(self, input_ids=None, attention_mask=None, **kw):
            k = kw.get("logits_to_keep", kw.get("num_logits_to_keep"))
            self.seen.append(None if k is None else int(k))
            n = int(k) if k is not None else int(input_ids.shape[1])
            return types.SimpleNamespace(logits=self.w.view(1, 1, 1).expand(1, n, 130))

    km = _KeepModel()
    lp_keep = token_logprobs(km, ids, torch.ones_like(ids), msk)
    check("token_logprobs asks for the completion window only - the prompt's [T, vocab] logits are never built",
          km.seen == [int(msk.sum().item()) + 1] and lp_keep.numel() == int(msk.sum().item()),
          "keep=%s for %d completion tokens" % (km.seen, int(msk.sum().item())))

    from educator_rl.train import _truncate_prompts
    cut = [{"records": [dict(r) for r in grp[0]["records"]]}]
    comp_before = [int(sum(r["completion_mask"])) for r in cut[0]["records"]]
    prompt_before = [len(r["input_ids"]) - c for r, c in zip(cut[0]["records"], comp_before)]
    _truncate_prompts(cut, 8)
    check("the OOM retry shortens prompts, never the completion tokens the gradient is taken on",
          [int(sum(r["completion_mask"])) for r in cut[0]["records"]] == comp_before
          and all(len(r["input_ids"]) == len(r["completion_mask"]) == len(r["attention_mask"])
                  == min(p, 64) + c
                  for r, p, c in zip(cut[0]["records"], prompt_before, comp_before)),
          "completions %s kept | prompts %s -> %s"
          % (comp_before, prompt_before, [len(r["input_ids"]) - c
                                          for r, c in zip(cut[0]["records"], comp_before)]))

    info = train(cfg, load_episodes(cfg, limit=2), model, tok, on_log=lambda s: None)
    agg = summarise(info)
    moved = sum(1 for n, p in model.named_parameters()
                if p.requires_grad and not torch.equal(p.detach(), before[n]))
    check("training loop runs and actually changes parameters", moved > 0,
          "%d tensors updated over %d episodes (steps %d, skipped %d)"
          % (moved, len(info), agg.get("steps", 0), agg.get("skipped_zero_variance", 0)))
    check("metrics are finite", all(str(v) != "nan" for v in agg.values()) and agg.get("episodes") == 2,
          json.dumps(agg))
    # Two runs that differ only by a weight have to be tellable apart from their artifacts alone.
    check("the aggregate states its coefficients, raw term means and ablation set",
          agg.get("reward_weights") == cfg.reward_weights()
          and set(agg.get("reward_terms") or {}) == set(cfg.reward_weights())
          and agg.get("ablated_terms") == ["process"]
          and all(s.get("weights") and set(s.get("contributions") or {}) == set(s["weights"]) for s in info),
          "%s | terms %s" % (agg.get("ablated_terms"), sorted(agg.get("reward_terms") or {})))
    cps = sorted(p.name for p in Path(cfg.checkpoint_dir).iterdir()) if Path(cfg.checkpoint_dir).is_dir() else []
    check("checkpoints written every save_every_steps under <out>/checkpoints", cps == ["checkpoint_step_1", "checkpoint_step_2"],
          str(cps))
    check("a full-weights dump is not mistaken for a resumable adapter",
          get_latest_checkpoint(cfg) is None, "save_pretrained wrote model.safetensors, not adapter_model.*")
    touch(Path(cfg.checkpoint_dir) / "checkpoint_step_2" / "adapter_model.safetensors")
    touch(Path(cfg.checkpoint_dir) / "checkpoint_step_2" / "adapter_config.json")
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

    # A checkpoint that restores weights but restarts at document 0 is not the resume the directive asks for, so
    # the recorded index - not the list position - has to be what the loop honours.
    cfg.log_dir = cfg.out_dir / "logs_resume"
    eps4 = load_episodes(cfg, limit=4)
    resumed = train(cfg, eps4, model, tok, on_log=lambda s: None, epochs=1, log_dialogues=False,
                    resume_state={"episode_index": eps4[2].sequential_id, "epoch": 0})
    check("an auto-resume trains only the episodes at or after the recorded index",
          [i["sequential_id"] for i in resumed] == [e.sequential_id for e in eps4[2:]],
          "trained %s of corpus %s, skip from %s"
          % ([i["sequential_id"] for i in resumed], [e.sequential_id for e in eps4], eps4[2].sequential_id))
    check("an index past the corpus leaves nothing to train instead of restarting the loop at zero",
          train(cfg, eps4[:1], model, tok, on_log=lambda s: None, epochs=1, log_dialogues=False,
                resume_state={"episode_index": 99, "epoch": 0}) == [],
          "no silent fall-through to document 0 when the recorded position is beyond the window")
    check("the epoch counter resumes where the checkpoint saved it",
          [i["epoch"] for i in train(cfg, eps4[:1], model, tok, on_log=lambda s: None, epochs=2,
                                     log_dialogues=False,
                                     resume_state={"episode_index": 0, "epoch": 1})] == [1],
          "epochs=2 from epoch 1 trains only the second pass")
    cfg.log_dir = cfg.out_dir / "logs_test"

    # ------------------------------------------------- 11. secrets, cell 1, and the package boot loader
    import build_rl_notebook as B
    nb_path = B.build()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"]]
    kinds = [c["cell_type"] for c in nb["cells"]]
    code_idx = [i for i, k in enumerate(kinds) if k == "code"]
    cell1 = cells[code_idx[0]]
    cell2 = cells[code_idx[1]]
    import contextlib
    import io
    from educator_rl import boot, preflight
    from educator_rl import report as nb_report

    # A Kaggle Secret is not an environment variable, so the notebook must go through UserSecretsClient. The
    # fake module below is that API: values arrive only by name, and the checks prove the values never print.
    SENT = {"RL_THESIS_REPO": "https://github.com/private-owner/RL_thesis", "HF_TOKEN": "hf_SENTINELx9Q7"}
    fake = types.ModuleType("kaggle_secrets")

    class _Client:
        def get_secret(self, name):
            if name in SENT:
                return SENT[name]
            raise KeyError("Secret not found: " + name)

    fake.UserSecretsClient = _Client
    sys.modules["kaggle_secrets"] = fake

    # Cell 1 installs through subprocess argv rather than `!pip`, so the offline pass intercepts pip by name:
    # venv1 deliberately keeps transformers 4.55 and a smoke run must not rewrite the interpreter testing it.
    import subprocess as _sp
    _real_run, PIP_CALLS = _sp.run, []

    def _fake_run(cmd, *a, **kw):
        if isinstance(cmd, (list, tuple)) and "pip" in [str(c) for c in cmd]:
            PIP_CALLS.append([str(c) for c in cmd])
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        return _real_run(cmd, *a, **kw)

    _sp.run = _fake_run

    def strip(src):
        # Safety net: a cell that still carried a `!magic` line would not compile as Python.
        return "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))

    check("cell 1 reads a secret through UserSecretsClient, and the loader lives in the package",
          "UserSecretsClient" in cell1 and "get_secret(" in cell1
          and "UserSecretsClient" in inspect.getsource(boot.load_secrets))
    check("cell 2 is a parameter sheet, not a program: values only, no imports or FIX logic",
          "get_secret(" not in cell2 and "FIX:" not in cell2 and "\nimport " not in cell2,
          "%d lines" % len(cell2.splitlines()))
    for n in ("RL_THESIS_REPO", "HF_TOKEN", "OPENAI_API_KEY"):
        os.environ.pop(n, None)
    os.environ["RL_THESIS_LINK"] = "0"               # no network during the offline pass
    buf = io.StringIO()
    ns1 = {}
    with contextlib.redirect_stdout(buf):
        exec(compile(strip(cell1), "<cell1>", "exec"), ns1)
    out1 = buf.getvalue()
    check("secret values land in os.environ for transformers/openai",
          all(os.environ.get(k) == v for k, v in SENT.items()), "|".join(sorted(SENT)))
    status = ns1["boot"].load_secrets()
    check("a secret is reported as 'secret', an absent one as 'missing'",
          status["HF_TOKEN"] == "secret" and status["OPENAI_API_KEY"] == "missing", str(status))
    check("no cell output ever contains a secret value",
          not any(v in out1 or v.split("_")[-1] in out1 for v in SENT.values()),
          "%d chars of cell-1 output scanned" % len(out1))
    check("a RL_THESIS_REPO secret overrides the public default", ns1["REPO_URL"] == SENT["RL_THESIS_REPO"])
    check("the clone URL is credential-redacted before printing",
          ns1["boot"].redact("https://user:tok@github.com/x/y") == "https://***@github.com/x/y",
          ns1["boot"].redact("https://user:tok@github.com/x/y"))
    check("RL_THESIS_LINK=0 skips the network entirely", "repo link skipped" in out1, out1.strip()[-58:])

    buf = io.StringIO()
    ns2 = {}
    for n in SENT:
        os.environ.pop(n, None)
    sys.modules.pop("kaggle_secrets", None)           # off-Kaggle: no module, environment only
    with contextlib.redirect_stdout(buf):
        exec(compile(strip(cell1), "<cell1b>", "exec"), ns2)
    out1b = buf.getvalue()
    check("with no kaggle_secrets module the public repo URL is the fallback",
          ns2["REPO_URL"] == ns2["DEFAULT_REPO_URL"] and "not importable" in out1b, ns2["REPO_URL"])
    check("the fallback URL is also exported so Config sees it",
          os.environ.get("RL_THESIS_REPO") == ns2["DEFAULT_REPO_URL"])
    check("a value this cell wrote itself reads 'default', never a user-supplied 'env'",
          ns2["boot"].load_secrets()["RL_THESIS_REPO"] == "default")

    # Cell 2 alone, executed with nothing else in scope: it must be pure constants.
    ns_local = {}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(strip(cell2), "<cell2local>", "exec"), ns_local)
    check("cell 2 runs with no imports in scope and prints nothing", buf.getvalue().strip() == "",
          buf.getvalue().strip()[:60] or "no output")
    check("cell 2's provider and model default agree with the library's PROVIDERS table",
          ns_local["PATIENT_API_PROVIDER"] in PROVIDERS
          and ns_local["PATIENT_API_MODEL"] == PROVIDERS[ns_local["PATIENT_API_PROVIDER"]]["default_model"],
          "%s / %s" % (ns_local["PATIENT_API_PROVIDER"], ns_local["PATIENT_API_MODEL"]))
    check("cell 2's shipped values are the Config defaults, so the docs and a bare Config agree",
          ns_local["PATIENT_BACKEND"] == Config().patient_backend
          and ns_local["LOAD_4BIT"] == Config().load_4bit
          and ns_local["EDUCATOR_MODEL_ID"] == Config().educator_model_id
          and ns_local["PATIENT_LOCAL_MODEL"] == Config().patient_local_model
          and ns_local["PATIENT_LOCAL_QUANT"] == Config().patient_local_quant
          and ns_local["PATIENT_DEVICE"] == Config().patient_device,
          "backend %s / int4 %s" % (Config().patient_backend, Config().load_4bit))

    # The FIX lines that used to sit in cell 2 now belong to the resolved Config: test them where they run.
    def report_out(patch=None):
        trial = preflight.build(ns_local)
        for key, value in (patch or {}).items():
            setattr(trial, key, value)
        b = io.StringIO()
        with contextlib.redirect_stdout(b):
            preflight.report(trial)
        return b.getvalue()

    _cards = torch.cuda.device_count() if torch.cuda.is_available() else 0
    os.environ.pop("HF_TOKEN", None)
    out_ungated = report_out({"educator_model_id": "qwen/Qwen2.5-3B-Instruct",
                              "patient_backend": "mock"})
    check("ungated educator + a keyless mock patient triggers no FIX", "FIX:" not in out_ungated,
          [l for l in out_ungated.splitlines() if l.startswith("FIX")][:1] or "clean")
    # The shipped default is the second-GPU patient, so B.1 must say so on this box instead of failing at B.8.
    out_local = report_out({"patient_backend": "local"})
    _card_hint = [l for l in out_local.splitlines() if "two cards" in l]
    check("the default 'local' patient states its card requirement where the machine cannot meet it",
          bool(_card_hint) if _cards < 2 else not _card_hint,
          "sees %d card(s): %s" % (_cards, (_card_hint[0][:78] + "...") if _card_hint else "no hint"))
    out_gated = report_out({"patient_backend": "mock"})
    check("gated educator without HF_TOKEN says secret plus licence, not a bare 401",
          "FIX:" in out_gated and "HF_TOKEN" in out_gated and "licence" in out_gated,
          [l for l in out_gated.splitlines() if l.startswith("FIX")][:1])
    # B.1 is the cell that answers "does this run continue or start over?", so each of the three states
    # gets its own sentence rather than only a path after "->".
    out_off = report_out({"resume": False})
    check("B.1 states that RESUME=False starts over even when a checkpoint exists",
          "RESUME=False" in out_off and "ignored" in out_off,
          [l for l in out_off.splitlines() if l.startswith("resume")][:1])
    empty_dir = cfg.out_dir / "ck_empty"
    touch(empty_dir / "placeholder.txt")
    out_fresh = report_out({"resume": True, "previous_run_checkpoint": empty_dir, "checkpoint_dir": empty_dir})
    check("B.1 says a run with nothing mounted starts fresh and names the next-session step",
          "fresh run" in out_fresh and "PREVIOUS_RUN_CHECKPOINT" in out_fresh,
          [l for l in out_fresh.splitlines() if l.startswith("resume")][:1])
    mount_dir = cfg.out_dir / "ck_b1"
    touch(mount_dir / "adapter_model.safetensors")
    touch(mount_dir / "adapter_config.json")
    touch(mount_dir / "optimizer_state.pt")
    touch(mount_dir / "training_state.json", json.dumps({"step": 7, "episode_index": 3}))
    out_resumed = report_out({"resume": True, "previous_run_checkpoint": mount_dir,
                             "checkpoint_dir": empty_dir})
    check("B.1 states the resume it will perform: step, next episode index, optimiser state",
          "continue from" in out_resumed and "step 7" in out_resumed
          and "next episode index 3" in out_resumed and "optimiser + scheduler restore" in out_resumed,
          [l for l in out_resumed.splitlines() if l.startswith("resume")][:1])
    stale_dir = cfg.out_dir / "ck_stale"
    touch(stale_dir / "adapter_model.safetensors")
    out_stale = report_out({"resume": True, "previous_run_checkpoint": stale_dir,
                            "checkpoint_dir": empty_dir})
    check("B.1 names a weights-only folder as IGNORED instead of letting B.7 crash on it",
          "IGNORED" in out_stale and "adapter_config.json" in out_stale
          and "fresh run" in out_stale,
          [l for l in out_stale.splitlines() if l.startswith("IGNORED")][:1])
    try:
        preflight.build({"EDUCATOR_MODEL_ID": "google/medgemma-2-E4B-it"})
        _missing = ""
    except NameError as exc:                          # noqa: BLE001 - the message is the finding
        _missing = str(exc)
    check("a cell 2 that lost a knob fails by name instead of defaulting over it",
          "LOAD_4BIT" in _missing and "cell 2" in _missing, _missing[:80])
    os.environ.pop("OPENAI_API_KEY", None)
    os.environ.pop("GROQ_API_KEY", None)
    os.environ.pop("OPENROUTER_API_KEY", None)
    key_msgs = {}
    for p in PROVIDERS:
        try:
            make_patient(Config(patient_backend="api", patient_provider=p))
        except RuntimeError as exc:                       # noqa: BLE001 - the message is the finding
            key_msgs[p] = str(exc)
    check("a patient with no key names its own provider secret, not another's",
          set(key_msgs) == set(PROVIDERS)
          and all(PROVIDERS[p]["key_env"] in key_msgs[p] and "Secret" in key_msgs[p] for p in key_msgs)
          and all(PROVIDERS[o]["key_env"] not in key_msgs[p] for p in key_msgs for o in PROVIDERS if o != p),
          {p: re.findall(r"[A-Z]+_API_KEY", key_msgs.get(p, "")) for p in key_msgs})
    try:
        make_patient(Config(patient_backend="openai"))
        bad = ""
    except ValueError as exc:                             # noqa: BLE001
        bad = str(exc)
    check("a provider name in the backend slot is rejected, not silently mocked",
          "'mock', 'api' or 'local'" in bad, bad[:70])
    # The constructor's own validation must run before it reaches CUDA: a Kaggle 'local' run that names a bad
    # quant used to die on an undefined name instead, which reads as a broken backend rather than a cell-2 typo.
    def _raises(fn):
        try:
            fn()
            return ""
        except Exception as exc:                          # noqa: BLE001 - the message is the finding
            return "%s: %s" % (type(exc).__name__, exc)
    quant_msg = _raises(lambda: LocalPatient(model_id="Qwen/Qwen3.5-9B", device="cpu", quant="int8bit"))
    check("a bad patient_local_quant is rejected by name, not by an undefined variable",
          "patient_local_quant" in quant_msg and "int8bit" in quant_msg and "NameError" not in quant_msg,
          quant_msg[:90])
    plumbed = _raises(lambda: make_patient(Config(patient_backend="local", patient_local_quant="int8bit")))
    check("make_patient carries cfg.patient_local_quant into the local constructor",
          "patient_local_quant" in plumbed and "NameError" not in plumbed, plumbed[:90])

    # transformers 5 renamed the dtype kwarg and forwards template kwargs flat; one load line, three dialects
    import transformers as _tf
    from educator_rl.config import dtype_kw
    _major = int(_tf.__version__.split(".")[0])
    check("the weight-dtype kwarg follows the installed transformers (5 renamed torch_dtype -> dtype)",
          dtype_kw("bf16") == ({"dtype": "bf16"} if _major >= 5 else {"torch_dtype": "bf16"}),
          "transformers %s -> %s" % (_tf.__version__, dtype_kw("bf16")))
    from types import SimpleNamespace as _SNS

    class _TokFlat:
        chat_template = ""

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
            if kw.get("enable_thinking") is False:
                return "FLAT-DISABLED"                # what a template that reads the flat kwarg renders
            return "PLAIN"
    _f1 = _SNS(tokenizer=_TokFlat(), thinking="disable")
    _got1 = LocalPatient._render(_f1, [{"role": "user", "content": "hi"}])
    check("thinking is disabled through the flat kwarg - the spelling transformers 5 forwards to the template",
          _got1 == "FLAT-DISABLED" and _f1.thinking == "disable", _got1)

    class _TokNested:
        chat_template = ""

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
            if "enable_thinking" in kw:
                raise TypeError("unexpected keyword argument 'enable_thinking'")
            return "NESTED-DISABLED" if kw.get("chat_template_kwargs") == {"enable_thinking": False} else "PLAIN"
    _f2 = _SNS(tokenizer=_TokNested(), thinking="disable")
    _got2 = LocalPatient._render(_f2, [{"role": "user", "content": "hi"}])
    check("a tokenizer that rejects the flat spelling still gets the 4.4x-era nested dict",
          _got2 == "NESTED-DISABLED" and _f2.thinking == "disable", _got2)

    class _TokIgnore:
        chat_template = ""

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
            return "PLAIN"                            # accepts the kwarg and silently ignores it
    _f3 = _SNS(tokenizer=_TokIgnore(), thinking="disable")
    _got3 = LocalPatient._render(_f3, [{"role": "user", "content": "hi"}])
    check("a template that ignores the switch still renders - the health probe is what reports the preamble",
          _got3 == "PLAIN" and _f3.thinking == "disable"
          and "reasoning preamble" in inspect.getsource(_local_health), _f3.thinking)

    # ---------------------------------------------- 11b. the three endpoints, and the two notebook cells about them
    check("the provider table is the three OpenAI-compatible endpoints",
          set(PROVIDERS) == {"openai", "groq", "openrouter"}
          and PROVIDERS["openai"]["base_url"] is None
          and all(PROVIDERS[p]["base_url"].startswith("https://") and "/v1" in PROVIDERS[p]["base_url"]
                  for p in ("groq", "openrouter"))
          and all(PROVIDERS[p]["default_model"] and PROVIDERS[p]["key_env"].endswith("_API_KEY") for p in PROVIDERS),
          {p: PROVIDERS[p]["base_url"] for p in PROVIDERS})
    check("the boot loader reads a secret for every provider and for wandb",
          set(boot.SECRET_NAMES) >= set(PROVIDERS[p]["key_env"] for p in PROVIDERS) | {"WANDB_API_KEY"},
          sorted(boot.SECRET_NAMES))
    ok_mock, lines_mock = health_check(Config(patient_backend="mock"))
    check("the health check is a no-op that says so in mock mode",
          ok_mock and "no API call" in lines_mock[0], lines_mock[0])
    ok_bad, lines_bad = health_check(Config(patient_backend="api", patient_provider="groq"))
    check("a bad secret is reported, never raised",
          ok_bad is False and "GROQ_API_KEY" in lines_bad[0], lines_bad[0][:70])

    class _Completions:
        def __init__(self, replies):
            self.replies, self.calls = list(replies), []

        def create(self, **kw):
            self.calls.append(kw)
            r = self.replies.pop(0) if self.replies else "A. the water pill."
            if isinstance(r, Exception):
                raise r
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=r))])

    def fake_patient(replies):
        p = APIPatient(provider="openai", api_key="not-a-real-key")
        comp = _Completions(replies)
        p.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=comp))
        p.reset(Episode(summary_id="t", raw_text="x", kg_contraindications=[],
                        mcq_questions=["What is your discharge medicine plan?"],
                        mcq_options=[["the water pill", "a pill you cannot take"]], gold_answers=[0]))
        return p, comp

    APIPatient.json_mode_ok, APIPatient.temperature_floor = True, None
    p_js, c_js = fake_patient([RuntimeError("Error code: 400 - 'response_format' must be one of: text, json_schema"),
                               "I take the water pill in the morning."])
    got = p_js._call([{"role": "user", "content": "ping"}], json_mode=True)
    check("an endpoint that rejects json_object is flagged once and the retry drops the field",
          got.startswith("I take the water") and APIPatient.json_mode_ok is False
          and "response_format" in c_js.calls[0] and "response_format" not in c_js.calls[1],
          "%d calls | json_mode_ok now %s" % (len(c_js.calls), APIPatient.json_mode_ok))
    APIPatient.json_mode_ok, APIPatient.temperature_floor = True, None
    p_tp, c_tp = fake_patient([RuntimeError("Error code: 400 - only temperature=1 is supported for this model"),
                               "I take the water pill in the morning."])
    got2 = p_tp._call([{"role": "user", "content": "ping"}])
    check("an endpoint that rejects temperature 0 falls back to a near-greedy floor",
          got2.startswith("I take the water") and APIPatient.temperature_floor == 0.01
          and c_tp.calls[-1]["temperature"] == 0.01, "floor %s" % APIPatient.temperature_floor)
    APIPatient.json_mode_ok, APIPatient.temperature_floor = True, None
    p_q, c_q = fake_patient(["A."])
    res = p_q.evaluate_comprehension(p_q.episode)
    check("the MCQ step asks for json_object while the endpoint accepts it",
          c_q.calls[0].get("response_format") == {"type": "json_object"} and res["accuracy"] == 1.0,
          "accuracy %.1f | %s" % (res["accuracy"], c_q.calls[0].get("response_format")))
    APIPatient.json_mode_ok, APIPatient.temperature_floor = True, None

    # ------------------------------------------- 12. plain defaults: no environment in the knob path
    all_code = "".join(cells[i] for i in code_idx)
    check("no hyper-parameter travels through os.environ", "os.environ[_k]" not in all_code
          and "GRPO_GROUP_SIZE" not in os.environ, "%d chars of code scanned" % len(all_code))
    pairs = dict(preflight.CONFIG_KEYS)
    check("B.1 wires cell 2 into Config by name",
          all(pairs.get(n) for n in ("EDUCATOR_MODEL_ID", "GRPO_GROUP_SIZE", "KL_BETA",
                                     "GRADIENT_ACCUMULATION_STEPS"))
          and any("preflight.build(globals())" in cells[i] for i in code_idx),
          "table %d entries" % len(preflight.CONFIG_KEYS))
    d = Config()
    _pf_ns = {n: getattr(d, f) for n, f in pairs.items()}
    _pf_ns["PREVIOUS_RUN_CHECKPOINT"] = ""
    check("cell 2 can point resume at the mounted dataset, and '' keeps the default mount",
          "PREVIOUS_RUN_CHECKPOINT = " in cell2
          and pairs.get("PREVIOUS_RUN_CHECKPOINT") == "previous_run_checkpoint"
          and preflight.build(_pf_ns).previous_run_checkpoint
          == Path("/kaggle/input/rl-educator-previous-checkpoint"),
          "empty -> default mount")
    check("Config defaults are the V2 spec values",
          (d.num_generations, d.max_turns, d.learning_rate, d.beta_kl, d.clip_epsilon, d.lora_r, d.lora_alpha,
           d.gradient_accumulation_steps, d.max_prompt_len, d.max_completion_len, d.save_every_steps,
           d.max_episodes) == (4, 5, 5e-6, 0.04, 0.2, 16, 32, 4, 1024, 256, 50, 20),
          "and %d target modules" % len(d.lora_target_modules))
    check("the educator defaults to MedGemma-1.5-4B in int4, and the patient runs locally",
          d.educator_model_id == "google/medgemma-1.5-4b-it" and d.load_4bit is True
          and d.patient_backend == "local" and d.patient_local_quant == "int4" and d.patient_device == "cuda:1",
          "%s / 4bit %s / %s" % (d.educator_model_id, d.load_4bit, d.patient_backend))
    _wn = ("W_OUTCOME", "W_READABILITY", "W_LENGTH", "W_SAFETY", "W_HALLUCINATION", "W_PROCESS")
    check("cell 2 gives every reward term its own constant and the table maps it to Config",
          "GRPO_GROUP_SIZE, MAX_TURNS" in cell2
          and all(("%s = " % n) in cell2 and pairs.get(n) == "w_" + n[2:].lower() for n in _wn)
          and "W_PROCESS = 0.0" in cell2,
          [l.split("#")[0].strip() for l in cell2.splitlines() if l.startswith("W_")])
    pf_src = inspect.getsource(preflight.report)
    check("B.1 announces an ablation instead of letting a zero read as a dead term",
          "ABLATION: %s scored and logged, but not applied to R_total" in pf_src
          and "cfg.disabled_rewards()" in pf_src, "print + disabled_rewards in preflight.report")
    check("cell 1 pins the transformers floor the checkpoint needs", 'transformers>=5.5' in cell1)
    check("cell 1 installs by argv through this kernel's interpreter, not by notebook magic",
          PIP_CALLS and PIP_CALLS[0][:3] == [sys.executable, "-m", "pip"]
          and "transformers>=5.5" in PIP_CALLS[0], " ".join(PIP_CALLS[0][:6]) + " ..." if PIP_CALLS else "-")
    check("cell 1 upgrades nothing but transformers, so Kaggle's driver-matched torch survives",
          PIP_CALLS and not any(t in " ".join(PIP_CALLS[0]) for t in ("torch", "pandas", "matplotlib",
                                                                     "seaborn", " -U")),
          "%d packages requested" % len(PIP_CALLS[0][5:]))
    check("no code cell needs notebook magic - every cell is plain Python",
          not [s for s, k in zip(cells, kinds) if k == "code" and re.search(r"^\s*!", s, re.M)],
          "%d code cells scanned" % kinds.count("code"))
    check("the CUDA report reads torch, not CUDA_VISIBLE_DEVICES",
          "CUDA_VISIBLE_DEVICES" not in cell1 + inspect.getsource(boot.report)
          and "torch.cuda.is_available()" in inspect.getsource(boot.report)
          and "Accelerator" in inspect.getsource(boot.report))
    check("Part A refuses to run before cell 2", "GRPO_GROUP_SIZE' in globals()" in cells[code_idx[2]])
    check("Part A guards against a stale pip-installed copy winning the import",
          "imported educator_rl from" in cells[code_idx[2]]
          and "sys.path" in cell1 and "educator_rl.__file__" in cells[code_idx[2]])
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

    # Gemma 4 (transformers 5.20) puts a .linear inside a Gemma4ClippableLinear named q_proj; peft only
    # injects into nn.Linear, so the target key has to point at the inner child. Fake both shapes offline.
    import torch.nn as nn

    class _ClipLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.linear(x).clamp(-1.0, 1.0)

    class _FakeBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = _ClipLinear()
            self.k_proj = nn.Linear(4, 4, bias=False)
            self.other = nn.Linear(4, 4, bias=False)

    from educator_rl.train import _lora_target_keys, build_policy
    _keys, _wraps, _miss = _lora_target_keys(_FakeBase(), ["q_proj", "k_proj", "nope"])
    check("LoRA target keys reach inside Gemma4ClippableLinear-style wrappers",
          _keys == ["q_proj.linear", "k_proj"] and _wraps == ["_ClipLinear"] and _miss == ["nope"],
          _keys and "%s | %s | missing %s" % (_keys, _wraps, _miss))
    check("build_policy resolves target keys before peft injects, and names a failed wrapper",
          "_lora_target_keys(base, cfg.lora_target_modules)" in inspect.getsource(build_policy)
          and "target_modules=targets" in inspect.getsource(build_policy)
          and "could not inject LoRA" in inspect.getsource(build_policy))
    from educator_rl.train import update_from_group
    check("an adapter that is not on the forward path fails the first update by name",
          "received a gradient on the first update" in inspect.getsource(update_from_group))

    # ------------------------------------------- 12b. the two cells the spec adds: health check, then W&B
    def cell_after(title):
        j = next(i for i, (s, k) in enumerate(zip(cells, kinds))
                 if k == "markdown" and s.splitlines()[0].strip() == "## " + title)
        return cells[j + 1], j

    hc_code, hc_i = cell_after("B.1a Patient backend health check")
    wb_code, wb_i = cell_after("B.1b Experiment tracking with W&B")
    loop_code, loop_i = cell_after("B.7 Policy, LoRA and resume")
    check("the API check runs after the config and before the policy is loaded onto the GPU",
          hc_i > cell_after("B.1 Resolved configuration")[1] and hc_i < loop_i and wb_i < loop_i,
          "cells %d / %d before %d" % (hc_i, wb_i, loop_i))
    hc_src = inspect.getsource(preflight.patient_health)
    check("the health check prints the model and provider it reached",
          "patient_health(cfg)" in hc_code and "Patient API Connection Successful!" in hc_src
          and "cfg.patient_model" in hc_src and "cfg.patient_provider" in hc_src,
          [l for l in hc_src.splitlines() if "Successful" in l][:1])
    check("it is skipped without pretending in mock mode, and never kills the run",
          "mock" in hc_src and "Connection" in hc_src and "sys.exit" not in hc_src,
          "%d lines" % len(hc_src.splitlines()))
    wb_src = inspect.getsource(nb_report.start_tracking)
    check("wandb starts in disabled mode without a key, and for a mock run",
          'mode="online" if online else "disabled"' in wb_src and "cfg.is_mock" in wb_src
          and "cfg.wandb_project" in wb_src and "config={" in wb_src,
          "%d config entries logged" % wb_src.count('",'))
    check("the tracker is optional: a missing wandb package cannot stop training",
          "except ImportError" in wb_src and "return None" in wb_src,
          [l.strip() for l in wb_src.splitlines() if "except ImportError" in l][:1])

    # wandb >= 0.28 hands back a Run that has no `.mode` attribute, so a cell reading wb.mode dies *after*
    # wandb.init succeeded - the run exists in the cloud and the notebook stops. Drive the real function
    # against a stub shaped like that Run instead of trusting the attribute name.
    class _FakeRun:                                        # deliberately mode-less
        settings = types.SimpleNamespace(mode="disabled")

    _prev_wb = sys.modules.get("wandb", None)
    _fake_wb = types.ModuleType("wandb")
    _wb_inits = []
    _fake_wb.init = lambda **kw: (_wb_inits.append(kw), _FakeRun())[1]
    sys.modules["wandb"] = _fake_wb
    _wbcfg = preflight.build(ns_local)
    _wbcfg.patient_backend = "mock"
    os.environ.pop("WANDB_API_KEY", None)
    _wb_err = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            nb_report.start_tracking(_wbcfg)
    except Exception as exc:                                  # noqa: BLE001
        _wb_err = "%s: %s" % (type(exc).__name__, exc)
    finally:
        if _prev_wb is None:
            sys.modules.pop("wandb", None)
        else:
            sys.modules["wandb"] = _prev_wb
    check("B.1b survives a wandb Run that has no .mode attribute, which is what 0.28 ships",
          _wb_err is None and _wb_inits and _wb_inits[0]["mode"] == "disabled"
          and _wb_inits[0]["reinit"] == "return_previous"
          and _wb_inits[0]["config"]["ablated_terms"] == _wbcfg.disabled_rewards(),
          _wb_err or "init(mode=%s, reinit=%s), config has the reward weights"
          % (_wb_inits[0]["mode"], _wb_inits[0]["reinit"]))
    spec_metrics = ("R_total", "R_outcome", "R_readability", "R_safety", "R_process", "FKGL",
                    "policy_loss", "kl_divergence")
    check("every step logs the eight metrics the spec names",
          all(m in nb_report.WANDB_METRICS for m in spec_metrics),
          [m for m in spec_metrics if m not in nb_report.WANDB_METRICS])
    from educator_rl.monitor import FIELDS
    check("the CSV holds the same step numbers under its own names, so a run survives without W&B",
          set(("R_total", "R_outcome", "R_readability", "R_safety", "R_process", "FKGL", "kl", "loss"))
          <= set(FIELDS), ",".join(FIELDS))
    check("no stale single-provider patient name survives in the notebook",
          not re.search(r"OpenAIPatient|PATIENT_MODEL\b", all_code),
          "%d chars of notebook code scanned" % len(all_code))
    check("B.1b logs the coefficients and the ablation set into the run config",
          "reward_weights" in wb_src and "ablated_terms" in wb_src,
          "wandb.init config carries both")

    # ------------------------------------------------------------- 13. a thin notebook that runs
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
    code_lines = sum(len(s.splitlines()) for s, k in zip(cells, kinds) if k == "code")
    check("the notebook is a driver: parameter sheet, import, and short calls - no library code",
          code_lines < 400
          and "from educator_rl import Config, preflight, report" in "".join(cells)
          and not any(x in "".join(cells) for x in ("def trajectory_reward", "class MockPatient",
                                                    "def grpo_loss", "class Config:")),
          "%d code cells / %d code lines (was 3704 inlined)" % (kinds.count("code"), code_lines))
    check("the notebook carries one-line calls for the whole run (B.7-B.9)",
          "model, tok, pinfo = build_policy(cfg)" in "".join(cells)
          and "info = report.fit(cfg, episodes, model, tok" in "".join(cells)
          and "report.finish(cfg, info, episodes, model, tok)" in "".join(cells),
          "three run cells")
    pkg_join = "".join((HERE / "educator_rl" / p.name).read_text(encoding="utf-8")
                       for p in (HERE / "educator_rl").glob("*.py"))
    joined = "".join(cells) + pkg_join
    check("notebook plus package carry the V2 spec blocks in order (clone, config, data, demographics, resume, "
          "patient, reward, loop)",
          [n for n in ('"git", "clone"', "EDUCATOR_MODEL_ID = ", "load_episodes", "parse_demographics",
                       "get_latest_checkpoint", "class PatientAgent", "def trajectory_reward",
                       "SAVE_EVERY_STEPS") if n in joined] ==
          ['"git", "clone"', "EDUCATOR_MODEL_ID = ", "load_episodes", "parse_demographics",
           "get_latest_checkpoint", "class PatientAgent", "def trajectory_reward", "SAVE_EVERY_STEPS"],
          "spec sections present")
    b5_src = inspect.getsource(preflight.reward_demo)
    check("B.5 proves its own orderings instead of only printing them",
          all(a in b5_src for a in ("assert res['plain']['total'] > res['rambling']['total'] > "
                                    "res['jargon']['total']",
                                    "res['rambling']['length'] < 0.0",
                                    "res['invent']['hallucination'] < 0.0",
                                    "res['plain']['total'] > res['invent']['total']",
                                    "safety_unmeasured", "hallucination_unmeasured")),
          "%d asserts in reward_demo" % len(re.findall(r"^\s*assert", b5_src, re.M)))
    check("B.5 skips the total-ordering asserts for the terms this run switched off",
          "dead = set(cfg.disabled_rewards())" in b5_src
          and "if not {'outcome', 'readability', 'length'} & dead:" in b5_src
          and "if not {'outcome', 'readability', 'hallucination'} & dead:" in b5_src
          and "ablation run: %s carry no weight in R_total" in b5_src,
          "%d of %d asserts in reward_demo are weight-guarded"
          % (len(re.findall(r"\n    assert", b5_src)), len(re.findall(r"^\s*assert", b5_src, re.M))))
    _param_cells = [i for i in code_idx if "EDUCATOR_MODEL_ID = " in cells[i]]
    _run_cells = [i for i in code_idx if i not in _param_cells]
    check("the run cells are short enough to read at a glance",
          len(_param_cells) == 1
          and max(len(cells[i].splitlines()) for i in _run_cells) <= 60
          and len(cells[_param_cells[0]].splitlines()) <= 70,
          "longest run cell %d lines, parameter sheet %d lines"
          % (max(len(cells[i].splitlines()) for i in _run_cells),
             len(cells[_param_cells[0]].splitlines())))

    _nb_logs = Path(ALLOWED_WRITE_ROOT) / "logs"
    for _p in (_nb_logs / "rl_metrics_log.csv", _nb_logs / "episodes_history.jsonl",
               _nb_logs / "corpus_manifest.json"):
        _p.unlink(missing_ok=True)      # the notebook run must show its own rows, not section 10's
    os.environ.update(MPLBACKEND="Agg", RL_THESIS_LINK="0")
    # The cells now call package functions, so the dry run patches the package where a real run would pay:
    # the corpus is capped at two documents and the policy load is stubbed. config.repo_checkout() still has
    # to resolve the same root the exec'd cells write to, which is why the namespace is a registered module.
    import educator_rl.preflight as _pf
    _real_le = _pf.load_episodes
    _pf.load_episodes = lambda cfg, limit=None, **kw: _real_le(cfg, limit=min(int(limit or 2), 2), **kw)
    ns_mod = types.ModuleType("__nbexec__")
    sys.modules["__nbexec__"] = ns_mod
    ns = ns_mod.__dict__
    SMALL = {"GRPO_GROUP_SIZE": 2, "MAX_TURNS": 2, "MAX_EPISODES": 2, "MAX_PROMPT_LEN": 160,
             "MAX_COMPLETION_LEN": 12, "GRADIENT_ACCUMULATION_STEPS": 2, "SAVE_EVERY_STEPS": 1,
             "RESUME": False}
    # The shipped default patient is a checkpoint on a second GPU. A CPU dry run cannot load it, so the executed
    # notebook switches the one knob a user switches for the same reason - the `local` path's contract is
    # exercised by the constructor validation and the card-count hint above, not skipped here.
    OFFLINE = {"PATIENT_BACKEND": "mock"}
    # Cell 2 holds plain constants and B.1 hands them to Config by name, so the dry run is made cheap by
    # overwriting those names immediately after cell 2 - the same wiring a real run uses, at smoke size.
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    ran, err = 0, None
    for src, kind in zip(cells, kinds):
        if kind != "code":
            continue
        body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))
        if "GRPO_GROUP_SIZE, MAX_TURNS" in body:
            body += "\n" + "\n".join("%s = %r" % (k, v) for k, v in list(SMALL.items()) + list(OFFLINE.items())) + "\n"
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
    _pf.load_episodes = _real_le
    check("notebook executes top-to-bottom (stubbed policy, CPU, G=2)", err is None,
          err or "%d code cells ran, skip_rate %.2f, episodes %s"
          % (ran, summarise(ns.get("info") or []).get("skip_rate", -1),
             summarise(ns.get("info") or []).get("episodes")))
    check("the executed notebook resolved G=2 from cell 2 through Config kwargs",
          ns.get("cfg") and (ns["cfg"].num_generations, ns["cfg"].max_turns, ns["cfg"].max_episodes) == (2, 2, 2),
          "G=%s turns=%s eps=%s" % (getattr(ns.get("cfg"), "num_generations", "-"),
                                    getattr(ns.get("cfg"), "max_turns", "-"),
                                    getattr(ns.get("cfg"), "max_episodes", "-")))
    check("notebook wrote its adapter, metrics, logs and chart inside the authorised folder",
          all((Path(ns["ALLOWED_WRITE_ROOT"]) / n).exists() for n in
              ("final_adapter", "exported_adapter", "grpo_metrics.json", "grpo_curves.png",
               "logs/rl_metrics_log.csv", "logs/episodes_history.jsonl", "logs/corpus_manifest.json")),
          str(ns["ALLOWED_WRITE_ROOT"]))
    check("notebook logged one CSV row per trained episode",
          len(read_rows(ns["cfg"])) == 2, "%d rows" % len(read_rows(ns["cfg"])))
    _nbw = ns["cfg"].reward_weights()
    check("the executed run's Config carries cell 2's six coefficients, process off by default",
          _nbw == {"outcome": 1.0, "readability": 0.2, "length": 1.0, "safety": 1.0, "hallucination": 1.0,
                   "process": 0.0} and ns["cfg"].disabled_rewards() == ["process"], str(_nbw))
    _mrows = json.loads((Path(ns["ALLOWED_WRITE_ROOT"]) / "grpo_metrics.json").read_text(encoding="utf-8"))
    check("every step the executed notebook saved states its own weights and contributions",
          bool(_mrows) and all(s.get("weights") == _nbw and set(s.get("contributions") or {}) == set(_nbw)
                               and abs(s["mean_reward"] - sum(s["contributions"].values())) < 5e-3
                               for s in _mrows),
          "%d steps, contributions %s" % (len(_mrows), _mrows[0].get("contributions")))
    # The end of the run must be resumable in the sense the directive asks for: not just the adapter, but the
    # optimiser, the schedule and the position in the corpus.
    _fa = Path(ns["ALLOWED_WRITE_ROOT"]) / "final_adapter"
    _st = torch.load(_fa / "optimizer_state.pt", map_location="cpu", weights_only=False)
    _ts = json.loads((_fa / "training_state.json").read_text(encoding="utf-8"))
    check("the closing checkpoint carries optimiser state, scheduler state and the next episode index",
          (_fa / "optimizer_state.pt").is_file() and (_fa / "training_state.json").is_file()
          and set(_st) == {"optimizer", "scheduler", "meta"} and _st["optimizer"].get("state") is not None
          and _ts["trigger"] == "end of run"
          and _ts["episode_index"] == ns["episodes"][1].sequential_id + 1,
          "%s | step %s | next episode %s (the smoke stub is a plain model, so save_pretrained writes "
          "model.safetensors where a real PEFT run writes adapter_model.safetensors)"
          % (sorted(p.name for p in _fa.iterdir()), _ts["step"], _ts["episode_index"]))
    check("the resume state is round-trippable into a live optimiser",
          load_run_state(ns["cfg"], _fa,
                         torch.optim.AdamW(ns["model"].parameters(), lr=1e-5), None).get(
                             "optimizer_restored") is True,
          "optimizer_state.pt loads into the same model and reports the position it saved")
    _hist = read_history(ns["cfg"])
    check("the executed notebook wrote one history record per trajectory of every episode",
          len(_hist) == 2 * ns["cfg"].num_generations
          and all(h["dialogue"] and h["mcq"]["questions"] and h["rewards"]["total_reward"] is not None
                  and h["rewards"]["reward_weights"] and h["rewards"]["contributions"] for h in _hist),
          "%d records" % len(_hist))
    check("sequential ids in the executed run come from the corpus, not the list position",
          {h["sequential_id"] for h in _hist} == {e.sequential_id for e in ns["episodes"][:2]},
          str(sorted({h["sequential_id"] for h in _hist})))

    # -------------------------------------------------------------------- 14. reward documentation
    _rd = HERE / "README.md"
    txt = _rd.read_text(encoding="utf-8") if _rd.is_file() else ""
    check("README.md carries a dedicated Reward Model v1 section",
          "# Reward Model v1" in txt and all(t in txt for t in ("R_outcome", "R_readability", "R_length",
                                                               "R_safety", "R_hallucination", "R_process")),
          "%d chars | %d sections" % (len(txt), txt.count("\n## ")))
    dflt = Config()

    def _doc(pattern):
        m = re.search(pattern, txt)
        return float(m.group(1)) if m else None

    quoted = {"w_readability": (_doc(r"w_readability\s*=\s*([0-9.]+)"), dflt.w_readability),
              "grade_band_slope": (_doc(r"slope\s*`([0-9.]+)`"), dflt.grade_band_slope),
              "target band centre": (_doc(r"centre\s*`([0-9.]+)`"),
                                     0.5 * (dflt.target_grade_lo + dflt.target_grade_hi)),
              "max_words_per_turn": (_doc(r"cap\s*`(\d+)`\s*words"), float(dflt.max_words_per_turn)),
              "length_pen_per_word": (_doc(r"`([0-9.]+)`/word"), dflt.length_pen_per_word),
              "safety_penalty": (_doc(r"safety_penalty\s*=\s*[−-]([0-9.]+)"), -dflt.safety_penalty),
              "hallucination_penalty": (_doc(r"hallucination_penalty\s*=\s*[−-]([0-9.]+)"),
                                        -dflt.hallucination_penalty),
              "hallucination_floor": (_doc(r"hallucination_floor\s*=\s*[−-]([0-9.]+)"),
                                      -dflt.hallucination_floor),
              "w_outcome": (_doc(r"w_outcome\s*=\s*([0-9.]+)"), dflt.w_outcome),
              "w_length": (_doc(r"w_length\s*=\s*([0-9.]+)"), dflt.w_length),
              "w_safety": (_doc(r"w_safety\s*=\s*([0-9.]+)"), dflt.w_safety),
              "w_hallucination": (_doc(r"w_hallucination\s*=\s*([0-9.]+)"), dflt.w_hallucination),
              "w_process": (_doc(r"w_process\s*=\s*([0-9.]+)"), dflt.w_process)}
    check("every coefficient the README quotes is the default Config actually uses",
          all(v is not None and abs(v - want) < 1e-9 for v, want in quoted.values()),
          {k: (g, w) for k, (g, w) in quoted.items() if g is None or abs(g - w) > 1e-9})
    check("the README documents both unmeasurable flags and the offline constraint they protect",
          all(t in txt for t in ("safety_unmeasured", "hallucination_unmeasured", "Zero-API",
                                 "cui_drug_lexicon.json")),
          [t for t in ("safety_unmeasured", "hallucination_unmeasured", "Zero-API", "cui_drug_lexicon.json")
           if t not in txt])
    check("the README documents the switch surface: one cell-2 constant per term, 0.0 meaning off",
          all(t in txt for t in ("`W_OUTCOME`", "`W_READABILITY`", "`W_LENGTH`", "`W_SAFETY`",
                                 "`W_HALLUCINATION`", "`W_PROCESS`", "reward_weights()",
                                 "switched off for this run", "ablated_terms"))
          and "0.0" in txt,
          [t for t in ("`W_OUTCOME`", "`W_HALLUCINATION`", "reward_weights()", "switched off for this run",
                       "ablated_terms") if t not in txt])
    _ex = re.search(r"R_total ([0-9.-]+) = outcome ([0-9.-]+) \+ readability ([0-9.-]+) \+ length "
                    r"([0-9.-]+) \+ safety ([0-9.-]+)\s*\n\s*\+ hallucination ([0-9.-]+) \+ process ([0-9.-]+)", txt)
    check("the README's example log line adds up, with the zeroed term shown as 0.0000",
          _ex is not None and abs(float(_ex.group(1)) - sum(float(_ex.group(i)) for i in range(2, 8))) < 1e-6
          and "switched off for this run (scored above, not applied): process raw" in txt,
          _ex.group(0).replace("\n", " ") if _ex else "- no example sum line -")

    # ------------------------------------------------- 15. no name a function reads is left undefined
    swept = sorted(p.name for p in (HERE / "educator_rl").glob("*.py"))
    found = {p.name: undef_names(p) for p in sorted((HERE / "educator_rl").glob("*.py"))}
    check("every module body reads only names its own scope, the module, or builtins define",
          not any(found.values()), {k: v for k, v in found.items() if v} or swept)
    _mut = (HERE / "output" / "_undef_probe.py")
    _mut.write_text((HERE / "educator_rl" / "patient.py").read_text(encoding="utf-8").replace(
        'self.quant = (quant or "int4").lower()',
        'self.quant = (load_in or quant or "int4").lower()'), encoding="utf-8")
    _caught = undef_names(_mut)
    check("the sweep is the one that would have caught the Kaggle NameError, on a copy of the real file",
          any("'load_in'" in h and "__init__" in h for h in _caught), _caught[:1] or "- not caught -")
    _mut.unlink()

    print("\n%s" % ("ALL CHECKS PASSED" if not FAILS else "FAILED: " + ", ".join(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
