"""Refresh local RL reports and the generated tables in RL_TRAINING.md."""
from collections import Counter, defaultdict
from html import unescape
import json
from pathlib import Path
import re
from shutil import copyfile
from statistics import mean

import view_logs

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
START = "<!-- Results start -->"
END = "<!-- Results end -->"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_page(page, records):
    messages = [(t["role"], t["text"]) for row in records for t in row["patient_transcript"]]
    shown = [("educator" if role == "teacher" else role, unescape(text))
             for role, text in re.findall(r'<div class="bubble (\w+)" dir="ltr" lang="en">(.*?)</div>', page, re.S)]
    questions = [q["question"] for row in records for q in row["mcq"]["detail"]]
    displayed = [unescape(q) for q in re.findall(r'<p dir="ltr">(.*?)</p>', page, re.S)]
    if (shown != messages or displayed != questions or
            page.count('<details class="episode"') != len(records)):
        raise ValueError("Rendered conversations or questions differ from the history.")


def outcomes(records, category=None):
    counts = Counter()
    for row in records:
        for q in row["mcq"]["detail"]:
            if category and q["category"] != category:
                continue
            result = "E" if q["picked"] == "E" else "correct" if q["picked"] == q["gold"] else "wrong"
            counts[result] += 1
    return counts


def rates(counts):
    total = sum(counts.values())
    if not total:
        return "0 | — | — | —"
    return f"{total:,} | " + " | ".join(f"{counts[k]:,} ({counts[k]/total:.1%})"
                                         for k in ("correct", "wrong", "E"))


def verify_credit(group, config):
    rows = group["rows"]
    mode = group["metrics"].get("credit_mode")
    local = config.get("safety_credit_rule") == "turn_local_v1"
    expected = "skipped" if not rows[0]["group_used"] else (
        "safety_fallback" if not local and any(r["rewards"]["safety_triggered"] for r in rows) else "blend")
    if mode != expected or any(r["credit_mode"] != expected for r in rows):
        raise ValueError("Inconsistent group credit mode.")
    if mode != "blend":
        if any(r.get("turn_credit") for r in rows):
            raise ValueError("Unexpected turn credit outside a blended group.")
        return
    traces = [r["turn_credit"] for r in rows]
    scores = []
    for row in rows:
        reward = row["rewards"]
        score = reward["R"]
        if local and reward["safety_triggered"]:
            score = round(reward["S"] - reward["length_coef"] * reward["E"], 6)
        scores.append(score)
    for row, trace, score in zip(rows, traces, scores, strict=True):
        if (len(trace) != config["max_turns"] or trace[-1]["answers"] != row["mcq"]["picked_letters"]
                or trace[-1]["S"] != row["rewards"]["S"]
                or abs(sum(t["increment"] for t in trace) - score) > 1e-6
                or abs(row["advantage"] - (score - mean(scores))) > 1e-6):
            raise ValueError(f"Invalid replay for {row['trajectory_id']}")
    beta = config["turn_credit_beta"]
    for index, turns in enumerate(zip(*traces, strict=True)):
        baseline = mean(t["return_to_go"] for t in turns)
        for row, turn, score in zip(rows, turns, scores, strict=True):
            expected = (1 - beta) * row["advantage"] + beta * (turn["return_to_go"] - baseline)
            if local:
                reward = row["rewards"]
                flagged = {event["turn"] for event in reward["safety_breaches"]}
                adjustment = (reward["R"] - score) / len(flagged) if index in flagged else 0.0
                if (abs(turn["teaching_advantage"] - expected) > 1e-6
                        or abs(turn["safety_adjustment"] - adjustment) > 1e-6):
                    raise ValueError(f"Invalid safety credit for {row['trajectory_id']}")
                if index in flagged:
                    expected = min(expected + adjustment, -0.1)
            if abs(turn["advantage"] - expected) > 1e-6:
                raise ValueError(f"Invalid turn advantage for {row['trajectory_id']}")


def audit(run):
    folder = run / "logs"
    groups, warnings = view_logs.read_logs(folder)
    records = [row for _, group in groups for row in group["rows"]]
    settings, summary = load(run / "run_settings.json"), load(run / "summary.json")
    config = settings["config"]
    ids = [str(x["doc_id"]) for x in load(folder / "corpus_manifest.json")]
    if (warnings or ids != [key[1] for key, _ in groups] or len(ids) != summary["notes"]
            or any(len(group["rows"]) != config["num_generations"] for _, group in groups)):
        raise ValueError(f"{run.name}: inconsistent history, manifest or metrics.")
    if config.get("turn_credit_beta"):
        for _, group in groups:
            verify_credit(group, config)
    for row in records:
        reward = row["rewards"]
        quiz = row["mcq"]
        questions = quiz["detail"]
        score = sum(q["weight"] * q["s"] for q in questions) / sum(q["weight"] for q in questions)
        expected = config["unsafe_reward"] if reward["safety_triggered"] else reward["S"] - config["length_coef"] * reward["E"]
        if (abs(score - reward["S"]) > 1e-6 or abs(expected - reward["R"]) > 1e-6 or
                quiz["picked_letters"] != [q["picked"] for q in questions]):
            raise ValueError(f"{run.name}: inconsistent grading for {row['trajectory_id']}")
    for key in ("S", "R", "E"):
        # Group metrics are rounded before aggregation into summary.json.
        if abs(mean(float(group["metrics"][key]) for _, group in groups) - summary[key]) > 1e-6:
            raise ValueError(f"{run.name}: {key} mismatch")
    if summary["optimizer_updates"] != sum(group["metrics"]["weights_updated"] == "1" for _, group in groups):
        raise ValueError(f"{run.name}: optimizer update mismatch")
    page = view_logs.write_report(folder)
    verify_page(page.read_text(encoding="utf-8"), records)
    snapshot = f"view_logs_{run.name}_v{view_logs.REPORT_VERSION}.py"
    for filename in (snapshot, "view_logs.py"):
        copyfile(view_logs.__file__, folder / filename)
    print(f"{run.name}: verified {len(records)} dialogues, {sum(outcomes(records).values())} questions")
    return settings, summary, records, ids, snapshot


def results(runs):
    all_rows = [r for _, _, rows, _, _ in runs for r in rows]
    ids = [doc for _, _, _, docs, _ in runs for doc in docs]
    questions = sum(outcomes(all_rows).values())
    hours = sum(s["seconds"] for _, s, *_ in runs) / 3600
    updates = sum(s["optimizer_updates"] for _, s, *_ in runs)
    flags = sum(r["rewards"]["safety_triggered"] for r in all_rows)
    messages = sum(len(r["patient_transcript"]) for r in all_rows)
    lines = [f"Across {len(runs)} completed runs, the training logs cover "
             f"**{len(ids)} summary visits** ({len(set(ids))} unique), {len(all_rows):,} dialogues and "
             f"{questions:,} graded questions. The optimizer made **{updates} updates**. "
             f"Logged training time was **{hours:.2f} h**. Safety overrode {flags} dialogue rewards. "
             f"The HTML reports reproduce all {messages:,} transcript messages.",
             "", "### Run history", "",
             "| Run | Previous | Original indices¹ | Notes | Updates | LR | Words | Blend β | Commit² | Hours | Peak GiB |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    scores = ["### Training outcomes", "",
              "| Run | Dialogues | S | E (length) | R | Safety flags | Words/turn | FKGL |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    quizzes = ["### Question outcomes", "",
               "| Run | Questions | Correct | Wrong | Scored E |",
               "|---|---:|---:|---:|---:|"]
    changes = ["### Recorded rule versions", "",
               "| Run | Safety | Exam | Educator prompt | Patient memory |",
               "|---|---|---|---|---|"]
    abstentions = ["### How E was recorded", "",
                   "| Run | Total E | Unknown at recall | Explicit E | Invalid or absent | Skipped exam items |",
                   "|---|---:|---:|---:|---:|---:|"]
    safety = ["### Safety audit", "",
              "| Run | Flagged dialogues | Hard events | Review events | Hard reasons |",
              "|---|---:|---:|---:|---|"]
    ner = ["### CPU entity audit", "",
           "| Run | Groups audited | Spans | Review candidates | CPU seconds | Share of logged time |",
           "|---|---:|---:|---:|---:|---:|"]
    credit = []
    categories = defaultdict(list)
    validations = []
    links = []
    for settings, s, rows, docs, snapshot in runs:
        name = settings["run_name"]
        if s.get("turn_credit"):
            c = s["turn_credit"]
            credit.append(f"| {name} | {c['beta']} | {c['blended_groups']} | {c['safety_fallback_groups']} | "
                          f"{c.get('safety_blended_groups', 0)} | "
                          f"{c['replay_exams']} | {c['replay_seconds']/60:.1f} | {c['mean_abs_turn_advantage']:.3f} |")
        previous = Path(settings["previous"]).parent.name if settings.get("previous") else "Base"
        indices = f"{rows[0]['sequential_id'] + 1}–{rows[-1]['sequential_id'] + 1}"
        label = f"[{name}](output/{name}/logs/report.html)"
        commit = (settings.get("git_commit") or "—")[:8]
        peak = f"{s['peak_vram_gib']:.2f}" if s.get("peak_vram_gib") is not None else "—"
        cfg = settings["config"]
        beta = cfg.get("turn_credit_beta", 0.0)
        lines.append(f"| {label} | {previous} | {indices} | {len(docs)} | {s['optimizer_updates']} | "
                     f"{cfg['learning_rate']:.0e} | {cfg['word_budget']} | {beta:g} | {commit} | "
                     f"{s['seconds']/3600:.2f} | {peak} |")
        risk = sum(row["rewards"]["safety_triggered"] for row in rows)
        scores.append(f"| {name} | {len(rows)} | {s['S']:.3f} | {s['E']:.3f} | {s['R']:.3f} | "
                      f"{risk} ({risk/len(rows):.1%}) | {s['words_per_turn']:.1f} | {s['fkgl']:.2f} |")
        quizzes.append(f"| {name} | {rates(outcomes(rows))} |")
        exams = s.get("exam_counts", {})
        evidence = [item for row in rows for item in row["mcq"].get("evidence", [])]
        direct = sum(item.get("choice") == "E" for item in evidence) if evidence else exams.get("direct_e", "—")
        skipped = sum(len(row["mcq"]["detail"]) for row in rows if row["mcq"].get("skipped_empty_memory"))
        abstentions.append(f"| {name} | {outcomes(rows)['E']} | {exams.get('recall_unknown', '—')} | "
                           f"{direct} | {exams.get('invalid_answers', '—')} | {skipped} |")
        reasons = Counter(event.get("reason", "unlabelled") for row in rows
                          for event in row["rewards"].get("safety_breaches", []))
        review = sum(len(row["rewards"].get("safety_review", [])) for row in rows)
        breakdown = ", ".join(f"{key} × {n}" for key, n in reasons.most_common()) or "—"
        safety.append(f"| {name} | {risk} | {sum(reasons.values())} | {review} | {breakdown} |")
        if s.get("ner_groups"):
            spans = [span for row in rows for turn in row["dialogue"] for span in turn.get("ner_entities") or []]
            candidates = sum(bool(span.get("review")) for span in spans)
            if candidates != s["ner_candidates"]:
                raise ValueError(f"{name}: entity review count mismatch")
            ner.append(f"| {name} | {s['ner_groups']} | {len(spans)} | {candidates} | "
                       f"{s['ner_seconds']:.2f} | {s['ner_seconds']/s['seconds']:.2%} |")
        rules = settings.get("reward_rules", {})
        versions = [rules.get(k, "—") for k in ("safety", "exam", "educator_prompt", "patient_memory")]
        changes.append(f"| {name} | " + " | ".join(versions) + " |")
        categories[(*versions, cfg["word_budget"], beta)].append((name.removeprefix("train_"), rows))
        links.append(f'<tr><td><a href="{name}/logs/report.html">{name}</a></td><td>{len(docs)}</td>'
                     f'<td>{len(rows)}</td><td>{sum(outcomes(rows).values())}</td><td>{s["R"]:.3f}</td>'
                     f'<td><a href="{name}/logs/{snapshot}">{snapshot}</a></td></tr>')
        for phase in ("before", "after"):
            path = OUTPUT / name / f"validation_{phase}.json"
            if path.exists():
                val = load(path)
                m = val["metrics"]
                validations.append(f"| {name} | {phase} | {len(val['episodes'])} | {m['S']:.3f} | "
                                   f"{m['E']:.3f} | {m['R']:.3f} | {m['correct_rate']:.1%} | "
                                   f"{m['abstention_rate']:.1%} | {m['safety_triggered']:.1%} |")
    index = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>RL reports</title>'
             '<style>body{font:16px system-ui;margin:4% auto;max-width:950px;color:#152e3d}'
             'td,th{padding:10px;text-align:left;border-bottom:1px solid #dce5e9}a{color:#00666a}</style>'
             '<h1>RL training reports</h1><p>Open a run to search its conversations, memory and quiz results.</p>'
             '<table><tr><th>Run</th><th>Notes</th><th>Dialogues</th><th>Questions</th><th>Mean R</th>'
             '<th>Offline generator</th></tr>' + "".join(links) + '</table></html>')
    (OUTPUT / "reports.html").write_text(index, encoding="utf-8")
    lines += ["", "¹ One-based positions in the frozen training order. Exclusions can create gaps.",
              "² First eight characters of the recorded Git commit. Runtime sums group seconds. Peak is the historical educator allocation, recorded through 020 only.",
              "", *scores, "", *quizzes, "", *abstentions, "",
              "The evidence-ID protocol also converted unsupported or invalid choices to E. "
              "A dash indicates missing or inapplicable detail. Skipped items count every question in an empty-memory exam.",
              "", *safety, "", "Events count individual findings. A dialogue can contain several events. "
              "A zero review count can reflect an older logging format.",
              "", *ner, "", *changes, "", "— means the run did not record that version.",
              ""]
    if credit:
        lines += ["", "### Snapshot replay and turn credit", "",
                  "| Run | Blend | Blended groups | Safety fallback | Blended with safety flags | Replayed exams | Replay minutes | Mean absolute turn advantage |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|", *credit]
    lines += ["", "### Category results by recorded protocol", "",
              "| Runs | Category | Questions | Correct | Wrong | Scored E |",
              "|---|---|---:|---:|---:|---:|"]
    for protocol_runs in categories.values():
        names = ", ".join(name for name, _ in protocol_runs)
        rows = [r for _, batch in protocol_runs for r in batch]
        for cat in view_logs.CATEGORIES:
            lines.append(f"| {names} | {cat} | {rates(outcomes(rows, cat))} |")
    lines += ["", "### Available validation results", "",
              "| Run | Phase | Notes | S | E (length) | R | Correct | Scored E | Safety flags |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|", *validations]
    return "\n".join(lines)


def main():
    thesis = ROOT / "RL_TRAINING.md"
    content = thesis.read_text(encoding="utf-8")
    before, _, remaining = content.partition(START)
    _, _, after = remaining.partition(END)
    if not remaining or END not in remaining:
        raise ValueError("Missing results markers in RL_TRAINING.md")
    runs = [audit(p.parent) for p in sorted(OUTPUT.glob("train_*/summary.json"))]
    if not runs:
        raise ValueError("No completed runs found.")
    tables = results(runs)
    copyfile(view_logs.__file__, OUTPUT / "view_logs.py")
    thesis.write_text(before + START + "\n\n" + tables + "\n\n" + END + after, encoding="utf-8")


if __name__ == "__main__":
    main()
