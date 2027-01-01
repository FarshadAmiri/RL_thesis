"""Generate a self-contained offline report from an educator_rl logs directory."""
import argparse
import csv
from html import escape
import json
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

REPORT_VERSION = "2.1"
CATEGORIES = {"warning": "هشدار", "medicine": "دارو", "cause": "علت بیماری",
              "followup": "پیگیری", "home": "مراقبت در خانه"}


def esc(value):
    return escape(str(value if value is not None else ""))


def number(value):
    return "—" if value in ("", None) else f"{float(value):.3f}"


def log_file(folder, *names):
    for name in names:
        path = folder / name
        if path.is_file():
            return path
    # Some downloaded files retain a signed URL query after the extension.
    matches = [p for p in folder.iterdir() if p.name.partition("?")[0] in names and p.is_file()]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous log files in {folder}. Keep one canonical copy of {names[0]}.")
    return matches[0] if matches else None


def read_logs(folder):
    history = log_file(folder, "episodes_history.jsonl", "episodes_history.json")
    metrics = log_file(folder, "rl_metrics_log.csv")
    groups = {}
    warnings = []
    if not history:
        raise ValueError(f"Missing episode history in {folder}. A metrics CSV alone cannot show conversations.")
    content = history.read_text(encoding="utf-8-sig").strip()
    # The .json downloads in runs 012 and 014 contain one JSON object per line.
    if content.startswith("["):
        records = json.loads(content)
    else:
        records = [json.loads(line) for line in content.split("\n") if line.strip()]
    if not records:
        raise ValueError(f"Empty episode history in {history}")
    for record in records:
        key = (str(record["step"]), str(record["doc_id"]))
        if not record.get("dialogue") and not record.get("patient_transcript"):
            raise ValueError(f"Missing conversation for step {key[0]}, document {key[1]}")
        groups.setdefault(key, {"rows": [], "metrics": {}})["rows"].append(record)
    if metrics:
        with metrics.open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                key = (row["step"], row["doc_id"])
                groups.setdefault(key, {"rows": [], "metrics": {}})["metrics"] = row
    if any(not g["rows"] or not g["metrics"] for g in groups.values()):
        warnings.append("تاریخچهٔ مکالمات و معیارهای آموزش برای همهٔ خلاصه‌ها هم‌پوشانی ندارند.")
    return sorted(groups.items(), key=lambda entry: int(entry[0][0])), warnings


def memory_view(memory):
    items = []
    for category, entries in memory.items():
        for item in entries:
            items.append(f'<li><span>{esc(CATEGORIES.get(category, category))}</span> '
                         f'<bdi dir="ltr">{esc(item.get("id"))}</bdi> '
                         f'<bdi dir="ltr">{esc(item.get("text"))}</bdi></li>')
    return '<ul class="memory">' + "".join(items) + "</ul>" if items else "حافظه خالی است."


def bubble(role, text):
    return f'<div class="bubble {role}" dir="ltr" lang="en">{esc(text)}</div>'


def dialogue_view(record):
    transcript = record.get("patient_transcript") or []
    if not record.get("dialogue"):
        return "".join(bubble("patient" if t["role"] == "patient" else "teacher", t["text"])
                       for t in transcript)
    parts = []
    if transcript and transcript[0].get("role") == "patient":
        parts.append(bubble("patient", transcript[0].get("text")))
    credit = record.get("turn_credit") or []
    for index, turn in enumerate(record.get("dialogue", []), 1):
        parts.append(f'<div class="turn">نوبت {index}</div>')
        if index <= len(credit):
            item = credit[index - 1]
            answers = " · ".join(item["answers"])
            safety = (f' · A₀ {number(item["teaching_advantage"])} · Δsafe {number(item["safety_adjustment"])}'
                      if item.get("safety_adjustment") else "")
            parts.append(f'<div class="meta">آزمون حافظه و مزیت نوبت <bdi dir="ltr">'
                         f'S {number(item["S"])} · ΔS {number(item["delta_S"])} · '
                         f'r {number(item["increment"])} · G {number(item["return_to_go"])} · '
                         f'A {number(item["advantage"])}{safety} · {esc(answers)}</bdi></div>')
        parts.append(bubble("teacher", turn.get("educator")))
        if turn.get("ner_entities"):
            spans = " · ".join(f'{item["label"]}: {item["text"]}' for item in turn["ner_entities"])
            for item in turn["ner_entities"]:
                if item.get("review"):
                    parts.append(f'<aside>نام داروی احتمالی، بدون جریمه · <bdi dir="ltr">{esc(item["text"])}</bdi></aside>')
            parts.append(f'<details class="trace"><summary>تشخیص موجودیت‌های پزشکی</summary>'
                         f'<bdi dir="ltr">{esc(spans)}</bdi></details>')
        for field, label in (("safety_breaches", "هشدار ایمنی · جریمه"),
                             ("safety_review", "نیاز به بررسی، بدون جریمه")):
            for event in turn.get(field) or []:
                reason = " · ".join(str(event[key]) for key in ("drug", "value", "unit", "reason")
                                    if event.get(key) is not None)
                source = " · ".join(event.get("source") or [])
                parts.append(f'<aside>{label} · <bdi dir="ltr">{esc(reason)}</bdi><br>'
                             f'<bdi dir="ltr">{esc(event.get("sentence"))}</bdi>'
                             f'<div dir="ltr">{esc(source)}</div></aside>')
        if turn.get("patient"):
            parts.append(bubble("patient", turn["patient"]))
        stats = turn.get("memory_stats") or {}
        confused = (turn.get("memorize") or {}).get("not_understood") or []
        items = memory_view(turn.get("memory_after") or {})
        duplicates = f' · تکراری {stats["duplicates"]}' if stats.get("duplicates") else ""
        parts.append(f'<details class="trace"><summary>حافظهٔ این نوبت · '
                     f'ثبت {esc(stats.get("kept"))} · حذف {esc(stats.get("dropped"))} · '
                     f'تغییر {esc(stats.get("degraded"))}{duplicates}</summary>{items}'
                     f'<bdi dir="ltr">{esc(", ".join(confused))}</bdi></details>')
    return "".join(parts)


def quiz_counts(questions):
    correct = sum(q.get("picked") == q.get("gold") for q in questions)
    unknown = sum(q.get("picked") == "E" for q in questions)
    return correct, len(questions) - correct - unknown, unknown


def quiz_view(record):
    quiz = record.get("mcq") or {}
    questions = quiz.get("detail") or record.get("rewards", {}).get("mcq_detail", [])
    correct, wrong, unknown = quiz_counts(questions)
    parts = [f'<h3>آزمون بیمار · {correct} درست · {wrong} غلط · {unknown} نمی‌دانم</h3>']
    if quiz.get("skipped_empty_memory"):
        parts.append("<aside>آزمون به دلیل خالی بودن حافظه اجرا نشد.</aside>")
    for index, q in enumerate(questions, 1):
        picked, gold = q.get("picked"), q.get("gold")
        status = "درست" if picked == gold else "نمی‌دانم" if picked == "E" else "غلط"
        category = CATEGORIES.get(q.get("category"), q.get("category"))
        parts.append(f'<section class="quiz"><small>{index} · {esc(category)} · وزن {esc(q.get("weight"))}'
                     f' · {status} · امتیاز {number(q.get("s"))}</small>'
                     f'<div class="answer">پاسخ بیمار <bdi>{esc(picked)}</bdi> · '
                     f'کلید آزمون <bdi>{esc(gold)}</bdi></div>'
                     f'<p dir="ltr">{esc(q.get("question"))}</p>')
        options = [*q.get("options", []), quiz.get("e_option") or "The nurse did not tell me."]
        for i, option in enumerate(options):
            letter = chr(65 + i)
            badge = ("✓ کلید آزمون" if letter == gold else "") + (" · انتخاب بیمار" if letter == picked else "")
            style = "selected " if letter == picked else ""
            style += "right" if letter == gold else "unknown" if letter == picked == "E" else "wrong" if letter == picked else ""
            parts.append(f'<div class="option {style}" dir="ltr">{letter}. {esc(option)}'
                         f'<bdi dir="rtl">{badge}</bdi></div>')
        letters = quiz.get("raw_letters") or []
        recalled = quiz.get("recalled") or []
        if index <= len(recalled) and index - 1 not in quiz.get("recall_invalid", []):
            answer = recalled[index - 1]
            if answer:
                parts.append(f'<small>یادآوری پیش از دیدن گزینه‌ها · <bdi dir="ltr">{esc(answer)}</bdi></small>')
            else:
                parts.append('<small>بیمار پیش از دیدن گزینه‌ها پاسخ را به یاد نیاورد.</small>')
        if index <= len(letters) and letters[index - 1] is None:
            parts.append('<small>پاسخ نامعتبر یا غایب، به‌صورت E امتیازدهی شد.</small>')
        evidence = quiz.get("evidence") or []
        if index <= len(evidence):
            item = evidence[index - 1]
            if item.get("accepted"):
                parts.append(f'<small>شاهد حافظه <bdi dir="ltr">{esc(item["memory_id"])} · '
                             f'{esc(item["memory_text"])}</bdi></small>')
            elif item.get("choice") == "E":
                parts.append('<small>بیمار خودش گزینهٔ E را انتخاب کرد.</small>')
            else:
                reason = {"unsupported": "شاهد ناکافی", "invalid_id": "شناسهٔ نامعتبر",
                          "invalid_answer": "پاسخ نامعتبر"}.get(item.get("reason"), "شاهد نامعتبر")
                parts.append(f'<small>پاسخ اولیه <bdi>{esc(item.get("choice"))}</bdi> · {reason} · ثبت شده به‌صورت E '
                             f'<bdi dir="ltr">{esc(item.get("memory_text"))}</bdi></small>')
        parts.append("</section>")
    return "".join(parts)


def episode_view(record):
    reward = record.get("rewards") or {}
    persona = record.get("persona") or {}
    group = int(record.get("group", 0)) + 1
    safety = bool(reward.get("safety_triggered"))
    score = float(reward.get("R") or 0)
    label = "خطای ایمنی" if safety else "بدون هشدار"
    gender = {"man": "مرد", "woman": "زن"}.get(persona.get("gender"), "")
    memory = memory_view(record.get("final_memory") or {})
    return f'''<details class="episode" data-score="{score}" data-risk="{int(safety)}">
    <summary><strong>گفت‌وگو {group}</strong><bdi dir="ltr">R {number(score)}</bdi>
    <bdi dir="ltr">S {number(reward.get("S"))}</bdi><bdi dir="ltr">E {number(reward.get("E"))}</bdi>
    <span class="risk{int(safety)}">{label}</span></summary>
    <div class="meta">{gender} {esc(persona.get("age"))} ساله · میانگین کلمات مربی {esc(reward.get("words_per_turn"))}
    · مزیت گروهی <bdi>{number(record.get("advantage"))}</bdi> · <bdi>{esc(record.get("trajectory_id"))}</bdi></div>
    <div class="columns"><div class="chat"><h3>مکالمه</h3>{dialogue_view(record)}</div>
    <div class="analysis"><h3>حافظهٔ نهایی</h3>{memory}{quiz_view(record)}</div></div></details>'''


def report(folder):
    groups, warnings = read_logs(folder)
    records = [row for _, group in groups for row in group["rows"]]
    metrics = [g["metrics"] for _, g in groups if g["metrics"]]
    def average(key):
        values = [float(m[key]) for m in metrics if m.get(key)]
        if not values:
            values = [float(r["rewards"][key]) for r in records if r.get("rewards", {}).get(key) is not None]
        return mean(values) if values else None

    risk = sum(bool(r.get("rewards", {}).get("safety_triggered")) for r in records)
    updates = sum(m.get("weights_updated") == "1" for m in metrics)
    times = [float(m["seconds"]) for m in metrics if m.get("seconds")]
    duration = f"{sum(times)/3600:.2f} ساعت" if times else "—"
    questions = [q for row in records for q in (row.get("mcq", {}).get("detail") or
                                                 row.get("rewards", {}).get("mcq_detail", []))]
    correct, wrong, unknown = quiz_counts(questions)
    if questions:
        counts = [("پاسخ درست", correct), ("پاسخ غلط", wrong), ("نمی‌دانم (E)", unknown)]
        counts = [(label, f"{count} · {count / len(questions):.1%}") for label, count in counts]
        counts.append(("کل پرسش‌ها", len(questions)))
        evidence = [item for row in records for item in row.get("mcq", {}).get("evidence", [])]
        letters = [letter for row in records for letter in row.get("mcq", {}).get("raw_letters", [])]
        if letters:
            unknown_recall = sum(answer is None and i not in row["mcq"].get("recall_invalid", [])
                                 for row in records for i, answer in enumerate(row.get("mcq", {}).get("recalled", [])))
            if any(row.get("mcq", {}).get("recalled") for row in records):
                counts.append(("نامعلوم پیش از گزینه‌ها", unknown_recall))
            counts.append(("انتخاب مستقیم E", sum(
                letter == "E" and (not row["mcq"].get("recalled") or bool(row["mcq"]["recalled"][i]))
                for row in records for i, letter in enumerate(row.get("mcq", {}).get("raw_letters", [])))))
            counts.append(("پاسخ نامعتبر یا غایب", letters.count(None)))
        if evidence:
            counts.append(("انتخاب مستقیم E", sum(item.get("choice") == "E" for item in evidence)))
            counts.append(("تبدیل به E", sum(not item.get("accepted") and item.get("choice") != "E"
                                              for item in evidence)))
        skipped = sum(row.get("mcq", {}).get("skipped_empty_memory", False) for row in records)
        if skipped:
            counts.append(("آزمون اجرا نشده", skipped))
    else:
        counts = []
    cards = [("خلاصه‌ها", len(groups)), ("گفت‌وگوها", len(records)), ("میانگین پاداش R", number(average("R"))),
             ("نمرهٔ بیمار S", number(average("S"))), ("خطای ایمنی", f"{risk} / {len(records)}"),
             ("به‌روزرسانی وزن‌ها", updates if metrics else "—"), ("زمان آموزش", duration)]
    summary = "".join(f'<div><small>{key}</small><strong>{value}</strong></div>' for key, value in cards + counts)
    charts, sections = [], []
    for (step, doc), group in groups:
        rows, metric = group["rows"], group["metrics"]
        index = int(step) + 1
        score = metric.get("R")
        if not score and rows:
            score = mean(r["rewards"]["R"] for r in rows)
        value = float(score or 0)
        height = min(abs(value) * 50, 50)
        side = "bottom" if value >= 0 else "top"
        charts.append(f'<a href="#step-{index}" title="{esc(doc)} · R {number(score)}">'
                      f'<i style="{side}:50%;height:{height:.2f}%" class="{side}"></i><span>{index}</span></a>')
        times = [("مربی", float(metric["rollout_seconds"]) - float(metric["patient_seconds"])),
                 ("بیمار", float(metric["patient_seconds"]))] if metric.get("patient_seconds") and metric.get("rollout_seconds") else []
        if metric.get("backward_seconds"):
            times.append(("پس‌انتشار", float(metric["backward_seconds"])))
        breakdown = " · ".join(f"{key} {seconds:.0f} ثانیه" for key, seconds in times)
        if metric:
            breakdown += f' · کل {esc(metric.get("seconds"))} ثانیه · KL {number(metric.get("kl"))}'
        if metric.get("credit_mode") == "blend":
            breakdown += f' · بازآزمون حافظه {number(metric["replay_seconds"])} ثانیه'
        elif metric.get("credit_mode") == "safety_fallback":
            breakdown += ' · مزیت کل گفت‌وگو به دلیل هشدار ایمنی گروه'
        episodes = "".join(episode_view(r) for r in rows) or "<p>مکالمه‌ای ثبت نشده است.</p>"
        sections.append(f'''<article id="step-{index}">
        <header><h2>خلاصهٔ {index} <bdi>{esc(doc)}</bdi></h2>
        <bdi dir="ltr">R {number(score)} · S {number(metric.get("S"))} · E {number(metric.get("E"))}</bdi></header>
        <div class="meta">{breakdown}</div>{episodes}</article>''')
    name = folder.parent.name if folder.name == "logs" else folder.name
    return PAGE.replace("@VERSION@", REPORT_VERSION).replace("@NAME@", esc(name)).replace("@CARDS@", summary).replace(
        "@CHART@", "".join(charts)).replace("@WARN@", "".join(f"<aside>{esc(w)}</aside>" for w in warnings)
        ).replace("@GROUPS@", "".join(sections))


PAGE = """<!doctype html>
<html lang="fa" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>گزارش آموزش · @NAME@</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#152e3d;font:15px/1.8 Tahoma,Arial,sans-serif}
main{max-width:1220px;margin:auto;padding:28px 20px}h1,h2,h3,p{margin:0}h1{font-size:25px}h2{font-size:18px}h3{font-size:16px;margin-bottom:12px}
bdi,small{font-variant-numeric:tabular-nums}small,.meta{color:#526a77;font-size:13px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:10px;margin:20px 0}
.cards div,article,.plot{background:white;border:1px solid #dce5e9;border-radius:14px;padding:15px}
.cards strong{display:block;font-size:21px;color:#114c55;direction:ltr;text-align:right}
.plot{padding:18px 22px}.chart{direction:ltr;display:flex;gap:3px;height:135px;margin:15px 0 26px;background:linear-gradient(transparent 49.5%,#b4c6cc 49.5% 50.5%,transparent 50.5%)}
.chart a{position:relative;flex:1;min-width:16px;text-align:center;text-decoration:none;color:#476071}
.chart a:hover{background:#edf5f6}.chart i{position:absolute;left:15%;width:70%;border-radius:4px;min-height:2px}
.bottom{background:#158474}.top{background:#cd625a}.chart span{position:absolute;top:100%;left:0;width:100%;font-size:12px}
.scroll{overflow-x:auto}.tools,header,summary{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.tools{position:sticky;top:0;padding:14px 0;background:#f3f6f7;z-index:1}
input,select,button{padding:10px 12px;border:1px solid #cfdbdf;background:white;border-radius:8px;font:inherit;color:inherit}
input{flex:1;min-width:180px}button,summary{cursor:pointer}button:hover{background:#dcebed}
article{margin:12px 0;scroll-margin-top:94px}header{justify-content:space-between}
article h2 bdi{color:#597381;font-weight:400;margin-right:8px}article>.meta{margin:6px 0 13px}
.episode{border-top:1px solid #e1e9ed}summary{padding:12px 0;list-style:none}summary::-webkit-details-marker{display:none}
summary:before{content:'‹';color:#20837a;font-size:21px;line-height:1}details[open]>summary:before{transform:rotate(-90deg)}
.episode summary bdi{min-width:85px}.risk1,.risk0{margin-right:auto;font-size:13px;padding:1px 10px;border-radius:14px}
.risk1,aside,.wrong{color:#973a33;background:#fff0ee}.risk0,.right{color:#126657;background:#e6f4f0}
.columns{display:grid;grid-template-columns:1.15fr 1fr;gap:24px;padding-top:16px}
.chat,.analysis{min-width:0}.bubble{font:16px/1.55 Arial,sans-serif;white-space:pre-wrap;overflow-wrap:anywhere;padding:14px;border-radius:14px;max-width:92%;margin:7px 0}
.teacher{background:#e5f1fb;margin-right:auto;border-top-left-radius:2px}.patient{background:#e5f5ee;margin-left:auto;border-top-right-radius:2px}
.bubble:before{font: bold 12px Arial;display:block;margin-bottom:6px;color:#275775}.teacher:before{content:'Educator'}.patient:before{content:'Patient';color:#166553}
.turn{font-size:12px;color:#607985;text-align:center;margin:10px 0}.trace{font-size:12px;color:#526a77}.trace summary{padding:5px 0}
aside{padding:10px 12px;border-radius:8px;margin:8px 0}.memory{padding:0;list-style:none;margin:0 0 18px;font:14px/1.7 Arial}
.memory span{display:inline-block;color:#436778;font-size:12px;margin-left:6px}.quiz{border-top:1px solid #dde7eb;padding:12px 0}
.quiz p,.option{font:15px/1.5 Arial;overflow-wrap:anywhere}.quiz p{font-weight:bold;margin:6px 0}.option{padding:5px 8px;border-radius:6px}
.option bdi{float:right;font-size:12px}.answer{font-weight:bold;color:#174e77}
.selected{outline:2px solid #32648a;font-weight:bold}.unknown{background:#e5f1fb;color:#174e77}
[hidden]{display:none!important}
@media(max-width:760px){.columns{grid-template-columns:1fr}main{padding:14px 10px}.tools{position:static}.episode summary{gap:7px}.episode summary bdi{min-width:auto}.risk1,.risk0{margin-right:0}}
</style>
<main><h1>گزارش آموزش <bdi>@NAME@</bdi></h1>
<small dir="ltr">view_logs v@VERSION@</small>
<div class="cards">@CARDS@</div>@WARN@
<section class="plot"><h2>پاداش هر خلاصه</h2><small>میانگین چهار گفت‌وگو · سبز مثبت، قرمز منفی · برای مشاهدهٔ جزئیات روی ستون بزن</small>
<div class="scroll"><div class="chart">@CHART@</div></div>
<small>R پاداش نهایی · S نمرهٔ وزنی بیمار · E در کنار پاداش یعنی جریمهٔ طول. در آزمون، گزینهٔ E یعنی نمی‌دانم.</small></section>
<div class="tools"><input type="search" id="query" placeholder="جست‌وجوی شناسه، متن مکالمه یا سؤال">
<select id="filter"><option value="all">همهٔ گفت‌وگوها</option><option value="risk">خطای ایمنی</option>
<option value="negative">پاداش منفی</option><option value="positive">پاداش مثبت</option></select>
<button id="toggle">باز کردن همه</button><small id="count"></small></div>
@GROUPS@
</main>
<script>
const query=document.querySelector('#query'), filter=document.querySelector('#filter'), toggle=document.querySelector('#toggle');
const articles=[...document.querySelectorAll('article')];
const episodes=[...document.querySelectorAll('.episode')];
const searchable=episodes.map(e=>e.closest('article').querySelector('h2').textContent+' '+e.textContent.toLowerCase());
function update(){
 const term=query.value.trim().toLowerCase(), mode=filter.value;
 episodes.forEach((e,i)=>{
   const match=mode==='all'||(mode==='risk'&&e.dataset.risk==='1')||
     (mode==='negative'&&Number(e.dataset.score)<0)||(mode==='positive'&&Number(e.dataset.score)>0);
   e.hidden=!match||!searchable[i].includes(term);
 });
 for(const article of articles)article.hidden=!article.querySelector('.episode:not([hidden])')&&!!article.querySelector('.episode');
 document.querySelector('#count').textContent=episodes.filter(e=>!e.hidden).length+' گفت‌وگو';
}
query.oninput=filter.onchange=update;
toggle.onclick=()=>{
 const visible=episodes.filter(e=>!e.hidden), open=visible.some(e=>!e.open);
 visible.forEach(e=>e.open=open);
 toggle.textContent=open?'بستن همه':'باز کردن همه';
};
document.querySelectorAll('.chart a').forEach(a=>a.onclick=()=>{
 query.value='';filter.value='all';update();
 document.querySelector(a.hash)?.querySelector('.episode')?.setAttribute('open','');
});
update();
</script></html>"""


def write_report(folder):
    page = report(folder)
    target = folder / "report.html"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as stream:
        stream.write(page)
    Path(stream.name).replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, help="logs directory or run directory")
    args = parser.parse_args()
    folder = (args.folder or Path(__file__).parent).resolve()
    if (folder / "logs").is_dir():
        folder = folder / "logs"
    if not folder.is_dir():
        parser.error(f"Missing directory: {folder}")
    try:
        print(write_report(folder))
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
