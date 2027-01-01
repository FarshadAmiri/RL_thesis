"""Build a standalone GPU report from gpu_usage.jsonl. Python standard library only."""
import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile


def read_samples(path):
    devices = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # A terminated process can leave a partial last line.
                if not line.endswith("\n"):
                    break
                raise
            devices[row["device"]].append(row)
    if not devices:
        raise ValueError(f"No GPU samples in {path}")
    return devices


def gib(value):
    return "—" if value is None else f"{value / 1024:.2f} GiB"


def peak(rows, key):
    return max((r[key] for r in rows if r.get(key) is not None), default=None)


def utilization(rows):
    values = [r["gpu_percent"] for r in rows if r.get("gpu_percent") is not None]
    return f"{mean(values):.1f}% avg · {max(values):.0f}% max" if values else "Unavailable"


def card(rows):
    first = rows[0]
    high = max(rows, key=lambda r: r["device_mib"])
    total = first["total_mib"]
    stages = defaultdict(list)
    for row in rows:
        stages[row["phase"]].append(row)
    phases = []
    for phase, samples in stages.items():
        phases.append(f'<tr><td>{escape(phase)}</td><td>{len(samples)}</td>'
                      f'<td>{gib(peak(samples, "device_mib"))}</td>'
                      f'<td>{gib(peak(samples, "allocated_mib"))}</td>'
                      f'<td>{utilization(samples)}</td></tr>')
    summary = [
        ("Device peak · sampled", f'{gib(high["device_mib"])} / {gib(total)}'),
        ("PyTorch peak · allocated", gib(peak(rows, "peak_allocated_mib"))),
        ("PyTorch peak · reserved", gib(peak(rows, "peak_reserved_mib"))),
        ("Process peak · sampled", gib(peak(rows, "process_mib"))),
        ("Compute utilization", utilization(rows)),
        ("Memory activity peak", f'{peak(rows, "memory_percent"):.0f}%' if peak(rows, "memory_percent") is not None else "—"),
    ]
    cards = "".join(f"<div><small>{label}</small><strong>{value}</strong></div>" for label, value in summary)
    series = [[r["elapsed_s"], r["device_mib"], r["allocated_mib"], r["reserved_mib"],
               r.get("process_mib"), r.get("gpu_percent"), r.get("memory_percent"), r["phase"]] for r in rows]
    data = json.dumps(series, separators=(",", ":")).replace("<", "\\u003c")
    return f"""<section>
<h2>{escape(first['device'])} · {escape(first['role'].title())} · {escape(first['model'] or 'No assigned model')}</h2>
<p>{escape(first['name'])} · PID {first['pid']} · {len(rows):,} samples · {sum(r.get('gpu_percent') is not None for r in rows):,} with compute utilization</p>
<div class="cards">{cards}</div>
<p>Highest sampled device usage was {high['device_mib']/total:.1%} at {escape(high['utc'])} during {escape(high['phase'])}.</p>
<div class="plot" data-total="{total}"><script type="application/json">{data}</script>
<canvas aria-label="VRAM and GPU utilization over time"></canvas><p class="detail">Move over the chart to inspect samples.</p></div>
<table><thead><tr><th>Phase</th><th>Samples</th><th>Device peak</th><th>Allocated peak¹</th><th>Compute utilization</th></tr></thead>
<tbody>{''.join(phases)}</tbody></table>
</section>"""


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GPU usage · @NAME@</title>
<style>
body{font:15px/1.5 system-ui;background:#f2f6f7;color:#152e3d;margin:24px auto;padding:0 16px;max-width:1100px}
section{background:white;border:1px solid #dce5e9;padding:20px;margin:18px 0;border-radius:12px;overflow:auto}
h1,h2,p{margin:0 0 10px}h2{font-size:20px}p,small{color:#405e6c}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px;margin:18px 0}
.cards div{padding:10px 14px;background:#eff5f5;border-radius:8px}strong{display:block;font-size:18px}
canvas{width:100%;height:265px;display:block;cursor:crosshair}.detail{font-variant-numeric:tabular-nums;min-height:44px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:7px;border-bottom:1px solid #dce5e9}
</style><main><h1>GPU usage · @NAME@</h1>
<p>Device VRAM includes CUDA overhead and other processes. Process VRAM is the training PID reported by the driver.
PyTorch peaks are allocator high-water marks for the entire monitored run, including model loading and validation.
Reserved memory includes allocated memory. These values overlap.</p>
<p>Compute utilization measures GPU activity. Memory activity measures memory reads and writes. A dash means the counter was unavailable.
¹ Phase peaks use individual samples. Short spikes can occur between samples.</p>
@CARDS@
</main><script>
for (const plot of document.querySelectorAll('.plot')) {
 const data = JSON.parse(plot.querySelector('script').textContent);
 const canvas = plot.querySelector('canvas'), ctx = canvas.getContext('2d');
 const total = Number(plot.dataset.total), duration = data.at(-1)[0] || 1;
 const fields = [[1,'Device','#0c7379'],[2,'Allocated','#285ac0'],[3,'Reserved','#7955a8'],
                 [4,'Process','#b25b22'],[5,'GPU %','#20703f'],[6,'Memory %','#c55059']];
 const x = t => 55 + t / duration * (canvas.width - 70);
 const y = (value, col) => col < 5 ? 125 - value / total * 100 : 237 - value * .8;
 function draw() {
   canvas.width = canvas.clientWidth; canvas.height = 265;
   ctx.font = '12px system-ui';
   for (const [pos,label] of [[25,(total/1024).toFixed(1)+' GiB'],[125,'0 GiB'],[157,'100%'],[237,'0%']]) {
     ctx.fillStyle='#455a64'; ctx.fillText(label,0,pos+4);
     ctx.fillStyle='#dbe4e9'; ctx.fillRect(55,pos,canvas.width-70,1);
   }
   for (const [col,label,color] of fields) {
     if (!data.some(r=>r[col]!==null)) continue;
     ctx.fillStyle=color; ctx.strokeStyle=color;
     ctx.fillText(label,55+(col<5?col-1:col-5)*80,col<5?13:146);
     ctx.beginPath(); let prev=false;
     for (const row of data) {
       if (row[col]===null) {prev=false; continue;}
       const px=x(row[0]), py=y(row[col],col);
       if (prev) ctx.lineTo(px,py); else ctx.moveTo(px,py);
       prev=true;
     }
     ctx.stroke();
   }
   ctx.fillStyle='#455a64';
   for(let i=0;i<=4;i++) ctx.fillText((duration*i/14400).toFixed(2)+' h',x(duration*i/4)-25,258);
 }
 draw(); window.addEventListener('resize',draw);
 canvas.onpointermove = event => {
   const t=(event.offsetX-55)*duration/(canvas.width-70);
   let lo=0, hi=data.length-1;
   while(lo<hi) {const mid=(lo+hi)>>1; if(data[mid][0]<t)lo=mid+1; else hi=mid;}
   if(lo && Math.abs(data[lo-1][0]-t)<Math.abs(data[lo][0]-t)) lo--;
   const row=data[lo];
   const values=fields.map(([col,label])=>label+' '+(row[col]===null?'—':col<5?
     (row[col]/1024).toFixed(2)+' GiB':row[col]+'%'));
   plot.querySelector('.detail').textContent=(row[0]/60).toFixed(1)+' min · '+row[7]+' · '+values.join(' · ');
 };
}
</script></html>"""


def write_report(folder):
    devices = read_samples(folder / "gpu_usage.jsonl")
    name = folder.parent.name if folder.name == "logs" else folder.name
    page = PAGE.replace("@NAME@", escape(name)).replace("@CARDS@", "".join(card(rows) for rows in devices.values()))
    target = folder / "gpu_report.html"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as stream:
        stream.write(page)
    Path(stream.name).replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path(__file__).parent,
                        help="run or logs directory")
    folder = parser.parse_args().folder.resolve()
    if (folder / "logs").is_dir():
        folder = folder / "logs"
    try:
        print(write_report(folder))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
