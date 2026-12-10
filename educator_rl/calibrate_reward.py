"""Corpus-wide calibration of the hallucination term: the table the README's Reward Model v1 section quotes.

    python calibrate_reward.py

Full-corpus, CPU-only, no model loaded: the reward reads cached strings, so this is a text pass over 975
episodes (about a minute). `smoke.py` section 4b runs the same two guards on a strided 195-episode sample on
every suite so a regression cannot land unannounced; this script is for re-deriving the published numbers.
"""
import collections
import time

from educator_rl import Config, drug_lexicon, hallucination_term, load_episodes

cfg = Config()
eps = load_episodes(cfg)
lex = drug_lexicon(cfg)
print("episodes %d | lexicon %d surface forms -> %d CUIs"
      % (len(eps), len(lex), len({c for c in lex.values()})))

# 1. the notes, unedited: any charge here is a false positive by definition.
t0 = time.time()
raw, n_raw = collections.Counter(), 0
for e in eps:
    _pen, hits, _ok = hallucination_term(e.raw_text, e, cfg)
    n_raw += 1 if hits else 0
    for h in hits:
        raw[h["drug"]] += 1
print("raw discharge summaries charged: %d/%d in %.0fs | %s"
      % (n_raw, len(eps), time.time() - t0, raw.most_common(8)))

# 2. ground truth restated as advice: the patient's own prescribed drugs, in directive form.
rx, n_rx, rx_bad = collections.Counter(), 0, 0
for e in eps:
    if not e.prescribed_drugs:
        continue
    n_rx += 1
    _pen, hits, _ok = hallucination_term("Please take " + ", ".join(str(d) for d in e.prescribed_drugs[:6])
                                        + " every morning.", e, cfg)
    rx_bad += 1 if hits else 0
    for h in hits:
        rx[h["drug"]] += 1
print("restated prescriptions charged: %d/%d | %s" % (rx_bad, n_rx, rx.most_common(8)))

# 3. positive control: a drug the lexicon knows, named in directive form.
forms = [f for f, c in lex.items() if len(f) > 5]
tp = sum(1 for e, f in zip(eps, forms) if hallucination_term("Take %s twice a day for the pain." % f, e, cfg)[0] < 0)
print("invented-drug control charged: %d/%d (the rest are grounded in that episode's record)" % (tp, len(forms)))
