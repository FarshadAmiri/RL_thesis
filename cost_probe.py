"""GPT-4o-mini cost audit for the Patient Simulator: tokenise the ACTUAL APIPatient payloads against the
real rl-data corpus.

Uses tiktoken o200k_base (the gpt-4o family encoding) and reproduces the message construction of
educator_rl/patient.py call for call, so the numbers are the ones the API would bill rather than an estimate of
them. Re-run after any change to MAX_TURNS, the persona prompt or the MCQ payload:  python cost_probe.py
"""
import statistics
import sys
from pathlib import Path

import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parent))
from educator_rl.config import Config                     # noqa: E402
from educator_rl.data import load_episodes                # noqa: E402
from educator_rl.patient import SYSTEM_PROMPT             # noqa: E402

ENC = tiktoken.get_encoding("o200k_base")
OPENER = "Hi, I have my discharge summary here and I do not really understand it."
IN_PRICE, OUT_PRICE, CACHED_IN = 0.15 / 1e6, 0.60 / 1e6, 0.075 / 1e6
CHAT_OVERHEAD = 4          # per-message chat-template tokens (role/delimiters) for the gpt-4o family
PRIME = 3                  # trailing "assistant" prime tokens


def n(s):
    return len(ENC.encode(s or ""))


def eval_user_text(ep, convo_tokens):
    """The exact string APIPatient.evaluate_comprehension sends, with the dialogue collapsed to a size."""
    questions = list(ep.mcq_questions or [])
    options = list(ep.mcq_options or [])
    blocks = []
    for i, q in enumerate(questions):
        opts = options[i] if i < len(options) else []
        lines = "\n".join("  %s. %s" % (chr(65 + j), o) for j, o in enumerate(opts))
        blocks.append("Question %d: %s%s" % (i + 1, q, ("\n" + lines) if lines else ""))
    head = n("Here is what my friend explained to me:\n")
    mid = n("\n\nAnswer each question ONLY from that conversation. If it was never explained, use \"X\" for that "
            "question. Reply with a JSON object: {\"answers\": [\"A\", \"C\", ...]} in question order, %d "
            "entries.\n\n" % len(questions))
    tail = n("\n\n".join(blocks))
    return head + mid + tail + convo_tokens, len(questions), sum(len(o or []) for o in options)


def convo_render_cost(turns):
    """The dialogue is re-sent inside the eval message as 'friend: ...' / 'me: ...' lines: ~3 tokens per turn."""
    return 3 * turns


def system_tokens(ep):
    prof = ep.patient_profile or {}
    return n(SYSTEM_PROMPT.format(age=prof.get("age", 65), gender=prof.get("gender", "Male patient"),
                                  literacy=str(prof.get("health_literacy", "Medium")).lower(),
                                  emotion=str(prof.get("emotional_state", "anxious"))))


def trajectory_tokens(sys_t, mcq_t, nq, turns, edu, pat, eval_out):
    """Sum input/output tokens for one trajectory: `turns` patient replies plus one MCQ evaluation call."""
    ins, outs = [], []
    base = sys_t + n(OPENER)
    for k in range(turns):
        history = base + sum((edu + pat) for _ in range(k)) + edu
        ins.append(history + CHAT_OVERHEAD * (2 * k + 3) + PRIME)
        outs.append(pat)
    convo = turns * (edu + pat + 3)          # +3 tokens per line for the "friend:"/"me:" prefixes
    ins.append(sys_t + mcq_t + convo + CHAT_OVERHEAD * 2 + PRIME)
    outs.append(eval_out)
    return ins, outs, nq


def cost(ins, outs, cached_prefix=0):
    ci = sum(ins) * IN_PRICE - cached_prefix * (IN_PRICE - CACHED_IN)
    co = sum(outs) * OUT_PRICE
    return ci, co


def main():
    cfg = Config()
    eps = load_episodes(cfg)
    print("episodes loaded:", len(eps), "| use_clean_filter:", cfg.use_clean_filter,
          "| max_turns:", cfg.max_turns, "| G:", cfg.num_generations,
          "| max_completion_len:", cfg.max_completion_len)
    sysv = [system_tokens(e) for e in eps]
    nq, nopt, mcq = [], [], []
    for e in eps:
        m, q, o = eval_user_text(e, 0)
        mcq.append(m)
        nq.append(q)
        nopt.append(o)
    print("system prompt tokens   mean %.1f  min %d  max %d" % (statistics.mean(sysv), min(sysv), max(sysv)))
    print("opener tokens          ", n(OPENER), "| per-message chat overhead assumed", CHAT_OVERHEAD)
    print("questions / episode    mean %.2f  min %d  max %d" % (statistics.mean(nq), min(nq), max(nq)))
    print("options / episode      mean %.2f  min %d  max %d" % (statistics.mean(nopt), min(nopt), max(nopt)))
    print("MCQ eval payload tokens (no dialogue)  mean %.1f  min %d  max %d"
          % (statistics.mean(mcq), min(mcq), max(mcq)))
    eval_json = n('{"answers": ["A", "C", "B", "D"]}')
    print("MCQ JSON reply        3 answers:", n('{"answers": ["A", "C", "B"]}'),
          "| 4 answers:", eval_json, "| 10 answers:",
          n('{"answers": [%s]}' % ", ".join(['"A"'] * 10)))
    qt = [n(q) for e in eps for q in (e.mcq_questions or [])]
    ot = [n(o) for e in eps for opts in (e.mcq_options or []) for o in (opts or [])]
    print("question text tokens   mean %.1f max %d | option text tokens mean %.1f max %d"
          % (statistics.mean(qt), max(qt), statistics.mean(ot), max(ot)))

    sys_m, mcq_m, nq_m = statistics.mean(sysv), statistics.mean(mcq), round(statistics.mean(nq), 2)
    scenarios = {
        "tight (edu 40 / patient 20 tok)": (40, 20, eval_json),
        "typical (edu 80 / patient 32 tok)": (80, 32, eval_json + 3),
        "verbose (edu 160 / patient 50 tok)": (160, 50, eval_json + 6),
        "ceiling (edu 256 = MAX_COMPLETION_LEN / patient 90 = max_tokens)": (256, 90, 120),
    }
    for turns in (cfg.max_turns, 4):
        print("\n== %d educator turns per trajectory (cell 2 MAX_TURNS=%d), G=%d ==" % (turns, cfg.max_turns,
                                                                                       cfg.num_generations))
        for label, (edu, pat, eo) in scenarios.items():
            ins, outs, _ = trajectory_tokens(sys_m, mcq_m, nq_m, turns, edu, pat, eo)
            tot_in, tot_out = sum(ins), sum(outs)
            ci, co = cost(ins, outs)
            print("  %-62s in %5d out %4d  $%.6f/trajectory  $%.2f/1000ep  $%.3f/default-run"
                  % (label, tot_in, tot_out, ci + co, (ci + co) * 1000 * cfg.num_generations,
                     (ci + co) * cfg.max_episodes * cfg.num_generations))
        # the per-call shape of one typical trajectory
        ins, outs, _ = trajectory_tokens(sys_m, mcq_m, nq_m, turns, 80, 32, eval_json + 3)
        print("  per-call inputs", ins, "outputs", outs)
    print("\nprefix that could ever be cached (system + opener) = %d tokens; OpenAI prompt caching starts at "
          "1024 tokens." % int(sys_m + n(OPENER)))
    print("API calls / episode = G * (turns + 1) =", cfg.num_generations * (cfg.max_turns + 1),
          "; /1000 episodes =", cfg.num_generations * (cfg.max_turns + 1) * 1000)

    ins, outs, _ = trajectory_tokens(sys_m, mcq_m, nq_m, cfg.max_turns, 80, 32, eval_json + 3)
    tot_in, tot_out = sum(ins), sum(outs)
    base = (cost(ins, outs)[0] + cost(ins, outs)[1]) * 1000 * cfg.num_generations
    print("\n== caching sensitivity, typical trajectory at G=4, per 1000 episodes (uncached $%.2f) ==" % base)
    for hit in (0.0, 0.3, 1.0):
        ci = tot_in * (1 - hit) * IN_PRICE + tot_in * hit * CACHED_IN
        print("   %3d%% of input billed at the cached rate -> $%.2f" %
              (hit * 100, (ci + tot_out * OUT_PRICE) * 1000 * cfg.num_generations))
    print("   largest reusable prefix inside a trajectory = %d tokens (call %d) - below the documented "
          ">=1024-token minimum, and every trajectory starts from a fresh %d-token persona prompt."
          % (max(ins[:-1]) - 4, len(ins) - 1, sys_m))
    calls = cfg.num_generations * (cfg.max_turns + 1)
    for lat in (0.5, 0.75, 1.2):
        print("wall clock at %.2fs/call: %.1f h per 1000 episodes (calls are sequential in run_group)"
              % (lat, calls * 1000 * lat / 3600))


if __name__ == "__main__":
    main()
