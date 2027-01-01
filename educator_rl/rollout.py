"""Multi-turn rollout for the closed-book managed-memory patient (spec Sections 3, 7, 8).

Each of the G group members is an independent EpisodeRunner sharing the same summary, persona and episode
seed. Each turn's prompts are sampled in chunks of `rollout_micro_batch` (default 1 for 8 GB cards) while
keeping the group turn-synchronised. Each educator turn is stored as one teacher-forcing record: prompt =
educator prompt + dialogue so far, completion = the educator message.
`completion_mask` is 1 only on completion tokens, so patient replies and prompt tokens never receive gradient;
each turn receives either the trajectory advantage or a blend with its remaining return.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from .episode import EpisodeRunner
from .llm import clean_output, generation_kwargs, had_think, render_chat_prompt
from .patient import make_patient, run_patient_exams
from .prompts import educator_prompt
from .reward import grade_responses, shuffled_options
from .memory import render_memory_text


def render_educator_prompt(tokenizer, prompt: str):
    """Render the raw educator prompt through the chat template with thinking disabled (spec 10.3)."""
    rendered, mode = render_chat_prompt(tokenizer, prompt)
    if mode == "disable_unsupported" and not getattr(tokenizer, "_thinking_warning_shown", False):
        print("WARN: chat template mentions enable_thinking but rejected enable_thinking=False; "
              "thinking is not disabled at the template level and any reasoning block is stripped.", flush=True)
        try:
            tokenizer._thinking_warning_shown = True
        except Exception:                                      # noqa: BLE001 - frozen tokenizer
            pass
    return rendered, mode


def prompt_text(episode, runner, turn: int, cfg) -> str:
    """Educator prompt (spec 7.1) followed by the dialogue so far and an answer cue."""
    prof = getattr(episode, "patient_profile", None) or {}
    summary = (getattr(episode, "raw_text", "") or "")[:int(cfg.max_summary_chars) or None]
    head = educator_prompt(prof.get("age", 65), prof.get("gender", "man"), summary, int(cfg.max_turns), turn,
                           word_budget=cfg.word_budget)
    history = runner.history_text() if hasattr(runner, "history_text") else \
        "\n".join(("Patient: %s" % m["text"]) if m.get("role") == "patient" else ("You: %s" % m["text"])
                  for m in runner.dialogue)
    return (head + "\n\nConversation so far:\n" + history + "\n\n"
            "Write your next message to the patient (turn %d of %d):" % (turn + 1, int(cfg.max_turns)))


def chat_text(episode, turns, raw_summary: str = None, turn: int = None, cfg=None) -> str:
    """Plainer helper used by tests/tools: render the educator prompt for a list of turn dicts."""
    class _R:
        dialogue = []
    r = _R()
    r.dialogue = [{"role": "patient", "text": "Hello. I was told we would go over my discharge papers before "
                                               "I go home."}]
    for t in turns or []:
        if t.get("educator"):
            r.dialogue.append({"role": "educator", "text": t["educator"]})
        if t.get("patient"):
            r.dialogue.append({"role": "patient", "text": t["patient"]})
    from types import SimpleNamespace
    c = cfg or SimpleNamespace(max_turns=5, max_summary_chars=2600, word_budget=70)
    return prompt_text(episode, r, len(turns or []) if turn is None else turn, c)


def _record_tokens(p_ids, c_ids):
    input_ids = p_ids + c_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "completion_mask": [0] * len(p_ids) + [1] * len(c_ids),
    }


def _stop_ids(policy, tokenizer):
    eos = getattr(getattr(policy, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    return [eos] if isinstance(eos, int) else list(eos or [])


def _clean_generated(text: str) -> str:
    return clean_output(text, who="educator turn")


def generate_turn(policy, tokenizer, prompt: str, cfg, greedy: bool = False, return_meta: bool = False):
    """Sample one educator turn; returns (text, input_ids, completion_ids[, meta]).

    `meta` carries `had_think` (whether the raw decoded generation contained any reasoning marker) and the
    prompt rendering `thinking_mode`, so B.7a can report leaks before cleaning.
    """
    import torch
    rendered, mode = render_educator_prompt(tokenizer, prompt)
    enc = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    enc = {k: v.to(policy.device) for k, v in enc.items()}
    enc = {k: v[:, -cfg.max_prompt_len:] for k, v in enc.items()}

    def _sample(new_tokens):
        with torch.no_grad():
            kw = dict(max_new_tokens=new_tokens, do_sample=not greedy,
                      pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                      else tokenizer.eos_token_id,
                      eos_token_id=_stop_ids(policy, tokenizer) or None,
                      **generation_kwargs(tokenizer))
            if not greedy:
                kw.update(temperature=max(0.01, cfg.temperature), top_p=cfg.top_p, top_k=0)
            return policy.generate(**enc, **kw)

    try:
        out = _sample(cfg.max_completion_len)
    except torch.cuda.OutOfMemoryError as exc:
        if not cfg.max_prompt_len:
            raise
        torch.cuda.empty_cache()
        keep = max(64, cfg.max_prompt_len // 2)
        seq = enc["input_ids"].shape[1]
        enc = {k: (v[:, -keep:] if v.dim() == 2 and v.shape[-1] == seq else v) for k, v in enc.items()}
        try:
            out = _sample(max(32, cfg.max_completion_len // 2))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise RuntimeError("CUDA OOM on %s while generating an educator turn: %s"
                               % (getattr(policy, "device", "?"), str(exc)[:200])) from exc
    new = out[0][enc["input_ids"].shape[1]:]
    raw = tokenizer.decode(new, skip_special_tokens=True)
    leaked = had_think(raw)
    text = _clean_generated(raw)
    if return_meta:
        return text, list(enc["input_ids"][0].tolist()), new.tolist(), \
            {"had_think": leaked, "thinking_mode": mode, "raw_reply": raw}
    return text, list(enc["input_ids"][0].tolist()), new.tolist()


def run_rollout(policy, tokenizer, episode, cfg, group_index: int = 0, patient_factory=None,
                greedy: bool = False) -> dict:
    """One full episode under the current policy: T educator turns, patient calls, exam, reward."""
    patient = patient_factory() if patient_factory else make_patient(cfg)
    runner = EpisodeRunner(episode, patient, cfg)
    records = []
    was_training = getattr(policy, "training", False)
    if was_training:
        policy.eval()
    try:
        for turn in range(int(cfg.max_turns)):
            prompt = prompt_text(episode, runner, turn, cfg)
            text, p_ids, c_ids = generate_turn(policy, tokenizer, prompt, cfg, greedy=greedy)
            runner.step(text)
            records.append(_record_tokens(p_ids, c_ids) | {"turn": turn, "group": group_index})
        runner.finish()
    finally:
        if was_training:
            policy.train()
    seq = getattr(episode, "sequential_id", -1)
    res = runner.result()
    return {"summary_id": episode.summary_id, "sequential_id": seq, "group": group_index,
            "trajectory_id": "doc%s-g%d" % (seq, group_index),
            "seed": runner.seed, "persona": res["persona"],
            "turns": res["turns"], "records": records, "reward": res["reward"],
            "exam": res["exam"], "memory_stats": res["memory_stats"],
            "dialogue": list(runner.dialogue), "patient_calls": res["patient_calls"],
            "turns_taken": len(res["turns"])}


def _pad_batch(tokenizer, prompts, max_prompt_len):
    import torch
    rendered = [render_educator_prompt(tokenizer, p)[0] for p in prompts]
    encs = [tokenizer(p, return_tensors="pt", add_special_tokens=False)["input_ids"][0, -max_prompt_len:]
            for p in rendered]
    lens = [len(e) for e in encs]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids = torch.full((len(encs), max(lens)), pad, dtype=torch.long)
    attn = torch.zeros((len(encs), max(lens)), dtype=torch.long)
    for i, e in enumerate(encs):
        ids[i, -lens[i]:] = e
        attn[i, -lens[i]:] = 1
    return ids, attn, lens, max(lens)


def _sample_batch(policy, tokenizer, prompts, cfg, *, fixed_length=False):
    """One batched sample across the group; per-row truncation on CUDA OOM mirrors generate_turn."""
    import torch
    device = getattr(policy, "device", "cpu")
    ids, attn, lens, width = _pad_batch(tokenizer, prompts, cfg.max_prompt_len)
    ids, attn = ids.to(device), attn.to(device)
    stops = _stop_ids(policy, tokenizer)

    def _sample(new_tokens):
        with torch.no_grad():
            return policy.generate(
                input_ids=ids, attention_mask=attn, max_new_tokens=new_tokens, do_sample=True,
                min_new_tokens=new_tokens if fixed_length else 0,
                temperature=max(0.01, cfg.temperature), top_p=cfg.top_p, top_k=0,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                eos_token_id=stops or None, **generation_kwargs(tokenizer))

    try:
        out = _sample(cfg.max_completion_len)
    except torch.cuda.OutOfMemoryError:
        if not cfg.max_prompt_len:
            raise
        torch.cuda.empty_cache()
        keep = max(64, cfg.max_prompt_len // 2)
        ids, attn, width = ids[:, -keep:], attn[:, -keep:], min(width, keep)
        out = _sample(max(32, cfg.max_completion_len // 2))
    result = []
    for i, length in enumerate(lens):
        prompt_ids = ids[i, -min(length, width):].tolist()
        completion_ids = out[i, width:].tolist()
        for j, token in enumerate(completion_ids):
            if token in stops:
                completion_ids = completion_ids[:j + 1]
                break
        text = _clean_generated(tokenizer.decode(completion_ids, skip_special_tokens=True))
        result.append((text, _record_tokens(prompt_ids, completion_ids)))
    return result


def _patient_batches(cfg, inputs, generate):
    import torch
    results = []
    while len(results) < len(inputs):
        size = cfg.patient_micro_batch
        start = len(results)
        try:
            results.extend(generate(inputs[start:start + size]))
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            cfg.patient_micro_batch = max(1, size // 2)
            print(f"[patient] CUDA OOM: retrying with micro-batch {cfg.patient_micro_batch}", flush=True)
            with torch.cuda.device(cfg.patient_device):
                torch.cuda.empty_cache()
    return results


def _local_turn(runners, messages, cfg):
    patient = runners[0].patient
    turns = [r._begin_turn(message) for r, message in zip(runners, messages)]
    inputs = [(r.patient, " ".join(t["declaratives"]), r.memory) for r, t in zip(runners, turns)]
    memories = _patient_batches(cfg, inputs, patient.batch_memorize)
    args = [r._apply_memory(t, m) for r, t, m in zip(runners, turns, memories)]
    replies = [""] * len(runners)
    if args[0] is not None:
        prompts = [r.patient._dialogue_prompt(*a) for r, a in zip(runners, args)]
        seed = patient.seed + 31 * runners[0].turn_index + 7
        raw = _patient_batches(cfg, prompts, lambda group: patient.generate_batch(
            group, patient.temp_dialogue, 80, seed))
        replies = [r.patient._dialogue_result(text) for r, text in zip(runners, raw)]
    for r, t, reply in zip(runners, turns, replies):
        r._finish_turn(t, reply)


def _batch_exams(inputs, cfg):
    if not inputs:
        return []
    patient = inputs[0][0]

    def generate(prompts, limit):
        return _patient_batches(cfg, prompts, lambda group: patient.generate_batch(
            group, patient.temp_exam, limit, patient.seed))

    return run_patient_exams(inputs, generate)


def _local_exam(runners, cfg):
    active = [r for r in runners if not r.memory.is_empty()]
    inputs = [(r.patient, r.memory, list(r.episode.mcq_questions or []), shuffled_options(r.episode)[0])
              for r in active]

    for runner, result in zip(active, _batch_exams(inputs, cfg), strict=True):
        runner.finish(result)
    for r in runners:
        if not r.finished:
            r.finish()


def _replay_snapshots(runners, members, cfg):
    """Queue changed memories together. Each group shares the same quiz, persona and option order."""
    from .grpo import blend_turn_credit

    inputs, pending, traces = [], [], []
    for runner, member in zip(runners, members, strict=True):
        exam = member["exam"]
        trace = []
        previous = None
        for turn in member["turns"][:-1]:
            memory = turn["memory_after"]
            text = render_memory_text(memory)
            if not text:
                item = {"source": "empty", "S": 0.0, "answers": ["E"] * len(exam["questions"])}
            elif text == previous:
                item = {"source": "unchanged"}
            else:
                item = {"source": "replay"}
                inputs.append((runner.patient, memory, exam["questions"], exam["options_shuffled"]))
                pending.append((runner, item))
            trace.append(item)
            previous = text
        trace.append({"source": "final", "S": member["reward"]["S"], "answers": exam["picked_letters"]})
        traces.append(trace)

    calls = 0
    for (runner, item), result in zip(pending, _batch_exams(inputs, cfg), strict=True):
        grade = grade_responses(runner.episode, result["responses"], cfg)
        item.update(S=grade["S"], answers=grade["responses"])
        calls += result["calls"]
    for trace in traces:
        for i, item in enumerate(trace):
            if item["source"] == "unchanged":
                item.update(S=trace[i - 1]["S"], answers=trace[i - 1]["answers"])
    blend_turn_credit(members, traces, cfg)
    return len(inputs), calls


def _assign_credit(runners, members, cfg):
    from .grpo import group_advantages, teaching_reward

    rewards = [m["reward"] for m in members]
    scores = [teaching_reward(r) if cfg.turn_credit_beta else r["R"] for r in rewards]
    # Even a uniform group can carry a local safety signal.
    has_local_penalty = cfg.turn_credit_beta and any(r["safety_triggered"] for r in rewards)
    advs, keep = group_advantages(scores, eps=cfg.adv_eps,
                                 skip_group_if_range_below=None if has_local_penalty else cfg.skip_group_if_range_below,
                                 advantage_std_norm=cfg.advantage_std_norm)
    for m, a in zip(members, advs, strict=True):
        m["advantage"] = a
        m["keep"] = keep
    stats = {"credit_mode": "episode", "replay_seconds": 0.0, "replay_exams": 0, "replay_calls": 0}
    if not cfg.turn_credit_beta:
        return stats
    if not keep:
        stats["credit_mode"] = "skipped"
    else:
        started = time.perf_counter()
        exams, calls = _replay_snapshots(runners, members, cfg)
        stats.update(credit_mode="blend", replay_seconds=round(time.perf_counter() - started, 3),
                     replay_exams=exams, replay_calls=calls)
    print(f"[credit] {stats['credit_mode']} | {stats['replay_exams']} snapshots | "
          f"{stats['replay_seconds']:.2f}s", flush=True)
    return stats


def run_group(policy, tokenizer, episode, cfg, patient_factory=None):
    """G rollouts of one episode sharing summary/persona/seed, sampled turn-synchronised across the group."""
    seq, G = getattr(episode, "sequential_id", "?"), int(cfg.num_generations)
    patients = [patient_factory() if patient_factory else make_patient(cfg) for _ in range(G)]
    workers = min(cfg.patient_workers, G) if cfg.patient_backend == "api" else 1
    runners = [EpisodeRunner(episode, patients[i], cfg) for i in range(G)]
    records = [[] for _ in range(G)]
    batched_patient = cfg.patient_backend == "local" and cfg.patient_micro_batch > 1 and not patient_factory
    patient_seconds = 0.0
    t0 = time.time()
    was_training = getattr(policy, "training", False)
    if was_training:
        policy.eval()
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for turn in range(int(cfg.max_turns)):
            print("[rollout] doc %s · turn %d/%d · %d active" % (seq, turn + 1, cfg.max_turns, G), flush=True)
            prompts = [prompt_text(episode, runners[i], turn, cfg) for i in range(G)]
            chunk = max(1, min(G, int(getattr(cfg, "rollout_micro_batch", 1) or 1)))
            samples = []
            while len(samples) < G:
                start = len(samples)
                try:
                    samples.extend(_sample_batch(policy, tokenizer, prompts[start:start + chunk], cfg))
                except torch.cuda.OutOfMemoryError:
                    if chunk == 1:
                        raise
                    chunk = max(1, chunk // 2)
                    cfg.rollout_micro_batch = chunk
                    print(f"[rollout] CUDA OOM: retrying with micro-batch {chunk}", flush=True)
                    torch.cuda.empty_cache()
            patient_start = time.perf_counter()
            if batched_patient:
                _local_turn(runners, [text for text, _ in samples], cfg)
            elif pool:
                list(pool.map(lambda pair: pair[0].step(pair[1][0]), zip(runners, samples)))
            else:
                for runner, (text, _) in zip(runners, samples):
                    runner.step(text)
            patient_seconds += time.perf_counter() - patient_start
            for i, (_, record) in enumerate(samples):
                records[i].append(record | {"turn": turn, "group": i})
        patient_start = time.perf_counter()
        if batched_patient:
            _local_exam(runners, cfg)
        elif pool:
            list(pool.map(lambda runner: runner.finish(), runners))
        else:
            for runner in runners:
                runner.finish()
    finally:
        if pool:
            pool.shutdown(wait=True)
        if was_training:
            policy.train()
    members = []
    for i in range(G):
        res = runners[i].result()
        members.append({"summary_id": episode.summary_id, "sequential_id": seq, "group": i,
                        "trajectory_id": "doc%s-g%d" % (seq, i), "seed": runners[i].seed,
                        "persona": res["persona"], "turns": res["turns"], "records": records[i],
                        "reward": res["reward"], "exam": res["exam"], "memory_stats": res["memory_stats"],
                        "dialogue": list(runners[i].dialogue), "patient_calls": res["patient_calls"],
                        "turns_taken": len(res["turns"])})
    credit = _assign_credit(runners, members, cfg)
    patient_seconds += time.perf_counter() - patient_start
    elapsed = time.time() - t0
    print(f"[rollout] educator={elapsed - patient_seconds:.2f}s patient={patient_seconds:.2f}s "
          f"patient_batch={cfg.patient_micro_batch}", flush=True)
    for member in members:
        member["patient_seconds"] = round(patient_seconds, 3)
        member.update(credit)
    for m in members:
        rw = m["reward"]
        print("[rollout] doc %s · %d/%d done: S %.3f E %.3f R %.3f | words/turn %.1f | safety %s"
              % (seq, m["group"] + 1, G, rw["S"], rw["E"], rw["R"], rw["words_per_turn"],
                 "TRIGGERED" if rw["safety_triggered"] else "ok"), flush=True)
    print("[rollout] doc %s · group done in %.0fs" % (seq, elapsed), flush=True)
    return members
