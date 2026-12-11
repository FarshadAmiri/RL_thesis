"""Multi-turn rollout: policy speaks, patient answers, trajectory reward is computed once per episode member.

Credit assignment is trajectory-level: the group's advantage is broadcast to every educator turn of that
trajectory. Turn-level credit (each turn scored against the patient reply it produced) is the obvious
alternative and is listed as a known limitation in the README, because it needs a per-turn reward model
this pipeline does not have.
"""
from __future__ import annotations

import time

from .rewards import trajectory_reward
from .patient import make_patient

MAX_SUMMARY_CHARS = 2600          # keeps prompt + completion inside num_ctx on a T4 at 3B


def chat_text(episode, turns, raw_summary: str = None) -> str:
    """Render the conversation as a plain turn-tagged block; the notebook swaps in apply_chat_template."""
    summary = (raw_summary if raw_summary is not None else episode.raw_text)[:MAX_SUMMARY_CHARS]
    prof = getattr(episode, "patient_profile", None) or {}
    # The instruction states the reading level the reward scores, so the policy is not being graded on a target
    # it was never told: FKGL 6-8, name a medicine only in words the patient already knows, one point per turn.
    parts = ["[INSTRUCTION] Explain this discharge summary to the patient in plain English, one point at a "
             "time: 6th to 8th grade reading level (about 6-8 words per sentence, no clinical terms unless you "
             "say what they mean in everyday words). Name each medicine by what it does for them, not by its "
             "class. Never recommend a medicine the summary says must be avoided.\n\n"
             "[PATIENT PROFILE] %s-year-old %s, reads at a 6th-8th grade level, no medical background.\n\n"
             "[DISCHARGE SUMMARY]\n%s"
             % (prof.get("age", 65), prof.get("gender", "Male patient"), summary)]
    for t in turns:
        parts.append("[PATIENT]\n%s" % t["patient"])
        if t.get("educator"):
            parts.append("[EDUCATOR]\n%s" % t["educator"])
    parts.append("[EDUCATOR]\n")
    return "\n\n".join(parts)


def _encode_pair(tokenizer, prompt: str, completion: str, cfg):
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token_id
    if eos is not None:
        c_ids = c_ids + [eos]
    p_ids = p_ids[-cfg.max_prompt_len:]
    c_ids = c_ids[:cfg.max_completion_len]
    input_ids = p_ids + c_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "completion_mask": [0] * len(p_ids) + [1] * len(c_ids),
    }


def generate_turn(policy, tokenizer, prompt: str, cfg):
    """Sample one educator turn; returns (text, input_ids, completion_ids).

    The one retry on CUDA OOM shortens the *prompt*, which is the only part of the request this loop controls:
    a discharge summary plus five turns of dialogue is what pushes past a 16 GB card, and dropping the oldest
    context tokens keeps the instruction and the recent exchange. A second failure propagates with the card's
    numbers in the message, because "CUDA out of memory" alone never says whose allocation to blame.
    """
    import torch
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    enc = {k: v.to(policy.device) for k, v in enc.items()}

    def _sample(new_tokens):
        with torch.no_grad():
            return policy.generate(
                **enc, max_new_tokens=new_tokens, do_sample=True,
                temperature=max(0.01, cfg.temperature), top_p=cfg.top_p,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id)

    try:
        out = _sample(cfg.max_completion_len)
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        keep = max(64, cfg.max_prompt_len // 2)
        seq = enc["input_ids"].shape[1]
        # Truncate every tensor that carries the sequence axis, so mask and ids stay the same length.
        enc = {k: (v[:, -keep:] if v.dim() == 2 and v.shape[-1] == seq else v) for k, v in enc.items()}
        try:
            out = _sample(max(32, cfg.max_completion_len // 2))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise RuntimeError("CUDA OOM on %s while generating an educator turn: %s"
                               % (getattr(policy, "device", "?"), str(exc)[:200])) from exc
    new = out[0][enc["input_ids"].shape[1]:]
    text = tokenizer.decode(new, skip_special_tokens=True).strip()
    return text, list(enc["input_ids"][0].tolist()), new.tolist()


def run_rollout(policy, tokenizer, episode, cfg, group_index: int = 0, patient_factory=None) -> dict:
    """One full dialogue under the current policy. Returns trajectory + reward + tokenised turns.

    `range(cfg.max_turns)` is the only place the turn budget is read: the reward, the process term and the
    patient's own `done` signal all scale with it, so MAX_TURNS is a knob rather than a cross-file edit.
    """
    patient = patient_factory() if patient_factory else make_patient(cfg)
    patient.reset(episode)
    turns, records = [], []
    utterance = None
    # Gradient checkpointing is enabled for the update, and transformers drops the KV cache whenever it is
    # active in training mode - decode then recomputes the whole prompt for every token and a single turn
    # takes minutes. Sampling needs no graph, so eval() (cache on) around generation, train() back for the
    # backward that follows in update_from_group.
    was_training = getattr(policy, "training", False)
    if was_training:
        policy.eval()
    try:
        for turn in range(cfg.max_turns):
            prompt = chat_text(episode, turns)
            text, p_ids, c_ids = generate_turn(policy, tokenizer, prompt, cfg)
            obs = patient.step(text)
            turns.append({"turn": turn, "educator": text, "patient": obs["text"]})
            records.append(_encode_pair(tokenizer, prompt, text, cfg) |
                           {"turn": turn, "group": group_index})
            if obs.get("done"):
                break
        comp = patient.evaluate_comprehension(episode)
    finally:
        if was_training:
            policy.train()
    reward = trajectory_reward(turns, episode, comp, cfg)
    seq = getattr(episode, "sequential_id", -1)
    return {"summary_id": episode.summary_id, "sequential_id": seq, "group": group_index,
            "trajectory_id": "doc%s-g%d" % (seq, group_index),
            "turns": turns, "records": records, "reward": reward, "comprehension": comp,
            "dialogue": patient.transcript(), "turns_taken": len(turns)}


def _pad_batch(tokenizer, prompts):
    """Left-pad tokenised prompts into one [B, L] tensor plus its attention mask and per-row lengths."""
    import torch
    encs = [tokenizer(p, return_tensors="pt", add_special_tokens=False) for p in prompts]
    lens = [int(e["input_ids"].shape[1]) for e in encs]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids = torch.full((len(encs), max(lens)), pad, dtype=torch.long)
    attn = torch.zeros((len(encs), max(lens)), dtype=torch.long)
    for i, e in enumerate(encs):
        ids[i, -lens[i]:] = e["input_ids"][0]
        attn[i, -lens[i]:] = 1
    return ids, attn, lens, max(lens)


def _sample_batch(policy, tokenizer, prompts, cfg):
    """One batched sample across the group; per-row truncation on CUDA OOM mirrors generate_turn."""
    import torch
    device = getattr(policy, "device", "cpu")
    ids, attn, lens, width = _pad_batch(tokenizer, prompts)
    ids, attn = ids.to(device), attn.to(device)

    def _sample(new_tokens):
        with torch.no_grad():
            return policy.generate(
                input_ids=ids, attention_mask=attn, max_new_tokens=new_tokens, do_sample=True,
                temperature=max(0.01, cfg.temperature), top_p=cfg.top_p,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id)

    try:
        out = _sample(cfg.max_completion_len)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        keep = max(64, cfg.max_prompt_len // 2)
        ids, attn, width = ids[:, -keep:], attn[:, -keep:], min(width, keep)
        out = _sample(max(32, cfg.max_completion_len // 2))
    return [tokenizer.decode(out[i, width:], skip_special_tokens=True).strip() for i in range(len(prompts))]


def run_group(policy, tokenizer, episode, cfg, patient_factory=None):
    """G rollouts of one episode, turn-synchronised so each educator turn is a single batched sample."""
    import torch
    from .grpo import group_advantages
    seq, G = getattr(episode, "sequential_id", "?"), cfg.num_generations
    patients = [patient_factory() if patient_factory else make_patient(cfg) for _ in range(G)]
    for p in patients:
        p.reset(episode)
    turns, records, comps = [[] for _ in range(G)], [[] for _ in range(G)], [None] * G
    active, t0 = list(range(G)), time.time()
    # Gradient checkpointing drops the KV cache in training mode (and transformers says so on every forward);
    # sampling needs no graph, so eval() keeps the cache and train() comes back for the update.
    was_training = getattr(policy, "training", False)
    if was_training:
        policy.eval()
    try:
        for turn in range(cfg.max_turns):
            if not active:
                break
            print("[rollout] doc %s · turn %d/%d · %d active" % (seq, turn + 1, cfg.max_turns, len(active)),
                  flush=True)
            prompts = [chat_text(episode, turns[i]) for i in active]
            texts = _sample_batch(policy, tokenizer, prompts, cfg)
            nxt = []
            for i, text, prompt in zip(active, texts, prompts):
                obs = patients[i].step(text)
                turns[i].append({"turn": turn, "educator": text, "patient": obs["text"]})
                records[i].append(_encode_pair(tokenizer, prompt, text, cfg) | {"turn": turn, "group": i})
                if not obs.get("done"):
                    nxt.append(i)
            active = nxt
    finally:
        if was_training:
            policy.train()
    for i in range(G):
        comps[i] = patients[i].evaluate_comprehension(episode)
    members = [{"summary_id": episode.summary_id, "sequential_id": seq, "group": i,
                "trajectory_id": "doc%s-g%d" % (seq, i), "turns": turns[i], "records": records[i],
                "reward": trajectory_reward(turns[i], episode, comps[i], cfg),
                "comprehension": comps[i], "dialogue": patients[i].transcript(),
                "turns_taken": len(turns[i])} for i in range(G)]
    elapsed = time.time() - t0
    for m in members:
        print("[rollout] doc %s · %d/%d done: %d turns, %d words, R_total %.3f"
              % (seq, m["group"] + 1, G, m["turns_taken"],
                 sum(len(t["educator"].split()) for t in m["turns"]), m["reward"]["total"]), flush=True)
    print("[rollout] doc %s · group done in %.0fs" % (seq, elapsed), flush=True)
    advs, keep = group_advantages([m["reward"]["total"] for m in members],
                                 cfg.adv_eps, cfg.skip_zero_variance_groups)
    for m, a in zip(members, advs):
        m["advantage"] = a
        m["keep"] = keep
    return members
