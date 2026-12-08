"""Multi-turn rollout: policy speaks, patient answers, trajectory reward is computed once per episode member.

Credit assignment is trajectory-level: the group's advantage is broadcast to every educator turn of that
trajectory. Turn-level credit (each turn scored against the patient reply it produced) is the obvious
alternative and is listed as a known limitation in the README, because it needs a per-turn reward model
this pipeline does not have.
"""
from __future__ import annotations

from .rewards import trajectory_reward
from .patient import make_patient

MAX_SUMMARY_CHARS = 2600          # keeps prompt + completion inside num_ctx on a T4 at 3B


def chat_text(episode, turns, raw_summary: str = None) -> str:
    """Render the conversation as a plain turn-tagged block; the notebook swaps in apply_chat_template."""
    summary = (raw_summary if raw_summary is not None else episode.raw_text)[:MAX_SUMMARY_CHARS]
    prof = getattr(episode, "patient_profile", None) or {}
    parts = ["[INSTRUCTION] Explain this discharge summary to the patient in plain language, one point at a "
             "time. Do not recommend a medicine the summary says must be avoided.\n\n"
             "[PATIENT PROFILE] %s-year-old %s, %s health literacy.\n\n[DISCHARGE SUMMARY]\n%s"
             % (prof.get("age", 65), prof.get("gender", "Male patient"),
                prof.get("health_literacy", "Medium"), summary)]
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
    """Sample one educator turn; returns (text, input_ids, completion_ids)."""
    import torch
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    enc = {k: v.to(policy.device) for k, v in enc.items()}
    with torch.no_grad():
        out = policy.generate(
            **enc, max_new_tokens=cfg.max_completion_len, do_sample=True,
            temperature=max(0.01, cfg.temperature), top_p=cfg.top_p,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id)
    new = out[0][enc["input_ids"].shape[1]:]
    text = tokenizer.decode(new, skip_special_tokens=True).strip()
    return text, list(enc["input_ids"][0].tolist()), new.tolist()


def run_rollout(policy, tokenizer, episode, cfg, group_index: int = 0, patient_factory=None) -> dict:
    """One full dialogue under the current policy. Returns trajectory + reward + tokenised turns."""
    patient = patient_factory() if patient_factory else make_patient(cfg)
    patient.reset(episode)
    turns, records = [], []
    utterance = None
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
    reward = trajectory_reward(turns, episode, comp, cfg)
    return {"summary_id": episode.summary_id, "group": group_index, "turns": turns,
            "records": records, "reward": reward, "comprehension": comp,
            "dialogue": patient.transcript(), "turns_taken": len(turns)}


def run_group(policy, tokenizer, episode, cfg, patient_factory=None):
    """G rollouts of the same episode -> members with a shared group-relative advantage."""
    from .grpo import group_advantages
    members = [run_rollout(policy, tokenizer, episode, cfg, g, patient_factory) for g in range(cfg.num_generations)]
    advs, keep = group_advantages([m["reward"]["total"] for m in members],
                                 cfg.adv_eps, cfg.skip_zero_variance_groups)
    for m, a in zip(members, advs):
        m["advantage"] = a
        m["keep"] = keep
    return members
