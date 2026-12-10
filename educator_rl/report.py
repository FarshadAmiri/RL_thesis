"""Session-level reporting: experiment tracking, the loop wrapper and the closing charts/export.

The training loop itself lives in `train.py`; this module is what the notebook calls around it, so the cells
stay three lines each. B.1b starts tracking, B.8 runs the loop with one metric row per episode, B.9 plots
from the CSV, prints a human-readable dialogue and writes the shareable adapter.
"""
from __future__ import annotations

import json
import os
import sys

from .monitor import format_step_block, log_paths, read_history, read_rows
from .train import save_adapter, summarise, train, write_metrics

# one W&B row per episode; the CSV holds the same numbers, so a run survives without W&B
WANDB_METRICS = {
    "R_total": "mean_reward", "R_outcome": "outcome", "R_readability": "readability",
    "R_safety": "safety", "R_hallucination": "hallucination", "R_process": "process", "R_length": "length",
    "FKGL": "fkgl", "coverage": "coverage", "jargon": "jargon", "breaches": "breaches",
    "hallu_concepts": "hallu_concepts", "safety_unmeasured": "safety_unmeasured",
    "hallucination_unmeasured": "hallucination_unmeasured", "words_per_turn": "words_per_turn",
    "trajectory_turns": "turns", "policy_loss": "loss", "kl_divergence": "kl", "clip_frac": "clip_frac",
    "advantage": "advantage", "learning_rate": "lr", "seconds": "seconds",
}


def start_tracking(cfg):
    """B.1b: a W&B run in `disabled` mode without a key or on the mock, and never a reason to stop."""
    try:
        import wandb
    except ImportError:
        print("wandb is not importable - no cloud run is created; the CSV and JSONL logs are unaffected.")
        return None
    key = os.environ.get("WANDB_API_KEY")
    online = bool(key) and (not cfg.is_mock or cfg.wandb_force)
    wb = wandb.init(
        project=cfg.wandb_project,
        config={"educator": cfg.educator_model_id, "load_4bit": cfg.load_4bit,
                "patient_backend": cfg.patient_backend, "patient_provider": cfg.patient_provider,
                "patient_model": cfg.patient_model, "patient_temperature": cfg.patient_temperature,
                "G": cfg.num_generations, "max_turns": cfg.max_turns, "lr": cfg.learning_rate,
                "kl_beta": cfg.beta_kl, "clip": cfg.clip_epsilon,
                "grad_accum": cfg.gradient_accumulation_steps, "lora_r": cfg.lora_r,
                "lora_alpha": cfg.lora_alpha, "max_episodes": cfg.max_episodes,
                "clean_filter": cfg.use_clean_filter, "resume": cfg.resume,
                "reward_weights": cfg.reward_weights(), "ablated_terms": cfg.disabled_rewards(),
                "target_grade": [cfg.target_grade_lo, cfg.target_grade_hi],
                "python": sys.version.split()[0],
                "torch": __import__("torch").__version__,
                "transformers": __import__("transformers").__version__},
        name=os.environ.get("WANDB_RUN_NAME") or None, dir=str(cfg.out_dir),
        reinit="return_previous", mode="online" if online else "disabled")
    # A Run has no public `.mode` attribute - the resolved mode lives on Run.settings, which reads correctly
    # for the disabled branch too, so this prints what happened instead of raising after init succeeded.
    print("wandb mode:", getattr(getattr(wb, "settings", None), "mode", "unknown"), "| project:",
          cfg.wandb_project, "| key:", "present" if key else "absent -> disabled (CSV/JSONL unaffected)")
    return wb


def fit(cfg, episodes, model, tok, wb=None, start_step: int = 0):
    """B.8: the episode loop, one printed block and one W&B row per episode, then the aggregate."""
    def log(step):
        print(format_step_block(step))
        if wb is not None:                       # disabled mode makes this a no-op; the CSV stays the record
            row = {k: step.get(v) for k, v in WANDB_METRICS.items()}
            row.update({"skipped": int(bool(step.get("skipped"))),
                        "weights_updated": int(not step.get("skipped")),
                        "proxy": int(bool(step.get("proxy"))), "episode": step["step"]})
            wb.log(row)

    # `episodes` is already the cell-2 window; train() restores the optimiser/scheduler and starts at the
    # episode index the newest checkpoint recorded, so no second truncation happens here.
    info = train(cfg, episodes, model, tok, on_log=log, epochs=1, start_step=start_step,
                 save_every_minutes=cfg.save_every_minutes)
    if not info:
        print('nothing trained: every episode in this window sits below the checkpoint\'s next episode '
              'index, so the window is already finished. Raise END_EPISODE_INDEX (or START_EPISODE_INDEX) '
              'in cell 2 to open new documents; a resumed run still skips the trained ones.')
    moved = sum(1 for s in info if not s.get("skipped"))
    print('\nepisodes that moved weights: %d of %d | skipped = zero-variance groups or OOM recoveries'
          % (moved, len(info)))
    print('checkpoints:', [s.get('checkpoint') for s in info if s.get('checkpoint')])
    print('trajectory history ->', log_paths(cfg)[1], '(', len(read_history(cfg)), 'records )')
    agg = summarise(info)
    print('\naggregate:', json.dumps(agg, indent=1))
    assert agg.get('skip_rate', 0) < 0.8, (
        'Most groups had identical rewards: the signal is too sparse. Raise GRPO_GROUP_SIZE or add dense '
        'shaping before spending more GPU time.')
    return info


def finish(cfg, info, episodes, model, tok):
    """B.9: curves from the CSV (so a resumed session plots all its rows), a sample dialogue, the export."""
    import matplotlib.pyplot as plt
    import seaborn as sns                      # noqa: F401 - registers the style the notebook uses
    from .config import assert_writable
    from .rollout import run_rollout

    rows = read_rows(cfg)
    print('csv rows:', len(rows), '->', cfg.log_dir / 'rl_metrics_log.csv')

    def series(key):
        return [float(r[key]) for r in rows if r.get(key) not in (None, '', 'nan')]

    fig, axes = plt.subplots(2, 6, figsize=(26, 7))
    panels = [('R_total', 'mean reward per episode'), ('R_outcome', 'MCQ outcome reward'),
              ('R_readability', 'readability term (%.1f x band)' % cfg.w_readability),
              ('R_safety', 'safety term'), ('R_hallucination', 'off-record drug concepts'),
              ('R_process', 'process (logged, weight %s)' % cfg.w_process),
              ('FKGL', 'Flesch-Kincaid grade'), ('jargon', 'jargon density'),
              ('kl', 'KL(pi_theta || pi_ref)'), ('loss', 'GRPO loss'),
              ('lr', 'learning rate (scheduler)'), ('turns', 'trajectory length (turns)')]
    for ax, (key, title) in zip(axes.flat, panels):
        ax.plot(range(len(rows)), series(key), marker='o')
        ax.set_title(title)
        ax.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(str(assert_writable(cfg.out_dir / 'grpo_curves.png')), dpi=120)
    plt.show()

    write_metrics(cfg, info)
    # `read_history` is the reviewer's view: one record per trajectory, with the dialogue, the MCQ items
    # beside the patient's answers, every reward term itemised, and whether that trajectory moved weights.
    hist = read_history(cfg)
    print('history records:', len(hist), '->', log_paths(cfg)[1])
    if hist:
        h = hist[0]
        print('keys:', sorted(h.keys()))
        print('rewards:', json.dumps(h['rewards'], indent=1)[:300])
        print('updated_weights_flag:', h['updated_weights_flag'], '| trajectory_id:', h['trajectory_id'],
              '| sequential_id:', h['sequential_id'], '| doc_id:', h['doc_id'])
        rw = h['rewards']
        print('   guards live on this episode: safety %s | hallucination %s | invented %s'
              % ('unmeasured' if rw.get('safety_unmeasured') else 'checking',
                 'unmeasured' if rw.get('hallucination_unmeasured') else 'checking',
                 rw.get('hallucinated_concepts') or 'none'))
        for t in h['dialogue'][:2]:
            print('   EDU:', (t['educator'] or '')[:120])
            print('   PAT:', (t['patient'] or '')[:100])
    print('adapter (weights only, for sharing) ->', save_adapter(cfg, model, tok, name='exported_adapter'))
    import torch
    with torch.no_grad():
        sample = run_rollout(model, tok, episodes[-1], cfg, 0)
    for t in sample['turns']:
        print('EDU:', t['educator'][:300])
        print('PAT:', t['patient'][:200])
    print('reward:', {k: sample['reward'][k] for k in ('total', 'outcome', 'readability', 'length', 'safety',
                                                       'hallucination', 'safety_unmeasured')})
    print('To resume after this session ends: output/checkpoints/checkpoint_step_<n> carries the adapter, '
          'optimizer_state.pt and training_state.json (the next episode index). Save Version (or download) '
          'the output, make it a Kaggle dataset, Add Input next session, and point PREVIOUS_RUN_CHECKPOINT '
          '(cell 2) at the mounted folder - get_latest_checkpoint finds the newest checkpoint inside it, '
          'build_policy restores the adapters, and train() restores the optimiser and starts at that '
          'document. output/final_adapter holds the same three files for the step the run ended on, so '
          'mounting it resumes after the last episode trained rather than repeating it; exported_adapter is '
          'weights only.')
    # Licensing gate: the summaries are MSD-derived and MSD Terms of Use are non-commercial only. Do not
    # publish the adapter or these transcripts until that licence question is settled.
