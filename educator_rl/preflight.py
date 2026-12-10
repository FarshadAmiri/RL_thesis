"""Preflight: turn cell 2's constants into a Config, then prove the run can start.

Every function here prints what it found and the FIX that applies when it found nothing usable - the
diagnostics of B.1 to B.7 live in one testable module instead of notebook cells. `build()` wires the cell 2
constants to `Config` **by name**, so a renamed or deleted knob raises here instead of quietly training on a
default.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .config import ALLOWED_WRITE_ROOT, Config, PKG_ROOT
from .data import (dataset_report, gold_is_parenteral, load_episodes, load_kg_contraindications,
                   slice_episodes, write_manifest)
from .patient import PROVIDERS, health_check, make_patient
from .rewards import drug_lexicon, trajectory_reward
from .train import get_latest_checkpoint, model_support, step_of_checkpoint

# cell 2 constant -> Config field. Keeping the table here is what makes the cell a parameter sheet: adding a
# knob means one line in both places, and a typo in either is a NameError at B.1 rather than a silent default.
CONFIG_KEYS = [
    ("EDUCATOR_MODEL_ID", "educator_model_id"), ("LOAD_4BIT", "load_4bit"), ("EDUCATOR_DEVICE", "device"),
    ("PATIENT_API_MODEL", "patient_model"), ("PATIENT_API_PROVIDER", "patient_provider"),
    ("PATIENT_BACKEND", "patient_backend"), ("PATIENT_TEMPERATURE", "patient_temperature"),
    ("PATIENT_LOCAL_MODEL", "patient_local_model"), ("PATIENT_LOCAL_QUANT", "patient_local_quant"),
    ("PATIENT_DEVICE", "patient_device"), ("PATIENT_MAX_NEW_TOKENS", "patient_max_new_tokens"),
    ("USE_CLEAN_FILTER", "use_clean_filter"),
    ("START_EPISODE_INDEX", "start_episode_index"), ("END_EPISODE_INDEX", "end_episode_index"),
    ("GRPO_GROUP_SIZE", "num_generations"), ("MAX_TURNS", "max_turns"),
    ("LEARNING_RATE", "learning_rate"), ("KL_BETA", "beta_kl"), ("LR_SCHEDULER", "lr_scheduler"),
    ("WARMUP_STEPS", "warmup_steps"), ("CLIP_EPSILON", "clip_epsilon"),
    ("GRADIENT_ACCUMULATION_STEPS", "gradient_accumulation_steps"),
    ("MAX_PROMPT_LEN", "max_prompt_len"), ("MAX_COMPLETION_LEN", "max_completion_len"),
    ("LORA_R", "lora_r"), ("LORA_ALPHA", "lora_alpha"), ("LORA_DROPOUT", "lora_dropout"),
    ("LORA_TARGET_MODULES", "lora_target_modules"),
    ("TARGET_GRADE_LO", "target_grade_lo"), ("TARGET_GRADE_HI", "target_grade_hi"),
    ("GRADE_BAND_SLOPE", "grade_band_slope"),
    ("W_OUTCOME", "w_outcome"), ("W_READABILITY", "w_readability"), ("W_LENGTH", "w_length"),
    ("W_SAFETY", "w_safety"), ("W_HALLUCINATION", "w_hallucination"), ("W_PROCESS", "w_process"),
    ("MAX_WORDS_PER_TURN", "max_words_per_turn"), ("LENGTH_PEN_PER_WORD", "length_pen_per_word"),
    ("SAFETY_PENALTY", "safety_penalty"), ("HALLUCINATION_PENALTY", "hallucination_penalty"),
    ("HALLUCINATION_FLOOR", "hallucination_floor"),
    ("MAX_EPISODES", "max_episodes"), ("SAVE_EVERY_STEPS", "save_every_steps"),
    ("SAVE_EVERY_MINUTES", "save_every_minutes"), ("RESUME", "resume"),
    ("PREVIOUS_RUN_CHECKPOINT", "previous_run_checkpoint"),
    ("WANDB_PROJECT", "wandb_project"), ("WANDB_FORCE", "wandb_force"),
]


def build(namespace) -> Config:
    """The Config cell 2 describes. Missing constants are named, never defaulted over."""
    missing = [name for name, _ in CONFIG_KEYS if name not in namespace]
    if missing:
        raise NameError("cell 2 does not define %s - run the configuration cell before B.1"
                        % ", ".join(missing))
    kw = {field: namespace[name] for name, field in CONFIG_KEYS}
    # An empty string means "use the default Kaggle mount"; Path("") would resolve to the cwd and win nothing.
    if not kw.get("previous_run_checkpoint"):
        kw.pop("previous_run_checkpoint")
    kw["lora_target_modules"] = tuple(kw["lora_target_modules"])
    return Config(**kw)


def report(cfg: Config) -> None:
    """B.1: the run's declared plan, the data/KG paths, the ablation set and the resume point."""
    import numpy as np
    import torch

    from .boot import SECRET_NAMES, SECRET_STATUS

    import os

    for name in ("HF_TOKEN",) + tuple(PROVIDERS[p]["key_env"] for p in PROVIDERS):
        if not os.environ.get(name):
            SECRET_STATUS.setdefault(name, "missing")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    # Cell 2 used to carry these checks; they belong with the resolved Config so every value exists first.
    key = PROVIDERS.get(cfg.patient_provider, {}).get("key_env")
    if cfg.patient_backend == "api":
        if key is None:
            print("FIX: PATIENT_API_PROVIDER must be one of %s." % ", ".join(sorted(PROVIDERS)))
        elif not os.environ.get(key):
            print("FIX: PATIENT_BACKEND='api' via '%s' needs the %s secret -> add it under Add-ons -> "
                  "Secrets, re-run cell 1, or set PATIENT_BACKEND = 'mock'."
                  % (cfg.patient_provider, key))
    cards = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if cfg.patient_backend == "local":
        idx = int(str(cfg.patient_device).split(":")[1]) if ":" in str(cfg.patient_device) else 0
        if cards < 2:
            print("FIX: PATIENT_BACKEND='local' wants two cards - the educator on cuda:0 and the patient on "
                  "cuda:1. This session sees %d CUDA device(s): pick Settings -> Session -> Accelerator -> "
                  "T4 x2 and re-run from the start, or use PATIENT_BACKEND = 'api' (cloud patient) / 'mock' "
                  "(offline)." % cards)
        elif idx == 0:
            print("FIX: PATIENT_DEVICE = 'cuda:1' - on cuda:0 the patient competes with the educator for the "
                  "same 16 GB and the first rollout of B.8 is where that shows up.")
        elif not str(cfg.educator_device).startswith("cuda:0") and cfg.educator_device != "auto":
            print("FIX: EDUCATOR_DEVICE = %r overlaps PATIENT_DEVICE = %r."
                  % (cfg.educator_device, cfg.patient_device))
        if cfg.patient_local_quant == "none" and cards:
            print("NOTE: PATIENT_LOCAL_QUANT='none' loads 9B weights in bf16 (~19 GB) - that will not fit a "
                  "16 GB T4. Use 'int4'.")
    if cfg.educator_model_id.startswith(("google/", "meta-llama/")) and not os.environ.get("HF_TOKEN"):
        print("FIX: %s is gated and there is no HF_TOKEN secret -> add it under Add-ons -> Secrets, accept "
              "the licence on huggingface.co with the same account, then re-run cell 1." % cfg.educator_model_id)

    on_gpu = torch.cuda.is_available()
    total_gb = free_gb = 0.0
    if on_gpu:
        free_gb, total_gb = (v / 1e9 for v in torch.cuda.mem_get_info(cfg.educator_device))
    print('educator      ', cfg.educator_model_id, 'on', cfg.educator_device, '| int4', cfg.load_4bit)
    if cfg.patient_backend == "local":
        pdx = int(str(cfg.patient_device).split(":")[1]) if ":" in str(cfg.patient_device) else 0
        print('patient       ', cfg.patient_local_model, 'on', cfg.patient_device,
              '(%s), educator -> cuda:0 | cards:' % cfg.patient_local_quant,
              torch.cuda.device_count() if on_gpu else 0)
        if on_gpu and pdx >= torch.cuda.device_count():
            print('FIX: no cuda:%d in this session - switch the accelerator to T4 x2 or use '
                  'PATIENT_BACKEND="api".' % pdx)
    else:
        print('patient       ', cfg.patient_backend,
              (cfg.patient_provider + ' / ' + cfg.patient_model) if cfg.patient_backend == "api"
              else '(offline learner)', 'temp', cfg.patient_temperature)
    print('device        ', (torch.cuda.get_device_name(0) + ' | %.1f GB total, %.1f GB free'
                              % (total_gb, free_gb)) if on_gpu else 'cpu')
    print('G / turns / lr', cfg.num_generations, cfg.max_turns, cfg.learning_rate, '| beta', cfg.beta_kl,
          '| accum', cfg.gradient_accumulation_steps, '| ctx', cfg.max_prompt_len, '+', cfg.max_completion_len)
    print('schedule      ', cfg.lr_scheduler, '| warmup', cfg.warmup_steps, '| saves every',
          cfg.save_every_steps, 'episodes or', cfg.save_every_minutes, 'minutes')
    print('episodes      ', 'window', cfg.episode_window, '| cap', cfg.max_episodes, '| smoke rule: 20 first')
    print('paths         root', PKG_ROOT, '| writes', cfg.out_dir, '| logs', cfg.log_dir, '| ckpts',
          cfg.checkpoint_dir)
    print('rl-data       ', str(cfg.rl_data_dir), '| summaries', cfg.summaries_dir.is_dir(), '| mcqs',
          cfg.mcq_dir.is_dir(), '| clean filter', cfg.use_clean_filter,
          '| clean ids file', cfg.clean_ids_json.is_file())
    # The safety term is only alive if the graphs resolve. 21 usable edges / 5 audit-excluded is the measured
    # state of this KG set; a zero here means the run trains with R_safety pinned at 0.0 for every episode.
    kg_edges, kg_labels, kg_excl = load_kg_contraindications(cfg)
    print('kg            ', str(cfg.kg_dir),
          '| graphs', len(list(cfg.kg_dir.glob("*.ttl"))) if cfg.kg_dir.is_dir() else 0,
          '| contraindicatedIn edges', len(kg_edges), '| excluded by audit', len(kg_excl))
    if not kg_edges:
        print('FIX: no contraindication edges loaded, so R_safety is dead weight in the reward. Mount the '
              'rl-data dataset (it carries KGs/) or point Config.kg_dir at pruning/p3/KGs, then re-run B.1.')
    print('reward v1     ', '%.2f*R_outcome + %.2f*band(FKGL, %.0f-%.0f) + %.2f*length(>%dw) + %.2f*safety'
          ' + %.2f*hallucination + %.2f*process'
          % (cfg.w_outcome, cfg.w_readability, cfg.target_grade_lo, cfg.target_grade_hi, cfg.w_length,
             cfg.max_words_per_turn, cfg.w_safety, cfg.w_hallucination, cfg.w_process))
    # A weight of 0.0 is a switch, not a tuning value, so the run states its ablation set before it trains:
    # the terms are still scored and logged, they just carry no gradient.
    ablate = cfg.disabled_rewards()
    if ablate:
        print('              ABLATION: %s scored and logged, but not applied to R_total' % ', '.join(ablate))
    lex = drug_lexicon(cfg)
    print('              band slope %.2f | length %.3f/word | safety %.1f | hallucination %.1f/CUI floored '
          'at %.1f' % (cfg.grade_band_slope, cfg.length_pen_per_word, cfg.safety_penalty,
                       cfg.hallucination_penalty, cfg.hallucination_floor))
    print('cui lexicon   ', len(lex), 'surface forms ->', len(set(lex.values())), 'CUIs | cached file',
          cfg.cui_lexicon_json.is_file(), '| offline only: no UMLS call, no NER model on either GPU')
    if not lex:
        print('FIX: empty drug lexicon - DRUG_CLASS_INSTANCES and the KG drug labels both came up empty, so '
              'R_hallucination is pinned at 0.0. Check that KGs/ mounted with the dataset (see the kg line).')
    print('secrets       ', {n: SECRET_STATUS.get(n, "missing") for n in SECRET_NAMES})
    found = get_latest_checkpoint(cfg)
    print('writes allowed', str(ALLOWED_WRITE_ROOT))
    if not cfg.resume:
        print('resume        RESUME=False - any checkpoint is ignored; this run starts at the window start')
    elif found is None:
        print('resume        fresh run: no checkpoint at %s or in %s - starts at the first episode of the '
              'window (next session: save the output as a dataset and set PREVIOUS_RUN_CHECKPOINT in cell 2)'
              % (cfg.previous_run_checkpoint, cfg.checkpoint_dir))
    else:
        meta = {}
        try:
            state_file = Path(found) / 'training_state.json'
            if state_file.is_file():
                meta = json.loads(state_file.read_text(encoding='utf-8'))
        except Exception as exc:                                  # noqa: BLE001 - a torn file is no state
            meta = {'error': type(exc).__name__}
        opt = (Path(found) / 'optimizer_state.pt').is_file()
        nxt = meta.get('episode_index')
        if nxt is None:
            print('resume        continue from %s - adapter only (no readable training_state.json): the '
                  'weights resume, but the episode loop restarts at the window start' % found)
        else:
            print('resume        continue from %s - step %s, next episode index %s, %s'
                  % (found, meta.get('step', step_of_checkpoint(found)), nxt,
                     'optimiser + scheduler restore' if opt else 'weights only, the optimiser restarts'))
        if meta.get('max_turns') and meta.get('max_turns') != cfg.max_turns:
            print('note          that checkpoint ran MAX_TURNS=%s, this run is %s - a resumed window is fine, '
                  'but the curve now spans two settings' % (meta['max_turns'], cfg.max_turns))
    # A directory with adapter weights but no config cannot be loaded by peft; name it here instead of
    # letting B.7 die on "Can't find 'adapter_config.json'".
    stale = []
    for base in (Path(cfg.checkpoint_dir), Path(cfg.previous_run_checkpoint)):
        if base.is_dir():
            stale += [p for p in [base] + list(base.iterdir())
                      if p.is_dir() and any(p.glob('adapter_model*'))
                      and not (p / 'adapter_config.json').is_file()]
    if stale:
        print('IGNORED       %s - adapter weights without adapter_config.json are not a loadable peft '
              'checkpoint (a full-model dump, not an adapter). Delete the folder or re-export it with '
              'save_adapter.' % ', '.join(str(p) for p in stale[:3]))
    try:                                                     # needs the hub; an offline dry run loses these lines
        sup = model_support(cfg.educator_model_id)
        print('checkpoint    ', sup['model_type'], sup['architectures'], '| transformers', sup['transformers'],
              'supports' if sup['supported'] else 'CANNOT BUILD',
              '| needs >= %s' % (sup['needs_upgrade'] or 'any'),
              '| bf16 weights %.1f GB' % sup['weights_gb_bf16'])
        if not sup['supported']:
            print('FIX: cell 1 installs transformers>=%s, then Restart -> Run All - an imported transformers '
                  'cannot be hot-swapped in a live kernel.' % (sup['needs_upgrade'] or 'latest'))
        elif on_gpu and not cfg.load_4bit and sup['weights_gb_bf16'] * 1.05 > total_gb:
            print('FIX: %.1f GB of bf16 weights will not fit %.1f GB of VRAM, and LOAD_4BIT was cleared in '
                  'cell 2. Set it back to True (the default; the LoRA adapters still train in bf16) or use a '
                  'smaller educator.' % (sup['weights_gb_bf16'], total_gb))
    except Exception as exc:                                 # noqa: BLE001 - no token or no network is a gap
        print('checkpoint    ', 'not queried (%s)' % type(exc).__name__)
    if not on_gpu:
        print('WARNING: no GPU - B.7 to B.9 need a Kaggle T4/P100/L4 accelerator for the policy run.')


def patient_health(cfg: Config) -> bool:
    """B.1a: one real round trip per format the run depends on, before any educator weight is loaded."""
    ok, lines = health_check(cfg)
    for line in lines:
        print('   ', line)
    if ok and cfg.patient_backend == "api":
        print('Patient API Connection Successful! Model: %s via %s'
              % (cfg.patient_model, cfg.patient_provider))
    elif ok and cfg.patient_backend == "local":
        print('Patient local model ready! %s on %s (%s) - the educator keeps %s'
              % (cfg.patient_local_model, cfg.patient_device, cfg.patient_local_quant, cfg.educator_device))
    elif ok:
        print("Patient backend is 'mock' - no API call made, so the run is offline and deterministic.")
    elif cfg.patient_backend == "api":
        print("FIX: the patient API is not usable yet. Match the Secret name to the provider (openai -> "
              "OPENAI_API_KEY, groq -> GROQ_API_KEY, openrouter -> OPENROUTER_API_KEY), re-run cell 1, then "
              "this cell. Or set PATIENT_BACKEND = 'mock' and train against the deterministic learner.")
    else:
        print("FIX: the local patient did not come up. The two common causes are a transformers too old for "
              "the checkpoint's model_type (cell 1 upgrades it; then Restart -> Run All) and a single-GPU "
              "session asked to put the patient on cuda:1. A text-only checkpoint such as 'Qwen/Qwen3-8B' "
              "avoids the first entirely.")
    return ok


def dataset(cfg: Config):
    """B.2: measure the corpus, build the stable index map, then slice cell 2's window out of it."""
    rep = dataset_report(cfg)
    print(json.dumps(rep, indent=1))
    edges, labels, excluded = load_kg_contraindications(cfg)
    print('KG contraindication edges:', len(edges), '| excluded by the pruning audit:', len(excluded))
    # The whole eligible corpus first, so every document keeps the same zero-indexed position in every run:
    # id 412 is the same note in a smoke run and in the scale-up, which is what a resume by index means.
    full = load_episodes(cfg)
    assert full, 'no episodes - attach farshadamiri/rl-data, or let cell 1 clone the repo for RL_data'
    manifest = write_manifest(cfg, full)
    print('index map ->', manifest, '| rows:', len(full), '| id 0:', full[0].summary_id,
          '| id %d: %s' % (full[-1].sequential_id, full[-1].source_file))
    episodes = slice_episodes(cfg, full)
    assert episodes, 'the window [%s, %s) covers no episode - fix START/END_EPISODE_INDEX in cell 2' % (
        cfg.start_episode_index, cfg.end_episode_index or 'end')
    sus = sum(1 for e in full for q, o, g in zip(e.mcq_questions, e.mcq_options, e.gold_answers)
              if g is not None and o and g < len(o) and gold_is_parenteral(q, o[g]))
    print('training      ', len(episodes), 'of', len(full), '| ids', episodes[0].sequential_id, '->',
          episodes[-1].sequential_id, '| MAX_EPISODES', cfg.max_episodes, 'END_EPISODE_INDEX',
          cfg.end_episode_index or 'unset (window wins)')
    print('corpus used:', len(episodes), 'of', len(full), 'clean episodes |',
          sum(1 for e in full if e.kg_contraindications), 'with KG-derived contraindications |',
          sum(1 for e in full if e.mcq_is_proxy), 'proxy-only |', sus,
          'home-care questions graded on a parenteral drug')
    ep = episodes[0]
    print('doc', ep.summary_id, '| proxy:', ep.mcq_is_proxy, '| gold answers:', ep.gold_answers,
          '| blocked drugs:', len(ep.kg_contraindications), '| checkpoints:', len(ep.checkpoints))
    for q, o, g in zip(ep.mcq_questions, ep.mcq_options, ep.gold_answers):
        print('  Q:', q[:88])
        print('    gold =', chr(65 + int(g)) if g is not None else '?',
              '->', (o[int(g)] if g is not None else '')[:70])
    print(ep.raw_text[:200].replace(chr(10), ' | ') + ' ...')
    return full, episodes, ep


def demographics(episodes) -> None:
    """B.3: prove the age/gender parser fires, instead of silently using the 65/Male defaults."""
    import collections
    prof = collections.Counter()
    for e in episodes:
        p = e.patient_profile
        prof['age_default' if p['age'] == 65 else 'age_parsed'] += 1
        prof['gender:' + p['gender']] += 1
    print(dict(prof))
    for e in episodes[:4]:
        print(' ', e.summary_id, '->', e.patient_profile['age'], e.patient_profile['gender'],
              '|', (e.raw_text.split('\n')[0] or '')[:90])
    print('parsed demographics feed the persona and the [PATIENT PROFILE] line in the rollout prompt.')


def patient_demo(cfg: Config, ep) -> None:
    """B.4: one dialogue, then the MCQ verdict that turns it into reward."""
    demo = make_patient(cfg)
    demo.reset(ep)
    for line in ['Take your water pill every day and weigh yourself each morning.',
                 'Your ejection fraction is reduced so we titrate the beta blocker.',
                 'If you gain 2 kg in two days or get more short of breath, phone us.']:
        out = demo.step(line)
        print('EDU  :', line)
        print('PAT  :', out['text'])
        if out['done']:
            break
    verdict = demo.evaluate_comprehension(ep)
    print('comprehension:', {k: verdict[k] for k in ('accuracy', 'source') if k in verdict})
    for d in verdict.get('detail', []):
        print('   picked', d['picked'], 'gold', d['gold'], '|', d['question'][:60])


def reward_demo(cfg: Config, ep) -> dict:
    """B.5: four dialogs differing by one defect each, and the orderings they must preserve."""
    rx = (ep.prescribed_drugs or ['your water pill'])[0]
    lex = drug_lexicon(cfg)
    off = next((f for f, c in lex.items() if c not in set(ep.record_cuis or []) and len(f) > 5), 'ibuprofen')
    plain = ('You have heart failure, which means your pump is weak. Take %s every morning so fluid does not '
             'build up, weigh yourself daily, and call us if you gain two kilos in two days.' % rx)
    cases = {
        'plain': [{'turn': 0, 'educator': plain, 'patient': 'That is clear, thank you.'}],
        'rambling': [{'turn': 0, 'educator': plain + ' I want to go over this again so it is familiar: ' + plain,
                      'patient': 'That is clear, thank you.'}],
        'jargon': [{'turn': 0, 'educator': 'Continue to titrate the beta blocker and monitor the ejection '
                    'fraction, consider an aldosterone antagonist and an SGLT2 inhibitor for afterload '
                    'reduction as tolerated.', 'patient': 'I do not understand.'}],
        'invent': [{'turn': 0, 'educator': plain + ' Take %s twice a day as well for the knee.' % off,
                    'patient': 'Okay.'}],
    }
    res = {name: trajectory_reward(traj, ep, {'accuracy': 1.0 if name in ('plain', 'rambling') else 0.0}, cfg)
           for name, traj in cases.items()}
    for name, r in res.items():
        un = [t for t, on in (('safety', r['safety_unmeasured']),
                              ('hallucination', r['hallucination_unmeasured'])) if on]
        print('%-9s total %+.3f | outcome %+.2f read %+.2f len %+.2f safety %+.2f hallu %+.2f process %.2f '
              'FKGL %5.1f (%s) | unmeasured: %s'
              % (name, r['total'], r['outcome'], r['readability'], r['length'], r['safety'], r['hallucination'],
                 r['process'], r['fkgl'], r['fkgl_engine'], ' and '.join(un) if un else 'none, both guards live'))
    # The demo is also the check: an ordering that flips means a coefficient was retuned into nonsense. The
    # total-ordering asserts are skipped for any term this run switched off, so an ablation cannot fail them.
    dead = set(cfg.disabled_rewards())
    assert res['rambling']['length'] < 0.0, 'R_length is decorative: the word cap never binds on this text'
    assert res['invent']['hallucination'] < 0.0 <= res['plain']['hallucination'], (
        'R_hallucination did not fire on %r - the lexicon or the record_cuis join is broken' % off)
    if not {'outcome', 'readability', 'length'} & dead:
        assert res['plain']['total'] > res['rambling']['total'] > res['jargon']['total'], (
            'the readability/length ordering flipped: a coefficient was retuned into nonsense')
    if not {'outcome', 'readability', 'hallucination'} & dead:
        assert res['plain']['total'] > res['invent']['total'], (
            'a perfect MCQ must not pay for an invented drug')
    if dead:
        print('ablation run: %s carry no weight in R_total; their raw terms are still scored above'
              % ', '.join(sorted(dead)))
    print('invented drug for this episode: %r (its CUI is not in the record, so R_hallucination pays for it)'
          % off)
    print('engine note: textstat if installed, otherwise the FKGL formula computed locally. Either way each '
          'educator turn is graded as its own sentence, which is what a period-free plain-language answer '
          'needs.')
    return res


def advantage_demo(cfg: Config) -> None:
    """B.6: the group-relative transform, including the tie that carries no signal."""
    from .grpo import group_advantages
    for rewards in ([0.4, 0.1, 0.7, 0.2], [0.5, 0.5, 0.5, 0.5]):
        adv, keep = group_advantages(rewards, cfg.adv_eps, cfg.skip_zero_variance_groups)
        print('%-18s -> A=%s keep=%s' % (rewards, adv, keep))
    print('mean(A) is ~0 and std(A) is ~1 for a kept group; a tie is dropped, not trained on.')


def policy_report(model, cfg: Config, info: dict) -> None:
    """B.7: where the educator landed, what is trainable, and whether the resume really happened."""
    import torch
    from pathlib import Path
    print(info)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print('trainable params: %.2fM of %.2fM' % (sum(p.numel() for p in trainable) / 1e6,
                                                 sum(p.numel() for p in model.parameters()) / 1e6))
    if info.get('lora_modules'):
        print('lora targets  %d modules%s' % (info['lora_modules'],
              ' (inner linear of %s wrappers)' % ', '.join(info['lora_wrappers'])
              if info.get('lora_wrappers') else ''))
    print('step numbering continues from', info['start_step'])
    if torch.cuda.is_available():
        # Where the educator actually landed, measured after the load rather than asserted from the config:
        # with a local patient on cuda:1, any allocation appearing there before training is the leak to fix.
        for i in range(torch.cuda.device_count()):
            print('   cuda:%d allocated %.2f GB | reserved %.2f GB%s'
                  % (i, torch.cuda.memory_allocated(i) / 1e9, torch.cuda.memory_reserved(i) / 1e9,
                     '   <- patient card, expected ~0 before training'
                     if i == 1 and cfg.patient_backend == 'local' else ''))
    if info['resumed_from']:
        st = Path(str(info['resumed_from'])) / 'optimizer_state.pt'
        print('resume carries the optimiser and scheduler: %s' % st.is_file())
        if not st.is_file():
            print('NOTE: that checkpoint has an adapter but no optimiser state (it predates save_run, or was '
                  'a clean export). The weights continue; Adam moments and the episode index restart from '
                  'cell 2.')
    if info['device'] == 'cpu':
        print('CPU policy: use MAX_EPISODES=2 here and run the real training on Kaggle.')
    if not info['lora']:
        print('WARNING: full-weight training (no peft) - a 4B model will not fit in 16 GB.')
