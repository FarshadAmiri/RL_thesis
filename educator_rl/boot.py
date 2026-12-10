"""Notebook bootstrap: credentials, the clone and the environment report.

This is the one module cell 1 can call before the package is on disk, because cell 1 is what puts it there:
pip, then the clone, then `import educator_rl`. Everything here is environment plumbing - reading Kaggle
Secrets into `os.environ` (a Kaggle Secret is not an environment variable) and printing what the kernel
actually offers, so the notebook's own code stays about training.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

DEFAULT_REPO_URL = "https://github.com/FarshadAmiri/RL_thesis"

# Only credentials live here. The three *_API_KEY names are the patient providers (only the chosen one is
# read), WANDB_API_KEY turns tracking on, and RL_THESIS_REPO may carry a private clone URL.
SECRET_NAMES = ["RL_THESIS_REPO", "HF_TOKEN", "OPENAI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY",
                "WANDB_API_KEY"]

SECRET_STATUS: dict = {}


def redact(url) -> str:
    """Strip credentials from a URL before it is printed (a private clone URL can carry a token)."""
    return re.sub(r"//[^/@]*@", "//***@", url or "")


def load_secrets(names=None) -> dict:
    """Pull Kaggle Secrets into `os.environ` and report presence only - never a value.

    Returns {name: 'secret' | 'env' | 'default' | 'missing'}. Off Kaggle there is no kaggle_secrets module,
    so a plain exported environment variable is the supported local path. 'default' means this module's own
    fallback wrote it on a previous run, which is why re-running cell 1 cannot turn 'missing' into a
    trustworthy 'env'.
    """
    names = list(names or SECRET_NAMES)
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
    except Exception:                                        # noqa: BLE001 - NameError off Kaggle
        client = None
        print("kaggle_secrets not importable - not on Kaggle; using the exported environment only.")
    status = {}
    for name in names:
        value = None
        if client is not None:
            try:
                value = client.get_secret(name)
            except Exception:                                # noqa: BLE001 - a missing secret raises
                value = None
        if value:
            os.environ[name] = value.strip()
            status[name] = "secret"
        elif not os.environ.get(name):
            status[name] = "missing"
        else:
            status[name] = "default" if os.environ[name] == DEFAULT_REPO_URL else "env"
    SECRET_STATUS.update(status)
    print("secret sources:", status)
    print("never print a secret; if a name above reads 'missing', add it under Input & output -> Add-ons -> "
          "Secrets.")
    print("HF_TOKEN is the one that blocks a run: the default educator is gated, so the token must exist as a "
          "secret AND the licence must be accepted on huggingface.co with the same account. Of the patient "
          "keys, only the provider chosen in cell 2 is used, and none is needed for the default 'local' "
          "backend - the patient is a checkpoint on the second card - nor for 'mock'. WANDB_API_KEY is "
          "optional: without it the run logs to the CSV and JSONL only.")
    return status


def report(*, repo_dir, repo_url, sha, pip_exit, clone_ok, clone_err="", link_repo=True) -> dict:
    """Print the runtime facts cell 1 exists to establish, and return the transformers version pair."""
    try:
        import transformers
        tv = tuple(int(x) for x in transformers.__version__.split("+")[0].split(".")[:2] if x.isdigit())
        tv_text = transformers.__version__
    except ImportError:
        tv, tv_text = (0, 0), "absent"
    print("transformers", tv_text, "| pip exit", pip_exit,
          "| ready" if tv >= (5, 5) else "| BELOW THE 5.5 FLOOR")
    if tv < (5, 5):
        print("FIX: this kernel still holds the old transformers module. Runtime -> Restart runtime, then Run "
              "All. If the version stays low, pip had no network: run the install line again and read its error.")
    if link_repo:
        print("repo:", redact(repo_url), "->",
              ("ok at commit " + sha) if clone_ok else "FAILED: " + clone_err[:120])
    root = Path(repo_dir).resolve() if Path(repo_dir).is_dir() else Path.cwd()
    print("working root:", root, "(B.1 prints the resolved output/, logs/ and checkpoints/ trees)")
    import torch
    print('python', sys.version.split()[0], '| torch', torch.__version__,
          '| cuda', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'UNAVAILABLE')
    if not torch.cuda.is_available():
        print('FIX: attach a GPU under Settings -> Session -> Accelerator (T4 x2 or L4 x4) - Kaggle grants one '
              'only when the session (re)starts, so Run All afterwards. If one is already attached, check '
              'nvidia-smi: a working driver with no torch device means torch was replaced by a build for '
              'another CUDA version, and the image build must be restored. B.7-B.9 are not feasible on CPU.')
    return tv
