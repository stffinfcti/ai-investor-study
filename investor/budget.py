"""Shared River spend ledger for phases outside the resumable study Store.

The ledger never contains API keys, request headers, prompts, or raw model
answers: only cost and token metadata. It lets each new phase start with the
money already spent by earlier phases. The main study Store remains the source
of truth for calls inside its own results directory and is added separately by
the run wrapper, so those calls are not double-counted here.
"""

import json
import threading
import time
from pathlib import Path

from . import config
from .river import CostTracker

_LOCK = threading.Lock()


def path_for(path=None):
    return Path(path or config.BUDGET_LEDGER)


def read_rows(path=None):
    p = path_for(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def spent(path=None):
    return sum(row.get("cost_usd", 0.0) for row in read_rows(path))


def ensure_seed(path=None):
    """Record pre-ledger pilot/probe spend once, conservatively rounded up."""
    p = path_for(path)
    rows = read_rows(p)
    if any(row.get("phase") == "pre_study_baseline" for row in rows):
        return
    append(path=p, phase="pre_study_baseline", model="", cost_usd=config.PRE_STUDY_SPENT_USD,
           note="completed pilot, key check, and reasoning probes; rounded up")


def append(path=None, **row):
    p = path_for(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row)
    row.setdefault("time", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    line = json.dumps(row, sort_keys=True)
    with _LOCK:
        with p.open("a") as f:
            f.write(line + "\n")


def record_result(path, phase, result, key=None):
    append(path=path, phase=phase, key=key, model=result.get("model"),
           cost_usd=result.get("cost_usd", 0.0),
           prompt_tokens=result.get("prompt_tokens"),
           completion_tokens=result.get("completion_tokens"),
           reasoning_tokens=result.get("reasoning_tokens"),
           request_id=result.get("request_id"))


def tracker(path=None, cap=config.COST_CAP_USD):
    """A cost tracker whose starting balance includes all prior ledger phases."""
    ensure_seed(path)
    return CostTracker(cap, already_spent=spent(path))
