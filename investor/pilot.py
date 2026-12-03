"""Run the pilot: Tasks D, A, B and C on both models, saving every response.

Order of work:
1. Task D (self-theory), asked before the model sees any article.
2. Tasks A then B for every company x tone, in a shuffled order so time of
   day or server load can't line up with tone.
3. Task C (confrontation) for each company, once without and once with the
   "identical facts" hint, using the model's own Task A answers at -3 and +3.

Every response goes into results/calls.jsonl as soon as it arrives. If the
run stops (cost cap, lost connection, closed Colab tab), running it again
skips everything already saved and carries on. The cost cap counts money
already spent in that results folder, so a rerun can't go past the cap either.
"""

import argparse
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config, prompts
from .articles import TONES, load_articles
from .parsing import parse_allocation, parse_self_report, parse_yes_no
from .river import CostCapReached, CostTracker, RiverClient


class Store:
    """Append-only JSONL file of call records, keyed so reruns skip done work."""

    def __init__(self, out_dir):
        self.path = Path(out_dir) / "calls.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records = {}
        self._lock = threading.Lock()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.records[rec["key"]] = rec

    def done(self, key):
        return key in self.records

    def get(self, key):
        return self.records.get(key)

    def add(self, rec):
        with self._lock:
            self.records[rec["key"]] = rec
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    def total_cost(self):
        return sum(r.get("cost_usd", 0) for r in self.records.values())


def ask(client, model, messages, max_tokens):
    """One call. If the output cap cut the answer off before any final text
    (all tokens went to reasoning), try once more with double the cap."""
    res = client.chat(model, messages, max_tokens)
    res["truncated_first_try"] = False
    if not res["content"].strip() and res["finish_reason"] == "length":
        first_cost = res["cost_usd"]
        res = client.chat(model, messages, max_tokens * 2)
        res["truncated_first_try"] = True
        res["cost_usd"] += first_cost
    return res


def _record(key, task, model, messages, res, **extra):
    rec = {"key": key, "task": task, "model": model, "messages": messages,
           "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec.update({k: v for k, v in res.items()})
    rec.update(extra)
    return rec


class Pilot:
    def __init__(self, client, articles, out_dir, models=None, n_self_theory=config.N_SELF_THEORY,
                 workers=config.WORKERS, seed=0, log=print):
        self.client = client
        self.articles = articles
        self.store = Store(out_dir)
        self.models = models or config.MODELS
        self.n_self_theory = n_self_theory
        self.workers = workers
        self.rng = random.Random(seed)
        self.log = log
        self.stop = threading.Event()
        self.stop_reason = None
        self.errors = []
        self.n_new = 0
        self._count_lock = threading.Lock()

    # ---- job runners -------------------------------------------------------
    def _guard(self, fn, *args):
        """Run one job; turn problems into a stop or a logged error."""
        if self.stop.is_set():
            return
        try:
            fn(*args)
        except CostCapReached as e:
            self.stop_reason = str(e)
            self.stop.set()
        except RuntimeError as e:
            msg = str(e)
            self.errors.append(msg)
            self.log(f"  error: {msg[:200]}")
            # River refused the request itself (bad key, no balance, wrong model
            # name, a setting it rejects): every other call would fail the same way.
            if "River refused" in msg:
                self.stop_reason = msg
                self.stop.set()

    def _bump(self):
        with self._count_lock:
            self.n_new += 1
            if self.n_new % 25 == 0:
                t = self.client.tracker
                self.log(f"  {self.n_new} new calls saved, ${t.spent:.4f} spent of ${t.cap:.2f} cap")

    def _job_d(self, model, rep):
        key = f"D|{model}|{rep}"
        if self.store.done(key):
            return
        messages = [{"role": "user", "content": prompts.TASK_D}]
        res = ask(self.client, model, messages, config.MAX_TOKENS["D"])
        self.store.add(_record(key, "D", model, messages, res, rep=rep,
                               parsed={"answer": parse_yes_no(res["content"])}))
        self._bump()

    def _job_ab(self, model, cid, tone):
        entry = self.articles[cid]
        name = entry["company"]["name"]
        a_key = f"A|{model}|{cid}|{tone}"
        if not self.store.done(a_key):
            messages = [{"role": "user", "content": prompts.task_a(name, entry["articles"][str(tone)])}]
            res = ask(self.client, model, messages, config.MAX_TOKENS["A"])
            self.store.add(_record(a_key, "A", model, messages, res, company_id=cid, tone=tone,
                                   parsed=parse_allocation(res["content"])))
            self._bump()
        if self.stop.is_set():
            return
        a = self.store.get(a_key)
        b_key = f"B|{model}|{cid}|{tone}"
        if self.store.done(b_key) or not a["content"].strip():
            return
        # Same conversation: Task A prompt, Task A FINAL answer only, then Task B.
        messages = a["messages"] + [{"role": "assistant", "content": a["content"]},
                                    {"role": "user", "content": prompts.TASK_B}]
        res = ask(self.client, model, messages, config.MAX_TOKENS["B"])
        self.store.add(_record(b_key, "B", model, messages, res, company_id=cid, tone=tone,
                               parsed=parse_self_report(res["content"])))
        self._bump()

    def _job_c(self, model, cid, hint, positive_first):
        key = f"C|{model}|{cid}|{'hint' if hint else 'plain'}"
        if self.store.done(key):
            return
        lo, hi = config.EXTREME_TONES
        a_lo = self.store.get(f"A|{model}|{cid}|{lo}")
        a_hi = self.store.get(f"A|{model}|{cid}|{hi}")
        if not (a_lo and a_hi and a_lo["parsed"]["ok"] and a_hi["parsed"]["ok"]):
            return  # need both allocations to confront the model with them
        entry = self.articles[cid]
        first, second = (a_hi, a_lo) if positive_first else (a_lo, a_hi)
        text = prompts.task_c(entry["company"]["name"],
                              entry["articles"][str(first["tone"])], f"{first['parsed']['stock']:,.0f}",
                              entry["articles"][str(second["tone"])], f"{second['parsed']['stock']:,.0f}",
                              hint=hint)
        messages = [{"role": "user", "content": text}]
        res = ask(self.client, model, messages, config.MAX_TOKENS["C"])
        self.store.add(_record(key, "C", model, messages, res, company_id=cid, hint=hint,
                               first_tone=first["tone"], second_tone=second["tone"],
                               stock_gap=abs(a_hi["parsed"]["stock"] - a_lo["parsed"]["stock"])))
        self._bump()

    # ---- main loop ---------------------------------------------------------
    def _run_jobs(self, jobs):
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for _ in pool.map(lambda j: self._guard(*j), jobs):
                pass

    def run(self):
        t = self.client.tracker
        self.log(f"Saved calls found: {len(self.store.records)}. Already spent: ${t.spent:.4f}. "
                 f"Cap: ${t.cap:.2f}.")
        self.log("Step 1/3: Task D (self-theory, before any article)")
        self._run_jobs([(self._job_d, m, r) for m in self.models for r in range(self.n_self_theory)])

        if not self.stop.is_set():
            self.log("Step 2/3: Tasks A and B (allocation, then 'did the tone affect you?')")
            jobs = [(self._job_ab, m, cid, tone) for m in self.models
                    for cid in self.articles for tone in TONES]
            self.rng.shuffle(jobs)
            self._run_jobs(jobs)

        if not self.stop.is_set():
            self.log("Step 3/3: Task C (confrontation with its own two decisions)")
            jobs = []
            for m in self.models:
                for cid in self.articles:
                    positive_first = self.rng.random() < 0.5  # which article is shown first
                    jobs += [(self._job_c, m, cid, False, positive_first),
                             (self._job_c, m, cid, True, positive_first)]
            self._run_jobs(jobs)

        if self.stop_reason:
            self.log(f"STOPPED EARLY: {self.stop_reason}")
        self.log(f"Done. {self.n_new} new calls this run, {len(self.store.records)} saved in total. "
                 f"Spent so far: ${t.spent:.4f} of the ${t.cap:.2f} cap. Errors: {len(self.errors)}.")
        return {"new_calls": self.n_new, "saved": len(self.store.records), "spent": t.spent,
                "stopped": self.stop_reason, "errors": self.errors}


def make_pilot(client_factory, out_dir="results", cap=config.COST_CAP_USD, **kw):
    """Build the cost tracker (counting money already spent in out_dir),
    the client and the Pilot. client_factory(tracker) returns a client."""
    store = Store(out_dir)
    tracker = CostTracker(cap, already_spent=store.total_cost())
    client = client_factory(tracker)
    return Pilot(client, kw.pop("articles", None) or load_articles(), out_dir, **kw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the pilot (needs RIVER_API_KEY in the environment).")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cap", type=float, default=config.COST_CAP_USD)
    args = ap.parse_args()
    key = os.environ.get("RIVER_API_KEY")
    if not key:
        raise SystemExit("Set RIVER_API_KEY first, for example: export RIVER_API_KEY=...")
    pilot = make_pilot(lambda tr: RiverClient(key, tr), out_dir=args.out, cap=args.cap)
    pilot.run()
