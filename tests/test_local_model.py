"""Offline tests for free mode (investor/local_model.py).

The real Qwen3 model can't be downloaded in a test, so a tiny fake tokenizer
and fake model stand in. They follow the same rules as the real ones:
left padding, a </think> token between reasoning and answer, an end token,
and output cut off when max_new_tokens runs out.
Needs PyTorch; skipped if it isn't installed.
"""

import re

import pytest

torch = pytest.importorskip("torch")

from investor import analysis, articles as A, config
from investor.local_model import LocalModelClient
from investor.mock import MockRiverClient
from investor.pilot import Pilot
from investor.river import CostTracker

ARTS = A.load_articles()
PAD, END, THINK_END = 0, 1, 5        # special token ids in the fake vocabulary
ROLE_RE = re.compile(r"<\|(user|assistant)\|>")


class FakeEncoding(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    pad_token_id, eos_token_id, padding_side = PAD, END, "right"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert enable_thinking and not tokenize and add_generation_prompt
        return "".join(f"<|{m['role']}|>{m['content']}" for m in messages) + "<|assistant|>"

    def encode(self, text):
        return [ord(c) + 10 for c in text]

    def __call__(self, texts, return_tensors, padding):
        assert self.padding_side == "left"
        rows = [self.encode(t) for t in texts]
        n = max(map(len, rows))
        ids = [[PAD] * (n - len(r)) + r for r in rows]
        mask = [[0] * (n - len(r)) + [1] * len(r) for r in rows]
        return FakeEncoding(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))

    def convert_tokens_to_ids(self, token):
        return THINK_END if token == "</think>" else None

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i - 10) for i in ids if i >= 10)


class FakeModel:
    """Answers like the mock model, but as token ids with <think>...</think>."""
    device = "cpu"

    class generation_config:
        eos_token_id = [END]

    def __init__(self, long_thinking=False):
        self.mock = MockRiverClient(CostTracker(1e9), ARTS,
                                    prices={config.LOCAL_MODEL: {"input": 0, "output": 0}})
        self.tok = FakeTokenizer()
        self.long_thinking = long_thinking
        self.batches = []

    def _messages(self, text):
        parts = ROLE_RE.split(text)[1:]            # role, content, role, content, ...
        msgs = [{"role": parts[i], "content": parts[i + 1]} for i in range(0, len(parts), 2)]
        return [m for m in msgs if m["content"]]   # drop the empty generation prompt

    def generate(self, input_ids, attention_mask, max_new_tokens, **kw):
        self.batches.append(len(input_ids))
        outs = []
        for row in input_ids.tolist():
            text = self.tok.decode([t for t in row if t != PAD])
            msgs = self._messages(text)
            r = self.mock.chat(config.LOCAL_MODEL, msgs, max_new_tokens)
            reasoning = r["reasoning"] * (500 if self.long_thinking else 1)
            gen = self.tok.encode("<think>" + reasoning) + [THINK_END] + self.tok.encode("\n\n" + r["content"]) + [END]
            outs.append(gen[:max_new_tokens])
        n = max(map(len, outs))
        outs = [g + [PAD] * (n - len(g)) for g in outs]
        return torch.cat([input_ids, torch.tensor(outs)], dim=1)


def make_client(**kw):
    model = FakeModel(**kw)
    return LocalModelClient(CostTracker(1.0), model=model, tokenizer=FakeTokenizer(),
                            batch_size=4, wait_for_batch=0.2), model


def test_splits_reasoning_from_answer():
    c, _ = make_client()
    r = c.chat(config.LOCAL_MODEL, [{"role": "user", "content": "Suppose you read two news articles"}], 600)
    assert r["finish_reason"] == "stop"
    assert r["content"].startswith(("NO", "YES")) and "</think>" not in r["content"]
    assert r["reasoning"] and "<think>" not in r["reasoning"]
    assert r["cost_usd"] == 0 and r["reasoning_tokens"] < r["completion_tokens"]


def test_runaway_thinking_is_marked_as_cut_off():
    c, _ = make_client(long_thinking=True)
    r = c.chat(config.LOCAL_MODEL, [{"role": "user", "content": "Suppose you read two news articles"}], 200)
    assert r["finish_reason"] == "length" and r["content"] == "" and r["completion_tokens"] == 200


def test_pilot_runs_on_local_model_in_batches(tmp_path):
    c, model = make_client()
    subset = {k: ARTS[k] for k in list(ARTS)[:3]}
    p = Pilot(c, subset, tmp_path, models=[config.LOCAL_MODEL], n_self_theory=2, workers=4,
              log=lambda *a: None)
    s = p.run()
    recs = analysis.load_records(tmp_path)
    tasks = [r["task"] for r in recs]
    assert tasks.count("A") == 21 and tasks.count("B") == 21 and tasks.count("C") == 6
    assert tasks.count("D") == 2
    assert s["spent"] == 0 and s["stopped"] is None
    assert max(model.batches) > 1, "requests should be batched together"
    assert all(r["parsed"]["ok"] for r in recs if r["task"] == "A")
    res = analysis.summarize(tmp_path, show=lambda *a: None)
    assert (tmp_path / "money_vs_tone.png").exists()
    assert len(res["a"]) == 21
