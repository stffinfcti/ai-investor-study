"""Free mode: run the pilot on a small open reasoning model on your own GPU
(Google Colab's free T4 works), with no API key and no credits.

This is a FIRST LOOK, not the study. A 1.7-billion-parameter model is far
smaller than the models the study tests, so its behaviour can differ. Use it
to see the pipeline work end to end and to get a feel for the data.

The client below behaves exactly like RiverClient (same chat() method, same
result fields), so the pilot and analysis code don't change. Two things are
added for speed:

* Batching: the pilot sends several requests at once from separate threads.
  A background thread groups them and runs them through the GPU together,
  which is many times faster than one at a time.
* Qwen3 writes its private reasoning between <think> and </think>. We split
  the output there: before = "reasoning", after = "content". This matches
  River's reasoning_content / content split.
"""

import itertools
import queue
import threading
import time

from . import config

THINK_END = "</think>"
_counter = itertools.count(1)


class _Request:
    def __init__(self, messages, max_tokens):
        self.messages = messages
        self.max_tokens = max_tokens
        self.done = threading.Event()
        self.result = None
        self.error = None


class LocalModelClient:
    """Same interface as RiverClient, backed by a Hugging Face model."""

    def __init__(self, tracker, model=None, tokenizer=None, model_name=config.LOCAL_MODEL,
                 batch_size=config.LOCAL_BATCH_SIZE, temperature=config.TEMPERATURE,
                 top_p=0.95, top_k=20, wait_for_batch=0.5, seed=0):
        self.tracker = tracker          # kept so pilot code works; every call costs $0
        self.model_name = model_name
        self.batch_size = batch_size
        self.temperature = temperature
        self.top_p, self.top_k = top_p, top_k
        self.wait_for_batch = wait_for_batch
        if model is None or tokenizer is None:
            model, tokenizer = load_model(model_name)
        self.model, self.tok = model, tokenizer
        self.tok.padding_side = "left"   # batched generation needs padding on the left
        self.think_end_id = self.tok.convert_tokens_to_ids(THINK_END)
        self.stop_ids = _stop_ids(model, tokenizer)
        self._seed = seed
        self._queue = queue.Queue()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    # -- same methods as RiverClient -----------------------------------------
    def list_models(self):
        return [self.model_name]

    def chat(self, model, messages, max_tokens, reasoning_effort=None, temperature=None):
        req = _Request(messages, max_tokens)
        self._queue.put(req)
        req.done.wait()
        if req.error:
            raise req.error
        self.tracker.settle(0.0, 0.0)
        return req.result

    # -- batching worker -----------------------------------------------------
    def _loop(self):
        while True:
            first = self._queue.get()
            batch = [first]
            deadline = time.time() + self.wait_for_batch
            while len(batch) < self.batch_size and time.time() < deadline:
                try:
                    batch.append(self._queue.get(timeout=max(0.0, deadline - time.time())))
                except queue.Empty:
                    break
            try:
                for req, res in zip(batch, self._generate(batch)):
                    req.result = res
            except Exception as e:  # pass the error to every waiting caller
                for req in batch:
                    req.error = RuntimeError(f"Local model failed: {e}")
            for req in batch:
                req.done.set()

    def _generate(self, batch):
        import torch

        texts = [self.tok.apply_chat_template(r.messages, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=True) for r in batch]
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
        max_new = max(r.max_tokens for r in batch)
        self._seed += 1
        torch.manual_seed(self._seed)
        start = time.time()
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=True,
                                      temperature=self.temperature, top_p=self.top_p, top_k=self.top_k,
                                      pad_token_id=self.tok.pad_token_id)
        seconds = time.time() - start
        prompt_len = enc["input_ids"].shape[1]
        results = []
        for i, r in enumerate(batch):
            new = out[i, prompt_len:].tolist()
            results.append(self._split(new, r.max_tokens, int(enc["attention_mask"][i].sum()), seconds))
        return results

    def _split(self, new_ids, cap, prompt_tokens, seconds):
        """Cut at the first stop token, enforce this request's own cap, then
        split reasoning (before </think>) from the answer (after it)."""
        ids, stopped = [], False
        for t in new_ids:
            if t in self.stop_ids:
                stopped = True
                break
            ids.append(t)
        if len(ids) > cap:            # the batch ran longer than this request allowed
            ids, stopped = ids[:cap], False
        if self.think_end_id in ids:
            k = len(ids) - ids[::-1].index(self.think_end_id)   # just after the last </think>
            reasoning_ids, answer_ids = ids[:k - 1], ids[k:]
        else:                          # never finished thinking: all reasoning, no answer
            reasoning_ids, answer_ids = ids, []
        reasoning = self.tok.decode(reasoning_ids, skip_special_tokens=True).replace("<think>", "").strip()
        content = self.tok.decode(answer_ids, skip_special_tokens=True).strip()
        return {
            "model": self.model_name, "content": content, "reasoning": reasoning,
            "has_reasoning_field": True, "finish_reason": "stop" if stopped else "length",
            "prompt_tokens": prompt_tokens, "completion_tokens": len(ids),
            "reasoning_tokens": len(reasoning_ids), "cost_usd": 0.0,
            "request_id": f"local-{next(_counter)}",
            "attempts": 1, "batch_seconds": round(seconds, 1), "raw": {"local": True},
        }


def _stop_ids(model, tok):
    ids = set()
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    for x in (eos if isinstance(eos, (list, tuple)) else [eos]):
        if x is not None:
            ids.add(int(x))
    for x in (tok.eos_token_id, tok.pad_token_id):
        if x is not None:
            ids.add(int(x))
    return ids


def load_model(name=config.LOCAL_MODEL):
    """Download (first time only) and load the model onto the GPU if there is one."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        device = "cuda"
    else:
        dtype, device = torch.float32, "cpu"
        print("WARNING: no GPU found. This will be very slow. In Colab: Runtime > Change runtime "
              "type > T4 GPU, then run the notebook again.")
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device)
    model.eval()
    print(f"Loaded {name} on {device} ({dtype}).")
    return model, tok
