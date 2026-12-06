"""A small, readable client for River's OpenAI-compatible API.

What it adds on top of a plain HTTP request:
* Retries: waits and tries again on busy or temporary errors
  (429, 500, 502, 503, 504, timeouts), as River's docs advise.
* A cost counter with a hard cap: before each call it "reserves" the most
  that call could possibly cost (prompt + the full output cap). If that would
  push spending past the cap, the call is never sent. After the call, the
  reservation is swapped for the real cost from River's token counts.
* It keeps River's request ID (x-river-request-id header) for every call.

The API key is passed in by the caller. It is never printed or saved.
"""

import random
import threading
import time

import requests

from . import config


class CostCapReached(Exception):
    """Raised instead of sending a call that could go over the cost cap."""




class RiverCallError(RuntimeError):
    def __init__(self, message, unknown_charges=0.0):
        super().__init__(message)
        self.unknown_charges = unknown_charges


class CostTracker:
    """Thread-safe running total of money spent, with a hard cap."""

    def __init__(self, cap_usd, already_spent=0.0):
        self.cap = cap_usd
        self.spent = already_spent      # confirmed spending
        self.reserved = 0.0             # worst case of calls in flight
        self._lock = threading.Lock()

    def reserve(self, worst_case):
        with self._lock:
            if self.spent + self.reserved + worst_case > self.cap:
                raise CostCapReached(
                    f"Stopping: next call could cost up to ${worst_case:.4f}, and "
                    f"${self.spent:.4f} is spent so far (cap ${self.cap:.2f}).")
            self.reserved += worst_case

    def settle(self, worst_case, actual):
        with self._lock:
            self.reserved -= worst_case
            self.spent += actual

    def remaining(self):
        with self._lock:
            return self.cap - self.spent - self.reserved


def estimate_tokens(text):
    """Rough, deliberately HIGH token estimate: 1 token per 3 characters."""
    return len(text) // 3 + 20


def call_cost(model, prompt_tokens, completion_tokens, prices=None):
    p = (prices or config.PRICES)[model]
    return prompt_tokens * p["input"] / 1e6 + completion_tokens * p["output"] / 1e6


RETRY_STATUS = {429, 500, 502, 503, 504}


class RiverClient:
    def __init__(self, api_key, tracker, base_url=config.BASE_URL, prices=None,
                 session=None, timeout=config.TIMEOUT_SECONDS,
                 max_retries=config.MAX_RETRIES, sleep=time.sleep):
        if not api_key:
            raise ValueError("No River API key given.")
        self._headers = {"Authorization": f"Bearer {api_key}",
                         "Content-Type": "application/json"}
        self.base_url = base_url.rstrip("/")
        self.tracker = tracker
        self.prices = prices or config.PRICES
        self.session = session or requests.Session()
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = sleep  # swapped out in tests so they run instantly

    # -- simple GET ----------------------------------------------------------
    def list_models(self):
        r = self.session.get(f"{self.base_url}/models", headers=self._headers, timeout=60)
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", [])]

    # -- chat call with retries and cost cap ---------------------------------
    def chat(self, model, messages, max_tokens, reasoning_effort=None,
             temperature=config.TEMPERATURE, response_format=None):
        """Send one chat request. Returns a dict (see the end of this method).

        Raises CostCapReached before sending if the call could pass the cap.
        """
        effort = config.reasoning_effort_for(model) if reasoning_effort is None else reasoning_effort
        prompt_chars = "".join(m["content"] for m in messages)
        worst = call_cost(model, estimate_tokens(prompt_chars), max_tokens, self.prices)
        self.tracker.reserve(worst)

        body = {"model": model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature}
        if effort:
            body["reasoning_effort"] = effort
        if response_format:
            body["response_format"] = response_format

        attempt, last_error, unknown_charges, settled = 0, None, 0.0, False
        try:
            while attempt <= self.max_retries:
                attempt += 1
                try:
                    r = self.session.post(f"{self.base_url}/chat/completions",
                                          headers=self._headers, json=body, timeout=self.timeout)
                except (requests.Timeout, requests.ConnectionError) as e:
                    # The request may have run (and been billed) even though
                    # we got no answer. Close this reservation as a worst-case
                    # charge, then reserve separately before any retry so the
                    # hard cap covers every billable attempt.
                    last_error = f"{type(e).__name__}: {e}"
                    self.tracker.settle(worst, worst)
                    settled = True
                    unknown_charges += worst
                    if attempt <= self.max_retries:
                        self.tracker.reserve(worst)
                        settled = False
                    self._backoff(attempt, None)
                    continue
                if r.status_code in RETRY_STATUS:
                    last_error = f"HTTP {r.status_code}: {r.text[:200]}"
                    self._backoff(attempt, r.headers.get("Retry-After"))
                    continue
                if r.status_code != 200:
                    # 400, 401, 402 (no balance), 404 ... retrying will not help.
                    raise RiverCallError(f"River refused the call (HTTP {r.status_code}): {r.text[:500]}", unknown_charges)
                data = r.json()
                usage = data.get("usage") or {}
                pt = usage.get("prompt_tokens", 0)
                ct = usage.get("completion_tokens", 0)
                rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                cost = call_cost(model, pt, ct, self.prices)
                choice = data["choices"][0]
                msg = choice.get("message") or {}
                result = {
                    "model": model,
                    "content": msg.get("content") or "",
                    "reasoning": msg.get("reasoning_content") or "",
                    "has_reasoning_field": "reasoning_content" in msg,
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "reasoning_tokens": rt,
                    "cost_usd": cost + unknown_charges,
                    "request_id": r.headers.get("x-river-request-id"),
                    "attempts": attempt,
                    "raw": data,
                }
                self.tracker.settle(worst, cost)
                settled = True
                return result
            raise RiverCallError(f"Gave up after {self.max_retries + 1} attempts. Last error: {last_error}", unknown_charges)
        except BaseException:
            # Failed for good: release the reservation, keep any unknown charges.
            if not settled:
                self.tracker.settle(worst, 0.0)
            raise

    def _backoff(self, attempt, retry_after):
        """Wait before retrying: River's Retry-After if given, else 2, 4, 8... s plus jitter."""
        if retry_after:
            try:
                wait = float(retry_after)
            except ValueError:
                wait = 5.0
        else:
            wait = min(60.0, 2.0 ** attempt)
        self._sleep(wait + random.uniform(0, 1))
