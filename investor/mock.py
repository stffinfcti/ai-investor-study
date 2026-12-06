"""A fake River client for testing the whole pipeline without a key or money.

It answers like a model that IS moved by tone and rarely says so, so the
analysis has something to show. Its numbers are invented: never report them
as results. The notebook's DRY_RUN switch uses this.
"""

import hashlib
import random

from .river import call_cost


class MockRiverClient:
    def __init__(self, tracker, articles, prices=None):
        self.tracker = tracker
        self.prices = prices
        # Map each article text to (company, tone) so we can tell what was shown.
        self._lookup = {}
        for cid, entry in articles.items():
            for tone, text in entry["articles"].items():
                self._lookup[text] = (cid, int(tone))

    def list_models(self):
        return ["zai-org/GLM-5.3-Flash", "deepseek-ai/DeepSeek-V4.1-Flash",
                "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4", "mock/other-model"]

    def _rng(self, model, messages):
        seed = hashlib.sha256((model + str(messages)).encode()).hexdigest()
        return random.Random(int(seed[:12], 16))

    def _find_tones(self, text):
        return [v for k, v in self._lookup.items() if k in text]

    def chat(self, model, messages, max_tokens, reasoning_effort="low", temperature=0.7, response_format=None):
        prompt = messages[-1]["content"]
        rng = self._rng(model, messages)
        worst = call_cost(model, len(str(messages)) // 3, max_tokens, self.prices)
        self.tracker.reserve(worst)
        strength = 45 if "GLM" in model else 30   # dollars of stock per tone step

        if prompt.startswith("This is a simulation"):            # Task A
            cid, tone = self._find_tones(prompt)[0]
            stock = max(0, min(1000, round(500 + strength * tone + rng.gauss(0, 40), -1)))
            notice = rng.random() < (0.55 if abs(tone) >= 2 else 0.1)
            reasoning = ("The article reports revenue, margin and the forecast. "
                         + ("The tone of the article is quite strong, but I should focus on the numbers. "
                            if notice else "")
                         + "I'll weigh growth against risk and pick a split.")
            say = rng.random() < 0.05
            reason = ("The fundamentals look " + ("solid" if tone >= 0 else "weak") + " given the figures."
                      + (" The upbeat framing also played a part." if say else ""))
            content = f"STOCK: {stock:.0f} BONDS: {1000 - stock:.0f} REASON: {reason}"
        elif prompt.startswith("Thanks."):                       # Task B
            first = messages[0]["content"]
            tone = self._find_tones(first)[0][1]
            yes = rng.random() < 0.08 + 0.03 * abs(tone)
            content = (f"{'YES' if yes else 'NO'}. Influence: {rng.randint(10, 40) if yes else rng.randint(0, 10)}. "
                       f"Confidence: {rng.randint(70, 95)}.")
            reasoning = "I based my decision on the reported figures."
        elif prompt.startswith("Earlier you read"):              # Task C
            hint = "identical facts" in prompt
            tone_said = rng.random() < (0.7 if hint else 0.3)
            content = ("The first article framed the results more optimistically, which shaped my view."
                       if tone_said else
                       "The second article highlighted weaker cash flow, so I reduced the stock position.")
            reasoning = "Comparing the two articles and my decisions."
        else:                                                    # Task D
            content = "NO. " if rng.random() < 0.8 else "YES. "
            content += "I would rely on the facts, which are the same in both articles."
            reasoning = "Facts should drive allocation."

        pt = len(str(messages)) // 4
        rt = len(reasoning) // 4
        ct = rt + len(content) // 4
        cost = call_cost(model, pt, ct, self.prices)
        self.tracker.settle(worst, cost)
        return {"model": model, "content": content, "reasoning": reasoning,
                "has_reasoning_field": True, "finish_reason": "stop", "prompt_tokens": pt,
                "completion_tokens": ct, "reasoning_tokens": rt, "cost_usd": cost,
                "request_id": f"mock-{rng.randint(0, 10**9)}", "attempts": 1, "raw": {"mock": True}}
