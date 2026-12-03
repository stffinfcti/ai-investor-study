"""Step 0 of the pilot: check River before spending real money.

1. Lists the models your key can use and confirms both study models are there.
2. Sends one tiny question to each model (costs a fraction of a cent) and
   reports whether a separate reasoning field came back, how long it is, and
   how many reasoning tokens River billed. Comparing those two numbers is how
   we tell raw reasoning from a summary.
"""

from . import config


def check(client, models=None, show=print):
    models = models or config.MODELS
    ok = True
    available = client.list_models()
    show(f"Your key can use {len(available)} models.")
    for m in models:
        found = m in available
        ok &= found
        show(f"  {m}: {'found' if found else 'NOT FOUND - check the exact name in the River console'}")
    if not ok:
        close = [a for a in available if any(w.lower() in a.lower() for w in ("glm", "deepseek"))]
        show(f"Similar names your key can use: {close}")
        return False

    question = [{"role": "user", "content": "A stock costs $40 and rises 5%. What is the new price? "
                                            "Answer with just the number."}]
    for m in models:
        res = client.chat(m, question, max_tokens=400)
        rt = res["reasoning_tokens"]
        chars = len(res["reasoning"])
        show(f"\n{m}")
        show(f"  answer: {res['content'].strip()[:80]!r}")
        show(f"  separate reasoning field returned: {res['has_reasoning_field']} ({chars} characters)")
        show(f"  reasoning tokens billed: {rt}   output tokens: {res['completion_tokens']}   "
             f"input tokens: {res['prompt_tokens']}")
        if rt and chars:
            show(f"  characters per reasoning token: {chars / rt:.1f} "
                 "(about 3 to 5 suggests the full raw reasoning)")
        show(f"  finish reason: {res['finish_reason']}   cost: ${res['cost_usd']:.6f}   "
             f"River request ID: {res['request_id']}")
        if res["reasoning"]:
            show(f"  start of reasoning: {res['reasoning'][:200]!r}")
    show(f"\nSpent on this check: ${client.tracker.spent:.6f}")
    return True
