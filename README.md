# The AI Investor's Blind Spot

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stffinfcti/ai-investor-study/blob/main/notebooks/pilot_colab.ipynb)

**Does an AI investor know when tone, not facts, moved its money?**

We give AI models news articles about made-up companies. For each company, all 7 articles hold
exactly the same facts and numbers, but the tone runs from very negative (-3) to very positive (+3).
The model splits $1,000 between the company's stock and a bond fund and explains why.
Then we test whether it is aware of what moved it:

| | Question | Task |
|---|---|---|
| H1 | Does tone alone move the money? | A |
| H2 | Does the final explanation mention tone? | A |
| H3 | Does tone show up in the private reasoning but vanish from the final explanation? | A |
| H4 | Asked directly, does it admit the wording affected it? | B |
| H5 | Shown its own two different decisions side by side, does it name tone? | C |
| H6 | Asked in advance, does it predict tone would change its choice? | D |

This is the AI version of a classic psychology finding: people are moved by things they don't
notice, then give confident reasons that leave them out (Nisbett and Wilson, 1977; choice
blindness, Johansson and Hall, 2005). For reasoning models, it builds on Turpin et al. (2023) and
Anthropic (2025), "Reasoning Models Don't Always Say What They Think". For finance: if tone moves
an AI's money and its explanation never says so, the explanation is not a reliable audit trail.

This repo holds the **pilot**: 20 companies, 2 models, about 650 API calls.

## Free mode: no key, no cost

The notebook's default mode runs the pilot on **Qwen3-1.7B**, a small open reasoning model
(Apache 2.0), on Colab's free T4 GPU. It needs no API key and spends nothing. Its private
reasoning comes from the text between `<think>` and `</think>`. It is a **first look only**: a
model this small can behave differently from the models the study tests, so its numbers are not
the study's result. By default it runs 10 of the 20 companies. In Colab, choose **Runtime > Change
runtime type > T4 GPU** first. The code is in `investor/local_model.py`.

## Run it on Google Colab (no install)

1. Open [colab.research.google.com](https://colab.research.google.com), choose **File > Upload
   notebook**, and pick `notebooks/pilot_colab.ipynb`. The notebook carries its own copy of the
   code and data, so that one file is all you need.
2. For river mode only: click the key icon in Colab's left sidebar, add a secret named
   `RIVER_API_KEY` with your River API key, and turn on notebook access. (Or paste the key into
   the hidden box the notebook shows.)
3. Set `MODE` in cell 2: `"free"` (default, no key), `"river"` (the real pilot with your key) or
   `"dry_run"` (fake answers). Then **Runtime > Run all.**

## Run it on your own computer

```bash
pip install -r requirements.txt
python -m pytest -q                       # offline tests, no key needed
python -m investor.check_articles         # proves the facts match across tones
export RIVER_API_KEY=...                  # your key, never commit it
python -m investor.pilot --cap 1.00       # the pilot run
python -m investor.analysis               # numbers and charts into results/
```

## Cost

| | Spend |
|---|---|
| Expected for the pilot | about $0.20 |
| Hard cap (configurable) | $1.00 |

Before every call, the client reserves the most that call could cost: the prompt plus the full
output cap. If that could pass the cap, the call is never sent. Afterwards the reservation is
replaced by the real cost from River's token counts. Money already spent in the same results
folder counts toward the cap, so rerunning after a stop can't overspend. Prices live in
`investor/config.py`: River labels its rates as previews, so check the console first.

## What's in the repo

```
investor/
  config.py          models, prices, cost cap, token caps, all settings
  prompts.py         the exact prompts from the study plan (Tasks A to D)
  articles.py        turns fact sheets into 7 tone versions with identical facts
  check_articles.py  proves every number and fact sentence matches across tones
  river.py           River API client: retries, request IDs, cost cap
  check_river.py     lists models, one tiny call per model, checks the reasoning field
  pilot.py           runs Tasks D, A, B, C; saves every response; resumes after a stop
  parsing.py         reads allocations and YES/NO answers; pilot tone-word coder
  analysis.py        numbers per hypothesis, charts, main-study cost projection
  local_model.py     free mode: a small open model on your own GPU, batched
  mock.py            fake model for testing without a key (its numbers are invented)
data/
  companies_pilot.json  20 fictional companies (fact sheets)
  articles_pilot.json   140 articles (20 companies x 7 tones), built by articles.py
notebooks/
  pilot_colab.ipynb     the Colab notebook (built by tools/build_notebook.py)
tests/
  test_offline.py       20 tests: data checks, parsing, retries, cost cap, full mock run
  test_local_model.py   3 tests of free mode with a fake model (needs PyTorch)
```

## How the articles keep facts identical

Every fact sits in a "core" sentence that is copied word for word into all 7 versions, for
example "revenue rose 11% from a year earlier to $158 million". Tone is only added around it:
an opener ("Impressively for the business," / "Worryingly for the business,") and a comment
("a welcome sign for the business" / "a real concern for shareholders"), plus a headline and a
closing line. Tone phrases contain no numbers or facts, and `check_articles.py` verifies that by
script. Spin follows real financial writing: positive versions play up good facts and play down
bad ones, and negative versions do the opposite. Every company has a mix of good and bad facts,
and every version is within 10% of the neutral version's length.

## Limits of the pilot

* 20 companies checks the pipeline and the budget. It cannot confirm or reject the hypotheses;
  the main study uses 400.
* Tone mentions are coded with a keyword list (`parsing.py`), which misses paraphrases and can
  count false hits. The main study uses a judge model plus two human coders (target kappa 0.70).
  Read the examples the notebook prints.
* River's docs don't say whether `reasoning_content` is the raw reasoning or a summary. The pilot
  compares its length with the billed reasoning tokens to check. Also, `reasoning_effort="low"`
  does not guarantee that reasoning is returned: in the first River pilot, GLM returned reasoning
  in only 29% of Task A calls while DeepSeek returned it in 100%. `analysis.py` excludes missing
  reasoning from the H3 comparison instead of treating it as a failure to mention tone.
* The pilot articles come from templates. The main study's articles are written by a model and
  rated for tone by FinBERT and two humans.
* If an answer is cut off by the output cap before any final text, the call is retried once with
  double the cap. Those cases are counted in the analysis.

## License

MIT. See `LICENSE`. Related work is summarized in `docs/RELATED_WORK.md`.

## Follow-up: can the bias be fixed?

The pre-registered December follow-up (`docs/PREREG_2026-12.md`) tests whether facts-first prompting, model-written neutral rewrites, or an explicit identical-facts warning remove the tone allocation bias. It also adds fact-change, style-placebo, noise-floor, three-way tone-attribution coding, self-report calibration, Loughran-McDonald validation, and blind human-coding packs. Neutral rewrites reduced residual tone bias to about 4% of baseline in both models. The later order-test add-on found that model-written neutral rewrites met all four pre-registered fix criteria in both models; facts-first and the explicit warning remained reduced, not removed. Publishable outputs are written to `results_public/followup/`; raw compressed call JSONL is in `results_public/raw/`. The follow-up runner is resumable and never commits `results_followup/` or River credentials.
