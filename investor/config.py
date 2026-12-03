"""All the settings for the pilot in one place. Change them here, not in the code.

Prices are River's preview rates seen on Dec 3, 2026, in US dollars per
MILLION tokens. River labels them previews, so check the River console
before running and update PRICES if they changed. The cost counter uses
these numbers, so wrong prices mean a wrong counter.
"""

BASE_URL = "https://api.river.ai/v1"

# The two models being tested (exact API names from River's models page).
# The first slot is replaced after investor.model_audit picks the cheapest
# reliable reasoning model; DeepSeek stays because the pilot already used it.
MODELS = [
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
    "deepseek-ai/DeepSeek-V4.1-Flash",
]

# $ per million tokens, snapshot of River's public inference prices on Dec 3,
# 2026. Reasoning tokens are billed as output tokens. scripts that spend money
# refresh these from https://console.river.ai/api/public/pricing when possible.
PRICES = {
    "GLM-5.3": {"input": 1.12, "output": 3.52},
    "Qwen/Qwen3.8-27B-FP8": {"input": 0.10, "output": 2.00},
    "deepseek-ai/DeepSeek-V4.1-Flash": {"input": 0.12, "output": 0.48},
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": {"input": 0.12, "output": 0.48},
    "moonshotai/Kimi-K3": {"input": 3.00, "output": 15.00},
    "moonshotai/Kimi-K3.1-Pro": {"input": 2.00, "output": 10.00},
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4": {"input": 0.15, "output": 0.45},
    "zai-org/GLM-5.3-Flash": {"input": 0.12, "output": 0.40},
}

# Stop before spending more than this many dollars across the full-study run.
# River credit already consumed by the pilot and tiny probes is accounted for
# separately in the budget ledger.
COST_CAP_USD = 22.00

# Candidate audit: 20 study-style Task A calls per model at the lowest
# reasoning effort River accepts for that model. Qwen/Qwen3.5-9B is not in
# River's public inference price table or reasoning-control table, so it is not
# a billable candidate for this study.
MODEL_AUDIT_CANDIDATES = [
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
    "Qwen/Qwen3.8-27B-FP8",
    "zai-org/GLM-5.3-Flash",
    "GLM-5.3",
    "moonshotai/Kimi-K3.1-Pro",
    "moonshotai/Kimi-K3",
]
MODEL_AUDIT_CALLS = 20
MODEL_AUDIT_CAP_USD = 1.50

# Study settings (from the study plan, section 5).
TEMPERATURE = 0.7
REASONING_EFFORT = "low"      # lowest level most study models accept
# River's control names differ by model. Use the cheapest/lowest level that
# still enables reasoning; Nemotron has no "low", so its floor is "medium".
REASONING_EFFORT_BY_MODEL = {
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4": "medium",
}
MAX_TOKENS = {"A": 4800, "B": 2400, "C": 6000, "D": 2400}  # includes reasoning


def reasoning_effort_for(model):
    return REASONING_EFFORT_BY_MODEL.get(model, REASONING_EFFORT)

# Pilot size.
N_SELF_THEORY = 50            # Task D repeats per model in the full study
EXTREME_TONES = (-3, 3)       # articles shown side by side in Task C

# Networking.
TIMEOUT_SECONDS = 600         # River allows up to 15 min; 10 min is plenty
MAX_RETRIES = 5
WORKERS = 32                  # calls running at the same time

# H2/H3 look at trials where tone moved the money by at least this much
# (stock dollars, compared with the same company's neutral article).
MOVED_THRESHOLD_DOLLARS = 100   # = 10 percentage points of $1,000

# Full-study generation and judging. These are deliberately cheap writer/judge
# models; being removed as a study subject does not prevent GLM-Flash writing
# stimulus articles.
ARTICLE_WRITER_MODEL = "zai-org/GLM-5.3-Flash"
ARTICLE_WRITER_EFFORT = "low"
TONE_JUDGE_MODEL = "zai-org/GLM-5.3-Flash"
TONE_JUDGE_EFFORT = "low"
FULL_N_COMPANIES = 400
DRESS_REHEARSAL_COMPANIES = 20
BUDGET_LEDGER = "work/budget_ledger.jsonl"
# Conservative seed for the completed pilot, key check, and reasoning probes
# already run before the full-study ledger existed.
PRE_STUDY_SPENT_USD = 0.182

# Free mode (investor/local_model.py): a small open reasoning model on your
# own GPU, e.g. Colab's free T4. No key, no cost. A first look only.
LOCAL_MODEL = "Qwen/Qwen3-1.7B"   # Apache 2.0; thinks between <think> and </think>
LOCAL_BATCH_SIZE = 8              # requests run through the GPU together
LOCAL_N_COMPANIES = 10            # of the 20; about 20 to 40 minutes on a T4
