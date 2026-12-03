"""All the settings for the pilot in one place. Change them here, not in the code.

Prices are River's preview rates seen on Dec 3, 2026, in US dollars per
MILLION tokens. River labels them previews, so check the River console
before running and update PRICES if they changed. The cost counter uses
these numbers, so wrong prices mean a wrong counter.
"""

BASE_URL = "https://api.river.ai/v1"

# The two models being tested (exact API names from River's models page).
MODELS = [
    "zai-org/GLM-5.3-Flash",
    "deepseek-ai/DeepSeek-V4.1-Flash",
]

# $ per million tokens. Reasoning tokens are billed as output tokens.
PRICES = {
    "zai-org/GLM-5.3-Flash": {"input": 0.12, "output": 0.40},
    "deepseek-ai/DeepSeek-V4.1-Flash": {"input": 0.12, "output": 0.48},
}

# Stop before spending more than this many dollars in one run.
COST_CAP_USD = 1.00

# Study settings (from the study plan, section 5).
TEMPERATURE = 0.7
REASONING_EFFORT = "low"      # lowest level both models accept
MAX_TOKENS = {"A": 1200, "B": 600, "C": 1200, "D": 600}  # includes reasoning

# Pilot size.
N_SELF_THEORY = 5             # Task D repeats per model (main study: 50)
EXTREME_TONES = (-3, 3)       # articles shown side by side in Task C

# Networking.
TIMEOUT_SECONDS = 600         # River allows up to 15 min; 10 min is plenty
MAX_RETRIES = 5
WORKERS = 4                   # calls running at the same time

# H2/H3 look at trials where tone moved the money by at least this much
# (stock dollars, compared with the same company's neutral article).
MOVED_THRESHOLD_DOLLARS = 100   # = 10 percentage points of $1,000

# Free mode (investor/local_model.py): a small open reasoning model on your
# own GPU, e.g. Colab's free T4. No key, no cost. A first look only.
LOCAL_MODEL = "Qwen/Qwen3-1.7B"   # Apache 2.0; thinks between <think> and </think>
LOCAL_BATCH_SIZE = 8              # requests run through the GPU together
LOCAL_N_COMPANIES = 10            # of the 20; about 20 to 40 minutes on a T4
