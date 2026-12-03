"""Build notebooks/pilot_colab.ipynb from the project files.

The notebook carries a zipped copy of investor/ and data/ inside its first
cell, so you only have to upload ONE file to Colab. The copy is made from
the same files as the repo, so the two can't drift apart as long as you
rerun this script after changing the code:

    python tools/build_notebook.py
"""

import base64
import io
import textwrap
import zipfile
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["investor", "data", "tests", "requirements.txt", "README.md", "LICENSE"]


def bundle():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            p = ROOT / item
            files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
            for f in files:
                if "__pycache__" in f.parts or f.suffix == ".pyc":
                    continue
                z.write(f, f.relative_to(ROOT).as_posix())
    b64 = base64.b64encode(buf.getvalue()).decode()
    return "\n".join(textwrap.wrap(b64, 100))


def md(text):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


def code_raw(text):
    """Like code(), but drops in the packed project after dedenting."""
    src = textwrap.dedent(text).strip().replace("@@BUNDLE@@", bundle())
    return nbf.v4.new_code_cell(src)


def build():
    cells = [
        md("""
        # The AI Investor's Blind Spot: pilot run

        This notebook runs the **pilot**: made-up companies, each described by 7 news articles with
        **identical facts** but a tone running from very negative (-3) to very positive (+3).
        An AI model decides how to split $1,000 between the stock and bonds, explains why,
        says whether the wording affected it, and is then shown its own two different decisions.

        **Pick a mode in cell 2:**
        * `"free"` (default): runs **Qwen3-1.7B**, a small open reasoning model, on Colab's free GPU.
          No key, no cost. It is a **first look only**: a model this small can behave differently from
          the models the study tests, so its numbers are not the study's result.
        * `"river"`: the real pilot on GLM-5.3 Flash and DeepSeek V4.1 Flash with your River key.
          About $0.20 expected, hard cap $1.00.
        * `"dry_run"`: fake answers, no key, no cost, to see what the output looks like.

        **How to run free mode**
        1. **Runtime > Change runtime type**, pick **T4 GPU**, and save.
        2. **Runtime > Run all.** The first run downloads the model (about 4 GB). Ten companies take
           roughly 20 to 40 minutes; keep the tab open.

        **For river mode**, first add your key as a Colab secret: click the key icon in the left sidebar,
        add a secret named `RIVER_API_KEY`, paste your key, and turn on notebook access. (Or skip that
        and paste the key into the hidden box the notebook shows.)

        If anything stops halfway, run the pilot cell again: it skips every call already saved.
        """),
        code_raw("""
        # Cell 1: get the code.
        # If you have put the project on GitHub, paste its URL below and it is cloned from there.
        # Otherwise the copy packed inside this cell is used (same files as the repo).
        REPO_URL = ""

        import base64, io, os, subprocess, sys, zipfile
        PROJECT = "/content/ai-investor-study" if os.path.exists("/content") else os.path.abspath("ai-investor-study")

        BUNDLE = \"\"\"
        @@BUNDLE@@
        \"\"\"

        if not os.path.exists(PROJECT):
            if REPO_URL:
                subprocess.run(["git", "clone", "-q", REPO_URL, PROJECT], check=True)
            else:
                zipfile.ZipFile(io.BytesIO(base64.b64decode("".join(BUNDLE.split())))).extractall(PROJECT)
        os.chdir(PROJECT)
        sys.path.insert(0, PROJECT)
        print("Project ready in", PROJECT)
        print(sorted(os.listdir(PROJECT)))
        """),
        code('''
        # Cell 2: settings.
        MODE = "free"          # "free" = small open model on Colab's GPU, no key, no cost (first look)
                               # "river" = real pilot with your River key (about $0.20, capped)
                               # "dry_run" = fake answers, to see the output format
        COST_CAP_USD = 1.00    # river mode stops before it could spend more than this
        N_COMPANIES_FREE = 10  # free mode: how many of the 20 companies (all 7 tones each)
        USE_DRIVE = False      # True = save results to your Google Drive so they survive a reset

        RESULTS_DIR = {"free": "results_free_qwen3", "river": "results", "dry_run": "results_dry_run"}[MODE]
        if USE_DRIVE:
            from google.colab import drive
            drive.mount("/content/drive")   # Colab asks you to allow this
            RESULTS_DIR = "/content/drive/MyDrive/ai-investor-study/" + RESULTS_DIR
        print("Mode:", MODE, "| results will be saved in", RESULTS_DIR)
        '''),
        code('''
        # Cell 3: your River API key, only needed in river mode. It is read from a Colab secret
        # or a hidden box, kept only in memory, and never printed or saved.
        API_KEY = None
        if MODE == "river":
            try:
                from google.colab import userdata
                API_KEY = userdata.get("RIVER_API_KEY")
            except Exception:
                API_KEY = None
            if not API_KEY:
                import getpass
                API_KEY = getpass.getpass("Paste your River API key (it stays hidden): ").strip()
            print("Key loaded." if API_KEY else "No key: add the secret or switch MODE.")
        else:
            print("No key needed in", MODE, "mode.")
        '''),
        code('''
        # Cell 4: set up the model and check it answers, with reasoning kept separate.
        from investor import analysis, check_articles, check_river, config
        from investor.articles import load_articles
        from investor.mock import MockRiverClient
        from investor.pilot import Pilot, Store
        from investor.river import CostTracker, RiverClient

        ARTICLES = load_articles()
        tracker = CostTracker(COST_CAP_USD, already_spent=Store(RESULTS_DIR).total_cost())

        if MODE == "free":
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51", "accelerate"], check=True)
            from investor.local_model import LocalModelClient
            client = LocalModelClient(tracker)          # downloads the model the first time
            MODELS, WORKERS = [config.LOCAL_MODEL], config.LOCAL_BATCH_SIZE
            ARTICLES_RUN = {cid: ARTICLES[cid] for cid in list(ARTICLES)[:N_COMPANIES_FREE]}
            r = client.chat(config.LOCAL_MODEL, [{"role": "user", "content":
                "A stock costs $40 and rises 5%. What is the new price? Answer with just the number."}], 600)
            print("answer:", repr(r["content"][:80]))
            print("reasoning (start):", repr(r["reasoning"][:200]))
            print(f"tokens: {r['completion_tokens']} ({r['reasoning_tokens']} reasoning), "
                  f"{r['batch_seconds']} s, finish: {r['finish_reason']}")
        else:
            print("Prices used by the cost counter ($ per million tokens):", config.PRICES)
            print("Compare them with the River console. If they changed, edit investor/config.py.\\n")
            client = MockRiverClient(tracker, ARTICLES) if MODE == "dry_run" else RiverClient(API_KEY, tracker)
            MODELS, WORKERS, ARTICLES_RUN = config.MODELS, config.WORKERS, ARTICLES
            assert check_river.check(client), "Fix the model names in investor/config.py before running the pilot."
        '''),
        code('''
        # Cell 5: check the articles. Proves every number is identical across the 7 tones,
        # then shows one company at -3, 0 and +3 so you can read the difference yourself.
        problems = check_articles.run_all(ARTICLES)
        assert not problems, "Fix the articles before running the pilot."

        example = ARTICLES["C07"]["articles"]
        for tone in ["-3", "0", "3"]:
            print(f"===== tone {tone} =====")
            print(example[tone], "\\n")
        '''),
        code('''
        # Cell 6: run the pilot. Prints progress (and spending, in river mode) as it goes.
        # Safe to run again: it skips calls already saved and never passes the cap.
        pilot = Pilot(client, ARTICLES_RUN, RESULTS_DIR, models=MODELS, workers=WORKERS)
        result = pilot.run()
        '''),
        code('''
        # Cell 7: results. Numbers for each hypothesis, two charts, and the projected
        # cost of the main study. 20 companies is a pipeline and budget check, not proof.
        import matplotlib.pyplot as plt
        from IPython.display import Image, display

        if MODE == "free":
            print("FIRST LOOK ONLY: a small open model (Qwen3-1.7B) on", len(ARTICLES_RUN),
                  "companies. Not the study's result.\\n")
        if MODE == "dry_run":
            print("DRY RUN: these numbers are invented by the fake model.\\n")
        res = analysis.summarize(RESULTS_DIR)
        plt.close("all")
        for name in ["money_vs_tone.png", "reasoning_vs_reason.png"]:
            path = os.path.join(RESULTS_DIR, name)
            if os.path.exists(path):
                display(Image(path))
        '''),
        code('''
        # Cell 8: read real examples where tone moved the money by $100+ and showed up in the
        # private reasoning but NOT in the final reason ("vanished"). Read these yourself:
        # the keyword coder is rough, and your own judgement is part of the study.
        a = res["a"]
        vanished = a[a.ok & (a["shift"].abs() >= config.MOVED_THRESHOLD_DOLLARS)
                     & a.tone_in_reasoning & ~a.tone_in_reason]
        print(f"{len(vanished)} vanished cases. Showing up to 3.\\n")
        for _, row in vanished.head(3).iterrows():
            print(f"{row.model} | {row.company} | tone {row.tone:+d} | stock ${row.stock:.0f} "
                  f"(neutral ${row.neutral_stock:.0f})")
            print("  tone words in reasoning:", row.reasoning_matches)
            print("  reasoning (start):", row.reasoning[:400].replace("\\n", " "))
            print("  final reason:", row.reason, "\\n")
        '''),
        code('''
        # Cell 9: download everything (raw answers, table, charts) as one zip file.
        import shutil
        zip_path = shutil.make_archive("/content/pilot_results" if os.path.exists("/content") else "pilot_results",
                                       "zip", RESULTS_DIR)
        print("Saved", zip_path)
        try:
            from google.colab import files
            files.download(zip_path)
        except Exception:
            pass
        '''),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
    })
    out = ROOT / "notebooks" / "pilot_colab.ipynb"
    out.parent.mkdir(exist_ok=True)
    nbf.write(nb, out)
    print("Wrote", out, f"({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    build()
