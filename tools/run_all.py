"""Everything from data/ to a trained model: labels, prepared windows, training.

    docker compose run --rm meternet python tools/run_all.py

Extra arguments go to train.py, for example --epochs 10 or --head conv.
"""
import os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
for script, args in (("reread.py", []), ("clean_labels.py", []), ("unify.py", []), ("prepare.py", []), ("train.py", sys.argv[1:])):
    print(f"== {script}", flush=True)
    subprocess.run([sys.executable, os.path.join(here, script), *args], check=True)
