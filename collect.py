# every finished `run` from github into results/ (runs.csv, preds/), then the plot. needs the gh cli
#   python collect.py
import glob
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import pandas as pd

gh = lambda *a: subprocess.run(["gh", *a], check=True, capture_output=True, text=True).stdout
runs = json.loads(gh("run", "list", "--workflow", "run.yml", "--status", "success", "-L", "200", "--json", "databaseId"))
tmp = Path(tempfile.mkdtemp())
for r in runs:
    subprocess.run(["gh", "run", "download", str(r["databaseId"]), "-D", str(tmp / str(r["databaseId"]))], capture_output=True)

files = glob.glob(str(tmp / "**" / "runs.csv"), recursive=True)
d = pd.concat(map(pd.read_csv, files)).sort_values("made_utc").drop_duplicates("tag", keep="last")   # a rerun replaces
Path("results/preds").mkdir(parents=True, exist_ok=True)
for f in glob.glob(str(tmp / "**" / "preds" / "*.parquet"), recursive=True):
    shutil.copy(f, "results/preds/")
d.to_csv("results/runs.csv", index=False)
shutil.rmtree(tmp)
print(len(d), "runs")
subprocess.run([sys.executable, "plot.py", "results/runs.csv", "results/size.png"], check=True)
