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
d = d[d.test_rows == d.test_rows.max()]   # only runs on the current table (early tests used a table with gaps)
Path("results/preds").mkdir(parents=True, exist_ok=True)
for f in glob.glob(str(tmp / "**" / "preds" / "*.parquet"), recursive=True):
    if Path(f).stem in set(d.tag):   # 32-bit floats: half the size, still to the cent
        p = pd.read_parquet(f)
        p.astype({c: "float32" for c in p.select_dtypes("float").columns}).to_parquet(f"results/preds/{Path(f).name}")
d.to_csv("results/runs.csv", index=False)
shutil.rmtree(tmp)
print(len(d), "runs")
subprocess.run([sys.executable, "plot.py", "results/runs.csv", "results/size.png"], check=True)

# the readme's tables, between the results markers
NAME = {"v4": "TabPFN-4", "v3.5": "TabPFN-3.5", "lgb": "LightGBM"}
full = d.train_rows.max()
def size(n, pick):
    s = "all " + f"{n / 1e6:.2f}M" if n == full else f"{n / 1e6:g}M" if n >= 1e6 else f"{n / 1e3:g}k"
    return s + (", rows from all years" if pick == "random" else "")
def table(task, score, f):
    t = d[(d.task == task) & d.model.isin(list(NAME))]
    w = t.pivot_table(index=["pick", "train_rows"], columns="model", values=score).reindex(columns=list(NAME))
    w = w.sort_index(key=lambda k: k.map({"recent": 0, "random": 1}) if k.name == "pick" else k)
    out = ["| training rows | " + " | ".join(NAME.values()) + " |", "|---|" + "---:|" * len(NAME)]
    for (pick, n), r in w.iterrows():
        out.append(f"| {size(n, pick)} | " + " | ".join("" if pd.isna(x) else format(x, f) for x in r) + " |")
    return "\n".join(out)
b = d[d.model == "d1"].mae
md = "\n\n".join([f"Test: {d.test_rows.max():,} hours, every 4th day from 1 Dec 2025, all zones.",
                  f"Price, mean absolute error (EUR/MWh). Same hour yesterday: {b.iloc[-1]:.1f}",
                  table("price", "mae", ".1f"), "Negative hours, log loss", table("neg", "logloss", ".3f")])
r = Path("README.md").read_text(encoding="utf-8")
a, z = r.index("<!-- results -->") + len("<!-- results -->"), r.index("<!-- /results -->")
Path("README.md").write_text(r[:a] + "\n" + md + "\n" + r[z:], encoding="utf-8")
