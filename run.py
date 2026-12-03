# one model, one task, one training size on the fixed test set. writes results/preds/<tag>.parquet and adds a row
# to results/runs.csv (rows, tokens quoted, seconds, score)
#   python run.py data/table.parquet --model v4 --task price --n 1000000 --pick recent
#   models: v4, v3.5 (prior labs api, TABPFN_TOKEN), lgb (lightgbm, here), d1 (same hour yesterday, price only)
#   tasks: price, neg (negative hour)
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd

COLS = ["area_id", "hour", "dow", "month", "year", "p_d1", "p_d2", "p_d7", "mean_d1", "min_d1", "max_d1", "region_d1"]
QS = [0.1, 0.5, 0.9]

a = argparse.ArgumentParser()
a.add_argument("table")
a.add_argument("--model", default="v4")
a.add_argument("--task", default="price")
a.add_argument("--n", type=int, default=100_000)   # 0: every row before the cutoff
a.add_argument("--pick", default="recent")          # recent: the last n rows before the cutoff, random: n spread out
a.add_argument("--cutoff", default="2025-12-01")
a.add_argument("--every", type=int, default=4)      # test every 4th day from the cutoff
a.add_argument("--max-tokens", type=float, default=4.5e6)
a.add_argument("--quote-only", action="store_true")
o = a.parse_args()

X = pd.read_parquet(o.table)
cut = pd.Timestamp(o.cutoff)
tr = X[X.day < cut]
te = X[(X.day >= cut) & ((X.day - cut).dt.days % o.every == 0)]
n = o.n or len(tr)
tr = tr.tail(n) if o.pick == "recent" else tr.sample(min(n, len(tr)), random_state=0)
y = tr.price if o.task == "price" else tr.neg
tag = f"{o.model}_{o.task}_{o.pick}_{len(tr)}"
print(tag, len(tr), "train rows,", len(te), "test rows,", int(tr.neg.sum()), "negative hours seen", flush=True)

tokens = None
if o.model not in ("lgb", "d1"):
    from tabpfn_client import estimate_cost
    from types import SimpleNamespace as T
    tokens = estimate_cost(T(shape=(len(tr), len(COLS))), T(shape=(len(te), len(COLS))), model_version=o.model).estimated_cost
    print("quote", tokens, "tokens", flush=True)
    if o.quote_only:
        raise SystemExit
    if tokens > o.max_tokens:
        raise SystemExit(f"over the limit of {o.max_tokens:.0f} tokens, not run")

t0 = time.time()
if o.model == "d1":
    m = None
elif o.model == "lgb":
    import lightgbm as lgb
    kw = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, verbose=-1)
    m = (lgb.LGBMRegressor(**kw) if o.task == "price" else lgb.LGBMClassifier(**kw)).fit(tr[COLS], y)
else:
    from tabpfn_client import TabPFNRegressor, TabPFNClassifier
    M = TabPFNRegressor if o.task == "price" else TabPFNClassifier
    m = M.create_default_for_version(o.model, categorical_features_indices=[0], ignore_pretraining_limits=True)
    m.fit(tr[COLS], y)
t1 = time.time()
if o.task == "price":
    if o.model == "d1":
        p = pd.DataFrame({"q0.5": te.p_d1.values})
    elif o.model == "lgb":
        p = pd.DataFrame({"q0.5": m.predict(te[COLS])})
    else:
        q = m.predict(te[COLS], output_type="quantiles", quantiles=QS)
        p = pd.DataFrame({f"q{t}": np.asarray(v) for t, v in zip(QS, q)})
else:
    p = pd.DataFrame({"p_neg": m.predict_proba(te[COLS])[:, 1]})
t2 = time.time()

p.index = te.index
out = pd.concat([te[["area", "day", "hour"]], p], axis=1)
Path("results/preds").mkdir(parents=True, exist_ok=True)
out.to_parquet(f"results/preds/{tag}.parquet")
score = dict.fromkeys(["mae", "rmse", "logloss", "brier"], np.nan)   # same columns for both tasks
if o.task == "price":
    score |= {"mae": float((te.price - p["q0.5"]).abs().mean()), "rmse": float(np.sqrt(((te.price - p["q0.5"]) ** 2).mean()))}
else:
    e = np.clip(p.p_neg, 1e-6, 1 - 1e-6)
    score |= {"logloss": float(-(te.neg * np.log(e) + (1 - te.neg) * np.log(1 - e)).mean()),
             "brier": float(((p.p_neg - te.neg) ** 2).mean())}
row = {"tag": tag, "model": o.model, "task": o.task, "pick": o.pick, "train_rows": len(tr), "test_rows": len(te),
       "neg_seen": int(tr.neg.sum()), "tokens_quoted": tokens, "fit_s": round(t1 - t0, 1), "predict_s": round(t2 - t1, 1),
       "where": "prior labs api" if tokens is not None else platform.machine(),
       "made_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M"), **{k: round(v, 4) for k, v in score.items()}}
print(json.dumps(row), flush=True)
f = Path("results/runs.csv")
pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
