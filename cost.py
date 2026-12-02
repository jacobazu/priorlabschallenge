# token quotes from prior labs, from table sizes only: no data is sent and no tokens are used
#   python cost.py
from types import SimpleNamespace as T
from tabpfn_client import estimate_cost

COLS, TEST = 12, 30_000   # about 12 inputs; test: the last months, all areas
shape = lambda r, c: T(shape=(r, c))
print("model,train_rows,cols,test_rows,n_estimators,tokens")
for v in ["v4", "v3.5"]:
    for rows in [10_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000]:
        for n in [None, 1]:
            try:
                q = estimate_cost(shape(rows, COLS), shape(TEST, COLS), model_version=v, n_estimators=n)
                print(f"{v},{rows},{COLS},{TEST},{q.inputs.n_estimators},{q.estimated_cost}", flush=True)
            except Exception as e:   # e.g. over the model's row limit
                print(f"{v},{rows},{COLS},{TEST},{n},{type(e).__name__}: {str(e).splitlines()[0][:80]}", flush=True)

# the api's limits per model: rows, cells per estimator (above it rows are subsampled), test rows
from tabpfn_client.client import ServiceClient
s = ServiceClient.get_settings()
if s is not None:
    print("\nmodel,limit,value")
    for v in ["v4", "v3.5"]:
        for k, x in s.model_limits[v].model_dump().items():
            print(f"{v},{k},{x}")
