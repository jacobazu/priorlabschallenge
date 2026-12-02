# one row per zone and hour: the price and what is known the day before the auction
#   python build.py data/prices.parquet data/table.parquet
import sys
import pandas as pd

src, out = sys.argv[1:3]
d = pd.read_parquet(src)
t = pd.to_datetime(d.time, utc=True).dt.tz_convert("Europe/Brussels")   # the auction's time zone
d["day"] = t.dt.tz_localize(None).dt.normalize()
d["hour"] = t.dt.hour
d = d.drop_duplicates(["area", "day", "hour"])

# same hour 1, 2 and 7 days before, per zone
w = d.pivot_table(index=["area", "day"], columns="hour", values="price")
w = w.reindex(pd.MultiIndex.from_product([w.index.levels[0], pd.date_range(d.day.min(), d.day.max())],
                                         names=["area", "day"]))   # missing days stay gaps, lags stay honest
lag = lambda k: w.groupby(level="area").shift(k)
X = pd.concat([lag(k).stack().rename(f"p_d{k}") for k in [1, 2, 7]], axis=1).reset_index()
# the whole day before: mean, low, high
day1 = lag(1)
X = X.merge(pd.concat([day1.agg(f, axis=1).rename(f"{f}_d1") for f in ["mean", "min", "max"]], axis=1).reset_index(),
            on=["area", "day"])
# every zone, same hour the day before: the rest of europe
X = X.merge(X.groupby(["day", "hour"]).p_d1.mean().rename("region_d1").reset_index(), on=["day", "hour"])
X = X.merge(d[["area", "day", "hour", "price"]], on=["area", "day", "hour"])

X["area_id"] = X.area.astype("category").cat.codes
X["dow"] = X.day.dt.dayofweek
X["month"] = X.day.dt.month
X["year"] = X.day.dt.year + X.day.dt.dayofyear / 366
X["neg"] = (X.price < 0).astype(int)
X = X.dropna().sort_values(["day", "area_id", "hour"]).reset_index(drop=True)
X.to_parquet(out)
print(len(X), "rows,", X.area.nunique(), "zones,", X.neg.sum(), "negative hours,", X.day.min().date(), "to", X.day.max().date())
