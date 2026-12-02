# day-ahead prices for every european bidding zone from entso-e, 2015 to yesterday, hourly (15-min prices since
# oct 2025 are averaged to the hour). needs a free entso-e token in ENTSOE_TOKEN
#   python get_data.py data/prices.parquet [zones]   (all zones if none given)
import os
import sys
import time
import pandas as pd
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

ZONES = ["AT", "BE", "BG", "CH", "CZ", "DE_LU", "DK_1", "DK_2", "EE", "ES", "FI", "FR", "GR", "HR", "HU", "IE_SEM",
         "IT_NORD", "IT_CNOR", "IT_CSUD", "IT_SUD", "IT_CALA", "IT_SICI", "IT_SARD", "LT", "LV", "NL",
         "NO_1", "NO_2", "NO_3", "NO_4", "NO_5", "PL", "PT", "RO", "RS", "SE_1", "SE_2", "SE_3", "SE_4", "SI", "SK"]
OLD = {"DE_LU": "DE_AT_LU"}   # germany's zone before oct 2018

out = sys.argv[1]
ZONES = sys.argv[2:] or ZONES
client = EntsoePandasClient(api_key=os.environ["ENTSOE_TOKEN"], retry_count=3, retry_delay=10)
end = pd.Timestamp.now(tz="Europe/Brussels").normalize()
# one small request first: a bad token stops here, not after an hour
try:
    client.query_day_ahead_prices("DK_1", start=end - pd.Timedelta(days=3), end=end)
except Exception as e:
    r = getattr(e, "response", None)
    t = getattr(r, "text", "") or str(e)
    sys.exit(f"entso-e said no: {getattr(r, 'status_code', '')} {t.split('<text>')[-1].split('</text>')[0][:300]}")
parts = []
for z in ZONES:
    n = 0
    for y in range(2015, end.year + 1):
        a, b = pd.Timestamp(f"{y}-01-01", tz="Europe/Brussels"), min(pd.Timestamp(f"{y + 1}-01-01", tz="Europe/Brussels"), end)
        for code in [z] + ([OLD[z]] if z in OLD and y <= 2018 else []):
            try:
                s = client.query_day_ahead_prices(code, start=a, end=b)
            except NoMatchingDataError:
                continue
            except Exception as e:   # a year that fails (timeouts) is tried again month by month
                print(z, y, code, type(e).__name__, str(e)[:120], "-> by month", flush=True)
                s = []
                for m in pd.date_range(a, b, freq="MS", inclusive="left"):
                    try:
                        s.append(client.query_day_ahead_prices(code, start=m, end=min(m + pd.offsets.MonthBegin(), b)))
                    except NoMatchingDataError:
                        pass
                    except Exception as e:
                        print(z, m.date(), code, type(e).__name__, str(e)[:120], flush=True)
                if not s:
                    continue
                s = pd.concat(s)
                s = s[~s.index.duplicated()]
            s = s.tz_convert("UTC").resample("h").mean().dropna()
            parts.append(pd.DataFrame({"time": s.index, "area": z, "price": s.values}))
            n += len(s)
            time.sleep(0.5)
    print(z, n, flush=True)

d = pd.concat(parts or [pd.DataFrame(columns=["time", "area", "price"])]).drop_duplicates(["area", "time"]).sort_values(["area", "time"])
d.to_parquet(out, index=False)
print(len(d), "rows,", d.area.nunique(), "zones")
