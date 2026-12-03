# priorlabschallenge (WIP)

Day-ahead electricity prices for every European bidding zone since 2015 (ENTSO-E), forecast with TabPFN-4 at growing
table sizes, for Prior Labs' "Go Big with TabPFN-4" challenge. Two questions: does tomorrow's price forecast get
better as the model sees more of the table, and can it tell which hours will have a negative price?

Work in progress: some runs are still to come.

![error against training rows](results/size.png)

<!-- results -->
Test: 90,271 hours, every 4th day from 1 Dec 2025, all zones.

Price, mean absolute error (EUR/MWh). Same hour yesterday: 27.6

| training rows | TabPFN-4 | TabPFN-3.5 | LightGBM |
|---|---:|---:|---:|
| 10k |  |  | 44.2 |
| 30k |  |  | 40.4 |
| 100k |  |  | 39.6 |
| 300k |  |  | 34.6 |
| 1M | 26.3 | 27.6 | 32.0 |
| all 3.76M | 23.2 |  | 27.9 |

Negative hours, log loss

| training rows | TabPFN-4 | TabPFN-3.5 | LightGBM |
|---|---:|---:|---:|
| 10k |  |  | 0.164 |
| 30k |  |  | 0.145 |
| 100k |  |  | 0.129 |
| 300k |  |  | 0.071 |
| 1M |  |  | 0.150 |
| all 3.76M | 0.042 |  | 0.071 |
<!-- /results -->

## Method

- One row per zone and hour, 41 zones, 2015 to Nov 2026. Inputs are known the day before the auction: zone, hour,
  weekday, month, year, the same hour 1, 2 and 7 days before, yesterday's mean, low and high, and the same hour
  yesterday averaged over every zone.
- Train on days before 1 Dec 2025, test on every 4th day after it. The "training rows" are the latest rows before
  the cutoff, or picked at random from all years.
- TabPFN-4 and TabPFN-3.5 through the Prior Labs API with default settings, LightGBM with 500 trees. TabPFN-3.5
  stops at about 1M rows.
- Every run is in `results/runs.csv` (rows, tokens, seconds, score) and its forecasts in `results/preds/`.

## How to run it

1. Get a free ENTSO-E token (transparency.entsoe.eu, account settings) and a Prior Labs API key
   (platform.priorlabs.ai). Add them to the repo's GitHub secrets as `ENTSOE_TOKEN` and `TABPFN_TOKEN`.
2. Actions, `data`: downloads the prices, one job per zone (about 2 hours).
3. Actions, `run`: pick model (`v4`, `v3.5`, `lgb` or `d1` for same hour yesterday), task (`price` or `neg`) and
   training sizes. Each run quotes its token cost first and stops if it is over 4.5M (the free daily limit is 5M).
4. `python collect.py` pulls every run into `results/`, draws the plot and fills in the tables above.

Without GitHub: `python get_data.py data/prices.parquet`, `python build.py data/prices.parquet data/table.parquet`,
then `python run.py data/table.parquet --model v4 --task price --n 100000`.
