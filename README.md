# priorlabschallenge (WIP)

Day-ahead electricity prices for every European bidding zone since 2015 (ENTSO-E), forecast with TabPFN-4 at growing
table sizes, for Prior Labs' "Go Big with TabPFN-4" challenge. Two questions: does tomorrow's price forecast get
better as the model sees more of the table, and can it tell which hours will have a negative price?

Work in progress.

## How to run it

1. Get a free ENTSO-E token (transparency.entsoe.eu, account settings) and a Prior Labs API key
   (platform.priorlabs.ai). Add them to the repo's GitHub secrets as `ENTSOE_TOKEN` and `TABPFN_TOKEN`.
2. Actions, `data`: downloads the prices (about an hour).
3. Actions, `run`: pick model (`v4`, `v3.5` or `lgb`), task (`price` or `neg`) and training sizes. Results land in the
   run's `results` download.

Without GitHub: `python get_data.py data/prices.parquet`, `python build.py data/prices.parquet data/table.parquet`,
then `python run.py data/table.parquet --model v4 --task price --n 100000`.
