# TRENDLYTICS: demand analysis and forecasting on H&M sales data

This project looks at whether a small fashion retailer could use its own sales history to make better range and stock decisions. TRENDLYTICS is a software platform idea for German fashion SMEs. I used the H&M transaction dataset from Kaggle to test the analysis and forecasting the platform would offer.

## Questions

1. Does the size of a category in the catalogue match how much customers actually buy from it?
2. How do sales differ by season, customer group, price level and product?
3. Can a simple model forecast next week's sales per category better than the methods shops often use (repeating last week or copying last year)?
4. What happens to forecast accuracy when there is only as much data as a small shop would have?

## Dataset

H&M Personalized Fashion Recommendations (Kaggle):
https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data

Files used: `articles.csv`, `customers.csv`, `transactions_train.csv` (105,542 articles, 1,371,980 customers, 31,788,324 purchases, 20 Sep 2018 to 22 Sep 2020).

The data is not included in this repository because of its size and Kaggle's competition rules. To download, it has to be from the link above.

## Repository structure

```
trendlytics-hm-analysis/
├── README.md
├── requirements.txt
├── src/
│   ├── data_prep.py      loading in chunks, saving as Parquet, cleaning, data checks
│   └── forecasting.py    weekly series, features, time-based split, scoring, regression, small-shop test
└── notebooks/
    └── TRENDLYTICS_analysis.ipynb   the full analysis with all outputs and charts
```

## How to run

**In Google Colab (what I used)**
1. Download the three zip files from Kaggle and upload them to `MyDrive/TRENDLYTICS/data` in Google Drive.
2. Open `notebooks/TRENDLYTICS_analysis.ipynb` in Colab.
3. In the first code cell, set `RUN_RAW_IMPORT = True` the first time. This reads the zips in chunks and saves Parquet files to `MyDrive/TRENDLYTICS/processed` (takes several minutes).
4. Run all cells. After the first run you can set `RUN_RAW_IMPORT` back to `False`.

**Locally**
```
pip install -r requirements.txt
```
Then change `RAW_DIR` and `SAVE_DIR` in the notebook to local folders and run it from the `notebooks` folder.

## Method in short

- **Loading:** the transactions file is read in 5-million-row chunks, customer IDs are replaced with small integers and numbers are stored as `int32`/`float32`/`int8`. This brings the table to about 637 MB, so the full dataset can be used in free Colab instead of a sample.
- **Data checks:** missing values, unmatched IDs, duplicates, invalid prices and calendar gaps.
- **Analysis:** catalogue share vs sales share, seasonality by category, customer concentration, sales concentration across articles, price bands and sales channels over time.
- **Forecasting:** weekly units for three categories with different patterns (Garment Upper body, Swimwear, Socks & Tights), using last week's units and the same week last year. Time-based split: train up to 15 June 2020, test on the 13 weeks from 22 June 2020. Compared methods: naive, seasonal naive and a pooled log-linear regression (with and without the COVID-19 weeks).
- **Scoring:** WAPE, plus overstock and understock if a shop had stocked exactly the forecast.
- **Small-shop test:** the same forecast rerun on random samples of 1% and 0.1% of customers (3 random draws each).

## Main results

- Catalogue size doesn't match demand: swimwear was 3.0% of the catalogue but 8.1% of units sold, while accessories were 10.6% of the catalogue and 5.0% of units.
- The top 20% of articles made 79.1% of units sold, and 21,228 articles sold fewer than 10 units in two years.
- Categories peak at different times: swimwear sells 66.6% of its units from April to July, while socks and tights peak from October to December.
- The top 10% of customers bought 48.5% of all items, and 32.9% of customers only shopped on one day.
- The regression had the lowest overall error (16.4% WAPE vs 19.6% naive) and cut overstock from 12.3% to 7.5%, but the naive method was better for Socks & Tights.
- At small-shop data volumes, errors rise sharply (Socks & Tights: 19.0% with full data, 61.9% at 0.1% of customers).

## Limitations

- The data is from one large retailer in 2018–2020, not a small German shop today.
- Prices are scaled by H&M, and there is no stock, promotion or returns data.
- The forecast was tested on one 13-week period, one week ahead.
- The meaning of the sales channels and some customer fields is my interpretation; it is not documented in the dataset.
