"""Weekly category demand forecasting.

Forecast next week's units for each category from last week's units (lag1)
and the same week last year (lag52). Three methods are compared:
naive, seasonal naive and a pooled log-linear regression.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

CATS = ["Garment Upper body", "Swimwear", "Socks & Tights"]
START = pd.Timestamp("2018-09-24")   # first full Monday-Sunday week
END = pd.Timestamp("2020-09-20")     # last full week
ALL_WEEKS = pd.date_range(START, periods=104, freq="W-MON")
TEST_START = pd.Timestamp("2020-06-22")
COVID_START = pd.Timestamp("2020-03-16")
COVID_END = pd.Timestamp("2020-05-25")


def build_weekly(df, cats=CATS):
    """Units sold per category per full week. Weeks with no sales get 0."""
    m = (df["t_dat"] >= START) & (df["t_dat"] <= END) & (df["product_group"].isin(cats))
    sub = df.loc[m, ["t_dat", "product_group"]]
    week = sub["t_dat"].dt.to_period("W-SUN").dt.start_time
    out = sub.groupby([week, sub["product_group"]], observed=True).size().unstack(fill_value=0)
    return out.reindex(index=ALL_WEEKS, columns=cats, fill_value=0)


def make_features(weekly):
    """One row per category and week, with last week's and last year's units."""
    rows = []
    for cat in weekly.columns:
        s = weekly[cat]
        rows.append(pd.DataFrame({"week": s.index, "category": cat, "units": s.values,
                                  "lag1": s.shift(1).values, "lag52": s.shift(52).values}))
    return pd.concat(rows).dropna().reset_index(drop=True)


def split(data):
    """Time-based split: train before 22 June 2020, test from then on."""
    train = data[data["week"] < TEST_START]
    test = data[data["week"] >= TEST_START]
    covid_weeks = train["week"].between(COVID_START, COVID_END)
    return train, test, covid_weeks


def scores(actual, forecast):
    """WAPE plus overstock and understock, all as % of actual units.

    Overstock and understock assume the shop stocks exactly the forecast
    (no safety stock, no carry-over), so they are a simplification.
    """
    actual = np.array(actual, dtype=float)
    forecast = np.array(forecast, dtype=float)
    error = forecast - actual
    total = actual.sum()
    return {"WAPE_%": abs(error).sum() / total * 100,
            "overstock_%": error.clip(min=0).sum() / total * 100,
            "understock_%": (-error).clip(min=0).sum() / total * 100}


def make_X(df, columns=None):
    """Model inputs: log of lag1 and lag52, plus one column per category."""
    X = pd.DataFrame({"log_lag1": np.log1p(df["lag1"].values),
                      "log_lag52": np.log1p(df["lag52"].values)}, index=df.index)
    X = pd.concat([X, pd.get_dummies(df["category"], dtype=float)], axis=1)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X


def regression_forecast(train_df, test_df):
    """Fit one log-linear regression on all categories and forecast the test weeks."""
    X_train = make_X(train_df)
    model = LinearRegression(fit_intercept=False)
    model.fit(X_train, np.log1p(train_df["units"]))
    pred = np.expm1(model.predict(make_X(test_df, X_train.columns)))
    return pred.clip(min=0), model


def sme_experiment(transactions, n_customers, fractions=(1.0, 0.01, 0.001), seeds=(1, 2, 3)):
    """Rerun the forecast on random samples of customers to mimic small-shop data volumes.

    Small samples are drawn with several seeds and the results averaged.
    """
    rows = []
    for frac in fractions:
        for seed in ([0] if frac == 1.0 else seeds):
            if frac == 1.0:
                sample = transactions
            else:
                rng = np.random.default_rng(seed)
                chosen = rng.choice(n_customers, size=int(n_customers * frac), replace=False)
                sample = transactions[transactions["customer_idx"].isin(chosen)]

            train, test, covid = split(make_features(build_weekly(sample)))
            reg, _ = regression_forecast(train[~covid], test)
            methods = {"Naive": test["lag1"].values,
                       "Seasonal naive": test["lag52"].values,
                       "Regression": reg}
            for name, f in methods.items():
                for c in CATS:
                    m = (test["category"] == c).values
                    rows.append({"sample": f"{frac:.1%}", "category": c, "method": name,
                                 "units_per_week": test["units"].values[m].mean(),
                                 "WAPE_%": scores(test["units"].values[m], f[m])["WAPE_%"]})
    results = pd.DataFrame(rows)
    table = results.pivot_table(index=["sample", "category"], columns="method",
                                values="WAPE_%", sort=False)
    table.insert(0, "units_per_week",
                 results.groupby(["sample", "category"], sort=False)["units_per_week"].mean())
    return table[["units_per_week", "Naive", "Seasonal naive", "Regression"]]
