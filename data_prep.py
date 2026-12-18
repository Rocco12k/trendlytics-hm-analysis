"""Loading, cleaning and checking the H&M data.

The raw transactions file has about 31.8 million rows, so it is read in chunks
and stored with small data types. After the first import the tables are saved
as Parquet files, which load in seconds.
"""

import os
import numpy as np
import pandas as pd


def import_raw_data(raw_dir, save_dir, chunksize=5_000_000):
    """Read the three Kaggle zip files once and save them as Parquet.

    Each customer ID (a 64-character string) is replaced by a small integer
    (customer_idx), which keeps the transactions table at about 637 MB.
    """
    articles = pd.read_csv(os.path.join(raw_dir, "articles.csv.zip"))
    customers = pd.read_csv(os.path.join(raw_dir, "customers.csv.zip"))
    customers["customer_idx"] = np.arange(len(customers), dtype=np.int32)
    id_lookup = pd.Series(customers["customer_idx"].values, index=customers["customer_id"])

    chunks = []
    reader = pd.read_csv(
        os.path.join(raw_dir, "transactions_train.csv.zip"),
        chunksize=chunksize,
        dtype={"article_id": "int32", "price": "float32", "sales_channel_id": "int8"},
        parse_dates=["t_dat"],
    )
    for chunk in reader:
        chunk["customer_idx"] = chunk["customer_id"].map(id_lookup).fillna(-1).astype("int32")
        chunks.append(chunk.drop(columns="customer_id"))
    transactions = pd.concat(chunks, ignore_index=True)

    os.makedirs(save_dir, exist_ok=True)
    articles.to_parquet(os.path.join(save_dir, "articles.parquet"), index=False)
    customers.to_parquet(os.path.join(save_dir, "customers.parquet"), index=False)
    transactions.to_parquet(os.path.join(save_dir, "transactions.parquet"), index=False)
    return articles, customers, transactions


def load_processed(save_dir):
    """Load the three Parquet tables created by import_raw_data."""
    articles = pd.read_parquet(os.path.join(save_dir, "articles.parquet"))
    customers = pd.read_parquet(os.path.join(save_dir, "customers.parquet"))
    transactions = pd.read_parquet(os.path.join(save_dir, "transactions.parquet"))
    return articles, customers, transactions


def clean_customers(customers):
    """Fill missing customer values and add age groups.

    FN and Active only contain 1 or empty, so empty is treated as 0 ("no").
    This is an interpretation, because the dataset does not document it.
    """
    customers = customers.copy()
    customers["FN"] = customers["FN"].fillna(0)
    customers["Active"] = customers["Active"].fillna(0)
    customers["club_member_status"] = customers["club_member_status"].fillna("Unknown")
    customers["fashion_news_frequency"] = customers["fashion_news_frequency"].fillna("Unknown")

    customers["age_band"] = pd.cut(customers["age"], bins=[15, 24, 34, 44, 54, 64, 100],
                                   labels=["16-24", "25-34", "35-44", "45-54", "55-64", "65+"])
    customers["age_band"] = customers["age_band"].cat.add_categories("Unknown").fillna("Unknown")
    return customers


def add_lookups(transactions, articles, customers):
    """Add the product group and the customer's age group to every purchase."""
    group_lookup = articles.set_index("article_id")["product_group_name"]
    transactions["product_group"] = transactions["article_id"].map(group_lookup).astype("category")
    transactions["age_band"] = customers["age_band"].values[transactions["customer_idx"].values]
    return transactions


def quality_report(articles, transactions):
    """Basic data checks. In a real pipeline these would run on every upload."""
    base_cols = ["t_dat", "article_id", "price", "sales_channel_id", "customer_idx"]
    checks = {
        "missing article descriptions": int(articles["detail_desc"].isna().sum()),
        "missing values in transactions": int(transactions[base_cols].isna().sum().sum()),
        "purchases with no matching customer": int((transactions["customer_idx"] < 0).sum()),
        "purchases of unknown articles": int((~transactions["article_id"].isin(articles["article_id"])).sum()),
        "duplicate purchase rows": int(transactions[base_cols].duplicated().sum()),
        "prices of zero or below": int((transactions["price"] <= 0).sum()),
        "articles never bought": int((~articles["article_id"].isin(transactions["article_id"].unique())).sum()),
        "days with sales": int(transactions["t_dat"].nunique()),
    }
    return pd.Series(checks, name="result")
