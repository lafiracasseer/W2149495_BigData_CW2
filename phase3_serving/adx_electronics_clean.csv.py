import os
import pandas as pd


def pick_col(df: pd.DataFrame, names: list[str], default=None):
    for n in names:
        if n in df.columns:
            return df[n]
        for col in df.columns:
            if col.lower().replace(" ", "_") == n.lower().replace(" ", "_"):
                return df[col]
    return pd.Series([default] * len(df))


def main():
    src_path = os.path.join("data", "raw", "consumer_electronics_sales_data.csv")
    out_path = os.path.join("phase3_serving", "adx_electronics_clean.csv")

    df = pd.read_csv(src_path).head(1000).copy()
    prod_ids = pick_col(df, ["product_id", "ProductID", "Product_ID"], "PROD-0")
    categories = pick_col(df, ["category", "ProductCategory", "Product Category"], "Electronics")
    prices = pick_col(df, ["primary_metric", "ProductPrice", "Product Price"], 0.0)
    satisfaction = pick_col(df, ["secondary_metric", "Customer Satisfaction", "CustomerSatisfaction"], 3.0)
    targets = pick_col(df, ["target_label", "PurchaseIntent", "Purchase Intent"], 0)

    base_ts = pd.Timestamp("2026-12-01T00:00:00Z")
    out_df = pd.DataFrame({
        "record_id": [f"REC-{i}" for i in range(len(df))],
        "product_id": [str(x).strip() for x in prod_ids],
        "category": [str(x).strip() for x in categories],
        "primary_metric": pd.to_numeric(prices, errors="coerce").fillna(0.0),
        "secondary_metric": pd.to_numeric(satisfaction, errors="coerce").fillna(0.0),
        "target_label": pd.to_numeric(targets, errors="coerce").fillna(0).astype(int),
        "event_timestamp": [(base_ts + pd.Timedelta(hours=i * 3)).isoformat() for i in range(len(df))],
    })
    out_df["summary_context"] = (
        out_df["category"]
        + " item "
        + out_df["product_id"]
        + " priced at "
        + out_df["primary_metric"].round(2).astype(str)
        + " with satisfaction "
        + out_df["secondary_metric"].round(2).astype(str)
    )

    out_df.to_csv(out_path, index=False)
    print(f"Saved {len(out_df)} rows to {out_path}")
    print("Sample categories:", out_df["category"].unique()[:10])


if __name__ == "__main__":
    main()
