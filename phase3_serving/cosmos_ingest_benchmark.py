import os
import pandas as pd
from azure.cosmos import CosmosClient, PartitionKey


def pick_col(df: pd.DataFrame, names: list[str], default=None):
    for n in names:
        if n in df.columns:
            return df[n]
        for col in df.columns:
            if col.lower().replace(" ", "_") == n.lower().replace(" ", "_"):
                return df[col]
    return pd.Series([default] * len(df))


def main():
    uri = os.environ.get("COSMOS_URI")
    key = os.environ.get("COSMOS_KEY")
    if not uri or not key:
        raise RuntimeError("Set COSMOS_URI and COSMOS_KEY first.")

    csv_path = os.path.join("data", "raw", "consumer_electronics_sales_data.csv")
    df = pd.read_csv(csv_path).head(1000).copy()
    print(f"Loaded {len(df)} rows from {csv_path}")

    prod_ids = pick_col(df, ["product_id", "ProductID", "Product_ID"], "PROD-0")
    categories = pick_col(df, ["category", "ProductCategory", "Product Category"], "Electronics")
    prices = pick_col(df, ["primary_metric", "ProductPrice", "Product Price"], 0.0)
    satisfaction = pick_col(df, ["secondary_metric", "Customer Satisfaction", "CustomerSatisfaction"], 3.0)
    targets = pick_col(df, ["target_label", "PurchaseIntent", "Purchase Intent"], 0)

    client = CosmosClient(uri, credential=key)
    database = client.create_database_if_not_exists(id="globalmart_db")
    container = database.create_container_if_not_exists(
        id="products",
        partition_key=PartitionKey(path="/product_id"),
    )

    total_upsert_ru = 0.0
    upserted_count = 0
    first_doc = None

    for idx in range(len(df)):
        pid = str(prod_ids.iloc[idx]).strip() or f"ITEM-{idx}"
        doc = {
            "id": f"{pid}_{idx}",
            "product_id": pid,
            "category": str(categories.iloc[idx]),
            "primary_metric": float(prices.iloc[idx]) if pd.notna(prices.iloc[idx]) else 0.0,
            "secondary_metric": float(satisfaction.iloc[idx]) if pd.notna(satisfaction.iloc[idx]) else 0.0,
            "target_label": int(targets.iloc[idx]) if pd.notna(targets.iloc[idx]) else 0,
        }
        container.upsert_item(doc)
        ru = float(container.client_connection.last_response_headers.get("x-ms-request-charge", 0.0))
        total_upsert_ru += ru
        upserted_count += 1
        if first_doc is None:
            first_doc = doc

    print(f"Upserted documents: {upserted_count} | Total Upsert RUs: {total_upsert_ru:.2f}")

    # (a) Point read by id and partition key (/product_id)
    container.read_item(item=first_doc["id"], partition_key=first_doc["product_id"])
    point_read_ru = float(container.client_connection.last_response_headers.get("x-ms-request-charge", 0.0))

    # (b) Projected single-partition query
    proj_items = list(
        container.query_items(
            query="SELECT VALUE {'product_id': c.product_id, 'primary_metric': c.primary_metric} FROM c WHERE c.product_id = @pk",
            parameters=[{"name": "@pk", "value": first_doc["product_id"]}],
            partition_key=first_doc["product_id"],
        )
    )
    single_part_ru = float(container.client_connection.last_response_headers.get("x-ms-request-charge", 0.0))

    # (c) Cross-partition query filtering on secondary_metric
    cross_items = list(
        container.query_items(
            query="SELECT c.id, c.product_id, c.category, c.secondary_metric FROM c WHERE c.secondary_metric < 2.5",
            enable_cross_partition_query=True,
        )
    )
    cross_part_ru = float(container.client_connection.last_response_headers.get("x-ms-request-charge", 0.0))

    print(f"Benchmark (a) Point Read RU: {point_read_ru:.2f}")
    print(f"Benchmark (b) Projected Single-Partition Query RU (rows={len(proj_items)}): {single_part_ru:.2f}")
    print(f"Benchmark (c) Cross-Partition Query RU (rows={len(cross_items)}): {cross_part_ru:.2f}")


if __name__ == "__main__":
    main()
