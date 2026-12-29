import json
import pandas as pd

CSV = "data/raw/consumer_electronics_sales_data.csv"
OUT = "phase4_mlops/records_10.jsonl"
CATEGORY = "Smartphones"

df = pd.read_csv(CSV)
sel = df[df["ProductCategory"] == CATEGORY].sort_values("ProductID").head(10)
with open(OUT, "w", encoding="utf-8") as f:
    for rec in sel.to_dict("records"):
        f.write(json.dumps(rec) + "\n")
print(f"Wrote {len(sel)} original Kaggle records ({CATEGORY}) to {OUT}")
