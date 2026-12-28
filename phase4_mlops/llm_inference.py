import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(records) < 10:
        raise ValueError(f"Expected at least 10 records, found {len(records)}")
    return records[:10]


def build_summary_context(records: list[dict[str, Any]], group_key: str, group_value: str) -> dict[str, Any]:
    selected = [r for r in records if str(r.get(group_key)) == str(group_value)][:10]
    if not selected:
        selected = records[:10]

    odd_items, even_items = [], []
    for idx, rec in enumerate(selected, start=1):
        if idx % 2 == 1:
            odd_items.append({
                "index": idx,
                "category": rec.get("category"),
                "brand": rec.get("brand"),
                "price": rec.get("price"),
                "satisfaction_agg": rec.get("satisfaction_agg"),
                "purchase_intention_agg": rec.get("purchase_intention_agg"),
            })
        else:
            even_items.append({
                "index": idx,
                "stock": rec.get("stock"),
                "capacity": rec.get("capacity"),
                "temperature": rec.get("temperature"),
                "delay_agg": rec.get("delay_agg"),
                "inventory_status_agg": rec.get("inventory_status_agg"),
            })

    return {
        "group_filter": {group_key: group_value},
        "record_count": len(selected),
        "odd_records": odd_items,
        "even_records": even_items,
    }


def validate_summary_json(payload: dict[str, Any]) -> dict[str, Any]:
    required_keys = ("key_findings", "evidence_fields", "recommended_action")
    missing = [k for k in required_keys if k not in payload]
    if missing:
        raise ValueError(f"Summary JSON missing required keys: {missing}")
    if not isinstance(payload["key_findings"], list) or not payload["key_findings"]:
        raise ValueError("'key_findings' must be a non-empty list.")
    if not isinstance(payload["evidence_fields"], list) or not payload["evidence_fields"]:
        raise ValueError("'evidence_fields' must be a non-empty list.")
    if not isinstance(payload["recommended_action"], str) or not payload["recommended_action"].strip():
        raise ValueError("'recommended_action' must be a non-empty string.")
    return payload


def run_live_inference(summary_context: dict[str, Any]) -> dict[str, Any]:
    from openai import OpenAI, AzureOpenAI

    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY (or AZURE_OPENAI_API_KEY) in the environment.")

    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    base_url = os.getenv("OPENAI_BASE_URL")
    model = os.getenv("LLM_MODEL")
    if not model:
        raise RuntimeError("Set LLM_MODEL (model name or Azure deployment name) in the environment.")

    if azure_endpoint:
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
        client = AzureOpenAI(api_key=api_key, azure_endpoint=azure_endpoint, api_version=api_version)
    else:
        client = OpenAI(api_key=api_key, base_url=base_url)

    system_prompt = (
        "You are a grounded data analyst. Summarise ONLY the provided summary_context. "
        "Never invent customer review quotations or sensor measurements. "
        "Return strictly valid JSON with keys: key_findings (list of strings), "
        "evidence_fields (list of strings), recommended_action (string)."
    )

    resp = client.chat.completions.create(
        model=model,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(summary_context)},
        ],
    )

    if isinstance(resp, str):
        raise RuntimeError(f"Endpoint returned plain text instead of ChatCompletion JSON: {resp[:200]}")

    raw_text = resp.choices[0].message.content or "{}"
    return validate_summary_json(json.loads(raw_text))


def run_local_grounded(summary_context: dict[str, Any]) -> dict[str, Any]:
    odd = summary_context["odd_records"]
    even = summary_context["even_records"]
    count = summary_context["record_count"]

    categories = sorted({str(r["category"]) for r in odd if r.get("category") is not None})
    brands = sorted({str(r["brand"]) for r in odd if r.get("brand") is not None})
    prices = [float(r["price"]) for r in odd if isinstance(r.get("price"), (int, float))]
    stocks = [float(r["stock"]) for r in even if isinstance(r.get("stock"), (int, float))]
    temps = [float(r["temperature"]) for r in even if isinstance(r.get("temperature"), (int, float))]

    avg_price = round(sum(prices) / len(prices), 2) if prices else None
    avg_stock = round(sum(stocks) / len(stocks), 2) if stocks else None
    avg_temp = round(sum(temps) / len(temps), 2) if temps else None

    findings = [
        f"Processed {count} grounded records ({len(odd)} odd product/sentiment records, {len(even)} even inventory/sensor records) for filter {summary_context['group_filter']}.",
        f"Odd-record scope covers categories {categories or ['N/A']} and brands {brands or ['N/A']} with mean price {avg_price}.",
        f"Even-record scope shows mean stock {avg_stock} and mean temperature {avg_temp}.",
    ]
    evidence_fields = [
        "odd_records: category, brand, price, satisfaction_agg, purchase_intention_agg",
        "even_records: stock, capacity, temperature, delay_agg, inventory_status_agg",
    ]
    recommended_action = (
        "Review inventory and delay aggregates alongside product satisfaction scores for the filtered group, "
        "and connect a live OpenAI-compatible or Azure OpenAI endpoint via environment variables once available."
    )

    return validate_summary_json({
        "key_findings": findings,
        "evidence_fields": evidence_fields,
        "recommended_action": recommended_action,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4.2 Grounded Summary Runner")
    parser.add_argument(
        "--mode",
        choices=["live", "local-grounded"],
        default="local-grounded",
        help="Use 'live' for API inference or 'local-grounded' for deterministic zero-fabrication output.",
    )
    parser.add_argument("--input", default="phase4_mlops/records_10.jsonl")
    parser.add_argument("--output", default="phase4_mlops/phase4_2_summary.json")
    parser.add_argument("--group-key", default="group")
    parser.add_argument("--group-value", default="WH-01")
    args = parser.parse_args()

    records = load_records(Path(args.input))
    summary_context = build_summary_context(records, args.group_key, args.group_value)

    if args.mode == "live":
        result = run_live_inference(summary_context)
    else:
        result = run_local_grounded(summary_context)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[OK] ({args.mode}) Saved validated summary to {out_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
