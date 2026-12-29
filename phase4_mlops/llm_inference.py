import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ALLOWED_FIELDS = ["ProductCategory", "ProductBrand", "ProductPrice",
                  "CustomerSatisfaction", "PurchaseIntent"]
REQUIRED_KEYS = ("key_findings", "evidence_fields", "recommended_action")


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
               if line.strip()]
    if len(records) < 10:
        raise ValueError(f"Expected 10 records, found {len(records)}")
    return records[:10]


def build_summary_context(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    return {
        "n_records": n,
        "category": records[0]["ProductCategory"],
        "brands": sorted({r["ProductBrand"] for r in records}),
        "avg_price": round(sum(r["ProductPrice"] for r in records) / n, 2),
        "avg_satisfaction_1to5": round(sum(r["CustomerSatisfaction"] for r in records) / n, 2),
        "purchase_intent_rate": round(sum(r["PurchaseIntent"] for r in records) / n, 3),
        "low_satisfaction_count": sum(1 for r in records if r["CustomerSatisfaction"] <= 2),
    }


def validate_summary_json(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Summary must be a JSON object.")
    missing = [k for k in REQUIRED_KEYS if k not in payload]
    if missing:
        raise ValueError(f"Summary JSON missing required keys: {missing}")
    kf, ef, ra = payload["key_findings"], payload["evidence_fields"], payload["recommended_action"]
    if not isinstance(kf, list) or not kf or not all(isinstance(x, str) for x in kf):
        raise ValueError("'key_findings' must be a non-empty list of strings.")
    if not isinstance(ef, list) or not ef or not set(ef) <= set(ALLOWED_FIELDS):
        raise ValueError(f"'evidence_fields' must be a non-empty subset of {ALLOWED_FIELDS}.")
    if not isinstance(ra, str) or not ra.strip():
        raise ValueError("'recommended_action' must be a non-empty string.")
    if '"' in " ".join(kf) + ra:
        raise ValueError("Quoted text rejected: possible invented customer quotation.")
    return payload


def run_local_grounded(ctx: dict[str, Any]) -> dict[str, Any]:
    findings = [
        f"{ctx['n_records']} {ctx['category']} records were summarised, covering brands "
        f"{', '.join(ctx['brands'])}.",
        f"Average price is {ctx['avg_price']} (currency as published) and average customer "
        f"satisfaction is {ctx['avg_satisfaction_1to5']} on a 1 to 5 scale.",
        f"The purchase-intent rate is {ctx['purchase_intent_rate']}, and "
        f"{ctx['low_satisfaction_count']} of {ctx['n_records']} records have satisfaction of 2 or below.",
    ]
    return validate_summary_json({
        "key_findings": findings,
        "evidence_fields": ["ProductCategory", "ProductBrand", "ProductPrice",
                            "CustomerSatisfaction", "PurchaseIntent"],
        "recommended_action": "Review the low-satisfaction products in this category before "
                              "promoting them; purchase intent is stated intention, not sales.",
    })


def run_live_inference(ctx: dict[str, Any]) -> dict[str, Any]:
    from openai import AzureOpenAI, OpenAI

    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY (or AZURE_OPENAI_API_KEY).")
    model = os.getenv("LLM_MODEL")
    if not model:
        raise RuntimeError("Set LLM_MODEL (model or deployment name).")
    if os.getenv("AZURE_OPENAI_ENDPOINT"):
        client = AzureOpenAI(api_key=api_key, azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                             api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"))
    else:
        client = OpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL"))

    system_prompt = (
        "You summarise structured retail data. Use ONLY the facts provided. Never invent "
        "customer quotes, reviews or numbers. Reply with JSON keys: key_findings (list of "
        f"strings), evidence_fields (list drawn from {ALLOWED_FIELDS}), recommended_action (string).")
    resp = client.chat.completions.create(
        model=model, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": json.dumps(ctx)}])
    if isinstance(resp, str):
        raise RuntimeError(f"Endpoint returned plain text instead of JSON: {resp[:200]}")
    return validate_summary_json(json.loads(resp.choices[0].message.content or "{}"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 4.2 grounded summary")
    ap.add_argument("--mode", choices=["live", "local-grounded"], default="local-grounded")
    ap.add_argument("--input", default="phase4_mlops/records_10.jsonl")
    ap.add_argument("--output", default="phase4_mlops/phase4_2_summary.json")
    args = ap.parse_args()

    ctx = build_summary_context(load_records(Path(args.input)))
    result = run_live_inference(ctx) if args.mode == "live" else run_local_grounded(ctx)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"facts": ctx, "llm_output": result, "valid": True}, indent=2),
                   encoding="utf-8")
    print(f"[OK] ({args.mode}) saved validated summary to {out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
