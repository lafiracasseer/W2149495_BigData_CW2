import json
from pathlib import Path
import pytest
import phase4_mlops.llm_inference as m


def test_build_summary_context_odd_electronics():
    records = [
        {
            "ProductID": 1,
            "ProductCategory": "Smartphones",
            "ProductBrand": "Apple",
            "ProductPrice": 999.0,
            "CustomerSatisfaction": 5,
            "PurchaseIntent": 1,
        },
        {
            "ProductID": 2,
            "ProductCategory": "Smartphones",
            "ProductBrand": "Samsung",
            "ProductPrice": 799.0,
            "CustomerSatisfaction": 2,
            "PurchaseIntent": 0,
        },
    ]
    ctx = m.build_summary_context(records)
    assert ctx["n_records"] == 2
    assert ctx["category"] == "Smartphones"
    assert ctx["brands"] == ["Apple", "Samsung"]
    assert ctx["low_satisfaction_count"] == 1


def test_validate_summary_json_rejects_missing_keys():
    with pytest.raises(ValueError, match="missing required keys"):
        m.validate_summary_json({"key_findings": ["ok"]})


def test_validate_summary_json_rejects_disallowed_evidence_fields():
    payload = {
        "key_findings": ["One finding."],
        "evidence_fields": ["WarehouseID"],
        "recommended_action": "Check stock.",
    }
    with pytest.raises(ValueError, match="evidence_fields"):
        m.validate_summary_json(payload)


def test_validate_summary_json_rejects_quotes():
    payload = {
        "key_findings": ['Customer said "amazing phone".'],
        "evidence_fields": ["ProductCategory"],
        "recommended_action": "Review listings.",
    }
    with pytest.raises(ValueError, match="Quoted text rejected"):
        m.validate_summary_json(payload)


def test_local_grounded_matches_schema():
    records = m.load_records(Path("phase4_mlops/records_10.jsonl"))
    ctx = m.build_summary_context(records)
    out = m.run_local_grounded(ctx)
    assert out["evidence_fields"]
    assert set(out["evidence_fields"]) <= set(m.ALLOWED_FIELDS)
    assert out["key_findings"]
    assert out["recommended_action"].strip()


def test_no_hardcoded_api_keys_in_script():
    src = Path("phase4_mlops/llm_inference.py").read_text(encoding="utf-8")
    for token in ("sk-", "ghp_", "github_pat_"):
        assert token not in src


def test_live_mode_rejects_plain_text_ok(monkeypatch):
    class FakeCompletions:
        def create(self, **kwargs):
            return "OK"

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: FakeClient())

    records = m.load_records(Path("phase4_mlops/records_10.jsonl"))
    ctx = m.build_summary_context(records)
    with pytest.raises(RuntimeError, match="plain text"):
        m.run_live_inference(ctx)
