import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_inference as m


def test_build_summary_context_odd_even():
    records = [
        {"id": 1, "group": "WH-01", "category": "Electronics", "brand": "VoltEdge", "price": 100.0},
        {"id": 2, "group": "WH-01", "stock": 50, "capacity": 100, "temperature": 20.0},
    ]
    ctx = m.build_summary_context(records, "group", "WH-01")
    assert ctx["record_count"] == 2
    assert len(ctx["odd_records"]) == 1
    assert len(ctx["even_records"]) == 1
    assert ctx["odd_records"][0]["brand"] == "VoltEdge"
    assert ctx["even_records"][0]["stock"] == 50


def test_validate_summary_json_rejects_missing_keys():
    with pytest.raises(ValueError):
        m.validate_summary_json({"key_findings": ["x"]})


def test_local_grounded_matches_schema():
    records = [
        json.loads(line)
        for line in Path("phase4_mlops/records_10.jsonl").read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    ctx = m.build_summary_context(records, "group", "WH-01")
    out = m.run_local_grounded(ctx)
    assert set(out.keys()) == {"key_findings", "evidence_fields", "recommended_action"}
    assert out["key_findings"]


def test_no_hardcoded_api_keys_in_script():
    src = Path("phase4_mlops/llm_inference.py").read_text(encoding="utf-8")
    for forbidden in ("sk-", "ghp_", "github_pat_"):
        assert forbidden not in src


def test_live_mode_rejects_plain_text_ok(monkeypatch):
    class FakeCompletions:
        def create(self, **kwargs):
            return "OK"

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: FakeClient())

    ctx = {"group_filter": {"group": "WH-01"}, "record_count": 0, "odd_records": [], "even_records": []}
    with pytest.raises(RuntimeError, match="plain text"):
        m.run_live_inference(ctx)
