"""Unit tests for Pydantic JSON validation, retry logic, leakage guard, and verifier."""

from __future__ import annotations

import json
import pytest
from pydantic import ValidationError

from src.extract_llm import extract_json_substring, parse_with_retry
from src.schema import AccidentExtraction, validate_extraction_json
from src.split import assert_no_test_leakage
from src.warn import (
    DEFAULT_GROQ_MODEL,
    _synthesize_groq_brief,
    pick_verbatim_quote,
    verify_warning_output,
)


def test_valid_schema_json() -> None:
    payload = json.dumps(
        {
            "cause": "fall_from_height",
            "activity": "roofing",
            "equipment_normalized": ["ladder", "roof_opening_edge"],
            "equipment_text": "extension ladder and roof edge",
            "missing_control": "guardrail_fall_arrest",
        }
    )
    obj = validate_extraction_json(payload)
    assert isinstance(obj, AccidentExtraction)
    assert obj.cause == "fall_from_height"
    assert obj.equipment_normalized == ["ladder", "roof_opening_edge"]


def test_invalid_enum_rejected_by_pydantic() -> None:
    bad_payload = json.dumps(
        {
            "cause": "gravity_accident",
            "activity": "roofing",
            "equipment_normalized": ["ladder"],
            "equipment_text": "ladder",
            "missing_control": "guardrail_fall_arrest",
        }
    )
    with pytest.raises(ValidationError):
        validate_extraction_json(bad_payload)


def test_none_equipment_cannot_mix_with_other_tags() -> None:
    bad_payload = json.dumps(
        {
            "cause": "struck_by",
            "activity": "material_handling",
            "equipment_normalized": ["none", "crane_hoist"],
            "equipment_text": "crane",
            "missing_control": "barricade_exclusion_zone",
        }
    )
    with pytest.raises(ValidationError):
        validate_extraction_json(bad_payload)


def test_extract_json_substring_strips_markdown_fence() -> None:
    raw = 'Here is the result:\n```json\n{"cause":"electrocution"}\n```\nDone.'
    assert extract_json_substring(raw) == '{"cause":"electrocution"}'


def test_parse_with_retry_recovers_after_one_failure() -> None:
    calls = {"count": 0}

    def fake_llm(_messages: list[dict[str, str]]) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            return '{"cause": "bad_value"}'
        return json.dumps(
            {
                "cause": "electrocution",
                "activity": "electrical_work",
                "equipment_normalized": ["electrical_line_panel"],
                "equipment_text": "480V panel",
                "missing_control": "insulation_deenergising",
            }
        )

    parsed, retries, err = parse_with_retry("Worker shocked at 480V panel.", fake_llm)
    assert parsed is not None
    assert parsed.cause == "electrocution"
    assert retries == 1
    assert err is None


def test_parse_with_retry_logs_failure_after_two_bad_outputs() -> None:
    def always_bad(_messages: list[dict[str, str]]) -> str:
        return "not json at all"

    parsed, retries, err = parse_with_retry("Some narrative.", always_bad)
    assert parsed is None
    assert retries == 1
    assert err is not None


def test_leakage_guard_raises_on_overlap() -> None:
    with pytest.raises(AssertionError, match="Data leakage"):
        assert_no_test_leakage(["OSHA-1", "OSHA-2"], ["OSHA-2", "OSHA-3"], "unit-test")


def test_verifier_keeps_grounded_and_drops_fabricated_sentences() -> None:
    retrieved = [
        {
            "record_id": "OSHA-220969901",
            "narrative": (
                "Once the employee reached the edge of the roof, he stood up and "
                "inadvertently stepped backwards and fell of the roof."
            ),
            "missing_control": "guardrail_fall_arrest",
        }
    ]
    warning_text = (
        '[OSHA-220969901] "Once the employee reached the edge of the roof" — apply guardrail_fall_arrest. '
        '[OSHA-220969901] "This quote was completely invented by an LLM". '
        '[OSHA-999999999] "Fake record citation". '
        "Uncited advice without any record ID. "
        '[OSHA-220969901] Needs trench_shoring immediately.'
    )
    report = verify_warning_output(warning_text, retrieved)
    assert report["kept_count"] == 1
    assert report["dropped_count"] == 4
    reasons = [d["reason"] for d in report["dropped_sentences"]]
    assert "quote_not_verbatim_substring" in reasons
    assert "hallucinated_record_id:OSHA-999999999" in reasons
    assert "missing_record_id_citation" in reasons
    assert "unsupported_control:trench_shoring" in reasons


def test_pick_verbatim_quote_is_exact_substring() -> None:
    narrative = (
        "At 9:00 a.m. an employee arrived on site. "
        "He erected a steel scaffold next to a crane without guardrails and fell 20 feet."
    )
    quote = pick_verbatim_quote(narrative, "scaffold crane fall")
    assert quote in narrative


def test_groq_synthesis_requires_key_and_calls_expected_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("src.warn.DEFAULT_ENV_PATH", tmp_path / "missing.env")
    hits = [
        {
            "record_id": "OSHA-1",
            "event_date": "2017-01-01",
            "degree_of_injury": "Fatal",
            "cause": "fall_from_height",
            "missing_control": "guardrail_fall_arrest",
            "narrative": "Worker stepped off unguarded roof edge and fell 20 feet.",
        }
    ]
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        _synthesize_groq_brief("roof work", hits)

    captured: dict = {}

    class FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '[OSHA-1] "Worker stepped off unguarded roof edge" — apply guardrail_fall_arrest. '
                                '[OSHA-1] "Invented non-verbatim quote".'
                            )
                        }
                    }
                ]
            }

    def fake_post(url: str, headers: dict, json: dict, timeout: int) -> FakeResp:
        captured["url"] = url
        captured["model"] = json["model"]
        return FakeResp()

    monkeypatch.setattr("src.warn.requests.post", fake_post)
    raw = _synthesize_groq_brief("roof work", hits, api_key="test-key")
    assert captured["model"] == DEFAULT_GROQ_MODEL
    assert "api.groq.com" in captured["url"]
    verified = verify_warning_output(raw, hits)
    assert verified["kept_count"] == 1
    assert verified["dropped_count"] == 1


def test_fastapi_frontend_and_meta_routes() -> None:
    from fastapi.testclient import TestClient
    from src.app import app

    client = TestClient(app)
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "text/html" in root_resp.headers["content-type"]
    assert "SiteGuard" in root_resp.text

    meta_resp = client.get("/meta")
    assert meta_resp.status_code == 200
    meta_json = meta_resp.json()
    assert "roofing" in meta_json["activities"]
    assert meta_json["default_groq_model"] == DEFAULT_GROQ_MODEL
    assert meta_json["available_modes"] == ["eval", "demo"]
    assert meta_json["default_mode"] == "eval"
    assert isinstance(meta_json["groq_configured"], bool)


def test_load_env_file_reads_key_without_overwriting(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from src.warn import load_env_file

    env_file = tmp_path / ".env"
    env_file.write_text('GROQ_API_KEY="from_dotenv_file"\nWARN_INDEX_MODE=eval\n', encoding="utf-8")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("WARN_INDEX_MODE", "demo")

    load_env_file(env_file)
    import os
    assert os.environ["GROQ_API_KEY"] == "from_dotenv_file"
    assert os.environ["WARN_INDEX_MODE"] == "demo"


def test_wilson_ci_bounds_and_monotonicity() -> None:
    from src.analysis_risk import wilson_ci

    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo, hi = wilson_ci(20, 28)
    assert 0.5 < lo < (20 / 28) < hi < 0.9


def test_agreement_computation_and_disagreements(tmp_path) -> None:
    import pandas as pd
    from src.agreement import compute_agreement

    p1 = tmp_path / "p1.csv"
    p2 = tmp_path / "p2.csv"
    pd.DataFrame(
        [
            {"record_id": "OSHA-1", "narrative": "n1", "cause": "fall_from_height", "activity": "roofing", "equipment_normalized": "ladder", "missing_control": "guardrail_fall_arrest"},
            {"record_id": "OSHA-2", "narrative": "n2", "cause": "struck_by", "activity": "crane_lifting", "equipment_normalized": "crane_hoist,ppe_harness", "missing_control": "barricade_exclusion_zone"},
        ]
    ).to_csv(p1, index=False)
    pd.DataFrame(
        [
            {"record_id": "OSHA-1", "narrative": "n1", "cause": "fall_from_height", "activity": "roofing", "equipment_normalized": "ladder", "missing_control": "guardrail_fall_arrest"},
            {"record_id": "OSHA-2", "narrative": "n2", "cause": "caught_in_between", "activity": "crane_lifting", "equipment_normalized": "ppe_harness,crane_hoist", "missing_control": "barricade_exclusion_zone"},
        ]
    ).to_csv(p2, index=False)

    summary, disagree = compute_agreement(
        primary_path=p1,
        secondary_path=p2,
        out_summary=tmp_path / "sum.csv",
        out_disagreements=tmp_path / "dis.csv",
    )
    cause_row = summary.loc[summary["field"] == "cause"].iloc[0]
    eq_row = summary.loc[summary["field"] == "equipment_normalized_exact_set"].iloc[0]
    assert cause_row["percent_agreement"] == 50.0
    assert eq_row["percent_agreement"] == 100.0  # order-insensitive set match
    assert len(disagree) == 1


def test_score_query_judgements_metrics(tmp_path) -> None:
    import pandas as pd
    from src.eval_queries import score_query_judgements

    jcsv = tmp_path / "j.csv"
    pd.DataFrame(
        [
            {"query_id": "Q1", "expected_refusal": "False", "system_refused": "False", "relevance_0_1_2": "2"},
            {"query_id": "Q1", "expected_refusal": "False", "system_refused": "False", "relevance_0_1_2": "1"},
            {"query_id": "Q2", "expected_refusal": "True", "system_refused": "True", "relevance_0_1_2": ""},
        ]
    ).to_csv(jcsv, index=False)

    metrics = score_query_judgements(judgements_path=jcsv, out_metrics_path=tmp_path / "m.json")
    assert metrics["precision_at_3_relevant_only_eq2"] == 0.5
    assert metrics["precision_at_3_partly_or_relevant_ge1"] == 1.0
    assert metrics["mean_relevance_0_to_2"] == 1.5
    assert metrics["out_of_domain_refusal_recall"] == 1.0
