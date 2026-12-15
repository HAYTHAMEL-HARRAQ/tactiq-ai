import json
from types import SimpleNamespace

from tactiq.analysis import writer
from tactiq.report import pdf


def test_rules_report_covers_both_teams(analysis):
    r = writer.write(analysis, mode="rules")
    assert r["writer"] == "rules"
    assert r["headline"] and r["summary"]
    assert {t["team"] for t in r["teams"]} == {0, 1}


def test_llm_writer_parses_structured_output(analysis):
    report = {"headline": "h", "summary": "s", "halves": "x",
              "teams": [{"team": 0, "strengths": [], "weaknesses": ["w"], "advice": ["a"]},
                        {"team": 1, "strengths": ["s"], "weaknesses": [], "advice": []}],
              "key_moments": []}
    calls = {}

    class Messages:
        def create(self, **kw):
            calls.update(kw)
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(report))])

    client = SimpleNamespace(beta=SimpleNamespace(messages=Messages()))
    out = writer.llm(analysis, client=client)
    assert out["headline"] == "h"
    assert calls["output_config"]["format"]["type"] == "json_schema"
    # only measured facts go to the model, never raw tracking data
    assert "replay" not in calls["messages"][0]["content"]


def test_llm_failure_falls_back_to_rules(analysis, monkeypatch):
    def boom(m, **kw):
        raise RuntimeError("no network")

    monkeypatch.setattr(writer, "llm", boom)
    r = writer.write(analysis, mode="llm")
    assert r["writer"] == "rules" and r["llm_error"] == "RuntimeError"


def test_auto_without_a_key_uses_rules(analysis, monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    assert writer.write(analysis, mode="auto")["writer"] == "rules"


def test_pdf_builds(analysis, tmp_path):
    path = pdf.build(analysis, tmp_path / "report.pdf")
    data = path.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 50_000
