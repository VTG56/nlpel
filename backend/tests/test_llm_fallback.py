from types import SimpleNamespace
from fastapi.testclient import TestClient

from app.main import app
from app.services.detection.technique import TechniqueClassifier
from app.services.llm import fallback as llm_mod

client = TestClient(app)


def _mock_settings(**overrides):
    base = {
        "gemini_api_key": "fake-gemini-key",
        "gemini_model": "gemini-3.6-flash",
        "groq_api_key": "fake-groq-key",
        "groq_model": "llama-3.3-70b-versatile",
        "llm_timeout_seconds": 5.0,
        "gemini_cooldown_seconds": 60.0,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_rewrite_gemini_success(monkeypatch):
    mgr = llm_mod.get_llm_manager()
    mgr.reset_cooldown()
    monkeypatch.setattr(llm_mod, "get_settings", lambda: _mock_settings())

    calls = {"gemini": 0, "groq": 0}

    def fake_gemini(prompt, api_key, model_name, timeout):
        calls["gemini"] += 1
        return "Neutral rewrite from Gemini."

    def fake_groq(prompt, api_key, model_name, timeout):
        calls["groq"] += 1
        return "Should not run."

    monkeypatch.setattr(mgr, "_call_gemini_sync", fake_gemini)
    monkeypatch.setattr(mgr, "_call_groq_sync", fake_groq)

    res = client.post("/api/rewrite", json={"text": "Corrupt politicians ruin everything.", "detections": []})
    assert res.status_code == 200
    data = res.json()
    assert data["rewritten_text"] == "Neutral rewrite from Gemini."
    assert data["provider"] == "Gemini (gemini-3.6-flash)"
    assert calls == {"gemini": 1, "groq": 0}


def test_rewrite_gemini_429_triggers_groq_and_cooldown(monkeypatch):
    mgr = llm_mod.get_llm_manager()
    mgr.reset_cooldown()
    monkeypatch.setattr(llm_mod, "get_settings", lambda: _mock_settings())

    calls = {"gemini": 0, "groq": 0}

    def fake_gemini_429(prompt, api_key, model_name, timeout):
        calls["gemini"] += 1
        raise RuntimeError("429 ResourceExhausted: quota exceeded, retry in 45s")

    def fake_groq(prompt, api_key, model_name, timeout):
        calls["groq"] += 1
        return "Neutral rewrite from Groq."

    monkeypatch.setattr(mgr, "_call_gemini_sync", fake_gemini_429)
    monkeypatch.setattr(mgr, "_call_groq_sync", fake_groq)

    res1 = client.post("/api/rewrite", json={"text": "Corrupt politicians ruin everything.", "detections": []})
    assert res1.status_code == 200
    assert res1.json()["rewritten_text"] == "Neutral rewrite from Groq."
    assert res1.json()["provider"] == "Groq (llama-3.3-70b-versatile)"
    assert mgr.is_gemini_in_cooldown() is True

    # Second call while cooldown is active must skip Gemini and go directly to Groq
    res2 = client.post("/api/rewrite", json={"text": "Another loaded claim.", "detections": []})
    assert res2.status_code == 200
    assert calls == {"gemini": 1, "groq": 2}
    mgr.reset_cooldown()


def test_rewrite_both_providers_unavailable(monkeypatch):
    mgr = llm_mod.get_llm_manager()
    mgr.reset_cooldown()
    monkeypatch.setattr(llm_mod, "get_settings", lambda: _mock_settings(gemini_api_key="", groq_api_key=""))

    res = client.post("/api/rewrite", json={"text": "Sample text.", "detections": []})
    assert res.status_code == 503
    assert "GEMINI_API_KEY" in res.json()["detail"]

    # Also test when both configured keys fail transiently
    monkeypatch.setattr(llm_mod, "get_settings", lambda: _mock_settings())
    monkeypatch.setattr(mgr, "_call_gemini_sync", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("timed out")))
    monkeypatch.setattr(mgr, "_call_groq_sync", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Groq HTTP 503")))

    res_fail = client.post("/api/rewrite", json={"text": "Sample text.", "detections": []})
    assert res_fail.status_code == 502
    assert "retry shortly" in res_fail.json()["detail"].lower()
    assert "fake-gemini-key" not in res_fail.json()["detail"]
    assert "fake-groq-key" not in res_fail.json()["detail"]


def test_batched_explanations_partial_fallback(monkeypatch):
    mgr = llm_mod.get_llm_manager()
    mgr.reset_cooldown()
    monkeypatch.setattr(llm_mod, "get_settings", lambda: _mock_settings())

    calls = {"gemini": 0, "groq": 0}

    def fake_gemini_429(prompt, api_key, model_name, timeout):
        calls["gemini"] += 1
        raise RuntimeError("429 quota exceeded")

    def fake_groq_partial(prompt, api_key, model_name, timeout):
        calls["groq"] += 1
        return '{"explanations": [{"index": 0, "explanation": "The phrase uses pejorative labeling without evidence."}]}'

    monkeypatch.setattr(mgr, "_call_gemini_sync", fake_gemini_429)
    monkeypatch.setattr(mgr, "_call_groq_sync", fake_groq_partial)

    tc = TechniqueClassifier.__new__(TechniqueClassifier)
    items = [
        {"span_text": "corrupt officials", "technique": "Name Calling,Labeling", "confidence": 0.81, "context": "The corrupt officials voted."},
        {"span_text": "total disaster", "technique": "Loaded Language", "confidence": 0.74, "context": "It was a total disaster."},
    ]
    out = tc.generate_explanations_batch(items)
    assert len(out) == 2
    assert out[0] == ("The phrase uses pejorative labeling without evidence.", "Groq (llama-3.3-70b-versatile)")
    assert out[1][1] == "Local fallback"
    assert "total disaster" in out[1][0]
    assert calls == {"gemini": 1, "groq": 1}

    # Both unavailable -> all local fallback cleanly
    mgr.reset_cooldown()
    monkeypatch.setattr(llm_mod, "get_settings", lambda: _mock_settings(gemini_api_key="", groq_api_key=""))
    out_local = tc.generate_explanations_batch(items)
    assert all(prov == "Local fallback" for _, prov in out_local)
    mgr.reset_cooldown()


def test_legacy_saved_record_without_provider_deserializes():
    from app.schemas import HistoryRecordResponse

    legacy_record = {
        "id": "legacy-1",
        "title": "Legacy Saved Article",
        "input_type": "pasted",
        "filename": None,
        "created_at": "2026-12-01T00:00:00+00:00",
        "original_text": "Corrupt officials pushed a bill.",
        "analysis": {
            "original_text": "Corrupt officials pushed a bill.",
            "detections": [
                {
                    "text": "Corrupt officials",
                    "start": 0,
                    "end": 17,
                    "technique": "Name Calling,Labeling",
                    "detection_confidence": 0.9,
                    "technique_confidence": 0.85,
                    "explanation": "Saved explanation text.",
                }
            ],
            "is_mock": False,
            "model_version": "deberta-propaganda-v1.0",
        },
        "neutral_rewrite": {
            "original_text": "Corrupt officials pushed a bill.",
            "rewritten_text": "Officials advanced a bill.",
            "provider": "gemini-3.6-flash",
        },
        "arguments": None,
        "fallacies": None,
    }
    parsed = HistoryRecordResponse(**legacy_record)
    assert parsed.analysis.explanation_provider is None
    assert parsed.analysis.detections[0].explanation_provider is None
    assert parsed.neutral_rewrite.provider == "gemini-3.6-flash"
