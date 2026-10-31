import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.services.preprocessing import preprocess_text

client = TestClient(app)

def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_preprocessing_and_offset_alignment():
    raw_text = "  The corrupt officials declared a catastrophe!  "
    cleaned = preprocess_text(raw_text)
    assert cleaned == "The corrupt officials declared a catastrophe!"

def test_analyze_confidence_separation():
    article = "The corrupt officials declared that this is a total catastrophe for our nation and everyone knows it."
    response = client.post("/api/analyze", json={"text": article})
    assert response.status_code == 200
    data = response.json()
    assert "detections" in data
    assert "is_mock" in data
    assert data["is_mock"] is False

    for det in data["detections"]:
        assert "detection_confidence" in det
        assert "technique_confidence" in det
        assert 0.0 <= det["detection_confidence"] <= 1.0
        assert 0.0 <= det["technique_confidence"] <= 1.0
        assert "explanation" in det
        # Verify offset correctness: text[start:end] should match span text
        span_text = article[det["start"]:det["end"]]
        assert span_text == det["text"]
