from fastapi.testclient import TestClient
from app.main import app


client = TestClient(app)


def test_fallacies_empty_rejected():
    response = client.post("/api/fallacies/detect", json={"text": "   "})
    assert response.status_code == 400


def test_fallacies_detect_structure_and_offsets():
    text = (
        "Senator Lee is an incompetent hypocrite who can't even manage his own finances, so his transit plan is worthless. "
        "Either we slash city bus routes immediately or the entire municipal budget will collapse overnight. "
        "Mayor Blake wants to add two protected bike lanes downtown. Why is he forcing everyone to give up their cars forever? "
        "The 2024 municipal audit reported a 6% increase in downtown ridership across four corridors."
    )
    response = client.post("/api/fallacies/detect", json={"text": text})
    assert response.status_code == 200
    data = response.json()

    assert data["original_text"] == text
    assert data["supported_labels"] == ["Ad Hominem", "False Dilemma", "Straw Man"]
    assert len(data["detections"]) >= 3

    for det in data["detections"]:
        assert text[det["start"]:det["end"]] == det["text"]
        assert 0.0 <= det["confidence"] <= 1.0
        assert det["label"] in {
            "Ad Hominem",
            "False Dilemma",
            "Straw Man",
            "Uncertain",
            "No Fallacy",
        }
        assert det["granularity"] in {"sentence", "argument"}
