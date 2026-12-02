from fastapi.testclient import TestClient
from app.main import app


client = TestClient(app)


def test_arguments_extract_empty_rejected():
    response = client.post("/api/arguments/extract", json={"text": "   "})
    assert response.status_code == 400


def test_arguments_extract_structure_and_offsets():
    article = (
        "Public transit investment is essential for reducing urban congestion and emissions. "
        "According to a 2024 municipal transportation report, expanding bus rapid transit cut peak commute times by 22% across three corridors. "
        "However, critics argue that rail construction costs overruns strain city budgets and delay maintenance on existing roads. "
        "Every major city must therefore double its transit funding immediately."
    )
    response = client.post("/api/arguments/extract", json={"text": article})
    assert response.status_code == 200
    data = response.json()

    assert data["original_text"] == article
    assert "components" in data
    assert "relations" in data
    assert "summary" in data
    assert len(data["components"]) >= 1
    assert "not automatically proof" in data["disclaimer"].lower()

    comp_ids = {c["id"] for c in data["components"]}
    for comp in data["components"]:
        assert article[comp["start"]:comp["end"]] == comp["text"]
        assert 0.0 <= comp["confidence"] <= 1.0
        assert comp["role"] in {
            "main_claim",
            "claim",
            "evidence",
            "supporting_statement",
            "counterargument",
            "unsupported_assertion",
        }

    for rel in data["relations"]:
        assert rel["source_id"] in comp_ids
        assert rel["target_id"] in comp_ids
        assert rel["relation"] in {"supports", "challenges", "elaborates"}
        assert 0.0 <= rel["confidence"] <= 1.0

    assert "graph" in data
    graph_nodes = data["graph"]["nodes"]
    graph_edges = data["graph"]["edges"]
    assert {n["id"] for n in graph_nodes} == comp_ids
    assert len(graph_edges) == len(data["relations"])
    for edge in graph_edges:
        assert edge["source"] in comp_ids
        assert edge["target"] in comp_ids
        assert edge["relation"] in {"supports", "challenges", "elaborates"}
