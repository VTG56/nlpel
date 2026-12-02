from fastapi.testclient import TestClient

from app.main import app


def test_history_session_isolation_and_crud():
    client_a = TestClient(app)
    client_b = TestClient(app)

    # Establish Session A
    list_a0 = client_a.get("/api/history")
    assert list_a0.status_code == 200
    initial_ids_a = {item["id"] for item in list_a0.json()["items"]}

    sample_text = "Either we raise taxes immediately or the entire city will collapse."
    analyze_res = client_a.post("/api/analyze", json={"text": sample_text})
    assert analyze_res.status_code == 200

    # Analyzing alone must NOT auto-save
    list_a1 = client_a.get("/api/history")
    assert {item["id"] for item in list_a1.json()["items"]} == initial_ids_a

    # Explicit save by Session A (even with an attempted spoofed session_id in body)
    save_payload = {
        "original_text": sample_text,
        "input_type": "pasted",
        "session_id": "spoofed-owner-id",
        "analysis": analyze_res.json(),
        "neutral_rewrite": None,
        "arguments": None,
        "fallacies": None,
    }
    save_res = client_a.post("/api/history", json=save_payload)
    assert save_res.status_code == 201
    record_id = save_res.json()["id"]

    # Session A lists & reopens
    list_a2 = client_a.get("/api/history")
    assert record_id in {item["id"] for item in list_a2.json()["items"]}
    reopen_a = client_a.get(f"/api/history/{record_id}")
    assert reopen_a.status_code == 200
    assert reopen_a.json()["original_text"] == sample_text

    # Independent Session B cannot see, reopen, or delete Session A's record
    list_b = client_b.get("/api/history")
    assert list_b.status_code == 200
    assert record_id not in {item["id"] for item in list_b.json()["items"]}
    assert client_b.get(f"/api/history/{record_id}").status_code == 403
    assert client_b.delete(f"/api/history/{record_id}").status_code == 403

    # Session A deletes and verifies removal
    del_a = client_a.delete(f"/api/history/{record_id}")
    assert del_a.status_code == 200
    assert del_a.json()["deleted"] is True
    assert client_a.get(f"/api/history/{record_id}").status_code == 404
