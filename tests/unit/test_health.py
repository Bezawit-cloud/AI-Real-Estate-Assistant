from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_returns_ok():
    response = client.get("/health")

    assert response.status_code == 200
    # Keep the contract exact: monitors only need a stable, cheap signal.
    assert response.json() == {"status": "ok"}
