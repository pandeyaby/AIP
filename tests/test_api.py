"""FastAPI smoke tests (no network required)."""
from fastapi.testclient import TestClient

from app import app


client = TestClient(app)


def test_root_serves_dashboard():
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers.get("content-type", "")
    assert "AI Industrial Revolution" in res.text


def test_companies_summary():
    res = client.get("/api/companies/summary")
    assert res.status_code == 200
    data = res.json()
    assert data["total"] >= 100
    assert "by_sector" in data
    assert "core_ai" in data["by_sector"]
    assert "utilities" in data["by_sector"]


def test_openapi_docs():
    res = client.get("/docs")
    assert res.status_code == 200
    assert "text/html" in res.headers.get("content-type", "")
