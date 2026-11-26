from fastapi.testclient import TestClient
from app.main import app
from app.evaluate import run_benchmark

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["tables_indexed"] >= 12

def test_table_yoy_calculation():
    r = client.post("/api/v1/vision/query-table", json={
        "query": "What was Data Center revenue in FY2026 and YoY growth from FY2025?"
    })
    assert r.status_code == 200
    data = r.json()
    assert data["extracted_cells"]["FY2026"] == 168400
    assert data["computed_yoy_growth_pct"] == 46.2

def test_finqa_benchmark():
    report = run_benchmark()
    assert report["exact_cell_and_math_accuracy"] == 100.0
