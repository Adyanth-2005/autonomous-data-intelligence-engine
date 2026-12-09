"""REST API end to end: upload, profile, analytics endpoints, a real background analysis job streamed as Server-Sent
Events, guarded SQL, question answering, documents, the audit log and the error format."""
from __future__ import annotations

import asyncio
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

import dataintel.api as api
from conftest import N_CLEAN, SPIKE_DAY


def shop_csv() -> bytes:
    """120 days of a small shop: sales track visits, so every module has something to find."""
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=120, freq="D").strftime("%Y-%m-%d"),
                          "store": rng.choice(["Uptown", "Harbour"], 120), "visits": rng.integers(80, 120, 120)})
    frame["sales"] = (frame["visits"] * 3.0 + rng.normal(0, 5, 120)).round(2)
    return frame.to_csv(index=False).encode()


@pytest.fixture(scope="module")
def client(engine, report):  # `report` caches the retail analysis, so /analyze has a cached answer to return
    mp = pytest.MonkeyPatch()
    mp.setattr(api, "get_engine", lambda: engine)
    with TestClient(api.app) as c:
        yield c
    mp.undo()


@pytest.fixture(scope="module")
def shop(client) -> str:
    r = client.post("/datasets", files={"file": ("shop.csv", shop_csv(), "text/csv")}, data={"name": "shop"})
    assert r.status_code == 201, r.text
    return r.json()["dataset_id"]


def test_system_endpoints(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["profile"] == "offline" and h["llm_available"] is False and h["datasets"] >= 1
    assert client.get("/", follow_redirects=False).headers["location"] == "/docs"
    assert len(client.get("/agents").json()) == 8
    assert {"gpu", "models", "llm"} <= set(client.get("/system/gpu").json())


def test_upload_profile_and_preview(client, shop):
    again = client.post("/datasets", files={"file": ("shop.csv", shop_csv(), "text/csv")}, data={"name": "shop"})
    assert again.status_code == 201 and again.json()["cached"] is True and again.json()["dataset_id"] == shop
    assert shop in {d["dataset_id"] for d in client.get("/datasets").json()}
    info = client.get(f"/datasets/{shop}").json()
    assert info["has_report"] is False and "cleaning" in info
    prof = client.get(f"/datasets/{shop}/profile").json()
    assert prof["time_column"] == "date" and "sales" in prof["measures"]
    prev = client.get(f"/datasets/{shop}/preview", params={"rows": 3}).json()
    assert len(prev["rows"]) == 3 and prev["columns"][0] == "date"


def test_errors_are_json_with_the_right_status(client):
    missing = client.get("/datasets/nothing_here_12345678/profile")
    assert missing.status_code == 404 and missing.json()["error"] == "dataset_not_found"
    bad = client.post("/datasets", files={"file": ("x.bin", b"\x00\x01\x02\x03" * 100, "application/octet-stream")})
    assert bad.status_code in (415, 422) and bad.json()["error"] in ("unsupported_format", "ingestion_failed")
    assert client.get("/jobs/nope").status_code == 404
    assert client.post("/datasets/x/ask", json={"question": "?"}).status_code == 422  # too short
    req = Request({"type": "http", "method": "GET", "path": "/boom", "headers": [], "query_string": b"", "root_path": ""})
    resp = asyncio.run(api._unknown_error(req, RuntimeError("secret detail")))
    assert resp.status_code == 500 and json.loads(resp.body)["error"] == "internal_error"
    assert "secret" not in resp.body.decode()  # internals stay in the server log


def test_analytics_endpoints_cache_their_results(client, ds_id):
    first = client.get(f"/datasets/{ds_id}/quality").json()
    assert first["cached"] is False and first["report"]["score"] < 100 and first["facts"]
    assert client.get(f"/datasets/{ds_id}/quality").json()["cached"] is True
    kpis = client.get(f"/datasets/{ds_id}/kpis", params={"llm": False}).json()
    assert kpis["report"]["kpis"] and all("evidence" not in f for f in kpis["facts"].values())
    charts = client.get(f"/datasets/{ds_id}/visualizations").json()
    assert charts[0]["chart_type"] == "line"
    data = client.get(f"/datasets/{ds_id}/visualizations/0/data").json()
    assert data["rows"] and data["columns"]
    assert client.get(f"/datasets/{ds_id}/visualizations/99/data").status_code == 404


def test_forecast_anomaly_and_whatif_endpoints(client, ds_id):
    assert client.post(f"/datasets/{ds_id}/forecast", json={"measure": "region"}).status_code == 422
    fc = client.post(f"/datasets/{ds_id}/forecast", json={"horizon": 14, "use_chronos": False}).json()
    assert fc["result"]["horizon"] == 14 and fc["result"]["leaderboard"]
    an = client.post(f"/datasets/{ds_id}/anomalies", json={"z_threshold": 3.5}).json()
    assert SPIKE_DAY in {a["period"][:10] for a in an["result"]["time_anomalies"]}
    assert client.post(f"/datasets/{ds_id}/anomalies", json={"z_threshold": 1}).status_code == 422
    wi = client.post(f"/datasets/{ds_id}/whatif", json={"changes": [{"column": "unit_price", "pct": 10}]}).json()
    assert wi["result"]["method"] == "formula" and wi["result"]["target"] == "revenue"
    assert client.post(f"/datasets/{ds_id}/whatif", json={"changes": [{"column": "nope", "pct": 10}]}).status_code == 422


def test_cached_analysis_is_returned_without_a_job(client, ds_id, report):
    out = client.post(f"/datasets/{ds_id}/analyze", json={"no_llm": True}).json()
    assert out["cached"] is True and out["job_id"] is None and out["result"]["generated_at"] == report["generated_at"]
    assert client.get(f"/datasets/{ds_id}/report").json()["dataset_id"] == ds_id


def test_a_background_analysis_streams_its_progress(client, shop):
    assert client.get(f"/datasets/{shop}/report").status_code == 404
    started = client.post(f"/datasets/{shop}/analyze", json={"no_llm": True})
    assert started.status_code == 202 and started.json()["cached"] is False
    job_id = started.json()["job_id"]
    with client.stream("GET", f"/jobs/{job_id}/events") as stream:
        body = "".join(stream.iter_text())
    events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
    assert {"orchestrator", "forecast", "validation"} <= {e.get("agent") for e in events}
    assert "event: end" in body and events[-1]["status"] == "done"
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "done" and job["result"]["validation"]["failed"] == 0
    rep = client.get(f"/datasets/{shop}/report").json()
    fid = next(iter(rep["facts"]))
    assert client.get(f"/datasets/{shop}/facts/{fid}").json()["id"] == fid
    assert client.get(f"/datasets/{shop}/facts/F99999").status_code == 404


def test_sql_endpoints_are_guarded_and_audited(client, ds_id):
    ok = client.post(f"/datasets/{ds_id}/sql", json={"question": "total revenue by region"}).json()
    assert ok["status"] == "ok" and ok["row_count"] == 4 and len(ok["facts"]) == 4
    refused = client.post(f"/datasets/{ds_id}/sql", json={"question": "drop the table"}).json()
    assert refused["status"] == "refused"
    raw = client.post(f"/datasets/{ds_id}/sql/raw", json={"sql": "SELECT COUNT(*) AS n FROM retail_orders"}).json()
    assert raw["rows"] == [[N_CLEAN]] and raw["row_count"] == 1 and "LIMIT" in raw["sql"].upper()
    for sql in ("DROP TABLE retail_orders", "SELECT * FROM retail_orders__raw", "SELECT * FROM read_csv('x.csv')"):
        r = client.post(f"/datasets/{ds_id}/sql/raw", json={"sql": sql})
        assert r.status_code == 403 and r.json()["error"] == "sql_rejected", sql
    audit = client.get(f"/datasets/{ds_id}/audit").json()
    assert {"ok", "refused"} <= {a["status"] for a in audit} and all(a["dataset"] == ds_id for a in audit)


def test_ask_search_and_documents(client, ds_id, shop):
    ans = client.post(f"/datasets/{ds_id}/ask", json={"question": "total revenue by region"}).json()
    assert ans["route"] == "sql" and ans["sql"]["status"] == "ok"
    assert client.post(f"/datasets/{ds_id}/ask", json={"question": "revenue", "route": "bogus"}).status_code == 422
    hits = client.post(f"/datasets/{ds_id}/rag/search", json={"query": f"anomaly on {SPIKE_DAY}", "k": 3}).json()
    assert len(hits["hits"]) == 3 and hits["mode"] == "hybrid_rerank"
    doc = client.post(f"/datasets/{shop}/documents", files={"file": ("notes.txt", b"Harbour store opened in 2019.")})
    assert doc.status_code == 201 and doc.json()["documents"] == 1
    assert client.post(f"/datasets/{shop}/documents", files={"file": ("e.txt", b"   ")}).status_code == 422
