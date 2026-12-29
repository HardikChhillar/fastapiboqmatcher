"""Main features, with the OpenAI call replaced by a stub. No network and no paid calls."""
import io
import os
import pathlib
import shutil
import types

import pandas as pd
import pytest

APP = pathlib.Path(__file__).resolve().parents[1] / "rate-matching-system"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    work = tmp_path_factory.mktemp("app") / "backend"
    shutil.copytree(APP / "frontend", work.parent / "frontend")
    shutil.copytree(APP / "backend", work)  # the app rewrites dataset.csv, so use a copy
    old = os.getcwd()
    os.chdir(work)
    import sys
    sys.path.insert(0, str(work))
    import main
    import server
    from fastapi.testclient import TestClient
    pd.DataFrame([{"description": "Brick work in cement mortar 1:6", "unit": "sqm", "rate": 1076.0}]).to_csv("dataset.csv", index=False)
    with TestClient(server.app) as c:
        yield c, main
    os.chdir(old)


def xlsx(rows):
    buf = io.BytesIO()
    pd.DataFrame(rows).to_excel(buf, index=False)
    return {"file": ("boq.xlsx", buf.getvalue())}


def stub_llm(main, monkeypatch, answer="1"):
    reply = types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=answer))])
    monkeypatch.setattr(main.openai, "api_key", "test-key")
    monkeypatch.setattr(main.openai.chat.completions, "create", lambda **kw: reply)
    main.matching_cache.clear()


def price(c, row):
    r = c.post("/query-rate/", files=xlsx([row]))
    assert r.status_code == 200, r.text
    return pd.read_excel(io.BytesIO(r.content)).iloc[0]


def test_fills_the_matched_rate(client, monkeypatch):
    c, main = client
    stub_llm(main, monkeypatch)
    assert price(c, {"description": "Brickwork in 1:6 cement mortar", "unit": "sqm"})["rate"] == 1076.0


def test_converts_square_metre_rate_to_square_foot(client, monkeypatch):
    c, main = client
    stub_llm(main, monkeypatch)
    assert price(c, {"description": "Brick work in cement mortar", "unit": "sft"})["rate"] == pytest.approx(1076 / 10.7639)


def test_unknown_unit_leaves_rate_blank(client, monkeypatch):
    c, main = client
    stub_llm(main, monkeypatch)
    row = price(c, {"description": "Brick work in cement mortar", "unit": "litre"})
    assert pd.isna(row["rate"]) and "rate not filled" in row["matched_description"]


def test_missing_key_is_a_clear_error(client, monkeypatch):
    c, main = client
    monkeypatch.setattr(main.openai, "api_key", None)
    r = c.post("/query-rate/", files=xlsx([{"description": "x", "unit": "sqm"}]))
    assert r.status_code == 503 and "OPENAI_API_KEY" in r.json()["detail"]


@pytest.mark.parametrize("files", [{"file": ("a.csv", b"a,b\n")}, {"file": ("a.xlsx", b"")}, None])
def test_bad_or_empty_upload_is_rejected(client, monkeypatch, files):
    c, main = client
    monkeypatch.setattr(main.openai, "api_key", "test-key")
    r = c.post("/query-rate/", files=files)
    assert 400 <= r.status_code < 500 or "Error processing query" in r.json()["detail"]


def test_wrong_columns_are_a_400(client, monkeypatch):
    c, main = client
    monkeypatch.setattr(main.openai, "api_key", "test-key")
    r = c.post("/query-rate/", files=xlsx([{"hello": 1}]))
    assert r.status_code == 400 and "columns" in r.json()["detail"]


def test_web_page_and_every_route_it_calls(client):
    c, _ = client
    assert "<html" in c.get("/").text.lower()
    for path in ("/dataset-info/", "/dataset-entries/", "/match-logs/"):
        assert c.get(path).status_code == 200, path


@pytest.mark.parametrize("from_unit,to_unit,expected", [
    ("sqm", "sft", 100 / 10.7639), ("Sqmtr", "sft", 100 / 10.7639), ("sft", "sqm", 100 * 10.7639),
    ("rmt", "rft", 30.48), ("cum", "cft", 100 / 35.3147), ("sqm", "cum", None),
])
def test_unit_conversion(client, from_unit, to_unit, expected):
    _, main = client
    got = main.function2_convert_rate_by_unit(100.0, from_unit, to_unit)
    assert got is None if expected is None else got == pytest.approx(expected)
