"""The shipped datasets the console offers in its list (docs/10_verification.md §10.2): the files are the pinned tables
of ``scripts/demo_datasets.py``, each readable with its options, and one uploads by its key."""

from __future__ import annotations

import csv
import hashlib

import pandas as pd
import pytest
from conftest import wait_batch
from fastapi.testclient import TestClient

from insight_graph_service.core import uploads
from insight_graph_service.core.demo import DEMO_DIR, demo_datasets
from insight_graph_service.server.app import create_app
from subgroup_miner.ingestion import read_rows
from subgroup_miner.temporal import resolve_time_column


def test_every_shipped_dataset_is_its_pinned_file_and_names_columns_it_has():
    shipped = demo_datasets()
    assert len({d["key"] for d in shipped}) == len({d["file"] for d in shipped}) == len(shipped) >= 11
    assert {d["key"] for d in shipped} >= {"retail_synthetic", "california_housing", "sf_fire_calibration", "sf_fire_holdout_a", "sf_fire_holdout_b"}
    for d in shipped:
        path = DEMO_DIR / d["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == d["sha256"] and path.stat().st_size == d["bytes"] < 30 * 2**20, d["key"]
        with path.open(encoding="utf-8", newline="") as f:
            header, rows = next(csv.reader(f)), sum(1 for _ in f)
        assert rows == d["rows"] and d["title"] and d["description"] and d["license"] and d["source"], d["key"]
        options = d["options"]
        assert options.get("time") is None or options["time"] in header, d["key"]
        locator = options.get("geo", "").partition("@")[0]
        assert locator in ("", "auto") or set(locator.split(",")) <= set(header), d["key"]
        assert len(options.get("source", "")) <= 120  # the form's field
    assert (DEMO_DIR / "SOURCES.md").read_text(encoding="utf-8").count("## ") == len(shipped)


def test_time_auto_picks_every_shipped_datasets_declared_time_column(engine):
    """The shipped manifests name their time columns by hand: ``time=auto`` picks the same one from the values alone, a
    dataset without one gets none, and no look-alike column (a weekday, an hour band, a month) is ever picked; a
    context-only set is read as a layer is, by its values alone (``uploads.store_layer``)."""
    for d in demo_datasets():
        options, rows = d["options"], read_rows(DEMO_DIR / d["file"], d["options"].get("where"))
        if d.get("context_only"):
            picked = resolve_time_column(rows)["chosen"]
        else:
            locator = options.get("geo", "").partition("@")[0] or None
            picked = uploads.resolve_time(
                rows, "auto", "auto", options.get("tz"), engine.settings, locator=locator, table=bool(options.get("table"))
            )[0]
        assert picked == options.get("time"), d["key"]


def test_a_shipped_dataset_uploads_by_its_key_with_the_forms_options(engine):
    with TestClient(create_app(engine)) as client:
        listed = client.get("/api/demo/datasets").json()
        assert [d["key"] for d in listed] == [d["key"] for d in demo_datasets()]
        accepted = client.post("/api/upload", data={"demo": "retail_synthetic", "bins": "", "categories": "", "source": "SIG"})
        assert accepted.status_code == 202 and (accepted.json()["filename"], accepted.json()["source"]) == ("retail_synthetic.csv", "SIG")
        wait_batch(client, accepted.json()["batch_id"], timeout=300)
        with (DEMO_DIR / "retail_synthetic.csv").open("rb") as f:
            both = client.post("/api/upload", files={"file": ("x.csv", f, "text/csv")}, data={"demo": "retail_synthetic"})
        neither, unknown = client.post("/api/upload", data={"bins": ""}), client.post("/api/upload", data={"demo": "../etc"})
    assert both.status_code == neither.status_code == unknown.status_code == 400


def test_a_shipped_point_table_without_a_number_of_its_own_asks_for_no_table_level():
    """The form ticks the base table level unless the manifest says ``"table": false``; a table of events whose only
    numbers are its coordinates (the Chicago crimes) has nothing to measure without cells (``no_numeric_targets``)."""
    for d in demo_datasets():
        options = d["options"]
        if d.get("context_only") or not options.get("geo") or options.get("table") is False:
            continue
        locator = options["geo"].partition("@")[0].split(",")
        frame = pd.read_csv(DEMO_DIR / d["file"], nrows=2000)
        assert [c for c in frame.select_dtypes("number") if c not in locator], d["key"]


@pytest.mark.parametrize("key", ["chicago_crimes", "chicago_crimes_2024", "california_housing"])
def test_a_shipped_dataset_read_as_the_form_fills_it_leaves_no_level_failed(engine, key):
    """Picked from the list and sent as the form fills it — its manifest options, the base level ticked unless the
    manifest says ``"table": false`` — every level of a shipped dataset is READY: the defaults are valid. The sets whose
    base level needs its manifest's care: the crimes, whose only numbers are their coordinates (no table level; the
    police district gives the cells a dimension of their own), and the housing, whose cells' band names a cell column
    (``median_income_median``), so its table level has a band of its own (``median_income``)."""
    entry = next(d for d in demo_datasets() if d["key"] == key)
    options = entry["options"]
    form = {k: str(v) for k, v in options.items() if k != "table"}
    form |= {"grid": "auto"} if options.get("time") else {}  # a grid only with a time column
    form |= {"table": "true"} if options.get("geo") and options.get("table") is not False else {}  # the box as the form ticks it
    with TestClient(create_app(engine)) as client:
        accepted = client.post("/api/upload", data={"demo": key, **form})
        assert accepted.status_code == 202, accepted.text
        records = [wait_batch(client, b, timeout=600) for b in accepted.json()["levels"].values()]
    assert [(r["level"], r["status"]) for r in records if r["status"] != "READY"] == []
    assert any(r["level"] == "table" for r in records) == (options.get("table") is not False)  # a table level exactly when asked
