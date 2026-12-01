"""The console reads a layer link in words (the cross-layer experiments of 2026-11-04, X-7, X-9, X-14): a condition and a
metric in the words every reading uses, not the column's name; one effect found under several conditions as one row with
its variants; the «no layer nearby» mirror of a finding marked as its complement; the bands of a layer in the concept's
words; a zoned value read as relative to its zone; the drivers in Ukrainian; a run insight asked in its own words; the
layer's points beside a focused insight."""

from __future__ import annotations

from conftest import make_config, make_engine, toy_insight
from fastapi.testclient import TestClient
from test_crosstype import RES, cross_run, planted, upload_file
from test_multilingual_retrieval import toy_graph
from test_scope_words import geo_pattern

from graph_query_engine.graph import insight_reading
from graph_query_engine.question import parse_query
from insight_contracts import Condition, PhenomenonThresholds, Shift, wording
from insight_contracts.graph import dataset_node_id
from insight_graph_service.core import geo_views, uploads
from insight_graph_service.server.app import create_app
from insight_graph_service.server.views import variant_groups


def run_of(tmp_path):
    target, context = planted(tmp_path)
    engine = make_engine(make_config(tmp_path / "ws", context_permutations=19))
    client = TestClient(create_app(engine))
    a = upload_file(client, "target.csv", target, f"lat,lon@{RES}")["upload_id"]
    b = upload_file(client, "schools.csv", context, "lat,lon", layer="true")["upload_id"]
    return engine, client, engine.ws.load_batch(cross_run(client, a, b).json()["batch_id"])


def test_a_runs_insights_carry_their_conditions_and_metric_in_words(tmp_path):
    """``GET /api/graph``: a Pattern node holds ``words`` (its conditions as the drawer reads them) and ``metric_words``,
    so the table and its chips never print a column's name; the batch card's dimensions come in words too, and a
    run's disk (the default here: no ring asked)."""
    engine, client, run = run_of(tmp_path)
    with client:
        nodes = [n["data"] for n in client.get("/api/graph").json()["nodes"] if n["data"].get("dataset") == run["dataset_id"]]
        listed = next(x for x in client.get("/api/batches").json() if x["batch_id"] == run["batch_id"])
    assert nodes and all(d["words"] and d["metric_words"] for d in nodes)
    assert not any("_band" in w or "context_" in w for d in nodes for w in d["words"])
    assert any("schools" in w for d in nodes for w in d["words"])  # the layer named by its file, not by its column
    words = listed["dimension_words"]
    assert words["context_schools_band"] and "_" not in words["context_schools_band"]
    assert listed["disk_words"] == wording.disk_words(1)


def test_one_effect_under_several_conditions_is_one_row_and_a_mirror_is_its_complement():
    """Within a run, insights of one metric and one direction whose places nest or overlap by half are one effect: the
    strongest leads, the others are its variants; an insight on «none nearby» shifting a metric the other way than a
    leader on a band of the layer is that leader's complement. Another direction, or no shared place, stays apart."""
    items = [  # (id, target, rises, the layer's band, weight)
        ("a", "count_x", True, "q1", 0.8),
        ("b", "count_x", True, "q2", 0.6),
        ("c", "count_x", True, "q1", 0.5),
        ("g", "count_x", False, "q1", 0.6),  # the other direction: its own row
        ("f", "count_x", True, "q3", 0.3),  # no shared place: its own row
        ("e", "share_y", True, "q1", 0.7),
        ("d", "share_y", False, "none nearby", 0.4),  # the mirror of e
    ]
    linked = [("a", "b"), ("b", "c"), ("a", "g")]
    groups = variant_groups(items, linked)
    assert groups == {"b": {"variant_of": "a"}, "c": {"variant_of": "a"}, "d": {"complement_of": "e"}}


def test_a_layers_bands_and_a_zoned_value_read_in_the_concepts_words():
    """A context band reads *немає / мало / нижче середнього / вище середнього / найбільше* over its disk (its top band
    *найбільше* whatever the number of bands); a zoned value is read against its zone, not as a count."""
    band = "context_bars_band"
    four, three = {band: 5}, {band: 4}  # the Dimension's cardinality: the positive bands and «none nearby»
    read = lambda value, bands: wording.condition_words(Condition(band, value), {}, True, bands, 0)  # noqa: E731
    assert [read(v, four) for v in ("q1", "q2", "q3", "q4")] == [
        "кількість bars у самій комірці: мало",
        "кількість bars у самій комірці: нижче середнього",
        "кількість bars у самій комірці: вище середнього",
        "кількість bars у самій комірці: найбільше",
    ]
    assert read("q3", three).endswith(": найбільше") and read("none nearby", four) == "немає bars у самій комірці"
    zoned = toy_insight([(band, "q2")], [Shift("count_crime_a", 0.6, 0.29, 0.0, 0.4)], provenance={"spatial": {"baseline": "zone", "resolution": 9}})
    what = wording.reading(zoned, PhenomenonThresholds())["what"]
    assert "відносно своєї зони" in what and "медіана" not in what


def test_the_drivers_read_in_ukrainian():
    """The EDA's drivers (stored English, embedded and signed) are read in words: a categorical the cohort leans to, a
    hidden shift of another metric."""
    assert wording.driver_words("[district_mode] heavily skewed to 'district 16' (JS: 0.52)", {}, True) == "district: переважає «district 16»"
    assert wording.driver_words("[load_median] hidden shift (+2.1 robust sigma)", {}, True).endswith("прихований зсув +2.1 sd")
    assert wording.driver_words("anything else", {}, True) == "anything else"


def test_a_layer_band_shared_with_another_column_binds_only_in_the_insights_words():
    """A band value is held by every band column: asked by its values alone («… для q3 no cluster q2») the layer's band
    and the neighbours' band bind any column; asked as *Запитати граф про це* asks it now (``askAbout``, chat.js: «… там,
    де <its reading's where>») each binds to its own column."""
    scope = ["context_shops_band=q3", "lisa_points=no cluster", "neighbours_points_band=q2"]
    graph = toy_graph([geo_pattern("P8", scope), geo_pattern("P9", ["context_shops_band=q2", "neighbours_points_band=q3"])])
    where = insight_reading(graph, "P8", PhenomenonThresholds())["where"]
    assert {("*", "q3"), ("*", "q2")} <= set(parse_query("Розкажи про margin для q3 no cluster q2", graph).conditions)
    assert set(parse_query(f"Розкажи про margin там, де {where}", graph).conditions) == {tuple(c.split("=", 1)) for c in scope}


def test_a_run_insight_asked_in_its_own_words_keeps_its_scope_and_seeds_the_search(tmp_path):
    """A run's insight asked as *Запитати граф про це* asks it, with its cells as the zone: the question holds each of its
    conditions, the layer's band included, bound to its column, and the search still seeds it."""
    engine, client, run = run_of(tmp_path)
    found = [p["id"] for p in engine.ws.patterns() if p["dataset_id"] == run["dataset_id"]]
    assert found
    with client:
        graph = engine.graph()
        for pid in found:
            node = client.get(f"/api/nodes/{pid}").json()
            props = node["node"]["props"]
            question = f"Розкажи про {props['target'].replace('_', ' ')} там, де {node['reading']['where']}"  # askAbout's words
            parsed = parse_query(question, graph)
            exact = {(c["attribute"], c["value"]) for c in props["conditions"]}
            assert any(a.startswith("context_") for a, _ in exact)  # a layer's band among them
            assert exact <= set(parsed.conditions), (question, parsed.conditions)  # a count_<c>_<v> target may add <c>=<v>
            assert not [v for a, v in parsed.conditions if a == "*" and v in {v for _, v in exact}]
            cells = client.get(f"/api/geo/{run['dataset_id']}/patterns/{pid}").json()["cells"]
            items = client.post("/api/search", json={"question": question, "cells": cells}).json()["view"]["evidence"]["items"]
            assert (items[0]["pattern_id"], items[0]["role"]) == (pid, "seed")


def test_a_focused_run_insight_brings_its_layers_points(tmp_path, monkeypatch):
    """``GET /api/geo/{ds}/patterns/{pid}`` of a run's insight holds its layer's points in and around its cells, so the
    map draws the two layers side by side — the same through the run's own dataset and through its base level's, whose
    map draws the run's insights while no row of the rail is picked; an insight of the base's own holds none. Past
    ``LAYER_POINTS_MAX`` they are thinned evenly, every k-th of all of them in file order, ``n_points`` counting all."""
    engine, client, run = run_of(tmp_path)
    found = [p["id"] for p in engine.ws.patterns() if p["dataset_id"] == run["dataset_id"]]
    level = [r for r in engine.ws.list_batches() if r["upload_id"] == run["upload_id"] and "cross" not in r and r.get("level") == run["level"]]
    base = level[0]["dataset_id"]
    own = next(p["id"] for p in engine.ws.patterns() if p["dataset_id"] == base)
    with client:
        drawn = [client.get(f"/api/geo/{ds}/patterns/{found[0]}").json()["layer_points"] for ds in (run["dataset_id"], base)]
        assert drawn[0] == drawn[1]  # whichever map draws it
        (layer,) = drawn[0]
        assert layer["name"] == "schools" and len(layer["points"]) == layer["n_points"] > 2 and all(len(p) == 2 for p in layer["points"])
        assert client.get(f"/api/geo/{base}/patterns/{own}").json()["layer_points"] == []
        monkeypatch.setattr(geo_views, "LAYER_POINTS_MAX", layer["n_points"] // 2)
        (thin,) = client.get(f"/api/geo/{base}/patterns/{found[0]}").json()["layer_points"]
    step = -(-layer["n_points"] // geo_views.LAYER_POINTS_MAX)  # ceil: every k-th, the first and the last stretch of the file alike
    assert thin["n_points"] == layer["n_points"] and thin["points"] == layer["points"][::step]
    assert len(thin["points"]) <= geo_views.LAYER_POINTS_MAX


def test_a_run_that_names_no_disk_reads_as_the_cell_and_its_six_neighbours(tmp_path):
    """A run's record without ``context_ring`` was counted over ring 1, the disk a dataset id names none for
    (``dataset_fingerprint``): the batch list, the insight's card, its layer points, the layer's table for ADS and a
    re-check's reading take it so, one such record never failing the list; a recorded ring reads as recorded."""
    engine, client, run = run_of(tmp_path)
    found = [p["id"] for p in engine.ws.patterns() if p["dataset_id"] == run["dataset_id"]]
    bare = {k: v for k, v in run.items() if k != "context_ring"}
    engine.ws._batches[run["batch_id"]] = bare  # replaced whole, as a save replaces a record
    del engine.graph().nodes[dataset_node_id(run["dataset_id"])]["props"]["context_ring"]
    with client:
        rows = client.get("/api/batches").json()
        card = client.get(f"/api/nodes/{found[0]}").json()
        drawn = client.get(f"/api/geo/{run['dataset_id']}/patterns/{found[0]}").json()["layer_points"]
        table = engine.maps().table_rows(run["dataset_id"], layer="schools")[1]
        engine.ws._batches[run["batch_id"]] = bare | {"context_ring": 0}
        alone = next(x for x in client.get("/api/batches").json() if x["batch_id"] == run["batch_id"])
    assert len(rows) == len(engine.ws.list_batches())  # every row, the bare run's among them
    assert next(x for x in rows if x["batch_id"] == run["batch_id"])["disk_words"] == wording.disk_words(1)
    assert card["link"]["disk"] == wording.disk_words(1) and drawn and drawn[0]["n_points"] > 0 and table["ring"] == 1
    assert uploads.reading(bare)["context_ring"] == 1 and alone["disk_words"] == wording.disk_words(0)
