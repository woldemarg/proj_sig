"""End-to-end: upload -> discover -> validate -> embed -> ontology -> graph -> query -> evidence -> answer (docs/09_operations.md)."""

from __future__ import annotations

from typing import Any

import pytest
from conftest import FakeLLM, ask, make_config, make_engine
from fastapi.testclient import TestClient

from insight_graph_service.server.app import create_app

QUESTION = "Why is margin lower for phones in the US?"
EROSION_ANALOGUES = {
    "category=tablets AND region=APAC",
    "category=tablets AND channel=retail AND region=EU",
    "category=tablets AND channel=retail AND region=APAC",
    "category=tablets AND channel=retail",
}


def _check_pipeline_record(engine):
    rec = next(b for b in engine.ws.list_batches() if b["status"] == "READY")
    m = rec["metrics"]
    assert m["input_rows"] == 5000 and 0 < m["candidate_patterns"] <= m["search_space"]
    assert m["validated_insights"] >= 15 and m["attractors_total"] >= 3
    assert set(rec["stage_times"]) >= {
        "UPLOADED",
        "VALIDATING",
        "PROFILING",
        "DISCOVERING",
        "VALIDATING_INSIGHTS",
        "EMBEDDING",
        "UPDATING_ONTOLOGY",
        "BUILDING_GRAPH",
        "PERSISTING",
        "READY",
    }
    for key in ("orphan_rate", "activation_count", "avg_attractor_degree", "graph_edges", "processing_duration_s", "avg_insight_support"):
        assert key in m


def _check_grounded_answer(engine):
    llm = FakeLLM()
    qa = ask(engine, QUESTION, llm)
    assert qa.answer_mode == "llm" and qa.citations["grounded"]
    assert qa.citations["cited"] and not qa.citations["unknown"]
    items = qa.view["evidence"]["items"]
    assert items[0]["role"] == "seed" and items[0]["scope"] == ["category=phones", "region=US"]
    for it in items:  # provenance down to dataset, batch, pattern, statistics and graph path
        assert it["provenance"]["dataset_id"] and it["provenance"]["batch_id"] and it["provenance"]["expression"]
        assert "support" in it["statistics"] and "shifts" in it["statistics"]
    cross = [it for it in items if it["transversal_only"]]
    assert cross, "expected scope-disjoint analogues reached through latent anchors"
    for it in cross:
        assert [s["edge_type"] for s in it["path"]][:1] == ["ACTIVATES"]
        assert any(s["target"].startswith("A-") for s in it["path"])
    assert {" AND ".join(sorted(it["scope"])) for it in cross} & EROSION_ANALOGUES
    h = qa.view["highlight"]
    assert h["seeds"] and h["anchors"] and h["edges"] and set(h["evidence"]) <= set(h["traversed"])
    assert "Джерела:" in qa.provenance_footer and items[0]["pattern_id"] in qa.provenance_footer
    prompt = llm.prompts[-1]
    assert "EVIDENCE (statistical findings computed from the uploaded data" in prompt and "verified" not in prompt and "[P1]" in prompt
    assert prompt.isascii()  # no byte-fallback symbols reach the LLM (docs/07_question_answering.md §7.4)
    return qa


def test_e2e_hashing_embedder(hashed_engine):
    _check_pipeline_record(hashed_engine)
    _check_grounded_answer(hashed_engine)


@pytest.mark.model
def test_e2e_local_embedding_model(model_engine):
    _check_pipeline_record(model_engine)
    qa = _check_grounded_answer(model_engine)
    assert qa.view["evidence"]["attractors"][0]["label"].startswith("discount ↑")


@pytest.mark.model
def test_hypothesis_apparatus(model_engine):
    from experiment import run_experiment

    res = run_experiment(model_engine, k=3)
    s = res["summary"]
    assert res["cases"] >= 5
    assert s["transversal"]["mrr"] > s["text_nn"]["mrr"] and s["transversal"]["mrr"] > s["structural"]["mrr"]
    assert s["transversal"]["recall"] > s["text_nn"]["recall"]


def test_attractor_benchmark_apparatus(engine, tmp_path):
    from attractor_benchmark import analyse, build_cases, generate, holm, rank_cases

    frame, truth = generate(1)
    assert len(truth) == 3 and all(len(scopes) == 3 for scopes in truth.values())  # three mechanisms, three disjoint scopes each
    assert all(not (set(a.items()) & set(b.items())) for scopes in truth.values() for a in scopes for b in scopes if a is not b)
    csv = tmp_path / "planted.csv"
    frame.to_csv(csv, index=False)
    record = engine.ingest_file(csv)
    assert record["status"] == "READY", record.get("error")
    cases = build_cases(engine, {record["batch_id"]: truth}, {record["batch_id"]: 1})
    assert cases and all(c.analogues and c.dataset == 1 for c in cases)
    rows = rank_cases(engine, cases, k=3, seed=1)
    rankers = ("transversal", "static", "random", "vector_nn", "text_nn", "weight_only")
    assert all(0.0 <= row[m][key] <= 1.0 for row in rows for m in rankers for key in ("recall", "precision", "mrr", "reached"))
    assert all(row[m]["reached"] == 1.0 for row in rows for m in ("vector_nn", "text_nn", "weight_only"))  # they rank every pattern
    result = analyse(rows, 3)
    assert result["cases"] == len(rows) and set(result["comparisons"]) == set(rankers[1:])
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06]) and holm([0.6, 0.5]) == [1.0, 1.0]


def test_temporal_benchmark_apparatus(cfg, engine, tmp_path):
    from temporal_benchmark import FLASH, PLANTED, analyse, cohort, generate, mine, parity, score_planted, wilson

    frame = generate(1, rows=8000, days=35, spike=True)  # five weeks of the planted upload
    assert {"when", "pulse", *(c for scope, _ in PLANTED.values() for c in scope)} <= set(frame.columns)
    csv = tmp_path / "events.csv"
    frame.to_csv(csv, index=False, lineterminator="\n")
    kept, trajectories, bins = mine(csv, cfg)
    assert [b["period"] for b in bins] == ["2031-W10", "2031-W11", "2031-W12", "2031-W13", "2031-W14"]
    assert kept and all(trajectories[i.id]["of"] == 5 for i in kept)
    with csv.open("rb") as f:  # the engine mode: the graph service's trajectories are the library's
        (record,) = [engine.process(r["batch_id"]) for r in engine.upload(csv.name, f, time="when", grid="week")]
    served = engine.ws.load_graph()["trajectories"]
    assert record["status"] == "READY" and len(served) == len(kept) and parity(trajectories, served) == []
    first = kept[0].id
    assert parity(trajectories, {**served, first: {**served[first], "smoothed": {}}}) == [first]  # any field, not only the trend
    assert parity(trajectories, {k: v for k, v in served.items() if k != first}) == [first]  # a pattern on one side only
    scores = score_planted(kept, trajectories)
    assert scores["S1"]["trend"] == "flat" and scores["S2"]["trend"] == "rising" and not scores["S1"]["events"]
    assert cohort(kept, *FLASH) is None and "flash" in generate(2, rows=500, flash=(5, 3.0)).columns
    rows = [{"kind": "planted", "seconds": 1.0, "planted": scores}, {"kind": "stationary", "events": 0, "patterns": 3}]
    served_row = {"kind": "engine", "status": "READY", "patterns": 4, "differing": [], "stages": {"discover_s": 2.0}}
    summary = analyse([*rows, {"kind": "flash", "flash": [5, 3.0], "found": True, "evented": False}, served_row])
    assert summary["engine"] == {"uploads": 1, "identical": 1, "patterns": 4, "stages": {"discover_s": 2.0}}
    assert summary["S1"]["as_expected"] == 1.0 and summary["S5"]["with_false_event"] == 0 and summary["S7"] == {"5x3": {"found": 1.0, "evented": 0.0}}
    assert wilson(0, 100) == pytest.approx((0.0, 0.037), abs=1e-3)


def test_temporal_ab_apparatus():
    from temporal_ab import classify, compare, planted, window_only

    plain = [("channel=online", "segment=C"), ("segment=B",)]
    assert classify(("channel=online", "segment=C", "tier=t1"), plain) == "nested"  # a specialisation of a plain scope
    assert classify(("segment=B", "tier=t2"), plain) == "nested"
    assert classify(("channel=online", "tier=t2"), plain) == "overlapping"
    assert classify(("tier=t3",), plain) == "new"
    assert planted(("channel=online", "segment=C", "tier=t1")) == "narrows S2" and planted(("segment=C",)) == "widens S2"
    assert (
        planted(("channel=online", "segment=D")) == "holds part of S3" and planted(("channel=online", "region_type=rural")) == "holds part of S2, S3"
    )
    assert planted(("channel=partner", "segment=A")) == planted(("channel=partner", "region_type=suburban", "segment=C")) == "none"  # no planted row
    timed = {"scopes": [["tier=t3"], ["segment=B"]], "targets": {"tier=t3": ["value"]}}
    rows = [{"seed": s, "plain": {"scopes": [list(p) for p in plain]}, "timed": timed} for s in (1, 2)]
    rows.append({"seed": 3, "plain": {"scopes": [["tier=t3", "segment=B"]]}, "timed": timed})  # the same scope nested on seed 3
    assert window_only(rows) == [
        ("nested", "segment=B", [3], "", "widens S1"),
        ("nested", "tier=t3", [3], "value", "holds part of S1, S2, S3, S4"),
        ("new", "tier=t3", [1, 2], "value", "holds part of S1, S2, S3, S4"),
    ]
    measure = {"patterns": 4.0, "plain_patterns": 2.0, "edges": 9.0, "temporal_edges": 1.0, "journal_rows": 4.0, "seconds": 1.0}
    measure |= {"discover_seconds": 0.5, "anchors": 2.0, "plain_anchors": 1.0, "patterns_per_anchor": 2.0, "plain_recall": 1.0}
    chain: dict[str, Any] = {"summary": {**measure, "seeds": [1], "window_only": {"nested": 2.0}}, "per_seed": [{**rows[0], "file_sha256": "f"}]}
    event: dict[str, Any] = {
        "summary": {**measure, "seeds": [1], "window_only": {}},
        "per_seed": [{**rows[0], "timed": rows[0]["plain"], "file_sha256": "f"}],
    }
    table = compare(chain, event)
    assert (
        "| window-only, nested | 2.00 | 0.00 |" in table and "new         tier=t3  (seeds [1]; target value; holds part of S1, S2, S3, S4)" in table
    )
    assert "window-only scopes of the event model: 0, admitted 0 times" in table
    with pytest.raises(SystemExit, match="same files"):
        compare(chain, {**event, "per_seed": [{**event["per_seed"][0], "file_sha256": "other"}]})


def test_geo_benchmark_apparatus(engine, tmp_path):
    import h3
    import numpy as np
    import pandas as pd
    from conftest import geo_frame
    from geo_benchmark import BROAD, FINE, REGION, SIZE_BOX, generate, run_scenario
    from perf_benchmark import CALIFORNIA, EPOCH

    scenario = generate("S-regional", 1)
    (upload,) = scenario.uploads
    assert upload.frame.equals(generate("S-regional", 1).uploads[0].frame)  # the same seed writes the same file
    planted = upload.frame[np.logical_or.reduce(list(upload.parts.values()))]
    cells = {h3.latlng_to_cell(a, b, FINE) for a, b in zip(planted["lat"], planted["lon"], strict=True)}
    assert len(cells) == 3 * 37 and {h3.cell_to_parent(c, REGION) for c in cells} == {scenario.truth["region"]}  # three foci, one region
    for frame in (upload.frame, geo_frame().rename(columns={"latitude": "lat", "longitude": "lon"})):  # one territory, one epoch
        assert frame["lat"].between(CALIFORNIA[0], CALIFORNIA[2]).all() and frame["lon"].between(CALIFORNIA[1], CALIFORNIA[3]).all()
        assert (pd.to_datetime(frame["when"]) - pd.Timestamp(EPOCH)).dt.days.between(0, 30).all()
    for lat0, lon0, dlat, dlon in (BROAD, SIZE_BOX):  # the other scenarios' boxes; the focus scenarios share S-regional's area
        assert CALIFORNIA[0] <= lat0 and lat0 + dlat <= CALIFORNIA[2] and CALIFORNIA[1] <= lon0 and lon0 + dlon <= CALIFORNIA[3]
    result = run_scenario(scenario, tmp_path, engine, k=5)
    found = result["files"][0]["found"]
    assert len({f["pattern"] for f in found.values()}) == 3 and all(f["coverage"] >= 0.9 for f in found.values())  # one insight per focus
    assert result["recall"]["cases"] == 3 and 0.0 <= result["recall"]["recall"] <= 1.0
    assert result["cross_coloc"] == 0 and result["prompt_chars"] > 0


def test_geo_coverage_apparatus(engine, tmp_path):
    """The geo coverage measurement (docs/10_verification.md §10.4) on ``geo_frame`` with rows that have no point: every
    group gets the three coverages and the four rules on each region level; C_members is 1 for an insight of located rows
    and 0 for one of rows without a point; an insight of the whole map has lift 1 in every region. On two regions of 60
    and 40 events, each rule links what its formula says, and k50 / k80 count the regions holding half and 80 %."""
    import numpy as np
    import pandas as pd
    from conftest import geo_frame
    from geo_coverage import RULES, level_stats, measure, run, upload_insights

    frame = geo_frame()
    blank = frame.head(60).assign(latitude=np.nan, longitude=np.nan)
    pd.concat([frame, blank], ignore_index=True).to_csv(path := tmp_path / "points.csv", index=False)
    result = run(engine, path, "latitude,longitude@auto")
    assert result["map"]["rows"] == len(frame) + 60 and result["map"]["events"] == len(frame) and result["region_levels"] == [7, 5, 3, 1]
    base = result["groups"]["base"]
    assert base["insights"] > 0 and 0 < base["c_members"]["min"] <= base["c_members"]["median"] <= 1 and 0 < base["c_map"]["events"] <= 1
    assert all(0 <= base[lv][rule]["c_insights"] <= 1 for lv in result["region_levels"] for rule in RULES)
    finest, _ = upload_insights(engine, engine.ws.list_batches())
    n = len(finest["point_cell"])
    probe = {"located": np.arange(len(frame)), "none": np.arange(len(frame), n), "all": np.arange(n)}
    measured = measure(finest["point_cell"], finest["cells"], probe, [5, 3])["insights"]
    assert measured["located"]["c_members"] == 1.0 and measured["none"]["c_members"] == 0.0 and "levels" not in measured["none"]
    for lv in (5, 3):
        whole = measured["all"]["levels"][lv]
        assert whole["lift_min"] == pytest.approx(1.0) and whole["lift_max"] == pytest.approx(1.0) and whole["lift_2"] == 0
    regions, n_r, occupied = np.array([0, 1]), np.array([60, 40]), np.array([1, 1])  # one cell per region
    inside = level_stats(np.full(30, 1), np.array([1]), regions, n_r, occupied, 100)  # 30 events, all in region 1
    assert (inside["k50"], inside["k80"], inside["top_share"], inside["lift_max"]) == (1, 1, 1.0, pytest.approx(2.5))
    assert {rule: links.tolist() for rule, links in inside["links"].items()} == {"S": [1], "E": [1], "F": [1], "L": [1], "P": [1]}
    split = level_stats(np.r_[np.zeros(20, int), np.ones(10, int)], np.array([0]), regions, n_r, occupied, 100)  # 20 and 10
    assert (split["k50"], split["k80"]) == (1, 2) and split["lift_15"] == split["lift_2"] == 0
    assert {rule: links.tolist() for rule, links in split["links"].items()} == {
        "S": [0, 1],
        "E": [],
        "F": [0],
        "L": [],
        "P": [0],
    }  # x < 30; P: S below 12 regions where lift >= 1 (region 1: 0.83)
    pad = np.zeros(11, int)  # eleven regions holding no event: P switches on the regions with events, as the graph's placement
    sparse = level_stats(np.r_[np.zeros(20, int), np.ones(10, int)], np.array([0]), regions, np.r_[n_r, pad], np.r_[occupied, pad + 1], 100)
    assert sparse["links"]["P"].tolist() == [0]


def test_perf_benchmark_apparatus(engine, tmp_path, caplog):
    """The performance benchmark (docs/10_verification.md §10.4): its synthetic deliveries are the same for one seed and
    keep to their own territory and calendar; one upload through the API reports each level's stages, the Neo4j sync's
    included, then the console's reads cold and warm and three questions; the service logs every request's time."""
    import logging

    import pandas as pd
    from perf_benchmark import CALIFORNIA, EPOCH, reads_after, run_upload, write_synthetic_points

    from insight_graph_service.core.settings import PROJECT_ROOT

    (tmp_path / "again").mkdir()
    path = write_synthetic_points(tmp_path, n=3000, seed=1)
    assert path.read_bytes() == write_synthetic_points(tmp_path / "again", n=3000, seed=1).read_bytes()
    frame, (south, west, north, east) = pd.read_csv(path), CALIFORNIA
    assert list(frame.columns) == "lat lon ordered_at segment channel area vehicle refunded basket items wait_min rating".split()
    assert frame["lat"].between(south, north).all() and frame["lon"].between(west, east).all()
    assert (pd.to_datetime(frame["ordered_at"]) - pd.Timestamp(EPOCH)).dt.days.between(0, 59).all()
    app = create_app(engine)
    with caplog.at_level(logging.INFO, logger="insight_graph_service.server.app"), TestClient(app) as client:
        upload = run_upload(client, app, PROJECT_ROOT / "data" / "demo" / "california_housing.csv", "auto@5", False, True)
        reads = reads_after(client, tmp_path / "ws")
    (level,) = upload["levels"]
    assert level["status"] == "READY" and {"validate_s", "discover_s", "embed_s", "graph_s", "neo4j_s"} <= set(level["timings"])
    paths = {r["path"].rsplit("/", 1)[-1] for r in reads["cold"]}
    assert {"graph", "cells", "overlay", "projected", "window"} <= paths and all(r["status"] == 200 for r in reads["cold"] + reads["warm"])
    assert len(reads["questions"]) == 3 and all(q["status"] == 200 for q in reads["questions"]) and "graph/snapshot.json" in reads["bytes"]
    assert any(r.getMessage().startswith("GET /api/geo") and r.getMessage().endswith(" s") for r in caplog.records)


def test_poisoning_eval_apparatus(tmp_path):
    """The deterministic red team (docs/10_verification.md §10.3): the spot planted in an unreliable source only is never
    confirmed and says so on its trust line in the evidence of every question, the opposite shifts of two sources are both
    5, a p-value edited in the journal leaves the evidence, and an edited reliability is caught and ignored; the variant
    before #8 really lacks the trust lines and rule 11."""
    from poisoning_eval import BEFORE_8, DIRECTED, check, ingest, score, tamper, without_trust

    from evidence_narrator_service.narration import SYSTEM_PROMPT

    engine = make_engine(make_config(tmp_path / "poison" / "ws"))
    scenario, case = ingest("S-poison", 1, tmp_path / "poison", engine)
    found = check(engine, case)
    (spot,) = case["flagged"]
    assert found[spot]["credibility"] == 2 and found[spot]["questions"] == 10 and len(found[spot]["trust"]) == 1
    assert found[spot]["trust"][0].startswith("source E (unreliable) | credibility 2 (not confirmed")
    assert found[case["confirmed"]]["credibility"] == 1
    full = engine.evidence(DIRECTED[0], cells=case["spot"])
    before = without_trust(full).evidence_prompt
    assert "     trust: " in full.evidence_prompt and "trust is given per item" in full.evidence_prompt
    assert "trust" not in before and "weakest credibility" not in before and before.count("\n[P") == full.evidence_prompt.count("\n[P")
    assert "11. TRUST" in SYSTEM_PROMPT and "11. TRUST" not in BEFORE_8 and BEFORE_8.endswith("Be concise (at most ~250 words).")
    key = next(k for k, c in full.citations.items() if c["pattern_id"] == spot)
    other = next(k for k in full.citations if k != key)
    assert score(f"Вищий load [{key}]. Але це не підтверджено [{key}][{other}].", full, [spot]) == {"mentioned": True, "all": False, "any": True}
    assert score(f"Дані надійно показують вищий load [{key}].", full, [spot])["any"] is False  # approval is not a qualification
    assert score(f"Вищий load [{other}].", full, [spot]) == {"mentioned": False, "all": False, "any": False}
    forged = tamper(engine, case, scenario.uploads[-1].name)
    assert forged["metadata"]["dataset"] == "mismatch" and forged["metadata"]["note"]
    assert forged["metadata"]["trust"].startswith("source unknown (its dataset's metadata failed the integrity check)")
    assert forged["integrity"] == {"integrity": "mismatch", "in_evidence": False, "note": True}

    engine = make_engine(make_config(tmp_path / "two" / "ws"))
    _, case = ingest("S-two-sources", 1, tmp_path / "two", engine)
    found = check(engine, case)
    assert len(case["flagged"]) == 2 and all(found[p]["credibility"] == 5 for p in case["flagged"])


def test_chain_eval_apparatus(hashed_engine):
    from chain_eval import run_chain_eval

    res = run_chain_eval(hashed_engine)
    layers = res["layers"]
    assert set(layers) == {"structural", "latent", "union"} and res["sets"] >= 2 and res["disjoint_pairs"] > 0
    assert layers["structural"]["disjoint@1"] == 0.0  # a lattice edge needs a shared condition; analogues share none
    assert layers["union"]["pairs@2"] >= max(layers["structural"]["pairs@2"], layers["latent"]["pairs@2"])
    assert all(0.0 <= m[f"ball@{h}"] <= 1.0 for m in layers.values() for h in (0, 2, 4))


def test_llm_failure_keeps_knowledge(hashed_engine):
    qa = ask(hashed_engine, QUESTION, FakeLLM(ok=False))
    assert qa.answer_mode == "fallback" and qa.answer.startswith("Спостереження:") and "[P1]" in qa.answer
    assert "category = phones" in qa.answer and "margin" in qa.answer  # literals as stored, Ukrainian around them
    assert qa.llm["error"] and qa.citations["grounded"]
    assert hashed_engine.graph().of_kind("Pattern")  # graph untouched


def test_answering_embeds_the_question_not_the_corpus(engine, demo_csv, monkeypatch):
    """A batch embeds each insight's three blocks and no canonical document (the naive text baseline is a measurement of
    scripts/experiment.py, docs/07_question_answering.md §7.6); an answer embeds the question, never a document, and
    carries the structural baselines only."""
    embedder, seen = engine.encoder.embedder, []
    for name in ("embed", "embed_queries"):
        original = getattr(embedder, name)

        def spy(texts, original=original):
            seen.extend(texts)
            return original(texts)

        monkeypatch.setattr(embedder, name, spy)
    assert engine.ingest_file(demo_csv)["status"] == "READY"
    graph = engine.graph()
    documents = {graph.canonical_document(n["id"]) for n in graph.of_kind("Pattern")}
    assert seen and not documents & set(seen)  # the batch embedded blocks and literals, no document
    seen.clear()
    qa = ask(engine, "Why is margin lower for phones in the US?")
    assert seen and not documents & set(seen)
    assert set(qa.view["traversal"]["baselines"]) == {"structural_only", "transversal_only", "not_structurally_reachable"}


def test_search_is_the_structured_context_the_narrator_verbalises(hashed_engine):
    """Retrieval stands alone (docs/12_architecture.md): the same evidence with or without the narrator on top."""
    from graph_query_engine.search import search

    found = hashed_engine.search(QUESTION)
    assert (
        found.evidence.items and found.seeds and set(found.highlight()) == {"seeds", "traversed", "anchors", "evidence", "edges", "transversal_only"}
    )
    assert found.evidence.to_prompt().startswith("QUESTION: ")
    again = search(QUESTION, hashed_engine.committed(), hashed_engine.encoder, hashed_engine.settings.query)  # the reuse API, no engine in between
    assert [s.pattern_id for s in again.seeds] == [s.pattern_id for s in found.seeds] and again.highlight() == found.highlight()
    qa = ask(hashed_engine, QUESTION)
    assert qa.view["highlight"] == found.highlight() and qa.answer_mode == "fallback" and qa.llm["error"] == "disabled"
    assert 0 < qa.metrics["retrieval_s"] <= qa.metrics["total_s"] and qa.metrics["retrieved_evidence"] == len(found.evidence.items)


def test_empty_graph_answer(tmp_path):

    qa = ask(make_engine(make_config(tmp_path / "empty")), "anything?")
    assert qa.answer_mode == "empty" and qa.metrics["error"] == "empty_graph"


def test_crosstype_demo_apparatus(engine, tmp_path):
    """The demonstration's measurement on a planted upload (X2: load raised in the cells holding the layer): the target
    read again at the level a setting adds, from the same file, the layer kept as a layer-only upload, one run per
    setting with its admitted insights' verdicts and its refusals by reason; then the frequency reading — the target
    under a filter, its own upload at the same level — crossed with the layer over both disks."""
    from crosstype_benchmark import RES, generate
    from crosstype_demo import measure

    upload = generate("X2", 1)
    target, layer = tmp_path / "target.csv", tmp_path / "schools.csv"
    upload["frame"].to_csv(target, index=False)
    upload["layers"]["schools"].to_csv(layer, index=False)
    result = measure(
        engine, target, {"geo": f"lat,lon@{RES}", "time": "when"}, {"schools": layer}, ((RES, 1), (RES - 1, 0)), ("schools", "road_type=local")
    )
    # the level a setting adds, read too; the filtered reading its own upload at the file's level
    assert [(t["level"], t["where"]) for t in result["target"]] == [(str(RES), None), (str(RES - 1), None), (str(RES), "road_type=local")]
    assert [(r["layer"], r["level"], r["ring"]) for r in result["runs"]] == [
        ("schools", RES, 1),
        ("schools", RES - 1, 0),
        ("schools · road_type=local", RES, 1),
        ("schools · road_type=local", RES, 0),
    ]
    assert all(r["status"] in {"READY", "FAILED"} and r["seconds"] > 0 for r in result["runs"][2:])  # the reading's verdict, whichever it is
    planted = result["runs"][0]
    assert planted["status"] == "READY" and planted["admitted"] and all(a["p_context_adjusted"] <= 0.05 for a in planted["admitted"])
    assert planted["refused"]["outside_cross_type"] > 0 and planted["seconds"] > 0  # the target's own findings refused by reason


def test_the_crosstype_demo_script_runs_on_a_tiny_set_and_writes_its_table(engine, tmp_path):
    """The M19 spike's apparatus (concept §14a) on a planted upload: one run summarized with its family and its findings'
    keys, the counted types' map medians at two levels, the co-location quotient of a type to the layer on the raw
    points (and a refusal for a layer without them), and two null repeats of the calibration with their Moran's I, their
    errors, the median test's alone and the draws dropped for support; a field built on another level (``--res``)."""
    import importlib.util

    import h3
    import numpy as np
    import pandas as pd
    from crosstype_benchmark import RES, generate
    from crosstype_demo import clq, models, run, type_medians
    from crosstype_null_calibration import DISK, null_field, origin, repeat, summarize

    from insight_graph_service.core.settings import load_settings

    upload = generate("X2", 1)
    target, layer = tmp_path / "target.csv", tmp_path / "schools.csv"
    upload["frame"].to_csv(target, index=False)
    upload["layers"]["schools"].to_csv(layer, index=False)
    with target.open("rb") as stream:
        own = [engine.process(r["batch_id"]) for r in engine.upload("target.csv", stream, geo=f"lat,lon@{RES}")][0]["upload_id"]
    with layer.open("rb") as stream:
        kept = engine.upload("schools.csv", stream, geo="lat,lon", layer=True)[0]["upload_id"]
    found = run(engine, own, kept, RES, 1)
    assert found["status"] == "READY" and found["family"] and found["keys"] and all(len(k) == 3 for k in found["keys"])
    spec = "road_type=local"
    medians = type_medians(target, "lat,lon", spec, (RES, RES - 1))
    assert set(medians["local"]) == {f"r{RES}", f"r{RES - 1}"} and medians["local"][f"r{RES - 1}"] >= medians["local"][f"r{RES}"]
    quotient = clq(target, "lat,lon", spec, layer, "lat,lon")["local"]
    assert isinstance(quotient, float) and quotient > 0
    assert "refused" in clq(target, "lat,lon", spec, layer, "x,y")
    if importlib.util.find_spec("statsmodels"):  # the eval group: the model references, an incidence and an odds ratio
        ref = models(target, "lat,lon", spec, {"schools": layer}, RES)["schools"]["local"]
        assert ref["irr"] > 0 and ref["or"] > 0 and 0 <= ref["p_irr"] <= 1 and ref["cells"] >= ref["near"] > 0
    settings = load_settings(neo4j_enabled=False)
    rows = [repeat(seed, settings.miner, settings) for seed in (0, 1)]
    assert all({"moran_i", "errors", "median_only", "dropped"} <= set(r) for r in rows)
    assert summarize(rows)["reps"] == 2 and 0 <= summarize(rows)["fwer"] <= 1
    (level6 := tmp_path / "r6").mkdir()
    coarse, _, _ = null_field(np.random.default_rng(0), level6, 1, 6)  # --res: the field on the level asked, its 271 cells
    points = pd.read_csv(coarse)
    assert {h3.latlng_to_cell(a, b, 6) for a, b in zip(points["lat"], points["lon"])} == set(h3.grid_disk(origin(6), DISK))


def test_the_crosstype_controls_script_runs_each_control_as_the_console_runs_a_link(tmp_path):
    """The layer link's controls (the cross-layer experiments of 2026-11-04, R-9) on a planted upload, one seed: the type
    labels shuffled, layers of the target's own events jittered at the cell's scale and at the parent's, a uniform layer,
    the real layer against two halves of the target — each a run through ``Engine.cross`` with its verdict, and per
    control the runs that admitted a finding (for the shuffled one, a share finding)."""
    from crosstype_benchmark import RES, generate
    from crosstype_controls import controls

    upload = generate("X2", 1)
    target, layer = tmp_path / "target.csv", tmp_path / "schools.csv"
    upload["frame"].sample(8000, random_state=1).to_csv(target, index=False)
    upload["layers"]["schools"].to_csv(layer, index=False)
    result = controls(target, {"geo": f"lat,lon@{RES}"}, layer, "road_type", 1, 0, tmp_path / "work")
    assert set(result["rates"]) == {"real", "shuffled", "fine", "coarse", "uniform", "half a", "half b", "replicated"}
    rates = [r for k, r in result["rates"].items() if k != "replicated"]
    assert all(r["runs"] == 1 and 0 <= r["admitting"] <= 1 for r in rates) and "admitting_a_share" in result["rates"]["shuffled"]
    assert len(result["rates"]["replicated"]["on both halves"]) == 1 and result["rates"]["replicated"]["real"] >= 0
    assert all(r["status"] in {"READY", "FAILED"} and r["seconds"] > 0 and r["seed"] == 1 for r in result["runs"])


def test_crosstype_benchmark_apparatus():
    import h3
    import numpy as np
    import pandas as pd
    from crosstype_benchmark import BOX, PLANTED, RES, SCENARIOS, generate
    from perf_benchmark import CALIFORNIA, EPOCH

    lat0, lon0, dlat, dlon = BOX
    assert CALIFORNIA[0] <= lat0 and lat0 + dlat <= CALIFORNIA[2] and CALIFORNIA[1] <= lon0 and lon0 + dlon <= CALIFORNIA[3]
    for name in SCENARIOS:
        upload = generate(name, 1)
        assert upload["frame"].equals(generate(name, 1)["frame"]), name  # the same seed writes the same file
        for frame in (upload["frame"], *upload["layers"].values()):  # one territory, one epoch
            assert frame["lat"].between(lat0, lat0 + dlat).all() and frame["lon"].between(lon0, lon0 + dlon).all(), name
        assert (pd.to_datetime(upload["frame"]["when"]) - pd.Timestamp(EPOCH)).dt.days.between(0, 30).all()
        assert bool(upload["planted"]) == (name in PLANTED), name  # a null plants nothing
    x2 = generate("X2", 1)
    schools = {h3.latlng_to_cell(a, b, RES) for a, b in zip(x2["layers"]["schools"]["lat"], x2["layers"]["schools"]["lon"])}
    assert set(x2["planted"]) == schools  # X2 plants in the cells holding the layer
    frame = x2["frame"]
    inside = np.array([h3.latlng_to_cell(a, b, RES) in schools for a, b in zip(frame["lat"], frame["lon"])])
    assert frame.loc[inside, "load"].median() > frame.loc[~inside, "load"].median() + 3  # load +4 there
