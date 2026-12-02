"""The ADS bridge (docs/12_architecture.md): a conversation's questions about zones through the graph, ADS and the final
report, against one stub that plays the narrator, the graph service's exports, the ADS orchestrator and its LLM gateway."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any

import httpx
import pytest
from conftest import make_engine, serve, stack, upload_levels
from dev import chromium
from fastapi import FastAPI, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.testclient import TestClient

from ads_bridge_service import task
from ads_bridge_service.app import _PERIODS, create_app, error_code
from ads_bridge_service.settings import AdsSettings
from ads_bridge_service.task import build_metadata_md, name_tables
from insight_contracts import ZONE_FITS, ZONE_OWN
from insight_contracts.wording import PERIOD

POLYGON = {"type": "Polygon", "coordinates": [[[30.0, 50.0], [30.2, 50.0], [30.2, 50.1], [30.0, 50.1], [30.0, 50.0]]]}
OTHER = {"type": "Polygon", "coordinates": [[[31.0, 50.0], [31.2, 50.0], [31.2, 50.1], [31.0, 50.1], [31.0, 50.0]]]}
SID = "11111111-2222-4333-8444-555555555555"
TABLES = [{"dataset_id": "ds-a", "filename": "events.csv", "resolution": 8}, {"dataset_id": "ds-b", "filename": "bars.csv", "resolution": 5}]
FINAL = "## Результати аналізу\nу зоні 3 події\n## Методологія\nполігон"


def item(key: str, credibility: int, dataset: str = "ds-a", resolution: int | None = 8, **more) -> dict[str, Any]:
    return {
        "provenance": {"dataset_id": dataset, "spatial": {"resolution": resolution} if resolution else None},
        "key": key,
        "pattern_id": f"P-{key}",
        "scope": ["lisa_points=hot spot"],
        "scope_text": "lisa points is hot spot",
        "shift_text": ["points: strong increase, +2.1 sd (median 9 vs 3 overall)"],
        "validation": "adjusted p 0.001",
        "trust": "source F",
        "credibility": credibility,
        **more,
    }


def place(fit: str, share: float = 0.0, cover: float = 0.0, lift: float = 1.0) -> dict[str, Any]:
    return {"overlap": 0.5, "share": share, "cover": cover, "ratio": lift, "lift": lift, "fit": fit}


PLACES = {  # how each finding lies in the two test zones; P-P4, a table level the map does not place, in neither
    json.dumps(POLYGON): {
        "P-P1": place("inside", 0.9, 0.3, 4.2),
        "P-P5": place("concentrated", 0.4, 0.1, 2.6),
        "P-P2": place("map-wide", 0.1, 0.05, 1.0),
        "P-Q1": place("outside"),
        "P-P6": place("outside"),
    },
    json.dumps(OTHER): {
        "P-P1": place("concentrated", 0.3, 0.2, 2.0),
        "P-Q1": place("inside", 0.95, 0.5, 6.0),
        "P-P2": place("elsewhere", 0.01, 0.0, 0.2),
        "P-P5": place("outside"),
    },
}


def upstream(
    seen: dict[str, Any],
    polls: int = 1,
    report: str = "ADS: 3 events ![plot](/workspace/a.png)",
    final: str | None = FINAL,
    flaky: int = 0,
    hold: threading.Event | None = None,
) -> FastAPI:
    """``polls``: status reads until the job ends; ``flaky``: 502s before the first of them; ``final`` None: the gateway is
    down; ``hold``: the gateway answers once it is set."""
    app = FastAPI()
    left = {"polls": polls, "flaky": flaky}

    @app.post("/api/chat/query")
    def chat(body: dict[str, Any]):
        seen.setdefault("chat", []).append(body)
        files = {"P1": "events.csv", "P2": "other.csv", "P3": "events.csv", "P4": "events.csv", "P5": "events.csv"}
        provenance = [{"key": k, "filename": f} for k, f in files.items()]
        if body.get("geometry") == OTHER:  # another zone's evidence: its own P1 is another finding than the first zone's
            items = [item("P1", 6, pattern_id="P-Q1"), item("P2", 6, pattern_id="P-P1")]
        elif body["question"]:  # P3: P1 again at another level, folded into it; P4: the base file's table level, a dataset of its own
            items = [item("P2", 1, "ds-x"), item("P3", 6, "ds-a5", 5, folded_into="P1"), item("P4", 6, "ds-t", None), item("P1", 6), item("P6", 1)]
        else:  # the zone alone finds the finding concentrated in it, which the text did not seed
            items = [item("P5", 6), item("P1", 6)]
        return {"view": {"evidence": {"items": items, "provenance": provenance}}}

    @app.post("/api/geo/places")
    def places(body: dict[str, Any]):
        seen.setdefault("places", []).append(body)
        out = {z["id"]: PLACES[json.dumps(z["polygon"])] for z in body["zones"]}
        return {z: {pid: p for pid, p in here.items() if pid in body["pattern_ids"]} for z, here in out.items()}

    def table(dataset_id: str) -> dict[str, Any] | None:
        if dataset_id not in ("ds-a", "ds-b"):
            return None
        base = dataset_id == "ds-a"  # the base: analysed at 8, with a time column; the layer: at 5, a filtered reading
        return {"dataset_resolution": 8 if base else 5, "time": "seen_at" if base else None, "where": None if base else "kind=bar", "total": 5}

    def unknown(dataset_id: str) -> JSONResponse:
        return JSONResponse({"detail": f"{dataset_id} is not a geo dataset", "code": "unknown_dataset"}, status_code=404)

    @app.post("/api/geo/{dataset_id}/zone_counts")
    def zone_counts(dataset_id: str, body: dict[str, Any]):
        seen.setdefault("zone_counts", []).append((dataset_id, body))
        if (meta := table(dataset_id)) is None:
            return unknown(dataset_id)
        if body.get("layer"):  # a layer of an aligned run over one ring
            meta |= {"layer": body["layer"], "ring": 1, "window": ["2031-03-01", "2031-03-31"]}
        zones = {z["id"]: {"cells": 7, "rows": 3} for z in body["zones"]}
        at = body["resolution"]  # the export's level, as asked: the graph service names it, not the table's own
        return meta | {"resolution": at, "columns": [f"h3_r{r}" for r in (at, at - 1, at - 2)], "unlocated": 2, "zones": zones}

    @app.post("/api/geo/{dataset_id}/zone_cells")
    def zone_cells(dataset_id: str, body: dict[str, Any]):
        seen.setdefault("zone_cells", []).append((dataset_id, body))
        if table(dataset_id) is None:
            return unknown(dataset_id)
        head = "zone_id,row_id" if seen.get("cells") == "broken" else f"zone_id,h3_r{body['resolution']}"  # another export's CSV
        listed = "".join(f"{z['id']},88{n}f\n" for z in body["zones"] for n in (1, 2))  # each zone's two cells, one without rows
        return Response(f"{head}\n{listed}", media_type="text/csv")

    @app.get("/api/geo/{dataset_id}/rows")
    def rows(dataset_id: str, resolution: int, layer: str | None = None):
        seen.setdefault("rows", []).append((dataset_id, resolution) if layer is None else (dataset_id, resolution, layer))
        return Response(f"rows of {dataset_id}".encode(), media_type="text/csv") if table(dataset_id) else unknown(dataset_id)

    @app.get("/api/datasets/{dataset_id}/metadata")
    def metadata(dataset_id: str) -> Any:
        seen.setdefault("metadata", []).append(dataset_id)
        if seen.get("docs") == "down":
            return JSONResponse({"detail": "graph down"}, status_code=500)
        return seen.get("docs", {}).get(dataset_id, {})

    @app.get("/health")
    def health():
        return {}

    @app.post("/sessions")
    def session():
        seen["sessions"] = seen.get("sessions", 0) + 1
        return {"session_id": SID}

    @app.post("/sessions/{sid}/datasets")
    async def dataset(sid: str, file: UploadFile):
        seen.setdefault("uploads", []).append(file.filename)
        seen.setdefault("files", {})[file.filename] = (await file.read()).decode("utf-8")
        return {"session_id": sid}

    @app.get("/sessions/{sid}/sources")
    def sources(sid: str):
        files = [{"name": n, "path": f"/workspace/{sid}/{n}", "source_kind": "uploaded_input"} for n in seen.get("files", {})]
        return {"files": [*files, {"name": "report.md", "path": "/x", "source_kind": "generated_artifact"}]}

    @app.post("/sessions/{sid}/sources/delete")
    def delete(sid: str, body: dict[str, Any]):
        seen.setdefault("deleted", []).append(body["path"])
        seen.get("files", {}).pop(body["path"].rsplit("/", 1)[-1], None)  # gone from the session's sources
        return {"deleted": True}

    @app.post("/sessions/{sid}/jobs")
    def job(sid: str, body: dict[str, Any]):
        if seen.get("busy"):
            return JSONResponse({"detail": "running"}, status_code=409)
        seen.setdefault("queries", []).append(body["user_query"])
        seen["query"] = body["user_query"]
        left["polls"] = polls
        return {"job_id": "j1"}

    @app.post("/sessions/{sid}/jobs/cancel")
    def cancel(sid: str):
        seen["cancelled"] = sid
        return {}

    @app.get("/sessions/{sid}/status")
    def status(sid: str):
        if seen.get("busy"):
            return JSONResponse({}, status_code=202)
        if left["flaky"] > 0:
            left["flaky"] -= 1
            return JSONResponse({"detail": "bad gateway"}, status_code=502)
        left["polls"] -= 1
        if left["polls"] > 0:
            return JSONResponse({}, status_code=202)
        return {"outcome": "completed", "result": {"last_execute_response": {"report": report}}}

    @app.post("/sessions/{sid}/close")
    def close(sid: str):
        seen["closed"] = sid
        return {}

    @app.post("/api/reset")
    def reset():
        seen["reset"] = True
        return {}

    @app.post("/v1/chat/completions")
    async def llm(req: Request):
        if final is None:
            return JSONResponse({"detail": "gateway down"}, status_code=503)
        seen["prompt"] = (await req.json())["messages"][0]["content"]
        while hold and not hold.is_set():
            await asyncio.sleep(0.01)
        return {"choices": [{"message": {"content": final}}]}

    return app


def finished(client: TestClient, job_id: str) -> dict[str, Any]:
    for _ in range(200):
        job: dict[str, Any] = client.get(f"/api/ads/jobs/{job_id}").json()
        if job["stage"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError(job)


def settings(url: str, **over: Any) -> AdsSettings:
    values: dict[str, Any] = {"ads_url": url, "ads_llm_url": url, "ads_graph_url": url, "ads_narrator_url": url, "ads_poll_s": 0.01}
    return AdsSettings(**values | over)


def test_a_conversation_asks_ads_in_one_session_and_sends_a_table_once():
    seen: dict[str, Any] = {
        "docs": {
            "ds-a": {
                "dataset": {"description": "planted events"},
                "columns": {"seen_at": {"title_uk": "коли", "assistant_context": "the event's time"}, "kind": {}},
            }
        }
    }
    ask = {"question": "Скільки подій у зоні?", "tables": TABLES, "zones": [{"id": "Z1", "polygon": POLYGON}], "focus": ["Z1"]}
    files = ("events_dsa_r8.csv", "bars_dsb_r8.csv")  # the name, the dataset and the base table's resolution: one file per session
    with serve(upstream(seen, polls=3, flaky=2)) as url, TestClient(create_app(settings(url))) as client:  # two bad status reads, read again
        assert client.get("/api/ads/health").json()["ok"]
        parts = client.post("/api/ads/preview", json=ask | {"question": "Q?"}).json()["parts"]
        assert [p["kind"] for p in parts] == ["frame", "user", "data", "primer", "insights", "guidance"] and parts[1]["text"] == "Q?"
        assert parts[0]["text"] == "Question, about zone Z1: " and "(after the ask)" in parts[4]["text"]
        # the rules a figure follows are the task's; what each table is, the dictionary's, once. The preview has the zone
        # rule alone: the time rule names the table's time column, which the ask learns from the table's export
        assert "A row of this question's tables is in a zone when its h3_r8 is listed for that zone" in parts[2]["text"]
        assert "Time:" not in parts[2]["text"] and not any(f in p["text"] for p in parts for f in files)

        started = client.post("/api/ads/jobs", json=ask)
        assert started.status_code == 202
        job = finished(client, started.json()["job_id"])
        assert job["stage"] == "done" and set(job["timings"]) == {"search", "ads", "joint"} and job["session_id"] == SID, job
        # the graph is asked with the polygon the rows are read against, and no model, for the text and for the zone alone
        assert seen["chat"] == [
            {"question": ask["question"], "geometry": POLYGON, "use_llm": False, "period_only": True},
            {"question": "", "geometry": POLYGON, "use_llm": False, "period_only": True},
        ]
        assert seen["places"] == [{"zones": [{"id": "Z1", "polygon": POLYGON}], "pattern_ids": ["P-P1", "P-P2", "P-P4", "P-P5", "P-P6"]}]
        # by fit, then lift: the zone's own first, the map-wide one after them, the unplaced table level last; P6, outside, left out
        assert [(i["pattern_id"], (i["places"]["Z1"] or {}).get("fit")) for i in job["insights"]] == [
            ("P-P1", "inside"),
            ("P-P5", "concentrated"),
            ("P-P2", "map-wide"),
            ("P-P4", None),
        ]
        # every table's rows and counts at the base table's resolution: one cell column tells a row's zone in every table
        assert [(d, b["resolution"]) for d, b in seen["zone_counts"]] == [("ds-a", 8), ("ds-b", 8)] and seen["rows"] == [("ds-a", 8), ("ds-b", 8)]
        # the zones go as cell lists alone, once, from the base table: no row is stamped with its zone
        assert seen["uploads"] == [*files, "zone_cells.csv", "tables.md", "metadata.md"] and seen["files"][files[0]] == "rows of ds-a"
        assert seen["zone_cells"] == [("ds-a", {"zones": ask["zones"], "resolution": 8})]
        assert seen["files"]["zone_cells.csv"].splitlines() == ["zone_id,h3_r8", "Z1,881f", "Z1,882f"]
        assert seen["files"]["metadata.md"].splitlines()[2:] == [
            f"## {files[0]} (events.csv)",
            '"planted events"',
            "- seen_at (коли): the event's time",
            "- kind",
        ]
        tables_md = seen["files"]["tables.md"]
        assert f"- {files[0]} (events.csv): the main table, the subject of the analysis; one row is one event." in tables_md
        assert "zone" not in tables_md and "SIG analysed" not in tables_md and tables_md.startswith("# Tables\n")
        query = seen["query"]
        assert query == job["ads_query"] and ask["question"] in query
        assert "Zone lists" not in query and "cells=" not in query  # SIG's own counts go to its final report, not to ADS
        assert "O1 · Z1: inside (90% of its events, 30% of the zone's events, x4.2 the map's rate)" in query
        assert "O2 · Z1: concentrated (40% of its events" in query and "established: points: strong increase" in query
        assert "O3 · Z1: map-wide (10% of its events, 5% of the zone's events, x1.0 the map's rate)" in query
        assert "file: other.csv (another dataset of the graph" in query and query.count("another dataset of the graph") == 1
        assert "O4 · Z1: place not measured" in query and "level: the table level of the base table's file" in query and query.count("  level: ") == 1
        assert "`map-wide` = in the zone at about the map's rate" in query and "Shared (" not in query  # one zone: nothing to share
        assert "`few`" not in query and "`elsewhere`" not in query  # the legend tells the classes these insights have
        assert f"- {files[1]} (bars.csv, only its rows where kind=bar): a context layer" in tables_md
        assert "h3_r8, h3_r7, h3_r6" not in query + tables_md  # the cell columns and their levels are the engine's profile
        # what an answer depends on rides the task, which ADS never trims or refuses: how the time column reads, what the
        # zones' file holds and when a row is in a zone (by its listed cell; the file lists zones alone), the layer rule
        assert "Time: seen_at in events_dsa_r8.csv" in query and "every zone of this conversation (Z1), one row per cell" in query
        assert "zone_cells.csv lists the cells of every zone of this conversation" in query and "one row per cell: zone_id, h3_r8" in query
        assert "The map is every row of the tables, in a zone or in none: a zone is an area of the map, not its bounds." in query
        sent = query + tables_md + seen["files"]["metadata.md"]
        rules = ("is in a zone when its h3_r8 is listed for that zone", "has no cell and is in no zone", "never sum a layer's count",
                 "group by its calendar date", "A period the question names bounds every figure", "Do not recompute", "word for word")  # fmt: skip
        kept = ("a cell without rows is listed too", "A context layer adds no events and no metrics of its own")
        for once in (*rules, *kept):
            assert sent.count(once) == 1, once
        assert all(rule in query for rule in rules) and kept[1] in tables_md
        assert not any(several in sent for several in ("Zones may overlap", "side by side", "is what they share"))  # one zone asked, one drawn
        # that tables join on their cell columns is the engine's own line (its join matrix), not the caller's
        gone = ("grid_disk", "cell_area", "Comparison groups", "adjacent", "aoi_zone", "df_zones", "zones.csv", "polygon", "left-join", "_ring", "row_id",
                "Zone lists", "cells=", "(NaN", "joining on the cell id", "share no key", "proximity is not causation", "df_events", "credibility 1 confirmed")  # fmt: skip
        for word in gone:
            assert word not in sent, word  # no stamp, no polygon, no recipe, no count, no repeat of the profile
        assert job["ads_report"] == "ADS: 3 events plot" and "closed" not in seen  # no link into ADS's own workspace; the session stays
        assert job["joint_report"] == FINAL and "ADS: 3 events plot" in seen["prompt"] and "Словник термінів" in seen["prompt"]
        # the final report's methodology: one rule, by cell, for the tables and for the graph's findings
        assert "рядок у зоні, коли його комірка H3 рівня 8 є серед комірок зони" in seen["prompt"] and "(комірок у зоні: Z1 7)" in seen["prompt"]
        assert "events.csv: 3 з 5 рядків у зоні" in seen["prompt"] and "найдрібнішого гео-рівня" in seen["prompt"]
        assert "point-in-polygon" not in seen["prompt"] and "adjacent" not in seen["prompt"]
        # what the grid does to a small zone is said to the reader of the report
        assert "комірок під його вершинами" in seen["prompt"] and "зону з кількох комірок вона окреслює грубо" in seen["prompt"]

        # the next question of the conversation: the same session, the tables it holds not sent again, the zones replaced
        two = ask | {
            "session_id": SID,
            "zones": [*ask["zones"], {"id": "Z2", "polygon": OTHER}],
            "focus": ["Z2", "Z1"],
            "question": "Чим Z2 відрізняється?",
        }
        seen["docs"] = {}  # the document taken off between the questions: the copy ADS holds is replaced, not kept
        job = finished(client, client.post("/api/ads/jobs", json=two).json()["job_id"])
        assert job["stage"] == "done" and job["session_id"] == SID and seen["sessions"] == 1 and "closed" not in seen
        assert seen["uploads"][5:] == ["zone_cells.csv", "tables.md", "metadata.md"] and len(seen["rows"]) == 2  # the tables went once
        assert "No table of this question has a document" in seen["files"]["metadata.md"]
        assert "every zone of this conversation (Z1, Z2), one row per cell" in seen["query"]
        # two zones drawn and asked: what several zones add is said now, each once
        assert all(
            seen["query"].count(s) == 1 for s in ("Zones may overlap: a cell can be listed for several.", "side by side", "is what they share")
        )
        # every zone of the conversation, and nothing else: no list of the cells around a zone
        assert {line.split(",")[0] for line in seen["files"]["zone_cells.csv"].splitlines()[1:]} == {"Z1", "Z2"}
        assert "deleted" not in seen  # the zones' file is replaced, never deleted, while a zone is asked
        query = seen["query"]
        assert query.count("Question, comparing zones Z2, Z1: ") == 1
        # each zone's own first (5 each), every finding placed in both zones; Z2's P1 is not Z1's P1
        assert [i["pattern_id"] for i in job["insights"]] == ["P-Q1", "P-P1", "P-P5", "P-P2", "P-P4"]
        assert "O1 · Z2: inside (95% of its events, 50% of the zone's events, x6.0 the map's rate); Z1: outside" in query
        assert "O2 · Z2: concentrated (30% of its events, 20% of the zone's events, x2.0 the map's rate); Z1: inside (90%" in query
        assert "O4 · Z2: elsewhere (1% of its events" in query and "O5 · Z2: place not measured; Z1: place not measured" in query
        summary = "Shared (inside or concentrated in several zones): O2 (Z2, Z1).\nOne zone only: O1 (Z2), O3 (Z1).\nMap-wide (as everywhere): O4."
        assert summary in query
        lone = ask | {"session_id": SID, "zones": two["zones"]}  # Z2 is the conversation's, the question is about Z1 alone
        lone_query = finished(client, client.post("/api/ads/jobs", json=lone).json()["job_id"])["ads_query"]
        assert lone_query.count("Question, about zone Z1: ") == 1 and "every zone of this conversation (Z1, Z2)" in lone_query
        # the counts are asked for the question's zone alone, the cell lists for every zone of the conversation
        assert [z["id"] for z in seen["zone_counts"][-1][1]["zones"]] == ["Z1"]
        assert [z["id"] for z in seen["zone_cells"][-1][1]["zones"]] == ["Z1", "Z2"]
        seen["busy"], sent, asked = True, len(seen["uploads"]), len(seen["chat"])  # the conversation's last question still runs in ADS
        assert finished(client, client.post("/api/ads/jobs", json=two).json()["job_id"])["error"]["code"] == "ads_busy"
        assert (len(seen["uploads"]), len(seen["chat"])) == (sent, asked)  # refused before the graph is asked or a file replaced

        # the graph reads the period bar alone (period_only): a period in the text is ADS's, the bar's goes beside it, and
        # the words go as written, a token that only looks like a period (2019-20) a literal the graph keeps
        seen["chat"].clear()
        seen["busy"] = False
        bare = ask | {"question": "Період: 2026-08-09 — 2026-08-17 (включно)\n2026-W33"}  # periods alone: the zone is asked once, alone
        assert finished(client, client.post("/api/ads/jobs", json=bare).json()["job_id"])["stage"] == "done"
        assert [c["question"] for c in seen["chat"]] == [""]
        seen["chat"].clear()
        dated = ask | {
            "question": "Період: 2026-08-09 — 2026-08-17 (включно)\nСкільки подій у 2026-W33 чи Q3 2026 за сезон 2019-20?",
            "period": ["2026-08-09T00:00", "2026-08-18T00:00"],
        }
        job = finished(client, client.post("/api/ads/jobs", json=dated).json()["job_id"])
        sent = seen["chat"][0]
        assert sent["period"] == dated["period"] and sent["period_only"] is True
        assert sent["question"].split() == "Скільки подій у 2026-W33 чи Q3 2026 за сезон 2019-20?".split()  # the header line alone goes
        assert dated["question"] in job["ads_query"] and "A period the question names bounds every figure" in job["ads_query"]

        # the conversation's end: its tables deleted from ADS, the session closed
        assert client.post(f"/api/ads/sessions/{SID}/close").json() == {"session_id": SID, "kept": [], "closed": True}
        assert seen["closed"] == SID and sorted(seen["deleted"]) == sorted(f"/workspace/{SID}/{f}" for f in (*files, "zone_cells.csv"))
        assert client.post("/api/ads/sessions/..%2Freset/close").status_code in (404, 422) and "reset" not in seen

        assert client.post("/api/ads/jobs", json=ask | {"question": " "}).status_code == 400
        assert client.post("/api/ads/jobs", json=ask | {"question": "Період: 2026-08-09 — 2026-08-17 (включно)\n "}).status_code == 400
        assert client.post("/api/ads/jobs", json=ask | {"zones": []}).status_code == 422
        assert client.post("/api/ads/jobs", json=ask | {"focus": ["Z9"]}).status_code == 422  # a zone the conversation lacks
        assert client.post("/api/ads/jobs", json=ask | {"focus": [f"Z{n}" for n in range(6)]}).status_code == 422  # five at most
        assert client.post("/api/ads/jobs", json=ask | {"session_id": "../x"}).status_code == 422
        assert client.post("/api/ads/jobs", json=ask | {"tables": []}).status_code == 422
        assert client.post("/api/ads/jobs", json=ask | {"tables": TABLES[:1] * 2}).status_code == 422  # a table twice: its rows twice
        assert client.post("/api/ads/jobs", json=ask | {"focus": ["Z1", "Z1"]}).status_code == 422
        many = [{"id": f"Z{n}", "polygon": POLYGON} for n in range(51)]
        assert client.post("/api/ads/jobs", json=ask | {"zones": many}).status_code == 422
        escaping = ask | {"tables": [{"dataset_id": "../reset?x=", "filename": "x.csv", "resolution": 8}]}  # an id is one path segment, never a path
        assert finished(client, client.post("/api/ads/jobs", json=escaping).json()["job_id"])["error"]["code"] == "sig_failed" and "reset" not in seen
        assert client.get("/api/ads/jobs/nope").status_code == 404


def test_a_layer_goes_as_a_context_table():
    """A layer link run's layer goes to ADS as a context table of its points, its rows and zones read by name and tied
    to the insights' band of it; a layer is never the base table."""
    seen: dict[str, Any] = {}
    bars = {"dataset_id": "ds-a", "filename": "bars", "resolution": 8, "layer": "bars"}
    ask = {"question": "Де більше подій біля барів?", "tables": [TABLES[0], bars], "zones": [{"id": "Z1", "polygon": POLYGON}], "focus": ["Z1"]}
    with serve(upstream(seen)) as url, TestClient(create_app(settings(url))) as client:
        job = finished(client, client.post("/api/ads/jobs", json=ask).json()["job_id"])
        assert job["stage"] == "done" and seen["rows"] == [("ds-a", 8), ("ds-a", 8, "bars")]
        assert [b.get("layer") for _, b in seen["zone_counts"]] == [None, "bars"]
        assert seen["uploads"] == ["events_dsa_r8.csv", "bars_dsa_layer_r8.csv", "zone_cells.csv", "tables.md", "metadata.md"]
        # the zones' cells are the base table's, never a layer's: the layer's rows fall in a zone by the same cell column
        assert [d for d, _ in seen["zone_cells"]] == ["ds-a"]
        query, tables_md = job["ads_query"], seen["files"]["tables.md"]
        assert "- bars_dsa_layer_r8.csv (bars; the points SIG's condition context_bars_band counts" in tables_md
        assert "context_bars_band counts per cell with its six neighbours, only its points within 2031-03-01..2031-03-31" in tables_md
        assert "a context layer of the main table" in tables_md and "context layer" not in query.split("Established insights")[0]
        assert "a row with an empty h3_r8 has no cell and is in no zone" in query and "NaN" not in query + tables_md
        # the layer's counting rule is one of the data's lines and its comparison groups one of the rules: only a question with a layer has them
        assert "(the zones; with and without layer points), not tables of raw cell ids." in query
        assert "- A layer's points count once per cell: never sum a layer's count over event rows." in query.split("Established insights")[0]
        assert [task._groups(z, lay) for z, lay in ((True, False), (False, True), (False, False))] == [
            " (the zones)",
            " (with and without layer points)",
            "",
        ]
        assert "the run's H3 resolution" not in tables_md  # the layer's cells at the run's own level: nothing to say
        # a layer its run counted on another grid than the base table's: the dictionary says so
        note = "SIG counted them on the run's H3 resolution 8 grid; their h3 columns here are the main table's resolution 5"
        coarse = {"question": "Q?", "tables": [TABLES[1], bars]}
        sent = finished(client, client.post("/api/ads/jobs", json=ask | coarse).json()["job_id"])
        assert sent["stage"] == "done" and note in seen["files"]["tables.md"]  # the graph's answer names the export's level, never the layer's own
        same = name_tables(
            [
                {"dataset_id": "ds-a", "filename": "crimes_2024_2025_robbery_x.csv", "resolution": 8},
                bars | {"filename": "crimes_2024_2025_robbery_xy"},
            ]
        )
        assert len({t["file"] for t in same}) == 2  # a layer named as its table's first 24 letters keeps its own file
        assert client.post("/api/ads/jobs", json=ask | {"tables": [bars, TABLES[0]]}).status_code == 422  # a layer is never the base
        assert client.post("/api/ads/jobs", json=ask | {"tables": [TABLES[0], bars, bars]}).status_code == 422


def test_a_question_needs_no_zone():
    """A question with no zone asks the graph about the whole map, sends no zones file and frames the task and the
    final report's methodology as the whole map's. So does one of a conversation with zones: the file an earlier
    question left in the session is deleted, for the one table that lists cells is not the map."""
    seen: dict[str, Any] = {}
    ask = {"question": "Де найбільше подій?", "tables": TABLES[:1]}
    with serve(upstream(seen)) as url, TestClient(create_app(settings(url))) as client:
        job = finished(client, client.post("/api/ads/jobs", json=ask).json()["job_id"])
        assert job["stage"] == "done" and seen["chat"] == [{"question": ask["question"], "use_llm": False, "period_only": True}]  # no geometry
        assert [b["zones"] for _, b in seen["zone_counts"]] == [[]] and seen["uploads"] == [
            "events_dsa_r8.csv",
            "tables.md",
            "metadata.md",
        ]  # no zones file
        assert "zone_cells" not in seen  # nor their cells
        query = job["ads_query"]
        assert query.count("Question, about the whole map") == 1 and "zone_cells" not in query and "O1 · in zone" not in query and "\nO1\n" in query
        assert "3. Report figures for groups of cells, not tables of raw cell ids." in query and "layer" not in query.split("Rules:")[1]
        assert "`map-wide`" not in query and "Zone lists" not in query and "how it lies in each zone" not in query  # no zone sentence
        assert "# Уся мапа: методика" in seen["prompt"]
        two = ask | {"session_id": SID, "question": "А по місяцях?"}  # a follow-up of a conversation without zones
        assert finished(client, client.post("/api/ads/jobs", json=two).json()["job_id"])["stage"] == "done" and seen["sessions"] == 1
        bare = ask | {"session_id": SID, "question": "Період: 2031-03-01 — 2031-03-31 (включно)\n\n2031-03"}  # no words for the graph
        job = finished(client, client.post("/api/ads/jobs", json=bare).json()["job_id"])
        assert job["stage"] == "done" and len(seen["chat"]) == 2 and "SIG has no insights for this question." in job["ads_query"]
        kept = ask | {"session_id": SID, "zones": [{"id": "Z1", "polygon": POLYGON}]}
        zoned = finished(client, client.post("/api/ads/jobs", json=kept | {"focus": ["Z1"]}).json()["job_id"])  # a question about Z1
        assert zoned["stage"] == "done" and "zone_cells.csv" in seen["files"] and "deleted" not in seen
        # the next one ticks no zone: the whole map again, as if no zone were drawn, and the bridge leaves no zones' file in the session
        job = finished(client, client.post("/api/ads/jobs", json=kept).json()["job_id"])
        assert job["stage"] == "done" and seen["uploads"][-2:] == ["tables.md", "metadata.md"] and len(seen["zone_cells"]) == 1
        assert seen["deleted"] == [f"/workspace/{SID}/zone_cells.csv"] and "zone_cells.csv" not in seen["files"]
        assert job["ads_query"] == query and query.startswith("Question, about the whole map (every row of the tables): ")
        assert "# Уся мапа: методика" in seen["prompt"] and "- Зону не задано: питання стосується всіх рядків таблиць." in seen["prompt"]


def found(
    places: dict[str, Any],
    scope: str = "lisa_points is no cluster",
    shift: str = "points: strong increase, +2.1 sd (median 9 vs 3 overall)",
    **more: Any,
) -> dict[str, Any]:
    """One finding as the task takes it (``merge_findings``): its condition, one shift and how it lies in each asked zone."""
    base = {"pattern_id": "P", "dataset_id": "ds-a", "level": "H3 resolution 8", "filename": "events.csv", "credibility": 6, "layer": ""}
    return base | {"scope": scope, "shift": [shift], "validation": "adjusted p 0.001", "trust": "", "places": places} | more


def test_the_task_tells_only_what_its_insights_use():
    """The task opens with the question and says each thing once: a rule in one place, and of the legend only the
    classes, terms and lines the insights sent have. No insight: no legend and no rule about one."""
    tables = name_tables([TABLES[0] | {"time": "seen_at"}])
    few = found({"Z1": place("few", 0.0, 1.0, 11.4)}, scope="lisa_points is no cluster and neighbours_points_band is q1")

    def ask(findings: list[dict[str, Any]] | None, focus: tuple[str, ...] = ("Z1",), zones: tuple[str, ...] = ("Z1",)) -> str:
        return "".join(p["text"] for p in task.build_query_parts("Q?", tables, list(focus), list(zones), findings))

    query = ask([few])
    assert query.startswith("Question, about zone Z1: Q?\n\nThe data:\n")
    heads = [query.index(h) for h in ("The data:", "Established insights:", "\nO1 · Z1: few\n", "Rules:")]
    assert heads == sorted(heads)  # the question, what the data is, the insights with their legend, the rules
    # a class that says nothing can be told carries no figure to read; only the classes present are explained
    assert "`few` = too few of its events in the zone to tell" in query and "x11.4" not in query and "100%" not in query
    assert not any(f"`{fit}`" in query for fit in ("inside", "concentrated", "map-wide", "elsewhere", "outside", "place not measured"))
    assert "the share of its events in the zone" not in query  # no line of these insights carries the three figures
    # the terms these insights use, a neighbours band with the counter it sums; no other
    assert all(t in query for t in ("lisa_points = ", "neighbours_<counter>_band q1…q4 = ", "points = events in the cell"))
    assert not any(
        t in query
        for t in ("count_<column>", "<column>_mode", "<column>_median", "late_share", "active_days", "context_<layer>_band", "share_<column>")
    )
    assert "`trust`" not in query and "contested" not in query  # no insight sent has a trust line
    assert "A layer's points" not in query and "inside or concentrated in a zone first" not in query  # no layer sent, no insight the zone's own
    # one zone: nothing about several
    assert "overlap" not in query and "several zones" not in query and "side by side" not in query and "gone from the map" not in query
    # each rule in one place
    once = (
        "Do not recompute",
        "word for word",
        "not of a median",
        "is in a zone when its h3_r8 is listed",
        "not its bounds",
        "navigation",
        "by its id",
        "Established insights'",
    )
    assert [query.count(rule) for rule in once] == [1] * len(once), [(rule, query.count(rule)) for rule in once]
    gone = (
        "Read this first",
        "not a suggestion",
        "computed and validated",
        "with your own computations",
        "breakdowns",
        "area of interest",
        "AOI",
        "subgroup",
    )
    assert not any(word in query for word in gone), [word for word in gone if word in query]
    assert "The map is every row of the tables" in query.split("zone_cells.csv")[0]  # what a zone is to the map, before its file

    # every term by what marks it in a condition or a metric's name; a shift's own words (median a vs b, moderate) mark none
    marks = {
        "count kind bar: mild increase, +0.5 sd (median 2 vs 1 overall)": "count_<column>_<value> = ",
        "share kind bar: mild increase, +0.5 sd (median 0.2 vs 0.1 overall)": "share_<column>_<value> = ",
        "kind mode: moderate increase, +1.5 sd (median 2 vs 1 overall)": "<column>_mode = ",
        "depth median: mild increase, +0.5 sd (median 2 vs 1 overall)": "<column>_median = ",
        "seen at late share: mild increase, +0.5 sd (median 1 vs 0.5 overall)": "<time>_late_share ",
        "seen at active days: mild increase, +0.5 sd (median 9 vs 3 overall)": "<time>_active_days = ",
    }
    plain = ask([found({}, scope="kind is bar", shift="depth: moderate increase, +1.5 sd (median 2 vs 1 overall)")], focus=(), zones=())
    assert "SIG's terms" not in plain and "The line after the id" not in plain  # a column's own condition and metric: no term to tell
    for shift, term in marks.items():
        told = ask([found({}, scope="kind is bar", shift=shift)], focus=(), zones=()).split("SIG's terms: ")[1].split("\n")[0]
        assert told.startswith(term) and "; " not in told, (shift, told)  # that term alone
    assert "context_<layer>_band = " in ask([found({}, scope="context_bars_band is q4")], focus=(), zones=())

    # a trust line brings its reading and what a contested insight asks of the report, once
    trusted = ask([few | {"trust": "source F; another source contradicts it"}])
    assert trusted.count("`trust` is how far the insight's source is confirmed") == 1 and trusted.count("contested") == 1
    # several zones: the classes of each, the figures' reading, and what several zones add
    both = ask([found({"Z1": place("inside", 0.9, 0.3, 4.2), "Z2": place("map-wide", 0.1, 0.05, 1.0)})], focus=("Z1", "Z2"), zones=("Z1", "Z2"))
    assert both.startswith("Question, comparing zones Z1, Z2: Q?") and "`inside` = " in both and "`map-wide` = " in both and "`few`" not in both
    assert "the share of its events in the zone" in both and both.count("no trait of the zone") == 1
    assert both.count(", the ones inside or concentrated in a zone first") == 1
    assert both.count("Zones may overlap: a cell can be listed for several.") == 1 and both.count("may lie in their common part only") == 1
    assert both.count("gives each zone's figures side by side") == 1 and both.count("is what they share") == 1
    # a conversation of two zones, a question about one: the file lists both, the question compares none
    lone = ask([few], zones=("Z1", "Z2"))
    assert "every zone of this conversation (Z1, Z2)" in lone and "a cell can be listed for several" in lone and "side by side" not in lone

    # no insight: nothing to read and nothing to forbid; the figures' rule stays
    none = ask([])
    assert (
        "SIG has no insights for these zones." in none
        and "cells where" not in none
        and "recomput" not in none
        and "'Established insights'" not in none
    )
    assert none.rstrip().endswith("Report figures for groups of cells (the zones), not tables of raw cell ids.")
    # the preview, before the ask: the question, the data and the rules, the insights and their legend to come
    preview = ask(None)
    assert "(after the ask)" in preview and "`cells where` is the condition" in preview and "SIG's terms" not in preview and "recomput" in preview


def test_the_bridges_copies_of_the_kernel_agree_with_it():
    """The bridge imports nothing of the repository, so it keeps copies. Its ``wording.PERIOD`` finds what the graph would
    read as a period: a question of periods alone has no words for the graph, which is not asked about it (its words go
    as written, ``period_only``). Its zone fits are the kernel's: the zone's own the same pair, every ranked fit one."""
    samples = "2031-W13, 2031-q1, Q1 2031, 2031-03-24 10:00, 2031-03; not 2019-20, x2031-03, 2031-03-24-1, 12031-03"
    assert [m.group(0) for m in _PERIODS.finditer(samples)] == [m.group(0) for m in PERIOD.finditer(samples)]
    assert task.ZONE_OWN == ZONE_OWN == ZONE_FITS[:2] and set(task.FIT_RANK) - {None} <= set(ZONE_FITS)


def test_a_failed_stage_is_recorded_on_the_job_with_its_code():
    ask = {"question": "Q?", "tables": TABLES[:1], "zones": [{"id": "Z1", "polygon": POLYGON}], "focus": ["Z1"]}
    seen: dict[str, Any] = {}
    with serve(upstream(seen, polls=10**6)) as url, TestClient(create_app(settings(url, ads_job_timeout_s=0.05))) as client:
        job = finished(client, client.post("/api/ads/jobs", json=ask).json()["job_id"])
        assert (job["stage"], job["failed_stage"], job["error"]["code"]) == ("error", "ads", "ads_timeout")
        assert seen["cancelled"] == SID == job["session_id"]  # the job given up is cancelled: the session takes the next question
    seen = {}
    with serve(upstream(seen, flaky=10**6)) as url, TestClient(create_app(settings(url))) as client:  # the status never reads
        job = finished(client, client.post("/api/ads/jobs", json=ask).json()["job_id"])
        assert (job["failed_stage"], job["error"]["code"]) == ("ads", "ads_failed") and seen["cancelled"] == SID  # given up: cancelled
    seen = {}
    with serve(upstream(seen, polls=10**6)) as url, TestClient(create_app(settings(url))) as client:  # the conversation ends meanwhile
        job_id = client.post("/api/ads/jobs", json=ask).json()["job_id"]
        while "query" not in seen:
            time.sleep(0.01)
        assert client.post(f"/api/ads/jobs/{job_id}/cancel").json()["cancelled"] and client.post("/api/ads/jobs/nope/cancel").status_code == 404
        job = finished(client, job_id)
        assert (job["failed_stage"], job["error"]["code"]) == ("ads", "cancelled") and seen["cancelled"] == seen["closed"] == SID
        assert sorted(seen["deleted"]) == [f"/workspace/{SID}/{f}" for f in ("events_dsa_r8.csv", "zone_cells.csv")]  # its tables gone
        assert not client.post(f"/api/ads/jobs/{job_id}/cancel").json()["cancelled"]  # an ended job has nothing to stop
    seen, hold = {}, threading.Event()
    with serve(upstream(seen, hold=hold)) as url, TestClient(create_app(settings(url))) as client:  # it ends while the report is written
        job_id = client.post("/api/ads/jobs", json=ask).json()["job_id"]
        while client.get(f"/api/ads/jobs/{job_id}").json()["stage"] != "joint":
            time.sleep(0.01)
        assert client.post(f"/api/ads/jobs/{job_id}/cancel").json()["cancelled"]
        hold.set()  # the report's one LLM call ends; the job then stops and closes its session
        job = finished(client, job_id)
        assert (job["failed_stage"], job["error"]["code"]) == ("joint", "cancelled") and seen["closed"] == SID
    seen = {}
    with serve(upstream(seen, polls=10**6)) as url:  # the bridge stops while ADS runs the job: cancelled in ADS, the session kept
        with TestClient(create_app(settings(url))) as client:
            client.post("/api/ads/jobs", json=ask)
            while "query" not in seen:
                time.sleep(0.01)
        assert seen["cancelled"] == SID and "closed" not in seen  # the conversation's next question goes on in it
    with serve(upstream({}, final=None)) as url, TestClient(create_app(settings(url))) as client:  # no final report: ADS's stands
        job = finished(client, client.post("/api/ads/jobs", json=ask).json()["job_id"])
        assert job["stage"] == "done" and job["joint_report"] == "" and "503" in job["joint_error"] and job["ads_report"]
    with serve(upstream({}, report="")) as url, TestClient(create_app(settings(url))) as client:
        job = finished(client, client.post("/api/ads/jobs", json=ask).json()["job_id"])
        assert job["error"]["code"] == "ads_failed" and "no report" in job["error"]["detail"]
        gone = ask | {"tables": [{"dataset_id": "ds-gone", "filename": "gone.csv", "resolution": 8}]}
        job = finished(client, client.post("/api/ads/jobs", json=gone).json()["job_id"])
        assert (job["failed_stage"], job["error"]["code"]) == ("search", "sig_failed") and "unknown_dataset" in job["error"]["detail"]
    for fault in ({"docs": "down"}, {"cells": "broken"}):  # the graph fails to give a document, or sends another table for the zones' cells
        seen = dict(fault)
        with serve(upstream(seen)) as url, TestClient(create_app(settings(url))) as client:
            job = finished(client, client.post("/api/ads/jobs", json=ask).json()["job_id"])
            assert (job["failed_stage"], job["error"]["code"]) == ("search", "sig_failed") and "sessions" not in seen  # no ADS session opened
    note = "planted events\n# not a heading\n```not code```"
    about = build_metadata_md(name_tables(TABLES[:1]), {"ds-a": {"dataset": {"description": note}, "columns": {}}})
    # a description alone still goes, one JSON string: its lines and fences cannot open a heading or a code block
    assert about.splitlines()[2:] == ["## events_dsa_r8.csv (events.csv)", json.dumps(note, ensure_ascii=False)]
    with serve(upstream({}, final="no sections")) as url, TestClient(create_app(settings(url))) as client:
        job = finished(client, client.post("/api/ads/jobs", json=ask).json()["job_id"])
        assert job["stage"] == "done" and job["joint_report"] == "" and job["ads_report"]  # the ADS report stands alone
    with serve(upstream({})) as url, TestClient(create_app(settings(url, ads_url="http://127.0.0.1:9"))) as client:
        assert client.get("/api/ads/health").json() == {
            "ok": False,
            "ads": {"reachable": False, "url": "http://127.0.0.1:9"},
            "llm": {"reachable": True, "url": url},
        }
        job = finished(client, client.post("/api/ads/jobs", json=ask).json()["job_id"])
        assert (job["failed_stage"], job["error"]["code"]) == ("ads", "ads_unavailable")
        assert client.post(f"/api/ads/sessions/{SID}/close").json()["closed"] is False  # best effort: the console has moved on
    # a service that does not answer is SIG's while the graph is asked, ADS's after; any other fault is the bridge's own
    assert (error_code(httpx.ConnectError("down"), "search"), error_code(ValueError("bug"), "ads")) == ("sig_failed", "internal_error")


@pytest.mark.browser
def test_the_console_asks_ads_about_a_drawn_zone(cfg, points_csv):
    """The header says whether ADS answers; a drawn zone's popup opens the form (the open dataset and that zone ticked, the
    task previewed), and the ask shows its stages and then the report, a table included, in the ADS tab; the tab's box
    asks the conversation's next question in the same session, New chat closes it. Without the bridge the pill says so
    and the button is off."""
    sync_api = pytest.importorskip("playwright.sync_api")
    exe = chromium()
    if exe is None:
        pytest.skip("no local Chromium for Playwright")
    engine = make_engine(cfg)
    upload_levels(engine, points_csv, geo="auto@8", time="when")  # timed: the period bar is shown
    seen: dict[str, Any] = {}
    table = "## Результати аналізу\n\n| група | рядків |\n|---|---|\n| у зоні | 3 |\n\n## Методологія\n\nполігон"
    # the first cell's hexagon at 1.5 times its size: the zone is that cell, the ring round it lies in the polygon off the zone's cells
    grow = "(k) => { const f = G.data.features[0], [cx, cy] = centre(f); return f.geometry.coordinates[0].map(([x, y]) => [cx + k * (x - cx), cy + k * (y - cy)]); }"
    draw = f"(() => {{ const grow = {grow}; G.map.jumpTo({{ center: centre(G.data.features[0]), zoom: 14 }}); GeoMap.clearZones(); GeoMap.addZone({{ type: 'Polygon', coordinates: [grow(1.5)] }}); GeoMap.openZone(GeoMap.zones()[0].id); }})()"
    off = f"(() => {{ const grow = {grow}; return G.map.project(grow(1.25)[0]); }})()"
    with serve(upstream(seen, polls=2, final=table)) as ads_url, sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe)
        for with_ads in (True, False):
            port, app = stack(engine, ads_url if with_ads else None)
            with serve(app, port=port) as url:
                page = browser.new_page(viewport={"width": 1400, "height": 900})
                errors: list[str] = []
                page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
                page.goto(url)
                page.wait_for_selector("#ads-pill")
                page.click("#view-switch button[data-view='map']")
                page.wait_for_function("G.data && G.map && G.map.loaded() && G.overlay", timeout=60000)
                page.evaluate(draw)
                if not with_ads:  # the person's one chat is the graph's: no ADS to ask, its form never opens
                    assert page.inner_text("#ads-pill") == "ADS вимкнено" and page.is_disabled(".sig-pop .pp-ads")
                    assert page.get_attribute(".sig-pop .pp-ads", "title").startswith("ADS вимкнено.")  # the pill's own state, not «недоступний»
                    page.set_viewport_size({"width": 1280, "height": 900})  # a laptop: the developer's chips fold away, this pill stays
                    assert page.is_visible("#ads-pill")
                    assert page.is_visible(".chat-tabs [data-tab='graph']") and not page.is_visible(".chat-tabs [data-tab='ads']")
                    page.evaluate("openAds()")
                    assert page.evaluate("S.tab === 'graph' && !$('ads-dialog').open")
                    page.close()
                    continue
                assert page.inner_text("#ads-pill") == "ADS активний"
                spot, box = page.evaluate(off), page.locator("#map").bounding_box()
                assert page.evaluate("GeoMap.zones()[0].cells.length") == 1 and page.evaluate("GeoMap.closePopup()")
                page.mouse.move(box["x"] + spot["x"], box["y"] + spot["y"])
                page.wait_for_function("G.map.getCanvas().style.cursor === 'pointer'")  # the polygon says it can be clicked
                page.evaluate("G.zones[0].cells = new Set(['8a2a1072b59ffff'])")  # a zone this map draws no cell of, as on another level
                page.mouse.click(box["x"] + spot["x"], box["y"] + spot["y"])  # the polygon is no popup there and keeps its zone
                assert page.evaluate("GeoMap.zones()[0].cells") == ["8a2a1072b59ffff"] and not page.evaluate("GeoMap.closePopup()")
                page.evaluate(draw)
                assert page.evaluate("GeoMap.closePopup()")
                page.mouse.click(box["x"] + spot["x"], box["y"] + spot["y"])  # anywhere in the polygon opens the zone's popup, not only on its cells
                assert not page.is_visible(".sig-pop .pp-ask") and not page.is_visible(
                    ".chat-tabs [data-tab='graph']"
                )  # the graph's chat: the developer's
                page.click(".sig-pop .pp-ads")
                whole = page.input_value("#ads-question")  # no period chosen: the bar's whole span, its last day included
                assert whole.startswith("Період: 2019-03-04 — 2019-0") and whole.endswith(" (включно)\n\n"), whole
                page.keyboard.press("Escape")  # the form closes alone: the map keeps its zones
                assert page.evaluate("!$('ads-dialog').open && GeoMap.zones().length === 1")
                page.evaluate("S.period = {start: '2026-08-09T06:00', end: '2026-08-10T18:00'}")
                page.mouse.click(box["x"] + spot["x"], box["y"] + spot["y"])
                page.click(".sig-pop .pp-ads")
                assert page.input_value("#ads-question") == "Період: 2026-08-09 06:00 — 2026-08-10 18:00 (кінець не включно)\n\n"
                page.evaluate("S.period = null")
                assert page.evaluate("[...document.querySelectorAll('#ads-tables input')].map((i) => i.checked)") == [True]
                zone = page.evaluate("GeoMap.zones()[0].id")  # the popup's zone, ticked
                assert page.evaluate("[...document.querySelectorAll('#ads-zones input:checked')].map((i) => i.value)") == [zone]
                many = "Object.assign(S.adsZones, Object.fromEntries([...Array(60)].map((_, i) => [`X${i}`, GeoMap.zones()[0].polygon])))"
                ids = page.evaluate(f"{many}; adsBody().zones.map((z) => z.id)")  # a long conversation: the bridge takes 50, the oldest go
                assert len(ids) == 50 and ids[-1] == zone and ids[0] == "X11" and page.evaluate("S.adsZones = {}; true")
                coarser = "G.datasets.push({...G.datasets[0], dataset_id: 'coarser', resolution: G.datasets[0].resolution - 1}); openAds()"
                page.evaluate(coarser)  # another level of the same upload: its rows go once
                assert page.evaluate("[...document.querySelectorAll('#ads-tables input')].map((i) => i.value)") == [page.evaluate("GeoMap.current()")]
                page.evaluate(
                    "S.datasets[GeoMap.current()] = {...S.datasets[GeoMap.current()], cross_layers: ['bars']}; openAds()"
                )  # a link run's layer
                assert page.evaluate("[...document.querySelectorAll('#ads-tables input[data-layer]')].map((i) => [i.dataset.layer, i.checked])") == [
                    ["bars", True]
                ]
                page.uncheck("#ads-tables input:not([data-layer])")
                assert page.evaluate("adsBody().tables") == []  # a layer goes with its own table alone
                assert page.is_disabled("#ads-tables input[data-layer]")  # and its box is off meanwhile
                page.evaluate("delete S.datasets[GeoMap.current()].cross_layers")
                page.evaluate("G.datasets.pop(); openAds()")
                page.wait_for_function("$('ads-preview').textContent.includes('Період:')")  # previewed: the period line alone asks nothing
                assert page.is_disabled("#ads-send")
                page.fill("#ads-question", "Скільки подій у зоні?")
                page.wait_for_function("$('ads-preview').textContent.includes('Скільки подій у зоні?') && !$('ads-send').disabled")
                assert "(after the ask)" in page.text_content("#ads-preview")  # folded: read, not shown
                page.uncheck("#ads-zones input")  # no zone ticked: the whole map's question
                page.wait_for_function("$('ads-preview').textContent.includes('about the whole map') && !$('ads-send').disabled")
                page.check("#ads-zones input")
                page.wait_for_function("!$('ads-preview').textContent.includes('about the whole map')")
                page.fill("#question", "Скільки подій у зоні?")  # the box's text, which the form took
                page.click("#ads-send")
                page.wait_for_function("S.tab === 'ads' && S.chat.at(-1).ads && S.chat.at(-1).ads.stage === 'done'", timeout=30000)
                assert page.input_value("#question") == ""
                card = page.locator(".msg-bot").last
                assert card.locator(".ads-stage.ok").count() == 3 and card.locator(".md-table td").all_inner_texts() == ["у зоні", "3"]
                assert f"зона {zone}" in page.locator(".msg-user").last.inner_text() and page.evaluate("S.adsSession") == SID
                assert page.evaluate("S.chat.at(-1).ads.ads_query") == seen["query"]
                page.evaluate("GeoMap.pick(Object.keys(G.patterns)[0])")  # the person's insight from the map: its focus and card alone
                page.wait_for_function("G.focusId && !$('map-card').hidden")
                page.wait_for_timeout(500)  # a drawer would open after its node's read
                assert page.evaluate("$('drawer').hidden && !S.threads.graph.length")
                table = next(f for f in seen["files"] if f.startswith("points_"))
                assert set(seen["files"]) == {table, "zone_cells.csv", "tables.md", "metadata.md"}  # no row stamps: the zone is its cells
                cell = next(c for c in seen["files"][table].splitlines()[0].split(",") if c.startswith("h3_r"))  # the table's finest cell column
                head, *listed = seen["files"]["zone_cells.csv"].splitlines()
                # the drawn zone's cells alone, on the table's own cell column
                assert head == f"zone_id,{cell}" and {line.split(",")[0] for line in listed} == {zone}
                assert "row_id" not in seen["files"][table].splitlines()[0]  # the graph service's rows: the file's columns and the cells
                page.fill("#question", "А по годинах?")  # the ADS tab's box: the conversation's next question, the same session
                page.press("#question", "Enter")
                page.wait_for_function("S.chat.length === 2 && S.chat.at(-1).ads.stage === 'done'", timeout=30000)
                assert seen["sessions"] == 1 and seen["uploads"].count(table) == 1 and seen["query"].count("А по годинах?") == 1
                asked = page.evaluate("S.adsLast.question")  # headed by the bar's period, as the form heads the first: ADS bounds by it
                assert asked.startswith("Період: 2019-03-04 — ") and asked.endswith("\n\nА по годинах?"), asked
                page.evaluate("S.period = {start: '2026-08-09T06:00', end: '2026-08-10T18:00'}")  # the period changed: the form again
                page.fill("#question", "А вночі?")
                page.press("#question", "Enter")
                assert page.evaluate("$('ads-dialog').open && S.chat.length === 2") and "Змінилося: період." in page.inner_text("#ads-status")
                assert page.input_value("#ads-question").endswith("\nА вночі?") and page.evaluate("S.period = null; $('ads-dialog').close()") is None
                page.click("#new-chat")  # the conversation ends: ADS deletes its tables, the session closes
                page.wait_for_function("!S.adsSession && S.chat.length === 0")
                assert page.is_visible(".chat-tabs [data-tab='ads']")
                page.route("**/api/ads/health", lambda route: route.fulfill(status=502, body="bad gateway"))
                page.evaluate("refreshHealth()")  # the bridge answered on this page before: no answer now is a failure, not a stack without ADS
                assert page.inner_text("#ads-pill") == "ADS недоступний" and seen["closed"] == SID
                assert page.evaluate("S.tab") == "ads"  # a stack with ADS keeps the person's chat while ADS is down
                assert page.evaluate("$('map-tab').hidden = true; syncTabs(); S.tab") == "graph"  # no map, no zone to ask ADS about
                page.evaluate("$('map-tab').hidden = false; syncTabs()")
                page.fill("#question", "А тепер?")
                page.press("#question", "Enter")  # ADS down: the turn says so at once, the text not left behind
                assert page.evaluate("S.chat.at(-1).ads.error.code") == "ads_unavailable" and page.input_value("#question") == ""
                assert not errors, errors
                page.close()
        browser.close()
