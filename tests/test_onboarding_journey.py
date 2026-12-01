"""The onboarding journey end to end (docs/08_interface.md §8.2): a person's own file of events read with nothing typed —
no level (``@auto``), no date column (``time=auto``) —, another type's dated points added as its layer from the rail with
one event type picked and nothing else, a free-text document attached; the link admits the insight that needs the
picked type, and each chat is given the document's text as one quoted value."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from insight_graph_service.core.workspace import TERMINAL

DEMO = Path(__file__).resolve().parent.parent / "data" / "demo"
ABOUT = 'Події міста за рік.\nКожен рядок — одна подія з датою, місцем і типом; тип — як у реєстрі, "як є".'


@pytest.mark.browser
def test_a_person_reaches_a_layer_insight_with_one_type_picked_and_nothing_else_set(cfg):
    """The shipped crimes as one's own file (nothing filled in for it) read at the level and with the date column their
    values give; the shipped crashes as a new file in *+ Додати шар* — its date by its values too —, the theft type
    the one pick, the disk left on its default; the run admits a count of thefts on the crashes' band, which a run
    without the type cannot hold; a free-text document on the upload; a question to the graph's chat cites that
    insight and its prompt quotes the document, and a question to ADS sends the document quoted in ``metadata.md``."""
    sync_api = pytest.importorskip("playwright.sync_api")
    import httpx
    from conftest import make_engine, serve, stack
    from dev import chromium
    from test_ads_bridge import upstream

    exe = chromium()
    if exe is None:
        pytest.skip("no local Chromium for Playwright")
    engine = make_engine(cfg)

    def finished(**match: Any) -> dict[str, Any]:
        deadline = time.time() + 300
        done: list[dict[str, Any]]
        while not (done := [b for b in engine.ws.list_batches() if all(b.get(k) == v for k, v in match.items()) and b["status"] in TERMINAL]):
            assert time.time() < deadline, f"no finished batch with {match}"
            time.sleep(0.5)
        return done[-1]

    seen: dict[str, Any] = {}
    quoted = json.dumps(ABOUT, ensure_ascii=False)
    with serve(upstream(seen)) as ads_url:
        port, app = stack(engine, ads_url)
        with serve(app, port=port) as url, httpx.Client(base_url=url, timeout=120) as client, sync_api.sync_playwright() as p:
            page = p.chromium.launch(executable_path=exe).new_page(viewport={"width": 1500, "height": 900})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"{url}/")
            page.wait_for_function("typeof S !== 'undefined' && S.batches", timeout=20000)
            page.click("#add-btn")
            page.set_input_files("#file", str(DEMO / "chicago_crimes.csv"))  # one's own file: nothing of the shipped set filled in
            page.wait_for_function("document.getElementById('role-events').checked", timeout=5000)  # its header proposes events
            assert page.is_checked("#role-events") and page.is_checked("#use-time") and page.input_value("#time") == "auto"
            page.click("#upload-btn")
            base = finished(filename="chicago_crimes.csv", level="9")
            assert base["status"] == "READY" and base["time"] == "crime_date" and base["time_selection"]["chosen"] == "crime_date"
            page.wait_for_function("document.querySelector('.ds-time')?.textContent.includes('час: crime_date · авто')", timeout=30000)
            page.click(".ds-link")
            assert page.input_value("#link-ring") == "1" and page.is_checked("#link-use-time")  # the defaults, left as they are
            page.set_input_files("#link-file", str(DEMO / "chicago_crashes.csv"))  # another type's points, with their dates
            page.click("#link-dd summary")
            page.click(".tp-opt:has(.tp[data-v='crime=theft'])")  # the one choice: the type to count
            page.click("#link-title")
            page.click("#link-go")
            layer = finished(filename="chicago_crashes.csv", status="LAYER")
            assert layer["time"] == "crash_date"  # the layer's date by its values
            run = finished(cross=[layer["upload_id"]])
            assert (run["status"], run["level"], run["context_ring"]) == ("READY", "9", 1)  # the base's finest level, the default disk
            theft = [x for x in engine.ws.patterns() if x["dataset_id"] == run["dataset_id"] and x["target"] == "count_crime_theft"]
            assert theft and all(any(c["attribute"] == "context_chicago_crashes_band" for c in x["conditions"]) for x in theft)
            with page.expect_file_chooser() as chooser:  # free text: the dataset's description, written on the upload's readings
                page.click(".ds-group[data-upload] .ds-doc >> nth=0")
            chooser.value.set_files(files=[{"name": "about.txt", "mimeType": "text/plain", "buffer": ABOUT.encode()}])
            page.wait_for_selector(".ds-docs", timeout=20000)
            assert "документ · текст" in page.inner_text(".ds-docs")
            question = engine.graph().nodes[theft[0]["id"]]["label"]
            cited = {c["pattern_id"] for c in client.post("/api/search", json={"question": question}).json()["citations"].values()}
            assert theft[0]["id"] in cited and quoted in engine.search(question).payload().evidence_prompt  # the graph's chat
            ask = {
                "question": "Де найбільше крадіжок біля аварій?",
                "tables": [{"dataset_id": base["dataset_id"], "filename": "chicago_crimes.csv", "resolution": 9}],
            }
            job = client.post("/api/ads/jobs", json=ask).json()["job_id"]
            deadline = time.time() + 120
            while (state := client.get(f"/api/ads/jobs/{job}").json())["stage"] not in ("done", "error"):
                assert time.time() < deadline, state
                time.sleep(0.2)
            assert state["stage"] == "done" and quoted in seen["files"]["metadata.md"]  # ADS's chat: the same text, quoted
    assert not errors, errors
