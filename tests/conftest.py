"""Shared fixtures (docs/10_verification.md §10.1).

* the hashing double (``doubles.HashingEmbedder``): fast, offline, deterministic — used by most contract tests;
  ``make_engine`` injects it.
* ``model`` marker: tests that need the bundled Qwen3 embedding model; skipped automatically when it is missing.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from doubles import HashingEmbedder
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from scratch import serve, weekly_retail

from evidence_narrator_service.llm_client import LLMResponse
from graph_query_engine.evidence import EvidenceItem
from insight_contracts import Condition, Insight
from insight_graph_service.core.demo import generate_retail_dataset
from insight_graph_service.core.settings import load_settings
from insight_graph_service.core.workspace import TERMINAL


@pytest.fixture
def llm_stub():
    """An OpenAI-compatible endpoint on a local port: ``GET /v1/models`` lists one model; ``POST /v1/chat/completions``
    records ``{"body", "auth"}`` and answers — a 500 for the message "fail", a 429 with Retry-After for "busy".
    Yields (base URL ending in /v1, the recorded requests)."""
    app = FastAPI()
    seen: list[dict[str, Any]] = []

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": "gemma4:latest"}]}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        seen.append({"body": body, "auth": req.headers.get("authorization")})
        last = body["messages"][-1]["content"]
        if last == "fail":
            return JSONResponse({"error": {"message": "boom"}}, status_code=500)
        if last == "busy":
            return JSONResponse({"error": {"message": "rate limited"}}, status_code=429, headers={"Retry-After": "7"})
        reply = {"role": "assistant", "content": "Observations: margin is lower [P1]."}
        return {"model": body.get("model", "gemma4:latest"), "choices": [{"message": reply}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    with serve(app) as url:
        yield f"{url}/v1", seen


def pytest_addoption(parser):
    parser.addoption("--update-golden", action="store_true", help="rewrite tests/golden/ from the current code (test_golden.py)")


@pytest.hookimpl(tryfirst=True)  # before xdist reads the groups
def pytest_collection_modifyitems(config, items):
    from attractor_topology.encoder import model_folder
    from insight_graph_service.core.model_store import problems

    for item in items:  # one worker loads the model, not every worker its own copy
        if "model" in item.keywords:
            item.add_marker(pytest.mark.xdist_group("model"))
    folder = model_folder(load_settings().topology.model_dir)
    if not problems(folder, hashes=False):
        return
    skip = pytest.mark.skip(reason=f"embedding model missing or incomplete in {folder}")
    for item in items:
        if "model" in item.keywords:
            item.add_marker(skip)


class FakeLLM:
    """Deterministic stand-in for Gemma 4: cites the first evidence keys it sees."""

    model = "fake-gemma"

    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.prompts: list[str] = []

    def health(self, **_):
        return {"reachable": self.ok, "model": self.model, "model_available": self.ok}

    def generate(self, system: str, user: str) -> LLMResponse:
        self.prompts.append(user)
        if not self.ok:
            return LLMResponse("", self.model, False, 0.01, error="ConnectError: offline")
        keys = re.findall(r"^\[(P\d+)\]", user, flags=re.M)[:3]
        cites = "".join(f"[{k}]" for k in keys)
        return LLMResponse(
            f"Observations: the retrieved subgroups show the shift {cites}.\nInterpretation (hypotheses): associated, not causal.",
            self.model,
            True,
            0.01,
        )


HOT = (36.5, -119.25)  # the planted cluster: many points, mostly by phone, late in the period
EPOCH = np.datetime64("2019-03-04")  # the synthetic territory and epoch of scripts/perf_benchmark.py (CALIFORNIA, EPOCH)


def geo_frame(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_bg, n_hot = 3000, 3000
    lat = np.concatenate([rng.uniform(36.25, 36.75, n_bg), rng.normal(HOT[0], 0.05, n_hot)])
    lon = np.concatenate([rng.uniform(-119.5, -119.0, n_bg), rng.normal(HOT[1], 0.07, n_hot)])
    hot = np.r_[np.zeros(n_bg, bool), np.ones(n_hot, bool)]
    days = np.where(hot, rng.integers(15, 31, len(hot)), rng.integers(0, 31, len(hot)))
    return pd.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(len(hot))],
            "latitude": lat,
            "longitude": lon,
            "when": EPOCH + days.astype("timedelta64[D]"),
            "channel": np.where(rng.random(len(hot)) < np.where(hot, 0.8, 0.2), "phone", "web"),
            "sector": np.where(lat > 36.5, "north", "south"),
            "load": rng.normal(10, 2, len(hot)) + 4 * hot,
        }
    )


@pytest.fixture
def points_csv(tmp_path: Path) -> Path:
    """``geo_frame()`` as ``points.csv``: the geo tests' upload."""
    path = tmp_path / "points.csv"
    geo_frame().to_csv(path, index=False)
    return path


def upload_levels(engine, path: Path, **options) -> list[dict[str, Any]]:
    """``Engine.upload`` of ``path`` with ``options`` (``geo``, ``table``, ...), every level processed in turn as the service's
    worker does."""
    with path.open("rb") as f:
        return [engine.process(r["batch_id"]) for r in engine.upload(path.name, f, **options)]


def rewrite_patterns(engine, rows: list[dict[str, Any]]) -> None:
    """Rewrite the journal's pattern records as an attacker editing the file would (``rows`` the records, edited)."""
    engine.ws.journal.chunks_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def stale_snapshot(engine) -> None:
    """Mark the saved snapshot as of another version, so the next start rebuilds it from the journal."""
    engine.ws.save_graph({**engine.ws.load_graph(), "version": 0})


@pytest.fixture(scope="session")
def demo_df():
    return generate_retail_dataset(5000, seed=7)


@pytest.fixture(scope="session")
def demo_csv(tmp_path_factory, demo_df):
    """The demo as a CSV with the same bytes on every OS: the dataset id hashes the file, and pandas ends lines with
    ``os.linesep`` by default, so CRLF on Windows would give other dataset and pattern ids than ``tests/golden/``."""
    path = tmp_path_factory.mktemp("data") / "retail_synthetic.csv"
    demo_df.to_csv(path, index=False, lineterminator="\n")
    return path


@pytest.fixture(scope="session")
def timed(tmp_path_factory):
    """The weekly demo uploaded with its time column through the graph service (hashing double): the engine and the
    batch record — shared, read-only use."""
    folder = tmp_path_factory.mktemp("timed")
    engine = make_engine(make_config(folder / "ws"))
    with weekly_retail(folder).open("rb") as f:
        (record,) = engine.upload("weekly.csv", f, time="when", grid="week")
    record = engine.process(record["batch_id"])
    assert record["status"] == "READY", record.get("error")
    return engine, record


def toy_insight(scope, shifts, **fields) -> Insight:
    """A test Insight: ``scope`` [(column, value)] in order, ``shifts`` Shift records. Target, baseline, local and
    effect follow the first shift; the other statistics are neutral, and any field can be overridden."""
    first = shifts[0]
    values = {
        "id": "P-x",
        "dataset_id": "d",
        "batch_id": "b",
        "conditions": tuple(Condition(k, v) for k, v in scope),
        "expression": "e",
        "target": first.metric,
        "shifts": tuple(shifts),
        "support": 100,
        "support_fraction": 0.1,
        "baseline": first.global_median,
        "local": first.local_median,
        "effect_size": first.robust_z,
        "sd_score": 1.0,
        "sd_raw_score": 1.0,
        "emm_score": 0.0,
        "volume_utility": 0.2,
        "stability": 0.9,
        "p_value": 1e-9,
        "p_adjusted": 1e-6,
        "drivers": (),
        "row_hash": fields.get("id", "P-x"),
    }
    return Insight(**{**values, **fields})


def evidence_item(**fields: Any) -> EvidenceItem:
    """A test EvidenceItem: the fields a test names, the others empty."""
    blank: dict[str, Any] = {"key": "", "pattern_id": "", "role": "seed", "headline": "", "scope": [], "target": "", "phenomenon_type": ""}
    blank |= {"statistics": {}, "scope_text": "", "shift_text": [], "relationship": "", "path": [], "path_text": "", "validation": ""}
    blank |= {"attractors": [], "transversal_only": False, "provenance": {}}
    return EvidenceItem(**(blank | fields))


class Crash(BaseException):
    """The process dies mid-write: no except-handler runs (the recovery and deletion tests raise it)."""


def settled(engine, **match: Any) -> dict[str, Any]:
    """The latest finished batch whose record holds every ``match`` value: a browser test's wait on what the console
    queued."""
    deadline = time.time() + 300
    done: list[dict[str, Any]]
    while not (done := [b for b in engine.ws.list_batches() if all(b.get(k) == v for k, v in match.items()) and b["status"] in TERMINAL]):
        assert time.time() < deadline, f"no finished batch with {match}"
        time.sleep(0.5)
    return done[-1]


def wait_batch(client, batch_id: str, timeout: float = 60) -> dict[str, Any]:
    """``GET /api/batches/{id}`` until the batch is terminal; fails after ``timeout`` seconds. A batch the app's worker
    runs ends inside its test: one running on would meet the next test's patches."""
    deadline = time.monotonic() + timeout
    record: dict[str, Any]
    while (record := client.get(f"/api/batches/{batch_id}").json())["status"] not in TERMINAL:
        assert time.monotonic() < deadline, f"batch {batch_id} still {record['status']}"
        time.sleep(0.1)
    return record


def pick_dataset(page, dataset_id: str) -> None:
    """Show one dataset as a person does, by its row in the rail; ``""`` clicks the shown one again: every dataset."""
    current = page.input_value("#dataset-filter")
    if dataset_id != current:
        page.click(f"#batches .ds[data-ds='{dataset_id or current}'] .ds-pick")


def stack(engine, ads_url: str | None = None):
    """The graph service and the narrator with the fake LLM on one local port, as the console reaches them (the browser
    tests), with the ADS bridge in front of ``ads_url`` when given; the services are imported here, so a library test
    never loads them."""
    from dev import compose
    from scratch import free_port

    from evidence_narrator_service.app import create_app as create_narrator
    from evidence_narrator_service.settings import NarratorSettings
    from insight_graph_service.server.app import create_app

    port = free_port()
    here = f"http://127.0.0.1:{port}"
    narrator = create_narrator(NarratorSettings(insight_graph_url=here), llm=FakeLLM())
    bridge = None
    if ads_url:
        from ads_bridge_service.app import create_app as create_bridge
        from ads_bridge_service.settings import AdsSettings

        bridge = create_bridge(AdsSettings(ads_url=ads_url, ads_llm_url=ads_url, ads_graph_url=here, ads_narrator_url=here, ads_poll_s=0.05))
    return port, compose(create_app(engine), narrator, bridge)


def make_config(workspace: Path, **overrides):
    overrides.setdefault("neo4j_enabled", False)
    return load_settings(workspace_dir=workspace, **overrides)


def make_engine(config, *, embedder="hashing", recover: bool = True):
    """An Engine for tests: the hashing double unless ``embedder=None`` (the bundled Qwen) or another embedder."""
    from insight_graph_service.core.engine import Engine

    return Engine(config, embedder=HashingEmbedder() if embedder == "hashing" else embedder, recover=recover)


def ask(engine, question: str, llm=None):
    """A chat answer composed in-process as the two services compose it over HTTP: the engine's evidence, narrated."""
    from evidence_narrator_service.narration import answer

    return answer(engine.evidence(question), llm)


@pytest.fixture
def cfg(tmp_path):
    """The settings of a fresh workspace (``make_config``): what a test restarts an engine with."""
    return make_config(tmp_path / "ws")


@pytest.fixture
def engine(cfg):
    """A fresh engine on its own workspace (hashing double)."""
    return make_engine(cfg)


@pytest.fixture(scope="session")
def hashed_engine(tmp_path_factory, demo_csv):
    """Engine with the synthetic demo ingested (hashing double) — shared, read-only use."""
    engine = make_engine(make_config(tmp_path_factory.mktemp("ws_hash")))
    record = engine.ingest_file(demo_csv)
    assert record["status"] == "READY", record.get("error")
    return engine


@pytest.fixture(scope="session")
def model_engine(tmp_path_factory, demo_csv):
    """Engine with the synthetic demo ingested using the bundled Qwen3 embedding model."""
    engine = make_engine(make_config(tmp_path_factory.mktemp("ws_model")), embedder=None)
    record = engine.ingest_file(demo_csv)
    assert record["status"] == "READY", record.get("error")
    return engine
