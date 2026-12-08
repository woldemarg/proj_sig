# 12. Architecture — bounded contexts and services

> **In one paragraph.** SIG has four libraries and four services of its own, plus Neo4j.
>
> **The libraries:**
> - **`insight_contracts`**, the shared kernel. It holds the insight, the graph vocabulary, the text an insight reads as, and the evidence payload, all in the standard library only.
> - **`subgroup_miner`** turns a table into validated, weighted insights.
> - **`attractor_topology`** turns insights into vectors and a living set of latent attractors.
> - **`graph_query_engine`** turns a question over a compiled graph into evidence.
>
> Each library imports only the kernel, so each can be lifted into another project.
>
> **The services:**
> - **`insight_graph_service`** composes the three libraries over one workspace. It owns the batch lifecycle, the dual graph and the Neo4j mirror, and serves the evidence for a question.
> - **`evidence_narrator_service`** turns that evidence into a checked answer through the LLM.
> - **`llm_model_broker`** holds the upstream model and its key.
> - **`sig_web_console`** serves the UI and is the single origin for both APIs.
>
> Compose starts them in dependency order, and a test enforces every allowed import.

**Code** the packages below, `compose.yaml`, the `Dockerfile` of each service, `pyproject.toml` and `uv.lock` · **Tests** `tests/test_architecture.py`, `tests/test_*_standalone.py`, `tests/test_narrator.py`, `tests/test_llm_model_broker.py`, `scripts/compose_check.py` · **Previous** [11. Reference](11_reference.md) · **Next** [13. Trust and integrity](13_trust.md)

---

## 12.1 Bounded contexts

| Package | Context | Owns | Owning chapter |
|---|---|---|---|
| `insight_contracts/` | shared kernel (standard library only) | `insight` (`Condition`, `Shift`, `Insight`, `Rejection`, `pattern_id`, `record_digest`, `SpatialProvenance`, `PhenomenonThresholds`), `graph` (edge types and planes, node ids, `SNAPSHOT_VERSION` and the snapshot schema), `text` (how an insight reads: scope, shift, correlation and validation phrases), `wording` (the Ukrainian terms and readings people see), `payload` (`EvidencePayload`) | [3](03_insights.md), [6.2](06_graph_and_storage.md#62-the-graph-schema) |
| `subgroup_miner/` | subgroup and phenomenon discovery | `ingestion` (read, validate, bands), `spatial` (the geo option: points → H3 cells, neighbourhood conditions, Moran's I, the n_eff correction, and `parse_times`, the one reading of a date column; imports `h3`), `spatial_plane` (`derive_spatial`, the spatial plane derived at the commit, a table level placed by its geo level, and the map's geometry: `geometry_to_cells` / `zone_measures`, a map zone of a question and how each pattern lies in it, footprints, cell boundaries, WKT), `discovery` (profiling, closed intents, pruning, bootstrap validation, insight records), `temporal` (the calendar grid of a time column, each insight's series, its smoothing and events), `selection` (validity rules R1–R3, evidence weight), `lattice` (SPECIALIZES / SIBLING / CONTRASTS), `describe` (insights as LLM context), `vendor/eda/` | [2](02_discovery.md), [3](03_insights.md) |
| `attractor_topology/` | representation and the living attractor space | `canonical` (the embedding inputs), `encoder` (Qwen3-Embedding-0.6B, tripartite vectors), `ontology` (OMP extraction, EMA centroids, mutual-kNN links, ACTIVATES records; its state in the folder it is given), `models` (`CanonicalInsight`, `EmbeddingSpec`, versions), `vendor/lac/` | [4](04_representation.md), [5](05_latent_anchors.md) |
| `graph_query_engine/` | grounding, seeds, transversal search, evidence | `graph` (`DualGraph`, the read model of a snapshot; `LatentFrame`), `question` (parse, literal catalog, grounding), `seeds`, `traversal`, `vertical` (the scale chain of a geo pattern, the ZONES), `temporal` (a calendar period in the question, an insight's time line and time score), `evidence` (the prompt and the deterministic summary), `search` (one question over a `CommittedState`; `SearchResult.payload()`), `ports` (the embedder shape it needs) | [7](07_question_answering.md) |
| `insight_graph_service/` | the aggregate root: graph lifecycle and persistence | `core/` has no web framework: `settings` (one environment for every package), `engine` (batches, admission, deletion, reset, the committed read state, `evidence`), `geo_views` (the map's reads: cells, overlay, an insight's points, the upload's insights projected on a level's cells, the window, a zone's place scores, the GeoSPARQL export), `uploads` (the levels of one upload and the version it replaces), `verify` (an insight recomputed from its stored upload), `errors` (`PipelineError`), `batch` (admission R4/R7, journal records, metrics), `snapshot` (the dual-graph compiler, incl. co-memberships and CO_OCCURS links), `workspace` + `chunk_journal` + `fileio` (the file workspace), `neo4j_mirror` + `cypher/`, `demo`, `model_store`. `server/` holds `app` (the HTTP API) and `views` (graph, node and sphere JSON) | [6](06_graph_and_storage.md), [9](09_operations.md) |
| `evidence_narrator_service/` | grounded verbalisation | `narration` (the system prompt, the LLM-or-summary answer, the citation check, the footer), `llm_client` (OpenAI-compatible), `settings`, `app` | [7.5](07_question_answering.md#75-the-language-model-and-citation-check) |
| `llm_model_broker/` | the upstream model | one OpenAI-compatible endpoint; the provider, the model, its key and the provider routing | [12.4](#124-services-and-contracts) |
| `ads_bridge_service/` | a zone's question handed to ADS (the agentic data-science service) | `task` (the texts: the task — the question, the rules a figure follows, the insights as established facts with the legend they need, the rules of the work —, the dictionary of the tables in `tables.md`, the uploader's column documents, the final report's methodology), `app` (the job: the graph's evidence, the tables' rows, the zones' cell lists when a zone is asked, the ADS session and the final report), `settings` (`AdsSettings`) | [12.4](#124-services-and-contracts), [8.8](08_interface.md#88-a-zones-question-to-ads) |
| `sig_web_console/` | presentation and ingress | the static UI (graph, sphere, table, map, chat), the third-party Cytoscape.js, plotly.js, MapLibre GL JS and the offline basemap it ships (`PROVENANCE.md`), `nginx.conf` | [8](08_interface.md) |

**Where new code goes.** No file outgrows 1,000 lines (`tests/test_architecture.py` checks every Python and JavaScript file outside the console's third-party browser libraries), and a new concern joins the module that owns it rather than `engine.py`, which orchestrates the batch lifecycle, deletion, reset and the committed state. The map's reads are `core/geo_views.py`, handed out by one guarded engine method (`Engine.maps()`: a `MapReads` over the commit's graph), so a new map read adds no engine method; the derived spatial structure and its placement rules `subgroup_miner/spatial_plane.py`, the cell table and its statistics `subgroup_miner/spatial.py`; the snapshot and anything memoised per dataset `core/snapshot.py`; the Neo4j mirror and its diff `core/neo4j_mirror.py`; locks and the file layout `core/workspace.py`; how the embedder batches and releases the model `attractor_topology/encoder.py`; a parsed table shared by the levels of one upload `subgroup_miner/ingestion.py`. A fact readers derive from one commit is kept with `DualGraph.memoised`, which builds it once however many requests ask at the same time.

**Thresholds shared by three packages.** The miner, the topology and the query engine must agree on what makes a measurement part of a phenomenon. `PhenomenonThresholds` (`MIN_EMM_SCORE`, `WEIGHT_EMM_REF`, `MIN_COMPONENT_Z`) carries those values, together with the predicates that use them. The service's `load_settings` builds one instance and hands it to every package config. `Settings` refuses three that differ.

## 12.2 Dependency direction

```text
insight_contracts                       <- every package below (standard library only)
subgroup_miner, attractor_topology, graph_query_engine  -> insight_contracts only
insight_graph_service.core              -> the three libraries; no web or HTTP framework; only neo4j_mirror imports the driver
insight_graph_service.server            -> core (+ attractor_topology, graph_query_engine for types)
evidence_narrator_service               -> insight_contracts; reaches the graph service and the broker over HTTP
llm_model_broker                        -> nothing from the repository
ads_bridge_service                      -> nothing from the repository; reaches the narrator, the graph service and ADS over HTTP
```

`tests/test_architecture.py` holds this table with each package's allowed third-party modules. It resolves relative imports and fails on any import outside it.

## 12.3 Using a library on its own

| Use | Library | Example |
|---|---|---|
| statistical context for an LLM prompt from a table | `subgroup_miner` | `subgroup_miner/README.md`: `load_dataset` → `run_discovery` → `build_insights` → `select_insights` → `describe` |
| vectors and latent anchors for insights from any source | `attractor_topology` | `attractor_topology/README.md`: `canonicalize` → `InsightEncoder.encode` → `LatentOntology.ingest` |
| evidence for a question over a compiled graph | `graph_query_engine` | `graph_query_engine/README.md`: `search(question, CommittedState(...), encoder, QueryConfig())` → `payload()` |

The libraries are folders, not pip packages. Another project copies a folder, or puts the repository root on its `PYTHONPATH`, together with `insight_contracts/`, and installs the folder's dependency group from the root `pyproject.toml` (`miner`, `topology`, `query`). The `graph` group includes the three, so each dependency is listed once.

## 12.4 Services and contracts

| Service | Routes |
|---|---|
| graph service (`python -m insight_graph_service.server`; port 8000 in the stack) | `GET /api/health`, `GET /api/batches[/{id}]`, `POST /api/upload`, `POST /api/demo`, `POST /api/demo/geo`, `GET /api/demo/datasets` (the shipped datasets), `GET /api/graph`, `GET /api/nodes/{id}`, `POST /api/patterns/{id}/verify` (an insight recomputed from its stored upload), `GET /api/sphere` (projected points and edges, JSON), `GET /api/geo`, `GET /api/geo/{dataset}/cells|counts|overlay|patterns/{pattern}|projected|window` (the map's cells, their points in a period, the graph's regions, trust and scale over them, an insight's points, the upload's other levels on the map, the insights of a view), `GET /api/geo/{dataset}/rows`, `POST /api/geo/{dataset}/zone_counts|zone_cells` and `POST /api/geo/places` (the ADS bridge's tables, a zone's counts and cells, where insights lie in drawn zones), `PATCH /api/datasets/{id}` (source, reliability, indicators, glossary, the metadata document, supersedes), `GET /api/datasets/{id}/metadata` (the metadata document as stored, which the ADS bridge reads), `GET /api/datasets/{id}/rejections` (the refused findings), `DELETE /api/datasets/{id}`, `DELETE /api/uploads/{id}`, `PATCH /api/uploads/{id}` (a layer hidden or shown), `POST /api/crosstype` (a layer link's run), `POST /api/reset`, `POST /api/search` (the evidence for one question, optionally a map zone, a reference date `as_of` and a `period`), `GET /api/export/geosparql.ttl` (the graph as GeoSPARQL Turtle) |
| narrator (`python -m evidence_narrator_service`) | `POST /api/chat/query` (`{question, use_llm}`, an optional map zone, an optional `as_of`, an optional `period` and `period_only`, all passed to `/api/search` as given → the answer), `GET /api/chat/health` (always 200: the LLM and the graph service) |
| broker (`python -m llm_model_broker`) | `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` |
| ADS bridge (`python -m ads_bridge_service`) | `GET /api/ads/health` (`{ok, ads, llm}`: whether the ADS orchestrator and its LLM gateway answer), `POST /api/ads/preview` and `POST /api/ads/jobs` (`{question, tables: [{dataset_id, filename, resolution, layer?}], zones: [{id, polygon}], focus: [id], session_id?, period?}`: `layer` a link run's layer by name (never the first table), `zones` every zone of the conversation, `focus` the question's 0–5 (none: the whole map), `session_id` the conversation's ADS session after its first question, `period` the console's period bar as `[start, end)`; the first table is the base, the rest its context layers; 202 `{job_id}`), `GET /api/ads/jobs/{id}` (`{stage: search \| ads \| joint \| done \| error, session_id, timings, insights, ads_query, ads_report, joint_report, joint_error, error: {code, detail}, failed_stage}`), `POST /api/ads/jobs/{id}/cancel` (`{job_id, cancelled}`: a running job stops at its next step and closes the session it holds), `POST /api/ads/sessions/{id}/close` (`{session_id, kept, closed}`, `kept` the tables ADS did not delete); at most 50 zones a question, distinct tables, zones and focus (422). It holds no conversation: the console sends the session id with each question. It calls the narrator's `POST /api/chat/query` once without a geometry when no zone is asked (and not at all when such a question has no words left besides its periods), else twice per asked zone, with the question and alone, its polygon as `geometry`, the `period` and `use_llm: false`, and the graph service's `POST /api/geo/places` (the findings' places in every asked zone), `POST /api/geo/{dataset}/zone_counts` (each table's rows per zone, by cell), for a question that asks a zone the base table's `POST /api/geo/{dataset}/zone_cells` (the conversation's zones as cell lists) and, once per session and table, `GET /api/geo/{dataset}/rows` (each with `layer` for a layer), and per question each non-layer table's `GET /api/datasets/{dataset}/metadata` (the dataset id quoted as one path segment); of ADS it uses `POST /sessions`, `/sessions/{id}/datasets`, `/sessions/{id}/jobs`, `/sessions/{id}/jobs/cancel`, `GET /sessions/{id}/status`, `GET /sessions/{id}/sources`, `POST /sessions/{id}/sources/delete`, `POST /sessions/{id}/close` and the gateway's `POST /v1/chat/completions` |

**`EvidencePayload`** (`insight_contracts/payload.py`) is the whole contract between the graph service and the narrator:
- `question`.
- `graph_empty`: `true` while the graph holds no insight (an ordinary state).
- `evidence_prompt`: the LLM-ready evidence.
- `evidence_summary`: the deterministic, cited observation lines, which the narrator frames as the answer when no LLM answers.
- `citations`: the citation manifest, each `P#` → `{pattern_id, expression, dataset_id, filename, batch_id}`.
- `view`: what the console draws: `evidence` (the cards, with `parsed`: targets, direction, conditions, grounding), `traversal` (with the baselines) and `highlight` (node and edge ids per group: `seeds`, `traversed`, `anchors`, `evidence`, `edges`, `transversal_only`).
- `metrics`: `retrieval_s`, `seed_count`, `traversal_depth`, `visited_states`, `retrieved_evidence`, `anchors_visited`.

The narrator reads the prompt, the summary, the citation manifest and the metrics. Its answer, `QAResult`, carries `view` untouched for the console:
- `question`, `answer`, `answer_mode` (`llm`, `fallback` or `empty`).
- `llm`: `{model, ok, latency_s, error[, usage]}`.
- `citations`: `{cited [{key, pattern_id}], unknown, uncited, grounded}`.
- `prompt`: the evidence prompt the model is shown.
- `view`: the payload's `view` as received.
- `metrics`: the payload's metrics plus `total_s`, `llm_latency_s` and `prompt_chars`.
- `provenance_footer`.

A missing field fails `EvidencePayload.from_dict`, and the narrator answers 502: a broken contract is an error, not a silent default.

**Status semantics:**
- **An empty graph is an ordinary state.** `/api/search` answers 200 with `graph_empty: true`, and the narrator answers 200 with `answer_mode: "empty"`.
- **A workspace that cannot answer** gets 409 with `{detail, code}`; `code` is `representation_mismatch` or `workspace_degraded`. The narrator passes it through as sent.
- **Every refusal of the graph service** ([9.4](09_operations.md#94-error-codes)) has the body `{detail, code}`: 413 for `file_too_large`, 404 for `unknown_dataset` and `unknown_upload`, 400 for `invalid_options`, 409 for every other code (`busy`, `workspace_degraded`, `representation_mismatch`, `rollback_pending`, …). An unexpected error answers 500 with `code: internal_error`.
- **A graph service that does not answer** within `INSIGHT_GRAPH_TIMEOUT_S` gives a 504 from the narrator.
- **A client gone** before the evidence arrives (the console cancelled the question) gets an empty 499 from the narrator: no LLM call, no query log line.
- **An unreachable graph service**, any other status from it, or a payload that breaks the contract gives a 502 from the narrator.

**The broker** replaces the request's `model` with the configured one. Every other field (`temperature`, `max_tokens`, `top_p`, `stop`, `response_format`, …) is forwarded as sent. `stream: true` and a malformed body are refused with a 400, not FastAPI's 422. The broker adds the bearer key and, for OpenRouter, the pinned provider order without fallbacks. Error statuses:

| Situation | Status |
|---|---|
| Upstream client error | kept as sent, with `Retry-After` (a 429 stays a 429) |
| Upstream server error | 502 |
| Timeout | 504 |
| Missing settings | 503 |

Error bodies have the OpenAI shape `{"error": {"message", "type"}}`.

| Broker setting | Default | Meaning |
|---|---|---|
| `GEMMA_BASE_URL` | — (required) | upstream base URL, e.g. `https://openrouter.ai/api/v1`, or a local Ollama / LM Studio |
| `GEMMA_MODEL_NAME` | — (required) | upstream model id |
| `GEMMA_CHAT_ENDPOINT` | `/chat/completions` | path appended to the base URL |
| `GEMMA_API_KEY` | "" | bearer token for the upstream |
| `GEMMA_PROVIDER` | "" | OpenRouter provider slugs, tried in order, no fallbacks |
| `GEMMA_CONNECT_TIMEOUT_SEC`, `GEMMA_READ_TIMEOUT_SEC` | 5, 120 | upstream timeouts |
| `BROKER_HOST`, `BROKER_PORT` | `127.0.0.1`, `8080` | where `python -m llm_model_broker` listens (`0.0.0.0` in the image) |
| `ADS_URL`, `ADS_LLM_URL` | `http://127.0.0.1:8000`, `http://127.0.0.1:8080` | the ADS orchestrator and its LLM gateway, as the bridge reaches them |
| `ADS_GRAPH_URL`, `ADS_NARRATOR_URL` | `http://127.0.0.1:8765` both | the graph service and the narrator, as the bridge reaches them |
| `ADS_JOB_TIMEOUT_S`, `ADS_POLL_S` | 1200, 5 | how long an ADS job may run; the pause between two reads of its status |
| `ADS_BRIDGE_HOST`, `ADS_BRIDGE_PORT` | `127.0.0.1`, `8767` | where `python -m ads_bridge_service` listens |

The narrator knows only `LLM_BASE_URL`, the broker, and sends no model name or key. Changing the model or the provider therefore changes only the broker's settings. Only the broker reads the `GEMMA_*` settings, and the other services never hold the key: compose passes the broker the `GEMMA_*` values explicitly and keeps them from the other containers ([12.5](#125-containers-and-start-order)), and the other host entry points skip `GEMMA_*` lines when they read `.env`.

## 12.5 Containers and start order

| # | Service | Image | Waits for | Health | Networks | State |
|---|---|---|---|---|---|---|
| 1 | `model-init` | the graph service image | — | runs once, exits 0 | edge | volume `sig-models` (read-write); `./models` read-only as a seed |
| 1 | `neo4j` | `neo4j:5.26.31-community` | — | `cypher-shell RETURN 1` | internal, edge (ports 17474 / 17687) | volume `neo4j-data` |
| 1 | `llm-model-broker` | `llm_model_broker/Dockerfile` | — | `GET /health` | internal, edge (egress to the provider) | none |
| 2 | `insight-graph` | `insight_graph_service/Dockerfile` (build arg `TORCH`: `cpu`, or `cu132` and the GPU with `compose.gpu.yaml`) | `model-init` completed, `neo4j` healthy | `GET /api/health` (it listens once the model is checked and warm) | internal | volume `sig-workspace` at `/data`; `sig-models` read-only |
| 3 | `evidence-narrator` | `evidence_narrator_service/Dockerfile` | `insight-graph` and the broker healthy | `GET /api/chat/health` | internal | none |
| 4 | `web-console` | `sig_web_console/Dockerfile` (`nginx-unprivileged`; gzip for responses over 1 KB) | both services healthy | `GET /` | internal, edge (port 8765) | none |

```text
docker compose up -d --build --wait               # then http://127.0.0.1:8765
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build --wait   # the same, the embeddings on an NVIDIA GPU
docker compose -f compose.ads.yaml up -d --build --wait   # the same with ADS and the bridge (below)
python scripts/compose_check.py                   # verification: its own project, ports and volumes, beside your stack
python scripts/compose_check.py --fresh --tests   # clean room: no build cache, pulled base images, the test suite inside the image
```

**With ADS** (`compose.ads.yaml`, [8.8](08_interface.md#88-a-zones-question-to-ads)). The file includes `compose.yaml` and the ADS stack of a local checkout (`${ADS_DIR}/docker-compose.full.yml`, with `compose.ads.overrides.yaml` over it), and adds `ads-bridge` (`ads_bridge_service/Dockerfile`, health `GET /api/ads/health`, `internal` only, no state), which waits for the graph service and the narrator healthy and the orchestrator started; the console waits for the bridge healthy. Of ADS it starts `orchestrator`, `executor`, `llm` (its LLM gateway), `minio` and `postgres` (its storages) and `mlflow` with `mlflow-init` (its traces, http://localhost:5050); the overrides keep its other services behind the profile `ads-full`, trace to MLflow alone and name the MLflow volume `agentic-data-science_mlflow_data`. `ADS_DIR` is set in `.env`; ADS reads its own `.env` and `copilot.env` there. The project stays `sig`, so the volumes are those of the plain stack; both stacks declare `internal`, which becomes one network, where the bridge reaches `orchestrator:8000` and `llm:8080`. ADS publishes its own host ports (8000, 8080, 9000, 9001, 5432, 5050) under fixed container names, so a standalone ADS stack is stopped first. `compose.gpu.yaml` is added as with the plain stack. Without this file the console's `/api/ads/` answers 502 and the header says *ADS вимкнено*.

**Networks.** `internal` has no egress. `edge` publishes ports and has egress: `model-init`, `neo4j`, the broker and the console sit on it; the graph service and the narrator are on `internal` only, with no egress.

**Health probes.** The SIG images probe every second during their start period and every 10 s after it, so `up --wait` follows readiness rather than the probe interval.

**Hardening.** Every image except Neo4j runs as an unprivileged user with a read-only root filesystem, a tmpfs at `/tmp`, `no-new-privileges` and no capabilities.

**Settings.** The graph service reads `.env` (`env_file`). Its container values are overridden in `environment`: the workspace and model paths, `EMBEDDING_DEVICE=auto` (the GPU when `compose.gpu.yaml` attaches one, else the CPU; that file also sets `TORCH_DISABLE_NATIVE_JIT=1`, because torch would route a few eager CUDA ops to Triton, which needs a C compiler the image does not have), the Neo4j address and password (`SIG_NEO4J_PASSWORD`), and blanks for the broker's `GEMMA_*` values and for `LLM_API_KEY`: the graph service reads no LLM key, so a key an `.env` file may still hold never reaches it. The narrator gets no `env_file`, only an allow-list (`INSIGHT_GRAPH_URL`, `INSIGHT_GRAPH_TIMEOUT_S`, `LLM_BASE_URL`, `LLM_TIMEOUT_S`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`), so no key from `.env` reaches it either.

**The model.** `model-init` checks the pinned Qwen3 checkpoint file by file against `core/model_store.py`'s manifest (sizes and SHA-256 values, checked against the Hugging Face Hub):
- A copy in the volume that verifies is kept.
- Otherwise a verified seed from `./models` is copied.
- Otherwise the pinned revision is downloaded.
- Anything that does not verify stops the start.

Before torch loads, the graph service checks presence and sizes again and refuses to start with a message naming the step to run.

**Robustness.**
- **Neo4j at start.** The graph service syncs Neo4j once at start, and never from an empty or degraded workspace.
- **Stopping.** It gets 60 s to stop, so a running batch can finish; a batch cut short is rolled back at the next start ([6.4](06_graph_and_storage.md#64-commit-rollback-and-recovery)).
- **Workers.** It runs one uvicorn worker, because the workspace has one writer.
- **Health.** `/api/health` runs on the event loop, so it answers while a batch runs.

**Memory and versions.** The graph service needs about 3 GB of RAM on CPU (3.0 GB idle, measured on the demo; Neo4j 0.45–0.6 GB, the other services under 50 MB each). `uv.lock` holds the exact package versions, the same for the host and the images. Each Python image installs its group from it in a build stage (`uv sync --frozen`) and copies only the resulting `/venv` into the runtime stage, so uv and the download cache stay out of the image.

**Why these services.** Each one has its own runtime, state and reason to change:
- **The graph service** holds the embedding model, the workspace and the in-memory graph. Retrieval needs all three, so search lives here, beside the topology it walks.
- **The narrator** needs only HTTP and the answer rules. It changes with the prompt and the citation policy, and it scales or fails without touching the graph.
- **The broker** holds the provider key and changes with the model or the provider.
- **The console** is static files and an edge proxy.
- **Neo4j** is a database with its own storage.

## 12.6 Storage: files, no SQL database, no blob store

The graph service is the only writer of its workspace volume. The workspace already gives what a database would:
- atomic file replacement;
- transactions with checkpoints and rollback;
- recovery at start;
- a writer lock ([6.3–6.4](06_graph_and_storage.md#63-the-workspace-on-disk)).

Neo4j mirrors the graph for people and other applications. The narrator is stateless; its query log is one JSON line per answer on its log. Neither SQLite nor Postgres has a consumer. The limitation is explicit: one graph service replica and one worker.

| When this becomes true | Add |
|---|---|
| chat history must persist (one narrator instance) | SQLite in the narrator |
| a second graph replica, or several users' histories | Postgres for the registry and journal, object storage (S3 / MinIO) for uploads and vectors |

## 12.7 Observability

**Logging.** Logging is the standard `logging` module. Every module that logs uses `logging.getLogger(__name__)`, except the broker, which logs as `llm_model_broker`, and the narrator's query log (below); each service's entry point configures it.

**The domain's own records:**
- **The batch record:** stage times, metrics, warnings and errors ([9.1](09_operations.md#91-the-batch-lifecycle)).
- **The ontology's metrics CSV** ([5](05_latent_anchors.md)).
- **The narrator's query log:** logger `evidence_narrator_service.queries`, one JSON line with the time, the question, the mode, the metrics, the cited evidence (the manifest's pattern ids) and the citation check.
- **Per-answer metrics:** the `metrics` of every answer.

**The graph service** logs one line per HTTP request (`server/app.py::RequestTimer`): method, path, status and wall time, a streamed file until its last byte; a request slower than `SLOW_REQUEST_S` (2 s) is a warning. It replaces uvicorn's access log in `python -m insight_graph_service.server`. The batch record's `timings` carry each stage and the Neo4j sync (`neo4j_s`).

**The broker** logs one line per completion: model, messages, prompt and completion tokens, and latency. It never logs the prompt itself.

**Liveness.** There is no tracing or metrics backend; the Docker health checks cover liveness.
