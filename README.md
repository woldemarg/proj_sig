# SIG — Statistical Insight Graph

[![ci](https://github.com/woldemarg/proj_sig/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/woldemarg/proj_sig/actions/workflows/ci.yml)

A research prototype that turns a tabular file into **statistically validated local insights**, embeds them in a structured vector space, and connects them to **latent statistical concepts** (attractors / latent anchors). The result is persisted as a **dual-layer graph**, explored in a web console, and queried in natural language. Answers are grounded in graph evidence and verbalised by **Gemma 4** (on OpenRouter, or a local OpenAI-compatible server).

The hypothesis it makes testable:

> Structurally different subgroups that exhibit related statistical behaviour can be connected through latent attractor concepts. This enables *transversal* retrieval that purely structural graph traversal or naive nearest-neighbour text retrieval does not reliably achieve.

**Documentation:** [`docs/`](docs/README.md) has eleven chapters that follow the data from the uploaded table to the cited answer, each with its formulas, text contracts, code and measured behaviour. A twelfth chapter covers the [architecture](docs/current_docs/12_architecture.md): bounded contexts, services, contracts, containers, and the storage decision. A thirteenth covers [trust and integrity](docs/current_docs/13_trust.md): the source, credibility and statistics of every finding, and the checks on the records. Start with the [reading guide](docs/README.md) and the [overview](docs/current_docs/01_overview.md). Theory the design started from: [`docs/init_concepts/`](docs/init_concepts/). Rules for contributors and coding agents: [`AGENTS.md`](AGENTS.md).

---

## Architecture

```text
browser ──> web-console (nginx: the UI; /api/chat/ -> narrator, /api/ -> graph service)
              │
              ├─ /api/chat/ ──> evidence-narrator ── HTTP ──> llm-model-broker ── HTTPS ──> upstream model (OpenRouter, a local server)
              │                      │ POST /api/search                 one model, its key, the provider routing
              └─ /api/ ─────> insight-graph (graph service) ── bolt ──> neo4j (graph mirror)
                              subgroup_miner -> attractor_topology -> snapshot -> graph_query_engine
                              workspace volume (journals, state, snapshot); Qwen3 on the GPU or the CPU
```

| Package | Role |
|---|---|
| [`insight_contracts/`](insight_contracts) | the shared kernel (standard library only): the insight, the graph vocabulary, how an insight reads, the evidence payload |
| [`subgroup_miner/`](subgroup_miner/README.md) | a table → validated, weighted insights; usable alone, e.g. as statistical context for an LLM prompt |
| [`attractor_topology/`](attractor_topology/README.md) | insights → tripartite vectors (Qwen3-Embedding-0.6B) and a living set of latent attractors |
| [`graph_query_engine/`](graph_query_engine/README.md) | a question over the dual graph → grounding, seeds, transversal paths, evidence |
| [`insight_graph_service/`](insight_graph_service) | the graph service: `core/` (engine, workspace, snapshot compiler, Neo4j mirror, model provisioning) and `server/` (HTTP API) |
| [`evidence_narrator_service/`](evidence_narrator_service) | the chat: the graph's evidence verbalised by the LLM, every citation checked |
| [`llm_model_broker/`](llm_model_broker) | one OpenAI-compatible endpoint in front of the upstream model |
| [`ads_bridge_service/`](ads_bridge_service) | a question about drawn zones, or the whole map, handed to ADS, the agentic data-science service, with the tables, a link run's layers and the insights as established facts |
| [`sig_web_console/`](sig_web_console) | the static UI and its nginx edge |

Each library imports only the shared kernel; `tests/test_architecture.py` enforces every allowed import. Bounded contexts, contracts, start order and why these services: [docs/current_docs/12_architecture.md](docs/current_docs/12_architecture.md).

```text
file → ingestion → EDA pass 1 (reused) → closed intents, identical / near-duplicate cohorts merged → EDA pass 2 validation
     → validity rules + insight_weight → admission → canonical scope / target / signed components → tripartite vectors
     → lac ontology (reused, with density damping + trust region): attractors, ACTIVATES (+ compiled co-memberships), RELATED_TO + CO_OCCURS
     → structural lattice: SPECIALIZES / SIBLING / CONTRASTS (+ regions and CO_LOCATED for geo) → journals + state + graph snapshot (+ Neo4j)
question → parse + seeds → Pattern ─ACTIVATES→ Attractor ─RELATED_TO | CO_OCCURS→ Attractor ←ACTIVATES─ Pattern ─lattice→ …
         → evidence payload → Gemma 4 (or evidence-only fallback) → cited answer + highlighted path in the console
```

| Reused | Source | How |
|---|---|---|
| Statistical discovery (profiling, macro screen, search space, robust median shifts, EMM correlation divergence, volume utility, bootstrap, JS confounders) | the eda project: `scripts/main_upd.py` | the EDA engine [`subgroup_miner/vendor/eda/main_upd.py`](subgroup_miner/vendor/eda/main_upd.py), maintained here; its origin and history in [`PROVENANCE.md`](subgroup_miner/vendor/PROVENANCE.md) |
| Dynamic ontology (ConceptStore, EMA with inertia, adaptive threshold, orphans, OMP K-sweep, soft merge, mutual kNN, metrics) | the lac project ([`proj_ontology`](https://github.com/woldemarg/proj_ontology)): `v2_orchestrator/` | the attractor engine [`attractor_topology/vendor/lac/`](attractor_topology/vendor/lac), maintained here; its origin and history in [`PROVENANCE.md`](attractor_topology/vendor/PROVENANCE.md) |
| Embedding model | Qwen3-Embedding-0.6B at a pinned revision (Matryoshka-truncated to 384-d; bf16 on a GPU, float32 on the CPU) | provisioned and verified file by file (`python -m insight_graph_service.core.model_store`) |

---

## Setup and run

Python **3.15** (`.python-version`, the images' Python).

**Docker** (the service suite)
```powershell
copy .env.sample .env                     # then edit: GEMMA_* (the broker's upstream, model and key), tunables
docker compose up -d --build --wait       # then http://127.0.0.1:8765
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build --wait   # the same, the embeddings on an NVIDIA GPU
docker compose -f compose.ads.yaml up -d --build --wait   # the same with ADS (ADS_DIR in .env): a question about drawn zones can go to it
python scripts\compose_check.py           # verification: its own stack, volumes and ports — runs beside yours
```
The first start fills the `sig-models` volume. It copies a verified `./models/Qwen3-Embedding-0.6B` when there is one, and otherwise downloads the pinned revision. Neo4j Browser runs at http://127.0.0.1:17474; connect to `bolt://127.0.0.1:17687` as `neo4j` with `SIG_NEO4J_PASSWORD` (default `sig-local-password`). The graph service embeds on the CPU (≈ 3 GB RAM) unless `compose.gpu.yaml` builds its CUDA image and gives it an NVIDIA GPU (driver 580 or newer; Docker Desktop on WSL 2, or the NVIDIA Container Toolkit on Linux); the model then takes ≈ 1.2 GB of VRAM. On a GPU host, copy `compose.gpu.yaml` to `compose.override.yaml` (git-ignored) once, and the plain `docker compose up` uses the GPU. The host setup below uses the GPU too when there is one.

**Host development**
```powershell
uv sync --group cu132                                                               # .venv from uv.lock: every service's runtime + pytest, ruff, playwright; torch for CUDA 13.2 (--group cpu: the CPU build; a Mac: plain `uv sync`)
.venv\Scripts\python.exe -m insight_graph_service.core.model_store                  # once: Qwen3-Embedding-0.6B into models/ (1.19 GB), verified
.venv\Scripts\python.exe -m llm_model_broker                                         # the broker on :8080 (reads GEMMA_* from .env)
.venv\Scripts\python.exe scripts\dev.py                                              # console + graph service + narrator on http://127.0.0.1:8765
```
`scripts/dev.py` routes paths as the console's nginx does, so the UI behaves as in the stack. Without a `.env`, the code defaults apply: the broker on `http://127.0.0.1:8080/v1`, Neo4j off, device `auto`. Copy `.env.sample` to `.env` and edit it.

**Self-contained:** at run time the repository needs nothing outside itself.
- **The discovery and attractor engines** live in the packages as the repository's own code; their origin, hashes and change record are in the `PROVENANCE.md` files.
- **The embedding model** lives in `models/`, and the data in `data/`. Both folders are local and git-ignored.
- **The check.** `tests/test_self_contained.py` fails in any of these cases:
  - a loaded module or a `sys.path` entry lies outside the repository and the Python environment;
  - a source file holds a machine path, or a relative path leading out of the repository;
  - a path setting resolves outside the repository.

### Mac: GPU

Docker Desktop on a Mac gives containers no GPU, so the stack's graph service embeds on the CPU, in float32, and the console's health pill shows the device `cpu` in amber. On Apple silicon the graph service is faster on the host, where `EMBEDDING_DEVICE=auto` takes the GPU (MPS): run the broker and the host composite instead of the stack,

```bash
python -m llm_model_broker          # the LLM, GEMMA_* from .env
python scripts/dev.py               # console, graph service and narrator on http://127.0.0.1:8765
```

and check that the pill names `mps`. With an NVIDIA GPU (Windows with WSL 2, Linux), start the stack with `compose.gpu.yaml` instead (above).

### Gemma 4 through the LLM model broker
The narrator reaches the LLM only through `LLM_BASE_URL`, by default the broker (`llm_model_broker/`, [12.4](docs/current_docs/12_architecture.md#124-services-and-contracts)). The broker holds the upstream, the model, its key and the OpenRouter provider pinning. The configured deployment calls `google/gemma-4-26b-a4b-it` on OpenRouter with pinned providers. Put this in `.env` (gitignored; template `.env.sample`):
```ini
GEMMA_BASE_URL=https://openrouter.ai/api/v1
GEMMA_CHAT_ENDPOINT=/chat/completions
GEMMA_MODEL_NAME=google/gemma-4-26b-a4b-it
GEMMA_PROVIDER=dekallm/bf16,parasail/bf16,nextbit/bf16
GEMMA_API_KEY=<your OpenRouter key>
```
Only the broker reads these; the other services never hold the key ([12.4](docs/current_docs/12_architecture.md#124-services-and-contracts)).

`GEMMA_BASE_URL` can instead point at any other OpenAI-compatible server, for example Ollama (`http://host.docker.internal:11434/v1` from a container, model `gemma4`) or LM Studio.

Without an LLM everything still works: answers fall back to a cited, evidence-only summary, and the LLM health pill turns red.

### Neo4j mirror
**In the stack.** Compose runs its own Neo4j Community container with database `neo4j`.

**On the host,** set these in `.env`: `NEO4J_ENABLED=true`, `NEO4J_URI=bolt://localhost:7687`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE=sigv1` (created automatically on multi-database editions; the DBMS must be running).

**What keeps it in sync:**
- Every READY batch and dataset deletion makes the mirror equal to the snapshot, and stale nodes and properties are removed.
- A reset clears it.
- A start of the graph service syncs a non-empty, healthy workspace.

SIG owns its seven node labels in that database, so use one workspace per database. For exploration in Neo4j Browser, use [`transversal.cypher`](insight_graph_service/core/cypher/queries/transversal.cypher). The local journal, state and snapshot are the source of truth; a Neo4j failure only produces a warning.

### Using the console
1. **Add data.** Press **+** beside **Дані** in the left rail, then drop a CSV, TSV or Parquet file into the dialog or pick one from **Або готовий датасет**: the synthetic retail orders, the California housing block groups (as H3 cells), the SF Fire blocks and six public tables of events with a point and a time (SF fire calls, crashes in Chicago, New York, Dallas and London, California wildfires), Chicago crimes of 2025 and 2024, and the Chicago schools, bars, liquor stores and 'L' stations as context layers for the crashes and the crimes (`data/demo/`, sources and licences in [`data/demo/SOURCES.md`](data/demo/SOURCES.md)). A picked dataset fills the form with the options it is meant to be read with; a file or a picked set gets its role proposed under **Що це** (events with coordinates, a table without, or a layer only), confirmed or changed by hand; *Аналізувати* reads it.
   - Under *Додатково* (shown in the developer mode, the `<>` switch), number-coded columns can be declared categories (`Store, Holiday_Flag`), and numeric columns split into band dimensions (`median_income:4`).
   - The same panel says what the data means and where it comes from. *Що вимірюють метрики* (`metric:indicator:unit`), *Що означають колонки* (a JSON glossary) and the metadata document (a text file, one `Key: value` block per column, added from the upload's row in the data rail) name the columns in every reading and in the prompt ([2.1](docs/current_docs/02_discovery.md#21-ingestion)); *Джерело* and *Надійність джерела* (Admiralty A–F) feed each finding's trust line ([13](docs/current_docs/13_trust.md)).
   - **Cross two datasets.** Keep another type's points as a layer (the role *Лише шар*: proposed for a shipped layer, chosen by hand for a file; or any dataset already uploaded), then press **+ Додати шар** under the target in the **Дані** rail and click it: one layer a run, another layer another run (`POST /api/crosstype` does the same, as in the API list below). The target is read again at its finest level, and only its findings on a layer join the graph, as a row named by the layer under the target, with an eye that hides or shows the layer ([2.9](docs/current_docs/02_discovery.md#29-spatial-datasets-the-geo-option)). For example: pick `chicago_crimes` and *Аналізувати*; pick `chicago_bars` (proposed as *Лише шар*) and *Зберегти шар*; then **+ Додати шар** under the crimes and the bars ([10.2](docs/current_docs/10_verification.md#102-the-demo-datasets)). The run checks whether a shift reproduces under the layer's arrangement; the frequency of one class of events near the layer is a reading of its own — *Лише рядки* `crime=robbery` on the crimes, then the run.
   - A dataset row's bin removes that dataset again — with its layer runs and the layer files no other dataset uses —: its insights, vectors and memberships, and the themes left with no insight and no theme link ([6.8](docs/current_docs/06_graph_and_storage.md#68-deleting-a-dataset)).
2. **Watch the dataset's row** move through the lifecycle stages. When READY it shows its insight count; the developer mode folds the rest under *подробиці* — the new themes and the rows, the subgroups tested, how many were filtered out, the duration and the dimension tags.
3. **Explore.** *Граф*, *3D-сфера* and *Інсайти* are views of the same knowledge base under one legend.
   - The legend's link switches show the layers in both views. Hierarchy and theme links are on by default; contrasts, siblings, memberships and columns come on demand.
   - Hovering a legend entry spotlights it.
   - Click any node or row for the details drawer: the insight in words (where it holds and what it shows), shifts, evidence facts, trust, the canonical form, connections and provenance. Every term carries its meaning in a tooltip.
4. **3D-сфера.** The same insights appear as embeddings in the unit ball, projected by the graph service (KernelPCA, cosine) and drawn in the browser with the graph's colours, markers and layers. After a question, the retrieval path, seed, evidence and cross-scope hits are drawn on it.
5. **Chat** with the data, or click a suggestion. Without the developer mode this is the graph's chat on a stack without ADS or without geo data; with ADS, the person's chat is the ADS conversation about the zones drawn on the map, and the graph's chat is the developer's ([8.8](docs/current_docs/08_interface.md#88-a-zones-question-to-ads)).
   - Answers are in Ukrainian. Every data literal (`margin`, `phones`, `US`, ids) stays exactly as the data holds it.
   - The answer cites its `[P#]` evidence, and a citation opens the details drawer.
   - Seeds, visited themes, evidence and **cross-segment** hits are highlighted with the used paths. Click an evidence card to isolate its path.
   - The *Промпт* tab shows the exact evidence the model saw.

6. **Мапа** (a geo dataset — rows are points). Upload with the role *Події на мапі*, which sets *Додатково → Просторовий аналіз (комірки H3)* to `auto@auto` (levels read from the points; `auto@7` names one, in the developer mode), with *+ базовий рівень без географії* ticked to mine the rows as a plain table too, placed on the map's regions by their points (or `curl -F geo=auto@auto -F table=true`): the points become H3 cells with counters, medians, shares, neighbourhood bands and LISA hot spots, and the insights are tested with the spatial-autocorrelation correction ([docs/02 §2.9](docs/current_docs/02_discovery.md#29-spatial-datasets-the-geo-option)). The *Мапа* tab draws the cells over an offline basemap; a citation `[P#]` clicked in the chat paints and focuses that insight, a cell click lists the insights covering it ([docs/08 §8.7](docs/current_docs/08_interface.md#87-the-map)). *У ВІКНІ* lists the themes and insights characteristic of the view, related themes grouped; picking one opens its card on the map and in the chat, its numbers in words, with *Пов'язані знахідки* to walk on. A polygon drawn on the map (*Намалювати зону*) makes its cells a zone, the rest of the map dimmed, and lists the cells, events and insights there; *Запитати про цю зону* asks about that area, with or without text; *Запитати про це ADS* hands the zone's question, its insights and the picked tables' rows to ADS when the header says *ADS активний* ([docs/08 §8.8](docs/current_docs/08_interface.md#88-a-zones-question-to-ads)).

   *Житло Каліфорнії (мапа)* in that list ingests the shipped California housing table (20,640 block groups with coordinates, `data/demo/california_housing.csv`) as `geo=auto@5` and its base table level, with `bins=median_income_median:4,median_income:4` (the cells' band and the table level's own): 884 cells, 344 of them dense, 18 insights on house values by ocean proximity, income band and neighbourhood density, and 11 at the table level; the welcome card then offers the map demo's questions (*Чому median house value нижчий у зонах INLAND?*, *Де median_house_value вищий?*, …).

**Without the UI**, use the HTTP API through the console's port:
```powershell
curl -X POST http://127.0.0.1:8765/api/demo                                        # the synthetic dataset -> a batch record
curl -X POST http://127.0.0.1:8765/api/demo/geo                                    # the shipped housing table as H3 cells (resolution 5)
curl -F file=@data\housing.csv -F bins=median_income:4,housing_median_age:4 http://127.0.0.1:8765/api/upload
curl -F file=@data\demo\california_housing.csv -F geo=auto@5 -F bins=median_income_median:4 http://127.0.0.1:8765/api/upload   # points -> H3 cells
curl -F file=@data\demo\california_housing.csv -F geo=auto@7,5 -F table=true http://127.0.0.1:8765/api/upload   # one dataset per level
curl -F file=@data\demo\california_housing.csv -F geo=auto@7,5 -F table=true -F bins=median_income_median:4,median_income:4 http://127.0.0.1:8765/api/upload   # the same file again adds its table level: the geo levels are SKIPPED
curl -F file=@<new version>.csv -F geo=auto@7,5 -F supersedes=<upload id of the old> http://127.0.0.1:8765/api/upload   # a new version replaces the old
curl -F file=@crashes.csv -F geo=lat,lon@auto -F context=@schools.csv http://127.0.0.1:8765/api/upload   # another type of points as a condition of the cells
curl -F file=@schools.csv -F geo=lat,lon -F layer=true http://127.0.0.1:8765/api/upload   # kept as a layer only, never mined
curl -H "Content-Type: application/json" -d "{\"target\": \"<upload id>\", \"layers\": [\"<upload id>\"]}" http://127.0.0.1:8765/api/crosstype   # two stored uploads crossed
curl -F file=@data\orders.csv -F "glossary=<glossary.json" -F metadata=@columns.md http://127.0.0.1:8765/api/upload   # the columns in the uploader's words
curl -X PATCH -H "Content-Type: application/json" -d "{\"source\": \"Field reports\", \"reliability\": \"B\"}" http://127.0.0.1:8765/api/datasets/<dataset id>   # declare later: also indicators, glossary, metadata
curl http://127.0.0.1:8765/api/batches                                             # status of every batch
curl -X POST -H "Content-Type: application/json" -d "{\"question\": \"Why is margin lower for phones in the US?\", \"use_llm\": false}" http://127.0.0.1:8765/api/chat/query
curl -X POST -H "Content-Type: application/json" -d "{\"question\": \"Why is margin lower for phones in the US?\"}" http://127.0.0.1:8765/api/search   # the evidence only
curl -X POST -H "Content-Type: application/json" -d "{\"geometry\": {\"center\": [-122.27, 37.8], \"radius_m\": 20000}}" http://127.0.0.1:8765/api/search   # a map zone as the question
curl -X POST http://127.0.0.1:8765/api/patterns/<pattern id>/verify               # an insight recomputed from its stored upload
curl -o sig.ttl http://127.0.0.1:8765/api/export/geosparql.ttl                     # the graph as GeoSPARQL Turtle
curl -X DELETE http://127.0.0.1:8765/api/datasets/<dataset id>
curl -X POST http://127.0.0.1:8765/api/reset                                       # delete the workspace (and clear the mirror)
```

## Tests and quality gate
```powershell
.venv\Scripts\python.exe scripts\check.py            # the gate = CI: lint, types, all tests, security (≈ 1 min)
.venv\Scripts\python.exe scripts\check.py lint types # chosen stages (lint, types, test, security)
.venv\Scripts\python.exe scripts\check.py --quick    # lint, types and the fast tests
.venv\Scripts\python.exe -m pytest                   # tests only (never reads .env)
```
**Markers.** `model` needs the local embedding model, and `browser` needs Playwright and an installed Chromium; both skip automatically when unavailable.

**CI.** `.github/workflows/ci.yml` runs the same stages on every push and pull request to `master` and `develop`, plus CodeQL and a report-only Trivy scan of the built images; Dependabot opens weekly grouped updates ([10.5](docs/current_docs/10_verification.md#105-quality-gate-and-container-check)). The security stage needs `gitleaks` and `trivy` on PATH; without them it reports `skipped`.

**In containers.** `python scripts\compose_check.py --tests` runs the types and tests stages inside the graph service's image as well ([10.5](docs/current_docs/10_verification.md#105-quality-gate-and-container-check)).

**Where to look next.** The test map is in [10.1](docs/current_docs/10_verification.md#101-test-map). The measurement scripts (live answer evaluation, the multilingual benchmark, the hypothesis experiment) run on throwaway workspaces under `.scratch/` ([10.4](docs/current_docs/10_verification.md#104-measurement-scripts)).

---

## Example execution (actual output)

`POST /api/demo` on an empty workspace ingests the demo dataset (5 000 rows with planted phenomena, see [`insight_graph_service/core/demo.py`](insight_graph_service/core/demo.py)). An excerpt of the batch record that `GET /api/batches/<id>` then returns:
```text
{"batch_id": "B20261004T005725-2b9928", "dataset_id": "ds-6e53eb7fb0f9", "filename": "retail_synthetic.csv", …, "status": "READY", …,
 "metrics": {"input_rows": 5000, …, "candidate_patterns": 84, "validated_candidates": 50, "validated_insights": 28, …, "pruned_total": 22, …,
             "attractors_total": 4, "attractors_new": 4, "orphan_rate": 0.0, …, "avg_attractor_degree": 1.5, "graph_edges": 281, …,
             "processing_duration_s": 12.613771399999678}, …}
```
Latent anchors learned, each a recurring phenomenon across scopes:

| Attractor | Patterns | Planted phenomenon |
|---|---|---|
| `delivery days ↑ · return rate ↑` | 11 (one is a co-membership) | delay → returns (APAC∧online, US∧laptops∧retail, …) |
| `discount ↑ · margin ↓` | 9 | discount erosion (US∧phones, EU∧tablets∧retail, APAC∧tablets, …) |
| `margin ↑` | 7 | EU laptops uplift + stronger online specialisation |
| `corr(discount~margin) weakens · margin ↓` | 2 | the two one-off phenomena: correlation break EU∧phones and contrasting subgroup EU∧laptops∧retail |

"Why is margin lower for phones in the US?" with `use_llm: false` gives the evidence-only answer (`answer_mode: "fallback"`):
```text
Спостереження:
- Де category = phones і region = US — discount: помітно вище, медіана 19.19 проти 10.74 загалом (+2.21 sd); margin: помірно нижче, медіана 14.75 проти 19.45 (-1.10 sd); 438 рядків [P1]
- Де category = phones і channel = online і region = US — discount: помітно вище, медіана 19.35 проти 10.74 загалом (+2.25 sd); margin: помірно нижче, медіана 14.72 проти 19.45 (-1.10 sd); 205 рядків [P2]
…
- Де category = tablets і channel = retail і region = EU — discount: помітно вище, медіана 18.91 проти 10.74 загалом (+2.14 sd); margin: помірно нижче, медіана 15.03 проти 19.45 (-1.03 sd); 134 рядки [P4] (інший сегмент: знайдено через тему; жодної спільної умови з питанням)
- Де category = tablets і channel = retail і region = APAC — discount: помітно вище, медіана 18.74 проти 10.74 загалом (+2.09 sd); margin: слабко нижче, медіана 15.17 проти 19.45 (-1.00 sd); 108 рядків [P6] (інший сегмент: знайдено через тему; жодної спільної умови з питанням)
…
Інтерпретація (гіпотези): не сформовано (відповідь мовної моделі недоступна).
```
The citation check passed: all 10 evidence items cited, 0 unknown keys (`grounded: true`). With the broker configured, the LLM writes the same evidence as a Ukrainian answer with `[P#]` citations (`answer_mode: "llm"`), checked the same way.

The prompt (the *Промпт* tab) shows how [P4] was reached: `P-bc4657a04746 -ACTIVATES(0.98)-> A-1 <-ACTIVATES(0.99)- P-ddfe04dc0882`.
- **No shared scope.** The seed `US∧phones` shares no condition with the tablet patterns.
- **Lattice vs anchor.** The lattice reaches them only through 2–4 hops among many other patterns. The anchor `discount ↑ · margin ↓` connects them in two hops.
- **The prompt** is plain ASCII. It defines "sd" once and states every shift as a phrase plus a signed number ([7.4](docs/current_docs/07_question_answering.md#74-the-evidence-object)).

**Hypothesis benchmark** (`python scripts/experiment.py --k 3`; measured in bf16, as CUDA computes; on the CPU (float32) and on Apple silicon the transversal row reads 0.333 / 0.567 / 0.701, two analogues one rank lower, [4.4](docs/current_docs/04_representation.md#44-the-embedding-model)). It uses 12 seed cases; an analogue is a pattern with the same planted phenomenon and no shared scope condition.

| method | recall@3 | MRR | recall@5 |
|---|---|---|---|
| transversal (this system) | **0.500** | **0.581** | **0.701** |
| structural-only BFS | 0.000 | 0.078 | 0.000 |
| naive text-NN (canonical documents) | 0.028 | 0.199 | 0.375 |
| insight-vector kNN (no attractor graph) | 0.028 | 0.232 | 0.590 |

Labels come from the planted ground truth (scope containment), not from the measured shifts. See [10.3](docs/current_docs/10_verification.md#103-hypothesis-benchmark) for the reading and the caveats.

**Attractor benchmark** (`python scripts/attractor_benchmark.py`): the same walk over the engine's attractors against the same walk over a static k-means of the same insight vectors, on planted datasets at scale (456 cases from 30 datasets; pre-registered and read once on 2026-10-11, re-measured after the kernel changes of 2026-10-12). The walk over the attractors reaches recall@5 0.360 / MRR 0.693 against 0.147 / 0.207 for vector neighbours and 0.08 for random groups; it is level with the static clustering at the same group count (−0.009 [−0.032, +0.013]) and +0.037 [+0.005, +0.077] above the previous band, which is why the band is set for precision ([5.10](docs/current_docs/05_latent_anchors.md#510-calibration-per-embedder), [10.3](docs/current_docs/10_verification.md#103-hypothesis-benchmark)).

**Cross-type context** (`python scripts/crosstype_benchmark.py`, `python scripts/crosstype_validation.py`): another type of points becomes one forced band of a geo upload's cells, and a finding on it must beat the layer dealt at random within its parent cells. On synthetic maps the null holds the uploads with a false cross-type finding to 0.01–0.04 where the median test alone gives 0.07–1.00 on a shared density, and finds planted dependences 20 of 20; on Chicago crimes it refuses every finding that describes land use around bars, liquor stores and 'L' stations, which the median test alone admits and which are stable year to year ([10.4](docs/current_docs/10_verification.md#104-measurement-scripts)).

**Time benchmark** (`python scripts/temporal_benchmark.py`): a table with a time column is mined once and each insight gets a series over the calendar grid, smoothed, with its events and trend ([2.10](docs/current_docs/02_discovery.md#210-time-the-calendar-grid-and-an-insights-dynamics)). On 20 planted uploads of ten ISO weeks every cohort reads as planted — stable and under a trend of every row `flat`, strengthening `rising` without a peak, a two-week lull a 2.08 sd dip with one `DROPPED_AT` inside it and none around it, a one-week spike exactly one `PEAKED_AT` in its week — and 1 of 100 stationary uploads (2,173 insights, one of their metrics a tie-heavy score) holds an event — a borderline one on a continuous metric, none on the score (Wilson 95 % [0.002, 0.054]). What one pass gives up, measured: a phenomenon alive one or two weeks of ten is never admitted, even at 5 sd; three weeks need 2–3 sd, five weeks 1–2 sd. Against the chain model of milestone M13 on the same files (three seeds), an upload is one batch instead of ten: 17 Pattern nodes instead of 184, 133 edges instead of 1,544, 4 members per anchor instead of 41 — the graph of the same file without time, plus four event edges for its planted lull —, in the time of that timeless upload (2.0 s) where the chain takes 7.0 times it (13.7 s). What it gives up are the chain's window-level scopes, about ten per upload: diluted week-scale views of the planted cohorts and chance finds where nothing is planted; by the generator's construction, none a phenomenon of some weeks only ([10.4](docs/current_docs/10_verification.md#104-measurement-scripts)).

**Realistic dataset** (`data/housing.csv`, 20 640 rows, one native categorical plus two derived bands):

| Stage | Count |
|---|---|
| candidates | 102 |
| validated | 50 |
| insights | 41 |
| new attractors | 6 (e.g. `longitude ↓ · latitude ↑`, 19 patterns) |

- **Ingested after the demo,** this batch exercised lac's streaming path. All 41 insights were orphans for the unrelated retail attractors under the assignment band (0.88–0.92, set for precision above the 0.75 floor that separates datasets), and the orphan buffer triggered OMP extraction.
- **Cross-dataset links are bridges.** Four RELATED_TO edges join a retail anchor and a housing anchor (`margin ↓` ↔ `median house value ↓ · total rooms ↓`, 0.61: both "a value metric falls"). The knowledge base integrates datasets that describe related phenomena, so such a link is a legitimate transversal path; evidence reached over it is labelled with its dataset ([5.10](docs/current_docs/05_latent_anchors.md#510-calibration-per-embedder)). On six retail and housing questions no such path entered the evidence.
- **Co-occurrence links.** The batches carry 13 CO_OCCURS links between anchors that share member insights, next to 15 RELATED_TO ([5.7](docs/current_docs/05_latent_anchors.md#57-links-between-anchors)).

---

## Known limitations
The full list, with the reasons, is in [10.6](docs/current_docs/10_verification.md#106-known-approximations-and-limitations). The ones that matter first:
* Gemma 4 runs remotely on OpenRouter: the evidence prompt (subgroup statistics, not raw rows) leaves the machine; use Ollama or LM Studio for fully local inference.
* The EDA searches only 2- and 3-conjunctions of equality selectors (no single selectors, no numeric intervals); numeric dimensions need explicit bands.
* Significance is an asymptotic median test with Bonferroni over distinct cohorts × metrics — conservative, not a permutation test, and post-selection, so it gates and is recorded but does not enter the weight. A correlation-change insight has no median test: it is validated by its (rank) correlation change alone.
* The embedder is Qwen3-Embedding-0.6B and the cosine thresholds are calibrated for it ([5.10](docs/current_docs/05_latent_anchors.md#510-calibration-per-embedder)); another embedder needs them measured again.
* **Workspaces from another representation are not migrated (proof-of-concept scope).** A workspace written by another canonical or representation version starts degraded (409 `workspace_degraded`, [6.5](docs/current_docs/06_graph_and_storage.md#65-versions-degraded-start-and-reset)); one with another representation fingerprint ([4.6](docs/current_docs/04_representation.md#46-representation-identity-and-versions)) fails batches at EMBEDDING and refuses questions (409 `representation_mismatch`). `POST /api/reset` starts either over.
* One graph service replica and one worker per workspace (a writer lock): the file workspace is the store ([12.6](docs/current_docs/12_architecture.md#126-storage-files-no-sql-database-no-blob-store)).
* Ukrainian questions are grounded onto the data's literals through the embedding model (*телефонів* → `phones`, *США* → `US`). The literals Qwen3 cannot bridge on the demo (*маржа*, *частка повернень*, *роздріб*) are left unmatched rather than guessed ([7.1.1](docs/current_docs/07_question_answering.md#711-literal-grounding)).
* Deleting a dataset keeps a theme that still links to another theme even when it has no insight left (its centroid can receive future data); such a theme reads `Attractor k` until it has members again.
* The hypothesis benchmark uses one synthetic dataset with two multi-scope mechanisms; it is an apparatus, not evidence.
* The model does not always keep to the plain vocabulary: in the measured run (2026-10-27) five of the ten answers held to it used an analyst word — reruns of five of them the same day used one or two in all —, and some wrote a category value in Ukrainian ([7.7](docs/current_docs/07_question_answering.md#77-measured-behaviour)); the console flags the first as *жаргон: n*.

## Repository layout
```text
sig/
  insight_contracts/          the shared kernel (standard library only); wording.py: how an insight reads in Ukrainian
  subgroup_miner/             table -> insights (vendor/eda, PROVENANCE.md, README.md)
  attractor_topology/         insights -> vectors -> latent attractors (vendor/lac, PROVENANCE.md, README.md)
  graph_query_engine/         question -> evidence over the dual graph (README.md)
  insight_graph_service/      the graph service: core/ (engine, batch, uploads, snapshot, workspace, geo_views, verify,
                              geosparql, neo4j_mirror, demo, model_store, settings), server/ (app, views);
                              Dockerfile (targets runtime, test)
  evidence_narrator_service/  the chat service (Dockerfile)
  llm_model_broker/           the LLM model broker (Dockerfile)
  ads_bridge_service/         the ADS bridge (Dockerfile)
  sig_web_console/            the static UI, nginx.conf, Dockerfile, PROVENANCE.md (third-party browser libraries)
  compose.yaml, .dockerignore   the service suite in start order
  pyproject.toml, uv.lock     the dependency groups (one per library and service, dev, the torch build) and their exact versions
  tests/                      contract / integration / E2E / UI tests (doubles.py: the deterministic test embedder)
  docs/                       eleven chapters in pipeline order, the architecture and the trust chapters; init_concepts/ (the theory)
  scripts/                    check.py (the gate), compose_check.py (the Docker check), dev.py (host composite),
                              benchmarks and evaluations on throwaway workspaces (docs/10 §10.4), scratch.py (their helpers)
  models/, data/              local, git-ignored: the embedding model; housing.csv, demo/california_housing.csv (the map demo)
  workspace/                  the knowledge base of host runs (created on first run; POST /api/reset deletes it)
```
