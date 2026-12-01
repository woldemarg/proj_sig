# Context map

Read this at `SKILL.md` §2, before any lens. It is the project half of the review. The lens files hold the universal checks. When a lens says "the contract" or "the project invariants", it means the rows below for that lens. Those rows are requirements.

If a path or chapter named here is absent, say so and apply only the universal invariants in the lens. Do not invent a project rule.

This file is SIG. Another repository replaces it and does not edit the lenses.

## Shared

- Repository rules: `AGENTS.md`, `README.md`. `AGENTS.md` §6 maps a module to its chapter.
- Service and import contract: `docs/current_docs/12_architecture.md`.
- Reference cases: the planted phenomena in `insight_graph_service/core/demo.py` and the tests that guard them (`AGENTS.md` §1, §5).
- Bounded contexts, the import rule, and the real-data rule: `AGENTS.md` §Boundaries.
- A docs chapter is the specification. Code that disagrees with its chapter is a finding, whichever side is wrong.
- Do not run paid calls (`AGENTS.md`, `CLAUDE.md`). Never touch `workspace/` or `.env`.

## math

Chapters: `docs/current_docs/02`–`05` and `07`. Index: `docs/current_docs/11_reference.md` §11.4.

Code: `subgroup_miner/` (`discovery`, `selection`, `spatial.py` statistics, `temporal.py` series, `lattice.py`), `attractor_topology/`, `graph_query_engine/` (`seeds.py`, score formulas in `traversal.py`).

Do not replace a declared estimator with a textbook default (a mean for a median, a t-test for the median test, Pearson for the correlation the code uses) unless the chapter says that default.

Project invariants:

- A shift is a robust z: `0.6745 · Δmedian / MAD` against the **global** scale, capped, with the zero-MAD fallback. The sign is `sign(med_S − med)`. A mean, a plain SD or a per-subgroup scale is a different quantity.
- The median test uses the subgroup's own spread and `√n` (or `√n_eff`), two-sided, Bonferroni over **distinct cohorts × metrics**. It gates. It is not a factor of the insight weight.
- The effect gate compares the shift to the table's spread. The significance gate asks whether the subgroup's median is pinned down. One passing and the other failing is the rule.
- EMM is the RMS correlation change **per pair** of metrics the scope may explain. An undefined local correlation is not a change to 0.
- Bootstrap stability resamples the subgroup (blocks, for spatial data). The coefficient of variation folds into `stability`; it is not a second p-value.
- A confounder needs both the Jensen–Shannon gate and the chi-square gate adjusted by the number of categoricals.
- The weight is the weighted geometric mean of the **measured** factors, exponents renormalised, floor applied after. An unmeasured factor is dropped, not replaced by a constant.
- The cohort Bonferroni and a per-cell false-discovery cut are different families.
- A series is the dynamics of one cohort mined once over the whole table (§2.10). `z(t)` is the cohort's level in the bin minus the **rest of the bin**, uncapped. A bin too thin, too short or without spread is unmeasured (`None`), not zero. This bin rule belongs to `math`, not `temporal`.
- A tie-heavy metric is levelled by its bin mean; its admitted shift stays a median's. A count series is a log rate ratio. Smoothing is the local-level RTS smoother. An unmeasured bin is predicted, not observed.
- An event is a local extremum of the smoothed level, both sides clearing the excess and the sampling noise, Bonferroni over pairs of bins. The first and last measured bins are never events. Trend compares the first measured bin to the last. `spike` needs an event.
- Moran's I of a subgroup is over that subgroup's own cells and the ring-1 links that stay inside it. `ρ = max(0, I)`. `n_eff = n · (1 − ρ) / (1 + ρ)`. Under event weights a share's `n_eff` is Kish's, times the Moran factor, with no floor.
- LISA uses the conditional-randomisation moments and a Benjamini–Hochberg cut over cells that have neighbours.
- A zone baseline **replaces** the metric. A condition does not explain a metric it is computed from. A lift and a share are different ratios.
- `SPECIALIZES` is extent containment. `CONTRASTS` is an overlapping scope with an opposite shift. `RELATED_TO` is mutual k nearest neighbours by cosine. `CO_OCCURS` weight is the capped product of co-membership alignments. `ACTIVATES` strength is alignment times insight weight. Whether that edge is walked is `graph`.
- A seed score, a path score and a node rank are the combinations §7.2 and §7.3 define. None of them is a probability unless the chapter says so.

A property the chapter states as a limit (conservative Bonferroni, flash blindness, an anchor with no link) is not a defect.

## geo

Chapters: `docs/current_docs/02_discovery.md` §2.9, `docs/current_docs/06_graph_and_storage.md` §6.1 (the spatial plane).

Code: `subgroup_miner/spatial.py` (cells, rings, coordinates), `spatial_plane.py`, `insight_graph_service/core/geosparql.py`.

H3 is the index the code uses. GeoJSON axis order is `[lon, lat]`. A zone's axis order is the one the parser documents (`cells`, `bbox`, a polygon ring, `{center, radius_m}`).

## graph

Chapters: `docs/current_docs/06_graph_and_storage.md`, `docs/current_docs/07_question_answering.md`.

Code: `graph_query_engine/` (`graph`, `traversal`, `vertical`, `search`), `core/snapshot.py`, `cypher/`.

The grammar of moves is those chapters. Do not assume the graph is directed, weighted, acyclic, or backed by a graph library until the code or the chapters say so.

## data

Contracts: `insight_contracts/`. Storage and the journal: `docs/current_docs/06_graph_and_storage.md`. The batch record: `docs/current_docs/09_operations.md`.

Code: `insight_contracts/`, `core/workspace.py`, `core/batch.py`, `chunk_journal.py`, `neo4j_mirror.py`, `fileio.py`, `EvidencePayload`.

Isolation: a workspace is the boundary. A record, file, journal row or graph element of one workspace is not readable or writable as another. Where the contract names a user, the same rule holds between users. An upload, a query string, an id or a path is validated at the edge that first accepts it, before it is stored or used as a key. A path that leaves the workspace root is a break.

## temporal

Chapters: `docs/current_docs/02_discovery.md` §2.10, `docs/current_docs/06_graph_and_storage.md` §6.1 (the temporal plane), `docs/current_docs/07_question_answering.md` §7.1–§7.4, the time rows of `docs/current_docs/11_reference.md`.

Code: `subgroup_miner/temporal.py` (calendar, core, parent period), `graph_query_engine/temporal.py` (the interval), `snapshot._temporal_plane`, `DualGraph.members`, a layer's `align`.

Project invariants:

- The grid is `day`, `week`, `month`, `quarter`, or `auto` as §2.10 chooses it, from the upload through the series, the hubs and the answer.
- Bins are named on the dataset's zone (wall clock; UTC when `tz` is empty).
- An ISO week, its year and the month that holds it (the Thursday rule) are one fact.
- A period written in the question, the period bar and `as_of` stay distinct. A period in the text wins over the bar.
- Who is active in a period comes from the trajectories (`DualGraph.members`), never from an edge. `WITHIN` is not walked. Two datasets share a hub because the period is the same calendar name.
- A pattern with no series has no trajectory. A dataset whose series file is not the one its record signs has no temporal plane. A time record with no `series_digest` (the old chain model) has no plane, and the chapter says so.
- "Current" is judged from `as_of` (the latest span end when none is given). The core's last instant is not inside it.
- Excluded by the chapters, and not a missing feature: a flash shorter than the upload is not mined as its own insight; month names in words are not read. Check that the exclusion still holds.

Thin, empty-of-spread and unmeasured bins are an estimator question. They belong to `math`.

## ux

Chapter: `docs/current_docs/08_interface.md`. §8.2 screens and look, §8.3 one visual language, §8.5 words.

Code: `sig_web_console/static/` (`index.html`, `app.js`, `graph.js`, `timeline.js`, `chat.js`, `geo.js`, `datasets.js`, `style.css`).

Project invariants:

- A person's screens are *Інсайти*, *Мапа* (once geo data is there) and *Час* (once the graph holds time). The graph and the sphere are the developer's.
- Look: neutral greys, one blue accent for links, focus, selection and switches, primary buttons in the text colour, icon buttons without a frame, radii of 3–6 px, no gradients or glows. Data colours keep their meaning.
- A control the chapter places behind developer mode (`data-dev`, off by default) is not clutter on the person's screens.
- Drawer order: what it shows, how strong, how far to trust it, when, where, then links.
- Chrome is Ukrainian. A data literal stays as the data holds it. A term's tooltip is `TERMS`.
- One action clears an answer (`clearAnswer`).

This lens judges the DOM and the page state only. The HTTP request and the response are `system`.

## prompts

Chat contract: `docs/current_docs/07_question_answering.md` §7.4–§7.5. ADS task and dictionary: `docs/current_docs/08_interface.md` §8.8, including what the engine profile already shows.

| Text | Where it is written | Who reads it |
|---|---|---|
| SIG chat | `evidence_narrator_service/narration.py` (`SYSTEM_PROMPT`) and `graph_query_engine/evidence.py` (`Evidence.to_prompt`) | the narrator, over one question's evidence |
| ADS task | `ads_bridge_service/task.py`: `build_query_parts`, `build_zones_md`, `build_metadata_md` | the ADS planner; the query also synthesis and the goal evaluator |
| ADS answer | `ads_bridge_service/prompts/joint_response.jinja`, with `build_domain_md` as its domain block | the model that rewrites the ADS report |

Shared terms in these texts: the asked area, a region of the map, a cell, a context layer, a period, trust as against the statistics.

When the review names an ADS revision, that revision's planner blocks are part of this contract. Otherwise an engine ability §8.8 does not name is `Not established`.

## system

Chapters: `docs/current_docs/12_architecture.md` (services and imports), `docs/current_docs/09_operations.md` (batch and error codes).

Code: the path across `core/engine.py`, `server/`, `evidence_narrator_service/`, `llm_model_broker/`, `compose.yaml`, and the console's API calls.

This lens owns the request the client sends and the response the server returns, and the order of calls between services. It does not own the DOM (`ux`) or the bytes of a record (`data`).

## cleanup

Repository cleanup rules: `AGENTS.md` §2 and §8 (the consolidation pass).

Scope is the change's own code and the dependency a deletion would break. Indirect use counts: the HTTP API, `insight_contracts`, dynamic registration, configuration, journal and snapshot records, the Neo4j mirror, tests, and a compatibility contract the chapter still states.
