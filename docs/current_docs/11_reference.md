# 11. Reference — glossary, identifiers, parameters, formula index

> **In one paragraph.** Lookup tables for the whole system: one name per concept, the format of every identifier, every tunable with its default and the chapter that explains it, an index of every formula with the code that computes it, and the versioned contracts that decide whether a workspace can be reused.

**Previous** [10. Verification](10_verification.md) · **Next** [12. Architecture](12_architecture.md) · **Start** [Reading guide](README.md)

---

## 11.1 Glossary

One concept, one name per layer. Code and these docs use the first column, the UI the second, the vendored lac modules the third. The lac repository ([`proj_ontology`](https://github.com/woldemarg/proj_ontology)), where the engine comes from, calls the same object a *concept* (its `:Concept` node) and describes it as a *latent attractor*; lac's v4 *entity anchors* (`:Anchor` nodes, named entities) are a different thing and have no counterpart here.

| Code / docs | UI | lac (vendored) | Meaning |
|---|---|---|---|
| pattern, insight (`Insight`, node `P-…`) | insight | chunk (a journal row) | a validated subgroup finding: scope + phenomenon + statistics ([3](03_insights.md)) |
| attractor, latent anchor (node `A-k`) | theme | concept | a living unit-norm centroid that recurring phenomena activate ([5](05_latent_anchors.md)) |
| scope, conditions | where | — | the conjunction of `attribute = value` selectors that defines the subgroup |
| cohort, extent | — | — | the set of rows a subgroup covers; selectors with the same extent are one cohort ([2.3](02_discovery.md#23-deduplication-before-validation)) |
| closed intent | scope | — | every `attribute = value` that holds on all of a cohort's rows; the pattern's conditions |
| target, metric | metric | — | the numeric column whose robust median shift (or correlation change) the pattern reports |
| robust z, shift | `±x sd` | — | `0.6745 · Δmedian / MAD`, signed, capped at 10: a shift in robust standard deviations |
| target of a cross-type run | базовий шар | — | the upload whose metrics a run mines ([2.9](02_discovery.md#29-spatial-datasets-the-geo-option)) |
| context layer | контекстний шар | — | another upload's points, one forced band of the base layer's cells: a condition, never a metric |
| cross-type run | зв'язок шарів | — | a run of the base layer with one context layer (`POST /api/crosstype`) |
| per-type counter `count_<col>_<v>` | більше подій | — | the cell's events of one value, per cell, no denominator |
| share `share_<col>_<v>` | інший склад | — | the value's share of the cell's events |
| insight status | дослідницька знахідка, замало даних | — | found and tested on the same data; too few events or cells for the test |
| CO_LOCATED between runs of one base layer | також у тих самих місцях | — | geometry of the graph, no test of the layers' joint effect |
| `WEIGHT_BY_EVENTS` | з вагою подій | — | a share confirmed with each cell weighing its events |
| `baseline=zone` | відносно своєї зони | — | every metric read against its parent cell's median |
| phenomenon | — | — | the signed statistical behaviour of a pattern: its material shifts and, when material, its correlation change |
| component | — | — | one `(label, signed coefficient)` term of the phenomenon, e.g. `("discount", +2.21)` ([4.2](04_representation.md#42-the-canonical-form)) |
| `insight_weight`, weight | evidence | weight (the scaled input magnitude) | statistical strength in `[WEIGHT_FLOOR, 1]` ([3.3](03_insights.md#33-insight-weight)) |
| admission | — | — | the graph's policy over valid insights: the R4 weight floor and the R7 batch budget (`batch.admit_insights`, [3.2](03_insights.md#32-selection-rules)) |
| ACTIVATES | membership | activation | pattern → anchor edge; `alignment` (cosine) and `strength` (alignment × weight) |
| RELATED_TO | theme link | RELATED_TO | mutual nearest-neighbour edge between anchors ([5.7](05_latent_anchors.md#57-links-between-anchors)) |
| CO_OCCURS | co-occurring themes | — | link between anchors that share member insights ([5.7](05_latent_anchors.md#57-links-between-anchors)) |
| co-membership | — | — | a membership the snapshot compiles with the assignment rule (`source: co_membership`, [5.7](05_latent_anchors.md#57-links-between-anchors)) |
| seed | match | — | a pattern resolved directly from the question ([7.2](07_question_answering.md#72-seeds)) |
| transversal, `transversal_only` | via theme, other segment | — | reached through the latent plane; `transversal_only` = and sharing no condition with any seed |
| frame (`LatentFrame`) | — | — | the single space of unit insight vectors and centroids; no centering |
| committed state (`CommittedState`) | — | — | the graph, frame and literal catalog of one commit, replaced whole by the next ([9.1](09_operations.md#91-the-batch-lifecycle)) |
| evidence payload (`EvidencePayload`) | — | — | the evidence of one question as the graph service hands it to the narrator: prompt, summary, citation manifest, view, metrics ([7.5](07_question_answering.md#75-the-language-model-and-citation-check)) |
| citation manifest | Sources | — | `P#` → pattern id, expression, dataset id, file name, batch id: what a citation is checked against ([7.5](07_question_answering.md#75-the-language-model-and-citation-check)) |
| batch | dataset card | batch | one processing run of one uploaded file ([9.1](09_operations.md#91-the-batch-lifecycle)) |
| new version (`supersedes`) | — | — | an upload, or a READY dataset by `PATCH`, that names the dataset or upload it replaces; the old one is deleted in the new version's commit ([6.8](06_graph_and_storage.md#68-deleting-a-dataset)) |
| time hub (node `T:<grid>:<period>`) | період часу | — | a calendar period (`T:week:2031-W13`) holding an event of a pattern's series or an end of its core, and every period above such a one — its week, month, quarter —, shared by every dataset that reaches it; PEAKED_AT / DROPPED_AT / STARTS_AT / ENDS_AT edges run to it, WITHIN between the levels ([6.1](06_graph_and_storage.md#61-the-structural-plane)) |
| PEAKED_AT / DROPPED_AT | пік у періоді / спад у періоді; the other end: пік знахідки / спад знахідки | — | an event of a pattern's series: the smoothed level above (below) the bins around it by a significant margin, an edge to its period's time hub ([2.10](02_discovery.md#210-time-the-calendar-grid-and-an-insights-dynamics)) |
| core (`core`) | ядро; діє в періоді | — | the shortest run of consecutive bins holding 80 % of a pattern's timed rows (`TIME_CORE_SHARE`, the twin of the geo footprint): where it lives in time; a pattern whose core overlaps a period is active in it (діє в періоді), read from the cores, never from an edge ([2.10](02_discovery.md#210-time-the-calendar-grid-and-an-insights-dynamics)) |
| STARTS_AT / ENDS_AT | починається в періоді / закінчується в періоді; the other end: початок ядра знахідки / кінець ядра знахідки | — | the first / last period of a pattern's core, an edge to its time hub at the dataset's grid, with `period`, `share` and `bins` ([6.1](06_graph_and_storage.md#61-the-structural-plane)) |
| WITHIN | входить у період; the other end: вужчий період | — | a period's parent: a day's ISO week, a week's month — the one holding most of its days, its Thursday's —, a month's quarter; one chain, never walked ([6.1](06_graph_and_storage.md#61-the-structural-plane)) |
| asked period (`ParsedQuery.when`) | період | — | the days a question asks about: a period written in it, else the console's period bar (`POST /api/search` `period`) ([7.1](07_question_answering.md#71-from-question-to-query)) |
| reference date (`stats.as_of`) | станом на | — | the latest data date of the datasets with a time column, the date the console and an answer judge what is current from ([6.1](06_graph_and_storage.md#61-the-structural-plane)) |
| trend (`rising`, `falling`, `flat`, `spike`) | динаміка: зростає, спадає, без змін, сплеск; не виміряно | — | how a pattern's smoothed level moved from its first measured bin to its last; `spike`: it moved nowhere but had an event; a pattern with no measured bin has none (не виміряно) |
| current level (`current`, below `TEMPORAL_FADE_Z`) | зараз; нижче порога | — | the smoothed level of a pattern's last measured bin, in sd of the upload |
| carrier (`carrier`) | зосереджено в | — | the condition `a = v` inside a pattern whose rows moved most in an event's bin against the pattern's other rows, beyond their usual gap; it names a cohort the one global search could not mine ([2.10](02_discovery.md#210-time-the-calendar-grid-and-an-insights-dynamics)) |
| echo (`echo_of`) | як у ширшої знахідки | — | an event a broader pattern of the same dataset (a strict subset of its conditions) has too, in the same bin and metric: one shift, told once, at the broadest ([2.10](02_discovery.md#210-time-the-calendar-grid-and-an-insights-dynamics)) |
| region (node `R:<res>:<h3>`) | — (Neo4j only) | — | an H3 cell at a listed resolution, shared by every dataset that reaches it; geo patterns are IN_REGION of it by their cells, a table level's by their events, and it is PARENT_OF-linked to its parent ([6.1](06_graph_and_storage.md#61-the-structural-plane)) |
| located link (CO_LOCATED, `relation`) | same place | — | two geo patterns of one resolution whose zones overlap, touch or lie in one region; `same_region` and `adjacent` mean the same area, not a related finding ([6.1](06_graph_and_storage.md#61-the-structural-plane), [7.4](07_question_answering.md#74-the-evidence-object)) |
| scale chain, `scale` | — | — | the vertical zoom of a geo pattern: coarser and finer patterns of the same phenomenon (a shared anchor, a region holding the finer one), then the regions above; `scale` labels a geo item against the coarser levels of its upload — `regional`, `scale-dependent`, `not_found_coarser`, `insufficient` ([7.4](07_question_answering.md#74-the-evidence-object)) |
| zones (ZONES) | zones | — | for a question without scope, the regions of one level the evidence's placed findings lie in (`vertical.places`), ranked by each answering finding's insight weight split over its places there by their key (a base edge's lift, a geo edge's share) ([7.4](07_question_answering.md#74-the-evidence-object)); the word names three things: a map cell in the plain-language answer («зони»), a pattern's extent in a located link («zones overlap»), and a ZONES entry («зона Z1» in the model's answer, system-prompt rule 10; the evidence-only summary names it «регіон Z1 (рівень 5)», as `wording` calls a coarser map level) |
| asked zone (AREA) | zone | — | map cells or a shape sent with a question; how much each geo pattern's extent and it are one place (`place_scores`) weighs the seeds, and how each finding lies in it over its events (`ZonePlace.fit`) marks it in the answer and the ADS task ([7.2](07_question_answering.md#72-seeds)); the answer calls it «виділена зона» |
| a finding's place in the asked zone (`ZonePlace.fit`) | у виділеній зоні, густіше у виділеній зоні, як по всій мапі, замало подій у зоні, переважно в інших місцях, поза виділеною зоною | — | `inside`, `concentrated`, `map-wide`, `few`, `elsewhere`, `outside`: how a finding's located events lie in the zone against the map's rate ([7.2](07_question_answering.md#72-seeds)) |
| indicator, unit | *Що вимірюють метрики* | — | what a metric measures and in which unit, declared per dataset (`indicators`), so that metrics of two datasets compare by meaning, not by column name ([2.1](02_discovery.md#21-ingestion)) |
| declared glossary | *Що означають колонки* | — | the uploader's names for columns and `column=value` pairs (`glossary`), folded with the metadata document's titles and the indicators into one `user_glossary` every reading and the prompt use ([2.1](02_discovery.md#21-ingestion)) |
| metadata document | *Документ метаданих* | — | a text file describing the dataset and each column (`Key: value` blocks); the prompt quotes its column notes as `DATASET CONTEXT`, a reference that asserts nothing about the findings ([7.4](07_question_answering.md#74-the-evidence-object)) |
| source, reliability | *Джерело*, *Надійність джерела* | — | where a dataset comes from and how far it is trusted: the Admiralty source-reliability code `A` (completely reliable) … `E` (unreliable), `F` (cannot be judged, the default); metadata of the dataset, not of its findings ([2.1](02_discovery.md#21-ingestion)) |
| credibility (`credibility_basis`) | — | — | how far other independent sources confirm a finding: 1 confirmed, 2 another source has the metric (for a geo finding, also events at its place), 5 contradicted, 6 cannot be judged; computed from the graph, never from the statistics ([6.2](06_graph_and_storage.md#62-the-graph-schema)) |
| integrity | *integrity* badge | — | whether a record still matches its digest: a finding's statistics (`record_digest`) or what the graph reads of its dataset (`metadata_digest`); `ok`, `mismatch` (excluded, or its declarations ignored), `unverified` (written before digests, or with its digest removed) ([13.4](13_trust.md#134-integrity)) |
| trust line (`trust:`) | trust badges | — | an evidence item's source reliability, credibility and integrity, kept apart, once the graph has a declared source, a reliability other than `F`, a dataset whose metadata failed its check, or two uploads ([7.4](07_question_answering.md#74-the-evidence-object), [13](13_trust.md)) |
| workspace | — | — | the folder that holds one knowledge base (`WORKSPACE_DIR`) ([6.3](06_graph_and_storage.md#63-the-workspace-on-disk)) |
| degraded start | — | — | a start on a workspace the engine cannot serve: writes and questions refused with `workspace_degraded` until a reset ([6.5](06_graph_and_storage.md#65-versions-degraded-start-and-reset)) |
| bounded context | — | — | a package that owns one part of the model and imports only what [12.2](12_architecture.md#122-dependency-direction) allows ([12.1](12_architecture.md#121-bounded-contexts)) |
| shared kernel (`insight_contracts`) | — | — | the standard-library package all others speak: the insight, the graph vocabulary, how an insight reads, the evidence payload |
| graph service (`insight_graph_service`) | — | — | the service that owns the workspace, the batch lifecycle, the dual graph, the Neo4j mirror and the evidence for a question ([9](09_operations.md)) |
| narrator (`evidence_narrator_service`) | chat | — | the service that verbalises an evidence payload through the LLM and checks every citation ([7.5](07_question_answering.md#75-the-language-model-and-citation-check)) |
| broker (`llm_model_broker`) | — | — | the LLM model broker: one OpenAI-compatible endpoint that holds the upstream model, its key and the provider routing ([12.4](12_architecture.md#124-services-and-contracts)) |
| ADS bridge (`ads_bridge_service`) | ADS | — | the service that hands a drawn zone's question to ADS, the agentic data-science service, with the zone's insights as established facts ([8.8](08_interface.md#88-a-zones-question-to-ads)) |
| console (`sig_web_console`) | — | — | the static web UI and its nginx edge, one origin for both APIs ([8](08_interface.md)) |

**In Ukrainian** (`insight_contracts/wording.py`, `TERMS`: key → name and a one-line meaning; the console keeps a copy, `TERMS` in `app.js`, that `tests/test_wording.py` holds equal and checks against this table). A relation's name labels the node at the other end, so `SPECIALIZES` from the narrower insight reads *ширший інсайт* and from the broader one *вужчий інсайт*. The canonical form stays English ([4.2](04_representation.md#42-the-canonical-form)).

| Family | Key and name |
|---|---|
| an insight | `insight` інсайт · `theme` тема · `scope` де · `metric` метрика · `segment` сегмент |
| its statistics | `sd` sd · `weight` сила свідчення · `support` рядки · `p_adjusted` скоригована p · `p_context` нуль шару · `context_confounded` пояснюється фоном зони · `context_family` замало свідчень після поправки · `outside_cross_type` без умови шару · `layer_time` час шару · `stability` стабільність · `drivers` супутні чинники · `covariance` зміна зв'язку · `aliases` інші умови |
| trust | `reliability` надійність джерела · `reliability_A` цілком надійне · `reliability_B` здебільшого надійне · `reliability_C` досить надійне · `reliability_D` переважно ненадійне · `reliability_E` ненадійне · `reliability_F` надійність не оцінено · `credibility` підтвердження · `credibility_1` підтверджено іншим джерелом · `credibility_2` не підтверджено · `credibility_5` суперечить іншому джерелу · `credibility_6` немає іншого джерела · `integrity` цілісність · `integrity_ok` цілісність підтверджено · `integrity_mismatch` цілісність порушено · `integrity_unverified` цілісність не перевірено |
| scale label (`scale_<label>`) | `scale_regional` тримається на ширшому рівні · `scale_scale-dependent` змінюється з масштабом · `scale_not_found_coarser` на ширшому рівні не підтверджено · `scale_insufficient` один рівень |
| how an answer reached it (`role_<role>`) | `role_seed` відповідає питанню · `role_structural` пов'язана знахідка · `role_transversal` через тему · `role_vertical_up` ширший рівень · `role_vertical_down` детальніший рівень · `transversal_only` інший сегмент · `located` лише за місцем |
| relations (`<TYPE>`, `<TYPE> (in)`) | `ACTIVATES` належить до теми · `ACTIVATES (in)` інсайт теми · `RELATED_TO` пов'язана тема · `RELATED_TO (in)` пов'язана тема · `CO_OCCURS` спільна тема · `CO_OCCURS (in)` спільна тема · `SPECIALIZES` ширший інсайт · `SPECIALIZES (in)` вужчий інсайт · `CONTRASTS` протилежний зсув · `CONTRASTS (in)` протилежний зсув · `SIBLING` сусідній варіант · `SIBLING (in)` сусідній варіант · `CO_LOCATED` те саме місце · `CO_LOCATED (in)` те саме місце · `IN_REGION` у регіоні · `IN_REGION (in)` інсайт у регіоні · `PARENT_OF` ширший регіон · `PARENT_OF (in)` вужчий регіон · `HAS_SCOPE` колонка умови · `HAS_SCOPE (in)` інсайт за колонкою · `TARGETS` метрика інсайту · `TARGETS (in)` інсайт про метрику |
| the map | `cell` комірка · `region` регіон · `zone` зона · `points` події · `cells_extent` комірки · `cells_events` комірки подій · `cells_in_view` комірки у вікні · `window_lift` частота у вікні · `place_lift` частота в регіоні · `compactness` суцільність · `n_eff` ефективний обсяг · `moran_i` схожість сусідів · `sac` поправка на сусідство |
| a theme | `mass` вага теми · `evidence_mass` вага з відповідністю · `dispersion` розкид |
| score breakdown | `weight_effect` множник зсуву · `weight_support` множник обсягу · `weight_emm` множник зміни зв'язків · `sd_score` оцінка зсуву · `emm_score` оцінка зміни зв'язків · `volume_utility` корисність обсягу |

## 11.2 Identifiers

| Identifier | Format | Example | Defined in |
|---|---|---|---|
| dataset id | `ds-` + 12 hex of `sha256(file bytes ‖ bands ‖ categories ‖ geo ‖ point columns a table level leaves out ‖ time column and grid)` | `ds-6e53eb7fb0f9` | [2.1](02_discovery.md#21-ingestion) |
| upload id | `up-` + 12 hex of `sha256(file bytes)`, options left out: one per uploaded file, shared by its levels | `up-3f1c0a9b2d4e` | [2.9](02_discovery.md#29-spatial-datasets-the-geo-option) |
| batch id | `B` + UTC `YYYYMMDDTHHMMSS` + `-` + 6 hex | `B20261001T112454-ff7fe6` | [9.1](09_operations.md#91-the-batch-lifecycle) |
| writer lock | `<workspace>.writer.lock` beside the workspace folder, holding the writer's pid | `workspace.writer.lock` | [6.4](06_graph_and_storage.md#64-commit-rollback-and-recovery) |
| pattern id | `P-` + 12 hex of `sha1(dataset id, condition expressions of the conditions sorted by (attribute, value))` | `P-bc4657a04746` | [3.1](03_insights.md#31-the-insight-record) |
| row-set identity | `row_hash`: 16 hex of `sha1(sorted covered row positions)` | `cda451bada571c5d` | [3.1](03_insights.md#31-the-insight-record) |
| attractor id | integer `k` from lac; graph node `A-k` | `A-1` | [5.2](05_latent_anchors.md#52-one-batch-through-the-ontology) |
| schema node ids | `D:<dataset>:<column>`, `M:<dataset>:<column>`, `DS:<dataset>`, `B:<batch>` | `M:ds-6e53eb7fb0f9:discount` | [6.2](06_graph_and_storage.md#62-the-graph-schema) |
| time hub | `T:<grid>:<period>`: the grid's unit and the calendar period (ISO week `YYYY-Www`, `YYYY-MM`, `YYYY-Qn`, `YYYY-MM-DD`) | `T:week:2031-W13` | [6.1](06_graph_and_storage.md#61-the-structural-plane) |
| edge id | `<TYPE>:<source>-><target>` | `ACTIVATES:P-bc4657a04746->A-1` | [6.2](06_graph_and_storage.md#62-the-graph-schema) |
| RDF IRI | `urn:sig:<node id>`; a geometry `urn:sig:<node id>:geometry`; the vocabulary `urn:sig:vocab#` | `urn:sig:P-bc4657a04746` | [6.9](06_graph_and_storage.md#69-rdf-export) |
| journal row id | position of the vector in `journal/embeddings.mmap` | `1` | [6.3](06_graph_and_storage.md#63-the-workspace-on-disk) |
| representation fingerprint | 10 hex of `sha1(EmbeddingSpec fields)` | `3d08cee697` (GPU), `5098e2b028` (CPU) | [4.6](04_representation.md#46-representation-identity-and-versions) |
| citation key | `P` + 1-based rank in the evidence | `[P1]`, grouped `[P4, P7]` | [7.4](07_question_answering.md#74-the-evidence-object) |
| condition expression | `attribute=value` (no spaces, no quotes) | `category=phones` | [3.1](03_insights.md#31-the-insight-record) |
| EDA selector | the selector's rendering (pysubgroup 0.7.7's, kept by the vendored `EqualitySelector`), kept verbatim as provenance | `category=='phones' AND region=='US'` | [2.2](02_discovery.md#22-the-eda-engine-in-five-steps) |

Same bytes and options give the same dataset id; the same dataset and conditions give the same pattern id. That is what makes re-ingestion idempotent and lets the pattern id double as the duplicate guard.

## 11.3 Parameters

The graph service's settings tree (`insight_graph_service/core/settings.py`, loading rules in [9.3](09_operations.md#93-configuration)) has one section per package, one shared `PhenomenonThresholds` and the service's own fields. Every field is set from the process environment by its upper-case name; host runs copy the repository's `.env` (template `.env.sample`) into the environment first. Explicit overrides to `load_settings` win. The narrator and the broker read their own variables, listed at the end.

| Section, group | Parameter (default) | Explained in |
|---|---|---|
| `MinerConfig` (`subgroup_miner/config.py`) — ingestion | `MIN_ROWS` 50, `BIN_COLUMNS` "", `CATEGORICAL_COLUMNS` "" | [2.1](02_discovery.md#21-ingestion) |
| `MinerConfig` — spatial datasets | `GEO_RESOLUTION` 7, `MIN_CELL_POINTS` 5, `CONTEXT_PERMUTATIONS` 199 (draws of the context null; 0 turns it off), `WEIGHT_BY_EVENTS` true (a share's confirmation weighs each cell by its events; the search stays per cell) | [2.9](02_discovery.md#29-spatial-datasets-the-geo-option) |
| `MinerConfig` — discovery | `COMPUTE_BUDGET` 5000, `VALIDATION_BUDGET` 50, `MIN_SEARCH_DIMENSIONS` 3, `EDA_RANDOM_SEED` 42, `REDUNDANCY_JACCARD` 0.88 | [2](02_discovery.md) |
| `MinerConfig` — validity rules | `MIN_SUPPORT_ROWS` 30, `MIN_EFFECT_Z` 0.5, `MAX_P_ADJUSTED` 0.05, `MIN_STABILITY` 0.5 | [3.2](03_insights.md#32-selection-rules) |
| `MinerConfig` — weight | `WEIGHT_EFFECT_REF` 1.5, `WEIGHT_EXPONENTS` (0.35, 0.25, 0.10, 0.10), `WEIGHT_FLOOR` 0.05 | [3.3](03_insights.md#33-insight-weight) |
| `MinerConfig` — time | `TEMPORAL_MIN_ROWS_BIN` 30, `TEMPORAL_PROCESS_NOISE` 0.1, `TEMPORAL_EVENT_P` 0.05, `TEMPORAL_TIE_SHARE` 0.25 | [2.10](02_discovery.md#210-time-the-calendar-grid-and-an-insights-dynamics) |
| `MinerConfig` — structural lattice | `CONTRAST_MIN_OVERLAP` 0.5, `CONTRAST_MIN_SHIFT` 0.5 | [6.1](06_graph_and_storage.md#61-the-structural-plane) |
| `TopologyConfig` (`attractor_topology/config.py`) — representation | `MODEL_DIR` (`models`), `EMBEDDING_DEVICE` auto, `BLOCK_WEIGHTS` (0.45, 0.55, 1.0), `EMM_COMPONENT_WEIGHT` 0.5 | [4.3](04_representation.md#43-the-tripartite-vector), [4.4](04_representation.md#44-the-embedding-model) |
| `TopologyConfig` — extraction | `CONCEPTS_PER_CHUNK` 1, `DICTIONARY_K_MIN` 4, `DICTIONARY_K_STEP` 2, `MAX_CONCEPT_COUNT` 80, `RECONSTRUCTION_ERROR_TOLERANCE` 0.015, `DEAD_CONCEPT_PENALTY` 0.05, `MAX_DEAD_CONCEPT_RATIO` 0.25, `DICTIONARY_BATCH_SIZE` 256, `DICTIONARY_INPUT_SCALE` 10, `RANDOM_SEED` 42, `SOFT_MERGE_LOW` 0.95, `MIN_ACTIVATION_ALIGNMENT` 0.20 | [5.3](05_latent_anchors.md#53-extraction-omp-k-sweep-with-signed-repair) |
| `TopologyConfig` — assignment | `MIN_ASSIGN_THRESHOLD` 0.88, `MAX_ASSIGN_THRESHOLD` 0.92, `ADAPTIVE_PERCENTILE` 85, `TOP_K_ASSIGN` 2, `MIXTURE_RATIO` 0.80, `CENTROID_ALPHA` 0.05, `ORPHAN_BUFFER_MIN_FACTOR` 3 | [5.4](05_latent_anchors.md#54-assignment-ema-and-orphans), [5.10](05_latent_anchors.md#510-calibration-per-embedder) |
| `TopologyConfig` — guards | `DENSITY_FLOOR` 0.25, `DENSITY_MULTIPLE` 3.0, `MAX_CENTROID_STEP` 0.10, `WARN_ORPHAN_RATE` 0.50, `WARN_MIN_EXTRACTION_YIELD` 0.10, `WARN_AVG_DEGREE` (1.0, 8.0) | [5.6](05_latent_anchors.md#56-stability-guards) |
| `TopologyConfig` — anchor links | `RELATED_TO_PEER_COUNT` 3, `RELATED_TO_MIN_WEIGHT` 0.30 | [5.7](05_latent_anchors.md#57-links-between-anchors) |
| `QueryConfig` (`graph_query_engine/config.py`) — literal grounding | `GROUNDING_MIN_COSINE` 0.30 (centred cosine; embedder-specific); fixed in `graph_query_engine/question.py`: `CHAR_MIN` 0.30, `CHAR_MAX_LEN_DIFF` 3, `MARGIN_MIN` 0.15, `MARGIN_K` 5, `LOWE_MAX` 0.85, `MAX_SPAN` 3, `ACRONYM_MAX_LEN` 4 | [7.1.1](07_question_answering.md#711-literal-grounding) |
| `QueryConfig` — traversal | `MAX_LATENT_HOPS` 1, `TRAVERSAL_MAX_DEPTH` 5, `MAX_RETRIEVED` 12 | [7.3](07_question_answering.md#73-transversal-traversal) |
| `QueryConfig` — freshness | `TEMPORAL_RECENCY_HALF_LIFE_DAYS` 90 (0 switches it off) | [7.2](07_question_answering.md#72-seeds) |
| constants, not settings (nobody sets them; changing one is a code change) | `subgroup_miner/spatial.py`: `GEO_SHARE_MAX_LEVELS` 8, `GEO_MODE_MAX_LEVELS` 40, `GEO_COLOCATION_MIN` 0.3, `GEO_REGION_MIN_SHARE` 0.2, `GEO_AUTO_RESOLUTIONS` 10 … 3, `GEO_DENSE_POINTS_MIN` 0.5, `CELL_AREA_SPREAD` 0.05, `GEO_AUTO_MAX_CELLS` 5,000, `GEO_AUTO_MIN_CELLS` 500, `GEO_LEVELS_MAX` 3, `COLOCATED_TOP` 3, `GEO_FOOTPRINT_SHARE` 0.8, `GEO_LOCATED_MIN` 0.8, `GEO_LIFT_MIN` 1.5, `GEO_LIFT_PRIOR` 30 (the map window's and a zone's smoothed lift, `smoothed_lift`), `GEO_LIFT_MIN_REGIONS` 12, `GEO_LINK_MIN_EVENTS` 30, `GEO_LINK_FDR` 0.05; `subgroup_miner/spatial_plane.py`: `MAX_ZONE_CELLS` 1,000,000 (a zone's cells at the level it is read at, bounded before it is filled); `insight_graph_service/core/geo_views.py`: `ZONE_CACHED_MAX_CELLS` 50,000 (a larger zone's places are not cached); `insight_graph_service/core/uploads.py`: `LINK_MIN_LEVEL` 8 (a layer link on a coarser level is refused unless `allow_coarse` and never offered; preliminary until the spike #281); `subgroup_miner/temporal.py`: `TIME_MIN_READ` 0.5 (the share of the rows a column `time=auto` picks reads), `TIME_CORE_SHARE` 0.8 (the share of a pattern's timed rows its core holds, the footprint's twin); `graph_query_engine/vertical.py`: `VERTICAL_MAX_PER_PATTERN` 3, `VERTICAL_MAX_TOTAL` 10, `VERTICAL_MIN_SHARE` 0.5 (also the share at which a geo pattern lies in a region), `ZONES_MAX` 5 (also a pattern's places a level); `insight_graph_service/server/views.py`: `IN_REGION_SHOWN` 25, `NEIGHBOURS_SHOWN` 50; `graph_query_engine/seeds.py`: `SEED_TOP_K` 3, `SEED_MIN_SCORE` 0.25, `SEED_RELATIVE_MIN` 0.75, `SEED_PLACE_WEIGHT` 0.35, `SEED_OWN_TIER` 2, `SEED_TIME_WEIGHT` 0.35, `SEED_RECENCY_WEIGHT` 0.35, `SCOPE_EXTRA_PENALTY` 0.2; `graph_query_engine/question.py`: `PHRASE_MIN_COVER` 0.75; `traversal.py`: `STRUCTURAL_HOPS` 1, `STRUCTURAL_EDGE_DECAY` 0.85, `LATTICE_EDGES` (SPECIALIZES both ways, CONTRASTS, CO_LOCATED), `RECENCY_RANK_WEIGHT` 0.5; `evidence.py`: `EVIDENCE_MAX_PATTERNS` 10 | [2.9](02_discovery.md#29-spatial-datasets-the-geo-option), [7.2](07_question_answering.md#72-seeds)–[7.4](07_question_answering.md#74-the-evidence-object) |
| `PhenomenonThresholds` (`insight_contracts/insight.py`; one instance shared by the three sections) | `MIN_EMM_SCORE` 0.08, `WEIGHT_EMM_REF` 0.08, `MIN_COMPONENT_Z` 0.5, `TEMPORAL_EVENT_EXCESS` 0.5, `TEMPORAL_FADE_Z` 0.5 | [3.2](03_insights.md#32-selection-rules), [3.3](03_insights.md#33-insight-weight), [4.2](04_representation.md#42-the-canonical-form), [2.10](02_discovery.md#210-time-the-calendar-grid-and-an-insights-dynamics) |
| `Settings` (`insight_graph_service/core/settings.py`) — paths, upload, map | `WORKSPACE_DIR` (`workspace`), `MAX_UPLOAD_MB` 200, `GEO_MAX_POINTS` 5000, `GEO_REGION_LEVELS` `7,5,3,1` (the region resolutions of the spatial plane, [6.1](06_graph_and_storage.md#61-the-structural-plane)), `TEMPORAL_MIN_BINS` 3, `TEMPORAL_MAX_BINS` 1000 (the bins a time column must fill and may span, [2.10](02_discovery.md#210-time-the-calendar-grid-and-an-insights-dynamics)) | [6.3](06_graph_and_storage.md#63-the-workspace-on-disk), [8.1](08_interface.md#81-http-api) |
| `Settings` — admission | `MIN_INSIGHT_WEIGHT` 0.2, `MAX_INSIGHTS_PER_BATCH` 200 | [3.2](03_insights.md#32-selection-rules) |
| `Settings` — Neo4j | `NEO4J_ENABLED` false, `NEO4J_URI` `bolt://localhost:7687`, `NEO4J_USER` `neo4j`, `NEO4J_PASSWORD` "", `NEO4J_DATABASE` `sigv1`, `NEO4J_LOAD_BATCH_SIZE` 5000 | [6.6](06_graph_and_storage.md#66-neo4j-mirror) |
| `Settings` — web | `WEB_HOST` 127.0.0.1, `WEB_PORT` 8765 | [8.6](08_interface.md#86-configuration-failure-modes-and-tests) |
| `NarratorSettings` (`evidence_narrator_service/settings.py`) — graph service | `INSIGHT_GRAPH_URL` `http://127.0.0.1:8765`, `INSIGHT_GRAPH_TIMEOUT_S` 600 | [7.5](07_question_answering.md#75-the-language-model-and-citation-check) |
| `NarratorSettings` — LLM | `LLM_BASE_URL` `http://127.0.0.1:8080/v1` (the broker), `LLM_TIMEOUT_S` 120, `LLM_TEMPERATURE` 0.1, `LLM_MAX_TOKENS` 1200 | [7.5](07_question_answering.md#75-the-language-model-and-citation-check) |
| broker (`llm_model_broker/server.py`, `Settings.from_env`) | `GEMMA_BASE_URL` (required), `GEMMA_MODEL_NAME` (required), `GEMMA_CHAT_ENDPOINT` `/chat/completions`, `GEMMA_API_KEY` "", `GEMMA_PROVIDER` "" (OpenRouter provider slugs, in order, no fallbacks), `GEMMA_CONNECT_TIMEOUT_SEC` 5, `GEMMA_READ_TIMEOUT_SEC` 120 | [12.4](12_architecture.md#124-services-and-contracts) |
| `AdsSettings` (`ads_bridge_service/settings.py`) | `ADS_URL` `http://127.0.0.1:8000`, `ADS_LLM_URL` `http://127.0.0.1:8080`, `ADS_GRAPH_URL` and `ADS_NARRATOR_URL` `http://127.0.0.1:8765`, `ADS_JOB_TIMEOUT_S` 1200, `ADS_POLL_S` 5 | [8.8](08_interface.md#88-a-zones-question-to-ads) |
| entry points (not settings fields) | `NARRATOR_HOST`, `NARRATOR_PORT` (127.0.0.1, 8766) for `python -m evidence_narrator_service`; `BROKER_HOST`, `BROKER_PORT` (127.0.0.1, 8080) for `python -m llm_model_broker`; compose's `SIG_WEB_PORT` 8765, `SIG_NEO4J_HTTP_PORT` 17474, `SIG_NEO4J_BOLT_PORT` 17687, `SIG_NEO4J_PASSWORD` `sig-local-password`, `SIG_IMAGE_NAMESPACE` `sig` (the images' names) | [9.2](09_operations.md#92-command-line), [12.5](12_architecture.md#125-containers-and-start-order) |

**Fixed constants** that are not configurable but enter the mathematics or the behaviour:
- **In the EDA** ([2.2](02_discovery.md#22-the-eda-engine-in-five-steps)): the 95 % mass and correlation limits, the 1.10 nesting factor, the size floor `n_min`, `ROBUST_Z_CAP` 10, `BOOTSTRAP_RESAMPLES` 20, the JS 0.15 / χ² `0.01 / #categoricals` confounder gate and the 1.5 hidden-shift limit.
- **In `attractor_topology/encoder.py`** ([4.4](04_representation.md#44-the-embedding-model)): the embedding model `QWEN_MODEL` (`Qwen/Qwen3-Embedding-0.6B`) at `QWEN_REVISION`, `TRUNCATE_DIM` 384, the query instruction (`QUERY_TASK` in `QUERY_PROMPT`) and `ENCODE_BATCH_SIZE` 16.
- **In `evidence_narrator_service/llm_client.py`** ([7.5](07_question_answering.md#75-the-language-model-and-citation-check)): `HEALTH_TTL_S` 15.

## 11.4 Formula index

Every quantity the system computes, where it is explained and which code computes it.

| Quantity | Explained in | Code |
|---|---|---|
| dataset id, pattern id, row hash | [2.1](02_discovery.md#21-ingestion), [3.1](03_insights.md#31-the-insight-record) | `subgroup_miner/ingestion.py::dataset_fingerprint`, `insight_contracts/insight.py::pattern_id`, `subgroup_miner/discovery.py::build_insights` |
| ε² grouping power | [2.2](02_discovery.md#22-the-eda-engine-in-five-steps) | `subgroup_miner/vendor/eda/main_upd.py::step2_evaluate_macro_groupings` |
| robust scale (MAD with fallback), robust z | [2.2](02_discovery.md#22-the-eda-engine-in-five-steps) | `main_upd.py`: `calculate_mad`, `robust_z_score` |
| SD score, EMM score, volume utility | [2.2](02_discovery.md#22-the-eda-engine-in-five-steps) | `main_upd.py::step4_evaluate_micro_slices` |
| bootstrap stability, confounder drivers | [2.2](02_discovery.md#22-the-eda-engine-in-five-steps) | `main_upd.py::step4b_deep_validation` |
| closed intent, near-duplicate Jaccard, `temp_index` | [2.3](02_discovery.md#23-deduplication-before-validation) | `subgroup_miner/discovery.py`: `closed_intent`, `prune_near_duplicates`, `run_discovery` |
| signed shift, EMM per pair, covariance pair, median test, Bonferroni | [2.4](02_discovery.md#24-what-the-adapter-adds) | `subgroup_miner/discovery.py`: `run_discovery` (EMM per pair), `_covariance_pair`, `_median_test`, `build_insights` (signed shift, Bonferroni) |
| a context layer's band (disk sums, quarter edges), the context null `p_context` (sequential, adjusted over `context_family`) | [2.9](02_discovery.md#29-spatial-datasets-the-geo-option) | `subgroup_miner/context.py`: `context_layer`, `disk_sums`, `band`, `deal`, `dealt_band`; `subgroup_miner/discovery.py::_context_evidence` |
| per-type counter `count_<col>_<v>` (a type's own question; its share written too), the occupied cells' mean area as `exposure` | [2.9](02_discovery.md#29-spatial-datasets-the-geo-option) | `subgroup_miner/spatial.py::build_cells` |
| zone baseline: a counter as `log(1 + n)`, every metric minus its zone's median; the events kept as counted for the weights and the hover | [2.9](02_discovery.md#29-spatial-datasets-the-geo-option) | `subgroup_miner/spatial.py::build_cells` (`SpatialContext.events`) |
| Kish's effective size (Σw)² / Σw² of a share's test under event weights, times the Moran factor, no floor | [2.9](02_discovery.md#29-spatial-datasets-the-geo-option) | `subgroup_miner/discovery.py::_median_z`, `_event_weights`, `_weighted_stats` |
| per-type counter `count_<col>_<v>` (a type's own question; its share written too), the occupied cells' mean area as `exposure` | [2.9](02_discovery.md#29-spatial-datasets-the-geo-option) | `subgroup_miner/spatial.py::build_cells` |
| zone baseline: a counter as `log(1 + n)`, every metric minus its zone's median; the events kept as counted for the weights and the hover | [2.9](02_discovery.md#29-spatial-datasets-the-geo-option) | `subgroup_miner/spatial.py::build_cells` (`SpatialContext.events`) |
| Kish's effective size (Σw)² / Σw² of a share's test under event weights, times the Moran factor, no floor | [2.9](02_discovery.md#29-spatial-datasets-the-geo-option) | `subgroup_miner/discovery.py::_median_z`, `_event_weights`, `_weighted_stats` |
| calendar bins, an insight's series (z, its standard error), RTS smoothing, the event gate, trend | [2.10](02_discovery.md#210-time-the-calendar-grid-and-an-insights-dynamics) | `subgroup_miner/temporal.py`: `calendar_bins`, `annotate`, `rts_smooth`, `detect_events`, `trend`, `dynamics` |
| selection predicates | [3.2](03_insights.md#32-selection-rules) | `subgroup_miner/selection.py::select_insights` |
| admission (R4 weight floor, R7 budget) | [3.2](03_insights.md#32-selection-rules) | `insight_graph_service/core/batch.py::admit_insights` |
| weight factors and weighted geometric mean | [3.3](03_insights.md#33-insight-weight) | `subgroup_miner/selection.py`: `weight_factors`, `insight_weight` |
| phenomenon components | [4.2](04_representation.md#42-the-canonical-form) | `attractor_topology/canonical.py::canonicalize` |
| tripartite vector, cosine decomposition | [4.3](04_representation.md#43-the-tripartite-vector) | `attractor_topology/encoder.py`: `InsightEncoder.encode`, `InsightEncoder.encode_query` |
| OMP K-sweep, signed repair | [5.3](05_latent_anchors.md#53-extraction-omp-k-sweep-with-signed-repair) | `attractor_topology/vendor/lac/ontology_engine.py`: `extract_attractors`, `repair_extraction` |
| adaptive threshold, assignment, EMA with inertia | [5.4](05_latent_anchors.md#54-assignment-ema-and-orphans) | `ontology_engine.py`: `compute_adaptive_threshold`, `assign_and_update`; `attractor_topology/vendor/lac/storage.py::ConceptStore.update_concept_centroid` |
| hub threshold, damping, trust region | [5.6](05_latent_anchors.md#56-stability-guards) | `attractor_topology/vendor/lac/observability.py::density_threshold`; `attractor_topology/ontology.py`: `LatentOntology._damping`, `LatentOntology._clamp_steps` |
| mutual kNN links | [5.7](05_latent_anchors.md#57-links-between-anchors) | `ontology_engine.py::calculate_knn_topology` |
| co-memberships, co-occurrence links | [5.7](05_latent_anchors.md#57-links-between-anchors) | `insight_graph_service/core/snapshot.py`: `_activation_edges`, `co_occurrence_edges` |
| signature, label, dispersion, evidence mass | [5.8](05_latent_anchors.md#58-how-an-anchor-is-described) | `insight_graph_service/core/snapshot.py`: `attractor_signature`, `_attractor_nodes` |
| alignment, strength | [5.9](05_latent_anchors.md#59-activation-records-and-batch-metrics) | `attractor_topology/ontology.py::LatentOntology._activation_records`, `insight_graph_service/core/snapshot.py::_activation_edges` |
| batch metrics and warnings | [5.9](05_latent_anchors.md#59-activation-records-and-batch-metrics) | `attractor_topology/ontology.py::LatentOntology` (`BatchMetrics`), `observability.py::apply_health_warnings` |
| structural edges, contrast overlap, TARGETS weight | [6.1](06_graph_and_storage.md#61-the-structural-plane), [6.2](06_graph_and_storage.md#62-the-graph-schema) | `subgroup_miner/lattice.py::structural_edges`, `insight_graph_service/core/snapshot.py::_schema_plane` (TARGETS) |
| query components, seed score | [7.1](07_question_answering.md#71-from-question-to-query), [7.2](07_question_answering.md#72-seeds) | `graph_query_engine/question.py::parse_query`, `graph_query_engine/seeds.py::score_pattern` |
| a calendar period's interval, a pattern's time score, its freshness and its age from a date, its time line | [7.1](07_question_answering.md#71-from-question-to-query), [7.2](07_question_answering.md#72-seeds), [7.4](07_question_answering.md#74-the-evidence-object) | `graph_query_engine/temporal.py`: `period_interval`, `time_score`, `recency`, `core_age`, `time_facts`, `time_line` |
| a pattern's core, the period above a bin, the patterns of a period | [2.10](02_discovery.md#210-time-the-calendar-grid-and-an-insights-dynamics), [6.1](06_graph_and_storage.md#61-the-structural-plane) | `subgroup_miner/temporal.py`: `core_span`, `parent_period`, `period_bounds`; `insight_graph_service/core/snapshot.py::_hub`; `graph_query_engine/graph.py::DualGraph.members` |
| a zone's place score (overlap of a pattern's extent with the zone) | [7.2](07_question_answering.md#72-seeds) | `subgroup_miner/spatial_plane.py`: `geometry_to_cells`, `zone_measures`; `insight_graph_service/core/geo_views.py::place_scores` |
| how a finding lies in a zone (events in the zone, share, cover, raw ratio, smoothed lift, binomial tail, fit) | [7.2](07_question_answering.md#72-seeds) | `subgroup_miner/spatial_plane.py`: `points_in_zone`, `zone_measures`, `smoothed_lift`, `zone_fit`; `insight_contracts/graph.py::ZonePlace` |
| a region's characteristic insights (its events against their map-wide share, with a prior; a coarser region's inherited), the IN VIEW list over the regions in focus, its levels folded | [8.7](08_interface.md#87-the-map) | `insight_graph_service/core/geo_views.py`: `_region_sets`, `_rows`, `window_view`, `geo_window`, `_fold_levels`; `graph_query_engine/vertical.py`: `restating`, `affinity`; `subgroup_miner/spatial_plane.py`: `event_regions`, `footprint`, `link_min_events` |
| literal grounding: centred cosine, local margin, Lowe's ratio, char_wb TF-IDF, wildcard scope | [7.1.1](07_question_answering.md#711-literal-grounding) | `graph_query_engine/question.py`: `build_catalog`, `_ground`, `_bind`; `seeds.py::score_pattern`; `insight_graph_service/core/engine.py::Engine._committed_state` (the cached vectors) |
| path score, node rank, scope overlap | [7.3](07_question_answering.md#73-transversal-traversal) | `graph_query_engine/traversal.py::traverse` |
| structural closure; the naive text ranking | [7.6](07_question_answering.md#76-baselines) | `graph_query_engine/search.py::compute_baselines`, `traversal.py::structural_closure`; `scripts/experiment.py`, `scripts/attractor_benchmark.py` (`text_nn`) |
| citation check, provenance footer | [7.5](07_question_answering.md#75-the-language-model-and-citation-check) | `evidence_narrator_service/narration.py`: `check_citations`, `answer` |
| credibility (phases A and B), record and metadata digests, recomputation from the upload | [6.2](06_graph_and_storage.md#62-the-graph-schema), [6.7](06_graph_and_storage.md#67-configuration-and-guarantees), [13](13_trust.md) | `insight_graph_service/core/snapshot.py`: `credibility`, `compute_integrity`, `metadata_digest`; `insight_contracts/insight.py::record_digest`; `subgroup_miner/discovery.py::recompute_statistics`, `insight_graph_service/core/engine.py::verify_diff` |
| sphere projection | [8.4](08_interface.md#84-the-latent-sphere) | `insight_graph_service/server/views.py::project_to_sphere` |
| recall@k, precision@k, MRR | [10.3](10_verification.md#103-hypothesis-benchmark) | `scripts/experiment.py`: `run_experiment`, `_score` |

## 11.5 Versioned contracts

Two version strings in `attractor_topology/models.py` and one fingerprint decide whether stored vectors and text can be compared with what the current code produces; `SNAPSHOT_VERSION` (`insight_contracts/graph.py`) fixes the snapshot's layout.

| Version | Value | Covers |
|---|---|---|
| `CANONICAL_VERSION` | `ltir-canon-4` | the canonical form: both text contracts, the closed-intent scope, the phrase grammar, component labels and coefficients (covariance insights cite only their correlation change) ([4.2](04_representation.md#42-the-canonical-form)) |
| `REPRESENTATION_VERSION` | `ltir-rep-3` | what is embedded and how it is composed: block layout, re-normalisation, the uncentred frame ([4.3](04_representation.md#43-the-tripartite-vector)) |
| fingerprint | `sha1` of `EmbeddingSpec` | both versions plus model id and revision, dimensions, storage and compute dtype, truncation, query instruction, normalisation, block weights, EMM component weight and the three component settings (`MIN_COMPONENT_Z`, `MIN_EMM_SCORE`, `WEIGHT_EMM_REF`) ([4.6](04_representation.md#46-representation-identity-and-versions)) |
| `SNAPSHOT_VERSION` | 15 | the layout of `graph/snapshot.json` ([6.3](06_graph_and_storage.md#63-the-workspace-on-disk)) |

How the engine treats a stored workspace ([6.5](06_graph_and_storage.md#65-versions-degraded-start-and-reset)):
- **Another version.** Journals written under another `CANONICAL_VERSION` or `REPRESENTATION_VERSION` give a degraded start ([6.5](06_graph_and_storage.md#65-versions-degraded-start-and-reset)).
- **Another fingerprint.** Under the same versions, a fingerprint other than the workspace's — another block weight, threshold or model revision — fails a batch at EMBEDDING and refuses a question with `representation_mismatch` (HTTP 409).
- **No migration.** In both cases `POST /api/reset` starts the workspace over and the data is ingested again (proof-of-concept scope).
- **The snapshot is derived data.** A snapshot of another `SNAPSHOT_VERSION` is rebuilt from the journals when the engine starts.
- **Renderings** — documents, headlines, labels, the prompt, the UI — are derived from the records and can change without a version bump.
- **The payload has no version.** `EvidencePayload` is checked field by field instead: `from_dict` is strict, so a graph service and a narrator that disagree fail with a 502 rather than a silent default.
