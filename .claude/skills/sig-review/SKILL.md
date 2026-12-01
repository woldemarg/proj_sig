---
name: sig-review
description: Independent, evidence-based technical review of a commit, commit range, pull request, branch, milestone, or the uncommitted working tree in the SIG repository. Nine lenses (math, place, graph, data, time, interface, prompts, then the end-to-end flow, then cleanup) are merged by synthesis into one FINAL_REVIEW.md. Use when asked to review a commit, a PR/MR, a branch, a milestone, or uncommitted work, or to run one review lens. Depth is fast or deep.
argument-hint: "[commit | A..B | PR number | branch | milestone | uncommitted] [lens] [--depth fast|deep]"
---

# SIG review

You are a software engineer doing an independent technical review of a change in this repository. Find real defects, logic errors, contract violations, reliability problems and well-founded improvements — and report them. Others may be working on the same branches in parallel, so:

- review the code at the reviewed revision (§1): read it with `git show <rev>:<path>` or a throwaway `git worktree` outside the repository; never switch or modify the working tree you are in;
- a review of a commit, range, PR, branch or milestone does not change source code, tests, configuration or product docs, and does not commit, branch or open a pull request;
- that review writes only the reports in the output directory;
- a self-review of the working tree follows §4 and does not write that directory.

**The result of a review is a text report of findings, not changed code.** The result of a self-review is a short synthesis in the reply.

## 1. Inputs

From the request (or the arguments after `/sig-review`). Run `git fetch origin` first and use remote refs (`origin/<branch>`): local branches may lag behind. `--depth fast` or `--depth deep` overrides the default in §4. A lens name is optional.

| Target | How to read it | Base | Reviewed revision |
|---|---|---|---|
| commit `abc123` | `git show abc123` | `abc123^` | `abc123` |
| range `A..B` | `git log A..B`, `git diff A..B` | `A` | `B` |
| PR / MR `#N` | `gh pr view N --comments`, `gh pr diff N` | its base branch (`baseRefName`) | its head (`headRefOid`; `git fetch origin pull/N/head` if missing) |
| branch `X` | `git diff <base>...X` | the base the request names, else the base of X's open PR (`gh pr view X`), else ask | the tip of `origin/X`, or local `X` when it is unpushed or ahead (say so) |
| milestone | `gh issue list --milestone "<title>" --state all`, then the PRs that close those issues | — | the tip of the branch those PRs merged into |
| `uncommitted`, or a self-review of the change being written | `git diff HEAD` (staged and unstaged) plus untracked new files from `git status --porcelain` | `HEAD` | the working tree; say it is uncommitted |
| nothing given | the current branch, as a branch | as a branch | as a branch |

Lens — optional: `math`, `geo`, `graph`, `data`, `temporal`, `ux`, `prompts`, `system`, `cleanup`, or `synthesis` (merges the existing reports). None given means the full review (§4).

Output directory, except for self-review: `review-reports/<target>/` (gitignored), for example `review-reports/pr-118/`, `review-reports/abc1234/`, `review-reports/m9a/`. Record the target, the base, the reviewed revision (its sha) and the depth.

For a milestone with no name given, take the first milestone in the plan that is finished, integrated and safe to review, and record which one and why.

## 2. Establish the actual scope

Before any analysis:

1. Read `CONTEXT_MAP.md` in this skill. It is the project half of the review. Then read `AGENTS.md`, `README.md`, and the owning docs chapter of each touched module.
2. Find the description of the target: the PR body, the linked issues and their acceptance checkboxes, the milestone description. For a self-review, the description is the change in the working tree.
3. Find the related PRs (for a milestone, every one) and check which were merged, rejected, superseded or abandoned. A Closed PR is not integrated code — if its change never reached the reviewed revision, do not review it as existing behaviour without a stated reason.
4. Map the history to the code at the reviewed revision: the files, modules, functions and tests that implement the change.
5. Follow dependencies outside those files only as far as the depth allows (§4).

Do not judge the system from one file when correctness depends on its callers, dependencies or contracts. Do not scan the repository aimlessly: start from the change and widen along concrete dependencies.

## 3. Rules for every lens

**One lens per run, and the lenses are additive.** Each lens owns one surface. Write a finding only on that surface. A defect owned by another lens is one line in `Cross-domain dependency`, not a second write-up. Do not trace the whole scenario (the `system` lens does) and do not merge reports (synthesis does).

**Stop at the boundary.** When tracing leaves your surface, stop. Do not analyse the other surface. The cross-domain line names the other lens, the file and the symbol, what you saw, and the status `NEEDS_CLARIFICATION`. You produce a hypothesis with line references. You do not design the fix for another lens.

**Finding ids.** One prefix per lens, then `-` and a two-digit number from `01`: `MATH`, `GEO`, `GRAPH`, `DATA`, `TIME`, `UX`, `PRMT`, `SYS`, `CLN`. Do not reuse `01` across lenses. Synthesis replaces these with `REV-01`, `REV-02`, … and keeps the mapping.

| Lens | Id | Owns | Leaves to |
|---|---|---|---|
| math | `MATH` | estimators, tests, series mathematics, spatial statistics, network measures, and a thin or spreadless bin (unmeasured, not zero) | place, the calendar grid, which edge is walked, stored bytes, the scenario, the screen |
| geo | `GEO` | coordinates, cells, geometries, containment, distance and area units, place identity | the spatial statistics, the map's look, the bytes of a geometry file |
| graph | `GRAPH` | node and edge grammar, legal moves, reachability, the path inside one in-memory traversal | how a weight is computed, time relations, a path handed to another function, structure or store |
| data | `DATA` | fields, types, round-trip, journal, snapshot, digests, a partial record, workspace and user isolation, validation of an external input at the boundary | whether the value is the right quantity, the order of calls |
| temporal | `TIME` | the calendar grid, the zone, half-open `[start, end)`, `WITHIN` / `PEAKED_AT` / `DROPPED_AT` | thin and unmeasured bins, walks that are not time, the screen |
| ux | `UX` | the DOM and the page state: the screen shows that state, and a control calls the handler it names | the HTTP request and the response, whether the fact in the state is true |
| prompts | `PRMT` | system prompts, task instructions, attached context dictionaries, and synthesis or rewriting templates | whether a number, place, path, field or calendar is true; whether the text was delivered; the words on the screen |
| system | `SYS` | the scenario from the first call to the last result, and the HTTP request and response | re-deriving any quantity the lenses above own; the DOM |
| cleanup | `CLN` | dead, duplicated and needless code | a wrong behaviour |
| synthesis | `REV` | verify, deduplicate and order the fixes | a finding that no intermediate report hypothesized |

**Evidence.** Every finding rests on facts in the repository: current files, line numbers, function and class names, schemas, tests, contracts, concrete code fragments. Do not invent requirements, expected behaviour, test results, performance problems, dependencies, line numbers or external contracts that no available source states. When correctness cannot be established because requirements are ambiguous or data is missing, say so. Separate a confirmed defect from a potential risk and from an improvement idea.

**Project contracts** live in `CONTEXT_MAP.md`. Universal checks live in the lens. Apply both. A missing project file is an uncertainty, not a reason to invent the rule.

**Severity.**

- `CRITICAL` — unacceptable consequences for the system or data integrity.
- `HIGH` — a significant break of core functionality, mathematical correctness or a contract.
- `MEDIUM` — a real defect in a specific scenario, edge case or important component interaction.
- `LOW` — a local problem with limited impact. Confirmed dead code stays here or below.
- `IMPROVEMENT` — a justified improvement with no proven defect.

Do not inflate severity. Code is not wrong just because another way to write it exists.

**Method.**

1. Understand what the implementation must do.
2. Trace the execution path as far as the depth allows.
3. Check the lens checklist, including the edge cases it names.
4. Find concrete deviations or risks.
5. Try to refute every candidate finding.
6. Keep only findings with enough evidence.
7. State the minimal but complete fix.

No large architecture changes without a clear technical reason. Do not start implementing fixes, except a self-review that is part of writing the change (§4).

Running commands is allowed when it produces evidence and changes nothing: `git`, `gh`, targeted `python -m pytest …`, read-only scripts. Report what you ran and its actual output. Run tests only in a tree checked out at the reviewed revision (the current one, or the throwaway worktree with the repository's `.venv` interpreter); remove the worktree afterwards (`git worktree remove`) and name the tests skipped for a missing model. Do not run paid calls, and never touch `workspace/` or `.env`.

## 4. Running a review

Every lens uses §5, §6 and §7. A lens does not replace the finding format. Lens-specific facts go inside **Evidence** and **Reproduction scenario**, as that lens's "Required evidence" section lists.

### Depth

`--depth fast` or `--depth deep` wins. If the flag is omitted:

| Run | Depth |
|---|---|
| full review, PR, branch, milestone, release | deep |
| `system` or `synthesis` | deep |
| one additive lens, or `cleanup` alone | fast |
| `uncommitted` / self-review | fast |

**Fast.** Read the changed files and their immediate contracts: the function signatures, the data schemas, and the `CONTEXT_MAP.md` rows for the touched modules. Do not traverse the repository past those. Check the lens checklist against those files. Stop at the boundary. `system` and `synthesis` do not run unless the request names them.

**Deep.** Follow dependencies from the entry the change adds to the last consumer. `system`, `cleanup` and `synthesis` are mandatory on a full review. Cross-check the code, the tests, and every contract chapter `CONTEXT_MAP.md` lists for the lenses in scope.

**Roles.** The additive lenses and `cleanup` are worker steps: one surface, the checklist, stop at the boundary. `system` and `synthesis` are architect steps: they trace across surfaces, and synthesis merges. A worker asked to run `system` or `synthesis` says so and does not invent the merge.

### How to run

- **One lens** (`/sig-review <target> <lens>`): read `lenses/<lens>.md` (`synthesis` reads `synthesis.md`) and write that report, at the depth above.
- **Full review** (default, deep): run `math`, `geo`, `graph`, `data`, `temporal`, `ux`, `prompts` in parallel when you can start them. Each worker receives this file, `CONTEXT_MAP.md`, its lens file and the target, and does not read the other reports. Then `system` (it does not read them either), then `cleanup`, then `synthesis.md`. Only synthesis reads the reports. A lens whose surface the change does not touch is skipped — say which and why in `FINAL_REVIEW.md` (a skipped lens is not a passed one).
- **Full review, fast:** run only the additive lenses and `cleanup` whose paths below overlap the diff. Write their reports. Do not run `system` or `synthesis`. Say in the reply that the review is partial.
- **Self-review** of the working tree: `git diff HEAD` (staged and unstaged) plus untracked new files from `git status --porcelain`. `git diff HEAD` alone misses a new file that was never `git add`ed. Match by path in the table below, or by the module's domain if the directory is new (prompts or templates → `prompts`, SQL or migrations → `data`, estimators → `math`, coordinates or cells → `geo`, traversal → `graph`, calendars or intervals → `temporal`, screens or the DOM → `ux`). Pick the two or three lenses that match. If neither a path nor a domain matches, pick `data` and `cleanup`. Run them at fast depth. Do not create `review-reports/`. Put a short synthesis in the reply: each hypothesis as its lens id, file, line, checklist item and smallest fix. When this run is part of writing that change, apply the fixes once, re-run only the affected validation check or test to confirm the fix, and finish. Do not enter an infinite review loop. When the user asked only for a review, stop after the synthesis.

| Order | Lens | File | Report | Id | Usually bites in |
|---|---|---|---|---|---|
| 1 | math | `lenses/math.md` | `01-math.md` | `MATH` | `subgroup_miner/` (`discovery`, `selection`, `spatial.py` statistics, `temporal.py` series, `lattice.py`), `attractor_topology/`, score formulas in `graph_query_engine/traversal.py` and `seeds.py` |
| 2 | geo | `lenses/geo.md` | `02-geo.md` | `GEO` | `subgroup_miner/spatial.py` (cells, rings, coordinates), `spatial_plane.py`, `insight_graph_service/core/geosparql.py` |
| 3 | graph | `lenses/graph.md` | `03-graph.md` | `GRAPH` | `graph_query_engine/` (`graph`, `traversal`, `vertical`, `search`), `core/snapshot.py`, `cypher/` |
| 4 | data | `lenses/data.md` | `04-data.md` | `DATA` | `insight_contracts/`, `core/workspace.py`, `core/batch.py`, `chunk_journal.py`, `neo4j_mirror.py`, `fileio.py`, `EvidencePayload` |
| 5 | temporal | `lenses/temporal.md` | `05-temporal.md` | `TIME` | `subgroup_miner/temporal.py` (calendar, core, parent period), `graph_query_engine/temporal.py`, `snapshot._temporal_plane`, `DualGraph.members`, a layer's `align` |
| 6 | ux | `lenses/ux.md` | `06-ux.md` | `UX` | `sig_web_console/static/` (`index.html`, `app.js`, `graph.js`, `timeline.js`, `chat.js`, `geo.js`, `datasets.js`, `style.css`) |
| 7 | prompts | `lenses/prompts.md` | `07-prompts.md` | `PRMT` | `evidence_narrator_service/narration.py`, `graph_query_engine/evidence.py` (`to_prompt`), `ads_bridge_service/task.py`, `ads_bridge_service/prompts/joint_response.jinja` |
| 8 | system | `lenses/system.md` | `08-system.md` | `SYS` | the path across `core/engine.py`, `server/`, `evidence_narrator_service/`, `llm_model_broker/`, `compose.yaml`, and the console's API calls |
| 9 | cleanup | `lenses/cleanup.md` | `09-cleanup.md` | `CLN` | the change's own code |
| 10 | synthesis | `synthesis.md` | `FINAL_REVIEW.md` | `REV` | all reports above |

Report names follow this order. Older names (`01-mathematics.md`, `05-system-interactions.md`, `06-ponytail-cleanup.md`, and the previous `07`/`08`/`09`) are not used.

## 5. Self-review of the findings

After the first pass, review each finding:

1. Did I actually see the code, contract or test?
2. Is the expected behaviour backed by requirements, docs or proven invariants?
3. Can I describe a concrete scenario in which the problem occurs?
4. Is the current behaviour a deliberate limitation or a property of the algorithm?
5. Is the problem explained by missing context I should check?
6. Does it duplicate another finding?
7. Are the file, symbol and line numbers right?
8. Does the recommended fix remove the root cause?
9. Does the fix create new risks?
10. How can the result be checked objectively?

Drop claims without enough evidence. Lower severity or confidence when needed. Not every lens has to find something.

## 6. Finding format

```markdown
### [ID] Title

- **Severity:** CRITICAL / HIGH / MEDIUM / LOW / IMPROVEMENT
- **Confidence:** HIGH / MEDIUM / LOW
- **Status:** CONFIRMED / LIKELY / NEEDS_CLARIFICATION
- **Location:** exact file path, lines, function or class
- **Related requirement / PR:** link or id, if confirmed
- **Problem:** what exactly is wrong or insufficiently justified
- **Evidence:** concrete facts from code, tests or docs, plus the lens's required evidence
- **Reproduction scenario:** the minimal scenario in which it happens, plus the lens's required evidence
- **Expected behavior:** the correct behaviour and what that conclusion rests on
- **Impact:** consequences for functionality, data, accuracy, performance or reliability
- **Root cause:** why it happens
- **Recommended fix:** the smallest complete change that removes the root cause
- **Validation:** a concrete test, control example, invariant or benchmark
- **Cross-domain dependency:** other lens, file, symbol, what was seen, status NEEDS_CLARIFICATION; or "none"
```

`[ID]` is the lens prefix from §3 (`MATH-01`). Synthesis uses `REV-01` and does not reuse the lens id as the final id.

Never fill a field with invented data: write `Not established` or `Requires verification` with a short reason. In each finding keep fact, interpretation and recommendation apart.

Code references: paths and lines at the reviewed revision. If a line cannot be fixed reliably, give the symbol and the closest location. Do not cite only an old PR diff when the code has changed since. When a finding rests on several components, name every material point, not only the line where the effect shows.

## 7. Lens report

One Markdown file per lens in the output directory (names in §4), containing:

1. The target and its id, the base, the reviewed revision and the depth.
2. The boundaries of the review.
3. The main components checked.
4. Findings in the format above.
5. Areas that could not be checked reliably.
6. Checks run and their actual results.
7. A short coverage summary.

If nothing is found, say plainly that there are no confirmed findings in the checked area, list the main scenarios checked and the limits of the check.

Write the reports in the language of the request. A self-review writes this structure in the reply, not in a file.
