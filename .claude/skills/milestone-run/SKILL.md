---
name: milestone-run
description: >
  Carry an approved plan through a GitHub milestone in this repository: milestone, epic and task issues, an
  integration branch, one tested and self-reviewed PR per task, issue and epic status kept current, every PR left
  open for the owner. Use whenever the user hands over an approved plan and asks to execute it, to "implement the
  plan through issues and PRs", to run tasks in order with one PR each, to mark issues as active or closed on the
  board, or to resume such a run after a break or a merge — even when they do not say "milestone". Also on
  /milestone-run. Code inside each task follows ub-mode; reviews use sig-review when that skill is present.
argument-hint: "<approved plan file> [<topic>]"
---

# Milestone run

The approved plan is the source of truth. Each task becomes one issue, one branch and one PR into an integration
branch. The owner merges; you never do.

**Run:** `State Discovery → Setup → Task Planning → Sequential Task Loop → Handover`

**One task:** `Branch → Implement → Test → Review → Final Gate → Commit → Push → PR`

A cold start and a resume use the same path. State discovery decides which steps are already done.

---

## 0. Ground rules

- Never merge, close or retarget a PR. Never push to `master` or `develop`.
- Never switch branches or edit files in the user's checkout. It may hold uncommitted work. Work in your own worktrees outside it.
- One issue, one branch, one PR per task. Do not combine tasks.
- Push and open a PR only after the repository's testing gate has actually passed. Record the real `rc`. Do not invent results.
- Private data never enters git. The profile names what "private" means here.
- Signatures, commit trailers and PR footers: only those the repository's conventions require. Do not add a vendor trailer or a generated-with footer unless `AGENTS.md` (or the profile) asks for it.

Language, CI, line budget, test commands and local skills: §3 (profile).

Keep an action log, `LOG.md`, in a work folder **outside** the repository. It has two parts:

1. **State** (rewrite in place): one row per plan task — stable id, status, issue, PR, branch, `base_sha`, `head_sha` / `headRefOid`, last check (`rc`, skips), blockers.
2. **History** (append only): `| # | Action | Reason |`. Mistakes get rows too.

Write the State row as soon as a GitHub number, SHA or gate result exists. Do not wait until the end of the task.

---

## 1. Inputs

1. Read the plan in full: task order, dependencies, acceptance, measurement rules, and each task's type (code, measurement, mixed).
2. Read the repository's conventions: `AGENTS.md` (Rule 0 and the gate), the last two milestones' epics and issues as format models, and a recent PR body.
3. Read `.github/workflows/ci.yml` (or the workflow the profile names) and note which events actually trigger it.
4. A deviation from the plan is allowed when the code proves the plan wrong. It goes in the PR under «Відхилення від задачі», with the reason. Do not silently re-scope.

---

## 2. State discovery (every start)

Before creating anything, decide: **new run** or **resume**.

Inspect, in this order:

1. The work folder's `LOG.md` State table, if it exists.
2. GitHub: milestone by title; epic and task issues by stable id in the body (`Task-id: L1`) and by title; open and merged PRs into `develop-<topic>`; the integration branch on `origin`.
3. Local worktrees (`git worktree list`) and task branches (`feat/m<k>-<issue>-<slug>`).
4. For each open PR: `headRefOid`, base, mergeable, review state. For each merged PR: `headRefOid` as it was at merge (the squash onto-point).

Then:

- Map each plan task to an existing issue / PR / branch, or mark it missing.
- Status: `pending` → `in_progress` → `in_review` → `merged`. `blocked` is orthogonal: the task cannot proceed until the owner decides.
- Last completed task = last `merged`, or last `in_review` whose PR is still the right head.
- First unfinished = first task in plan order that is not `merged` and not `blocked`.
- **Do not recreate** a milestone, epic, issue, branch or PR that already exists. Adopt its number and continue.
- If a task PR is merged and its issue is still open: close the issue with a comment naming the merged PR (the agent may close **issues** after merge; it may not close PRs).
- If the owner requested changes on an open PR: set the issue back to `in progress`, status `in_progress`, and resume that task.
- Restore worktrees you will still chain from. Do not delete a worktree whose branch is the base of an unfinished task.

A resource is "already exists" when the milestone title matches, or an issue body contains `Task-id: <stable-id>`, or a PR head is the expected task branch.

---

## 3. Profile: SIG

Repository-specific rules. The workflow above stays; this section fills in the names.

**Language**

- Issues, PR titles and PR bodies: Ukrainian.
- Code, comments, documentation, commit messages: English.
- Chat replies and the handover: the language of the user's request, unless they asked otherwise.

**Private data and lexicon**

- Private data, its file names and its reports stay out of git. Public texts carry aggregates only and name private sets generically ("the private two-layer demo").
- The lexicon is data-agnostic: no topic words in code, tests, docs, issues or PR text.

**Issues and labels**

- Task body, first line: `Епік #<epic> (M<k>).` then a line `Task-id: <stable-id>` (the plan's id: `L1`, `T1`, `E0`).
- Sections: «Контекст і проблема», «Очікуваний результат», «Scope», «Не входить», «Залежності», «Критерії приймання» (checkboxes), «Тести», «Документи».
- Labels: a size (`size:S|M`) plus the area labels the repository already uses, plus status labels `in progress` and `in review` (create a missing label once).
- Epic sections: «Контекст», «Що вирішено», «Задачі» as a table `| Крок | Задача | Зміст | Залежить від | Стан |`, the branch chain with the CI note, and «Definition of Done». Identify table rows by the issue number in the Задача cell. Do not break column count or alignment.

**CI**

- Workflow file: `.github/workflows/ci.yml`.
- Triggers today: `push` and `pull_request` to `master` and `develop` only, plus `workflow_dispatch`. PRs into `develop-<topic>` do **not** run CI by themselves.
- Dispatch for every pushed task head: `gh workflow run ci.yml --ref <branch>`. Link the run in the PR.
- Before opening a PR, the target integration branch must exist on `origin`.

**Architecture and tests**

- Line budget: `tests/test_architecture.py` (`LINE_BUDGET`). Read that constant; do not copy a number into this skill. Count lines of each touched file before you edit it. Move tests to a new file rather than overflow an old one. Make room in a file at its budget before adding to it.
- Gate: `python scripts/check.py` (`AGENTS.md` Rule 0). Mid-change: `python scripts/check.py lint types`. Docs-only may skip the full gate as Rule 0 says.
- One pytest process at a time on this machine, including targeted and mutation runs. Use `pytest -n 0` (xdist `-n auto` has false-passed here).
- `--basetemp` under the system Temp folder, one folder per run; the log file ends with `rc=<code>`. Wait for that line.
- Known Windows flakes: `PermissionError [WinError 5]` on rename and basetemp locks. Re-run the failing test alone and record both runs.
- The `security` stage needs gitleaks and trivy. Without them it does not run locally; say so in the PR, since CI runs it.

**Environment pre-flight** (once, before the first task that runs tests)

- Confirm the interpreter the repo requires (`.python-version` / `pyproject.toml`), that `.venv` imports, and that a short smoke (`python scripts/check.py lint` or one cheap test the profile would run) works.
- Do not run the full suite as a baseline on every resume.

**Code inside a task:** ub-mode, if that skill is present.

**Reviews:** `.claude/skills/sig-review/SKILL.md` when present; `ponytail-review` when present; the thermo-nuclear checklist only when the user pasted it.

**GitHub Project board:** placing items needs the `project` token scope (`gh auth refresh -s project`). That is the user's call: ask, do not refresh it yourself.

---

## 4. Setup (idempotent)

Skip any step whose resource already exists (§2).

### 4.1 Integration branch

- Name: `develop-<topic>`, created from `origin/develop` and pushed. Every task PR targets it. The owner merges it into `develop` by hand.
- Never use another PR's branch as a GitHub PR **base**. When that base merges, the PR on top is stranded. Task branches may still *chain* locally (§7).
- If `origin/develop-<topic>` is missing, push it before the first PR.

### 4.2 `create_issues.py`

Write (or reuse) `create_issues.py` with titles, labels and bodies as data. Default is a **dry run**: print every body with placeholder tokens, then grep that output for private and topic words. `--create` talks to GitHub.

**Tokens.** Do not use `str.format` on issue bodies. Bodies contain `{` in JSON and code. Use stable tokens (`<<EPIC>>`, `<<L1>>`, `<<E0>>`) and `.replace`. A leftover `{id}` after replace is a bug in the template, not a reason to call `format`.

**Stable ids.** Each task has the plan's id. The issue body includes `Task-id: L1`. Matching on resume uses that line, not the title alone.

**`--create` order, after the dry-run grep is clean:**

1. Milestone: create only if no milestone has this title (`gh api repos/<owner>/<repo>/milestones`). Save `number` to `LOG.md` at once.
2. Epic: create with a stub if no issue has `Task-id: EPIC` (or the epic title + milestone). Save the number.
3. Each task: create with a stub if no issue has that `Task-id`. Save each number before the next call.
4. Rewrite each body with the real numbers (`<<EPIC>>` → `#412`). Issues cross-reference each other, so the numbers have to exist first.
5. If `--create` is interrupted, the next run only creates what `LOG.md` and GitHub both lack.

Never guess issue numbers in advance.

### 4.3 Issue lifecycle (this repository)

Opening a PR means **implementation is up for review**, not that GitHub should show the work as finished.

| Event | Issue | Label | Epic «Стан» | Agent status |
|---|---|---|---|---|
| Start work | stay open | `in progress`, assignee = owner | `в роботі` | `in_progress` |
| PR opened | **stay open** | `in review`, remove `in progress` | `PR #<m>` | `in_review` |
| Owner requests changes | stay open | `in progress` | `в роботі` | `in_progress` |
| Task PR actually merged | close with `PR #<m> merged` | remove status labels | `злито · PR #<m>` | `merged` |

`Closes #<n>` in a PR into a non-default branch closes nothing. Do **not** close the issue when the PR opens. Close it when state discovery (or the loop, after `gh pr view`) sees the PR merged.

A PR body still names the issue (`Task #<n>` / `Refs #<n>`) so the link exists. Do not put `Closes #<n>` on a PR whose base is not the default branch: it would not close, and it would mix "ready for review" with "done".

Never close the milestone or the epic. The owner does that after the integration branch merges.

Rewrite the epic table with `epic_status.py <n>="PR #<m>" …`. It finds the row by the issue number, rewrites only the Стан cell, and writes the body back.

---

## 5. Task planning

Keep the plan's order and dependency graph.

**Statuses:** `pending` → `in_progress` → `in_review` → `merged`. Also `blocked`.

- Start a task only when every dependency is `merged`, or is `in_review` **and** this task is explicitly chained on that task's branch (same files or declared "build on").
- If a task fails acceptance or the validation gate: set it `blocked`, stop its dependents, record the owner's decision in `LOG.md`. Do not skip a blocked task in silence.
- Independent tasks may continue when they do not share files, architecture, or the failed task's results.
- Classify each task from the plan: **code**, **measurement**, or **mixed**. Mixed runs both protocols for the parts that apply. A measurement-only task does not invent TDD or mutations for unchanged product code. Any product-code edit, even in a measurement task, takes the code protocol.

**Checkpoint** (between tasks, and before a long pause):

- PR number, `headRefOid`, `base_sha` of the branch this task was created from.
- Decisions, gate `rc`, dependency statuses.
- Keep the worktrees you will chain from.

---

## 6. Sequential task loop

For each unfinished, unblocked task in plan order:

### 6.1 Branch and worktree

- Task branch: `feat/m<k>-<issue>-<slug>`.
- Create it from the integration branch, unless the task writes files an earlier, unmerged task also writes — then create it from that task's branch (a chain).
- Record `base_sha` = the exact SHA of that parent at creation time, in `LOG.md`.
- One worktree per active branch, **outside** the user's checkout.
- If model-backed tests need large untracked folders, move those folders between worktrees rather than copying them.
- Each PR names the unmerged commits it still carries.
- Do not wait for merges. Build the next chained task on the previous task's branch.
- After `git fetch`, if an upstream PR in the chain merged, rebase **before** you implement (§7).

### 6.2 Implement (by type)

Read the issue's acceptance criteria, the plan section and every code path the change touches. Mark the issue `in progress` (§4.3).

**Environment:** the §3 pre-flight must already have passed.

#### Code / feature — three phases

**Implementation — red / green** (ub-mode)

1. Write the failing tests first. Run them on the unchanged code and log the failure and its reason. Prefer a red that shows the missing behaviour (an assertion, a 404) over an `ImportError` of a name you are about to add. If code came first, stash it, show the tests failing on the old code, and log that honestly.
2. Write the smallest change that passes. Run the targeted test files (`-n 0`).
3. Line budget: follow `LINE_BUDGET` in `tests/test_architecture.py` (§3).

**Verification — mutations / docs / regression**

4. **Hand mutations** (no mutator tool here), in `mutate_<task>.py`:
   - The script holds `(name, file, old, new)` tuples and asserts each `old` occurs exactly once.
   - For each tuple it applies the mutant, runs the targeted tests with `-n 0`, restores the file in `finally`, and prints `KILLED` or `SURVIVED`.
   - A survivor gets a test, or its code is deleted as dead.
   - After `ruff format`, re-check every mutation (and edit) anchor: `text.count(old) == 1`. A survivor-free run on rewritten anchors proves nothing.
5. **Docs.** Update the `docs/current_docs/` chapters the issue names. They describe the code as it now is, with no history and no compatibility notes. A new test file gets a row in the verification chapter's test map. A new constant goes in the configuration chapter.
   - A changed default or constant hides in more places than the issue lists: API field descriptions, walkthroughs, test-map rows, closing sentences of a reasoning paragraph. Grep code, scripts, tests and every chapter for the old value and for words that state it.
   - An acceptance line such as "every shipped X keeps its Y" needs a test that pins it. A check done in memory while planning is not one.

**Final gate — lint / types / full suite / then commit**

6. `python scripts/check.py lint types`.
7. Full suite, detached so a session end cannot cut it: `pytest -n 0`, `--basetemp` as in §3, log ending `rc=<code>`. Stop a running suite only when the code under it is about to change, and log why.
8. Commit only after lint, types and tests pass. Chain with `&&`, never `;`. A command after a heredoc is **not** chained by `&&` on the next line: it still runs if the heredoc failed. Keep follow-ups in the same script, or in a later call after you have read the output.
9. The commit message says why, what changed and the proof. No vendor trailer unless the profile requires it.

#### Measurement / benchmark

Do **not** require red/green TDD or mutations on unchanged product code.

1. Write the rules into the private report (`review-reports/<name>/REPORT.md`, git-ignored) with a date, **before the first run**. Downstream tasks take their decisions from the rules' verdicts.
2. Keep the harness in the same private folder. Run one process per measured run. Record the seed, wall time and peak memory. Seeds come from the variable the code already reads.
3. Validate the harness before trusting a number.
   - A planted set that mines nothing means a broken harness, not a result.
   - Read every failed run's error before reading the table. A run refused by today's code (a gate, a missing flag) measured nothing; fix the harness and re-run only the missing lines.
   - A harness crash is not an experimental outcome.
4. The repository gets the script change (if any) and its test. The PR gets aggregates and verdicts only. Private reports stay out of git.

If the measurement task also changes product code, that part follows the code protocol.

#### Mixed

Run the measurement protocol for the measuring part and the code protocol for every product-code edit.

### 6.3 Self-review

**A PR names only the review steps whose inputs existed and which were actually executed.**

Independent, read-only review is the default, to cut confirmation bias. Start one read-only subagent. It must not run pytest while a suite runs. Give it the diff range, the issue number, the plan section, the specific risks you want checked, the code and the acceptance criteria — **not** your conclusions.

Ask it to run, **when the input exists**:

1. The repository review skill (`.claude/skills/sig-review/SKILL.md`) on the lenses that own the touched surfaces, fast depth.
2. `ponytail-review` on the diff, if that skill is loaded.
3. The user's checklist, if they pasted one (thermo-nuclear or otherwise). Without a copy, the PR says it was not applied.

If a skill is missing, skip it and say so. If no subagent can start, do the available fallback yourself and say it was not independent.

Do not invent results for a tool that did not run. Do not run the same review yourself in parallel with the subagent.

**Triage.** Apply every finding that holds. Each finding you decline or defer gets one line with its severity and the reason, in «Що варто знати».

**After fixes:** re-run every check the edits touch: mutations on changed lines, `check.py lint types`, and the full suite. The gate line in the PR comes from this last run.

### 6.4 Push, CI, PR

- Push only after the last gate is green. `&&`, never `;`.
- Dispatch CI (§3). Confirm the integration branch is on `origin`.
- Grep the branch diff and the PR body for private names and topic words.
- Keep the body in `pr_<n>.md`, Ukrainian, sections:
  - «Що змінено»: what the code does now, with file and symbol names; the docs chapters touched; any prompt or API change stated plainly.
  - «Відхилення від задачі»: only when there is a deviation.
  - «Перевірки»: tests-first evidence (code tasks); tests by file; mutations killed (n of n) or "not applicable: measurement"; the review: what was applied and what was not; **Гейт**: copied from the finished log (`rc`, named skips, the security stage, the CI run link).
  - «Що варто знати»: declined and deferred findings; trade-offs; the chain note ("PR несе коміти #a, #b, доки ті не злиті").
  - `Refs #<n>` (not `Closes #<n>` while the base is the integration branch).
- Fill the gate line from a real, finished log. Never open a PR with a placeholder or on a red head.
- `gh pr create --base develop-<topic> --head <branch> --title "<Ukrainian>" --body-file pr_<n>.md --milestone "<title>"`.
- Then §4.3 "PR opened": issue stays open, label `in review`.

Editing an open PR's body later (a merged chain, a new head's gate) changes those lines only. Its evidence sections stay: they are the record of how the head was checked.

---

## 7. Branches, chaining and rebase after a squash

Keep the integration branch plus one branch per task. Chain when a task depends on unmerged files from an earlier task.

The owner merges mid-run, often by **squash**. At every task boundary `git fetch` and list PRs: `gh pr list --base develop-<topic> --state all`.

**Onto-point.** Do not guess the squash commit by message. When you created the child branch you stored `base_sha`. When the parent PR merged, take that PR's `headRefOid` (the last commit the PR pointed at) as the old tip of the merged work. Rebase:

```text
git rebase --onto origin/develop-<topic> <parent-headRefOid-or-stored-base_sha> <branch>
```

That drops the already-merged commits. A plain `git rebase origin/develop-<topic>` replays them and conflicts.

Before rebase:

- Ancestry: the onto-point is an ancestor of the task branch.
- The worktree is clean.
- Stop any suite or reviewer using that worktree. A rebase changes the code under them. Log why you stopped the suite. Re-run tests on the new head. Wait for a reviewer that pinned a hash.

`--update-refs` updates other branch names in the same repo; it **skips** a branch checked out in another worktree. Rebase that one in its own worktree.

After rebase: affected tests, then force-push with lease. Dispatch CI again. Update `LOG.md` `head_sha`.

A desktop Git client can switch a scratch worktree's branch and stash your work. Commit early.

---

## 8. Editing files

Prefer the native structured edit tools (patch / search-replace).

Python `edit(path, [(old, new), …])` is the fallback: when the native tool is unsafe, when the file is CRLF, or when the shell would mangle the text. The helper reads bytes, preserves the original line ending, asserts `text.count(old) == 1`, replaces, and writes back. Multi-line code with backslashes goes in raw strings (`r'''…'''`). Never pass escaped code through a shell heredoc.

After `ruff format`, re-check every edit and mutation anchor.

---

## 9. Handover

- **State:** every PR open and unmerged unless the owner already merged it; each **merged** task issue closed with its PR link; each **in-review** issue still open; the epic's «Стан» current; the milestone and the epic open.
- **Clean up:**
  - Move large untracked folders out of your worktrees, then `git worktree remove` each one you no longer need for chaining. No leftover worktree may hold a branch the user will check out.
  - Delete the Temp basetemps and scratch folders.
  - The user's checkout is untouched.
- **Memory:** PR numbers, open decisions and blockers the next session needs.
- **Final reply** (language of the request):
  - the milestone;
  - a table with issue, PR, status and gate for each task;
  - actual test and CI results (no unverified greens);
  - blockers and decisions waiting on the owner;
  - a link to `LOG.md`.

---

## 10. Invariants (before push, rebase, handover)

- User checkout untouched; work only in your worktrees.
- No merge / close / retarget of a PR; no push to `master` or `develop`.
- One PR per task, into the integration branch, which exists on `origin`.
- Gate actually ran; `rc` recorded; push with `&&`.
- Independent review named only what ran.
- No private bytes, names or reports in git.
- Onto-rebase uses stored `base_sha` or the merged PR's `headRefOid`, not a guessed squash message.
- `LOG.md` State matches GitHub: issues, PRs, SHAs, blockers.
- Handover table is facts, not hopes.
