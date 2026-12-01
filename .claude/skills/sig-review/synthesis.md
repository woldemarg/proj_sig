# Final synthesis

Report: `FINAL_REVIEW.md`. Finding ids: `REV-01`, `REV-02`, … Apply `SKILL.md`. The verification and the report structure below replace its §5 and §7. They do not replace §6: every functional finding in this report uses that template, with a `REV` id.

You merge the lenses. They are additive: each owns one surface (`SKILL.md`, the ownership table), `system` owns the scenario, and none of them has deduplicated the set. Do that here.

You may read any file in the repository to trace a root cause, or a cross-domain chain, that an intermediate report already states (a finding, or a `Cross-domain dependency` / `NEEDS_CLARIFICATION` line). Checking lines, symbols, and whether a later commit already fixed the claim, is that tracing. You may not add a finding that does not follow from one of those hypotheses. A gap check (§1) is not a license to hunt.

The intermediate reports, in pipeline order:

- `01-math.md`
- `02-geo.md`
- `03-graph.md`
- `04-data.md`
- `05-temporal.md`
- `06-ux.md`
- `07-prompts.md`
- `08-system.md`
- `09-cleanup.md`

Find the files actually present. A missing report is not a passed check: name it, and the reason if the lens was skipped as not applicable. Older filenames are not substitutes.

Do not rewrite the reports mechanically. Turn them into one technical document from which an engineer understands every material problem and can plan the fixes.

## 1. Verify the findings

For each finding:

1. Find the code at the reviewed revision.
2. Check that file, symbol and lines are current.
3. Confirm the description matches the code.
4. Check whether a commit after the reviewed revision (the branch tip now) has already fixed it. That check is verification of this claim, not a new review.
5. Match the evidence against the claim and the proposed fix.
6. Check whether it repeats another finding.
7. Keep the uncertainty where the problem could not be confirmed.

Do not trust an intermediate report: it is a source of hypotheses to check. After verification a `LIKELY` finding stays in Detailed findings marked as such; a `NEEDS_CLARIFICATION` one that you cannot close moves to Unresolved questions with a reason; a refuted one is dropped and listed in Traceability.

### Gap check

After the list above, read every `Cross-domain dependency` and every finding whose status is `NEEDS_CLARIFICATION`. For each, open the report of the lens it names.

- If that lens took the chain up, keep one finding and follow §2.
- If that lens did not, trace that one chain yourself, under the reading rule above. Either file it as a `REV` finding and name the hypothesis it came from, or write why it does not hold.
- Do not open a chain that no report mentioned.

## 2. Deduplicate and reconcile

A finding filed on the wrong surface is moved to the lens that owns it, not copied. The same defect written up in two reports is one finding.

**Root, by where the data is decided.** The upstream cause wins. A symptom further down the flow is impact, not a second root.

1. `data` — the schema, the record, isolation, validation at the boundary.
2. `math`, `temporal`, `geo`, `graph` — the domain value. Inside this tier, the lens that owns the surface of the cause wins (a wrong formula is `math` even when a walk then uses it; a wrong cell is `geo` even when a statistic then uses it).
3. `system` — call order, the HTTP request, the HTTP response, a race.
4. `prompts`, `ux` — instruction text, then the DOM. A prompt that states a wrong fact already wrong in the record is a downstream consequence, not the root. A screen that faithfully shows a wrong state is a downstream consequence (`data` or the domain lens owns the root).

Keep the write-up of the root lens. Cite the downstream reports as consequences. `cleanup` is not in this order: dead code is never the root of a functional defect. If a functional lens and `cleanup` both filed it, the functional finding is the root and the cleanup note is dropped from Detailed findings.

Merge findings only when they truly are the same defect, and then:

- keep all material evidence;
- list every affected component;
- explain how the symptoms relate;
- give one recommended fix;
- list the tests that cover every material aspect;
- assign one new id `REV-01`, `REV-02`, … in the order you will fix them.

Do not merge different defects just because they are in one file. Do not keep the lens id as the final id. The mapping lives in Traceability.

If two findings contradict each other, re-check code, requirements and contracts. If the evidence cannot resolve it, record the contradiction.

Do not lower severity because one problem shows up in several lenses.

## 3. One remediation plan

For each confirmed functional finding give the best technical fix. It must:

- remove the root cause;
- be minimally sufficient;
- keep the required contracts;
- account for dependencies between components;
- not produce duplicate or conflicting changes;
- include a way to verify the result.

Determine the dependencies between fixes. If a mathematical error is the root cause of a graph-search problem, do not plan a fix of the symptom only, leaving the wrong computation. If a cleanup depends on a business-logic fix, state the order.

Do not implement the fixes.

## 4. Structure of `FINAL_REVIEW.md`

### 1. Executive summary

- the target reviewed;
- the components in scope;
- the key risks found;
- the overall state of technical correctness that can be justified.

No conclusion of full correctness if not every lens could be checked.

### 2. Scope and coverage

- the related issues and PRs established;
- the components actually checked;
- the lenses run, and the depth;
- missing, skipped or incomplete checks;
- the key limits of the evidence.

### 3. Findings summary

| ID | Severity | Lens | Component | Short description | Confidence |
|---|---|---|---|---|---|

Functional findings only, after verification and deduplication. `ID` is the `REV` id. `Lens` is the root lens from §2. It is a column of this table, not a new field in `SKILL.md` §6. Cleanup-only items are not rows here.

### 4. Detailed findings

Each functional finding in the §6 format of `SKILL.md`, with a `REV` id, the required regression tests under `Validation`, and the related findings under `Cross-domain dependency`.

A confirmed duplicate or dead path from `09-cleanup.md` does not appear here. It goes to §7. It appears here only when the same code is a functional defect, and then §7 points at the `REV` id instead of repeating the write-up.

Detailed enough to hand the finding to another coding agent for fixing without repeating the review.

### 5. Cross-domain issues

Problems that run through several lenses. Explain the causal chain and name the root by the §2 order. Refer to `REV` ids. Do not repeat the full descriptions.

### 6. Recommended remediation order

An ordered fix plan that accounts for:

- severity;
- dependencies between problems;
- fixing the root cause first;
- regression risk;
- ease and safety of verification.

For each stage: which `REV` ids to fix and how to verify. A technically justified order, not a mechanical sort by severity. Mention a `CLN` id only when a functional fix must land before that deletion.

### 7. Cleanup opportunities

From `09-cleanup.md` only. Do not look for a separate cleanup tool.

- confirmed redundant code;
- safe simplifications;
- duplication to remove;
- sufficiently justified optimisations;
- questions to check before removing anything.

Each item keeps its `CLN` id, with severity `LOW` or `IMPROVEMENT`. Keep confirmed dead code and optional improvements apart. A functional defect is not restated; point at its `REV` id.

### 8. Tests and verification

The checks actually run and their results; separately, the unavailable or failed checks. Do not claim tests passed without confirmation. Each finding has clear next steps to verify its fix.

### 9. Unresolved questions and limitations

Only open questions that materially affect correctness, scope or the choice of fix. For each:

- what is unknown;
- why it matters;
- what information is needed;
- which decisions cannot be made without it.

Include a `NEEDS_CLARIFICATION` the gap check could not close.

### 10. Traceability

| REV or CLN | Source ids | Report | Root lens | Files |
|---|---|---|---|---|

One row per final id. `Source ids` lists every lens id that was merged or refuted into it (`MATH-01`, `SYS-02`). A refuted hypothesis is a row with no `REV` id and the reason. Also link issues and original PRs where the ids are available.

## 5. Final check

Before saving, confirm that:

- every confirmed finding has evidence;
- the code locations are current;
- duplicates are removed;
- contradictions are not hidden;
- recommendations are concrete and actionable;
- root causes follow the §2 order and are separated from consequences;
- cleanup is only in §7, except a pointer at a `REV` id;
- every `REV` id appears in the mapping, and no lens id is used as a final id;
- test results match the facts;
- unchecked lenses are marked;
- the document stands on its own as a technical artifact.

Write only `FINAL_REVIEW.md`. Do not change code, tests, configuration or product docs. No PR.

**The result is one consistent, evidence-based, actionable report: what is wrong, where exactly, why it is a problem, how to fix it correctly and how to confirm the fix.**
