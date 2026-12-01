# Lens: mathematics

Report: `01-math.md`. Finding ids: `MATH-01`, `MATH-02`, … Apply `../SKILL.md` §3–§7. Do not invent a report format.

## Ownership

**Mine**

- Estimators, tests, series mathematics, spatial statistics, network measures, and whether a formula matches the contract.
- A bin that is too thin, too short, or without spread: unmeasured, not zero, and not the series against itself.

**Hand off** — one `Cross-domain dependency` line, status `NEEDS_CLARIFICATION`, then stop.

- The cell, the ring, the axis order → `geo`
- The calendar grid, the zone, a half-open bound, `WITHIN` / `PEAKED_AT` as relations → `temporal`
- Which edge the walk takes → `graph`
- A value lost in a record, a file, or between functions → `data`
- Call order, a request, a response → `system`
- What the screen draws → `ux`
- Unused code → `cleanup`

## Contract sources

Read `../CONTEXT_MAP.md`, the `math` rows, before this checklist. Those rows are requirements. If a file or chapter named there is absent, say so and apply only the invariants below.

## Verification checklist

Apply every project invariant in the `math` rows. Then apply the invariants below. Both are mandatory.

1. The formula, the order of operations and the sign match the contract. A textbook default in place of a declared estimator is a finding.
2. Normalisation, aggregation, division and scaling are the ones specified, and they keep their units.
3. A chain does not mix different quantities (a p-value used as a weight, a path length used as a similarity, a z used as a probability) unless the contract says that mix.
4. Termination, selection and state updates match the stated algorithm. Empty input, a zero denominator, `NaN` and a tie keep the stated invariant.
5. A bin too thin, too short, or without spread is unmeasured (`None`), not zero, and not the cohort against itself. The calendar name of that bin is `temporal`.
6. A second implementation that returns a different value for the same quantity is a finding. A repeated call with the same result is `system`.

## Exclusions

- A limit the contract states (a conservative correction, a case the design does not mine).
- A place, a calendar slot, a walk, a stored field, a screen label, or a call that never ran.
- Passing tests. They do not prove the formula.
- An undescribed contract. That is an uncertainty, not a confirmed defect.

## Required evidence

When you fill **Evidence** and **Reproduction scenario** in the `SKILL.md` §6 template, include:

- the quantity's name, as the contract names it;
- the contract sentence and the implementation expression that disagree;
- a minimal input (a cohort, a series, a cell set, or a weight) and the wrong value it produces;
- one control value that separates the right result from the wrong one.
