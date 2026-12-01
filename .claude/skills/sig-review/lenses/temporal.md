# Lens: time

Report: `05-temporal.md`. Finding ids: `TIME-01`, `TIME-02`, … Apply `../SKILL.md` §3–§7. Do not invent a report format.

## Ownership

**Mine**

- The calendar grid, the dataset zone, half-open intervals `[start, end)`, and the relations `WITHIN`, `PEAKED_AT`, `DROPPED_AT`, and a core's ends.
- Who is in a period, by the membership rule the contract names, and alignment of a layer to the window the run declared.

**Hand off** — one `Cross-domain dependency` line, status `NEEDS_CLARIFICATION`, then stop.

- A thin bin, a bin without spread, an unmeasured bin (`None` rather than zero), the bin z, the smoother, the event gate, `time_score` → `math`
- A walk that is not a time relation → `graph`
- A dropped time field → `data`
- Call order → `system`
- The period drawn on the screen → `ux`
- Unused code → `cleanup`

## Contract sources

Read `../CONTEXT_MAP.md`, the `temporal` rows, before this checklist. Those rows are requirements. If a file or chapter named there is absent, say so and apply only the invariants below.

## Verification checklist

Apply every project invariant in the `temporal` rows. Then apply the invariants below. Both are mandatory.

1. One grid from the input through the answer. Bins are named and read on the dataset's zone. They are not re-parsed as another zone. UTC only when the contract says the zone is empty.
2. Intervals are half-open `[start, end)`, including a core's last instant and a period given as dates. A reader does not invent dates when the record already stores `[start, end]`.
3. A core overlaps a period, and an event's bin lies inside it, only on that pattern's own calendar. `PEAKED_AT` and `DROPPED_AT` are one edge per pattern, period and kind. `WITHIN` is the single chain to the period above (day → week → month → quarter).
4. Those relations are not a path. A walk that follows `PEAKED_AT` or `WITHIN` to reach another result is a finding unless the contract says that walk exists. Membership comes from the membership rule, not from the edge.
5. A question's period is taken out before tokens are matched. A token that only looks like a period stays. A layer is counted in the window the run declared, and later text names that same window.
6. Two readers of the same record use the same grid, the same zone and the same half-open bound.
7. Edge cases the change touches: a week whose Thursday falls in the next month or year, a bound across a clock change, an epoch placeholder among real dates, a core of one bin, a period that ends before it starts, a token that names no date, the same week on two zones. A case the contract excludes is not a finding. Check that the exclusion still holds.

## Exclusions

- Whether a thin, empty or spreadless bin is unmeasured, zero, or an event. That is `math`. This lens only checks that the bin's name, zone and `[start, end)` still exist.
- A field that never arrived, or a call made in the wrong order.
- An unstated calendar. That is an uncertainty, not a confirmed defect.

## Required evidence

When you fill **Evidence** and **Reproduction scenario** in the `SKILL.md` §6 template, include:

- the relation or the calendar operation;
- the grid, the zone and the interval rule, or `Not established`;
- a minimal timeline (bins, a zone, a period asked) that produces the wrong bound or the wrong relation;
- two control dates that separate the right result from the wrong one.
