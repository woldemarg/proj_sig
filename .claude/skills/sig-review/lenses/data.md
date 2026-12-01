# Lens: data

Report: `04-data.md`. Finding ids: `DATA-01`, `DATA-02`, … Apply `../SKILL.md` §3–§7. Do not invent a report format.

## Ownership

**Mine**

- Fields, types, units, round-trip, journal, snapshot, digests, a partial or mismatched record.
- A value handed from one function, service, structure or store to another, including a path context that has left the walk that built it (`graph`).
- Isolation between workspaces and between users, and validation of an external input at the boundary that first accepts it.

**Hand off** — one `Cross-domain dependency` line, status `NEEDS_CLARIFICATION`, then stop.

- Whether the value is the right quantity → `math`
- Whether it is the right place → `geo`
- Whether the in-memory walk was legal → `graph`
- Whether the calendar is the dataset's → `temporal`
- The order of calls, the HTTP request and the HTTP response → `system`
- What the DOM shows → `ux`
- Unused code → `cleanup`

## Contract sources

Read `../CONTEXT_MAP.md`, the `data` rows, before this checklist. Those rows are requirements. If a file or chapter named there is absent, say so and apply only the invariants below.

## Verification checklist

Apply every project invariant in the `data` rows. Then apply the invariants below. Both are mandatory.

1. Sender and receiver agree on names, types, units and which fields are required. A silent conversion that changes the meaning is a finding.
2. On one representative path, each transformation states what came in, what must be preserved, and what the next consumer receives. Precision, a dropped field, a wrong default and schema drift are findings.
3. A store, cache, file, database or serialisation writes the required data and reads it back as the same value. Partial writes and read errors are handled. Related records stay consistent. Schema versions match.
4. Two components do not use two versions of one record. Transactions, update order, cache, concurrent changes and idempotency matter only where this change uses them.
5. An identifier refers to the record that was written. A formally valid structure that points at a different source is a finding.
6. Workspace isolation: a read or a write names its workspace. A record of workspace A is not returned or overwritten as workspace B. The same holds between users when the contract names a user.
7. Boundary validation: an upload, a query, an id or a path is checked where it enters, before it is stored or used as a key. A path that escapes the workspace root, an id from another workspace, or a payload that skips the schema is a finding.

## Exclusions

- A value that survived intact and is the wrong quantity, place, path or period. Name that lens.
- The caller invoked the writer and the reader in the wrong order. That is `system`.
- A network timeout with the record unchanged.
- A contract that does not exist. That is an uncertainty, not a confirmed defect.

## Required evidence

When you fill **Evidence** and **Reproduction scenario** in the `SKILL.md` §6 template, include:

- the source, each transformation, and the consumer;
- the field or property that is lost, retyped, or pointed at the wrong record;
- the two values (before and after), or the two workspaces when the defect is isolation;
- the boundary where an external input should have been rejected, when that is the defect.
