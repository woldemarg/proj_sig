# Lens: cleanup

Report: `09-cleanup.md`. Finding ids: `CLN-01`, `CLN-02`, … Apply `../SKILL.md` §3–§7. Do not invent a report format.

Run this lens after the additive lenses and `system`. Severity for a confirmed dead or duplicated path is `LOW` or `IMPROVEMENT`. Do not use a higher severity here.

## Ownership

**Mine**

- Dead code, a duplicated implementation, a needless conversion, an obsolete path, a needless abstraction, an unneeded dependency, a redundant check.
- Code whose only cost is maintenance, with behaviour unchanged.

**Hand off** — one `Cross-domain dependency` line, status `NEEDS_CLARIFICATION`, then stop.

- A wrong formula → `math`
- A wrong place → `geo`
- A wrong in-memory walk → `graph`
- A wrong or leaked record → `data`
- A wrong calendar → `temporal`
- A wrong screen → `ux`
- A prompt that contradicts another prompt → `prompts`
- A wrong call order or a wrong response → `system`

A wrong behaviour is not dead code. Do not re-file it here.

## Contract sources

Read `../CONTEXT_MAP.md`, the `cleanup` rows, before this checklist. Those rows are requirements. If a file or chapter named there is absent, say so and apply only the invariants below.

Optional. If a `ponytail-review` skill is already loaded, its criteria may support a candidate. Do not search for that skill when it is not already available, and do not claim it ran. This checklist is enough.

## Verification checklist

Apply every project invariant in the `cleanup` rows. Then apply the invariants below. Both are mandatory. Stay inside the change and the dependency a deletion would break.

1. The code is unused through the public API, dynamic registration, configuration, serialisation, plugins and tests, not only through a direct caller. If that is not established, do not recommend deletion. Record the open question.
2. A duplicated implementation has two concrete sites and one behaviour. Name both.
3. A simplification keeps the contracts and the behaviour. No rewrite whose only effect is fewer lines.
4. Classify each candidate as one of: confirmed dead code, redundant implementation, safe simplification, potential improvement (more evidence needed).
5. Before recommending a deletion, answer: is an indirect use missed, does the change help in practice, do public and internal behaviour stay, and how is that checked?

## Exclusions

- A defect of behaviour. Hand it off.
- A cosmetic preference.
- Code whose role is not established.
- A deletion you cannot show is safe.

## Required evidence

When you fill **Evidence** and **Reproduction scenario** in the `SKILL.md` §6 template, include:

- the site, and the other site when it is a duplicate;
- the search that shows it is unused or repeated (callers, serialisation, tests);
- the behaviour that must stay the same;
- the check that confirms the deletion is safe.

Synthesis files these findings only in its cleanup section. They are not functional findings.
