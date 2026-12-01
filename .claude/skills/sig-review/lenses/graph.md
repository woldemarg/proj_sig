# Lens: graph navigation

Report: `03-graph.md`. Finding ids: `GRAPH-01`, `GRAPH-02`, … Apply `../SKILL.md` §3–§7. Do not invent a report format.

## Ownership

**Mine**

- Node and edge grammar, which moves are legal, reachability, and the path one in-memory traversal returns.
- Inside that one algorithm, the path, the link type and the previous node the next move of the same walk needs.

**Hand off** — one `Cross-domain dependency` line, status `NEEDS_CLARIFICATION`, then stop.

- How a weight, a cosine or a lattice relation is computed → `math`
- Time relations → `temporal`
- A path, a link type or a previous node handed to another function, another service, a structure, or a store, including later in the same file → `data`
- The request that started the walk, or a result lost between services → `system`
- Unused code → `cleanup`

## Contract sources

Read `../CONTEXT_MAP.md`, the `graph` rows, before this checklist. Those rows are requirements. If a file or chapter named there is absent, say so and apply only the invariants below.

## Verification checklist

Apply every project invariant in the `graph` rows. Then apply the invariants below. Both are mandatory.

1. Nodes, edge directions, link types and constraints match the grammar. A real link is not replaced by similarity unless the grammar says so.
2. The walk uses the start nodes, the legal moves, the visit rule, the depth limit, the cycle rule and the termination the grammar names. The cost it reads is the one named for that move. The formula of the cost is `math`.
3. A declared heuristic is judged against its declared guarantee. Do not demand a full traversal where selective search is the design.
4. Every edge of a result path exists, directions and move constraints hold, and path length is not used as weight or similarity. The same inputs give the same path when the grammar says the result is stable.
5. Path context stays inside the one in-memory traversal that needs it. The moment that context is passed to another function, service, structure or database, the check stops and the hand-off is `data`.

## Exclusions

- A wrong weight with a legal move.
- A path that was correct in memory and wrong after it was stored or sent.
- Replacing the algorithm because another implementation exists.
- A grammar the chapters do not state. That is an uncertainty, not a confirmed defect.

## Required evidence

When you fill **Evidence** and **Reproduction scenario** in the `SKILL.md` §6 template, include:

- the start nodes and the edges that matter;
- the path the grammar requires and the path the walk returns;
- the move, filter, or stop that causes the difference;
- whether the context was still inside the one in-memory walk.
