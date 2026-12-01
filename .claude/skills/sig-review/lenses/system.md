# Lens: system

Report: `08-system.md`. Finding ids: `SYS-01`, `SYS-02`, … Apply `../SKILL.md` §3–§7. Do not invent a report format.

Run this lens after the additive lenses, at deep depth. Do not read their reports. Do not re-derive a quantity they own.

## Ownership

**Mine**

- The scenario from the first call to the last result a caller can see, across services.
- The HTTP request the client sends and the HTTP response the server returns, including status, order, cancellation and a newer result racing an older one.

**Hand off** — one `Cross-domain dependency` line, status `NEEDS_CLARIFICATION`, then stop.

- A formula → `math`
- A place → `geo`
- A legal in-memory move → `graph`
- A stored field, isolation, or an unchecked external input → `data`
- A calendar or a half-open bound → `temporal`
- The DOM and the page state → `ux`
- The wording of a prompt → `prompts`
- Dead code → `cleanup`

If the value at the end differs because the estimator, the geometry, the walk, the record or the calendar is wrong, name that lens and review only the flow around it. If it differs because the scenario dropped, reordered or raced it, the finding stays here. If the response is right and the screen is wrong, the finding is `ux`.

## Contract sources

Read `../CONTEXT_MAP.md`, the `system` rows, before this checklist. Those rows are requirements. If a file or chapter named there is absent, say so and apply only the invariants below.

## Verification checklist

Apply every project invariant in the `system` rows. Then apply the invariants below. Both are mandatory.

1. Follow one path the change adds or alters, from the first call to the last result. Check the call order the contract states, and that the arguments the next service needs are the ones the previous produced.
2. A failure, a timeout, a cancel or a refusal stops where the contract says and leaves a state the next read can explain.
3. A second call that should not change the result does not. A newer result is not overwritten by an older in-flight one. Two services do not both own the same step.
4. Take one value the scenario claims to carry. The result at the end is that same value, not a default, a previous request's, or a partial run's.
5. Judge the request and the response, not the DOM. Do not open the page state except to name the handler that sent the request.

## Exclusions

- A slow path with no stated bound and no change in the result.
- A layer of calls the contract requires.
- A quantity that is wrong inside one function. Write the cross-domain line and stop.
- What the screen paints after a correct response.

## Required evidence

When you fill **Evidence** and **Reproduction scenario** in the `SKILL.md` §6 template, include:

- the scenario, first call to last result, and the services in order;
- the step where the flow breaks;
- the request, the status, and the body the caller receives instead;
- the later read that shows the broken state.
