# Lens: interface

Report: `06-ux.md`. Finding ids: `UX-01`, `UX-02`, … Apply `../SKILL.md` §3–§7. Do not invent a report format.

## Ownership

**Mine**

- The DOM and the page state: the screen shows the state the page holds, and a control calls the handler that state names.
- Focus, on-screen order, the look, and the words a person reads, against the contract.

**Hand off** — one `Cross-domain dependency` line, status `NEEDS_CLARIFICATION`, then stop.

- The HTTP request the client sends, and the response the server returns → `system`
- A number, a place, a path or a period that is wrong in the state → the lens that owns that value
- A field the response dropped before the page stored it → `data`
- Unused code → `cleanup`

If the page state matches the DOM and the state itself is wrong, this lens stops. If the response was right and the DOM does not match the state, the finding stays here.

## Contract sources

Read `../CONTEXT_MAP.md`, the `ux` rows, before this checklist. Those rows are requirements. If a file or chapter named there is absent, say so and apply only the invariants below.

## Verification checklist

Apply every project invariant in the `ux` rows. Then apply the invariants below. Both are mandatory.

1. The DOM shows the page state. A click, a key, or a submit calls the handler that state names for that control. It does not call a neighbour's handler.
2. Do not open the request or the response. A handler that builds the wrong request, or a response that never updates the state, is `system`.
3. A person's screen shows one job. A second control, badge or number that repeats one already there is a break. Developer chrome stays behind the mode the contract names.
4. The on-screen path keeps the order the contract gives. A filter, a period or a zone drawn in one view is the one the other open views hold in state. A click lands on the thing it names. An answer for a turn already left paints nothing.
5. Empty, running, failed, degraded and hidden each have one next step, in the words the contract uses.
6. New UI uses the tokens the contract names. One meaning has one label and one marker. At the widths the contract names, panels stack and none covers another. A control a person can click can be reached and fired from the keyboard as the contract says.

## Exclusions

- A different taste, a missing animation, or a denser layout the contract already specifies.
- A developer field visible with developer mode on.
- A preference with no sentence in the contract.
- Anything that requires reading the network payload. Name `system` and stop.

## Required evidence

When you fill **Evidence** and **Reproduction scenario** in the `SKILL.md` §6 template, include:

- the screen and the page-state field;
- what the DOM shows and what the state holds (or which handler the control calls);
- the contract sentence it breaks (`§8.2`, `§8.3` or `§8.5` when those sections exist);
- the width and the state to look at (empty, error, narrow, developer mode off).
