# Lens: prompts

Report: `07-prompts.md`. Finding ids: `PRMT-01`, `PRMT-02`, … Apply `../SKILL.md` §3–§7. Do not invent a report format.

## Ownership

**Mine**

- System prompts, task instructions, attached context dictionaries, and synthesis or rewriting templates: block shape, one wording, no domain baked into the template, no second copy of a fact another of those texts or the consumer's contract already states.

**Hand off** — one `Cross-domain dependency` line, status `NEEDS_CLARIFICATION`, then stop.

- Whether a number in the evidence is the right statistic → `math`
- Whether a place named in the evidence is the right place → `geo`
- Whether the walk that built the evidence was legal → `graph`
- Whether a field survived into the evidence or the dictionary file → `data`
- Whether a period in the evidence is the dataset's calendar → `temporal`
- Whether the text was delivered, or which channel a reader actually sees → `system`
- Words painted on the screen → `ux`
- An unused prompt constant → `cleanup`

## Contract sources

Read `../CONTEXT_MAP.md`, the `prompts` rows, before this checklist. Those rows are requirements. If a file or chapter named there is absent, say so and apply only the invariants below.

## Verification checklist

Apply every project invariant in the `prompts` rows. Then apply the invariants below. Both are mandatory. Read each text the change touches at the reviewed revision, including a block the diff did not edit when the change adds a sentence beside it.

1. **One scheme.** Each text is a short list of named blocks. A block has one job: the role, the task, the inputs, a constraint, or the shape of the answer. A new sentence joins the block that already owns that job. A paragraph that mixes a role, a procedure and an output format is a break.
2. **The job, not a recipe.** A block says what kind of work this is and what must stay true. It does not paste a library call, a join, a group-by, a code snippet or a column-by-column method when another text, or the consumer's contract, already states it. A product constraint that no other text states stays. Say which text must carry it.
3. **One wording for every model.** No branch on a model name. One constraint per sentence. A term is defined once, where it is first used. No rule that works only if the reader notices a buried exception, resolves a contradiction, or counts tokens. A block is followable on its own.
4. **No domain in the template.** The template names roles, not a dataset, a city, a trade, a column value or a file from a demo or an upload. A value that arrives inside the evidence or the user's question is not a defect.
5. **One fact, one wording.** The same constraint is not said twice and not said in two ways. The shared terms named in the `prompts` rows of `CONTEXT_MAP.md` have one meaning in every text. Two meanings are one finding. Quote both sides.
6. **Nothing the consumer already does.** A task instruction and an attached dictionary do not restate a fact the contract says the consumer already shows. They do state a fact only the caller knows. When the contract names no separate consumer revision, an ability the contract chapter does not name is `Not established`.

## Exclusions

- A shorter sentence with the same single fact.
- A domain word inside evidence or the user's question.
- A product rule stated once, in the text that must apply it.
- A wrong number, cell, path, field, calendar, screen string, or a file that was never uploaded.
- A test fixture that is not in the template.

## Required evidence

When you fill **Evidence** and **Reproduction scenario** in the `SKILL.md` §6 template, include:

- which text it is (a system prompt, a task instruction, an attached context dictionary, or a synthesis or rewriting template) and the block;
- the checklist item (1–6) it breaks;
- both quotes, when the defect is a duplicate or a contradiction, and who already owns the fact;
- the smallest edit: delete the sentence, or move it into the owning block.
