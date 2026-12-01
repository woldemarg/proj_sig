# Lens: prompt contracts

Report: `09-prompts.md`. Apply the rules of `../SKILL.md`.

Review the instruction texts the models read, and the uploaded dictionary that rides with the ADS task. Three texts, one contract:

| Text | Where it is written | Who reads it |
|---|---|---|
| SIG chat | `evidence_narrator_service/narration.py` (`SYSTEM_PROMPT`) and `graph_query_engine/evidence.py` (`Evidence.to_prompt`) | the narrator model, over one question's evidence |
| ADS task | `ads_bridge_service/task.py`: `build_query_parts` (the query), `build_zones_md` and `build_metadata_md` (the dictionary files) | the ADS planner and, for the query only, synthesis and the goal evaluator |
| ADS answer | `ads_bridge_service/prompts/joint_response.jinja`, with `build_domain_md` as its domain block | the synthesis model that rewrites the ADS report for the person |

`docs/current_docs/07_question_answering.md` §7.4–§7.5 is the contract for the chat evidence. `docs/current_docs/08_interface.md` §8.8 is the contract for what the ADS task and the dictionary send, and for what the engine's own profile already shows. A missing fact those chapters require is this lens. A wrong quantity, place, walk, stored field, calendar, or screen label is not.

This lens owns the words of the instructions: their blocks, their terms, and whether they agree. It does not own whether the number is the right statistic (`math`), the cell is the right place (`geo`), the walk was legal (`graph`), a field survived a file (`data`), a period is the dataset's calendar (`temporal`), the person can read the rendered screen (`ux`), or the text was actually delivered (`system`). Dead prompt text is `cleanup`. When the defect is one of those, one line in `Cross-domain dependency` and stop.

## What must be true

1. **One scheme.** Each text is a short list of named blocks. A block has one job: the role, the task, the inputs, a constraint, or the shape of the answer. A new sentence joins the block that already owns that job, or adds a block of the same shape. A paragraph that mixes a role, a procedure, and an output format is a break.
2. **The job, not a recipe.** A block says what kind of work this is and what must stay true (only the given inputs, no invented numbers, observational not causal, cite the source). It does not paste a procedure: a library call, a join, a group-by, a code snippet, a column-by-column method. A product constraint that no other text states stays, and the finding says so. A procedure is a finding when another of the three texts, or the engine as §8.8 describes it, already states it.
3. **One wording for every model.** The same instructions serve a frontier model and a mid-size one. No branch on a model name. One constraint per sentence. A term is defined once, where it is first used. No rule that only works if the reader notices a buried exception, resolves a contradiction, or counts tokens. A block must be followable without the rest of the prompt.
4. **No domain in the template.** The template names roles (`the main table`, `a context layer`, `the asked area`), not a dataset, a city, a trade, a column value, or a file from the demo or from a real upload. A value that arrives inside the evidence or the user's question is not a defect. A value baked into the template is.
5. **One fact, one wording, across the three texts and the dictionary.** The same constraint is not said twice, and not said in two ways. The chat, the ADS task, and the ADS answer use one meaning for the shared terms: the asked area, a region of the map, a cell, a context layer, a period, trust as against the statistics. Two meanings for one term is a contradiction.
6. **Nothing the engine already does.** The dictionary and the query do not restate a fact §8.8 says the engine profile or its own blocks already show (frame names, row counts, column lists, that a marked column holds cells, that those columns join). They do state a fact only the caller knows (what a file is, which rows are in the asked area, a product rule no engine block states). When the review names an ADS revision, read that revision's planner blocks and treat a SIG sentence that restates one as a duplicate. When it does not, do not guess an engine ability the chapter does not name: write `Not established`.

## What to check

Read the three texts at the reviewed revision, including a block the diff did not touch when the change adds a sentence beside it. A new sentence is judged against the whole text, not against the diff alone.

### 1. The blocks

List the blocks of each text that the change touches. For each new or edited sentence, name the block it belongs in. A sentence with no block, or a block that does two jobs, is a finding. The fix is to move the sentence or to split the block, not to add a wrapper.

### 2. Recipes

Quote the sentence. Say which other text, or which §8.8 engine fact, already covers it. A join method, a calendar-bucketing method, or a cell-column lecture is a recipe when that owner exists. A membership rule or a period bound that nobody else states is not a recipe: leave it, and say which text must carry it (the query, if synthesis does not read the dictionary).

### 3. Model-independent wording

A rule that names a model, a hidden exception, or two constraints in one sentence is a finding. The fix is one sentence in the block that owns it. Do not propose a second prompt per model.

### 4. Domain words in the template

Search the templates for a dataset name, a place name, a trade, or a column value that is not a stand-in. Evidence lines and the user's question are out of scope. A test fixture that is not in the template is out of scope.

### 5. Agreement

Pair the chat rules with the ADS task and with the answer prompt on the shared terms (area, region, cell, layer, period, trust). Quote both sides. A clash is one finding. The fix keeps the wording of the text whose reader must apply the rule, and deletes or retargets the other. Do not invent a third wording.

Also pair the query with `zones.md` and `metadata.md`. Each fact once. A fact in both is a finding. A method that lives only in the dictionary, while the query is what synthesis reads, is a finding under rule 2: name the channel in `Cross-domain dependency` for `system`, and keep the wording defect here.

### 6. What is not a finding

A different taste in sentence length. A domain word inside evidence. A product rule stated once, in the text that must apply it. A wrong number, cell, path, field, or calendar — write the cross-domain line. A screen string in `sig_web_console/` (`ux`). An unused constant (`cleanup`). Whether the upload happened (`system`).

## Expected result

For each finding:

- the text (chat, ADS task, dictionary, or ADS answer) and the block;
- the requirement (1–6) it breaks;
- the two quotes, when the defect is a duplicate or a contradiction;
- who already owns the fact, or `Not established` with the reason;
- the smallest edit: delete the sentence, or move it to the owning block;
- how to see the fix: a count of the sentence across the three texts and the dictionary is 1, and the template has no domain token.

An engine ability that §8.8 does not name, and that the review did not pin to an ADS revision, is an uncertainty, not a confirmed defect.
