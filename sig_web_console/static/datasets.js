/* SIG UI — the data rail: the datasets with their layers as a tree, upload, polling, deletion (docs/08_interface.md §8.2). */
"use strict";

const stem = (file) => String(file || "").replace(/\.[^.]+$/, "");
const shippedTitle = (d) => d.title.replace(/\s*\(контекстний шар\)$/, "");
// ponytail: a filtered reading's id mixes in its filter, so it is matched by its file's name: one's own file named as a shipped one reads that title
const shippedOf = (b) =>  // the shipped set an upload holds, by its bytes (uploads.upload_id: up- and the SHA-256's first twelve hex digits)
  Object.values(S.samples || {}).find((x) => `up-${String(x.sha256 || "").slice(0, 12)}` === b.upload_id || (b.where && stem(x.file) === stem(b.filename)));
const titleOf = (b) => { const d = shippedOf(b); return d ? shippedTitle(d) : stem(b.filename); };  // a shipped set's title, else the file's name
const layerTitle = (upload, name) => {  // a run's layer by its upload; its stored name once the upload is gone
  const b = upload && (S.batches || []).find((x) => x.upload_id === upload && !x.cross);
  return b ? titleOf(b) : stem(name);
};
const runLayers = (b) => (b.context || []).map((c, i) => layerTitle((b.cross || [])[i], c.name)).join(", ");
const titleOfDataset = (ds, file) => { const b = (S.batches || []).find((x) => x.dataset_id === ds); return b ? titleOf(b) : stem(file || ds); };
const layerName = (name) => {  // a context layer named in a dataset's cross_layers, by its upload's title
  const b = (S.batches || []).find((x) => !x.cross && stem(x.filename) === name && (x.status === "LAYER" || x.layer_of));
  return b ? titleOf(b) : name;
};
const geoLevel = (b) => /^\d+$/.test(b.level || "");
function levelOf(b) {  // the level a dataset reads its upload at: the levels of one upload are datasets of one file (docs/02_discovery.md §2.9)
  const res = geoLevel(b) ? b.level : ((b.profile || {}).geo || {}).resolution;
  return b.status === "LAYER" ? "шар" : res != null ? `H3 r${res}` : b.locator ? "таблиця" : "";
}
function datasetName(b) {  // its title, its filter, the layers beside it
  return titleOf(b) + (b.where ? ` · ${b.where}` : "") + (b.context ? ` + ${runLayers(b)}` : "");
}

const PRUNED_SHOWN = ["context_confounded", "context_family", "outside_cross_type"];  // the layer's verdict; the other reasons stay in the total
const prunedBy = (pruned = {}) => {
  const shown = PRUNED_SHOWN.filter((k) => pruned[k]).map((k) => `${term(k)}: ${num(pruned[k], 0)}`);
  return shown.length ? ` (${shown.join(", ")})` : "";
};

const timeNotes = (b) => (b.time_words || []).map((w) => `<div class="ds-note">⏱ ${esc(w)}</div>`).join("");  // an event layer's time, in words
const warningsOf = (b) =>  // the record's warnings but an event layer's own, which ``timeNotes`` words
  (b.warnings || []).filter((w) => !(b.time_words || []).length || !(b.context || []).some((c) => w.startsWith(`${c.name}: an event layer`)));
const refusals = (b) => (b.cross && b.dataset_id ? `<details class="ds-refused" data-rej="${esc(b.dataset_id)}"><summary>${esc(word("context_layer"))}: які когорти відсіяно</summary><div class="hint">…</div></details>` : "");

async function showRefusals(box) {
  /* a run's refused layer cohorts in words (``GET /api/datasets/{id}/rejections``): the metric, where, why */
  const rows = (await api(`/api/datasets/${encodeURIComponent(box.dataset.rej)}/rejections`)).filter((r) => ["context_confounded", "context_family"].includes(r.reason));
  box.querySelector(".hint").innerHTML = rows.length
    ? rows.map((r) => `<div>${esc(r.metric_words || r.metric || "")} — ${esc(r.where)}: <i>${esc(word(r.reason))}</i></div>`).join("")
    : "немає";
}

const staleChip = (b) =>  // a run whose layer's upload is gone (uploads.cross_state, read off the registry)
  b.stale ? chip("bad", b.stale.reason === "superseded" ? "шар замінено" : "шар видалено", "Завантаження шару цього прогону вже немає; прогін тримає копію шару й лишається відтворюваним. Новий шар — новий прогін.") : "";

const ICON = {
  eye: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>',
  eyeOff: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 3l18 18M10.6 5.1A10 10 0 0 1 12 5c6.5 0 10 7 10 7a17 17 0 0 1-3.2 4.1M6.6 6.6C3.8 8.4 2 12 2 12s3.5 7 10 7c1.9 0 3.6-.6 5-1.5M9.9 9.9a3 3 0 0 0 4.2 4.2"/></svg>',
  bin: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>',
  doc: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 3H6v18h12V7l-4-4z"/><path d="M14 3v4h4M9 12h6M9 16h6"/></svg>',
  layer: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3 2 8l10 5 10-5-10-5z"/><path d="m2 13 10 5 10-5"/></svg>',
};

const more = (b, html) =>  // a row's record for the developer, folded: the tree stays one line a dataset
  `<details class="ds-more" data-dev data-b="${esc(b.batch_id)}"><summary>подробиці</summary>${html}</details>`;

function rowBody(b, neutral) {
  /* under a row's head: progress, an error, a verdict for everyone; the record's details for the developer */
  const m = b.metrics || {}, p = b.profile || {};
  const refused = m.pruned_total ? `<div class="ds-note">відсіяно: ${num(m.pruned_total, 0)}${prunedBy(m.pruned)}</div>` : "";  // a level that admitted none
  const when = b.created_at ? new Date(b.created_at).toLocaleString("uk", { dateStyle: "medium", timeStyle: "short" }) : "";
  if (!TERMINAL.has(b.status)) {
    const i = Math.max(0, STAGES.indexOf(b.status));
    return `<div class="progress"><i style="width:${Math.round(((i + 1) / STAGES.length) * 100)}%"></i></div>` +
      `<div class="ds-step">${esc(STAGE_TEXT[b.status] || b.status)}… <span class="muted">крок ${i + 1} з ${STAGES.length}` +
      ((b.stage_times || {})[b.status] ? ` · <span class="ds-elapsed" data-since="${esc(b.stage_times[b.status])}"></span>` : "") + `</span></div>`;
  }
  if (b.status === "READY") {
    return more(b, `<div class="ds-sub">${esc(when)}</div>` + datasetTrust(S.datasets[b.dataset_id]) +
      `<div class="ds-note">${plural(m.attractors_new ?? m.attractors_total, "нова тема", "нові теми", "нових тем")} · ${plural(m.input_rows, "рядок", "рядки", "рядків")} · ` +
      `${plural(p.columns ?? (p.numerics || []).length + (p.categoricals || []).length, "колонка", "колонки", "колонок")} · перевірено сегментів: ${num(m.candidate_patterns, 0)} · ` +
      `<a href="/api/datasets/${esc(b.dataset_id)}/rejections" target="_blank" rel="noopener" title="Список відсіяних з причинами">відсіяно: ${num(m.pruned_total, 0)}</a>${prunedBy(m.pruned)} · ${num(m.processing_duration_s, 1)} с</div>` +
      timeNotes(b) + warningsOf(b).map((w) => `<div class="ds-note">⚠ ${esc(w)}</div>`).join("") + refusals(b) +
      (p.selected_dimensions && p.selected_dimensions.length ? `<div class="ds-dims">${p.selected_dimensions.map((d) => `<span class="tag">${esc((b.dimension_words || {})[d] || human(d))}</span>`).join("")}</div>` : ""));
  }
  if (neutral) return more(b, `${refused}${refusals(b)}${timeNotes(b)}<div class="ds-note mono">${esc(b.error.message)}</div>`);  // the codes' dict: the developer's
  if (b.status === "FAILED" && b.error) {
    const [title, why, tip] = ERROR_HELP[b.error.code] || ["Обробка не вдалася", b.error.message, ""];
    return `<div class="ds-error"><b>${esc(title)}</b><div class="why">${esc(why)}</div>` + (tip ? `<div class="tip">💡 ${esc(tip)}</div>` : "") +
      `<div class="why mono" data-dev style="margin-top:6px">${esc(b.error.message)}</div></div><div data-dev>${refused}</div>`;
  }
  return "";
}

function dsRow(b, label, busy, { neutral = false, layer = null, tools = "", sub = "" } = {}) {
  /* one dataset of the tree: a click shows it alone; a layer's row hides or shows its layer (PATCH /api/uploads/{id});
     ``sub``: a line under the name, shown whole (the name is cut after two lines) */
  const ready = b.status === "READY", running = !TERMINAL.has(b.status), active = ready && $("dataset-filter").value === b.dataset_id;
  const off = !!layer && (b.status === "LAYER" ? !!b.hidden : (b.hidden_by || []).includes(layer));
  const m = b.metrics || {};
  const state = running ? chip("run", "Обробка") : ready ? `<span class="ds-count">${plural(m.validated_insights ?? 0, "інсайт", "інсайти", "інсайтів")}</span>`
    : neutral ? chip("", "Без знахідок", b.cross ? "Знахідок з умовою на шар немає" : "На цьому рівні стійких знахідок немає")
    : b.status === "FAILED" ? chip("bad", "Помилка") : b.status === "LAYER" ? `<span class="ds-count">${plural(b.points, "точка", "точки", "точок")}</span>` : chip("", "Пропущено", "Уже проаналізовано — нового немає.");
  const name = ready ? `<button type="button" class="ds-name ds-pick" title="${esc(label)}" aria-pressed="${active}">${esc(label)}</button>` : `<span class="ds-name" title="${esc(label)}">${esc(label)}</span>`;
  const level = !layer && levelOf(b) ? `<span class="ds-lvl" data-dev>${esc(levelOf(b))}</span>` : "";
  const hide = layer ? `<button type="button" class="ds-hide ds-icon" data-hide="${esc(layer)}" data-on="${off ? "" : "1"}"${busy ? " disabled" : ""} ` +
    `aria-label="${off ? "Показати шар" : "Сховати шар"}" title="${busy ? "Іде обробка: зачекайте" : off ? "Показати шар" : "Сховати шар (з усіх датасетів, де він є)"}">${off ? ICON.eyeOff : ICON.eye}</button>` : "";
  const del = running ? "" : binOf([b.dataset_id || b.batch_id], b.cross ? label : datasetName(b), busy, b.cross ? "Прибрати шар із цього датасету" : "Прибрати з бази знань", b.cross ? layer : "");
  return `<div class="ds${ready ? " clickable" : ""}${active ? " active" : ""}${layer ? " layer" : ""}${off ? " off" : ""}" data-ds="${esc(ready ? b.dataset_id : "")}">` +
    `<div class="ds-head">${layer ? `<span class="ds-glyph">${ICON.layer}</span>` : ""}<span class="ds-label">${name}${level}${staleChip(b)}${off ? chip("", "приховано") : ""}${state}</span>${tools}${hide}${del}</div>` +
    (sub ? `<div class="ds-sub">${esc(sub)}</div>` : "") +
    `${rowBody(b, neutral)}</div>`;
}

const EMPTY_LEVEL = new Set(["invalid_schema", "no_numeric_targets", "no_candidates", "no_viable_insights"]);  // uploads.EMPTY_LEVEL
const emptyLevel = (b) => b.status === "FAILED" && b.error && EMPTY_LEVEL.has(b.error.code) && geoLevel(b);  // a geo level with nothing to mine
const verdict = (b) => emptyLevel(b) && !!b.cross;  // a run between stored uploads that found nothing: the pair's result, not an error
const levelRank = (b) => (geoLevel(b) ? -Number(b.level) : 99);  // finest first, the table last: the queue's order

function uploadGroups(cards) {
  /* the datasets of one upload together (its newest card's place): its levels, then its layer runs; a plain upload of
     the same bytes is no level of it (docs/02_discovery.md §2.9) */
  const groups = Map.groupBy(cards, (b) => ((geoLevel(b) || b.locator) && b.upload_id) || b.batch_id);
  return [...groups.values()].map((g) => g.sort((a, b) => levelRank(a) - levelRank(b)));
}

const binOf = (ids, name, busy, title, layer = "") =>  // a bin for one dataset, a file's levels, or a layer's run (``layer``)
  `<button type="button" class="ds-del ds-icon" data-del="${esc(ids.join(" "))}" data-name="${esc(name)}"${layer ? ` data-layer="${esc(layer)}"` : ""} aria-label="Видалити" ` +
  `title="${busy ? "Іде обробка: видалення відхиляється, доки вона не скінчиться" : title}"${busy ? " disabled" : ""}>${ICON.bin}</button>`;

function uploadDoc(levels, busy) {
  /* an upload's metadata document, one for all its readings: [the button that adds or replaces it, its chip with ×] */
  const ready = levels.filter((b) => b.status === "READY"), docs = ready.map((b) => S.datasets[b.dataset_id] || {});
  if (!ready.length || !ready[0].upload_id) return ["", ""];
  const up = esc(ready[0].upload_id), n = Math.max(0, ...docs.map((t) => t.metadata_columns || 0)), about = docs.map((t) => t.about).find(Boolean);
  const off = busy ? " disabled" : "", has = n > 0 || !!about, kind = n ? plural(n, "колонка", "колонки", "колонок") : "текст";  // free text: a description
  const button = `<button type="button" class="ds-doc ds-icon" data-doc="${up}"${off} aria-label="${has ? "Замінити документ метаданих" : "Додати документ метаданих"}" ` +
    `title="${busy ? "Іде обробка: зачекайте" : has ? "Замінити документ метаданих" : "Додати документ метаданих (.md, .txt): опис датасету й колонок для відповідей"}">${ICON.doc}</button>`;
  const line = has ? `<div class="ds-src ds-docs">${chip("", `документ · ${kind}`, about || "Документ метаданих: довідка про колонки для відповідей")}` +
    `<button type="button" class="ds-doc-x" data-doc-clear="${up}"${off} aria-label="Прибрати документ метаданих" title="${busy ? "Іде обробка: зачекайте" : "Прибрати документ метаданих"}">×</button></div>` : "";
  return [button, line];
}

async function setDoc(upload, text) {
  /* the upload's metadata document added or replaced, or removed (null), on every reading of it at once */
  if (text !== null && !text.trim()) { setUploadMsg("Файл порожній: документ метаданих не змінено.", true); return; }
  try {
    const r = await api(`/api/datasets/${encodeURIComponent(upload)}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ metadata: text ?? "" }) });
    const unmatched = !r.metadata_columns && (r.warnings || []).some((w) => w.startsWith("metadata:"));  // its columns, none the dataset's
    setUploadMsg(text === null ? "Документ метаданих прибрано." : r.metadata_columns ? `Документ метаданих додано: описано ${plural(r.metadata_columns, "колонку", "колонки", "колонок")} датасету.`
      : unmatched ? "Документ метаданих додано, але жодна його колонка не збіглася з колонками датасету." : "Документ метаданих додано: опис датасету.", unmatched);
  } catch (e) { setUploadMsg(`Документ метаданих не прийнято: ${e.message}`, true); }
  await refreshBatches();
}

function uploadTime(levels) {
  /* an upload's time column, one line for all its readings (docs/02_discovery.md §2.10): named, or picked by its values
     (``time_selection``) with the other columns that fit, or none found; text in the line, never a tooltip alone */
  const b = levels.find((x) => x.time || x.time_selection); if (!b) return "";
  const sel = b.time_selection, others = sel ? sel.fits.filter((c) => c !== sel.chosen) : [];
  const text = b.time ? `час: ${b.time} · ${sel ? "авто" : "обрано"}` : "час: колонки з датами не знайдено · авто";
  return `<div class="ds-src ds-time small">${esc(text + (others.length ? ` · також: ${others.join(", ")}` : ""))}</div>` +
    (others.length ? `<div class="ds-note">Щоб узяти іншу колонку, завантажте файл знову з її назвою; це завантаження лишиться, доки його не прибрати.</div>` : "");
}

function uploadGroup(cards, busy) {
  /* an upload as a tree: its levels under its name (one level is the upload's row), each level's layer runs under it,
     *+ Додати шар* under the level that can take one: its finest mined map */
  const levels = cards.filter((b) => !b.cross), runs = cards.filter((b) => b.cross);
  const ready = levels.filter((b) => b.status === "READY").length, neutral = (b) => ready > 0 && emptyLevel(b);
  const lead = levels[0] || runs[0], host = levels.find((b) => b.linkable);  // finest first
  const layerTime = (r) => (r.context || []).find((c) => c.time)?.time;  // an event layer's date column
  const ran = (r) => [`рівень ${r.level}`, r.disk_words, layerTime(r) && `час шару: ${layerTime(r)}`].filter(Boolean).join(" · ");  // its level, disk and the layer's date
  const layer = (r) => dsRow(r, runLayers(r), busy, { neutral: verdict(r), layer: r.cross[0], sub: ran(r) });
  const owner = (r) => levels.find((b) => b.level === r.level && b.status === "READY") || levels.find((b) => b.level === r.level);  // two readings of one level: the first READY one shows its runs
  const under = (b) => {
    const kids = runs.filter((r) => owner(r) === b).map(layer).join("") +
      (b === host ? `<button type="button" class="ds-link" data-link="${esc(host.batch_id)}">+ Додати шар</button>` : "");  // uploads.cross_state
    return kids ? `<div class="ds-kids">${kids}</div>` : "";
  };
  const astray = runs.filter((r) => !owner(r));  // a run whose level is gone
  const name = titleOf(lead) + (lead.where ? ` · ${lead.where}` : "");
  const split = new Set(levels.map((b) => b.time || "")).size > 1;  // a reading with another date column: each level names its own
  const [doc, docLine] = uploadDoc(levels, busy), timeLine = split ? "" : uploadTime(levels);
  const whole = levels.length > 1 ? binOf([...levels, ...astray].map((b) => b.dataset_id || b.batch_id), name, busy, "Прибрати з бази знань увесь файл: усі його рівні й шари") : "";
  const body = levels.length === 1 ? dsRow(levels[0], datasetName(levels[0]), busy, { tools: doc }) + timeLine + docLine + under(levels[0])
    : `<div class="ds-group-head"><span class="ds-name">${esc(name)}</span>${doc}${whole}</div>` + timeLine + docLine +
      (levels.length ? `<div class="ds-kids">${levels.map((b) => dsRow(b, (geoLevel(b) ? `мапа · рівень ${b.level}` : "таблиця") + (split ? ` · час: ${b.time || "без дати"}` : ""), busy, { neutral: neutral(b) }) + under(b)).join("")}</div>` : "");
  return `<div class="ds-group" data-upload="${esc(lead.upload_id)}">${body}${astray.length ? `<div class="ds-kids">${astray.map(layer).join("")}</div>` : ""}</div>`;
}

function renderTree(cards, busy) {
  /* the uploads with their layer runs; a layer no run reads stands apart, a layer that runs read lives under them */
  const loose = cards.filter((b) => b.status === "LAYER" && !b.layer_of);
  const groups = uploadGroups(cards.filter((b) => b.status !== "LAYER")).map((g) => uploadGroup(g, busy)).join("");
  return groups + (loose.length ? `<div class="ds-group ds-loose"><div class="ds-group-head"><span class="ds-name">Шари без датасету</span></div>` +
    loose.map((b) => dsRow(b, titleOf(b), busy, { layer: b.hidden ? b.upload_id : null }) + uploadTime([b])).join("") + `</div>` : "");
}

function datasetTrust(t) {
  /* a dataset's trust chips, from its Dataset node */
  if (!t) return "";
  if (t.integrity === "mismatch") return `<div class="ds-src">${chip("bad", "метадані не пройшли перевірку", `Запис датасету більше не збігається з відбитком своїх метаданих: його ${DECLARED} ігноруються`)}</div>`;
  const chips = (t.source || t.reliability !== "F" ? chip("", `${t.source || "джерело"} · ${t.reliability}`, `${word("reliability")} (шкала Адміралтейства): ${word(`reliability_${t.reliability}`)}`) : "") +
    (t.integrity === "unverified" ? chip("warn", "метадані не перевірено", "Записано до появи відбитків метаданих: джерело й оцінку не перевірено") : "") +
    (t.glossary_columns ? chip("", `глосарій · ${plural(t.glossary_columns, "колонка", "колонки", "колонок")}`, "Заявлені назви колонок і категорій: так їх читають інсайти й відповіді") : "") +
    (t.metadata_columns ? chip("", `документ · ${plural(t.metadata_columns, "колонка", "колонки", "колонок")}`, t.about || "Документ метаданих: довідка про колонки для відповідей") : "");
  return chips ? `<div class="ds-src">${chips}</div>` : "";
}

async function deleteDataset(del, name, layer = "") {
  /* datasets (``del``: their ids, space-separated — one row's, or a file's levels) out of the knowledge base with their
     layer runs, then each layer-only upload no run left reads; a layer's row (``layer``) removes that one run */
  const key = (x) => x.dataset_id || x.batch_id, ids = del.split(" ");
  const runsOf = (t) => {  // a run names no reading: another one of its level keeps them
    const twin = S.batches.some((x) => !x.cross && x.status === "READY" && x.upload_id === t.upload_id && x.level === t.level && !ids.includes(key(x)));
    return layer || t.cross || twin ? [] : S.batches.filter((x) => x.cross && x.upload_id === t.upload_id && x.level === t.level && x.status !== "SKIPPED").map(key);
  };
  const runs = [...new Set(ids.flatMap((id) => runsOf(S.batches.find((x) => key(x) === id) || {})))].filter((r) => !ids.includes(r));
  const gone = new Set([...ids, ...runs]);
  const read = (u) => S.batches.some((x) => (x.cross || []).includes(u) && !gone.has(key(x)) && x.status !== "SKIPPED");
  const layers = [...new Set(S.batches.filter((x) => gone.has(key(x))).flatMap((x) => x.cross || []))]
    .map((u) => S.batches.find((x) => x.upload_id === u && x.status === "LAYER")).filter((x) => x && !read(x.upload_id));
  const files = layers.length ? ` Файли шарів, які більше ніхто не використовує (${layers.map((x) => titleOf(x)).join(", ")}), — теж.` : "";
  const ask = layer ? `Прибрати шар «${name}»?\n\nЙого знахідки зникнуть.${files}`
    : `Видалити «${name}» з бази знань${ids.length > 1 ? " разом з усіма рівнями" : ""}?\n\nЙого інсайти та їхня належність до тем зникнуть; теми, що лишаться без інсайтів і без зв'язків, — теж.` +
      (runs.length ? ` Разом з ним — ${plural(runs.length, "його шар", "його шари", "його шарів")}.` : "") + files;
  if (!confirm(ask)) return;
  let done = 0;  // one request each, in order: a failure stops there, and the rail shows what is left to delete again
  try {
    for (const d of [...runs, ...ids, ...layers.map((x) => x.batch_id)]) { await api(`/api/datasets/${encodeURIComponent(d)}`, { method: "DELETE" }); done++; }
    setUploadMsg("");
  } catch (err) { setUploadMsg(`${done ? "Видалено не все: " : ""}${err.message}${done ? " — решту видно в списку, видаліть ще раз." : ""}`, true); }
  if (gone.has($("dataset-filter").value)) $("dataset-filter").value = "";
  S.lastReady = null;  // force the views to reload
  refreshBatches();
}

const elapsed = (iso) => { const s = Math.max(0, Math.round((Date.now() - Date.parse(iso)) / 1000)); return s < 60 ? `${s} с` : `${Math.floor(s / 60)} хв ${s % 60} с`; };
const tick = (root) => root.querySelectorAll("[data-since]").forEach((el) => { el.textContent = elapsed(el.dataset.since); });

function swapChanged(el, to) {  // a group swaps its changed rows one by one
  if (el.isEqualNode(to)) return;
  if ((el.matches(".ds-group") && el.dataset.upload === to.dataset.upload || el.matches(".ds-kids")) && el.children.length === to.children.length) {
    const fresh = [...to.children];
    [...el.children].forEach((c, i) => swapChanged(c, fresh[i]));
  } else el.replaceWith(to);
}

function renderRail(html) {
  /* a row whose markup is unchanged keeps its nodes: a click on it survives the poll */
  const box = $("batches"), next = document.createElement("div");
  next.innerHTML = html;
  tick(box); tick(next);  // the same clock on both sides: a running row's time is no change
  box.querySelectorAll(".ds-more[open]").forEach((d) => next.querySelector(`.ds-more[data-b="${CSS.escape(d.dataset.b)}"]`)?.setAttribute("open", ""));  // an opened record stays open
  const fresh = [...next.children], picked = box.contains(document.activeElement) && document.activeElement.closest(".ds")?.dataset.ds;
  if (box.children.length !== fresh.length) box.replaceChildren(...fresh);
  else [...box.children].forEach((el, i) => swapChanged(el, fresh[i]));
  if (picked && !box.contains(document.activeElement)) box.querySelector(`.ds[data-ds="${CSS.escape(picked)}"] .ds-pick`)?.focus();  // a replaced row keeps the focus
}

async function refreshBatches() {
  let batches = [];
  try { batches = await api("/api/batches"); } catch (e) { clearTimeout(S.poll); S.poll = setTimeout(refreshBatches, 3000); return; }
  S.batches = batches;  // the stored layers the link dialog offers
  S.hidden = new Set(batches.filter((b) => b.hidden_by).map((b) => b.dataset_id));  // a hidden layer's runs: left out of every view
  if (S.linkRun && batches.find((b) => b.batch_id === S.linkRun)?.status === "SKIPPED") { S.linkRun = null; setUploadMsg("Такий прогін уже є — нового немає."); }  // a repeat, known once read
  // one card per dataset (newest first): its READY batch if it has one, otherwise its latest attempt
  const byDataset = new Map();
  for (const b of batches) {
    const key = b.dataset_id || b.batch_id, kept = byDataset.get(key);
    if (!kept || (b.status === "READY" && kept.status !== "READY")) byDataset.set(key, b);
  }
  const cards = [...byDataset.values()];
  const ready = [...new Map(batches.filter((b) => b.status === "READY").map((b) => [b.dataset_id, b])).values()];
  const sel = $("dataset-filter"), cur = sel.value, options = `<option value="">Усі датасети</option>` +
    ready.map((b) => `<option value="${esc(b.dataset_id)}" data-file="${esc(b.filename)}">${esc(datasetName(b) + (levelOf(b) ? ` · ${levelOf(b)}` : ""))}</option>`).join("");
  if (options !== S.options) {  // rewritten only when the READY set changes: an open list stays open
    S.options = sel.innerHTML = options;
    sel.value = ready.some((b) => b.dataset_id === cur) ? cur : "";
  }
  // one key for what every view follows: the READY batches and the dataset filter
  const viewKey = batches.filter((b) => b.status === "READY").map((b) => `${b.batch_id}:${b.metadata_digest || ""}${b.hidden_by ? ":off" : ""}`).join(",") + "|" + sel.value;  // a PATCH re-signs its record
  let map;
  if (viewKey !== S.lastReady) {
    S.lastReady = viewKey;
    map = GeoMap.refresh().catch((e) => console.error("map refresh failed", e));  // the map never breaks the rail or an answer
    await loadGraph(); refreshHealth();
    if (!S.chat.length) renderThread();  // the welcome card's questions follow the datasets and the filter
  }
  const busy = batches.some((b) => !TERMINAL.has(b.status));
  renderRail(cards.length ? renderTree(cards, busy) : `<div class="empty-rail">Даних ще немає.<br>Натисніть «+» вгорі.</div>`);  // after the graph: the rows read its trust
  clearTimeout(S.poll);
  if (busy) S.poll = setTimeout(refreshBatches, 2500);
  // a caller that acts on the map afterwards (ask) awaits its load too, or the pass a poll began for this key; the poll does not
  return map || GeoMap.refreshing()?.catch((e) => console.error("map refresh failed", e));
}

function setUploadMsg(text, err = false) { const el = $("upload-msg"); el.className = "msg" + (err ? " err" : ""); el.textContent = text; }
function setUploadNote(text, err = false) { const el = $("upload-note"); el.className = "msg" + (err ? " err" : ""); el.textContent = text; }

function syncTable() {  // a table's geo is held, not sent: its field disabled
  /* the base level is one of a geo upload's — none for a shipped set whose manifest says it has no number of its own
     beyond the point ("table": false): without cells it has nothing to measure, so the box cannot be ticked */
  const d = (S.samples || {})[$("sample").value], none = !!d && (d.options || {}).table === false;
  $("table").disabled = $("geo").disabled || !$("geo").value.trim() || none;
  if (none) $("table").checked = false;
  $("table").title = none ? "У цього набору немає власних чисел поза координатами: без комірок він нічого не виміряє" : "";
}

function fillOptions(o = {}) {  // the fields a shipped set's manifest fills: as it says, or their defaults for a file of one's own
  for (const id of ["bins", "categories", "geo", "tz", "source"]) $(id).value = o[id] ?? "";
  $("time").value = o.time ?? "auto";  // the column its values read as, unless the set names one (docs/02_discovery.md §2.10)
  $("grid").value = o.grid || "auto"; $("table").checked = o.table !== false;
  mirrorUser();
}

function mirrorUser() {  // the person's fields show what the upload sends: the geo option (#geo), the time column (#time; auto: empty)
  $("geo-user").value = $("geo").value;
  $("time-user").value = $("time").value === "auto" ? "" : $("time").value; $("use-time").checked = Boolean($("time").value.trim());
}

const sampleItem = (d) => `<option value="${esc(d.key)}">${esc(d.title)} · ${num(d.rows, 0)} рядків</option>`;

// the upload's role (docs/08_interface.md §8.2): proposed from a shipped set's manifest or a file's header, confirmed or changed
const POINT_COLUMNS = /^(lat|latitude|lon|lng|long|longitude|geometry|geom|point|location|wkt|coordinates)$/i;

async function fileRole(f) {  // events when the header names a coordinate column, else a table; a Parquet header is not read here
  if (/\.parquet$/i.test(f.name)) return "table";
  const head = (await f.slice(0, 65536).text()).split(/\r?\n/)[0];
  return head.split(/[\t;,]/).some((n) => POINT_COLUMNS.test(n.trim().replace(/^"|"$/g, ""))) ? "events" : "table";
}

function setRole(r, layerOnly = false) {
  /* the role's radio, the geo option it needs and the button's words; a set meant only as a layer mines nothing */
  $("roles").disabled = !r;
  for (const v of ["events", "table", "layer"]) { const el = $(`role-${v}`); el.checked = v === r; el.disabled = layerOnly && v !== "layer"; }
  $("geo").disabled = r === "table";  // held for a switch back: a shipped set keeps its level
  if (r && r !== "table" && !$("geo").value.trim()) $("geo").value = r === "layer" ? "auto" : "auto@auto";
  $("upload-btn").textContent = r === "layer" ? "Зберегти шар" : "Аналізувати";
  syncTable(); $("geo-user").value = $("geo").value;
}

const typesOf = (input) => input.value.split(",").map((s) => s.trim()).filter(Boolean);
function renderTypes(box, input, types) {
  /* a checkbox per value under its column's name, with its events, kept in ``input`` as column=value, …; without types the
     field is typed by hand */
  box.innerHTML = Object.entries(types).map(([col, values]) => `<div class="tp-col"><div class="tp-name">${esc(human(col))}</div>` +
    Object.entries(values).map(([v, n]) => `<label class="tp-opt"><input type="checkbox" class="tp" data-v="${esc(`${col}=${v}`)}">${esc(human(v))}<span class="muted">${plural(n, "подія", "події", "подій")}</span></label>`).join("") + `</div>`).join("");
  box.closest(".types").classList.toggle("has-types", box.children.length > 0);
  box.parentElement.open = false;
  syncTypes(box, input);
}

function syncTypes(box, input) {
  /* the checkboxes and the closed list's words follow the field: the picked values by column, or none */
  const chosen = typesOf(input), sum = box.parentElement.querySelector(".tp-sum");
  box.querySelectorAll(".tp").forEach((el) => { el.checked = chosen.includes(el.dataset.v); });
  const byCol = Map.groupBy(chosen, (t) => t.slice(0, t.indexOf("=")));
  sum.textContent = chosen.length ? [...byCol].map(([col, ts]) => `${human(col)}: ${ts.map((t) => human(t.slice(col.length + 1))).join(", ")}`).join(" · ") : "не обрано — перевіримо лише склад подій";
  sum.classList.toggle("none", !chosen.length);
}

function toggleType(el, input) {
  const picked = typesOf(input).filter((t) => t !== el.dataset.v);
  input.value = (el.checked ? [...picked, el.dataset.v] : picked).join(", ");
  syncTypes(el.closest(".tp-box"), input);
}

// *+ Додати шар* (docs/08_interface.md §8.2): one layer, one run of the base layer's finest level — the API's two calls
function openLink(batchId) {
  /* the layers this upload can take: the stored ones, then the shipped layer sets not stored yet (every geo set for the developer) */
  const b = S.batches.find((x) => x.batch_id === batchId);  // a row's button: rendered from the batches stored with it
  const linked = {};  // each layer's runs under this upload, by their disks: another disk is another run
  S.batches.filter((x) => x.upload_id === b.upload_id && x.cross && x.status !== "SKIPPED").forEach((x) => x.cross.forEach((l) => (linked[l] ||= []).push(x.disk_words)));
  const stored = new Map(S.batches.filter((x) => x.upload_id !== b.upload_id && !x.cross && (x.status === "LAYER" || (x.status === "READY" && geoLevel(x)))).map((x) => [x.upload_id, x]));
  const kept = new Set([...stored.values()].map((x) => stem(x.filename)));
  const opt = (attr, value, label, note, done = false, devOnly = false) =>
    `<button type="button" class="link-opt" data-${attr}="${esc(value)}"${devOnly ? " data-dev" : ""}>${esc(label)}<span class="muted">${esc(done ? ["уже додано", ...new Set(done.filter(Boolean))].join(" · ") : note)}</span></button>`;  // the same disk again ends SKIPPED
  $("link-dialog").dataset.batch = batchId;
  $("link-dialog").dataset.target = b.dataset_id || b.upload_id;  // the reading the row stands for
  $("link-title").textContent = `Додати шар · ${datasetName(b)}`;
  $("link-form").reset(); $("link-msg").textContent = "";
  $("link-opts").innerHTML =
    [...stored.values()].map((x) => opt("layer", x.upload_id, titleOf(x) + (x.where ? ` · ${x.where}` : ""), x.status === "LAYER" ? plural(x.points, "точка", "точки", "точок") : "датасет", linked[x.upload_id])).join("") +
    Object.values(S.samples || {}).filter((d) => (d.options || {}).geo && !kept.has(stem(d.file)))
      .map((d) => opt("sample", d.key, shippedTitle(d), `${num(d.rows, 0)} точок`, false, !d.context_only)).join("");
  const opts = [...$("link-opts").children];
  $("link-or").hidden = !opts.length; $("link-or").toggleAttribute("data-dev", opts.every((o) => o.hasAttribute("data-dev")));  // no ready layer: no "or"
  $("link-file").disabled = false; pickLink(null);
  $("link-counts").value = (b.count_values || []).filter((c) => c.status === "ok").map((c) => `${c.column}=${c.value}`).join(", ");  // the base's, to confirm or change
  renderTypes($("link-types"), $("link-counts"), (b.profile?.geo || {}).types || {});  // the base level's values, by events
  $("link-dialog").showModal();
}

function pickLink(el) {
  /* one choice, sent by *Додати шар*: a ready layer (``el``) or the file in the drop zone (``null``) */
  if (el) $("link-file").value = "";
  $("link-opts").querySelectorAll(".link-opt").forEach((o) => o.classList.toggle("on", o === el));
  $("link-pick").open = false;
  $("link-pick-sum").textContent = el ? el.firstChild.textContent : "— не обрано —";
  $("link-pick-sum").classList.toggle("none", !el);
  const shipped = el && el.dataset.sample ? (S.samples[el.dataset.sample] || {}).options || {} : null;  // a shipped set: its manifest's date
  const held = el && el.dataset.layer ? S.batches.find((x) => x.upload_id === el.dataset.layer && !x.cross) : shipped && shipped.time ? shipped : null;  // a stored layer: its date as stored
  $("link-time-opt").hidden = !!held; $("link-time-held").hidden = !held;
  if (held) $("link-time-held").textContent = held.time ? `Дата подій шару: ${held.time}` : "Шар без дати: його точки читаються як незмінні";
  $("link-file-name").textContent = ($("link-file").files[0] || {}).name || "";
  $("link-go").disabled = !el && !$("link-file").files[0];
}

async function runLink(src) {
  /* ``src``: a stored upload (layer), a shipped set (sample) or a file; one not stored is kept as *Лише шар* first */
  const o = src.sample ? S.samples[src.sample].options || {} : {}, batchId = $("link-dialog").dataset.batch;
  $("link-dialog").querySelectorAll(".link-opt, #link-file, #link-go").forEach((el) => { el.disabled = true; });  // one run per send
  $("link-msg").className = "msg"; $("link-msg").textContent = "Запускаю…";
  try {
    let layer = src.layer;
    if (!layer) {
      const fd = new FormData();
      if (src.file) fd.append("file", src.file); else fd.append("demo", src.sample);
      const asked = timeAsked($("link-use-time"), $("link-time"));  // a new file: its date, picked unless named
      fd.append("layer", "true"); fd.append("geo", o.geo || "auto"); fd.append("time", o.time || asked); fd.append("tz", o.tz || "");
      layer = (await api("/api/upload", { method: "POST", body: fd })).upload_id;
    }
    const body = { target: $("link-dialog").dataset.target, layers: [layer], ring: $("link-ring").value, count_values: $("link-counts").value };  // empty: no types
    const run = await api("/api/crosstype", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    $("link-dialog").close();
    S.linkRun = run.batch_id;
    refreshBatches();
  } catch (err) {
    const counts = $("link-counts").value, ring = $("link-ring").value, timed = $("link-use-time").checked, column = $("link-time").value;
    await refreshBatches(); openLink(batchId);  // a layer kept before the failure is offered as stored
    $("link-counts").value = counts; $("link-ring").value = ring; $("link-counts").dispatchEvent(new Event("input"));  // as picked, not reset
    $("link-use-time").checked = timed; $("link-time").value = column;
    $("link-msg").className = "msg err"; $("link-msg").textContent = err.message;
  }
}

async function hideLayer(upload, on) {  // PATCH /api/uploads/{id}: the server holds the state, every view reads it back
  try { await api(`/api/uploads/${encodeURIComponent(upload)}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ hidden: on }) }); }
  catch (err) { setUploadMsg(err.message, true); }
  refreshBatches();
}

async function upload() {
  const f = $("file").files[0], sample = $("sample").value; if (!f && !sample) return;
  const fd = new FormData(), geo = $("geo").disabled ? "" : $("geo").value.trim() || ($("role-events").checked ? "auto@auto" : "");  // events need a level
  if (f) fd.append("file", f); else fd.append("demo", sample);  // a shipped dataset: the server reads its own copy
  fd.append("bins", $("bins").value); fd.append("categories", $("categories").value); fd.append("geo", geo);
  if ($("time").value.trim()) { fd.append("time", $("time").value); fd.append("tz", $("tz").value); }  // a layer's too: its span, for a run's time rule
  if ($("role-layer").checked) fd.append("layer", "true");  // kept as another type's points: none of the mining options
  else {
    if (geo.trim() && $("table").checked) fd.append("table", "true");
    if ($("time").value.trim()) fd.append("grid", $("grid").value);
    if ($("where").value.trim()) fd.append("where", $("where").value);  // its own reading: the rows holding one value
    if (geo.trim()) fd.append("baseline", $("baseline").value);  // the geo cells'
  }
  fd.append("source", $("source").value); fd.append("reliability", $("reliability").value); fd.append("indicators", $("indicators").value);
  fd.append("glossary", $("glossary").value);
  setUploadNote(`Завантажую ${f ? f.name : $("file-name").textContent}…`);
  $("upload-btn").disabled = true;
  try {
    await api("/api/upload", { method: "POST", body: fd }); $("upload-dialog").close(); refreshBatches();
  }
  catch (err) { setUploadNote(err.message, true); $("upload-btn").disabled = false; }
}

function resetUpload() {  // the dialog closed, sent or not: the next opening starts from the defaults
  document.querySelector("#upload-form details.adv").open = false;
  $("upload-form").reset(); setUploadNote(""); $("sample-hint").textContent = ""; $("file-name").textContent = "";
  setRole(""); $("upload-btn").disabled = true;
}
