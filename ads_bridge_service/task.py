"""The texts of an ADS task: the task (the question, the rules a figure follows, the insights as established facts with
the legend they need, the rules of the work), the dictionary of the tables and the uploader's column documents (what
ADS reads as domain knowledge), and the final report's methodology. Each fact once, and of the legend only what the
insights sent use. The task carries what an answer depends on: ADS never trims it, and its planner, its checks and its
report writer read it whole, while a document can be trimmed or refused and its synthesis never sees one. Its code
writer reads no task, only the step its planner hands it: a rule a figure follows is a line the planner can copy whole.
The dictionary says what each file is. Pure functions, no I/O."""

from __future__ import annotations

import json
import re
from pathlib import PurePath
from typing import Any

MAX_INSIGHTS = 10  # the graph's evidence holds about ten; a question about several zones shares them
MIN_ZONE_INSIGHTS = 3  # a zone's share of them, however many zones the question names
ZONE_CELLS_FILE = "zone_cells.csv"  # every cell of each zone of the conversation, with rows or without; sent when the question asks a zone
TABLES_MD = "tables.md"  # ADS's domain knowledge: what each table is
METADATA_MD = "metadata.md"  # ADS's domain knowledge: the tables' columns as their uploader's documents describe them
CRED_RANK = {1: 0, 2: 1, 6: 2, 5: 3}  # credibility, best first: confirmed, unconfirmed, no other source, contradicted
FIT_RANK = {"inside": 0, "concentrated": 1, "map-wide": 2, None: 3, "few": 4, "elsewhere": 5}  # None: a level the zone does not weigh
ZONE_OWN = ("inside", "concentrated")  # the fits that make an insight the zone's own: insight_contracts.ZONE_OWN, copied (no import)
UNPLACED = "place not measured"  # the line of an insight in a zone that does not weigh its level

# SIG's terms: what marks one in a condition or a metric's name (underscores read as spaces), and its meaning. A task
# tells only the terms its insights use.
SIG_TERMS = (
    (r"\bpoints\b", "points = events in the cell"),
    (r"(?<!late )\bshare\b", "share_<column>_<value> = share of the cell's events with that value"),
    (r"\bcount\b", "count_<column>_<value> = number of the cell's events with that value"),
    (r"\bmode\b", "<column>_mode = the cell's most frequent value"),
    (r"\bmedian\b", "<column>_median = the median of the cell's events"),
    (
        r"\blate share\b",
        "<time>_late_share (read 'timestamp late share') = share of the cell's events in the second half of the data's period, not a time of day",
    ),
    (r"\bactive days\b", "<time>_active_days = number of different days with events in the cell"),
    (r"\bneighbours\b", "neighbours_<counter>_band q1…q4 = quartile of the counter summed over the six neighbours"),
    (r"\blisa\b", "lisa_points = local Moran class of event counts (hot spot, cold spot, high outlier, low outlier, no cluster)"),
    (r"\bcontext\b", "context_<layer>_band = none nearby, or the quantile of context points the layer's table line counts per cell"),
)
# How an insight lies in a zone, by the first word of its line there. A task tells only the classes its insights have.
FIT_WORDS = {
    "inside": "almost wholly in the zone, and rarer than the map outside it",
    "concentrated": "partly in the zone, but at least 1.5 times denser there than on the whole map, beyond chance",
    "map-wide": "in the zone at about the map's rate: it holds there as everywhere and is no trait of the zone",
    "few": "too few of its events in the zone to tell",
    "elsewhere": "rarer in the zone than on the map: it describes other places",
    "outside": "none of its events in the zone",
    UNPLACED: "an insight of a table level the map does not place",
}
FIGURED = ("inside", "concentrated", "map-wide", "elsewhere")  # the classes whose line carries the three figures; the others have nothing to weigh

LEGEND = (
    "A separate statistical system (SIG) mined these very tables and validated what it found (bootstrap stability and a "
    "multiple-testing correction). Each insight O# below is its result for this dataset: a given fact, with its figures.",
    "- `cells where` is the condition that selects a set of H3 map cells at the insight's own H3 level (for the base layer: the "
    "finest h3_r column); SIG's row is a cell with its events, not an event.",
    "- `established` is how a per-cell metric in those cells differs from the whole map, written 'median a vs b overall': their "
    "median against the map's, the shift in robust standard deviations (sd). sd is the unit of the shift, not of a median.",
)
NO_RECOMPUTE = (
    "Do not recompute or check an insight, its medians, its sd or its cell condition, in any step: the per-cell features behind "
    "them (neighbour bands, LISA classes, per-cell shares) are not columns of the tables, so a recomputation would only produce a "
    "different, wrong number."
)
NAVIGATE = (
    "Use the insights as navigation: they tell you which event types, places and conditions deserve attention. Spend your steps on "
    "what the question asks and the insights do not already state."
)


def _places(findings: list[dict[str, Any]]) -> set[str]:
    """The classes the insights' lines have, over every asked zone."""
    return {_place_label(p) for it in findings for p in it["places"].values()}


def terms_used(findings: list[dict[str, Any]]) -> list[str]:
    """The meanings of SIG's terms that the insights' conditions and metric names use, in the terms' order. A shift's own
    words past its name (``(median a vs b overall)``) are no term."""
    said = " ; ".join(" ; ".join([it["scope"], *(s.rsplit(" (median ", 1)[0] for s in it["shift"])]) for it in findings).replace("_", " ")
    return [meaning for mark, meaning in SIG_TERMS if re.search(mark, said, re.IGNORECASE)]


def build_legend(findings: list[dict[str, Any]], focus: list[str]) -> str:
    """How to read the insights sent: what an insight is, then only the classes, the trust line and the terms they have."""
    lines = list(LEGEND)
    if places := _places(findings):
        told = "; ".join(f"`{fit}` = {words}" for fit, words in FIT_WORDS.items() if fit in places)
        figures = (
            " The figures are the share of its events in the zone, the share of the zone's events it holds, and its rate there against "
            "the map's (x1 = as on the whole map)."
            if places & set(FIGURED)
            else ""
        )
        overlap = " Zones may overlap: an insight in several overlapping zones may lie in their common part only." if len(focus) > 1 else ""
        lines.append(
            f"- The line after the id says how the insight lies in each zone of the question, over its located events: {told}.{figures}{overlap}"
        )
    if any(it.get("trust") for it in findings):
        lines.append(
            "- `trust` is how far the insight's source is confirmed: the source's reliability, whether another source confirms or "
            "contradicts the insight (credibility), and the record's integrity. It is separate from the statistics. An insight whose "
            "`trust` line says another source contradicts it is contested: say so when you cite it."
        )
    if terms := terms_used(findings):
        lines.append(f"- SIG's terms: {'; '.join(terms)}.")
    return "\n".join(lines)


def build_rules(focus: list[str], layered: bool, findings: list[dict[str, Any]] | None) -> str:
    """The task's closing rules, each once: what not to do with an insight and what to do with it, how figures are
    reported, and the report's section of insights. No insight sent: the figures' rule alone. Their zone words only when
    the question asks a zone, what several zones add only when it asks several."""
    zoned, several, told = bool(focus), len(focus) > 1, findings is None or bool(findings)
    figures = f"Report figures for groups of cells{_groups(zoned, layered)}, not tables of raw cell ids." + (
        " A question about several zones gives each zone's figures side by side." if several else ""
    )
    own = zoned and (findings is None or bool(_places(findings) & set(ZONE_OWN)))
    section = (
        "In the report cite an insight by its id next to your own figures, and end the report with one section 'Established insights': "
        "only the insights that bear on the question (their condition or metric is what the question asks about)"
        f"{', the ones inside or concentrated in a zone first' if own else ''}. For each give its id{' and how it lies in each zone' if zoned else ''}, "
        "copy its 'established' lines word for word as given here, and add one sentence on what it adds to your own figures. When no "
        "insight bears on the question, say so in one sentence."
        + (" An insight inside or concentrated in several zones is what they share; one in a single zone sets it apart." if several else "")
    )
    rules = [NO_RECOMPUTE, NAVIGATE, figures, section] if told else [figures]
    return "\n\nRules:\n" + "\n".join(f"{n}. {rule}" for n, rule in enumerate(rules, 1))


def _groups(zoned: bool, layered: bool) -> str:
    named = [*(["the zones"] if zoned else []), *(["with and without layer points"] if layered else [])]
    return f" ({'; '.join(named)})" if named else ""


# What the graph's own words mean, for the final report
SIG_GLOSSARY = """## Словник термінів графа інсайтів SIG

Знахідки SIG записані мовою графа, англійською. Терміни означають таке.

- Комірка мапи (H3): шестикутна комірка сітки H3. У SIG рядок даних є коміркою з подіями, а не окремою подією. Підгрупа (`scope`, subgroup) є набором комірок, що відповідають умовам `<колонка> is <значення>`.
- `points`: кількість подій у комірці.
- `share <колонка> <значення>`: частка подій комірки з цим значенням колонки.
- `<колонка>_mode`: найчастіше значення колонки серед подій комірки.
- `neighbours_<лічильник>_band is q1…q4`: наскільки жваві шість сусідніх комірок за цим лічильником, у чвертях усіх комірок. `q1` найтихіша чверть, `q4` найжвавіша. Сама комірка тут не враховується.
- `lisa_points`: локальний кластер LISA (локальний індекс Морана), тобто чи утворюють комірка і її сусіди скупчення за кількістю подій.
  - `hot spot`: гаряча точка, жвава комірка серед жвавих сусідів.
  - `cold spot`: холодна точка, тиха комірка серед тихих сусідів.
  - `high outlier`: жвава комірка серед тихих сусідів.
  - `low outlier`: тиха комірка серед жвавих сусідів.
  - `no cluster`: комірка не входить ні в жваве, ні в тихе скупчення. Це звичайне місце без вираженого скупчення, а не відсутність подій.
- `context_<шар>_band`: скільки точок контекстного шару припадає на комірку так, як рахує рядок таблиці цього шару. `none nearby` означає жодної, `q1…q4` чверті серед комірок, де вони є.
- `<колонка часу>_late_share` (у тексті `timestamp late share`): частка подій комірки в другій половині періоду даних. Це не час доби і не ніч.
- `<колонка часу>_active_days`: скільки різних днів у комірці були події. `<колонка>_median`: медіана колонки серед подій комірки.
- Як інсайт лежить у зоні (рядок після його id). Код класу в звіті заміни українською назвою: `inside` → «у виділеній зоні» (майже всі його події в зоні); `concentrated` → «густіше у виділеній зоні» (щонайменше в 1,5 раза частіше, ніж за часткою зони на мапі, і не випадково); `map-wide` → «як по всій мапі» (у зоні так само часто, як скрізь: не особливість зони); `few` → «замало подій у зоні» (замало, щоб судити); `elsewhere` → «переважно в інших місцях»; `outside` → «поза виділеною зоною». Числа: частка подій інсайту в зоні, частка подій зони, що припадає на інсайт, і частота в зоні проти мапи, яку пиши множником: «×0,8 від мапи» (×1 означає як на всій мапі), а не «у 0,8 раза менше».
- Зсув `<метрика>: mild|moderate|strong|extreme increase|decrease, ±z sd (median a vs b overall)`: медіана метрики в комірках підгрупи (a) проти медіани всієї мапи (b). `sd` є робастним стандартним відхиленням, тобто різницею медіан, поділеною на MAD. Слова сили: mild означає слабкий, moderate помірний, strong сильний, extreme надзвичайно сильний.
- `bootstrap stability`: частка повторних вибірок, у яких підгрупа відтворюється; 1.0 означає завжди.
- `adjusted p`: p-значення після поправки на множинні порівняння; що менше, то менш імовірно, що знахідка випадкова.
- `credibility`, рівень довіри: 1 підтверджено іншим джерелом; 2 не підтверджено, бо інше джерело має події в цьому місці, але такої знахідки не має; 5 суперечить іншому джерелу; 6 немає іншого джерела. Це окремо від статистичної перевірки: сильне p з одного джерела все одно не є підтвердженням.
- `source F`: надійність джерела не оцінена тим, хто завантажив дані.
- Граф SIG спільний для всіх завантажених датасетів. Знахідка з іншого файлу є контекстом, а не фактом про базовий шар цього аналізу.
"""


def name_tables(tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The picked datasets, the first the base table and the rest its context layers, each with the file it goes to ADS
    as: its name, its dataset and the base table's resolution, one file per session whatever the zones. A
    layer shares its run's dataset: its whole name and ``layer`` keep its file apart from the table's and the other layers'."""
    resolution = tables[0]["resolution"]
    out = []
    for t in tables:
        stem = re.sub(r"[^a-z0-9]+", "_", PurePath(t["filename"]).stem.lower()).strip("_")[: 64 if t.get("layer") else 24] or "table"
        file = f"{stem}_{re.sub(r'[^a-z0-9]+', '', t['dataset_id'].lower())}{'_layer' if t.get('layer') else ''}_r{resolution}.csv"
        out.append(t | {"file": file, "cells_at": resolution})
    return out


def select_findings(qa: dict[str, Any]) -> list[dict[str, Any]]:
    """The answer's evidence items for the task, the most credible first, in the graph's own words. An item folded into
    another (the same finding at another level of its upload) is told by its host alone, as the graph's own prompt tells it."""
    evidence = (qa.get("view") or {}).get("evidence") or {}
    source = {p["key"]: p for p in evidence.get("provenance") or []}
    shown = [it for it in evidence.get("items", []) if not it.get("folded_into")]
    items = sorted(shown, key=lambda it: CRED_RANK.get(it.get("credibility"), 9))

    def level(it: dict[str, Any]) -> str:
        resolution = ((it.get("provenance") or {}).get("spatial") or {}).get("resolution")
        return "the table level" if resolution is None else f"H3 resolution {resolution}"

    return [
        {
            "pattern_id": it["pattern_id"],
            "dataset_id": (it.get("provenance") or {}).get("dataset_id") or (source.get(it["key"]) or {}).get("dataset_id", ""),
            "level": level(it),
            "filename": (source.get(it["key"]) or {}).get("filename", ""),
            "credibility": it.get("credibility"),
            "layer": next((c for c in it.get("scope") or [] if c.startswith("context_")), ""),  # a cross-layer condition
            "scope": it.get("scope_text", ""),
            "shift": it.get("shift_text") or [],
            "validation": it.get("validation", ""),
            "trust": it.get("trust", ""),
        }
        for it in items
    ]


def merge_findings(by_zone: dict[str, list[dict[str, Any]]], places: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """The findings of every zone of the question, each once, with ``places`` (zone -> how it lies there, None where the
    zone does not weigh its level) for every asked zone; each zone brings its first ``MAX_INSIGHTS / zones`` (at least
    ``MIN_ZONE_INSIGHTS``) by fit, then lift, then credibility, zone by zone, none outside it."""
    share = max(MIN_ZONE_INSIGHTS, MAX_INSIGHTS // max(len(by_zone), 1))
    merged: dict[str, dict[str, Any]] = {}
    for zone, findings in by_zone.items():
        here = places.get(zone) or {}

        def rank(it: dict[str, Any]) -> tuple[int, float, int]:
            p = here.get(it["pattern_id"]) or {}
            return FIT_RANK.get(p.get("fit"), len(FIT_RANK)), -p.get("lift", 0.0), CRED_RANK.get(it["credibility"], 9)

        kept = [it for it in findings if (here.get(it["pattern_id"]) or {}).get("fit") != "outside"]  # another zone brings its own
        for it in sorted(kept, key=rank)[:share]:
            merged.setdefault(it["pattern_id"], it | {"places": {z: (places.get(z) or {}).get(it["pattern_id"]) for z in by_zone}})
    return list(merged.values())


def finding_files(findings: list[dict[str, Any]]) -> dict[str, list[str]]:
    """file -> the O# ids, as the task numbers them, of the findings that come from it."""
    out: dict[str, list[str]] = {}
    for n, it in enumerate(findings, 1):
        out.setdefault(it["filename"] or "?", []).append(f"O{n}")
    return out


def _place_label(p: dict[str, Any] | None) -> str:
    return UNPLACED if p is None else p["fit"]


def _place_text(p: dict[str, Any] | None) -> str:
    """How an insight lies in one zone: its class, with the three figures when the class has something to weigh."""
    label = _place_label(p)
    if p is None or label not in FIGURED:
        return label
    return f"{label} ({p['share']:.0%} of its events, {p['cover']:.0%} of the zone's events, x{p['ratio']:.1f} the map's rate)"


def insight_blocks(findings: list[dict[str, Any]], base: dict[str, Any]) -> list[str]:
    """One block per insight: the id and how it lies in each zone, the cell condition, each shift, its validation and
    its trust; an insight of another dataset than the base table's says which: another level of its file, or another file."""
    out = []
    for n, it in enumerate(findings, 1):
        place = "; ".join(f"{z}: {_place_text(p)}" for z, p in it["places"].items())
        lines = [f"O{n} · {place}" if place else f"O{n}", f"  cells where: {it['scope'] or '—'}"]
        lines += [f"  established: {s}" for s in it["shift"]]
        lines += [f"  {k}: {it[k]}" for k in ("validation", "trust") if it.get(k)]
        if it.get("layer"):
            lines.append(
                f"  layers: links the base layer's events to the context layer's points counted per cell ({it['layer']}; its table line says over which cells)"
            )
        if it["filename"] != base["filename"]:
            lines.append(f"  file: {it['filename'] or '?'} (another dataset of the graph: context only, not a fact about the base layer)")
        elif it["dataset_id"] != base["dataset_id"]:
            lines.append(f"  level: {it['level']} of the base table's file (its cells are of that level, not of the base table's h3_r columns)")
        out.append("\n".join(lines))
    return out


def zones_summary(findings: list[dict[str, Any]]) -> str:
    """Which insights several asked zones share, which set one zone apart and which are map-wide, by the O# ids."""
    own = {n: [z for z, p in it["places"].items() if p and p["fit"] in ZONE_OWN] for n, it in enumerate(findings, 1)}
    wide = [f"O{n}" for n, it in enumerate(findings, 1) if not own[n] and any(p and p["fit"] == "map-wide" for p in it["places"].values())]
    parts = (
        ("Shared (inside or concentrated in several zones)", [f"O{n} ({', '.join(zs)})" for n, zs in own.items() if len(zs) > 1]),
        ("One zone only", [f"O{n} ({zs[0]})" for n, zs in own.items() if len(zs) == 1]),
        ("Map-wide (as everywhere)", wide),
    )
    return "\n".join(f"{name}: {', '.join(ids) or 'none'}." for name, ids in parts)


def _table_line(t: dict[str, Any]) -> str:
    part = f", only its rows where {t['where']}" if t.get("where") else ""  # a filtered reading of the file
    if not t.get("layer"):
        return f"{t['file']} ({t['filename']}{part})"
    disk = {0: "per cell", 1: "per cell with its six neighbours"}.get(t["ring"], f"per cell with its {t['ring']} rings of neighbours")
    span = f", only its points within {t['window'][0]}..{t['window'][1]}" if t.get("window") else ""  # an aligned run's window
    grid = (  # the run counted the layer on its own cells; the export gives every table the base table's (one join column)
        f"; SIG counted them on the run's H3 resolution {t['resolution']} grid; their h3 columns here are the main table's resolution "
        f"{t['cells_at']}, so a cell here is not the place that condition counted"
        if t["resolution"] != t["cells_at"]
        else ""
    )
    return f"{t['file']} ({t['filename']}{part}; the points SIG's condition context_{t['layer']}_band counts {disk}{span}{grid})"


def build_query_parts(
    question: str, tables: list[dict[str, Any]], focus: list[str], zones: list[str], findings: list[dict[str, Any]] | None
) -> list[dict[str, str]]:
    """The ADS task, part by part, as the console shows it: the frame naming the question's zones and the user's words,
    first; the rules a figure follows (what the zones' file holds and when a row is in a zone; how the time column reads;
    how a layer counts); the legend the insights sent need and the insights as computed results; the rules of the work.
    What each table is it leaves to the dictionary (``build_tables_md``). ``zones``: every zone of the conversation,
    ``focus`` the question's; with none asked the task is the whole map's and says nothing of a zone. The frame is
    English (ADS's own prose is; Cyrillic costs its budgets more), the question stays verbatim. ``findings`` None is the
    preview before the ask: the legend's fixed lines, the insights to come. Joined, the parts are the query."""
    base = tables[0]
    rules = _zones_text(base, zones) if focus else []
    if base.get("time"):
        rules.append(
            f"- Time: {base['time']} in {base['file']} is the event's timestamp; for figures per day, week or month group by its calendar "
            "date, never by the raw value. A period the question names bounds every figure to the rows whose timestamp falls in it."
        )
    if len(tables) > 1:
        rules.append("- A layer's points count once per cell: never sum a layer's count over event rows.")
    data = [{"kind": "data", "text": "\n\nThe data:\n" + "\n".join(rules)}] if rules else []
    if not focus:
        frame = "Question, about the whole map (every row of the tables): "
    elif len(focus) == 1:
        frame = f"Question, about zone {focus[0]}: "
    else:
        frame = f"Question, comparing zones {', '.join(focus)}: "
    if findings == []:  # nothing to read: no legend
        told = [{"kind": "insights", "text": f"\n\nEstablished insights: SIG has no insights for {'these zones' if focus else 'this question'}."}]
    else:
        blocks = "(after the ask)" if findings is None else "\n\n".join(insight_blocks(findings, base))
        if findings and len(focus) > 1:
            blocks = zones_summary(findings) + "\n\n" + blocks
        told = [
            {"kind": "primer", "text": "\n\nEstablished insights:\n" + build_legend(findings or [], focus)},
            {"kind": "insights", "text": "\n\n" + blocks},
        ]
    return [
        {"kind": "frame", "text": frame},
        {"kind": "user", "text": question},
        *data,
        *told,
        {"kind": "guidance", "text": build_rules(focus, len(tables) > 1, findings)},
    ]


def _zones_text(base: dict[str, Any], zones: list[str]) -> list[str]:
    """What a zone is to the map, what the zones' file holds and when a row is in a zone: the file, no method."""
    cell = f"h3_r{base['cells_at']}"
    return [
        "- The map is every row of the tables, in a zone or in none: a zone is an area of the map, not its bounds.",
        f"- {ZONE_CELLS_FILE} lists the cells of every zone of this conversation ({', '.join(zones)}), one row per cell: zone_id, {cell}; "
        f"a cell without rows is listed too. A row of this question's tables is in a zone when its {cell} is listed for that zone; a row "
        f"with an empty {cell} has no cell and is in no zone." + (" Zones may overlap: a cell can be listed for several." if len(zones) > 1 else ""),
    ]


def _zone_span(polygon: dict[str, Any]) -> tuple[int, str, str]:
    ring = polygon["coordinates"][0]
    west = (ring[0][0] + 180) % 360 - 180  # read around the first vertex, itself in range: a zone across 180° stays one span, its far end past ±180°
    lons, lats = [west + (c[0] - ring[0][0] + 540) % 360 - 180 for c in ring], [c[1] for c in ring]
    return len(ring) - 1, f"{min(lons):.4f}…{max(lons):.4f}", f"{min(lats):.4f}…{max(lats):.4f}"


def build_tables_md(tables: list[dict[str, Any]]) -> str:
    """The dictionary ADS reads as domain knowledge: what each table is (the main table, a context layer with its filter and
    the insights' condition it stands for) and what a context layer is to the main table. Facts only the caller knows,
    each once. What the engine shows by itself is not here: its profile's row counts, columns and cell levels, and that
    tables join on their cell columns (its join matrix says so). Neither is what an answer depends on: the task carries
    that (``build_query_parts``)."""
    base, layers = tables[0], tables[1:]
    lines = ["# Tables", f"- {_table_line(base)}: the main table, the subject of the analysis; one row is one event."]
    lines += [f"- {_table_line(t)}: a context layer of the main table; one row is one point of another kind." for t in layers]
    if layers:
        lines.append("- A context layer adds no events and no metrics of its own; it describes the places of the main table's events.")
    return "\n".join(lines) + "\n"


def build_metadata_md(tables: list[dict[str, Any]], docs: dict[str, dict[str, Any]]) -> str:
    """The uploader's metadata documents of the tables sent (``docs``: dataset id -> ``{dataset, columns}``; a layer's points
    have none of their own): each file's description and its columns' meanings as declared. Sent with every question, so
    a document taken off replaces the copy ADS holds (its API deletes no .md)."""
    parts: list[str] = []
    for t in tables:
        doc = {} if t.get("layer") else docs.get(t["dataset_id"]) or {}
        about = (doc.get("dataset") or {}).get("description")
        if not (doc.get("columns") or about):
            continue
        parts += ["", f"## {t['file']} ({t['filename']})", *([json.dumps(about, ensure_ascii=False)] if about else [])]  # one quoted line
        for col, f in (doc.get("columns") or {}).items():
            meaning = f.get("assistant_context") or f.get("description") or ""
            title = f" ({f['title_uk']})" if f.get("title_uk") and f["title_uk"] != col else ""
            parts.append(f"- {col}{title}{': ' + meaning if meaning else ''}")
    return (
        "\n".join(["# Columns as the uploader describes them", *(parts or ["", "No table of this question has a document of its uploader."])]) + "\n"
    )


def build_domain_md(zones: dict[str, dict[str, Any]], focus: list[str], tables: list[dict[str, Any]], files: dict[str, list[str]]) -> str:
    """The final prompt's domain knowledge, in the report's language: how the question's zones were applied to the data
    (a row in a zone by its cell), where the findings come from, and the glossary."""
    base, res = tables[0]["filename"], tables[0]["cells_at"]
    by_file = [
        f"- {name}: {', '.join(keys)}, "
        + ("базовий шар цього аналізу." if name == base else "інший датасет графа, не базовий шар; його числа описують інші дані.")
        for name, keys in files.items()
    ]
    sources = [
        "## Джерела знахідок SIG",
        "",
        f"Базовий шар цього аналізу: {base}. Граф SIG містить і інші датасети. Знахідка з іншого файлу не є фактом про базовий шар, і її числа не можна поєднувати з числами ADS.",
        "",
        *by_file,
        "",
    ]
    if not focus:
        return "\n".join(
            [
                "# Уся мапа: методика",
                "",
                "- Зону не задано: питання стосується всіх рядків таблиць.",
                "- Питання передано в SIG без зони. Ретривер SIG знайшов у графі знахідки, що стосуються питання, по всій мапі; ADS отримав їх "
                "як встановлені факти.",
                "",
                *(sources if by_file else []),
                SIG_GLOSSARY,
            ]
        )
    zone_lines = []
    for z in focus:
        vertices, lons, lats = _zone_span(zones[z])
        counts = "; ".join(f"{t['filename']}: {t['zones'][z]['rows']} з {t['total']} рядків у зоні" for t in tables)
        zone_lines.append(f"- Зона {z}: полігон на мапі, {vertices} вершин, довгота {lons}, широта {lats}; {counts}.")
    return "\n".join(
        [
            "# Зони інтересу (AOI): методика",
            "",
            "- Зони задав користувач як полігони на мапі.",
            *zone_lines,
            f"- Належність рядка до зони визначено детерміновано, без моделі: рядок у зоні, коли його комірка H3 рівня {res} є серед комірок "
            "зони, тобто комірок, чиї центри лежать у намальованому полігоні, а для полігона, меншого за комірку, комірок під його "
            f"вершинами (комірок у зоні: {', '.join(f'{z} {tables[0]["zones"][z]["cells"]}' for z in focus)}); рядки без координат не "
            "належать жодній зоні. Сітка бере комірки цілком, тож зону з кількох комірок вона окреслює грубо.",
            "- Кожну зону передано в SIG як цей полігон разом із питанням користувача (або без нього, якщо відповідь із питанням не мала "
            "знахідок у зоні). Граф прочитав її за тим самим правилом, як комірки H3 свого найдрібнішого гео-рівня, чиї центри лежать у "
            f"полігоні; коли цей рівень інший, ніж рівень {res} таблиць, межа зони у знахідках і в таблицях може різнитися. Від цих комірок ретривер SIG увійшов у граф, "
            "обійшов його і зібрав "
            "знахідки в зоні та пов'язані з ними; ADS отримав їх як встановлені факти.",
            "",
            *(sources if by_file else []),
            SIG_GLOSSARY,
        ]
    )
