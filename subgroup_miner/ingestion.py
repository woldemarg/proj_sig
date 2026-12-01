"""Dataset ingestion: file validation, loading, derived band dimensions (docs/02_discovery.md §2.1)."""

from __future__ import annotations

import csv
import functools
import hashlib
import warnings
import zoneinfo
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from insight_contracts import TIME_GRIDS
from subgroup_miner.config import MinerConfig
from subgroup_miner.context import DEFAULT_RING, RINGS, ContextSource
from subgroup_miner.spatial import (
    GEO_MODE_MAX_LEVELS,
    SpatialContext,
    SpatialError,
    _as_datetime,
    build_cells,
    forget_profile,
    locate_points,
    parse_geo,
    parse_times,
    select_levels,
)
from subgroup_miner.spatial_plane import cell_column_names, cell_columns, drawn_zone_lists, point_cells

SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".txt", ".parquet"}


class IngestionError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class LoadedDataset:
    frame: pd.DataFrame
    dataset_id: str
    filename: str
    bins: dict[str, int] = field(default_factory=dict)
    categories: list[str] = field(default_factory=list)
    derived_columns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    geo: str | None = None  # the applied geo option, "<locator>@<resolution>"
    spatial: SpatialContext | None = None  # rows are H3 cells when set
    points: str | None = None  # a table level's left-out point columns, as a geo level's ``location`` names them
    time: pd.Series | None = None  # each row's time (UTC; NaT where its value reads as none), the time column left out; a geo level's: each point's
    point_values: pd.DataFrame | None = None  # a geo level with a time column: the points' numeric columns its cell medians summarise
    grid: str | None = None  # the calendar unit its times are binned by (``TIME_GRIDS``)
    tz: str | None = None  # the zone whose calendar the grid is, and in which a time without one is read (UTC when None)


def parse_bins(spec: str | None) -> dict[str, int]:
    """``"median_income:4, housing_median_age:4"`` -> {column: quantile count}."""
    bins: dict[str, int] = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        name, _, q = part.partition(":")
        try:
            bins[name.strip()] = int(q or 4)
        except ValueError as exc:
            raise IngestionError("invalid_options", f"Bad bin spec '{part}' (expected column:quantiles)") from exc
    return bins


INDICATOR_FIELD_MAX = 60


def parse_indicators(spec: str | None) -> dict[str, dict[str, str]]:
    """``"price:retail_price:UAH, qty:units_sold"`` -> {metric: {"indicator", "unit" when given}}: what each metric
    measures, so that two datasets' metrics can be compared by meaning rather than by name (whitespace collapsed)."""
    registry: dict[str, dict[str, str]] = {}
    for part in (spec or "").split(","):
        if not part.strip():
            continue
        fields = [" ".join(f.split()) for f in part.split(":")]
        if len(fields) not in (2, 3) or not all(fields) or max(map(len, fields)) > INDICATOR_FIELD_MAX or fields[0] in registry:
            raise IngestionError("invalid_options", f"Bad indicator spec '{part.strip()}' (expected metric:indicator[:unit], each metric once)")
        registry[fields[0]] = {"indicator": fields[1], **({"unit": fields[2]} if len(fields) == 3 else {})}
    return registry


def parse_columns(spec: str | None) -> list[str]:
    return [c.strip() for c in (spec or "").split(",") if c.strip()]


READING_FIX = b"reading=2"  # a file read otherwise than before: its own dataset id (docs/02_discovery.md §2.1)


def dataset_fingerprint(
    digest: Any,
    bins: dict[str, int],
    categories: list[str] | None = None,
    geo: str | None = None,
    left_out: list[str] | None = None,
    time: str | None = None,
    context: list[str] | None = None,
    context_ring: int = 1,
    where: str | None = None,
    counts: Sequence[str] = (),
    weights: bool = False,
    baseline: str | None = None,
) -> str:
    """Content-addressed dataset id from the sha256 of the file's bytes (``read_file``): same bytes + same derivation
    options -> same id. ``time``: ``<column>:<grid>`` (``auto`` as asked: its unit is fitted after admission) — the same
    file with its time apart is another analysis. ``context``: ``<layer>:<sha12>:<locator>`` per context layer, in any
    order — the same points with another layer beside them are another analysis too; ``context_ring`` their disk, mixed in
    only when it is not 1 (the disk of every upload before the option, which keeps its id; the default is now 0); ``where`` a reading's row filter,
    and ``counts`` the values counted per cell, each mixed in only when given (a whole file keeps its id); ``weights`` the
    event-weighted median of the shares (``WEIGHT_BY_EVENTS``), mixed in only when on; ``baseline`` the zone baseline,
    mixed in only when it is not the map."""
    h = digest.copy()
    h.update(repr(sorted(bins.items())).encode("utf-8"))
    if categories:  # mixed in only when overrides apply: a plain file keeps its plain id
        h.update(repr(sorted(categories)).encode("utf-8"))
    if geo:
        h.update(f"geo={geo}".encode())
    if left_out:  # the table level of a geo upload: its point columns left out
        h.update(f"left_out={sorted(left_out)}".encode())
    if time:
        h.update(f"time={time}".encode())
    if context:
        h.update(f"context={sorted(context)}".encode())
        if context_ring != 1:
            h.update(f"ring={context_ring}".encode())
    if where:
        h.update(f"where={where}".encode())
    if counts:
        h.update(f"counts={sorted(counts)}".encode())
    if weights:
        h.update(b"weights=events")
    if baseline:
        h.update(f"baseline={baseline}".encode())
    return f"ds-{h.hexdigest()[:12]}"


def read_file(path: Path, *, shared: bool = False) -> tuple[pd.DataFrame, Any]:
    """(the file as a frame, the sha256 of its bytes, with ``READING_FIX`` for a file whose table ``_parse`` changed). ``shared``: the levels of one upload read one parse, kept until
    ``forget_tables`` (each gets a shallow copy: no level writes into the columns it reads); any other read, a re-check
    of the source among them, parses the file as it is now."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestionError("unsupported_file", f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
    try:
        st = path.stat()
    except OSError as exc:  # removed meanwhile
        raise IngestionError("unsupported_file", f"File not found: {path}") from exc
    if not shared:
        return _parse(str(path), ext, st.st_mtime_ns, st.st_size)
    frame, digest = _kept(str(path), ext, st.st_mtime_ns, st.st_size)
    return frame.copy(deep=False), digest.copy()


def _parse(path: str, ext: str, *_stamp: int) -> tuple[pd.DataFrame, Any]:
    """One parse. A CSV's delimiter is sniffed from its first line and the C parser reads the whole file at once, as
    pandas' Python parser reads it: the same columns, types and values, a leading BOM dropped. The digest of a file
    whose table that reading changed (a BOM; a TSV whose chunks typed a column apart) carries ``READING_FIX``."""
    try:
        with open(path, "rb") as f:
            bom = f.read(3) == b"\xef\xbb\xbf"
            f.seek(0)
            digest = hashlib.file_digest(f, "sha256")
        if ext == ".parquet":
            return pd.read_parquet(path), digest
        if ext == ".tsv":
            # the warning is the condition checked below; ponytail: catch_warnings is process-wide until Python 3.14's
            # context-aware warnings, so a TSV read in another thread meanwhile shares the filter
            with warnings.catch_warnings(action="ignore", category=pd.errors.DtypeWarning):
                frame = pd.read_csv(path, sep="\t", engine="c")
            # a chunk typed a column apart: codes then text leave values of two types, an integer chunk beside a float or
            # an unsigned one makes floats of integers past 2**53; then the whole file decides, else it is read once
            if any(
                pd.api.types.infer_dtype(s, skipna=True).startswith("mixed") or (s.dtype.kind == "f" and s.abs().max() >= 2**53)
                for _, s in frame.items()
            ):
                whole = pd.read_csv(path, sep="\t", engine="c", low_memory=False)
                if not whole.equals(frame):
                    frame = whole
                    digest.update(READING_FIX)
            return frame, digest
        with open(path, encoding="utf-8-sig", newline="") as f:  # a BOM before a quote would be sniffed as the delimiter
            sep = csv.Sniffer().sniff(f.readline()).delimiter
        if bom:
            digest.update(READING_FIX)
        return pd.read_csv(path, sep=sep, engine="c", low_memory=False), digest  # one dtype per column; drops a BOM
    except Exception as exc:  # parser errors, encoding errors, empty files
        raise IngestionError("unreadable_file", f"Could not parse {Path(path).name}: {exc}") from exc


_kept = functools.lru_cache(maxsize=1)(_parse)  # ponytail: one file, as the levels of one upload run one after another


def forget_tables() -> None:
    """Drop the parse kept for the levels of an upload (``read_file(shared=True)``), its points' profile and its
    context layers' points."""
    _kept.cache_clear()
    _context_points.cache_clear()
    forget_profile()


def select_present(
    columns: list[str], frame: pd.DataFrame, *, explicit: bool, option: str, tolerated: set[str] | frozenset[str] = frozenset()
) -> tuple[list[str], list[str]]:
    """Split an option's columns into (present, missing). An explicit option must name existing
    columns, or ``tolerated`` ones (``invalid_options``); a configured default skips the ones this dataset lacks."""
    missing = [c for c in columns if c not in frame.columns]
    if explicit and (refused := [c for c in missing if c not in tolerated]):
        raise IngestionError("invalid_options", f"{option} column(s) not in dataset: {refused}")
    return [c for c in columns if c in frame.columns], missing


def apply_categories(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Cast code-like columns (e.g. ``Store`` 1..45, ``Holiday_Flag`` 0/1) to text dimensions."""
    out = df.copy()
    for col in columns:
        values = out[col]
        if pd.api.types.is_float_dtype(values) and values.dropna().eq(values.dropna().round()).all():
            values = values.astype("Int64")  # 1.0 -> "1", not "1.0"
        out[col] = values.astype(str).where(values.notna(), "missing")
    return out


def apply_bins(df: pd.DataFrame, bins: dict[str, int]) -> tuple[pd.DataFrame, list[str]]:
    """Replace numeric columns by quantile-band categoricals ``<col>_band`` (q1..qk).

    The source column is dropped so its band is a *dimension*, not a tautological target.
    """
    out = df.copy()
    derived: list[str] = []
    for col, q in bins.items():
        if not pd.api.types.is_numeric_dtype(out[col]):
            raise IngestionError("invalid_options", f"Bin column '{col}' is not numeric")
        labels = pd.qcut(out[col], q=q, duplicates="drop")
        codes = labels.cat.codes.to_numpy()
        names = np.array([f"q{i + 1}" for i in range(len(labels.cat.categories))], dtype=object)
        band = np.where(codes >= 0, names[np.clip(codes, 0, None)], "missing")
        name = f"{col}_band"
        out[name] = band.astype(str)
        out = out.drop(columns=[col])
        derived.append(name)
    return out, derived


GRID_FREQ = {"day": "D", "week": "W-SUN", "month": "M", "quarter": "Q"}  # a week runs Monday to Sunday, as ISO 8601's
GRID_MIN_BINS, GRID_MIN_ROWS = 14, 300  # what a grid should give a span: bins enough for a series, rows enough per bin for an insight's share


def parse_grid(spec: str | None) -> str:
    """The calendar unit of a time column's grid (``TIME_GRIDS``), or ``auto`` (the default: ``resolve_grid`` picks it
    from the span). A duration such as ``7D`` is refused: a bin is a calendar period, the same for every upload."""
    unit = (spec or "auto").strip().lower()
    if unit != "auto" and unit not in TIME_GRIDS:
        raise IngestionError("invalid_options", f"grid {spec!r}: one of {', '.join(TIME_GRIDS)} or auto — a calendar unit, not a duration such as 7D")
    return unit


def resolve_grid(times: pd.Series, grid: str) -> str:
    """``auto`` resolved from ``times``: of quarter, month, week and day the unit that best balances the bins its span
    makes against ``GRID_MIN_BINS`` and the rows a bin holds against ``GRID_MIN_ROWS`` — the smaller of the two ratios
    the highest, a tie to the coarser: a month of dense data gets days, a year weeks, a thin year months. The span is
    the 1st to the 99th percentile of the times, so one stray date cannot coarsen the grid (``check_time`` then refuses
    it on the unit chosen). A named grid is itself."""
    if grid != "auto":
        return grid
    naive = times.dropna().dt.tz_convert("UTC").dt.tz_localize(None)
    if naive.empty:  # no time reads (a geo level none of whose points has one): any unit, the check refuses it
        return "week"
    first, last = naive.quantile(0.01), naive.quantile(0.99)

    def balance(unit: str) -> float:
        bins = pd.Period(last, GRID_FREQ[unit]).ordinal - pd.Period(first, GRID_FREQ[unit]).ordinal + 1
        return float(min(bins / GRID_MIN_BINS, len(naive) / bins / GRID_MIN_ROWS))

    return max(("quarter", "month", "week", "day"), key=balance)


# a zone after a clock time, never a date's -2031
ZONED = r"[0-9]:[0-9]{2}(?::[0-9]{2}(?:[.,][0-9]+)?)?\s*(?:Z|UTC|GMT|[+-][0-9]{2}(?::?[0-9]{2})?)\s*$"


def parse_tz(tz: str | None) -> str | None:
    """A time zone by its IANA name (``Europe/Kyiv``, as written); None for none, empty or UTC (one calendar, one dataset id).
    Another name is ``invalid_options``."""
    name = (tz or "").strip()
    if name.upper() in ("", "UTC", "ETC/UTC"):
        return None
    if name not in zoneinfo.available_timezones():  # not ZoneInfo: it reads a folder's name as a file, case-blind on Windows
        raise IngestionError("invalid_options", f"time zone {tz!r}: an IANA name such as Europe/Kyiv")
    return name


def parse_ring(ring: int | str | None) -> int:
    """A context layer's disk (``RINGS``): the cell alone (0, ``DEFAULT_RING``: None or empty), with its six
    neighbours (1), two rings (2). Another value is ``invalid_options``."""
    text = str(DEFAULT_RING if ring is None else ring).strip() or str(DEFAULT_RING)
    if text not in map(str, RINGS):
        raise IngestionError(
            "invalid_options", f"context_ring {ring!r}: one of {', '.join(map(str, RINGS))} — the rings around a cell its layers are counted over"
        )
    return int(text)


def parse_baseline(spec: str | None) -> str | None:
    """What a geo level's metrics are read against (docs/02_discovery.md §2.9): ``map`` (the default: None or empty) or
    ``zone`` (each cell's parent one resolution coarser). Another value is ``invalid_options``."""
    text = (spec or "map").strip().lower() or "map"
    if text not in {"map", "zone"}:
        raise IngestionError("invalid_options", f"baseline {spec!r}: map (every cell) or zone (the cell's parent cell)")
    return None if text == "map" else text


def parse_where(spec: str | None) -> str | None:
    """A reading's row filter as written (``<column>=<value>``: one column, one value) -> ``column=value`` trimmed, None
    for none; another shape is ``invalid_options``."""
    if not (text := (spec or "").strip()):
        return None
    column, sep, value = text.partition("=")
    if not (sep and column.strip() and value.strip()):
        raise IngestionError("invalid_options", f"where {spec!r}: one column=value")
    return f"{column.strip()}={value.strip()}"


def check_counts(frame: pd.DataFrame | None, spec: str | None, min_rows: int) -> list[dict[str, Any]]:
    """The values to count per cell (``<column>=<value>,...``, each as ``parse_where`` reads it, once each, in order),
    each with its rows and its status: ``ok`` — a per-type counter of the cells — or ``sparse`` (fewer than ``min_rows``
    rows: too few events for a frequency; no counter). A column the frame lacks, a number or one that is no category,
    and a value no row holds are ``invalid_options`` (``filter_rows``). None asked, none (the frame is not read)."""
    out = []
    for where in dict.fromkeys(w for part in (spec or "").split(",") if (w := parse_where(part))):
        column, _, value = where.partition("=")
        rows = len(filter_rows(frame, where))
        out.append({"column": column, "value": value, "rows": rows, "status": "ok" if rows >= min_rows else "sparse"})
    return out


def filter_rows(frame: pd.DataFrame, where: str) -> pd.DataFrame:
    """The rows of ``frame`` whose ``where`` column (``parse_where``) holds the value, read as text, that column dropped:
    it is constant now. A column the frame lacks, a number or one of more than ``GEO_MODE_MAX_LEVELS`` values (no
    category to split by), and a value no row holds are ``invalid_options``, the column's values listed with their rows.
    The one filter of a reading, its target's rows and a layer's alike (docs/02_discovery.md §2.9)."""
    column, _, value = where.partition("=")
    if column not in frame.columns:
        raise IngestionError("invalid_options", f"where {where}: no column {column!r}")
    text = frame[column].astype("string")
    counts = text.value_counts()
    number = pd.api.types.is_numeric_dtype(frame[column]) and not pd.api.types.is_bool_dtype(frame[column])  # as point_profile reads it
    if number or not 2 <= len(counts) <= GEO_MODE_MAX_LEVELS:
        raise IngestionError(
            "invalid_options", f"where {where}: {column!r} is not a category to split by (2–{GEO_MODE_MAX_LEVELS} values, not a number)"
        )
    if value not in counts.index:
        listed = ", ".join(f"{v} ({n})" for v, n in counts.items())
        raise IngestionError("invalid_options", f"where {where}: no row holds {value!r}; the values of {column}: {listed}")
    return frame[(text == value).fillna(False).to_numpy()].drop(columns=[column]).reset_index(drop=True)


def read_rows(path: Path, where: str | None = None) -> pd.DataFrame:
    """A stored file's rows as the levels of one upload read them (the shared parse), only ``where``'s when given."""
    frame = read_file(Path(path), shared=True)[0]
    return filter_rows(frame, where) if where else frame


def _export_frame(path: Path, where: str | None, resolution: int) -> pd.DataFrame:
    """The rows both exports read; a file that already holds a column ``table_rows`` adds is refused."""
    frame = read_rows(path, where)
    if taken := sorted(set(cell_column_names(resolution)) & set(frame.columns)):
        raise IngestionError("invalid_options", f"the file already holds the column(s) {', '.join(taken)} the export adds")
    return frame


def _export_points(frame: pd.DataFrame, locator: str, window: tuple[str, str | None, str, str] | None) -> tuple[np.ndarray, np.ndarray]:
    """The rows' points; with a span-aligned layer's ``window`` its events outside the span have none, as ``read_context``
    reads them."""
    lat, lon, _ = locate_points(frame, locator)
    return within_window(lat, lon, read_times(frame, window[0], window[1]), window) if window else (lat, lon)


def within_window(lat: np.ndarray, lon: np.ndarray, times: pd.Series, window: tuple[str, str | None, str, str]) -> tuple[np.ndarray, np.ndarray]:
    """The points of the events within ``window``'s span; the others (a time outside it or unread) have none."""
    inside = ((times >= pd.Timestamp(window[2])) & (times <= pd.Timestamp(window[3]))).to_numpy()
    return np.where(inside, lat, np.nan), np.where(inside, lon, np.nan)


def table_rows(
    path: Path, locator: str, where: str | None, window: tuple[str, str | None, str, str] | None, resolution: int
) -> tuple[bytes, dict[str, Any]]:
    """A stored file's rows as CSV with their cell columns last (``cell_columns``), and what was added. Read as the upload's levels read it (pandas' reading: a code with leading zeros that parsed as a number
    comes back as that number); a file that already holds one of the added columns is refused. ``window``: a span-aligned
    layer's, its events outside the span without a cell."""
    frame = _export_frame(path, where, resolution)
    lat, lon = _export_points(frame, locator, window)
    out = frame.assign(**cell_columns(lat, lon, resolution))
    return out.to_csv(index=False).encode("utf-8"), {"total": len(out), "resolution": resolution, "columns": cell_column_names(resolution)}


def zone_counts(
    path: Path,
    locator: str,
    where: str | None,
    window: tuple[str, str | None, str, str] | None,
    resolution: int,
    zones: list[tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    """How many rows of a stored file each drawn zone holds at ``resolution``, by cell (``drawn_zone_lists``: a row is in a
    zone when its cell is listed for it): per zone ``{cells, rows}``; ``unlocated`` the rows without a cell, in no zone;
    ``total`` and ``columns`` are ``table_rows``'s."""
    frame = _export_frame(path, where, resolution)
    per_cell = pd.Series(point_cells(*_export_points(frame, locator, window), resolution), dtype=object).value_counts()
    counts = {
        zone_id: {"cells": len(cells), "rows": int(per_cell.reindex(list(cells)).sum())}
        for zone_id, cells in drawn_zone_lists(zones, resolution).items()
    }
    table = {"total": len(frame), "resolution": resolution, "columns": cell_column_names(resolution)}
    return table | {"unlocated": int(per_cell.get("", 0)), "zones": counts}


TIME_AUTO = "auto"  # the time option that picks the column itself (resolve_time_column)
TIME_MIN_READ = 0.5  # a column time=auto picks: at least this share of the rows reads as a time


def resolve_time_column(frame: pd.DataFrame, check: Callable[[str], None] = lambda column: None) -> dict[str, Any]:
    """The time column ``time=auto`` picks (docs/02_discovery.md §2.10): of the columns whose values read as dates
    (``spatial._as_datetime``: by their values, never their names), those with at least ``TIME_MIN_READ`` of the rows
    read and that ``check`` accepts (it raises ``IngestionError`` for a column whose times cannot carry the series), the
    one with the most rows read, the earlier on a tie. ``{chosen, fits, read, refused}``: ``fits`` the columns that fit,
    best first, ``chosen`` the first of them (None without one), ``read`` each date column's share of the rows read,
    ``refused`` why a date column does not fit."""
    read: dict[str, float] = {}
    refused: dict[str, str] = {}
    for column in map(str, frame.columns):
        if (times := _as_datetime(frame[column])) is None:
            continue
        read[column] = round(int(times.notna().sum()) / max(len(frame), 1), 4)
        if read[column] < TIME_MIN_READ:
            refused[column] = f"{read[column]:.0%} of the rows read as times (TIME_MIN_READ {TIME_MIN_READ:.0%})"
            continue
        try:
            check(column)
        except IngestionError as exc:
            refused[column] = str(exc)
    fits = sorted((c for c in read if c not in refused), key=lambda c: -read[c])  # stable: the earlier column on a tie
    return {"chosen": fits[0] if fits else None, "fits": fits, "read": read, "refused": refused}


def read_times(frame: pd.DataFrame, column: str, tz: str | None = None) -> pd.Series:
    """A time column as UTC times, read in the one format that reads most of it (``spatial.parse_times``: the reading
    a geo level's cells count their days by too); a time without a zone is taken in ``tz``, UTC by default. A column the
    file lacks, a numeric one (no unit to read it in) or one with no value that reads as a time is ``invalid_options``."""
    if column not in frame.columns:
        raise IngestionError("invalid_options", f"time column '{column}' not in dataset")
    values = frame[column]
    if pd.api.types.is_numeric_dtype(values):
        raise IngestionError("invalid_options", f"time column '{column}' holds numbers: give its times as dates")
    times = parse_times(values)
    if times.isna().all():
        raise IngestionError("invalid_options", f"no value of time column '{column}' reads as a time")
    if tz:  # a time written without a zone is a wall time of tz: shift it from UTC to there; one with a zone keeps it
        zoned = values.astype("string").str.contains(ZONED, case=False, regex=True, na=False)  # a typed timestamp's text too
        # the autumn's repeated hour read as its first: either lies in the same day; the spring's missing one as the next
        local = times.dt.tz_localize(None).dt.tz_localize(tz, ambiguous=True, nonexistent="shift_forward").dt.tz_convert("UTC")
        times = times.where(zoned, local)
    return times


def load_dataset(
    path: Path,
    config: MinerConfig,
    *,
    filename: str | None = None,
    bins: str | None = None,
    categories: str | None = None,
    geo: str | None = None,
    strict: bool = True,
    locator: str | None = None,
    shared: bool = False,
    time: str | None = None,
    grid: str | None = None,
    tz: str | None = None,
    context: Sequence[tuple[Any, ...]] = (),  # (layer, path, locator[, window[, where]]) per layer: read_context's arguments
    context_ring: int | str | None = DEFAULT_RING,
    where: str | None = None,
    count_values: Sequence[str] = (),
    baseline: str | None = None,
) -> LoadedDataset:
    """``bins`` / ``categories`` = None -> the configured defaults, applied leniently (columns a
    dataset does not have are skipped); an explicit value is applied strictly. With ``strict`` False (the levels of one
    upload share their options) a geo level skips the file's own columns and the table level any column: a name in
    neither the file nor the cells still fails the geo levels. ``locator`` (the table level of a geo upload) leaves
    the columns it locates the points in out of the table. ``geo`` turns the
    point rows into a table of H3 cells first (§2.9); bands and categories then apply to that table. ``shared``: a level
    of an upload, reading the parse its levels share (``read_file``). ``time`` names a time column: read apart
    (``read_times``) and left out of the table, binned later by ``grid`` (``parse_grid``; ``auto``, the default, is
    ``resolve_grid`` of the span of the rows the series are of — a geo level's located points, a table's every row —,
    a unit the commit may coarsen for the admitted insights; §2.10) in the calendar of ``tz`` (``parse_tz``; UTC by
    default, and the zone of a time written without one) — discovery never sees it. ``context``: ``(layer, path,
    locator[, window])`` per context layer — another type's points, read apart (``read_context``; ``window`` keeps its
    events within a span) and counted into the cells as one
    forced band each over the disk of ``context_ring`` rings around a cell (``parse_ring``; §2.9); it needs ``geo``.
    ``where``: the rows holding one value of one column (``filter_rows``), its own reading of the file (§2.9).
    ``count_values``: ``column=value`` each, counted per cell (``count_<column>_<value>``; geo only, §2.9); ``baseline``
    ``zone`` reads every cell metric against its parent cell's median (``parse_baseline``; geo only, §2.9)."""
    path = Path(path)
    if not path.is_file():
        raise IngestionError("unsupported_file", f"File not found: {path}")
    bin_spec = parse_bins(bins if bins is not None else config.bin_columns)
    cat_spec = parse_columns(categories if categories is not None else config.categorical_columns)
    try:
        geo_spec = parse_geo(geo, config.geo_resolution) if geo else None
    except SpatialError as exc:
        raise IngestionError("invalid_options", str(exc)) from exc
    if context and not geo_spec:
        raise IngestionError("invalid_options", "context layers need the geo option: they are counted into its cells")
    ring = parse_ring(context_ring)
    where, baseline = parse_where(where), parse_baseline(baseline)
    layers = [read_context(*layer) for layer in context]
    frame, digest = read_file(path, shared=shared)
    frame = filter_rows(frame, where) if where else frame
    if frame.shape[1] < 2:
        raise IngestionError("invalid_schema", "Need at least one categorical and one numeric column")
    if len(frame) < config.min_rows:
        raise IngestionError("invalid_schema", f"Only {len(frame)} rows (MIN_ROWS={config.min_rows})")
    warnings = []
    spatial = None
    left_out = []
    times = None
    option = None
    if time:
        tz = parse_tz(tz)
        times = read_times(frame, time, tz)
        option = parse_grid(grid)  # auto names the dataset: its unit is fitted after admission (temporal.fit_grid)
        if not geo_spec:  # a geo level's cells count its days as they would without a time option: time adds, never removes
            frame = frame.drop(columns=[time])
        if unread := int(times.isna().sum()):
            warnings.append(f"{unread} rows without a readable time: mined, outside every time bin")
    if locator and not geo_spec:
        try:
            left_out = locate_points(frame, locator)[2]
        except SpatialError as exc:
            raise IngestionError("invalid_options", str(exc)) from exc
        frame = frame.drop(columns=left_out)
        warnings.append(f"point columns {left_out} left out of the table level")
    tolerated = set() if strict else set(frame.columns) if geo_spec else set(cat_spec) | set(bin_spec)
    point_values = None
    if geo_spec:
        points = frame
        key = (digest.hexdigest(), geo_spec[0], where) if shared else None  # the levels of one reading: one point profile
        frame, spatial, geo_warnings = _to_cells(frame, geo_spec, config, key, [source for source, _ in layers], ring, count_values, baseline)
        warnings += geo_warnings
        if times is not None:  # the series of a geo pattern read its points (docs/02_discovery.md §2.10)
            point_values = points.select_dtypes(include=[np.number]).drop(columns=spatial.location.split(","), errors="ignore")
            if spatial.baseline != "zone":  # and each point's type: a zoned share or count is a residual, no point's
                point_values = pd.concat([point_values, point_types(points, spatial.levels)], axis=1)
    # auto's unit from the rows the series are of: a geo level's located points, a table's every row (§2.10)
    if times is not None and option is not None:
        grid = resolve_grid(times if spatial is None else times[spatial.point_cell >= 0], option)
    cats, missing_cats = select_present(cat_spec, frame, explicit=categories is not None, option="Categorical", tolerated=tolerated)
    frame = apply_categories(frame, cats)
    bin_cols, missing_bins = select_present(list(bin_spec), frame, explicit=bins is not None, option="Bin", tolerated=tolerated)
    present_bins = {c: bin_spec[c] for c in bin_cols}
    frame, derived = apply_bins(frame, present_bins)
    if missing_cats or missing_bins:
        warnings.append(f"column options not in this dataset (skipped): {missing_cats + missing_bins}")
    if not any(pd.api.types.is_numeric_dtype(frame[c]) for c in frame.columns):
        raise IngestionError("no_numeric_targets", "Dataset has no numeric columns to analyse")
    empty = [c for c in frame.columns if frame[c].isna().all()]
    if empty:
        warnings.append(f"all-null columns ignored by profiling: {empty}")
    return LoadedDataset(
        frame=frame,
        dataset_id=dataset_fingerprint(
            digest,
            present_bins,
            cats,
            geo=_geo_text(geo_spec),
            left_out=left_out,
            time=f"{time}:{option}" + (f":{tz}" if tz else "") if time else None,
            context=[fingerprint for _, fingerprint in layers],
            context_ring=ring,
            where=where,
            counts=count_values if geo_spec else (),
            weights=config.weight_by_events and spatial is not None and any(c.startswith("share_") for c in frame.columns),  # only where they apply
            baseline=baseline if geo_spec else None,
        ),
        filename=filename or path.name,
        bins=present_bins,
        categories=cats,
        derived_columns=derived,
        warnings=warnings,
        geo=_geo_text(geo_spec),
        spatial=spatial,
        points=",".join(left_out) or None,
        time=times,
        grid=grid if time else None,
        tz=tz if time else None,
        point_values=point_values,
    )


def auto_levels(path: Path, locator: str, config: MinerConfig, region_levels: tuple[int, ...], where: str | None = None) -> dict[str, Any]:
    """``select_levels`` for the points of a stored file (the ``@auto`` resolution of an upload) — ``where``'s rows
    when given —, its parse kept for the levels (``read_rows``)."""
    try:
        lat, lon, _ = locate_points(read_rows(path, where), locator)
        return select_levels(lat, lon, region_levels, min_rows=config.min_rows, min_cell_points=config.min_cell_points)
    except SpatialError as exc:
        raise IngestionError("invalid_options", str(exc)) from exc


def _geo_text(spec: tuple[str, int] | None) -> str | None:
    return f"{spec[0]}@{spec[1]}" if spec else None


def point_types(points: pd.DataFrame, levels: Mapping[str, tuple[str, str]]) -> pd.DataFrame:
    """Each point's type as one indicator per share or per-type counter of the cells (``SpatialContext.levels``: metric ->
    its column and value), named by the metric: 1 where the point's value is that value, 0 elsewhere — the series of a
    count or a share reads its points by them (docs/02_discovery.md §2.10)."""
    return pd.DataFrame(
        {m: points[col].astype("string").eq(value).fillna(False).astype(float).to_numpy() for m, (col, value) in levels.items() if col in points},
        index=points.index,
    )


def read_context(
    name: str, path: Path, locator: str, window: tuple[str, str | None, str, str] | None = None, where: str | None = None
) -> tuple[ContextSource, str]:
    """A context layer's points -> (them, its fingerprint part ``<layer>:<sha12>:<locator>``); a file without a point
    is refused. Read once for the levels of an upload (kept by the file's stamp, as ``read_file`` keeps the target's;
    a file changed since reads anew), never through the shared parse: that holds the upload's own file. ``window``
    ``(time column, its zone, first, last)`` keeps the events within the span (``align=span``, a time outside it or
    unread is no event of it) and names the span in the part: ``…:<time>@<first>..<last>``; ``where`` reads the
    layer's rows that hold one value (``filter_rows``, the target's filter) and ends the part ``…:<column>=<value>``."""
    path = Path(path)
    try:
        st = path.stat()
    except OSError as exc:  # removed meanwhile: as a missing source
        raise IngestionError("unsupported_file", f"context layer {name!r}: file not found: {path}") from exc
    try:
        lat, lon, sha, times = _context_points(str(path), locator, *(window or (None, None))[:2], where, st.st_mtime_ns, st.st_size)
    except (SpatialError, IngestionError) as exc:
        raise IngestionError("invalid_options", f"context layer {name!r}: {exc}") from exc
    if window:
        lat, lon = within_window(lat, lon, times, window)
    if not (np.isfinite(lat) & np.isfinite(lon)).any():
        inside = f"no event of it falls within {window[2]}..{window[3]}" if window else f"No valid point in {path.name}"
        raise IngestionError("invalid_options", f"context layer {name!r}: {inside}")
    window_part = f":{window[0]}@{window[2]}..{window[3]}" if window else ""
    key = f"{sha[:12]}:{locator}{window_part}" + (f":{where}" if where else "")
    return ContextSource(name, lat, lon, key), f"{name}:{key}"


@functools.lru_cache(maxsize=4)  # ponytail: the layers of the upload running now (at most two); keyed by the file's stamp
def _context_points(
    path: str, locator: str, time: str | None, tz: str | None, where: str | None, *_stamp: int
) -> tuple[np.ndarray, np.ndarray, str, pd.Series | None]:
    frame, digest = read_file(Path(path))
    frame = filter_rows(frame, where) if where else frame
    lat, lon, _ = locate_points(frame, locator)
    return lat, lon, digest.hexdigest(), read_times(frame, time, tz) if time else None


def _to_cells(
    frame: pd.DataFrame,
    spec: tuple[str, int],
    config: MinerConfig,
    profile_key: object = None,
    context: Sequence[ContextSource] = (),
    context_ring: int = DEFAULT_RING,
    count_values: Sequence[str] = (),
    baseline: str | None = None,
) -> tuple[pd.DataFrame, SpatialContext, list[str]]:
    """Point rows -> H3 cell rows; the neighbourhood lags become quartile-band dimensions. ``profile_key``: the levels of
    one upload profile its point columns once (``spatial.point_profile``); ``context``: the layers counted into the cells,
    each over the disk of ``context_ring`` rings; ``count_values`` the values counted per cell; ``baseline`` ``zone``
    the metrics read against their parent cell's median."""
    try:
        cells, ctx, warnings = build_cells(
            frame,
            *spec,
            min_cell_points=config.min_cell_points,
            profile_key=profile_key,
            context=context,
            context_ring=context_ring,
            count_values=count_values,
            baseline=baseline,
        )
    except SpatialError as exc:
        raise IngestionError("invalid_options", str(exc)) from exc
    if len(cells) < config.min_rows:
        raise IngestionError("invalid_schema", f"Only {len(cells)} H3 cells at resolution {spec[1]} (MIN_ROWS={config.min_rows})")
    cells, _ = apply_bins(cells, {c: 4 for c in ctx.lag_columns})
    return cells, ctx, warnings
