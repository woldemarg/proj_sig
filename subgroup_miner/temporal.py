"""Time in one upload (docs/02_discovery.md §2.10): the calendar grid of its time column and the dynamics of each
admitted insight over it.

Discovery never sees time: ``load_dataset(time=)`` keeps the column apart and the search runs once over every row.
After admission an ``auto`` grid is fitted to the insights (``fit_grid``), each insight's covered rows are binned by the
grid (``calendar_bins``) and every metric it shifts gets a series of robust z against its bin's population
(``annotate``). ``dynamics`` smooths a series (``rts_smooth``: a local-level Kalman filter and its Rauch–Tung–Striebel
pass, each bin's sampling noise its measurement noise), keeps the extrema a deterministic gate passes
(``detect_events``), names the trend and the core — the shortest run of bins holding most of the insight's rows
(``core_span``); ``carriers`` names the condition inside an insight that carries an event, ``echoes`` the events a
broader insight has too. The calendar above a bin — its week, month, quarter — is ``parent_period``'s. All functions are pure.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import norm

import subgroup_miner.vendor.eda.main_upd as eda
from insight_contracts import TIME_GRIDS, EdgeType
from subgroup_miner.config import MinerConfig
from subgroup_miner.discovery import _MEDIAN_SE_FACTOR
from subgroup_miner.ingestion import GRID_FREQ, IngestionError, read_times, resolve_grid
from subgroup_miner.spatial import _as_datetime

RISING, FALLING, FLAT, SPIKE = "rising", "falling", "flat", "spike"
PEAKED_AT, DROPPED_AT = EdgeType.PEAKED_AT.value, EdgeType.DROPPED_AT.value
TIME_CORE_SHARE = 0.8  # the share of a pattern's timed rows its core holds: the twin of spatial.GEO_FOOTPRINT_SHARE


def period_label(period: pd.Period, grid: str) -> str:
    """A bin's calendar name: ``2026-08-14``, ``2026-W35`` (ISO year and week), ``2026-08``, ``2026-Q3``."""
    if grid == "week":
        year, week, _ = period.start_time.isocalendar()
        return f"{year}-W{week:02d}"
    if grid == "quarter":
        return f"{period.year}-Q{period.quarter}"
    return str(period.strftime("%Y-%m-%d" if grid == "day" else "%Y-%m"))


def _period(label: str, grid: str) -> pd.Period:
    """The period a bin's calendar name (``period_label``'s) names."""
    if grid == "week":
        year, week = (int(x) for x in label.split("-W"))
        return pd.Period(pd.Timestamp(date.fromisocalendar(year, week, 1)), freq=GRID_FREQ[grid])
    if grid == "quarter":
        year, quarter = (int(x) for x in label.split("-Q"))
        return pd.Period(year=year, quarter=quarter, freq=GRID_FREQ[grid])
    return pd.Period(label, freq=GRID_FREQ[grid])


def _localised(wall: pd.Timestamp, tz: str | None) -> str:
    """A wall time of the calendar of ``tz`` (UTC by default), written with that zone's offset."""
    return str(wall.tz_localize(tz or "UTC", ambiguous=True, nonexistent="shift_forward").isoformat())


def period_bounds(label: str, grid: str, tz: str | None = None) -> tuple[str, str]:
    """A period's half-open bounds on the calendar of ``tz``, written as ``calendar_bins`` writes a bin's."""
    p = _period(label, grid)
    return _localised(p.start_time, tz), _localised((p + 1).start_time, tz)


def parent_period(label: str, grid: str) -> tuple[str, str] | None:
    """The period above a bin's, ``(grid, label)``, one chain day → week → month → quarter: a day's ISO week, a week's
    month — the one holding most of its days, its Thursday's, as ISO 8601 gives a week its year —, a month's quarter;
    None above a quarter. A day's month is so its week's: 2031-03-31, a Monday, lies in 2031-W14 and with it in 2031-04."""
    if grid == "quarter":
        return None
    up = TIME_GRIDS[TIME_GRIDS.index(grid) + 1]
    anchor = _period(label, grid).start_time + pd.Timedelta(days=3 if grid == "week" else 0)
    return up, period_label(pd.Period(anchor, freq=GRID_FREQ[up]), up)


def check_time(times: pd.Series, column: str, grid: str, min_bins: int, max_bins: int, rows: str = "", tz: str | None = None) -> None:
    """A time column spans at most ``max_bins`` bins of ``grid`` (``TEMPORAL_MAX_BINS``) and gives at least ``min_bins``
    measurable ones (``TEMPORAL_MIN_BINS``, never fewer than one) — bins holding rows and covered at least half by the
    span —, else ``invalid_options``: at upload over the file's rows, before a batch exists, and at VALIDATING over the
    rows its series will be of (``series_times``; ``rows`` names them)."""
    bins = calendar_bins(times, grid, max_bins, tz)[1]
    if (filled := sum(b["rows"] > 0 and b["covered"] >= 0.5 for b in bins)) < max(min_bins, 1):
        raise IngestionError(
            "invalid_options",
            f"time column '{column}'{rows}: {filled} {grid} bins measurable (rows, and half their days in the span; TEMPORAL_MIN_BINS={min_bins})",
        )


TIME_MIN_READ = 0.5  # a column time=auto picks: at least this share of the rows reads as a time


def resolve_time_column(
    rows: pd.DataFrame,
    tz: str | None = None,
    series: Sequence[np.ndarray | None] = (),
    grid: str = "auto",
    bounds: tuple[int, int] = (1, 0),
    taken: Collection[str] = (),
) -> dict[str, Any]:
    """The time column ``time=auto`` picks from ``rows`` (docs/02_discovery.md §2.10): a column the upload names for no
    other role (``taken``) whose values read as dates (``spatial._as_datetime``, never its name), with at least
    ``TIME_MIN_READ`` of the rows read and more than one instant, whose times — read once, as ``read_times`` reads them
    at VALIDATING — carry a series of ``grid`` over each of ``series`` (``check_time`` within ``bounds``, the
    (``TEMPORAL_MIN_BINS``, ``TEMPORAL_MAX_BINS``) pair): the rows each level's series will be of, a mask or None for
    every row; none for a layer, which has no series. Of those, the most rows read, the earlier column on a tie.
    ``{chosen, fits, read, refused}``: ``fits`` the columns that fit, best first, ``chosen`` the first (None without
    one), ``read`` each date column's share of rows read, ``refused`` why a date column does not fit."""

    def fault(column: str, count: int) -> str | None:
        if column in taken:
            return "named for another role (categories or bins)"
        if count < TIME_MIN_READ * max(len(rows), 1):  # an empty table reads none
            return f"{count:,} of {len(rows):,} rows read as times (TIME_MIN_READ {TIME_MIN_READ:.0%})"
        times = read_times(rows, column, tz)
        if times.min() == times.max():
            return "one instant: no period"
        try:
            for mask in series:
                over = times if mask is None else times[mask]
                check_time(over, column, resolve_grid(over, grid), *bounds, tz=tz)
        except IngestionError as exc:
            return str(exc)
        return None

    counts: dict[str, int] = {}  # the rows read: what the choice is made on (a share rounded for the record ties columns a row apart)
    refused: dict[str, str] = {}
    for column in map(str, rows.columns):
        if (parsed := _as_datetime(rows[column])) is None:
            continue
        counts[column] = int(parsed.notna().sum())
        if why := fault(column, counts[column]):
            refused[column] = why
    fits = sorted((c for c in counts if c not in refused), key=lambda c: -counts[c])  # stable: the earlier column on a tie
    read = {c: round(n / max(len(rows), 1), 4) for c, n in counts.items()}
    return {"chosen": fits[0] if fits else None, "fits": fits, "read": read, "refused": refused}


def calendar_bins(times: pd.Series, grid: str, max_bins: int | None = None, tz: str | None = None) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Each row's bin (-1 for a row without a time) and the bins from the first time's period to the last's, empty ones
    included, each ``{period, t_start, t_end, rows, covered, partial}`` (half-open; the calendar of ``tz``, UTC by
    default, its bounds written with that zone's offset). ``covered``: the share of the
    bin's days the upload's times span (1 but for its first and last bin); ``partial``: under 1. More bins than
    ``max_bins`` is ``invalid_options``, before any is built: one placeholder date (``9999-12-31``) would make hundreds
    of thousands."""
    known = times.notna().to_numpy()
    if not known.any():  # no time reads: no bin (the upload's check refuses it)
        return np.full(len(times), -1, dtype=np.int64), []
    naive = times[known].dt.tz_convert(tz or "UTC").dt.tz_localize(None)  # the wall times of the calendar
    periods = naive.dt.to_period(GRID_FREQ[grid])
    first, last = periods.min(), periods.max()
    if max_bins and (count := last.ordinal - first.ordinal + 1) > max_bins:
        raise IngestionError("invalid_options", f"the time column spans {count} {grid} bins, from {first} to {last} (TEMPORAL_MAX_BINS={max_bins})")
    span = pd.period_range(first, last, freq=GRID_FREQ[grid])
    codes = np.full(len(times), -1, dtype=np.int64)
    codes[known] = periods.array.asi8 - first.ordinal
    rows = np.bincount(codes[known], minlength=len(span))
    lo, hi = naive.min().normalize(), naive.max().normalize() + pd.Timedelta(days=1)  # the days the upload spans
    bins = []
    for i, p in enumerate(span):
        start, end = p.start_time, (p + 1).start_time
        covered = (min(end, hi) - max(start, lo)) / (end - start)
        bins.append(
            {
                "period": period_label(p, grid),
                "t_start": _localised(start, tz),
                "t_end": _localised(end, tz),
                "rows": int(rows[i]),
                "covered": round(float(covered), 3),
                "partial": bool(covered < 1),
            }
        )
    return codes, bins


def fit_grid(times: pd.Series, grid: str, covers: Mapping[str, np.ndarray], min_rows: int, min_bins: int, tz: str | None = None) -> str:
    """``auto``'s unit once the insights are admitted: ``grid`` (``resolve_grid``'s, which weighs the upload's rows, not
    an insight's — 3 % of 20,000 rows over 35 weeks is 17 a week, under ``min_rows``) or the first coarser unit at which
    the median insight is measurable in at least half the bins its span covers by half — ``min_rows`` of its rows there
    and as many of the rest (``annotate``'s floor). A unit with fewer than ``min_bins`` bins holding rows and covered by
    half (``check_time``'s) is never taken: with none fit, the coarsest one that has them. ``covers``: pattern id → its
    rows (positions in ``times``)."""
    fit = grid
    for unit in TIME_GRIDS[TIME_GRIDS.index(grid) :]:
        codes, bins = calendar_bins(times, unit, tz=tz)
        whole, rows = np.array([b["covered"] >= 0.5 for b in bins]), np.array([b["rows"] for b in bins])
        if (whole & (rows > 0)).sum() < max(min_bins, 1):
            break
        fit = unit
        own = [np.bincount(c[c >= 0], minlength=len(bins)) for c in (codes[r] for r in covers.values())]
        if np.median([(whole & (o >= min_rows) & (rows - o >= min_rows)).sum() / whole.sum() for o in own]) >= 0.5:
            break
    return fit


def reference_scale(frame: pd.DataFrame) -> dict[str, float | None]:
    """Each numeric column's robust scale over the whole upload, s_ref = MAD / 0.6745 (the EDA's MAD, with its fallback):
    the unit of every series. None for a constant column."""
    out: dict[str, float | None] = {}
    for name in frame.select_dtypes(include=[np.number]).columns:
        mad = eda.calculate_mad(frame[name].dropna())
        out[str(name)] = mad / 0.6745 if mad > 0 else None
    return out


def _by_bin(codes: np.ndarray, values: np.ndarray, count: int) -> list[np.ndarray]:
    """The finite values of each bin, in bin order (rows without a time left out)."""
    keep = (codes >= 0) & np.isfinite(values)
    c, v = codes[keep], values[keep]
    order = np.argsort(c, kind="stable")
    return np.split(v[order], np.searchsorted(c[order], np.arange(1, count)))


def _level(values: np.ndarray, tied: bool, fallback: float) -> tuple[float, float]:
    """A bin's level and its standard error: the mean and s / √n for a tie-heavy metric, else the median and
    1.2533 · 1.4826 · MAD / √n; ``fallback`` (the upload's s or MAD) stands in for a bin's 0 — never a zero error."""
    n = math.sqrt(len(values))
    if tied:
        return float(np.mean(values)), (float(np.std(values)) or fallback) / n
    med = float(np.median(values))
    return med, _MEDIAN_SE_FACTOR * (float(np.median(np.abs(values - med))) or fallback) / n


def _population(frame: pd.DataFrame, metric: str, scale: float, tie_share: float) -> tuple[np.ndarray, bool, float]:
    """A metric's values over the upload, whether ``tie_share`` of them is one value (a lump: levels are means) and the
    spread that stands in for a bin's zero (``_level``)."""
    values = frame[metric].to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    tied = bool(np.unique(finite, return_counts=True)[1].max() >= tie_share * len(finite))  # one value that often: a lump
    return values, tied, (float(np.std(finite)) if tied else scale * 0.6745) or scale


def annotate(
    frame: pd.DataFrame,
    codes: np.ndarray,
    bins: Sequence[Mapping[str, Any]],
    covers: Mapping[str, np.ndarray],
    metrics: Mapping[str, Sequence[str]],
    scale: Mapping[str, float | None],
    min_rows: int,
    tie_share: float,
) -> dict[str, dict[str, Any]]:
    """Each admitted insight's series over the grid. ``covers``: pattern id → its rows (positions in ``frame``);
    ``metrics``: pattern id → the metrics it shifts; ``scale``: ``reference_scale`` of the upload. Per pattern
    ``{rows: [its rows in each bin], untimed: its rows without a time, series: {metric: [{z, n, se} | None, …]}}``;
    ``sum(rows) + untimed`` is its support. Per bin t of a metric k, S the insight's rows in the bin and R the rest of
    the bin's rows (an insight that is most of its bin would otherwise move its own reference):

        z = (c_S(t) − c_R(t)) / s_ref        se = sqrt(SE_S² + SE_R²) / s_ref

    c and SE are a bin's level and its standard error (``_level``): the median's, or, for a metric ``tie_share`` of whose
    values are one value (a discrete one, whose median jumps between the values it takes), the mean's. A bin holding
    fewer than ``min_rows`` rows of the upload, of the insight or of the rest, or covering less than half its period
    (the upload's first or last bin), is None — never a z on an unstable level. A metric without a scale has no series."""
    min_rows = max(min_rows, 1)  # a bin needs a value to have a level
    scales = {m: s for ms in metrics.values() for m in ms if (s := scale.get(m))}
    population = {m: _population(frame, m, s, tie_share) for m, s in scales.items()}
    sparse = [b["rows"] < min_rows or b["covered"] < 0.5 for b in bins]
    out = {}
    for pid, rows in covers.items():
        own, rest = codes[rows], codes.copy()
        rest[rows] = -1  # the bin's rows outside the insight
        series = {}
        for metric in metrics[pid]:
            if metric not in population:
                continue
            values, tied, fallback = population[metric]
            entries: list[dict[str, float] | None] = []
            for t, (sub, ref) in enumerate(zip(_by_bin(own, values[rows], len(bins)), _by_bin(rest, values, len(bins)))):
                if sparse[t] or len(sub) < min_rows or len(ref) < min_rows:
                    entries.append(None)
                    continue
                (c_s, se_s), (c_r, se_r) = _level(sub, tied, fallback), _level(ref, tied, fallback)
                entries.append({"z": (c_s - c_r) / scales[metric], "n": len(sub), "se": math.hypot(se_s, se_r) / scales[metric]})
            series[metric] = entries
        timed = own[own >= 0]
        out[pid] = {"rows": np.bincount(timed, minlength=len(bins)).tolist(), "untimed": int((own < 0).sum()), "series": series}
    return out


def count_scale(counts: np.ndarray) -> float | None:
    """The unit of a count's series: the robust spread of ``log(1 + n)`` over the cells (MAD / 0.6745, the standard
    deviation where more than half of the cells tie); None for a constant count."""
    logged = np.log1p(np.asarray(counts, dtype=float))
    mad = float(np.median(np.abs(logged - np.median(logged))))
    return mad / 0.6745 if mad > 0 else float(np.std(logged)) or None


def annotate_counts(
    codes: np.ndarray,
    bins: Sequence[Mapping[str, Any]],
    covers: Mapping[str, np.ndarray],
    cells: Mapping[str, int],
    total_cells: int,
    metrics: Mapping[str, Sequence[str]],
    types: Mapping[str, np.ndarray],
    scale: Mapping[str, float | None],
    min_rows: int,
) -> dict[str, dict[str, list[dict[str, float] | None]]]:
    """Each geo pattern's counts over the grid (``points``, ``count_<column>_<value>``): per bin t, its events of the type
    per cell against the rest of the map's per cell, as a log rate ratio in the count's unit (``count_scale``),

        z = [ln((N_S(t) + ½) / k_S) − ln((N_R(t) + ½) / k_R)] / s        se = √(1 / (N_S + ½) + 1 / (N_R + ½)) / s

    N the points of the type in the bin (``types``: each point's indicator, ``points`` every point), k the cells; the
    ratio cancels the season and a part-covered bin, the ½ keeps a bin with none of the type measured (a fall to zero is
    an event, not a gap). A bin covering less than half its period or holding fewer than ``min_rows`` of the pattern's
    points of any type is None. ``covers``: pattern -> its points; ``cells``: pattern -> its cell count."""
    sparse = [b["rows"] < min_rows or b["covered"] < 0.5 for b in bins]
    every, timed_all = np.ones(len(codes)), codes >= 0
    kinds = {m: every if m == "points" else types.get(m) for ms in metrics.values() for m in ms}
    totals = {m: np.bincount(codes[timed_all], weights=w[timed_all], minlength=len(bins)) for m, w in kinds.items() if w is not None}
    out: dict[str, dict[str, list[dict[str, float] | None]]] = {}
    for pid, rows in covers.items():
        k_s, own = cells[pid], codes[rows]
        k_r = max(total_cells - k_s, 1)
        timed = own >= 0
        events = np.bincount(own[timed], minlength=len(bins))
        for metric in metrics[pid]:
            indicator, s_ref = kinds.get(metric), scale.get(metric)
            if indicator is None or not s_ref:  # a share or a median: annotate's
                continue
            n_all = totals[metric]
            n_s = np.bincount(own[timed], weights=indicator[rows][timed], minlength=len(bins))
            entries: list[dict[str, float] | None] = []
            for t in range(len(bins)):
                if sparse[t] or events[t] < min_rows:
                    entries.append(None)
                    continue
                s, r = n_s[t] + 0.5, n_all[t] - n_s[t] + 0.5
                entries.append(
                    {
                        "z": (math.log(s / k_s) - math.log(r / k_r)) / s_ref,
                        "n": int(events[t]),
                        "se": math.sqrt(1 / s + 1 / r) / s_ref,
                    }
                )
            out.setdefault(pid, {})[metric] = entries
    return out


def extent_points(point_cell: np.ndarray, covers: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each geo pattern's points: those whose cell (``point_cell``, the point → cell row map the geo ingest stored) is one
    of the cell rows it covers — never a point placed again."""
    return {pid: np.flatnonzero(np.isin(point_cell, rows)) for pid, rows in covers.items()}


def rts_smooth(y: Sequence[float | None], r: Sequence[float | None], q: float) -> tuple[list[float | None], list[float | None]]:
    """The local-level model x_t = x_{t−1} + w (Var w = ``q``), y_t = x_t + v (Var v = ``r[t]``) over the bins from the first
    measured one to the last: a Kalman filter (x₀ = y₀, P₀ = R₀; a missing bin, None, only predicts: P += Q) and the
    Rauch–Tung–Striebel pass back. Returns the smoothed level x̂ and its variance P̂; None outside the measured span."""
    measured = [t for t, v in enumerate(y) if v is not None]
    xs: list[float | None] = [None] * len(y)
    ps: list[float | None] = [None] * len(y)
    if not measured:
        return xs, ps
    lo, hi = measured[0], measured[-1]
    xf, pf, xp, pp = {}, {}, {}, {}
    y_lo, r_lo = y[lo], r[lo]
    assert y_lo is not None and r_lo is not None  # a measured bin carries its variance
    xf[lo], pf[lo] = float(y_lo), float(r_lo)
    for t in range(lo + 1, hi + 1):
        xp[t], pp[t] = xf[t - 1], pf[t - 1] + q
        y_t, r_t = y[t], r[t]
        if y_t is None:
            xf[t], pf[t] = xp[t], pp[t]
        else:
            assert r_t is not None
            gain = pp[t] / (pp[t] + r_t)
            xf[t], pf[t] = xp[t] + gain * (y_t - xp[t]), (1 - gain) * pp[t]
    x_next, p_next = xs[hi], ps[hi] = xf[hi], pf[hi]
    for t in range(hi - 1, lo - 1, -1):
        c = pf[t] / pp[t + 1]
        xs[t] = x_next = xf[t] + c * (x_next - xp[t + 1])
        ps[t] = p_next = pf[t] + c * c * (p_next - pp[t + 1])
    return xs, ps


def detect_events(x: Sequence[float | None], p: Sequence[float | None], measured: Sequence[int], alpha: float, excess: float) -> list[dict[str, Any]]:
    """The extrema of the smoothed level that pass the gate, over the measured bins. A peak (a dip: the same on −x̂) is
    a local maximum, a plateau's middle for several equal bins; the first and the last measured bin never are — what
    follows them is unknown, so a monotone series has no event. Its prominence is topographic (``find_peaks``): on each
    side the base is the lowest bin before a higher one (or the series' end), and it is an event when both sides clear

        x̂_t − x̂_base ≥ max(excess, k · sqrt(P̂_t + P̂_base)),   k = Φ⁻¹(1 − alpha / (T(T − 1))),  T the measured bins

    so a hump of several bins is one event at its top. The base is chosen after looking, so the family is every pair of
    bins, T(T − 1)/2, two-sided. Each: ``{bin, kind (PEAKED_AT | DROPPED_AT), z_smoothed, prominence (the smaller side),
    p (the weaker side's, × T(T − 1), capped at 1)}``."""
    count = len(measured)
    if count < 3:
        return []
    k = float(norm.isf(alpha / (count * (count - 1))))
    level, var = np.array([x[t] for t in measured]), np.array([p[t] for t in measured])
    events = []
    for sign, kind in ((1.0, PEAKED_AT), (-1.0, DROPPED_AT)):
        peaks, props = find_peaks(sign * level, prominence=excess)
        for j, *bases in zip(peaks, props["left_bases"], props["right_bases"]):
            sides = [(sign * (level[j] - level[b]), var[j] + var[b]) for b in bases]
            if all(d >= k * math.sqrt(v) for d, v in sides):
                events.append(
                    {
                        "bin": measured[j],
                        "kind": kind,
                        "z_smoothed": float(level[j]),
                        "prominence": float(min(d for d, _ in sides)),
                        "p": float(min(1.0, count * (count - 1) * max(norm.sf(d / math.sqrt(v)) for d, v in sides))),
                    }
                )
    return sorted(events, key=lambda e: e["bin"])


def trend(x: Sequence[float | None], p: Sequence[float | None], measured: Sequence[int], alpha: float, excess: float, events: bool) -> str:
    """``rising`` / ``falling``: the smoothed level moved from the first measured bin to the last by at least ``excess``,
    significantly at ``alpha`` against sqrt(P̂_first + P̂_last) — a dip that recovers or a hump that falls back moved
    nowhere; else ``spike`` when the series has events, ``flat`` otherwise."""
    first, last = measured[0], measured[-1]
    x_first, x_last, p_first, p_last = x[first], x[last], p[first], p[last]
    assert x_first is not None and x_last is not None and p_first is not None and p_last is not None  # measured bins are smoothed
    change = x_last - x_first
    if first != last and abs(change) >= excess and abs(change) >= norm.isf(alpha / 2) * math.sqrt(p_first + p_last):
        return RISING if change > 0 else FALLING
    return SPIKE if events else FLAT


def core_span(rows: Sequence[int], share: float = TIME_CORE_SHARE) -> tuple[int, int] | None:
    """The bins a pattern's core spans, ``(first, last)``: the shortest run of consecutive bins holding ``share`` of its
    timed rows (``rows``: its rows in each bin) — where it lives in time, as a geo pattern's footprint is where on the
    map —, the earliest of equal length; None without a timed row."""
    total = sum(rows)
    if not total:
        return None
    best = None
    for lo in range(len(rows)):  # ponytail: O(n²) over at most TEMPORAL_MAX_BINS bins; two pointers if it ever shows
        held = 0
        for hi in range(lo, len(rows)):
            held += rows[hi]
            if held >= share * total - 1e-9:
                if best is None or hi - lo < best[1] - best[0]:
                    best = (lo, hi)
                break
    return best


def dynamics(entry: Mapping[str, Any], bins: Sequence[Mapping[str, Any]], metrics: Sequence[str], config: MinerConfig) -> dict[str, Any]:
    """A pattern's trajectory from its ``annotate`` entry: per metric the measured series and the smoothed level, and the
    events of every metric. Its ``metric`` is the first of ``metrics`` (the insight's target, then its shifts) with a
    measured bin — a geo pattern's active days, late share or lag, or a zoned share or count, has no series —, and of it the trend, the current level (x̂ of its
    last measured bin), the measured bins and the gaps (runs of bins without a measurement, by period). Its ``core``
    (``core_span`` of its rows): the first and last period and bound, the share of its timed rows held, the bins
    spanned and their indices; None without a timed row. Its ``bins``: each bin's bounds, which the readers of a series
    or an event index by bin — no reader turns a period's name back into dates."""
    th = config.thresholds
    series, smoothed, events = {}, {}, []
    measured_in = {m: [t for t, e in enumerate(entry["series"][m]) if e] for m in entry["series"]}
    primary = next((m for m in metrics if measured_in.get(m)), metrics[0])
    out: dict[str, Any] = {"metric": primary, "trend": FLAT, "current": None, "bins_measured": 0, "of": len(bins), "gaps": []}
    out["bins"] = [[b["t_start"], b["t_end"]] for b in bins]
    rows = entry.get("rows", [])
    core = core_span(rows)
    out["core"] = (
        {
            "start": bins[core[0]]["period"],
            "end": bins[core[1]]["period"],
            "t_start": bins[core[0]]["t_start"],
            "t_end": bins[core[1]]["t_end"],
            "share": round(sum(rows[core[0] : core[1] + 1]) / sum(rows), 3),
            "bins": core[1] - core[0] + 1,
            "first": core[0],
            "last": core[1],
        }
        if core
        else None
    )
    for metric, entries in entry["series"].items():
        y = [e["z"] if e else None for e in entries]
        x, p = rts_smooth(y, [e["se"] ** 2 if e else None for e in entries], config.temporal_process_noise)
        measured = measured_in[metric]
        found = detect_events(x, p, measured, config.temporal_event_p, th.temporal_event_excess)
        events += [{"metric": metric, "period": bins[e["bin"]]["period"], "z_raw": y[e["bin"]], **e} for e in found]
        series[metric] = [{"period": bins[t]["period"], "z": e["z"], "se": e["se"]} if e else None for t, e in enumerate(entries)]
        smoothed[metric] = x
        if metric == primary and measured:
            out |= {
                "trend": trend(x, p, measured, config.temporal_event_p, th.temporal_event_excess, bool(found)),
                "current": x[measured[-1]],
                "bins_measured": len(measured),
                "gaps": _gaps(y, bins),
            }
    return {"series": series, "smoothed": smoothed, "events": sorted(events, key=lambda e: (e["bin"], e["metric"])), **out}


def _gaps(y: Sequence[float | None], bins: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    """The runs of bins without a measurement, as ``[first period, last period]``."""
    missing = [t for t, v in enumerate(y) if v is None]
    runs = np.split(np.array(missing, dtype=int), np.flatnonzero(np.diff(missing) != 1) + 1) if missing else []
    return [[bins[r[0]]["period"], bins[r[-1]]["period"]] for r in runs]


def carriers(
    frame: pd.DataFrame,
    codes: np.ndarray,
    covers: Mapping[str, np.ndarray],
    events: Mapping[str, Sequence[Mapping[str, Any]]],
    scale: Mapping[str, float | None],
    config: MinerConfig,
    dimensions: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    """Per pattern, the condition ``a = v`` of one of the ``dimensions`` (the columns the search groups by) that carries
    each of its events (``dynamics``'): of the insight's rows, those with a = v (in) moved in the event's bin t, against
    the rest of the upload (R, the reference of the series) and beyond their level over the insight's other timed rows
    (¬t), and its other rows (out) did not:

        m_in  = ((c_in(t)  − c_R(t)) − (c_in(¬t)  − c_R(¬t))) / s_ref       m_out the same of out
        d     = m_in − m_out = ((c_in(t) − c_out(t)) − (c_in(¬t) − c_out(¬t))) / s_ref
        se    = sqrt(SE_in(t)² + SE_out(t)² + SE_in(¬t)² + SE_out(¬t)²) / s_ref

    c and SE are a level and its error (``_level``), each of the four of the insight holding ``temporal_min_rows_bin``
    values. In the event's direction, m_in and d must clear the least event excess and m_out stay under it: the part
    moved, the rest of the insight did not — a shift the whole insight shares has no carrier, however its parts' gaps
    vary, and a part that stayed while the others fell is none either. Of those conditions the one with the largest
    d / se carries the event when d / se clears Φ⁻¹(1 − p / N), N every condition tried (Bonferroni: every value of
    every dimension is). A cohort the one global search could not mine, alive for a bin inside a broader insight, is
    named through it (docs/02_discovery.md §2.10). Each ``{metric, bin, attribute, value, rows (its rows in the bin),
    of (the insight's), shift (d), p}``."""
    dims = {c: pd.factorize(frame[c]) for c in dimensions}
    min_rows, excess = config.temporal_min_rows_bin, config.thresholds.temporal_event_excess
    population: dict[str, tuple[np.ndarray, bool, float]] = {}
    out: dict[str, list[dict[str, Any]]] = {}
    for pid, found in events.items():
        rows = covers[pid]
        own, others = codes[rows], np.ones(len(codes), dtype=bool)
        others[rows] = False
        for e in found:
            metric, sign, s = e["metric"], 1.0 if e["kind"] == PEAKED_AT else -1.0, scale[e["metric"]]
            assert s is not None  # an event is of a metric with a series, so with a scale (annotate)
            if metric not in population:
                population[metric] = _population(frame, metric, s, config.temporal_tie_share)
            values, tied, fallback = population[metric]
            v, finite = values[rows], others & np.isfinite(values)
            at, rest = (own == e["bin"]) & np.isfinite(v), (own >= 0) & (own != e["bin"]) & np.isfinite(v)
            ref_t, ref_o = (_level(values[finite & m], tied, fallback)[0] for m in (codes == e["bin"], (codes >= 0) & (codes != e["bin"])))
            tried, kept = 0, []
            for attribute, (labels, uniques) in dims.items():
                label = labels[rows]
                counts = np.bincount(label[at & (label >= 0)], minlength=len(uniques))
                for k in np.flatnonzero((counts >= min_rows) & (at.sum() - counts >= min_rows)):  # a split the bin can level
                    inside = label == k
                    groups = [v[at & inside], v[at & ~inside], v[rest & inside], v[rest & ~inside]]
                    if min(map(len, groups)) < min_rows:
                        continue
                    tried += 1
                    (c1, s1), (c2, s2), (c3, s3), (c4, s4) = (_level(g, tied, fallback) for g in groups)
                    moved, rest_moved = ((c1 - ref_t) - (c3 - ref_o)) / s, ((c2 - ref_t) - (c4 - ref_o)) / s
                    d = moved - rest_moved
                    if sign * moved >= excess and sign * d >= excess and sign * rest_moved < excess:
                        kept.append((sign * d * s / math.sqrt(s1**2 + s2**2 + s3**2 + s4**2), d, attribute, uniques[k], len(groups[0])))
            if not kept:
                continue
            stat, d, attribute, value, n = max(kept, key=lambda t: t[0])
            if (p := min(1.0, tried * float(norm.sf(stat)))) <= config.temporal_event_p:
                found_at = {"metric": metric, "bin": e["bin"], "attribute": attribute, "value": str(value), "rows": n, "of": int(at.sum())}
                out.setdefault(pid, []).append(found_at | {"shift": d, "p": p})
    return out


def echoes(trajectories: Mapping[str, dict[str, Any]], patterns: Mapping[str, Mapping[str, Any]]) -> None:
    """Marks each event a broader insight of the same upload has too — the same metric, bin and kind, of an insight whose
    conditions are a strict subset of this one's, so whose rows hold its rows — with ``echo_of``: the broadest such
    insight (the fewest conditions, then the most rows, then the id). One shift nested cohorts all read is one event to
    a reader, and ``carriers`` says where in the broadest it sits. ``patterns``: id → its ``conditions`` and ``support``."""
    scope = {pid: frozenset((c["attribute"], c["value"]) for c in patterns[pid]["conditions"]) for pid in trajectories}
    fired: dict[tuple[str, int, str], list[str]] = {}
    for pid, t in trajectories.items():
        for e in t["events"]:
            fired.setdefault((e["metric"], e["bin"], e["kind"]), []).append(pid)
    for pid, t in trajectories.items():
        for e in t["events"]:
            if broader := [q for q in fired[(e["metric"], e["bin"], e["kind"])] if scope[q] < scope[pid]]:
                e["echo_of"] = min(broader, key=lambda q: (len(scope[q]), -patterns[q]["support"], q))
