"""``time=auto`` (docs/02_discovery.md §2.10): the time column an upload picks by its values — for a table, a geo level
and a layer —, recorded with why, never one that fails a level at VALIDATING."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import geo_frame, upload_levels

from insight_graph_service.core import uploads
from subgroup_miner.ingestion import IngestionError
from subgroup_miner.temporal import resolve_time_column


def dated(rows: int = 600, seed: int = 3) -> pd.DataFrame:
    """A table with date columns of every kind ``time=auto`` meets, in this order: two full ones a day apart, day-first
    text, one read on 70 % of the rows and one on 30 %, two days only, one date for every row; and columns that only
    look like time — names (``weekday``, ``month``, ``hour_band``), a time of day without a date, epoch seconds."""
    rng = np.random.default_rng(seed)
    days, seconds = rng.integers(0, 42, rows), rng.integers(0, 86_400, rows)
    times = pd.Series(pd.Timestamp("2031-03-03", tz="UTC") + pd.to_timedelta(days, unit="D") + pd.to_timedelta(seconds, unit="s"))
    group = rng.choice(["a", "b", "c"], rows)
    frame = pd.DataFrame({"g": group, "m": rng.normal(0, 1, rows) + 3 * (group == "a")})  # a cohort to mine
    frame["visit_date"] = times.dt.strftime("%Y-%m-%d %H:%M:%S")
    frame["updated_at"] = (times + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    frame["day_first"] = times.dt.strftime("%d/%m/%Y")
    frame["noted"] = frame["updated_at"].where(rng.random(rows) < 0.7)
    frame["closed_on"] = frame["updated_at"].where(rng.random(rows) < 0.3)
    frame["two_days"] = np.where(rng.random(rows) < 0.5, "2031-01-15", "2031-01-16")
    frame["loaded_on"] = "2031-01-15"  # an export stamp: one instant
    frame["clock"] = times.dt.strftime("%H:%M:%S")
    frame["weekday"] = times.dt.day_name()
    frame["month"] = times.dt.month
    frame["hour_band"] = np.where(rng.random(rows) < 0.5, "08-12", "12-18")
    frame["stamp"] = times.astype("int64") // 10**9
    return frame


def test_time_auto_picks_a_column_by_its_values_and_says_why(engine):
    """A candidate reads as dates by its values — never its name —, on at least half of the rows, over more than one
    instant, and its times carry a series (the check every level repeats); the most rows read wins, the earlier on a
    tie. A column the upload names for another role is none; a layer, with no series, picks by the first rules alone."""
    frame, settings = dated(), engine.settings
    column, selection = uploads.resolve_time(frame, "auto", "auto", None, settings)
    assert selection is not None
    assert column == selection["chosen"] == "visit_date"
    assert selection["fits"] == ["visit_date", "updated_at", "day_first", "noted"]  # most read first, the earlier on a tie
    assert set(selection["read"]) == {"visit_date", "updated_at", "day_first", "noted", "closed_on", "two_days", "loaded_on"}
    assert set(selection["refused"]) == {"closed_on", "two_days", "loaded_on"} and selection["read"]["noted"] < 1
    why = selection["refused"]
    assert "TIME_MIN_READ" in why["closed_on"] and "TEMPORAL_MIN_BINS" in why["two_days"] and why["loaded_on"] == "one instant: no period"
    named = uploads.resolve_time(frame, "auto", "auto", None, settings, categories="visit_date", bins="m:4")[1]
    assert named is not None
    assert named["chosen"] == "updated_at" and "another role" in named["refused"]["visit_date"]  # a category, not the time
    assert uploads.resolve_time(frame, "updated_at", "auto", None, settings) == ("updated_at", None)  # named: as before
    with pytest.raises(IngestionError, match="TEMPORAL_MIN_BINS"):  # a named column that carries no series is refused, as before
        uploads.resolve_time(frame, "loaded_on", "auto", None, settings)
    assert resolve_time_column(frame[["g", "weekday", "month", "clock", "stamp"]]) == {"chosen": None, "fits": [], "read": {}, "refused": {}}
    layer = resolve_time_column(frame[["g", "two_days", "loaded_on"]])  # a layer's: no series to carry
    assert layer["chosen"] == "two_days" and list(layer["refused"]) == ["loaded_on"]


def test_an_upload_with_time_auto_is_the_upload_of_the_column_it_picks(engine, tmp_path, points_csv):
    """The picked column goes on as if it were named — the same dataset id, so the named upload of the same file is a
    repeat —, with the selection on every level's record; a file without a date column has no time, the grid and zone
    sent with ``auto`` dropped; a geo level picks a column its points carry."""
    path = tmp_path / "events.csv"
    dated().to_csv(path, index=False)
    (picked,) = upload_levels(engine, path, time="auto", grid="week", tz="Europe/Kyiv")
    (named,) = upload_levels(engine, path, time="visit_date", grid="week", tz="Europe/Kyiv")
    assert picked["status"] == "READY" and (picked["time"], picked["grid"], picked["tz"]) == ("visit_date", "week", "Europe/Kyiv")
    assert picked["time_selection"]["chosen"] == "visit_date" and "time_selection" not in named
    assert named["status"] == "SKIPPED" and named["dataset_id"] == picked["dataset_id"]
    plain = tmp_path / "plain.csv"
    dated()[["g", "m", "clock", "weekday", "month", "hour_band", "stamp"]].to_csv(plain, index=False)
    (untimed,) = upload_levels(engine, plain, time="auto", grid="week", tz="Europe/Kyiv")
    assert untimed["status"] == "READY" and not {"time", "grid", "tz", "temporal"} & set(untimed)
    assert untimed["time_selection"] == {"chosen": None, "fits": [], "read": {}, "refused": {}}
    (geo,) = upload_levels(engine, points_csv, geo="latitude,longitude@8", time="auto")
    assert geo["status"] == "READY" and geo["time"] == geo["time_selection"]["chosen"] == "when" and geo["temporal"]["column"] == "when"


def test_time_auto_reads_every_row_once_and_checks_the_rows_each_level_counts(engine, tmp_path):
    """The first rules read every row, and the times are read once over every row — as VALIDATING reads them — before
    each level's rows are checked: a geo level's located points, a table level's every row. A column whose located
    points fall on one day carries no series on the map though the file spans weeks; one whose located rows are written
    in another format than most rows reads none of them (one format a column). Neither is picked for the map, and the
    geo upload is READY without a time, never refused at VALIDATING; a table of the same rows picks the first."""
    frame = geo_frame().drop(columns=["when"])
    rng = np.random.default_rng(1)
    unlocated = rng.random(len(frame)) < 0.55
    unlocated[:200] = True  # the values a date column is told by (its first 200) are unlocated rows'
    frame.loc[unlocated, ["latitude", "longitude"]] = np.nan
    weeks = pd.Series(pd.Timestamp("2031-03-03") + pd.to_timedelta(rng.integers(0, 42, len(frame)), unit="D"))
    frame["one_day_on_map"] = np.where(unlocated, weeks.dt.strftime("%Y-%m-%d"), "2031-03-10")
    frame["mixed"] = np.where(unlocated, weeks.dt.strftime("%Y-%m-%d"), weeks.dt.strftime("%d/%m/%Y"))
    on_map = uploads.resolve_time(frame, "auto", "auto", None, engine.settings, locator="latitude,longitude")[1]
    assert on_map is not None
    assert on_map["chosen"] is None and set(on_map["refused"]) == {"one_day_on_map", "mixed"} and on_map["read"]["one_day_on_map"] == 1.0
    assert uploads.resolve_time(frame, "auto", "auto", None, engine.settings)[0] == "one_day_on_map"  # every row: weeks of days
    path = tmp_path / "points.csv"
    frame.to_csv(path, index=False)
    (level,) = upload_levels(engine, path, geo="latitude,longitude@8", time="auto")
    assert level["status"] == "READY" and "time" not in level and level["time_selection"]["chosen"] is None


def test_time_auto_decides_on_the_rows_read_not_on_their_rounded_share():
    """Three date columns a row apart around half of 40,001 rows: every share is written 0.5, yet the one under half is
    refused and, of the two that fit, the one with a row more is picked, though it comes last."""
    rows = 40_001
    stamps = pd.Series(pd.date_range("2031-01-01", periods=rows, freq="h").strftime("%Y-%m-%d %H:%M:%S"))
    frame = pd.DataFrame({name: stamps.where(np.arange(rows) < read) for name, read in (("closed", 20_000), ("opened", 20_001), ("seen", 20_002))})
    picked = resolve_time_column(frame)
    assert picked["read"] == {"closed": 0.5, "opened": 0.5, "seen": 0.5}
    assert (picked["chosen"], picked["fits"]) == ("seen", ["seen", "opened"]) and "20,000 of 40,001 rows" in picked["refused"]["closed"]
