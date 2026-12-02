"""``@auto``: the levels read from the points and the error that names a level the cap left out (docs/02_discovery.md §2.9)."""

from __future__ import annotations

import h3
import numpy as np
import pandas as pd
import pytest
from perf_benchmark import write_synthetic_points

from insight_graph_service.core.demo import DEMO_DIR, demo_datasets
from insight_graph_service.core.engine import PipelineError
from insight_graph_service.core.settings import PROJECT_ROOT
from subgroup_miner.config import MinerConfig
from subgroup_miner.ingestion import auto_levels, load_dataset
from subgroup_miner.spatial import SpatialError, select_levels


def test_auto_picks_the_levels_from_the_points(points_csv, engine, tmp_path, monkeypatch):
    """``@auto``: the finest resolution with enough dense cells, holding half its points, and few enough cells at its
    region level (up to the level above the finest region level; its own finer than that, and below them), then the
    coarser region levels; the same file the same levels;
    a denser file a finer level; a sparse wide file the level its points fill, not the one its territory does; points
    piled on a few spots not the level where only those spots are dense; an upload with ``@auto`` is the upload of its levels."""
    cfg, levels = MinerConfig(), (7, 5, 3, 1)
    california = PROJECT_ROOT / "data" / "demo" / "california_housing.csv"
    picked = auto_levels(california, "auto", cfg, levels)
    assert picked["chosen"] == [6, 5] and picked == auto_levels(california, "auto", cfg, levels)
    rng = np.random.default_rng(0)
    finest = {
        n: select_levels(rng.uniform(36, 37, n), rng.uniform(-120, -119.17, n), levels, min_rows=50, min_cell_points=5)["chosen"][0]
        for n in (2_000, 50_000)
    }
    assert finest == {2_000: 6, 50_000: 8}  # the denser file the finer level; 8 counts its ~10,000 cells' regions at 7
    dense = np.random.default_rng(7)  # a wide set dense on 9 too: ~13,000 cells on 9, ~9,000 on 8, ~4,000 on 7
    centres = 36 + dense.random(9_000) * 1.6, -120 + dense.random(9_000) * 1.6
    lat, lon = (np.repeat(s, 8) + dense.normal(0, 3e-4, 72_000) for s in centres)
    wide_fine = select_levels(lat, lon, levels, min_rows=50, min_cell_points=5)
    assert wide_fine["chosen"] == [8, 7] and wide_fine["candidates"]["9"]["cap_cells"] > 5_000  # 9 counts its own: never past 8
    assert wide_fine["candidates"]["8"]["cap_cells"] == wide_fine["candidates"]["7"]["cells"] < 5_000 < wide_fine["candidates"]["8"]["cells"]
    with pytest.raises(SpatialError, match="dense cells < MIN_ROWS"):  # many cells, none dense: the refusal names that
        select_levels(rng.uniform(-80, 80, 3_000), rng.uniform(-179, 179, 3_000), levels, min_rows=50, min_cell_points=5)
    town = select_levels(50 + rng.random(5_000) * 0.09, 30 + rng.random(5_000) * 0.14, levels, min_rows=50, min_cell_points=5)
    assert town["chosen"] == [9] and town["candidates"]["10"]["dense_points"] < 0.5  # 10 fits the cap, but its points sit alone
    sparse = pd.read_csv(write_synthetic_points(tmp_path, 30_000))  # 30,000 points over the whole state, most cells empty-ish
    wide_sparse = select_levels(sparse["lat"].to_numpy(), sparse["lon"].to_numpy(), levels, min_rows=50, min_cell_points=5)
    assert wide_sparse["chosen"] == [6, 5] and wide_sparse["candidates"]["6"]["dense_points"] > 0.5  # 0.12 of its cells dense
    spots = rng.integers(0, 10, 5_000)  # 5,000 events on 10 depots, 2,000 scattered over about 50 km × 50 km
    lat, lon = (
        np.r_[36 + rng.random(10)[spots] * 0.45, 36 + rng.random(2_000) * 0.45],
        np.r_[-120 + rng.random(10)[spots] * 0.55, -120 + rng.random(2_000) * 0.55],
    )
    depots = select_levels(lat, lon, levels, min_rows=50, min_cell_points=5)
    assert depots["chosen"][0] == 7 and depots["candidates"]["10"]["dense_points"] > 0.5 and depots["candidates"]["10"]["dense_cells"] < 50
    big = np.random.default_rng(1)  # a large export: level 7 dense but 13,500 cells, level 5 only ~310
    picked = select_levels(35 + big.random(80_000) * 3, -121 + big.random(80_000) * 2.5, levels, min_rows=50, min_cell_points=5)
    assert picked["chosen"] == [6] and "GEO_AUTO_MAX_CELLS" in picked["reasons"]["7"] and "GEO_AUTO_MIN_CELLS" in picked["reasons"]["5"]
    box = 35 + big.random(80_000) * 3, -121 + big.random(80_000) * 2.5
    assert select_levels(*box, (5, 3, 1), min_rows=50, min_cell_points=5)["chosen"] == [
        6
    ]  # 6 counts its regions at 5 (313 cells); 7, finer, its own 13,512
    with monkeypatch.context() as m:  # a cap of 300: 6 counts the cells of 5, 4 those of 3
        m.setattr("subgroup_miner.spatial.GEO_AUTO_MAX_CELLS", 300)
        capped = select_levels(*box, levels, min_rows=50, min_cell_points=5)
    assert capped["chosen"] == [4] and capped["capped"] == [7, 6, 5] and capped["reasons"]["6"].endswith("cells at 5 > GEO_AUTO_MAX_CELLS")
    wide = select_levels(34 + big.random(40_000) * 4, -122 + big.random(40_000) * 6, levels, min_rows=50, min_cell_points=5)
    assert wide["candidates"]["6"]["cells"] > 5_000 >= wide["candidates"]["6"]["cap_cells"] == wide["candidates"]["5"]["cells"]
    assert wide["chosen"] == [6, 5] and wide["capped"] == []  # the wide box: 6 counts its IN_REGION regions at 5
    world = select_levels(big.uniform(-80, 80, 250_000), big.uniform(-179, 179, 250_000), levels, min_rows=50, min_cell_points=5)
    assert world["chosen"] == [3] and world["candidates"]["3"]["cells"] > 5_000  # every level over the cap: the coarsest that fits
    rng = np.random.default_rng(48)  # parents of the resolution-10 cells counted 50 cells at 5, the points' own cells 49
    n, size = int(rng.integers(2000, 6000)), float(rng.uniform(0.6, 1.2))
    lat0, lon0 = rng.uniform(32.6, 40.7), rng.uniform(-124.3, -115.4)  # inside CALIFORNIA
    lat, lon = lat0 + rng.random(n) * size, lon0 + rng.random(n) * size
    picked = select_levels(lat, lon, levels, min_rows=50, min_cell_points=5)
    for res, candidate in picked["candidates"].items():  # each count is the cell table build_cells makes at that level
        assert candidate["cells"] == len({h3.latlng_to_cell(a, b, int(res)) for a, b in zip(lat, lon)})
    assert 5 not in picked["chosen"] and picked["candidates"]["5"]["cells"] == 49

    with points_csv.open("rb") as f:
        record, table = engine.upload("points.csv", f, geo="auto@auto", table=True)
    assert record["profile"]["geo"]["levels"]["chosen"] == [7]  # where the selection stays, whatever the batch's end
    done = engine.process(record["batch_id"])
    assert done["level"] == "7" and done["profile"]["geo"]["levels"]["chosen"] == [7] and "geo_levels" not in done
    assert table["level"] == "table" and not table["profile"]  # the selection is the geo levels' alone
    assert done["dataset_id"] == load_dataset(points_csv, engine.settings.miner, geo="auto@7").dataset_id
    pd.DataFrame({"lat": [36.5] * 60, "lon": [-119.2] * 60, "x": range(60)}).to_csv(tiny := tmp_path / "tiny.csv", index=False)
    with tiny.open("rb") as f, pytest.raises(PipelineError) as exc:
        engine.upload("tiny.csv", f, geo="auto@auto")  # one cell at every resolution
    assert exc.value.code == "invalid_options" and len(list(engine.ws.uploads_dir.glob("*"))) == 1  # not kept


def test_every_shipped_auto_set_reads_at_its_levels():
    """Each shipped set with ``@auto``, as its manifest reads it, at the levels its pages and measurements name: the
    level above the finest region level counting its regions' cells (docs/02_discovery.md §2.9) moves none of them."""
    cfg, levels = MinerConfig(), (7, 5, 3, 1)
    chosen = {
        d["key"]: auto_levels(DEMO_DIR / d["file"], d["options"]["geo"].partition("@")[0], cfg, levels)["chosen"]
        for d in demo_datasets()
        if d["options"].get("geo", "").endswith("@auto")
    }
    assert chosen == {
        "sf_fire_calibration": [9],
        "sf_fire_holdout_a": [10],
        "sf_fire_holdout_b": [10],
        "sf_fire_calls": [9],
        "chicago_crashes": [9],
        "chicago_crimes": [9],
        "chicago_crimes_2024": [9],
        "nyc_collisions": [8],
        "us_accidents": [9],
        "uk_road_safety": [8],
        "us_wildfires": [6, 5],
    }


def test_an_auto_level_with_nothing_names_the_level_the_cap_left_out(engine, tmp_path, monkeypatch):
    """``@auto``'s finest level that finds nothing while finer ones were left out by ``GEO_AUTO_MAX_CELLS`` alone: the
    batch's error names the nearest of them as the explicit option to try."""
    rng = np.random.default_rng(0)
    lat, lon = 36 + rng.random(40_000) * 0.5, -120 + rng.random(40_000) * 0.5
    frame = pd.DataFrame({"latitude": lat, "longitude": lon, "sector": np.where(lat > 36.25, "north", "south"), "load": rng.normal(10, 2, 40_000)})
    frame.to_csv(path := tmp_path / "noise.csv", index=False)
    monkeypatch.setattr("subgroup_miner.spatial.GEO_AUTO_MAX_CELLS", 400)  # 8 and 7 over it (both count the 497 cells of 7), 6 under
    with path.open("rb") as f:
        (record,) = engine.upload("noise.csv", f, geo="latitude,longitude@auto")
    assert record["profile"]["geo"]["levels"]["capped"] == [8, 7]
    done = engine.process(record["batch_id"])
    assert done["level"] == "6" and done["error"]["code"] in {"no_candidates", "no_viable_insights"}
    assert done["error"]["message"].endswith("@auto left latitude,longitude@7 out for GEO_AUTO_MAX_CELLS alone, try it")
