from __future__ import annotations

import itertools
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

warnings.filterwarnings("ignore", category=RuntimeWarning)

# %%

# ==========================================
# ROBUST STATISTICAL PRIMITIVES
# ==========================================


# Normal-consistency constants: MAD = 0.6745 sigma, mean absolute deviation = 0.7979 sigma.
_MAD_FROM_MEAN_ABS_DEV = 0.6745 / 0.7979
# Bounded influence: beyond this many robust sigmas the exact magnitude no longer
# matters for ranking, and a degenerate scale cannot dominate the aggregate score.
ROBUST_Z_CAP = 10.0


def calculate_mad(series: pd.Series | np.ndarray) -> float:
    """Median Absolute Deviation as the robust scale of a metric.

    When more than half of the values tie (zero-inflated or heavily discretised
    metrics) the MAD is 0 and every subgroup would look infinitely shifted; the
    scale then falls back to the normal-consistent mean absolute deviation
    (0 only for a truly constant column)."""
    values = np.asarray(series, dtype=float)
    if values.size == 0:
        return 0.0
    median = np.median(values)
    abs_dev = np.abs(values - median)
    mad = np.median(abs_dev)
    if mad == 0:
        mad = _MAD_FROM_MEAN_ABS_DEV * np.mean(abs_dev)
    return float(mad)


def robust_z_score(local_median: float, global_median: float, global_mad: float, epsilon: float = 1e-6) -> float:
    """Scale-invariant robust effect size |median_local - median_global| / sigma_hat with
    sigma_hat = MAD / 0.6745 (normal-consistent), capped at ROBUST_Z_CAP."""
    return min(0.6745 * abs(local_median - global_median) / (global_mad + epsilon), ROBUST_Z_CAP)


def volume_preference_score(p: float) -> float:
    """sqrt(p) * (1 - p): favours moderate, actionable groups (peaks at p = 1/3, 0 at p = 0 and 1)."""
    score: float = np.sqrt(p) * (1 - p)
    return score


@dataclass(frozen=True)
class EqualitySelector:
    """``attribute_name == attribute_value``, matched and written as pysubgroup 0.7.7 did (edit 15)."""

    attribute_name: str
    attribute_value: Any

    @property
    def selectors(self) -> tuple[EqualitySelector, ...]:
        return (self,)

    def covers(self, data: pd.DataFrame) -> np.ndarray:
        mask: np.ndarray = data[self.attribute_name].to_numpy() == self.attribute_value
        return mask

    def __str__(self) -> str:
        value = self.attribute_value
        return f"{self.attribute_name}=='{value!s}'" if isinstance(value, (str, bytes)) else f"{self.attribute_name}=={value}"


@dataclass(frozen=True)
class Conjunction:
    """Selectors that all hold; written as their strings, sorted, joined by `` AND `` (pysubgroup 0.7.7's form)."""

    selectors: tuple[EqualitySelector, ...]

    def __str__(self) -> str:
        return " AND ".join(sorted(str(s) for s in self.selectors))


def extract_dimension_attrs(selector: EqualitySelector | Conjunction) -> set[str]:
    """The attribute names of a selector or a conjunction."""
    return {s.attribute_name for s in selector.selectors}


def subgroup_from_indices(data: pd.DataFrame, row_indices: np.ndarray) -> pd.DataFrame:
    """Resolve a subgroup slice from compact row index storage."""
    return data.iloc[row_indices]


def rank_correlation(ranks: np.ndarray) -> np.ndarray:
    """Correlation matrix of the metrics' global ranks over the given rows: Spearman's association on the rank
    scale the whole table set once, so one tail value cannot dominate a subgroup's correlation the way it does
    Pearson's. NaN where a metric is constant (or undefined) on the rows."""
    corr: np.ndarray
    if np.isnan(ranks).any():
        corr = pd.DataFrame(ranks).corr().to_numpy()
        return corr
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(ranks, rowvar=False)
        return corr


# ==========================================
# STEP 1: Ingestion & Semantic Profiling
# ==========================================
def step1_profile_data(data: pd.DataFrame, keep: frozenset[str] = frozenset()) -> dict[str, Any]:
    """``keep``: metrics never dropped as redundant (local repair: the per-type counters a run asks for and their
    shares — a rare type is 0 in most rows by count and by share, so the two rank together and the counter, the
    run's question, was dropped)."""
    data_safe = data.copy()

    # Continuous float measures are naturally all-unique; only non-float
    # columns with row-count parity are treated as identifiers.
    identifiers = [
        col
        for col in data_safe.columns
        if data_safe[col].nunique() == data_safe[col].dropna().shape[0] and not pd.api.types.is_float_dtype(data_safe[col])
    ]
    data_safe = data_safe.drop(columns=identifiers)

    numerics = data_safe.select_dtypes(include=[np.number]).columns.tolist()
    categoricals = data_safe.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()

    for col in categoricals:
        data_safe[col] = data_safe[col].astype(str)

    # A single-valued column is "redundant" with every other column under the
    # pair rule below, which would then drop the *informative* one; remove it first.
    constant_cats = [c for c in categoricals if data_safe[c].nunique() <= 1]
    categoricals = [c for c in categoricals if c not in constant_cats]
    data_safe = data_safe.drop(columns=constant_cats)

    # Nested columns (city -> country): the finer one is redundant for the subgroup search
    # because its subgroups are specialisations of the coarser one's. The rule only fires
    # when the coarser column is informative: a near-constant column (top level >= 95 %)
    # is trivially "a function of" any other column and must not drop it.
    top_share = {c: float(data_safe[c].value_counts(normalize=True).iloc[0]) for c in categoricals}
    cats_to_drop = set()
    for i in range(len(categoricals)):
        for j in range(i + 1, len(categoricals)):
            col1, col2 = categoricals[i], categoricals[j]
            if col1 in cats_to_drop or col2 in cats_to_drop:
                continue

            unique_pairs = data_safe[[col1, col2]].drop_duplicates().shape[0]
            u1, u2 = data_safe[col1].nunique(), data_safe[col2].nunique()
            finer, coarser = (col1, col2) if u1 > u2 else (col2, col1)
            if unique_pairs <= 1.10 * max(u1, u2) and top_share[coarser] < 0.95:
                cats_to_drop.add(finer)

    categoricals = [c for c in categoricals if c not in cats_to_drop]

    if numerics:
        variances = data_safe[numerics].var()
        valid_nums = variances[variances > 0].index.tolist()

        # the association measure of the whole engine is the rank correlation (see rank_correlation): ranked once
        ranked = data_safe[valid_nums].rank()
        init_corr = ranked.corr().abs()
        upper_tri = init_corr.where(np.triu(np.ones(init_corr.shape), k=1).astype(bool))
        nums_to_drop = [col for col in upper_tri.columns if col not in keep and any(upper_tri[col] > 0.95)]
        valid_nums = [n for n in valid_nums if n not in nums_to_drop]
        values = data_safe[valid_nums].to_numpy(dtype=float)
        ranks = ranked[valid_nums].to_numpy(dtype=float)  # a subgroup's correlation is read on this scale
        global_corr = np.nan_to_num(rank_correlation(ranks))
    else:
        valid_nums = []
        values = ranks = np.empty((len(data_safe), 0))
        global_corr = np.array([])

    return {
        "data_safe": data_safe,
        "numerics": valid_nums,
        "categoricals": categoricals,
        "values": values,  # the metric columns as one array (pass 1 reads subgroups from it, not from frame copies)
        "ranks": ranks,
        "global_corr": global_corr,
        "total_rows": len(data_safe),
    }


# ==========================================
# STEP 2: Macro Grouping
# ==========================================
def step2_evaluate_macro_groupings(profile: dict[str, Any], min_categories: int = 0) -> list[str]:
    """min_categories > 0 backfills the strongest sub-median categories so the
    conjunction search space (2-/3-conjunctions) is not empty on narrow schemas."""
    data = profile["data_safe"]
    numerics = profile["numerics"]
    categoricals = profile["categoricals"]
    macro_registry = []
    dynamic_cardinality_cap = np.sqrt(profile["total_rows"])

    for cat in categoricals:
        if data[cat].nunique() > dynamic_cardinality_cap:
            continue

        for num in numerics:
            valid = data[[cat, num]].dropna()
            n = len(valid)
            group_means = valid.groupby(cat)[num].mean()
            group_sizes = valid.groupby(cat).size()
            k = len(group_sizes)
            if n <= k or k < 2:
                continue
            global_mean = valid[num].mean()
            ss_between = float(np.sum(group_sizes * (group_means - global_mean) ** 2))
            ss_total = float(np.sum((valid[num] - global_mean) ** 2))
            if ss_total <= 0:
                continue
            # eta^2 = SS_between / SS_total is biased upwards by (k - 1) / (n - 1) under H0,
            # which favours high-cardinality columns; epsilon^2 subtracts that expectation.
            ms_within = (ss_total - ss_between) / (n - k)
            power = max(ss_between - (k - 1) * ms_within, 0.0) / ss_total
            macro_registry.append({"category": cat, "target": num, "power": power})

    df_macro = pd.DataFrame(macro_registry)
    if df_macro.empty:
        return []

    category_power = df_macro.groupby("category")["power"].mean().sort_values(ascending=False)
    dynamic_power_threshold = category_power.median()
    selected: list[str] = category_power[category_power > dynamic_power_threshold].index.tolist()[:6]
    if len(selected) < min_categories:
        selected = category_power.index.tolist()[:min_categories]
    return selected


# ==========================================
# STEP 3: Dynamic Action Space
# ==========================================
def step3_generate_search_space(profile: dict[str, Any], top_categories: list[str], compute_budget: int = 5000) -> list[Conjunction]:
    data = profile["data_safe"]
    base_selectors = []
    level_share = {}

    for col in top_categories:
        val_frequencies = data[col].value_counts(normalize=True).sort_values(ascending=False)
        # keep every level up to and including the one that crosses 95 % cumulative mass;
        # only the long tail beyond it is dropped (a 60/40 column keeps both levels)
        cumulative_mass = val_frequencies.cumsum()
        mass_before = cumulative_mass.shift(1, fill_value=0.0)
        valid_uniques = cumulative_mass[mass_before < 0.95].index.tolist()

        for val in valid_uniques:
            if str(val) not in ["nan", "<NA>", "None"]:
                base_selectors.append(EqualitySelector(col, val))
                level_share[(col, val)] = float(val_frequencies[val])

    def expected_share(conj: Conjunction) -> float:
        # independence approximation of the subgroup size: pairs with a tiny expected
        # support fail the pass-1 size screen anyway, so they are the first to give way
        # when the search space exceeds the budget
        return float(np.prod([level_share[(s.attribute_name, s.attribute_value)] for s in conj.selectors]))

    search_vectors: list[Conjunction] = []
    combo_2d = [Conjunction((s1, s2)) for s1, s2 in itertools.combinations(base_selectors, 2) if s1.attribute_name != s2.attribute_name]

    if len(combo_2d) <= compute_budget:
        search_vectors += combo_2d
        combo_3d = [
            Conjunction((s1, s2, s3))
            for s1, s2, s3 in itertools.combinations(base_selectors, 3)
            if len({s1.attribute_name, s2.attribute_name, s3.attribute_name}) == 3
        ]
        if len(search_vectors) + len(combo_3d) <= compute_budget:
            search_vectors += combo_3d
    else:
        combo_2d.sort(key=expected_share, reverse=True)
        search_vectors += combo_2d[:compute_budget]

    return search_vectors


# ==========================================
# STEP 4: PASS 1 - Robust Screening
# ==========================================
def correlation_change(local_ranks: np.ndarray, global_corr: np.ndarray, allowed: Sequence[bool] | np.ndarray) -> float:
    """RMS change of the rank correlation over the pairs of the ``allowed`` metrics: the Frobenius norm of the
    correlation difference over sqrt(m(m - 1)), m the allowed metrics, so the score is the per-pair change in
    [0, 2] whatever the number of metrics. A correlation undefined inside the subgroup counts as no change; a
    metric not allowed is in no pair."""
    keep = np.asarray(allowed, dtype=bool)
    m = int(keep.sum())
    if m < 2:
        return 0.0
    delta = (global_corr - rank_correlation(local_ranks))[keep][:, keep]
    delta[np.isnan(delta)] = 0.0
    return float(np.linalg.norm(delta) / np.sqrt(m * (m - 1)))


def cached_covers(selector: EqualitySelector | Conjunction, data: pd.DataFrame, masks: dict[tuple[str, Any], np.ndarray]) -> np.ndarray:
    """A conjunction's rows, each (attribute, value) mask computed once per pass and kept in ``masks``: a selector
    converts the whole column to NumPy on every call, the pass's main cost on a large table."""
    out: Any = None
    for sel in selector.selectors:
        key = (sel.attribute_name, sel.attribute_value)
        if key not in masks:
            masks[key] = sel.covers(data)
        out = masks[key] if out is None else out & masks[key]
    rows: np.ndarray = out
    return rows


def step4_evaluate_micro_slices(
    profile: dict[str, Any], search_vectors: list[Conjunction], forbidden: Mapping[str, Iterable[str]] | None = None
) -> pd.DataFrame:
    """``forbidden``: dimension -> metrics a subgroup on that dimension must not score (a neighbourhood condition
    restating the counter it was computed from); excluded here, before the rank, so the validation budget is
    spent on shifts that are allowed to exist."""
    data = profile["data_safe"]
    numerics = profile["numerics"]
    values, ranks = profile["values"], profile["ranks"]
    global_corr = profile["global_corr"]
    total_rows = profile["total_rows"]

    # local repair: a counter whose median is 0 almost everywhere (``profile["means"]``, set by the caller) is read by
    # its mean — its median would say nothing of a subgroup until half of it moved
    means = profile.get("means", frozenset())
    global_medians = {num: (np.mean if num in means else np.median)(data[num].dropna()) for num in numerics}
    global_mads = {num: calculate_mad(data[num].dropna()) for num in numerics}
    mean_cols = [j for j, num in enumerate(numerics) if num in means]

    min_sg_size = max(len(numerics) * 5, int(total_rows * 0.005))
    insights = []
    masks: dict[tuple[str, Any], np.ndarray] = {}

    for selector in search_vectors:
        cover_mask = cached_covers(selector, data, masks)
        row_indices = np.flatnonzero(cover_mask)
        sg_size = len(row_indices)

        if sg_size < min_sg_size or sg_size == total_rows:
            continue

        volume_utility = volume_preference_score(sg_size / total_rows)

        shift_profile = {}
        own = set().union(*(forbidden.get(a, ()) for a in extract_dimension_attrs(selector))) if forbidden else set()
        rows = values[row_indices]
        measured = ~np.isnan(rows).all(axis=0)  # a column without a value in the subgroup keeps a NaN location
        locations = np.full(rows.shape[1], np.nan)
        locations[measured] = np.nanmedian(rows[:, measured], axis=0)
        if mean_cols:
            measured_means = [c for c in mean_cols if measured[c]]
            locations[measured_means] = np.nanmean(rows[:, measured_means], axis=0)
        for num_col, s_median in zip(numerics, locations):
            if not np.isnan(s_median) and num_col not in own:
                shift_profile[num_col] = robust_z_score(s_median, global_medians[num_col], global_mads[num_col])

        top_k_shifts = sorted(shift_profile.items(), key=lambda x: x[1], reverse=True)[:3]
        sd_aggregate_score = sum(shift for _, shift in top_k_shifts)

        min_rows_for_emm = len(numerics) * 3
        if sg_size < min_rows_for_emm or len(numerics) < 2:
            emm_reliability = 0.0
        else:
            emm_reliability = np.sqrt(max(0, sg_size - min_sg_size) / (total_rows - min_sg_size))
        emm_stabilized_score = (
            emm_reliability * correlation_change(ranks[row_indices], global_corr, [c not in own for c in numerics]) if emm_reliability else 0.0
        )

        insights.append(
            {
                "dimensions": str(selector),
                "dimension_attrs": extract_dimension_attrs(selector),
                "row_indices": row_indices,
                "row_count": sg_size,
                "volume_utility": volume_utility,
                "top_shifts": top_k_shifts,
                "sd_aggregate_score": sd_aggregate_score,
                "emm_stabilized_score": emm_stabilized_score,
                "emm_reliability": emm_reliability,
            }
        )

    return pd.DataFrame(insights)


# ==========================================
# STEP 4B: PASS 2 - Deep Validation
# ==========================================
BOOTSTRAP_RESAMPLES = 20


def _skew_p_value(local_counts: pd.Series, global_counts: pd.Series) -> float:
    """Chi-square test of independence between subgroup membership and a category
    (subgroup vs. rest of the data); 1.0 when the table is degenerate."""
    from scipy.stats import chi2_contingency

    local, glob = local_counts.align(global_counts, fill_value=0)
    table = np.vstack([local.values, (glob - local).values]).astype(float)
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2 or (table.sum(axis=1) == 0).any():
        return 1.0
    return float(chi2_contingency(table)[1])


def step4b_deep_validation(
    data: pd.DataFrame,
    top_candidates: pd.DataFrame,
    numerics: list[str],
    categoricals: list[str],
    global_medians: Mapping[str, float],
    global_mads: Mapping[str, float],
    blocks: np.ndarray,
    means: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """``blocks``: one block id per row of ``data``, the bootstrap's resampling unit — each row its own block for a
    plain table (the same draws as a row resample), the cell's parent cell for spatial data, so neighbouring cells
    stay together as the rows of an independent sample would. ``top_candidates["restated"]``: per subgroup, the
    metrics its conditions are computed from — never reported as a hidden shift. ``means``: the metrics read by their
    mean, not their median (local repair, as in step4)."""

    def location(num: str, values: pd.Series) -> Any:
        return (np.mean if num in means else np.median)(values)

    validated_insights = []
    global_cat_dists = {cat: data[cat].value_counts(normalize=True) for cat in categoricals}
    global_cat_counts = {cat: data[cat].value_counts() for cat in categoricals}
    # Bonferroni over the categorical columns screened per subgroup
    skew_alpha = 0.01 / max(len(categoricals), 1)

    for _, row in top_candidates.iterrows():
        sg_data = subgroup_from_indices(data, row["row_indices"])
        sg_shifts = sg_data[[num_col for num_col, _ in row["top_shifts"]]]  # a draw copies only what it scores

        bootstrap_scores = []
        groups = list(pd.Series(np.arange(len(sg_data))).groupby(blocks[row["row_indices"]]).indices.values())
        for _ in range(BOOTSTRAP_RESAMPLES):
            sample = sg_shifts.iloc[np.concatenate([groups[k] for k in np.random.randint(0, len(groups), len(groups))])]
            b_score: Any = 0  # a float sum, or None once a draw has no value
            for num_col, _ in row["top_shifts"]:
                values = sample[num_col].dropna()
                if values.empty:  # a draw of blocks without a value of this metric scores nothing
                    b_score = None
                    break
                b_score += robust_z_score(location(num_col, values), global_medians[num_col], global_mads[num_col])
            if b_score is not None:
                bootstrap_scores.append(b_score)

        stability_penalty = (
            np.std(bootstrap_scores) / (np.mean(bootstrap_scores) + 1e-6)
            if bootstrap_scores
            else 0.9  # no draw with values: as unstable as the cap allows
        )
        final_sd_score = row["sd_aggregate_score"] * (1 - min(stability_penalty, 0.9))

        drivers = []

        for cat in categoricals:
            if cat in row["dimension_attrs"]:
                continue

            local_dist = sg_data[cat].value_counts(normalize=True)
            aligned_local, aligned_global = local_dist.align(global_cat_dists[cat], fill_value=0)
            js_div = jensenshannon(aligned_local.values, aligned_global.values)

            # JS distance is inflated by sampling noise in small subgroups, so the skew
            # must also be significant (chi-square, Bonferroni over the columns screened)
            if js_div > 0.15 and _skew_p_value(sg_data[cat].value_counts(), global_cat_counts[cat]) < skew_alpha:
                top_local_val = (aligned_local - aligned_global).idxmax()
                drivers.append(f"[{cat}] heavily skewed to '{top_local_val}' (JS: {js_div:.2f})")

        top_shift_cols = [col for col, _ in row["top_shifts"]]
        for num in numerics:
            if num not in top_shift_cols and num not in row["restated"] and len(values := sg_data[num].dropna()):  # no value, no shift
                s_med = location(num, values)
                shift = robust_z_score(s_med, global_medians[num], global_mads[num])
                if shift > 1.5:
                    sign = "+" if s_med > global_medians[num] else "-"
                    drivers.append(f"[{num}] hidden shift ({sign}{shift:.1f} robust sigma)")

        validated_insights.append(
            {
                "dimensions": row["dimensions"],
                "row_count": row["row_count"],
                "volume_utility": row["volume_utility"],
                "top_shifts": row["top_shifts"],
                "final_sd_score": final_sd_score,
                "emm_stabilized_score": row["emm_stabilized_score"],
                "root_cause_drivers": drivers[:3],
            }
        )

    return pd.DataFrame(validated_insights)
