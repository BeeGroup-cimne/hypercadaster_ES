"""The vectorised CAT aggregation of every building at once equals the
per-building aggregate_CAT_file_building_spaces, concatenated (offline)."""
import numpy as np
import pandas as pd
import pytest

from hypercadaster_ES import building_inference as bi


def _spaces(seed=0, n_buildings=25):
    rng = np.random.default_rng(seed)
    rows = []
    floors = ["-2", "-1", "00", "01", "02", "03", "SM", "04"]
    uses = ["Residential", "Commercial", "Warehouse - Parking", None]
    for b in range(n_buildings):
        bref = f"B{b:05d}XX0000Z"
        n_addr = rng.integers(1, 3)
        for s in range(rng.integers(1, 12)):
            ref = f"{bref}{s:04d}AA"
            addr = None if (b == 3 and s == 0) else f"CL TEST {rng.integers(1, n_addr + 1)}"
            span = 2 if rng.random() < 0.15 else 1          # duplexes, listed per floor
            start = rng.integers(0, len(floors) - span + 1)
            use = uses[rng.integers(0, len(uses))]
            for k in range(span):
                fl = floors[start + k]
                rows.append({
                    "building_reference": bref,
                    "building_space_reference": ref,
                    "building_space_address": addr,
                    "building_space_inner_address": f"{fl} {rng.integers(1, 4):02d}",
                    "building_space_floor_name": fl,
                    "building_space_inferred_use_type": use,
                    "building_space_detailed_use_type": "Housing" if use == "Residential" else "Other",
                    "building_space_typology_category": ["A", "B", "C", "1", "2", None][rng.integers(0, 6)],
                    "building_space_effective_year": float(rng.integers(1900, 2020)),
                    "building_space_area_with_communal": round(float(rng.uniform(20, 200)), 3),
                    "building_space_area_without_communal": round(float(rng.uniform(15, 180)), 3),
                    "building_space_communal_area": round(float(rng.uniform(0, 20)), 3),
                    "building_space_economic_value": round(float(rng.uniform(1e4, 3e5)), 3),
                })
    rows.append({**rows[0], "building_reference": None})    # dropped, as by groupby
    return pd.DataFrame(rows)


def _norm(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return round(float(v), 9)
    return v


def _close(p, q):
    """Equal, floats to the last rounded digit: a mean that lands on a .xx5 tie
    can round either way depending on the summation order (grouped vs per
    building), e.g. 200933.32 vs 200933.33."""
    if isinstance(p, list) and isinstance(q, list):
        return len(p) == len(q) and all(_close(x, y) for x, y in zip(p, q))
    if isinstance(p, dict) and isinstance(q, dict):
        return p.keys() == q.keys() and all(_close(p[k], q[k]) for k in p)
    if isinstance(p, float) and isinstance(q, float):
        return abs(p - q) <= max(0.0101, 1e-9 * abs(p))
    return p == q


def _assert_same(a, b):
    assert list(a.columns) == list(b.columns) and len(a) == len(b)
    for c in a.columns:
        x, y = [_norm(v) for v in a[c]], [_norm(v) for v in b[c]]
        bad = [i for i, (p, q) in enumerate(zip(x, y)) if not _close(p, q)]
        assert not bad, (c, x[bad[0]], y[bad[0]])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vectorised_matches_per_building(seed):
    df = _spaces(seed)
    parts = [bi.aggregate_CAT_file_building_spaces(building_CAT_df=sub)
             for _, sub in df.groupby("building_reference", sort=False)]
    loop = {k: pd.concat([p[k] for p in parts], ignore_index=True) for k in ("by_floors", "building")}
    new = bi.aggregate_CAT_building_spaces_all(df)
    _assert_same(loop["by_floors"], new["by_floors"])
    _assert_same(loop["building"], new["building"])
    final_loop = bi._dedup_br_building_spaces_lists(bi._strip_per_space_leak_columns(
        bi._br_aggregate_from_agg_CAT(loop, compute_thermal_zones=False)))
    _assert_same(final_loop.reset_index(drop=True), bi.br_attributes_from_CAT(df).reset_index(drop=True))


def test_empty_inputs():
    out = bi.aggregate_CAT_building_spaces_all(pd.DataFrame(columns=["building_reference"]))
    assert out["by_floors"].empty and out["building"].empty
    assert list(bi.br_attributes_from_CAT(None).columns) == ["building_reference"]


@pytest.mark.parametrize("seed", [0, 3])
def test_fast_br_maps_match_agg_op(seed):
    agg = bi.aggregate_CAT_building_spaces_all(_spaces(seed, n_buildings=40))
    fast = bi._br_aggregate_from_agg_CAT(agg, compute_thermal_zones=True, fast=True)
    slow = bi._br_aggregate_from_agg_CAT(agg, compute_thermal_zones=True, fast=False)
    assert list(fast.columns) == list(slow.columns)
    for c in fast.columns:
        a, b = fast[c].tolist(), slow[c].tolist()
        assert a == b, c                              # values and key order
        assert [list(x) if isinstance(x, dict) else x for x in a] == \
               [list(x) if isinstance(x, dict) else x for x in b], c
        # Same key / value types (np.int32 floors, np.float64 values ...).
        def types(v):
            if isinstance(v, dict):
                return [(type(k).__name__, types(x)) for k, x in v.items()]
            if isinstance(v, list):
                return [types(x) for x in v]
            return type(v).__name__
        assert [types(x) for x in a] == [types(x) for x in b], c
