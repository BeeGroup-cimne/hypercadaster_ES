"""Groups of municipalities sized by memory (utils.kd_groups / split_municipalities)."""
import numpy as np
import pytest

from hypercadaster_ES import utils


def _municipalities(n=8, size=0.1, buildings=None):
    """An n x n grid of square municipalities of ``size`` degrees near 41.5 N."""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    lo = np.column_stack([1.0 + i.ravel() * size, 41.0 + j.ravel() * size])
    hi = lo + size
    x, y = (lo[:, 0] + hi[:, 0]) / 2, (lo[:, 1] + hi[:, 1]) / 2
    w = np.full(n * n, 1000.0) if buildings is None else np.asarray(buildings, float)
    km2 = utils._bbox_km2(lo, hi)
    return lo, hi, x, y, w, km2


def test_groups_fit_the_memory_budget():
    lo, hi, x, y, w, km2 = _municipalities()
    total = utils.estimate_memory_gb(w.sum(), float(utils._bbox_km2(lo.min(0), hi.max(0))))
    groups, est, alone = utils.kd_groups(lo, hi, x, y, w, km2, max_memory_gb=total / 3)
    assert len(groups) >= 3 and max(est) <= total / 3 and not alone
    # Every municipality once.
    assert sorted(np.concatenate(groups).tolist()) == list(range(len(w)))
    # A bigger budget: fewer groups.
    fewer, _, _ = utils.kd_groups(lo, hi, x, y, w, km2, max_memory_gb=total / 1.5)
    assert len(fewer) < len(groups)


def test_a_municipality_is_never_split():
    lo, hi, x, y, w, km2 = _municipalities(n=3, buildings=[1000] * 8 + [2_000_000])
    groups, est, alone = utils.kd_groups(lo, hi, x, y, w, km2, max_memory_gb=20.0)
    big = [g for g in groups if 8 in g]
    assert len(big) == 1 and list(big[0]) == [8] and alone == [8]
    assert groups[0].tolist() == [8]                        # the heaviest first
    assert all(e <= 20.0 for g, e in zip(groups, est) if 8 not in g)


def test_memory_helpers():
    assert utils.memory_limit_gb() > 0
    assert utils.memory_budget_gb(0.5) == pytest.approx(0.5 * utils.memory_limit_gb())
    assert utils.bbox_memory_gb([1.0, 41.0, 2.0, 42.0], 0) == pytest.approx(
        utils.MEMORY_MODEL["base_gb"] + utils.MEMORY_MODEL["gb_per_km2"] * 83.4 * 110.57, rel=0.01)
    with utils.peak_memory() as pm:
        a = np.ones(int(2e8))
        del a
    assert pm.gb is None or pm.gb >= 1.4
