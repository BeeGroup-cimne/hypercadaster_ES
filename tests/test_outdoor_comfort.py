"""Pedestrian heat stress (outdoor_comfort): the sky directions' weights, the
sun bins, the ray-march against the analytic sky view factor of a street
canyon, shade under a crown, and Tmrt / UTCI on reference cases (offline,
synthetic surfaces)."""
import numpy as np
import pandas as pd
import pytest

from hypercadaster_ES import outdoor_comfort as oc


def test_sky_direction_weights():
    az, alt, wh, wv = oc.sky_directions()
    assert len(az) == len(alt) == len(wh) == len(wv)
    assert wh.sum() == pytest.approx(1.0) and wv.sum() == pytest.approx(1.0)
    # The horizontal plane weighs the high sky most, a vertical side the low one.
    assert wh[alt > 60].sum() > wh[alt < 30].sum()
    assert wv[alt < 30].sum() > wv[alt > 60].sum()


def test_sun_bins():
    b, c = oc.sun_bins([90.0, 91.0, 180.0, 0.0], [10.0, 10.5, 60.0, -5.0], step_deg=3.0)
    assert b[0] == b[1] and b[2] != b[0] and b[3] == -1
    assert c.shape == (2, 2)
    assert np.all(c[:, 1] > 0)


def _canopy(dsm, crown=None):
    """A greenshadow-like canopy model: ``dsm`` opaque, ``crown`` an optional
    ``(mask, base, top)`` of high vegetation."""
    from types import SimpleNamespace
    ctop = np.zeros_like(dsm)
    cbase = np.zeros_like(dsm)
    cidx = np.full(dsm.shape, -1, np.int8)
    if crown is not None:
        m, base, top = crown
        ctop[m], cbase[m], cidx[m] = top, base, 2
    return SimpleNamespace(opaque=dsm.astype(np.float32), crown_top=ctop.astype(np.float32),
                           crown_base=cbase.astype(np.float32), class_index=cidx)


def test_canyon_sky_view_factor():
    pytest.importorskip("numba")
    # A long N-S street 20 m wide between 20 m high blocks (1 m pixels).
    H, W, h = 600, 400, 20.0
    dsm = np.zeros((H, W), np.float32)
    dsm[:, :190] = h
    dsm[:, 210:] = h
    az, alt, wh, wv = oc.sky_directions()
    mu = np.zeros((len(az), 3))
    lit, trans = oc.march_rays((np.array([300]), np.array([200])), np.array([oc.PEDESTRIAN_HEIGHT_M]),
                               _canopy(dsm), az, alt, mu)
    svf = float(trans[0] @ wh)
    # Infinite canyon, centre of the floor: cos(atan((H - z) / (W / 2))).
    expected = np.cos(np.arctan((h - oc.PEDESTRIAN_HEIGHT_M) / 10.0))
    assert svf == pytest.approx(expected, abs=0.05)
    # The sun straight down the street lights it; across it, low, it does not.
    lit, _ = oc.march_rays((np.array([300]), np.array([200])), np.array([oc.PEDESTRIAN_HEIGHT_M]),
                           _canopy(dsm), [180.0, 90.0], [30.0, 30.0], np.zeros((2, 3)))
    assert lit[0].tolist() == [1, 0]


def test_crown_shade():
    pytest.importorskip("numba")
    dsm = np.zeros((200, 200), np.float32)
    m = np.zeros_like(dsm, bool)
    m[95:106, 95:106] = True                    # a crown 11 m across, 4-10 m up
    mu = np.tile(oc.extinction(7) if _has_greenshadow() else [0.0, 0.0, 0.4], (1, 1))
    lit, trans = oc.march_rays((np.array([100]), np.array([100])), np.array([1.1]),
                               _canopy(dsm, (m, 4.0, 10.0)), [180.0], [89.0], mu)
    assert lit[0, 0] == 1                       # not opaque
    assert 0.0 < trans[0, 0] < 0.2              # but shaded by the leaves


def _has_greenshadow():
    try:
        import greenshadow.shader  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _tmrt(beam, psi_h, psi_v, ta=30.0, el=70.0, I=850.0, D=110.0, G=910.0, tg=20.0, tw=15.0,
          walls=1.0):
    l_sky = oc.sky_longwave(np.array([ta]), np.array([50.0]), np.array([0.05]))
    return float(oc.mean_radiant_temperature(
        ta=ta, I=I, D=D, G=G, sun_el=el, beam=np.array([beam]), psi_h=psi_h, psi_v=psi_v,
        l_sky=l_sky, tg=tg, tw=tw, sunlit_walls=walls, albedo_g=0.15, emis_g=0.95)[0])


def test_tmrt_reference_cases():
    open_ = (1.0, 0.0, 0.0)
    sun = _tmrt(1.0, open_, open_)
    tree = _tmrt(0.08, (0.2, 0.8, 0.0), (0.3, 0.7, 0.0))
    assert 50 < sun < 70                        # open summer noon
    assert 28 < tree < 38                       # under a dense crown
    assert sun - tree > 15
    night = _tmrt(0.0, open_, open_, el=-10, I=0, D=0, G=0, tg=0, tw=0)
    assert night < 30                           # the open sky cools at night


def test_utci_monotone_in_tmrt():
    pytest.importorskip("pythermalcomfort")
    u = oc.utci(np.array([30.0, 30.0, 30.0]), np.array([30.0, 45.0, 65.0]),
                np.array([1.0, 1.0, 1.0]), np.array([50.0, 50.0, 50.0]))
    assert np.all(np.diff(u) > 0)
    assert 30 < u[0] < 34 and u[2] > 37


def test_surface_heating():
    t = pd.date_range("2025-07-01 00:00", periods=24, freq="h", tz="Europe/Madrid")
    el = np.clip(70 * np.sin((np.arange(24) - 7) / 14 * np.pi), -20, None)
    tg = oc.surface_heating(t, el, np.ones(24), **{k: oc.GROUND["paved"][k] for k in ("tgk", "tstart", "tmax")})
    assert tg[:6].max() == 0 and tg[22:].max() == 0
    assert 13 <= int(np.argmax(tg)) <= 16
    assert 15 < tg.max() < 30
