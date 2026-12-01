"""Non-manifold cell complex for building spaces (``hypercadaster_ES.topology``).

Pure-geometry tests on synthetic prisms — no cadastral data, no topologicpy
(the module is an independent MIT reimplementation of the concept).
"""
import math

import pytest
from shapely.geometry import Polygon

from hypercadaster_ES import topology as T


def _rect(x0, y0, x1, y1, z0, z1, name, floor, floor_bc="Ground"):
    return {"name": name, "poly": Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]),
            "z0": z0, "z1": z1, "floor": floor, "floor_bc": floor_bc}


def test_no_topologic_import():
    # The module must not import the AGPL topologic kernel (only mention it in the
    # docstring explaining why). Check for real import statements + runtime modules.
    import re
    import sys
    import hypercadaster_ES.topology as mod
    src = open(mod.__file__).read()
    assert not re.search(r"^\s*(import|from)\s+topologic", src, re.MULTILINE)
    assert "topologicpy" not in sys.modules and "topologic_core" not in sys.modules


def test_shared_wall_is_one_interior_face_with_two_cells():
    # Two rooms sharing the x=5 edge.
    prisms = [_rect(0, 0, 5, 10, 0, 3, "A", 0), _rect(5, 0, 10, 10, 0, 3, "B", 0)]
    cx = T.CellComplex.from_prisms(prisms)
    iw = [f for f in cx.interior_walls() if {f.cell_a, f.cell_b} == {"A", "B"}]
    assert len(iw) == 1
    assert iw[0].geometry.length == pytest.approx(10.0, abs=0.1)
    assert cx.graph.has_edge("A", "B")           # adjacency recorded


def test_roof_equals_uncovered_top():
    # One room, plus a smaller room stacked on half of it → roof only over the
    # uncovered half.
    prisms = [_rect(0, 0, 10, 10, 0, 3, "A", 0, "Ground"),
              _rect(0, 0, 5, 10, 3, 6, "B", 1, "Outdoors")]
    cx = T.CellComplex.from_prisms(prisms)
    roof_a = sum(f.geometry.area for f in cx.roofs() if f.cell_a == "A")
    assert roof_a == pytest.approx(50.0, abs=1.0)     # the half not under B
    # B fully covers its half of A → a floor/ceiling slab pair, no A-roof there.
    slabs = [f for f in cx.faces if f.kind == "slab" and {f.cell_a, f.cell_b} == {"A", "B"}]
    assert sum(f.geometry.area for f in slabs) == pytest.approx(50.0, abs=1.0)


def test_roof_keeps_every_piece_around_a_narrower_storey():
    # A shop with a narrower storey across its middle: the uncovered top is two
    # separate strips, and BOTH must be roof (not just the larger one).
    prisms = [_rect(0, 0, 20, 10, 0, 5, "S", 0, "Ground"),
              _rect(4, 0, 14, 10, 5, 8, "D", 1, "Outdoors")]
    cx = T.CellComplex.from_prisms(prisms)
    assert sum(f.geometry.area for f in cx.roofs()
               if f.cell_a == "S") == pytest.approx(100.0, abs=1.0)


def test_idf_roof_keeps_every_piece_around_a_narrower_storey(monkeypatch):
    from shapely.geometry import MultiPolygon
    from hypercadaster_ES import energy
    made = []
    monkeypatch.setattr(energy, "_add_surface",
                        lambda idf, name, stype, zone, verts, bc, bc_obj="":
                        made.append(verts))
    roof = MultiPolygon([Polygon([(0, 0), (4, 0), (4, 10), (0, 10)]),
                         Polygon([(14, 0), (20, 0), (20, 10), (14, 10)])])
    energy._add_horizontal(None, "S_roof", "Roof", "S", roof, 5.0, "Outdoors", "",
                           down=False)
    area = sum(Polygon([(x, y) for x, y, _z in v]).area for v in made)
    assert area == pytest.approx(100.0, abs=0.5)


def test_space_in_a_hole_of_another_shares_one_interior_wall():
    # A core standing in a hole of the basement garage: the ring between them is
    # their shared interior wall, not an exterior wall on each side.
    hole = [(8, 4), (12, 4), (12, 6), (8, 6)]
    garage = {"name": "G", "poly": Polygon([(0, 0), (20, 0), (20, 10), (0, 10)], [hole]),
              "z0": -3, "z1": 0, "floor": -1, "floor_bc": "Ground"}
    core = {"name": "C", "poly": Polygon(hole), "z0": -3, "z1": 0, "floor": -1,
            "floor_bc": "Ground"}
    cx = T.CellComplex.from_prisms([garage, core])
    iw = sum(f.geometry.length for f in cx.interior_walls()
             if {f.cell_a, f.cell_b} == {"G", "C"})
    assert iw == pytest.approx(12.0, abs=0.1)
    assert not [f for f in cx.exterior_walls() if f.cell_a == "C"]


def test_patio_void_stays_open_with_walls_round_it():
    patio = [(8, 4), (12, 4), (12, 6), (8, 6)]
    ring = Polygon([(0, 0), (20, 0), (20, 10), (0, 10)], [patio])
    snapped, walls = T._arrange_floor([("A", ring)])
    assert snapped["A"].area == pytest.approx(192.0)          # patio not filled
    assert sum(ls.length for a, b, ls in walls if (a, b) == ("A", None)) \
        == pytest.approx(72.0)                                 # 60 outline + 12 patio


def test_exterior_walls_trace_the_perimeter():
    prisms = [_rect(0, 0, 5, 10, 0, 3, "A", 0), _rect(5, 0, 10, 10, 0, 3, "B", 0)]
    cx = T.CellComplex.from_prisms(prisms)
    ext = sum(f.geometry.length for f in cx.exterior_walls())
    assert ext == pytest.approx(40.0, abs=0.2)        # perimeter of the 10x10 union


def test_snap_resolves_overlap_watertight():
    # A and B overlap by 0.02 m; snapping must split the shared edge cleanly so
    # their areas sum to the footprint with no double-count.
    a = Polygon([(0, 0), (5.02, 0), (5.02, 10), (0, 10)])
    b = Polygon([(5, 0), (10, 0), (10, 10), (5, 10)])
    snapped = T.snap_floor_polys({"A": {0: a}, "B": {0: b}})
    total = snapped["A"][0].area + snapped["B"][0].area
    assert total == pytest.approx(100.0, abs=0.5)
    assert snapped["A"][0].intersection(snapped["B"][0]).area < 0.01


def test_adjacency_graph_only_links_touching_spaces():
    # A touches B; C is detached far away → no edge to A or B.
    prisms = [_rect(0, 0, 5, 10, 0, 3, "A", 0), _rect(5, 0, 10, 10, 0, 3, "B", 0),
              _rect(40, 0, 50, 10, 0, 3, "C", 0)]
    cx = T.CellComplex.from_prisms(prisms)
    assert cx.graph.has_edge("A", "B")
    assert not cx.graph.has_edge("A", "C")
    assert not cx.graph.has_edge("B", "C")


def test_nearly_collinear_shared_edge_stays_one_interior_wall():
    # Two rooms whose shared edge differs by float noise and a stray vertex: noded
    # raw, they bound a hair-thin sliver and the shared edge came out as two
    # EXTERIOR walls. It must be one interior wall, and no exterior wall may run
    # along it.
    a = Polygon([(0, 0), (5, 0), (5, 4), (0, 4)])
    b = Polygon([(5 + 1e-7, 0), (10, 0), (10, 4), (5 - 1e-7, 4), (5 + 3e-3, 2)])
    _snapped, walls = T._arrange_floor([("A", a), ("B", b)])
    inner = [ls for ka, kb, ls in walls if kb is not None]
    assert sum(ls.length for ls in inner) == pytest.approx(4.0, abs=0.05)
    outer_on_x5 = [ls for ka, kb, ls in walls if kb is None
                   and all(abs(x - 5) < 0.05 for x, _y in ls.coords)]
    assert not outer_on_x5
