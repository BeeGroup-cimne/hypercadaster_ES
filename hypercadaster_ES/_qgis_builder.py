# -*- coding: utf-8 -*-
"""Write a QGIS project from the manifest that
:func:`hypercadaster_ES.aggregation.write_qgis_project` prepares.

Runs under QGIS's own Python (PyQGIS), not hypercadaster's venv, and imports
nothing from hypercadaster::

    /usr/bin/python3 hypercadaster_ES/_qgis_builder.py manifest.json

Manifest (JSON)::

    {"project": "/out/name.qgz", "crs": "EPSG:25831", "title": "...",
     "extent": [xmin, ymin, xmax, ymax],
     "groups": [{"name": "grid_100m", "expanded": true, "visible": true,
                 "layers": [{"name": "LST", "type": "vector", "source": "/out/name.gpkg",
                             "layer": "grid_100m", "style": "graduated",
                             "params": {...}, "visible": true,
                             "group": "Heat stress", "years": [2023, 2024, 2025]},
                            ...]}],
     "temporal": {"start": 2023, "end": 2025}}

A layer's ``group`` puts it in a subgroup of its group (in the order they
first appear); ``overview`` (``{"source", "layer", "scale", "label",
"cells"}``) makes the map a group of two layers, the overview's coarser cells
zoomed out beyond 1:``scale`` and the layer's own from there in;
``max_scale`` draws a layer only from 1:``max_scale`` in; ``years`` makes it a temporal layer redrawn at every step of
the temporal controller (its expression reads ``@map_start_time``), and
``temporal`` sets the project's time range (1 January of ``start`` to 1
January of ``end``: the start of each step, a year per step, so the last one
is ``end``'s; to 31 December QGIS would add a step for the year after).

Paths are stored relative to the project, so the output folder can be moved.
"""

import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qgis.core import (  # noqa: E402
    Qgis, QgsApplication, QgsDateTimeRange, QgsClassificationEqualInterval, QgsClassificationJenks,
    QgsClassificationPrettyBreaks, QgsClassificationQuantile, QgsColorRampShader,
    QgsCoordinateReferenceSystem, QgsFillSymbol, QgsGradientColorRamp, QgsGradientStop,
    QgsGraduatedSymbolRenderer, QgsHillshadeRenderer, QgsMarkerSymbol, QgsPalettedRasterRenderer,
    QgsPalLayerSettings, QgsProject,
    QgsRasterLayer, QgsRasterShader, QgsRectangle, QgsReferencedRectangle, QgsRendererRange,
    QgsSingleBandPseudoColorRenderer, QgsSingleSymbolRenderer, QgsTextBufferSettings, QgsTextFormat,
    QgsVectorLayer, QgsVectorLayerSimpleLabeling, QgsWkbTypes,
)
from qgis.PyQt.QtCore import QDate, QDateTime, Qt, QTime  # noqa: E402
from qgis.PyQt.QtGui import QColor, QPainter  # noqa: E402

RAMPS = {
    "inferno": ["#000004", "#420a68", "#932667", "#dd513a", "#fca50a", "#fcffa4"],
    "magma": ["#000004", "#3b0f70", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"],
    "viridis": ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"],
    "rdylgn": ["#a50026", "#f46d43", "#fee08b", "#d9ef8b", "#66bd63", "#006837"],
    "greens": ["#f7fcf5", "#c7e9c0", "#74c476", "#238b45", "#00441b"],
    "blues": ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"],
    "reds": ["#fff5f0", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"],
    "ylorrd": ["#ffffcc", "#fed976", "#fd8d3c", "#e31a1c", "#800026"],
    "spectral": ["#9e0142", "#f46d43", "#fee08b", "#e6f598", "#66c2a5", "#5e4fa2"],
    "rdbu": ["#2166ac", "#67a9cf", "#d1e5f0", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"],
    # greenshadow's: low ground green, high ground brown to white.
    "elevation": ["#0b6e4f", "#57a773", "#c5d86d", "#f2e8cf", "#d4a373", "#8c5e34",
                  "#5c3d2e", "#ffffff"],
}

#: ICGC / ASPRS classes of the LiDAR, in greenshadow's names and colours.
LIDAR_CLASSES = {
    1: ("unclassified", "#b3b1a9"), 2: ("ground", "#c8a97e"),
    3: ("low vegetation", "#b5d99c"), 4: ("medium vegetation", "#6fa35c"),
    5: ("high vegetation", "#2d6a2e"), 6: ("building", "#d64541"),
    7: ("noise", "#ff00ff"), 8: ("model key point", "#8d8d8d"), 9: ("water", "#4a90d9"),
    12: ("overlap", "#9e9e9e"), 17: ("bridge", "#9d8fb5"),
    76: ("other constructions (76)", "#f39c12"), 77: ("other constructions", "#e67e22"),
}
METHODS = {
    "quantile": QgsClassificationQuantile, "equal": QgsClassificationEqualInterval,
    "jenks": QgsClassificationJenks, "pretty": QgsClassificationPrettyBreaks,
}


def _colours(name):
    return RAMPS.get(name, RAMPS["viridis"])


def _ramp(name):
    colours = _colours(name)
    stops = [QgsGradientStop(i / (len(colours) - 1), QColor(c))
             for i, c in enumerate(colours)][1:-1]
    return QgsGradientColorRamp(QColor(colours[0]), QColor(colours[-1]), False, stops)


def _label(lo, hi, p):
    if p.get("percent"):
        return f"{lo * 100:.0f} - {hi * 100:.0f} %"
    decimals = int(p.get("decimals", 0))
    sep = "," if p.get("grouping", True) else ""
    return f"{lo:{sep}.{decimals}f} - {hi:{sep}.{decimals}f} {p.get('unit', '')}".strip()


def style_graduated(layer, p):
    """Graduated fill over ``expression``. With ``breaks`` (class edges computed
    by the caller) the ranges are set as given; otherwise QGIS classifies. With
    ``zero_class``, a light-grey class for exactly 0 comes first (QGIS takes the
    first range holding a value, so 0 lands there and the rest in ``breaks``)."""
    if layer.geometryType() == QgsWkbTypes.PointGeometry:
        symbol = QgsMarkerSymbol.createSimple({"name": "circle", "color": "#888888",
                                               "size": str(p.get("size", 4)),
                                               "outline_color": "#222222",
                                               "outline_width": "0.3"})
    else:
        symbol = QgsFillSymbol.createSimple({"color": "#888888", "outline_color": "#ffffff",
                                             "outline_width": "0.05", "outline_style": "no"})
        symbol.setOpacity(p.get("alpha", 200) / 255.0)
    ramp = _ramp(p.get("ramp", "viridis"))
    breaks = p.get("breaks")
    if breaks:
        n = len(breaks) - 1
        ranges = []
        if p.get("zero_class"):
            s = symbol.clone()
            s.setColor(QColor("#e6e6e6"))
            ranges.append(QgsRendererRange(0.0, 0.0, s, "0"))
        for i in range(n):
            s = symbol.clone()
            s.setColor(ramp.color(i / (n - 1) if n > 1 else 1.0))
            ranges.append(QgsRendererRange(breaks[i], breaks[i + 1], s,
                                           _label(breaks[i], breaks[i + 1], p)))
        renderer = QgsGraduatedSymbolRenderer(p["expression"], ranges)
        renderer.setSourceSymbol(symbol)
        renderer.setSourceColorRamp(ramp)
    else:
        renderer = QgsGraduatedSymbolRenderer(p["expression"])
        renderer.setSourceSymbol(symbol)
        renderer.setClassificationMethod(METHODS.get(p.get("method"), QgsClassificationQuantile)())
        renderer.updateClasses(layer, int(p.get("classes", 7)))
        renderer.updateColorRamp(ramp)
        for i, r in enumerate(renderer.ranges()):
            renderer.updateRangeLabel(i, _label(r.lowerValue(), r.upperValue(), p))
    layer.setRenderer(renderer)
    if p.get("label"):
        _labels(layer, p["label"])


def _labels(layer, field):
    """Small labels of ``field`` with a white halo, beside the points."""
    fmt = QgsTextFormat()
    fmt.setSize(8)
    buf = QgsTextBufferSettings()
    buf.setEnabled(True)
    buf.setSize(0.8)
    buf.setColor(QColor("#ffffff"))
    fmt.setBuffer(buf)
    settings = QgsPalLayerSettings()
    settings.fieldName = field
    settings.setFormat(fmt)
    settings.dist = 1.5
    layer.setLabeling(QgsVectorLayerSimpleLabeling(settings))
    layer.setLabelsEnabled(True)


def style_pseudocolor(layer, p):
    """Single-band colours: with ``breaks`` (class edges computed by the
    caller) one discrete colour per class, labelled like the vector maps;
    otherwise a continuous ramp between ``lo`` and ``hi``."""
    breaks = p.get("breaks")
    if breaks and len(breaks) >= 2:
        lo, hi = float(breaks[0]), float(breaks[-1])
        ramp_q = _ramp(p.get("ramp", "viridis"))
        n = len(breaks) - 1
        items = [QgsColorRampShader.ColorRampItem(float(breaks[i + 1]),
                                                  ramp_q.color(i / (n - 1) if n > 1 else 1.0),
                                                  _label(breaks[i], breaks[i + 1], p))
                 for i in range(n)]
        ramp = QgsColorRampShader(lo, hi)
        ramp.setColorRampType(QgsColorRampShader.Discrete)
    else:
        lo, hi = float(p["lo"]), float(p["hi"])
        colours = _colours(p.get("ramp", "viridis"))
        n = len(colours)
        items = [QgsColorRampShader.ColorRampItem(lo + (hi - lo) * i / (n - 1), QColor(c),
                                                  f"{lo + (hi - lo) * i / (n - 1):.2f}")
                 for i, c in enumerate(colours)]
        ramp = QgsColorRampShader(lo, hi)
        ramp.setColorRampType(QgsColorRampShader.Interpolated)
    ramp.setColorRampItemList(items)
    ramp.setClip(False)
    shader = QgsRasterShader()
    shader.setRasterShaderFunction(ramp)
    renderer = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), int(p.get("band", 1)), shader)
    renderer.setClassificationMin(lo)
    renderer.setClassificationMax(hi)
    layer.setRenderer(renderer)


def style_elevation(layer, p):
    """An elevation (m) on the hypsometric ramp, continuous between ``lo`` and
    ``hi`` (its 2nd and 98th percentiles) and held at the end colours out to
    ``min`` and ``max``."""
    lo, hi = float(p["lo"]), float(p["hi"])
    colours = RAMPS["elevation"]
    n = len(colours)
    stops = [(lo + (hi - lo) * i / (n - 1), c) for i, c in enumerate(colours)]
    if p.get("min", lo) < lo:
        stops.insert(0, (float(p["min"]), colours[0]))
    if p.get("max", hi) > hi:
        stops.append((float(p["max"]), colours[-1]))
    decimals = 0 if hi - lo >= 2 * n else 1                  # flat ground: no repeated labels
    fn = QgsColorRampShader(stops[0][0], stops[-1][0])
    fn.setColorRampType(QgsColorRampShader.Interpolated)
    fn.setColorRampItemList([QgsColorRampShader.ColorRampItem(v, QColor(c), f"{v:,.{decimals}f} m")
                             for v, c in stops])
    fn.setClip(False)
    shader = QgsRasterShader()
    shader.setRasterShaderFunction(fn)
    renderer = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), int(p.get("band", 1)), shader)
    renderer.setClassificationMin(stops[0][0])
    renderer.setClassificationMax(stops[-1][0])
    layer.setRenderer(renderer)


def style_relief(layer, p):
    """A shaded relief of an elevation, multiplied over the layers below."""
    renderer = QgsHillshadeRenderer(layer.dataProvider(), int(p.get("band", 1)), 315.0, 45.0)
    renderer.setMultiDirectional(True)
    layer.setRenderer(renderer)
    layer.setBlendMode(QPainter.CompositionMode_Multiply)
    layer.setOpacity(0.55)


def style_lidar_class(layer, p):
    """The LiDAR classes present (``values``), by name."""
    classes = [QgsPalettedRasterRenderer.Class(v, QColor(colour), name) for v, (name, colour) in
               ((v, LIDAR_CLASSES.get(v, (f"class {v}", "#b3b1a9")))
                for v in p.get("values") or sorted(LIDAR_CLASSES))]
    layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), int(p.get("band", 1)), classes))


def style_outline(layer, p):
    """Polygons as outlines only (``colour``, ``width`` mm), labelled with
    ``label`` when given: a warning drawn over the maps under it."""
    symbol = QgsFillSymbol.createSimple({"color": "0,0,0,0", "outline_color": p.get("colour", "#e31a1c"),
                                         "outline_width": str(p.get("width", 0.8))})
    layer.setRenderer(QgsSingleSymbolRenderer(symbol))
    if p.get("label"):
        _labels(layer, p["label"])


STYLES = {"graduated": style_graduated, "pseudocolor": style_pseudocolor,
          "elevation": style_elevation, "relief": style_relief, "lidar_class": style_lidar_class,
          "outline": style_outline}


def _make_layer(spec):
    kind, name, source = spec["type"], spec["name"], spec["source"]
    if kind == "xyz":
        layer = QgsRasterLayer(source, name, "wms")
    elif kind == "raster":
        layer = QgsRasterLayer(source, name, "gdal")
    else:
        uri = source if not spec.get("layer") else f"{source}|layername={spec['layer']}"
        layer = QgsVectorLayer(uri, name, "ogr")
        if layer.isValid() and spec.get("subset"):
            layer.setSubsetString(spec["subset"])
    if not layer.isValid():
        print(f"warning: invalid layer {name!r}: {source}", file=sys.stderr)
        return None
    style = STYLES.get(spec.get("style") or "")
    if style is not None:
        try:
            style(layer, spec.get("params") or {})
        except Exception as exc:  # a style never stops the project
            print(f"warning: style {spec.get('style')} of {name!r}: {exc}", file=sys.stderr)
    if spec.get("max_scale"):
        # Drawn from this scale in (QGIS's "minimum" is the zoomed-out end).
        layer.setScaleBasedVisibility(True)
        layer.setMinimumScale(float(spec["max_scale"]))
        layer.setMaximumScale(0.0)
    if spec.get("years") and kind == "vector":
        props = layer.temporalProperties()
        props.setIsActive(True)
        props.setMode(Qgis.VectorTemporalMode.RedrawLayerOnly)
    return layer


def _year_start(year):
    # UTC: a local time would be stored (and stepped) as the previous
    # year's last hours east of Greenwich.
    return QDateTime(QDate(int(year), 1, 1), QTime(0, 0, 0), Qt.TimeSpec.UTC)


def _set_time(project, temporal):
    """The project's time range over ``temporal`` ``{start, end}`` years, a
    year per step, and the temporal controller in animation mode. The range
    runs from 1 January of the first year to 1 January of the last, the start
    of its step: QGIS counts a step per started year, so ending on 31 December
    would add a step for the year after the last."""
    ts = project.timeSettings()
    ts.setTemporalRange(QgsDateTimeRange(_year_start(temporal["start"]),
                                         _year_start(temporal["end"]), True, True))
    ts.setTimeStep(1)
    ts.setTimeStepUnit(Qgis.TemporalUnit.Years)
    ts.setFramesPerSecond(1)
    project.writeEntry("TemporalControllerWidget", "/NavigationMode",
                       int(Qgis.TemporalNavigationMode.Animated.value))


def _add_with_overview(project, parent, spec, layer, counts):
    """A map drawn from coarser cells zoomed out: a group named as the map with
    the overview layer (beyond 1:``scale``) and the cells (from it in), both
    checked, so the map is switched on and off as one."""
    ov = spec["overview"]
    scale = float(ov["scale"])
    ospec = {k: v for k, v in spec.items() if k not in ("overview", "max_scale")}
    ospec.update(source=ov["source"], layer=ov["layer"], name=f"{spec['name']} ({ov['label']})")
    olayer = _make_layer(ospec)
    layer.setName(f"{spec['name']} ({ov['cells']})")
    # QGIS: "minimum" is the zoomed-out end, 0 no limit.
    layer.setScaleBasedVisibility(True)
    layer.setMinimumScale(scale)
    layer.setMaximumScale(0.0)
    node = parent.addGroup(spec["name"])
    if olayer is not None:
        olayer.setScaleBasedVisibility(True)
        olayer.setMinimumScale(0.0)
        olayer.setMaximumScale(scale)
        project.addMapLayer(olayer, False)
        on = node.addLayer(olayer)
        on.setItemVisibilityChecked(True)
        on.setExpanded(False)
        counts["layers"] += 1
    else:
        counts["invalid"] += 1
    fn = node.addLayer(layer)
    fn.setItemVisibilityChecked(True)
    fn.setExpanded(False)
    return node


def build(manifest):
    project = QgsProject.instance()
    project.clear()
    crs = QgsCoordinateReferenceSystem(manifest["crs"])
    project.setCrs(crs)
    project.setTitle(manifest.get("title", ""))
    project.writeEntryBool("Paths", "/Absolute", False)
    counts = {"layers": 0, "invalid": 0}
    root = project.layerTreeRoot()
    for gspec in manifest["groups"]:
        group = root.addGroup(gspec["name"])
        group.setExpanded(gspec.get("expanded", False))
        group.setItemVisibilityChecked(gspec.get("visible", True))
        # One map at a time: checking a layer unchecks the others, so a map
        # never hides under another one of the same cells.
        group.setIsMutuallyExclusive(bool(gspec.get("exclusive", False)))
        subgroups = {}
        for spec in gspec.get("layers", []):
            layer = _make_layer(spec)
            if layer is None:
                counts["invalid"] += 1
                continue
            project.addMapLayer(layer, False)
            parent = group
            if spec.get("group"):
                parent = subgroups.get(spec["group"])
                if parent is None:
                    # Exclusive too: one map of the whole group at a time.
                    parent = subgroups[spec["group"]] = group.addGroup(spec["group"])
                    parent.setExpanded(False)
                    parent.setIsMutuallyExclusive(bool(gspec.get("exclusive", False)))
                    parent.setItemVisibilityChecked(False)
            if spec.get("overview"):
                node = _add_with_overview(project, parent, spec, layer, counts)
            else:
                node = parent.addLayer(layer)
            node.setItemVisibilityChecked(spec.get("visible", False))
            node.setExpanded(False)
            if spec.get("visible") and parent is not group:
                parent.setItemVisibilityChecked(True)
                parent.setExpanded(True)
            counts["layers"] += 1
    if manifest.get("temporal"):
        _set_time(project, manifest["temporal"])
    if manifest.get("extent"):
        project.viewSettings().setDefaultViewExtent(
            QgsReferencedRectangle(QgsRectangle(*manifest["extent"]), crs))
    if not project.write(manifest["project"]):
        raise RuntimeError(f"could not write {manifest['project']}: {project.error()}")
    return counts


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: _qgis_builder.py manifest.json", file=sys.stderr)
        return 2
    with open(argv[0], encoding="utf-8") as fh:
        manifest = json.load(fh)
    app = QgsApplication([], False)
    app.initQgis()
    try:
        counts = build(manifest)
    finally:
        QgsProject.instance().clear()
    print(f"{counts['layers']} layers ({counts['invalid']} invalid): {manifest['project']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
