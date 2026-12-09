"""Spatial area tracker for autonomous microscope navigation.

Provides fast exact overlap calculation for axis-aligned field-of-view (FOV)
rectangles without per-step CRS projection overhead, with transparent fallback
to GeoPandas when arbitrary polygon geometries are supplied.
"""

try:
    import geopandas as gpd
    HAS_GEOPANDAS = True
except ImportError:
    gpd = None
    HAS_GEOPANDAS = False


def _extract_rect_bounds(polygon):
    if hasattr(polygon, "bounds"):
        b = polygon.bounds
        if len(b) == 4:
            x0, y0, x1, y1 = (float(v) for v in b)
            rect_area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
            poly_area = getattr(polygon, "area", rect_area)
            if abs(poly_area - rect_area) <= 1e-4 * max(1.0, rect_area):
                return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), True
            return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), False
    if isinstance(polygon, (tuple, list)) and len(polygon) == 4:
        x0, y0, x1, y1 = (float(v) for v in polygon)
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), True
    return None, False


def _rect_union_area(rects):
    if not rects:
        return 0.0
    xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
    total = 0.0
    for i in range(len(xs) - 1):
        xl, xr = xs[i], xs[i + 1]
        dx = xr - xl
        if dx <= 0:
            continue
        intervals = sorted((r[1], r[3]) for r in rects if r[0] <= xl and r[2] >= xr)
        if not intervals:
            continue
        cy0, cy1 = intervals[0]
        covered = 0.0
        for y0, y1 in intervals[1:]:
            if y0 <= cy1:
                cy1 = max(cy1, y1)
            else:
                covered += cy1 - cy0
                cy0, cy1 = y0, y1
        covered += cy1 - cy0
        total += dx * covered
    return total


class ImagedAreaTracker:
    def __init__(self):
        self.crs = 'EPSG:3347'
        self._rects = []
        self._has_non_rect = False
        if HAS_GEOPANDAS:
            self.imaged_area = gpd.GeoDataFrame(columns=['geometry'], crs=self.crs)
        else:
            self.imaged_area = []

    def add_imaged_area(self, polygon):
        bounds, is_rect = _extract_rect_bounds(polygon)
        if bounds is not None:
            self._rects.append(bounds)
        if not is_rect:
            self._has_non_rect = True
        if HAS_GEOPANDAS and hasattr(polygon, "geom_type"):
            area = gpd.GeoDataFrame({'geometry': [polygon]}, crs=self.crs)
            self.imaged_area = self.imaged_area._append(area)
        elif isinstance(self.imaged_area, list):
            self.imaged_area.append(polygon)

    def check_area(self, new_area_polygon):
        bounds, is_rect = _extract_rect_bounds(new_area_polygon)
        if bounds is not None and is_rect and not self._has_non_rect:
            qx0, qy0, qx1, qy1 = bounds
            q_area = max(0.0, qx1 - qx0) * max(0.0, qy1 - qy0)
            if q_area <= 0.0 or not self._rects:
                return 0.0
            clipped = []
            for rx0, ry0, rx1, ry1 in self._rects:
                ix0, iy0 = max(qx0, rx0), max(qy0, ry0)
                ix1, iy1 = min(qx1, rx1), min(qy1, ry1)
                if ix1 > ix0 and iy1 > iy0:
                    clipped.append((ix0, iy0, ix1, iy1))
            return min(1.0, _rect_union_area(clipped) / q_area) if clipped else 0.0

        if HAS_GEOPANDAS and hasattr(self.imaged_area, "empty"):
            if self.imaged_area.empty:
                return 0.0
            new_area_gdf = gpd.GeoDataFrame({'geometry': [new_area_polygon]}, crs=self.crs)
            overlaps = gpd.overlay(new_area_gdf, self.imaged_area, how='intersection')
            if not overlaps.empty:
                overlaps = overlaps.to_crs(crs=self.crs)
                total_area = new_area_polygon.area
                total_overlap_area = overlaps.area.sum()
                return float(total_overlap_area / total_area) if total_area > 0 else 0.0
            return 0.0
        return 0.0

    def clear(self):
        self._rects.clear()
        self._has_non_rect = False
        if HAS_GEOPANDAS:
            self.imaged_area = gpd.GeoDataFrame(columns=['geometry'], crs=self.crs)
        else:
            self.imaged_area = []
