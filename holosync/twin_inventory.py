"""Complete initialized obstacle maps, shared by the live and replay twins."""
from collections import Counter

from .rgb_stack9 import COLORS, cube_count, site_count


def require_sites(layout):
    sites = layout.get("sites", ())
    ids = {s["id"] for s in sites}
    if (len(sites) not in (3, 4) or len(ids) != len(sites)
            or tuple(layout.get("layers_bottom_to_top", COLORS)) != COLORS):
        raise ValueError("Expected three or four distinct RGB stack sites")
    return ids


def require_inventory(layout, items, *, key="id", geometry_only=False):
    """Count initialized slots, not visible detections in one exposure."""
    # Legacy offline tool tests define just a plane datum, not a station.
    if (geometry_only and "station_id" not in layout and "layers_bottom_to_top" not in layout
            and len(layout["sites"]) == 1):
        layout = {}  # geometry-only default of three RGB sets
    else:
        require_sites(layout)
    if (len(items) != cube_count(layout) or len({item[key] for item in items}) != len(items)
            or Counter(item["color"] for item in items) != dict.fromkeys(COLORS, site_count(layout))):
        raise ValueError("Incomplete or contradictory inventory for the selected layout")


def require_source(cubes, color):
    sources = [c for c in cubes if c["is_source"]]
    if (len(sources) != 1 or not sources[0]["visible"]
            or (color is not None and sources[0]["color"] != color)):
        raise ValueError("Expected a single live pick source of the requested color")
    return sources[0]
