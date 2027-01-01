"""Session-only measured column anchors. No station changes or motion grants."""
from copy import deepcopy
import json
import math

import numpy as np


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class _ReviewedLayout(dict):
    """A local view, never reconstructed by trusting JSON fields in a move or layout."""

    def __init__(self, registered, derived, shifted):
        super().__init__(derived)
        self._registered = _encode(registered)
        self._derived = deepcopy(derived)
        self._encoded_view = _encode(derived)
        self._shifted = frozenset(shifted)
        # Reused by every candidate and every swept-path sample. Do not
        # decode the entire station survey in the camera observation loop.
        self._bounds = tuple(
            (s["id"],tuple(1000*np.asarray(s["surface_center_xyz"])),
             tuple(1000*(np.asarray(local["surface_center_xyz"])-s["surface_center_xyz"])))
            for s, local in zip(registered["sites"],derived["sites"],strict=True) if s["id"] in shifted)

    def _check(self):
        if self != self._derived:
            raise ValueError("Modified Stack9 reviewed geometry")


def registered_layout(layout):
    """Get unaltered station geometry for profile binding and absolute checks."""
    if isinstance(layout, _ReviewedLayout):
        if _encode(layout) != layout._encoded_view:
            raise ValueError("Modified Stack9 reviewed geometry")
        return json.loads(layout._registered)
    return layout


def reviewed_sites(layout):
    """Only the sites that actually moved relative to the registered centre."""
    if isinstance(layout, _ReviewedLayout):
        layout._check()
        return layout._shifted
    return frozenset()


def reviewed_bounds_mm(layout):
    """Immutable (site, registered XYZ, lateral and panel shift) tuples."""
    if isinstance(layout, _ReviewedLayout):
        layout._check()
        return layout._bounds
    return ()


def _nominal_red(base,key,receipt,rules,red):
    """Bind camera-only and overlapping-source receipts to the original survey."""
    from .stack9_nominal import PROFILE, _reference
    target, predicted, _ = _reference(base,dict(site=key,layer=1,color="red"))
    target, predicted = 1000*target, 1000*predicted
    source = np.asarray(receipt["source_mm"],dtype=float)
    if (receipt["layer"]!=1 or receipt.get("profile")!=PROFILE or receipt.get("entry_authorized") is not False
            or not math.dist(receipt["target_mm"],target)<=1.e-6
            or not math.dist(receipt["predicted_mm"],predicted)<=1.e-6
            or not math.dist(receipt["xyz_mm"],red)<=1.e-6
            or not rules.within(red-predicted)
            or source.shape!=(3,) or not np.isfinite(source).all()
            or not receipt["first_exposure_s"]<receipt["observed_at_s"]==receipt["verified_at_s"]):
        raise ValueError(f"Invalid nominal red evidence at {key}")
    if receipt.get("source_overlap"):
        if (receipt["source_overlap"] is not True or receipt.get("source")!="operator_and_camera"
                or not receipt["done_at_s"]<receipt["first_exposure_s"]
                or receipt.get("source_clear_frames")!=0 or receipt.get("exclusive_target_frames")!=7
                or rules.lateral(red-source)>rules.side/2 or rules.lateral(source-predicted)>rules.side/2
                or rules.lateral(source-target)<=rules.limit):
            raise ValueError(f"Invalid named overlapping release at {key}")
    elif (receipt["source_clear_frames"]!=7 or rules.lateral(red-source)<=rules.side/2
          or receipt.get("source") not in ("camera","operator_and_camera")):
        raise ValueError(f"Unverified empty source at {key}")


def _validate(key, receipt, colors, rules, origin, base):
    """Validate the geometric evidence again at the boundary of the task planner."""
    if not isinstance(receipt, dict):
        raise ValueError("Expected measured-layer receipt")
    layer = receipt.get("layer")
    frames = receipt.get("source_clear_frames")
    done, verified = receipt.get("done_at_s"), receipt.get("verified_at_s")
    camera = receipt.get("source")=="camera"
    overlap = receipt.get("source_overlap") is True
    if camera:
        done = receipt.get("after_transfer_s")
        if ("done_at_s" in receipt or type(done) not in (float,int)
                or type(receipt.get("first_exposure_s")) not in (float,int)
                or not 0. <= done < receipt["first_exposure_s"]):
            raise ValueError(f"Invalid camera-only release window at {key}")
    offset = receipt.get("site_planar_mm")
    if (receipt.get("scope") != "measured_layer" or receipt.get("site") != key
            or type(layer) is not int or not 1 <= layer <= 3 or receipt.get("color") != colors[layer-1]
            or receipt.get("motion_authorized") is not False
            or type(frames) is not int or (frames < 7 and not overlap)
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in (done, verified, offset))
            or not 0 <= done <= verified or not 0 <= offset <= rules.limit):
        raise ValueError(f"Invalid measured-layer receipt at {key}")
    points = np.asarray(receipt.get("centers_mm"), dtype=float)
    if (points.shape != (layer, 3) or not np.isfinite(points).all()
            or not rules.chain(points) or any(
                rules.lateral(p-origin) > rules.limit or
                abs((p-origin) @ rules.normal - (i+.5)*rules.side) > rules.height
                for i,p in enumerate(points))):
        raise ValueError(f"Measured supports outside registered column at {key}")
    if camera or overlap or "predicted_mm" in receipt:
        try:
            _nominal_red(base,key,receipt,rules,points[0])
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"Incomplete nominal red evidence at {key}") from exc
    return points


def reviewed_layout(layout, receipts):
    """Replace, never accumulate, local references from the latest verified receipts.

    A named review or a seven-frame nominal red measurement can anchor a
    column within the original half-side limit. Upper layers never recenter it.
    Keep measured XYZ separate from the projected panel point used for height.
    """
    from .stack9_column import ColumnRules

    base = registered_layout(layout)
    if not receipts:
        return base
    if not isinstance(receipts, dict):
        raise ValueError("Expected site-keyed Stack9 receipts")
    survey = None
    if base.get("layout_kind") == "surveyed_panels":
        from .stack9_station_profile import survey_for, check_footprint
        survey = survey_for(base)
    rules = ColumnRules(base)
    derived = deepcopy(base)
    sites = {s["id"]:s for s in derived["sites"]}
    if not receipts.keys() <= sites.keys():
        raise ValueError("Unknown site in measured-layer receipts")
    shifted = set()
    for key, receipt in receipts.items():
        origin = 1000*np.asarray(sites[key]["surface_center_xyz"])
        points = _validate(key, receipt, base["layers_bottom_to_top"], rules, origin,base)
        if survey is not None and not all(check_footprint(base, survey, p*.001) for p in points):
            raise ValueError(f"Measured support crosses panel, seam or QR at {key}")
        red = points[0]
        if rules.lateral(red-origin) <= rules.planar:
            continue
        if survey is not None:
            center = survey.project(red)["surface_center_xyz"]
        else:
            center = ((red - rules.normal*((red-origin) @ rules.normal))*.001).tolist()
        if not all(rules.candidate(p-1000*np.asarray(center), i) for i,p in enumerate(points)):
            raise ValueError(f"Measured supports outside reviewed column at {key}")
        sites[key]["surface_center_xyz"] = center
        shifted.add(key)
    if not shifted:
        return base
    anchors = [1000*np.asarray(s["surface_center_xyz"]) for s in sites.values()]
    if any(rules.lateral(a-b) < 2*rules.side for i,a in enumerate(anchors) for b in anchors[:i]):
        raise ValueError("Overlapping Stack9 reviewed site footprints")
    return _ReviewedLayout(base, derived, shifted)
