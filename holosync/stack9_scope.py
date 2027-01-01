"""Compare fused observations with inventory in the space used by one Stack9 move."""
from collections import Counter
import math

import numpy as np

from .rizon_stack9_motion import TRAVEL_GAP_MM
from .stack9_pick_plan import FingerClearance


class TransferScope:
    """Vertical pick/place columns and the remaining high, horizontal TCP segments.

    All coordinates here are OTS mm. This screens observed cubes, not the robot
    links, people, or arbitrary objects outside the color detector.
    """

    def __init__(self, layout, geometry, move, home_ots_mm=None, checkpoint=None):
        self.normal = np.asarray(layout["table_normal_xyz"])
        self.side = 1000 * layout["cube_side_m"]
        self.clearance = FingerClearance(geometry, self.side, self.normal)
        self.tol = 1000 * min(layout["observation_tolerance_m"].values())
        self.source = 1000 * np.asarray(move["source_center_ots_m"])
        self.target = 1000 * np.asarray(move["place_center_ots_m"])
        self.datum = 1000 * np.asarray(next(s["surface_center_xyz"] for s in layout["sites"]
                                             if s["id"] == "S1"))
        # _transit_plane raises the TCP by at least max(tool extension, grasp
        # height) above this plane. Allow for uncertainty in observed height.
        self.floor = 3 * self.side + TRAVEL_GAP_MM
        self.height_tol = 1000 * layout["observation_tolerance_m"]["height"]
        self.planar_tol = 1000 * layout["observation_tolerance_m"]["planar"]
        self.other_bases = [1000 * np.asarray(s["surface_center_xyz"]) + .5 * self.side * self.normal
                            for s in layout["sites"] if s["id"] != move["site"]]
        self.segments = [("carry", self.source, self.target)]
        self.extra_targets = ()
        if "s4_trial" in move:
            from .stack9_green_trial import validate_trial_move
            self.extra_targets = (1000*validate_trial_move(layout,move),
                                  1000*np.asarray(move["s4_trial"]["support_goal_ots_m"]))
            self.segments.extend(("carry",self.source,p) for p in self.extra_targets)
        elif "nominal_stack" in move:
            from .stack9_nominal import validate_nominal_move, placement_reference
            self.extra_targets = (1000*validate_nominal_move(layout,move),
                                  1000*np.asarray(placement_reference(move)))
            self.segments.extend(("carry",self.source,p) for p in self.extra_targets)
        if home_ots_mm is not None:
            home = np.asarray(home_ots_mm, dtype=float)
            if home.shape != (3,) or not np.isfinite(home).all():
                raise ValueError("Invalid Stack9 Home coordinates")
            if checkpoint != "down_to_source":
                self.segments.append(("above_source", home, self.source))
            self.segments.append(("return_overhead", self.target, home))
            self.segments.extend(("return_overhead",p,home) for p in self.extra_targets)

    def region(self, point):
        p = np.asarray(point, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("Invalid cube position in transfer review")
        if self.clearance.blocks(self.source, p):
            return "pick"
        if self.clearance.blocks(self.target, p) or any(self.clearance.blocks(t,p) for t in self.extra_targets):
            return "place"
        if (p - self.datum) @ self.normal + self.side / 2 + self.height_tol < self.floor:
            return None
        for name, start, end in self.segments:
            delta = end - start
            span = delta - (delta @ self.normal) * self.normal
            length_sq = float(span @ span)
            fraction = min(1., max(0., float((p - start) @ span) / length_sq)) if length_sq else 0.
            if self.clearance.blocks(start + fraction * span, p):
                return name
        return None

    def _at_base(self, point, center):
        delta = point - center
        rise = delta @ self.normal
        return abs(rise) <= self.height_tol and np.linalg.norm(delta - rise * self.normal) <= self.planar_tol

    def _other_red(self, point, known, tracks):
        # Apply the existing site tolerances to both the reference and the
        # measurement. This only explains a remote red, never a local support.
        def count(items, center):
            return sum(t["color"] == "red" and self._at_base(t["xyz_mm"], center) for t in items)
        return any(self._at_base(point, center) and count(known, center) == count(tracks, center) == 1
                   for center in self.other_bases)

    def review(self, inventory, samples, *, hidden_base=False):
        """An unexplained remote point is evidence for replanning, never a new pick."""
        known = inventory["tracks"]
        deferred, conflicts = [], []
        for sample in samples:
            seen = set()
            handles = Counter(t["object_id"] for t in sample["tracks"])
            for track in sample["tracks"]:
                pos, color, handle = track["xyz_mm"], track["color"], track["object_id"]
                region = self.region(pos)
                distances = [(math.dist(pos, ref["xyz_mm"]), i) for i, ref in enumerate(known)
                             if ref["color"] == color]
                matched = [i for d, i in distances if d <= self.tol]
                unique = len(matched) == 1 and matched[0] not in seen and handles[handle] == 1
                seen.update(matched)
                if unique and region in (None, "pick", "place"):
                    continue
                # A previously confirmed base is only usable if a newly seen
                # red elsewhere cannot be the missing support.
                if (not region and hidden_base and color == "red"
                        and not self._other_red(pos, known, sample["tracks"])):
                    region = "unaccounted_red"
                record = dict(observed_at_s=sample["observed_at_s"], object_id=handle,
                              color=color, xyz_mm=pos, region=region,
                              nearest_same_color_mm=round(min(distances)[0], 3) if distances else None)
                (conflicts if region else deferred).append(record)
        return dict(spacing_mm=self.clearance.spacing_mm, transit_floor_mm=self.floor,
                    segments=[name for name, _, _ in self.segments],
                    deferred_count=len(deferred), last_deferred=deferred[-1] if deferred else None,
                    conflicts=conflicts)
