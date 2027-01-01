"""Stack9 column geometry in table coordinates. All public distances are mm."""
import math

import numpy as np

from .stack9_reviewed_layout import reviewed_bounds_mm


class ColumnRules:
    """The site anchors red. Each higher cube needs its actual lower neighbour.

    A candidate band is not a support test: validate the ordered chain as well.
    The height band at each level keeps a floating column from drifting upwards.
    """
    def __init__(self, layout):
        self.normal = np.asarray(layout["table_normal_xyz"],dtype=float)
        self.side = 1000*layout["cube_side_m"]
        self.planar = 1000*layout["observation_tolerance_m"]["planar"]
        self.height = 1000*layout["observation_tolerance_m"]["height"]
        self.limit = 1000*layout.get("max_stack_offset_m",layout["cube_side_m"]/2)
        if not math.isfinite(self.limit) or not self.planar <= self.limit <= self.side/2:
            raise ValueError("Stack offset limit must be between the planar tolerance and half the cube side")
        self.original, self.shifts = {}, {}
        for key,origin,shift in reviewed_bounds_mm(layout):
            self.original[key], self.shifts[key] = np.asarray(origin), np.asarray(shift)
        self.reviewed = self.original.keys()

    def inside_registered(self, site, point, level):
        """Local bands cannot extend the original absolute offset or height limits."""
        if site not in self.original:
            return True
        d = np.asarray(point) - self.original[site]
        return (self.lateral(d) <= self.limit
                and abs(d @ self.normal - (level+.5)*self.side) <= self.height)

    def radius(self, level):
        """Zero-based candidate layer. Only red is registered to the tighter site circle."""
        return self.planar if level == 0 else self.limit

    def lateral(self, delta):
        return float(np.linalg.norm(delta - (delta @ self.normal)*self.normal))

    def candidate(self, delta, level, site=None):
        """Delta starts at the local centre. A reviewed site must fit both references."""
        if site in self.shifts:
            original_delta = delta + self.shifts[site]
            if (self.lateral(original_delta) > self.limit
                    or abs(original_delta @ self.normal - (level+.5)*self.side) > self.height):
                return False
        return (abs(delta @ self.normal - (level+.5)*self.side) <= self.height
                and self.lateral(delta) <= self.radius(level))

    def within(self, delta):
        return abs(delta @ self.normal) <= self.height and self.lateral(delta) <= self.planar

    def aligned(self, lower, upper):
        return self.within(np.subtract(upper,lower)-self.side*self.normal)

    def bounded(self, red, top):
        return self.lateral(np.subtract(top,red)) <= self.limit

    def chain(self, points):
        """Points are consecutive, already assigned to their individual site bands."""
        return (all(self.aligned(a,b) for a,b in zip(points,points[1:]))
                and (len(points)<3 or self.bounded(points[0],points[2])))

    def height_consensus(self, points, stamps):
        """Review one isolated *gap* reading in seven measured, correctly assigned columns.

        Absolute layer heights, planar alignment and the most recent gap remain
        strict. The median is evidence about spacing, never a substitute pose.
        The single suspect gap must lie within 1 mm of the in-band median.
        """
        p = np.asarray(points, dtype=float)
        if (p.shape not in ((7, 2, 3), (7, 3, 3)) or not np.isfinite(p).all()
                or len(stamps) != 7 or not all(a < b for a,b in zip(stamps, stamps[1:]))):
            return None
        edges = np.diff(p, axis=1)
        gaps = edges @ self.normal
        bad = np.argwhere(np.abs(gaps-self.side) > self.height)
        if len(bad) != 1:
            return None
        j, edge = map(int, bad[0])
        values = gaps[:,edge]
        median = float(np.median(values))
        if (j in (0, 6) or abs(median-self.side) > self.height or abs(values[j]-median) > 1.
                or np.any(np.linalg.norm(edges - gaps[...,None]*self.normal,axis=2) > self.planar)
                or np.any(np.linalg.norm(p[:,None]-p[None,:],axis=3) > min(self.planar,self.height))
                or (p.shape[1] == 3 and any(not self.bounded(r[0], r[2]) for r in p))):
            return None
        return dict(layers=[edge+1,edge+2], exposures_s=list(stamps), suspect_exposure_s=stamps[j],
                    gaps_mm=values.tolist(), median_mm=median, side_mm=self.side, tolerance_mm=self.height)
