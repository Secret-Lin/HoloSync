"""Survey two adjacent panels, with an ordered Motive perimeter and a single QR.

The camera and probe are in the same OTS revision. Workcell XY identifies the
panel. Only the probe determines the support height. All fit data is in mm.
"""
from dataclasses import dataclass, replace
import csv
import math
import numpy as np
from .spatial import RigidTransform, rotate


def last_perimeter(path, expected=12):
    """Read the final session only. Never fall back to an earlier complete run."""
    rows = None
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f, skipinitialspace=True):
            values = [item.strip() for item in row]
            if not any(values):
                continue
            if values[0] == "info":
                if values[1:] != ["Sample #", "X (in mm)", "Y (in mm)", "Z (in mm)", "RMSE (in mm)"]:
                    raise ValueError("Expected Motive XYZ and RMSE in mm")
                rows = []
            elif (rows is not None and len(values) == 6 and values[0] == "measurement"
                  and int(values[1]) == len(rows) + 1):
                rows.append([float(item) for item in values[2:]])
            else:
                raise ValueError("Invalid or unordered Motive sample")
    if rows is None or len(rows) != expected:
        raise ValueError(f"Expected {expected} points in last Motive session")
    data = np.array(rows)
    if not np.isfinite(data).all() or (data[:, 3] < 0).any():
        raise ValueError("Invalid Motive coordinates or RMSE")
    return data


def _cross(a, b):
    return a[0]*b[1] - a[1]*b[0]


def _validate_ring(xy):
    edges = np.roll(xy, -1, axis=0) - xy
    if (np.linalg.norm(edges, axis=1) < 1.e-6).any():
        raise ValueError("Repeated perimeter vertex")
    for i, (p, d) in enumerate(zip(xy, edges)):
        for j in range(i+2, len(xy)):
            if i == 0 and j == len(xy)-1:
                continue
            q, e = xy[j], edges[j]
            if np.any(np.maximum(p,p+d) < np.minimum(q,q+e)) or np.any(np.maximum(q,q+e) < np.minimum(p,p+d)):
                continue
            if (_cross(d,q-p)*_cross(d,q+e-p) <= 0 and _cross(e,p-q)*_cross(e,p+d-q) <= 0):
                raise ValueError("Crossing perimeter edges")


def edge_distance_mm(xy, pt):
    """Positive inside the *ordered* polygon, including concave edges."""
    p = np.asarray(pt, dtype=float)
    q = np.roll(xy,-1,axis=0)
    d = q-xy
    t = np.clip(((p-xy)*d).sum(1)/(d*d).sum(1), 0., 1.)
    distance = np.linalg.norm(p-xy-t[:,None]*d,axis=1).min()
    crosses = (xy[:,1]>p[1]) != (q[:,1]>p[1])
    ray = xy[crosses,0] + (p[1]-xy[crosses,1])*d[crosses,0]/d[crosses,1]
    return float(distance if (ray>p[0]).sum()%2 else -distance)


def fit_plane(xyz):
    values = np.asarray(xyz,dtype=float)
    if (values.ndim != 2 or values.shape[1] != 3 or len(values) < 4
            or not np.isfinite(values).all()):
        raise ValueError("Need at least four finite XYZ samples per panel")
    X = np.column_stack((values[:,:2],np.ones(len(values))))
    z = values[:,2]
    coef, _, rank, _ = np.linalg.lstsq(X,z,rcond=None)
    leverage = np.diag(X @ np.linalg.pinv(X))
    if rank != 3 or np.any(1-leverage < 1.e-8):
        raise ValueError("Panel plane underdetermined when holding out one point")
    e = z-X@coef
    loo = e/(1-leverage)
    return dict(z_from_xy1=coef.tolist(), count=len(X),
                slope_deg=math.degrees(math.atan(math.hypot(*coef[:2]))),
                rms_mm=float(np.mean(e**2)**.5), max_mm=float(abs(e).max()),
                loo_rms_mm=float(np.mean(loo**2)**.5), loo_max_mm=float(abs(loo).max()))


@dataclass(frozen=True)
class PanelSurvey:
    ots_from_workcell: RigidTransform
    points: np.ndarray
    split_x_mm: float
    planes: dict
    # Keep optical perimeter vertices separate from the probe height samples.
    optical_perimeter: np.ndarray | None = None

    @property
    def perimeter(self):
        return self.points if self.optical_perimeter is None else self.optical_perimeter

    def with_base_edge(self, qr_center, axes, endpoints):
        """Extend only the verified span across P10–P12 on the right panel.

        The end cuts run in the QR down direction. Their intersections with
        P10–P11 and P11–P12 leave the rest of the surveyed perimeter intact.
        The original samples and both plane fits are never changed.
        """
        edge = np.asarray(endpoints, dtype=float)
        if (self.points.shape != (12,3) or self.optical_perimeter is not None
                or edge.shape != (2,2) or not np.isfinite(edge).all()):
            raise ValueError("Invalid base-side panel edge")
        board = self.ots_from_workcell
        old = np.array([(1000*np.asarray(board.point(p*.001))-qr_center) @ axes.T
                        for p in self.points[9:12]])
        cuts = []
        for (u,v),a,b in zip(edge,old[:-1],old[1:]):
            if not a[0] < u < b[0]:
                raise ValueError("Base-side edge does not straddle P11")
            cut = a + (b-a)*((u-a[0])/(b[0]-a[0]))
            if v <= cut[1]:
                raise ValueError("Base-side edge crosses probe perimeter")
            cuts.append(cut)
        if np.interp(old[1,0],edge[:,0],edge[:,1]) <= old[1,1]:
            raise ValueError("Base-side edge excludes P11")
        added = np.array([self.project(qr_center+p@axes)["workcell_mm"]
                          for p in (cuts[0],edge[0],edge[1],cuts[1])])
        if np.any(added[:,0] <= self.split_x_mm):
            raise ValueError("Optical edge must stay on the right panel")
        bounds = np.vstack((self.points[:10],added,self.points[11:]))
        _validate_ring(bounds[:,:2])
        bounds.setflags(write=False)
        return replace(self, optical_perimeter=bounds)

    @classmethod
    def fit(cls, frame, points_ots_mm, split_x_mm):
        xyz = np.array([frame.inverse().point(np.asarray(p)*.001) for p in points_ots_mm])*1000
        if not math.isfinite(split_x_mm) or not np.isfinite(xyz).all():
            raise ValueError("Nonfinite panel survey")
        _validate_ring(xyz[:,:2])
        left = xyz[:,0] < split_x_mm
        planes = dict(left=fit_plane(xyz[left]),right=fit_plane(xyz[~left]))
        return cls(frame,xyz,split_x_mm,planes)

    def project(self, point_ots_mm):
        x,y,z = np.array(self.ots_from_workcell.inverse().point(np.asarray(point_ots_mm)*.001))*1000
        if not np.isfinite([x,y,z]).all():
            raise ValueError("Invalid query point")
        panel = "left" if x < self.split_x_mm else "right"
        h = float(np.dot(self.planes[panel]["z_from_xy1"],[x,y,1.]))
        pos = self.ots_from_workcell.point([x*.001,y*.001,h*.001])
        return dict(workcell_mm=[float(x),float(y),h], surface_center_xyz=list(pos),
                    height_above_mm=float(z-h), panel=panel, seam_distance_mm=abs(float(x)-self.split_x_mm),
                    edge_distance_mm=edge_distance_mm(self.perimeter[:,:2],[x,y]))

    def upper_datum_mm(self):
        # Include the old workcell zero and the full perimeter box. Do not
        # extrapolate a sloping panel to the parked TCP outside the boards.
        a,b = self.perimeter[:,:2].min(0), self.perimeter[:,:2].max(0)
        return max([0.] + [float(np.dot(plane["z_from_xy1"],[x,y,1.])) + plane["loo_max_mm"]
                           for plane in self.planes.values()
                           for x in (a[0],b[0]) for y in (a[1],b[1])])


def qr_axes(corners_ots_mm, normal):
    """TL, TR, BR, BL, center in camera 1. Return planar right and down."""
    p = np.asarray(corners_ots_mm, dtype=float)
    n = np.asarray(normal, dtype=float)
    if (p.shape != (5,3) or not np.isfinite(p).all() or
            not math.isclose(np.linalg.norm(n), 1.,abs_tol=1.e-6)):
        raise ValueError("Invalid QR frame")
    u = p[1]-p[0]+p[2]-p[3]
    u -= (u@n)*n
    if np.linalg.norm(u)<1.e-6:
        raise ValueError("Degenerate QR axis")
    u /= np.linalg.norm(u)
    v = np.cross(u,n)
    if (p[3]-p[0])@v <= 0:
        raise ValueError("Wrong QR corner order")
    return p[-1], np.array([u,v])


def observation_geometry(frame, base, recorded, tool_height, side_m, gap_mm,
                         upper_mm, radius_mm):
    """Raise base Z only, covering even the low edge of a horizontal entry."""
    n = np.asarray(rotate(base.rotation, rotate(frame.rotation,[0,0,1])))
    if n[2] < .99 or not np.isfinite([upper_mm,side_m,gap_mm,radius_mm]).all() or min(side_m,gap_mm,radius_mm)<=0:
        raise ValueError("Invalid surveyed travel plane")
    origin = np.array(base.point(frame.position))*1000
    level = max(0.,upper_mm)+3000*side_m+max(tool_height.extension_mm,tool_height.descent_target_mm)+gap_mm
    old = np.asarray(recorded.position)*1000
    old_level = float((old-origin)@n)
    bound = (level+origin@n+radius_mm*math.hypot(*n[:2]))/n[2]
    z = math.ceil(max(old[2],bound)/10.)*10.
    pose = RigidTransform((*recorded.position[:2],z*.001),recorded.rotation)
    if math.hypot(*pose.position)*1000>radius_mm:
        raise ValueError("Observation Home outside base radius")
    travel = float((np.asarray(pose.position)*1000-origin)@n)
    return pose,dict(old_base_z_mm=float(old[2]), old_wc_height_mm=old_level,
                     min_wc_height_mm=level, min_horizontal_entry_base_z_mm=float(bound),
                     transit_wc_height_mm=travel,normal_base=n.tolist())
