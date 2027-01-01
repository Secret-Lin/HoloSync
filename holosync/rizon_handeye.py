"""Joint Rizon base and rigid flange attachment calibration from stationary poses.

Each paired observation satisfies A = X B Y.  A is OTS <- marker, B is
base <- flange, X is OTS <- base and Y is flange <- marker.  Translations
are metres and rotations are right-handed xyzw quaternions throughout.
"""
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


LIMITS = {"max_rms_mm": 2.0, "max_error_mm": 5.0, "max_rotation_rms_deg": 0.5}
FIT_COUNT = 15
VALIDATION_COUNT = 5


def _read_pose(row, key):
    pose = row.get(key)
    if not isinstance(pose, dict):
        raise ValueError(f"{row['id']} needs {key}")
    for field, size in (("position", 3), ("rotation", 4)):
        values = pose.get(field)
        if (not isinstance(values, (list, tuple)) or len(values) != size
                or not all(type(v) in (float, int) and math.isfinite(v) for v in values)):
            raise ValueError(f"{row['id']}.{key}.{field} requires {size} finite numbers")
    if abs(math.hypot(*pose["rotation"]) - 1) > .01:
        raise ValueError(f"{row['id']}.{key} needs a normalized xyzw quaternion")
    p = np.asarray(pose["position"], dtype=float)
    if np.linalg.norm(p) > (3 if key == "base_from_flange" else 100):
        raise ValueError(f"{row['id']}.{key} out of range, check units (metres)")
    return p, Rotation.from_quat(pose["rotation"])


def _partition(samples):
    if not isinstance(samples, list) or len(samples) != FIT_COUNT + VALIDATION_COUNT:
        raise ValueError("Need 15 fit and 5 independent validation poses")
    groups = {"fit": [], "validation": []}
    seen = {}
    for row in samples:
        if not isinstance(row, dict) or row.get("split") not in ("fit", "validation"):
            raise ValueError("Each pose requires a fit or validation split")
        name = row.get("id")
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError("Pose IDs must be nonempty and unique across both splits")
        pair = [_read_pose(row, key) for key in ("base_from_flange", "ots_from_marker")]
        for old_name, old_pair in seen.items():
            for (p, r), (prev_p, prev_r) in zip(pair, old_pair):
                if np.linalg.norm(p - prev_p) < .003 and (prev_r.inv()*r).magnitude() < math.radians(1):
                    raise ValueError(f"Duplicate pose {name} / {old_name}, use distinct holds")
        seen[name] = pair
        groups[row["split"]].append((name, *pair))
    if len(groups["fit"]) != FIT_COUNT:
        raise ValueError("Need 15 fit and 5 independent validation poses")
    return groups


def _arrays(rows):
    names, flange, marker = zip(*rows)
    def unpack(poses):
        return np.stack([p for p, _ in poses]), Rotation.concatenate([r for _, r in poses])
    return names, *unpack(flange), *unpack(marker)


def _excitation(matrices):
    # Unknown attachment translation along any common rotation axis is
    # indistinguishable from an offset in X.  Centering eliminates that offset.
    centered = (matrices - matrices.mean(axis=0)).reshape(-1, 3)
    return float(np.linalg.svd(centered, compute_uv=False)[-1] / math.sqrt(len(matrices)))


def _nearest_rotation(matrix):
    u, _, vt = np.linalg.svd(matrix)
    return Rotation.from_matrix(u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt)


def _initialize(rb, ra, pb, pa):
    # Solve R_A R_Y^T = R_X R_B in row-major vectorization.  This avoids
    # relative quaternion sign choices, including near 180 degree rotations.
    b = rb.as_matrix()
    excitation = _excitation(b)
    weakest = min(_excitation(np.delete(b, i, axis=0)) for i in range(len(b)))
    if excitation < .07 or weakest < .035:
        raise ValueError("Poorly observable flange rotations: vary at least two non-parallel axes "
                         f"over several poses (excitation={excitation:.4f}, leave-one-out={weakest:.4f})")
    identity = np.eye(3)
    system = np.vstack([np.hstack((np.kron(a, identity), -np.kron(identity, f.T)))
                        for a, f in zip(ra.as_matrix(), b)])
    _, singular, vt = np.linalg.svd(system, full_matrices=False)
    if singular[-2] < 1e-6:
        raise ValueError("Ambiguous rotations: collect additional non-parallel poses")
    z, x = vt[-1].reshape(2, 3, 3)
    sign = -1. if np.linalg.det(x) < 0 else 1.
    rx, ry = _nearest_rotation(sign*x), _nearest_rotation(sign*z).inv()
    lhs = np.hstack((np.tile(identity, (len(pb), 1)), (rx*rb).as_matrix().reshape(-1, 3)))
    t, _, rank, _ = np.linalg.lstsq(lhs, (pa - rx.apply(pb)).ravel(), rcond=None)
    if rank != 6:
        raise ValueError("Unobservable base/attachment translations")
    return rx, ry, t, {"rotation_excitation": excitation, "min_leave_one_out_excitation": weakest}


def _errors(pb, rb, pa, ra, x, y):
    tx, rx = x
    ty, ry = y
    delta = tx + rx.apply(pb + rb.apply(ty)) - pa
    angle = (ra.inv()*rx*rb*ry).as_rotvec()
    return delta, angle


def _estimate(rows):
    _, pb, rb, pa, ra = _arrays(rows)
    rx, ry, t, geometry = _initialize(rb, ra, pb, pa)

    def poses(v):
        return ((v[:3], Rotation.from_rotvec(v[6:9])*rx),
                (v[3:6], Rotation.from_rotvec(v[9:])*ry))

    def objective(v):
        shift, angle = _errors(pb, rb, pa, ra, *poses(v))
        # Fixed scales prevent long lever arms from letting either the
        # positional or angular residual dominate solely due to units.
        return np.hstack((shift / .001, angle / math.radians(.25))).ravel()

    result = least_squares(objective, np.r_[t, np.zeros(6)], loss="soft_l1",
                           max_nfev=200, x_scale="jac", ftol=1e-11, xtol=1e-11)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Joint rotation/translation refinement failed to converge")
    return *poses(result.x), geometry


def _stats(rows, x, y):
    names, pb, rb, pa, ra = _arrays(rows)
    shift, angle = _errors(pb, rb, pa, ra, x, y)
    mm = np.linalg.norm(shift, axis=1) * 1000
    deg = np.degrees(np.linalg.norm(angle, axis=1))
    return {"count": len(names), "rms_mm": float(np.sqrt(np.mean(mm**2))), "max_mm": float(mm.max()),
            "rotation_rms_deg": float(np.sqrt(np.mean(deg**2))), "rotation_max_deg": float(deg.max()),
            "per_pose": [{"id": name, "error_mm": float(e), "rotation_error_deg": float(a)}
                         for name, e, a in zip(names, mm, deg)]}


def _pose(p, r):
    return {"position": p.tolist(), "rotation": r.as_quat().tolist()}


def solve(samples):
    """Return a numerical quality report. No measurements are discarded or relabelled."""
    groups = _partition(samples)
    x, y, geometry = _estimate(groups["fit"])
    stats = {split: _stats(rows, x, y) for split, rows in groups.items()}
    inverse = x[1].inv()
    reasons = []
    for split, result in stats.items():
        for metric, limit in (("rms_mm", "max_rms_mm"), ("max_mm", "max_error_mm"),
                              ("rotation_rms_deg", "max_rotation_rms_deg")):
            if result[metric] > LIMITS[limit]:
                reasons.append(f"{split}.{metric}={result[metric]:.6g} exceeds {LIMITS[limit]}")
    return {"ots_from_robot": _pose(*x), "robot_from_ots": _pose(-inverse.apply(x[0]), inverse),
            "flange_from_marker": _pose(*y), "limits": dict(LIMITS), "geometry": geometry,
            "quality_status": "rejected" if reasons else "accepted", "reasons": reasons, **stats}
