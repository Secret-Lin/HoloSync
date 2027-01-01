"""Stationary sampling and fit gates; these never certify physical accuracy."""
import bisect
import math
from .calibration import average_transforms, _quat_angle
from .spatial import RigidTransform


def motive_scale(metadata, override=None):
    keys = ("motive_unit_scale_to_m", "natnet_motive_unit_scale_to_m", "motive_natnet_unit_scale_to_m")
    values = [float(metadata[k]) for k in keys if k in metadata]
    if override is None and values and any(not math.isclose(v, values[0]) for v in values):
        raise ValueError("conflicting Motive unit scales in capture metadata")
    scale = float(override) if override is not None else values[0] if values else 1.0
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Motive unit scale must be finite and positive")
    return scale


def pose_identity(rows):
    frames = {r.get("pose_frame_id", "unity_center_eye") for r in rows}
    semantics = {r.get("pose_time_semantics", "query_time_only") for r in rows}
    if len(frames) != 1 or len(semantics) != 1:
        raise ValueError("mixed pose frames/time semantics: use separate captures and re-calibrate")
    return next(iter(frames)), next(iter(semantics))


def residuals(pairs, world, mount):
    distances, angles = [], []
    for a, b in pairs:
        predicted = world.compose(b).compose(mount)
        distances.append(math.dist(predicted.position, a.position))
        angles.append(math.degrees(_quat_angle(predicted.rotation, a.rotation)))
    if not distances:
        raise ValueError("no samples for residual evaluation")
    def rms(v):
        return math.sqrt(sum(x*x for x in v)/len(v))
    return {"paired_samples": len(pairs), "translation_rms_m": rms(distances),
            "translation_max_m": max(distances), "rotation_rms_deg": rms(angles),
            "rotation_max_deg": max(angles)}


def refine_hand_eye(pairs, world, mount):
    """Refine absolute SO(3) errors, then solve absolute translations linearly."""
    try:
        import numpy as np
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation
    except ImportError as exc:
        raise RuntimeError("install calibration extras in .venv: python -m pip install -e .[calibration]") from exc
    a = Rotation.from_quat([p.rotation for p, _ in pairs])
    b = Rotation.from_quat([p.rotation for _, p in pairs])
    initial = np.r_[Rotation.from_quat(world.rotation).as_rotvec(), Rotation.from_quat(mount.rotation).as_rotvec()]
    def objective(v):
        return (a.inv()*Rotation.from_rotvec(v[:3])*b*Rotation.from_rotvec(v[3:])).as_rotvec().ravel()
    fit = least_squares(objective, initial, max_nfev=100, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    if not fit.success:
        raise ValueError("absolute rotation refinement did not converge")
    rx, ry = Rotation.from_rotvec(fit.x[:3]), Rotation.from_rotvec(fit.x[3:])
    lhs = np.concatenate((np.broadcast_to(np.eye(3), (len(pairs), 3, 3)),
                          np.einsum('ij,njk->nik', rx.as_matrix(), b.as_matrix())), axis=2).reshape(-1, 6)
    rhs = (np.array([p.position for p, _ in pairs])-rx.apply([p.position for _, p in pairs])).ravel()
    positions, _, rank, singular = np.linalg.lstsq(lhs, rhs, rcond=None)
    if rank != 6 or singular[-1] < singular[0]*1e-3:
        raise ValueError("translation is poorly observable: use more non-parallel rotations")
    if np.linalg.svd(fit.jac, compute_uv=False)[-1] < np.linalg.svd(fit.jac, compute_uv=False)[0]*1e-3:
        raise ValueError("rotation is poorly observable: use more non-parallel rotations")
    x = RigidTransform(positions[:3], rx.as_quat())
    y = RigidTransform(positions[3:], ry.as_quat())
    report = residuals(pairs, x, y)
    report.update({"solver_samples": len(pairs), "residual_samples": len(pairs),
                   "solver_method": "absolute_rotation_then_translation_least_squares",
                   "translation_condition_number": float(singular[0]/singular[-1])})
    return x, y, report


def stationary_holds(timed_pairs, minimum_seconds=1.5, settle_seconds=.3):
    """Select jointly stationary intervals, then give each hold equal weight."""
    if not timed_pairs:
        return []
    times = [p[0] for p in timed_pairs]
    mask = []
    for i, (t, a, b) in enumerate(timed_pairs):
        j = bisect.bisect_right(times, t-.25)-1
        stable = j >= 0 and t-times[j] < .35
        if stable:
            _, old_a, old_b = timed_pairs[j]
            dt = t-times[j]
            stable = all(math.dist(p.position, old.position)/dt < .01 and
                         math.degrees(_quat_angle(p.rotation, old.rotation))/dt < 2
                         for p, old in ((a, old_a), (b, old_b)))
        mask.append(stable)
    spans, begin = [], None
    for i in range(len(timed_pairs)+1):
        good = i < len(timed_pairs) and mask[i]
        gap = i > 0 and i < len(timed_pairs) and times[i]-times[i-1] > .1
        if begin is not None and (not good or gap):
            if times[i-1]-times[begin] >= minimum_seconds+2*settle_seconds:
                selected = [p for p in timed_pairs[begin:i]
                            if times[begin]+settle_seconds <= p[0] <= times[i-1]-settle_seconds]
                spans.append({"start": selected[0][0], "end": selected[-1][0],
                              "samples": len(selected), "rows": selected,
                              "pair": (average_transforms([p[1] for p in selected]),
                                       average_transforms([p[2] for p in selected]))})
            begin = None
        if good and begin is None:
            begin = i
    return spans


def assess_quality(fit, validation, issues=(), max_translation_m=.005, max_rotation_deg=.2):
    if not all(math.isfinite(v) and v > 0 for v in (max_translation_m, max_rotation_deg)):
        raise ValueError("quality limits must be finite and positive")
    reasons = list(issues)
    for name, values in (("fit", fit), ("held_out", validation)):
        if values["translation_rms_m"] > max_translation_m:
            reasons.append(f"{name} translation RMS exceeds {max_translation_m*1000:g} mm")
        if values["rotation_rms_deg"] > max_rotation_deg:
            reasons.append(f"{name} rotation RMS exceeds {max_rotation_deg:g} deg")
        if values["translation_max_m"] > max_translation_m*3:
            reasons.append(f"{name} maximum translation exceeds {max_translation_m*3000:g} mm")
    return {"status": "rejected" if reasons else "accepted", "issues": reasons,
            "max_translation_rms_m": max_translation_m, "max_rotation_rms_deg": max_rotation_deg,
            "physical_validation": "not_performed"}
