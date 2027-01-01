"""Clock alignment and rigid hand-eye calibration for OTS capture sessions."""
from __future__ import annotations

import math
from statistics import median

from .spatial import RigidTransform, quaternion


def _identity(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _transpose(a):
    return [list(row) for row in zip(*a)]


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b)))
             for j in range(len(b[0]))] for i in range(len(a))]


def _matvec(a, x):
    return [sum(a[i][j] * x[j] for j in range(len(x))) for i in range(len(a))]


def _add_outer(acc, x, y=None):
    y = x if y is None else y
    for i in range(len(x)):
        for j in range(len(y)):
            acc[i][j] += x[i] * y[j]


def _eigen_symmetric(matrix):
    """Jacobi eigensolver for the tiny symmetric matrices used here."""
    a = [row[:] for row in matrix]
    n = len(a)
    v = _identity(n)
    for _ in range(80 * n * n):
        p, q = max(((i, j) for i in range(n) for j in range(i + 1, n)),
                   key=lambda ij: abs(a[ij[0]][ij[1]]), default=(0, 0))
        if p == q or abs(a[p][q]) < 1e-14:
            break
        angle = .5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
        c, s = math.cos(angle), math.sin(angle)
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = c*c*app - 2*s*c*apq + s*s*aqq
        a[q][q] = s*s*app + 2*s*c*apq + c*c*aqq
        a[p][q] = a[q][p] = 0.0
        for k in range(n):
            if k != p and k != q:
                akp, akq = a[k][p], a[k][q]
                a[k][p] = a[p][k] = c*akp - s*akq
                a[k][q] = a[q][k] = s*akp + c*akq
            vkp, vkq = v[k][p], v[k][q]
            v[k][p] = c*vkp - s*vkq
            v[k][q] = s*vkp + c*vkq
    return [a[i][i] for i in range(n)], v


def _rotation_matrix(q):
    x, y, z, w = quaternion(q)
    return [
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ]


def _quaternion_from_matrix(m):
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = ((m[2][1]-m[1][2])/s, (m[0][2]-m[2][0])/s,
             (m[1][0]-m[0][1])/s, .25*s)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(max(0.0, 1.0+m[0][0]-m[1][1]-m[2][2])) * 2
        q = (.25*s, (m[0][1]+m[1][0])/s, (m[0][2]+m[2][0])/s,
             (m[2][1]-m[1][2])/s)
    elif m[1][1] > m[2][2]:
        s = math.sqrt(max(0.0, 1.0+m[1][1]-m[0][0]-m[2][2])) * 2
        q = ((m[0][1]+m[1][0])/s, .25*s, (m[1][2]+m[2][1])/s,
             (m[0][2]-m[2][0])/s)
    else:
        s = math.sqrt(max(0.0, 1.0+m[2][2]-m[0][0]-m[1][1])) * 2
        q = ((m[0][2]+m[2][0])/s, (m[1][2]+m[2][1])/s, .25*s,
             (m[1][0]-m[0][1])/s)
    return quaternion(q)


def parse_axis_map(value):
    """Parse output axes as signed input axes, e.g. ``x,y,-z``."""
    tokens = [part.strip().lower() for part in value.split(",")]
    if len(tokens) != 3:
        raise ValueError("axis map must contain three comma-separated axes")
    rows = []
    for token in tokens:
        sign = -1.0 if token.startswith("-") else 1.0
        axis = token.lstrip("+-")
        if axis not in ("x", "y", "z"):
            raise ValueError(f"invalid axis token: {token}")
        row = [0.0, 0.0, 0.0]
        row["xyz".index(axis)] = sign
        rows.append(row)
    if len({token.lstrip("+-") for token in tokens}) != 3:
        raise ValueError("axis map must use each source axis exactly once")
    return rows


def change_basis(pose, basis, position_scale=1.0):
    """Express a pose in another signed-permutation basis and scale its position."""
    rotation = _rotation_matrix(pose.rotation)
    changed_rotation = _matmul(_matmul(basis, rotation), _transpose(basis))
    changed_position = [v * position_scale for v in _matvec(basis, pose.position)]
    return RigidTransform(changed_position, _quaternion_from_matrix(changed_rotation))


def fit_device_clock(sync_samples, max_rtt_seconds=.25):
    """Fit host_time = scale * device_time + offset from NTP-style four stamps."""
    points = []
    for sample in sync_samples:
        t1, t2, t3, t4 = (float(sample[k]) for k in
                          ("device_send", "host_receive", "host_send", "device_receive"))
        delay = (t4 - t1) - (t3 - t2)
        if not all(math.isfinite(t) for t in (t1, t2, t3, t4)) or delay < -0.002 or delay > max_rtt_seconds:
            continue
        offset = ((t2 - t1) + (t3 - t4)) * .5
        points.append(((t1+t4)*.5, ((t2+t3)*.5), max(0.0, delay), offset))
    if len(points) < 3:
        raise ValueError("at least three valid clock-sync exchanges are required")
    points.sort(key=lambda item: item[2])
    selected = points[:max(3, math.ceil(len(points) * .6))]
    xs = [p[0] for p in selected]
    ys = [p[1] for p in selected]
    xbar, ybar = sum(xs)/len(xs), sum(ys)/len(ys)
    denom = sum((x-xbar)**2 for x in xs)
    scale = sum((x-xbar)*(y-ybar) for x, y in zip(xs, ys)) / denom if denom > 1e-12 else 1.0
    if not .999 <= scale <= 1.001:
        raise ValueError(f"implausible device clock drift scale: {scale:.9f}")
    offset = ybar - scale*xbar
    residuals = [y - (scale*x+offset) for x, y in zip(xs, ys)]
    return {"scale": scale, "offset": offset, "samples": len(points),
            "used_samples": len(selected), "min_rtt_seconds": points[0][2],
            "median_rtt_seconds": median(p[2] for p in points),
            "residual_rms_seconds": math.sqrt(sum(r*r for r in residuals)/len(residuals))}


def _left_quat(q):
    x, y, z, w = q
    return [[w, -z, y, x], [z, w, -x, y], [-y, x, w, z], [-x, -y, -z, w]]


def _right_quat(q):
    x, y, z, w = q
    return [[w, -y, z, x], [-z, w, x, y], [y, -x, w, z], [-x, -y, -z, w]]


def _solve3(a, b):
    m = [list(a[i]) + [b[i]] for i in range(3)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda row: abs(m[row][col]))
        if abs(m[pivot][col]) < 1e-9:
            raise ValueError("hand-eye translation is underconstrained; rotate around more than one axis")
        m[col], m[pivot] = m[pivot], m[col]
        scale = m[col][col]
        m[col] = [v/scale for v in m[col]]
        for row in range(3):
            if row == col:
                continue
            factor = m[row][col]
            m[row] = [m[row][j] - factor*m[col][j] for j in range(4)]
    return [m[i][3] for i in range(3)]


def _quat_angle(a, b):
    dot = abs(sum(x*y for x, y in zip(quaternion(a), quaternion(b))))
    return 2*math.acos(max(-1.0, min(1.0, dot)))


def average_transforms(transforms):
    """Average rigid poses with an arithmetic position mean and Markley rotation mean."""
    if not transforms:
        raise ValueError("at least one pose is required")
    position = [sum(p.position[k] for p in transforms)/len(transforms) for k in range(3)]
    qmat = [[0.0]*4 for _ in range(4)]
    for pose in transforms:
        _add_outer(qmat, pose.rotation)
    values, vectors = _eigen_symmetric(qmat)
    largest = max(range(4), key=lambda i: values[i])
    return RigidTransform(position, quaternion([vectors[r][largest] for r in range(4)]))


def solve_hand_eye(pairs):
    """Solve A_i = T_O_W * B_i * T_D_M for (T_O_W, T_D_M).

    Each pair is (A_i=T_O_M, B_i=T_W_D), in metres and the same right-handed
    protocol convention. Diverse rotations are required for observability.

    Use every synchronized pose. Relative-motion equations are formed between
    each pose and a small set of evenly distributed reference poses, avoiding
    the quadratic all-pairs cost while retaining the complete capture in both
    the solve and residual report.
    """
    if len(pairs) < 6:
        raise ValueError("at least six synchronized pose pairs are required")

    # A handful of references spreads anchor noise over the whole trajectory.
    # Every input pose is still used; only the reference-to-pose equations are
    # generated, so the solve stays O(N) instead of enumerating O(N^2) pairs.
    reference_count = min(16, len(pairs))
    reference_indices = sorted({round(i*(len(pairs)-1)/(reference_count-1))
                                for i in range(reference_count)})

    equations = [[0.0]*4 for _ in range(4)]
    translation_normal = [[0.0]*3 for _ in range(3)]
    translation_rhs = [0.0]*3
    relative_pairs = []
    for i in reference_indices:
        a0, b0 = pairs[i]
        for j, (a1, b1) in enumerate(pairs):
            if i == j:
                continue
            p = a0.inverse().compose(a1)
            q = b0.inverse().compose(b1)
            # q and -q encode the same rotation; use the shortest-arc sign so
            # linear quaternion equations remain consistent across 180 turns.
            if p.rotation[3] < 0:
                p = RigidTransform(p.position, tuple(-v for v in p.rotation))
            if q.rotation[3] < 0:
                q = RigidTransform(q.position, tuple(-v for v in q.rotation))
            relative_pairs.append((p, q))
            left = _left_quat(q.rotation)
            right = _right_quat(p.rotation)
            d = [[left[r][c] - right[r][c] for c in range(4)] for r in range(4)]
            for row in d:
                _add_outer(equations, row)

    eigenvalues, eigenvectors = _eigen_symmetric(equations)
    order = sorted(range(4), key=lambda i: eigenvalues[i])
    if eigenvalues[order[1]] < max(1e-10, eigenvalues[order[3]] * 1e-8):
        raise ValueError("hand-eye rotation is underconstrained; collect varied, non-parallel rotations")
    marker_rotation = quaternion([eigenvectors[r][order[0]] for r in range(4)])
    marker_rotation_matrix = _rotation_matrix(marker_rotation)
    for p, q in relative_pairs:
        rq = _rotation_matrix(q.rotation)
        rhs = [v-w for v, w in zip(_matvec(marker_rotation_matrix, p.position), q.position)]
        coeff = [[rq[r][c] - (1.0 if r == c else 0.0) for c in range(3)] for r in range(3)]
        for c in range(3):
            translation_rhs[c] += sum(coeff[k][c] * rhs[k] for k in range(3))
            for dcol in range(3):
                translation_normal[c][dcol] += sum(coeff[k][c] * coeff[k][dcol] for k in range(3))
    marker_translation = _solve3(translation_normal, translation_rhs)
    device_from_marker = RigidTransform(marker_translation, marker_rotation)

    estimates = [a.compose(device_from_marker.inverse()).compose(b.inverse()) for a, b in pairs]
    global_from_local = average_transforms(estimates)

    position_errors, rotation_errors = [], []
    for global_from_marker, local_from_device in pairs:
        predicted = global_from_local.compose(local_from_device).compose(device_from_marker)
        position_errors.append(math.dist(predicted.position, global_from_marker.position))
        rotation_errors.append(_quat_angle(predicted.rotation, global_from_marker.rotation))
    return global_from_local, device_from_marker, {
        "paired_samples": len(pairs),
        "solver_samples": len(pairs),
        "residual_samples": len(pairs),
        "relative_equations": len(relative_pairs),
        "solver_method": "all_samples_multi_reference",
        "translation_rms_m": math.sqrt(sum(e*e for e in position_errors)/len(position_errors)),
        "translation_max_m": max(position_errors),
        "rotation_rms_deg": math.degrees(math.sqrt(sum(e*e for e in rotation_errors)/len(rotation_errors))),
        "rotation_max_deg": math.degrees(max(rotation_errors)),
    }


def interpolate_transform(samples, timestamp):
    """Interpolate sorted (time, transform) samples; never extrapolate."""
    if not samples or timestamp < samples[0][0] or timestamp > samples[-1][0]:
        return None
    lo, hi = 0, len(samples)-1
    while lo + 1 < hi:
        mid = (lo+hi)//2
        if samples[mid][0] <= timestamp:
            lo = mid
        else:
            hi = mid
    if samples[lo][0] == timestamp:
        return samples[lo][1]
    if samples[hi][0] == timestamp:
        return samples[hi][1]
    t0, p0 = samples[lo]
    t1, p1 = samples[hi]
    alpha = (timestamp-t0)/(t1-t0)
    position = [a+(b-a)*alpha for a, b in zip(p0.position, p1.position)]
    q0, q1 = p0.rotation, p1.rotation
    dot = sum(a*b for a, b in zip(q0, q1))
    if dot < 0:
        q1, dot = tuple(-v for v in q1), -dot
    if dot > .9995:
        rotation = quaternion([a+(b-a)*alpha for a, b in zip(q0, q1)])
    else:
        theta = math.acos(max(-1.0, min(1.0, dot)))
        sin_theta = math.sin(theta)
        wa = math.sin((1-alpha)*theta)/sin_theta
        wb = math.sin(alpha*theta)/sin_theta
        rotation = quaternion([wa*a+wb*b for a, b in zip(q0, q1)])
    return RigidTransform(position, rotation)
