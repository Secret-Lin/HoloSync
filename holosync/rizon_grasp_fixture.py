"""Synthetic passive-ball recording. No device, SDK, filesystem or VM access."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .rizon_ball import flange_sample


def _pose(position, rotation):
    return dict(position=position.tolist(), rotation=rotation.as_quat().tolist())


def generate():
    """Return the manifest, 120 Hz camera frames and 16 Hz flange reads.

    Each simulated sensor samples the continuous trajectory at its own times.
    A 30 ms OTS delay and fixed registration bias are intentionally observable.
    """
    rng = np.random.default_rng(40537)
    start, lag = 1000., .030
    hold, travel = 2.5, 1.
    n = 12
    duration = n*hold+(n-1)*travel
    phase = np.arange(n)*2*math.pi/n
    xyz = np.column_stack((.53+.14*np.cos(phase), .18*np.sin(phase),
                           .38+.060*np.sin(2*phase+.3)))
    angles = np.column_stack((174+12*np.sin(2*phase), 15*np.cos(phase+.1),
                              24*np.sin(phase+.4)))

    def trajectory(t):
        i = min(n-1, int(max(t, 0.)//(hold+travel)))
        j = min(i+1, n-1)
        u = max(0., min(1., (t-i*(hold+travel)-hold)/travel))
        a = u*u*(3.-2.*u)
        return xyz[i]+a*(xyz[j]-xyz[i]), Rotation.from_euler(
            "xyz", angles[i]+a*(angles[j]-angles[i]), degrees=True)

    base = np.array([.89, .012, .23])
    base_r = Rotation.from_euler("xyz", [90, 0, 180], degrees=True)
    mount = np.array([-.015, .021, .114])
    mount_r = Rotation.from_euler("xyz", [-32, 14, 27], degrees=True)
    cube = mount_r.inv().apply(np.array([.005, -.002, .218])-mount)
    seed = cube+mount_r.inv().apply([.022, 0., 0.])
    bias = np.array([.0012, -.0006, .00035])
    ref = dict(marker_name="SIM_Rizon4_EE", rigid_body_id=2, model_hash="SIMULATION_ONLY",
               position_in_marker=cube.tolist())
    manifest = dict(source="simulation", ref=ref, seed=seed.tolist(),
                    ots_from_robot=_pose(base+bias, base_r),
                    flange_from_marker=_pose(mount, mount_r), handeye_status="simulation",
                    simulation=dict(ots_lag_ms=lag*1000, base_bias_mm=(bias*1000).tolist()))

    ots_rows, robot_rows = [], []
    for i in range(int(duration*120)):
        t = i/120
        f, r = trajectory(t-lag)
        m, q = base+base_r.apply(f+r.apply(mount)), base_r*r*mount_r
        # Noise belongs to separate measurements. The ball is not synthesized
        # from the measured EE pose, which would make relative scatter vanish.
        pose = _pose(m+rng.normal(0., .00009, 3),
                     q*Rotation.from_rotvec(rng.normal(0., .00035, 3)))
        ball = m+q.apply(seed)+rng.normal(0., .00013, 3)
        balls = [ball.tolist()]
        if 2.85 <= t < 3.10:
            balls = []
        elif 13.3 <= t < 13.55:
            balls.append((m+q.apply(cube+[0., .031, 0.])).tolist())
        elif 27.3 <= t < 27.48:
            balls = [(ball+q.apply([.014, 0., 0.])).tolist()]
        exposure = start+t
        receive = exposure+.006+rng.uniform(-.0003, .0003)
        tick = round(exposure*1e7)
        ots_rows.append(dict(time=receive-.062, host_receive_perf_s=receive,
                             exposure_perf_s=exposure, exposure_ticks=tick,
                             transmit_ticks=tick+40000, motive_timestamp_s=t, frame=i+1,
                             name=ref["marker_name"], rigid_body_id=ref["rigid_body_id"],
                             model_hash=ref["model_hash"], tracking_epoch=1, pose=pose,
                             balls=balls, ball_source="unlabeled" if balls else "none"))

    for i in range(int(duration*16)):
        t = i/16+.003
        f, r = trajectory(t)
        f = f+rng.normal(0., .000020, 3)
        r = r*Rotation.from_rotvec(rng.normal(0., .00005, 3))
        ns = 800_000_000_000+round(t*1e9)
        values = " ".join(f"{x:.14g}" for x in (*f, *r.as_quat()))
        half = rng.uniform(.001, .002)
        robot_rows.append(flange_sample(f"FD FLANGE {i+1} {ns} {values}",
                                        start+t+half, start+t-half))
    return manifest, ots_rows, robot_rows
