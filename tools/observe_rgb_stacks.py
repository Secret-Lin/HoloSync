"""Record or replay stationary RGB tower observations using the real fusion backend."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from holosync.rgb_stack9 import COLORS, SHORT, assess_snapshot, load_layout, matches_stack_task, observed_stacks


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


def histogram(keys):
    return dict(Counter(keys).most_common())


def pattern(levels):
    return "/".join(SHORT[c] for c in levels)


def footprints(rows, layout):
    """Find recurring planar modes without assuming the number of stacks or their colors."""
    points = []
    frame_ids = []
    for frame, row in enumerate(rows):
        for t in row["tracks"]:
            points.append(t["xyz_mm"])
            frame_ids.append(frame)
    if not points:
        return []
    points = np.array(points)
    frame_ids = np.array(frame_ids)
    normal = np.array(layout["table_normal_xyz"])
    origin = np.array(layout["sites"][0]["surface_center_xyz"]) * 1000
    projected = points - np.outer((points-origin) @ normal, normal)
    radius = layout["cube_side_m"] * 1000 * .60
    remaining = np.arange(len(projected))
    centers = []
    min_frames = max(1, int(np.ceil(len(rows) * .10)))
    while len(remaining):
        p = projected[remaining]
        bins, counts = np.unique(np.round(p/3.) * 3., axis=0, return_counts=True)
        cells = cKDTree(bins).query_ball_point(bins, radius)
        peak = bins[np.argmax([sum(counts[indices]) for indices in cells])]
        inside = np.linalg.norm(p-peak, axis=1) <= radius
        if not inside.any():
            break
        center = np.median(p[inside], axis=0)
        center -= normal * ((center-origin) @ normal)
        inside = np.linalg.norm(p-center, axis=1) <= radius
        if not inside.any():
            break
        if (len(np.unique(frame_ids[remaining[inside]])) >= min_frames
                and all(np.linalg.norm(center-old) > radius for old in centers)):
            centers.append(center)
        remaining = remaining[~inside]
    return sorted(centers, key=lambda c: (c[0], c[2]))


def publication_timing(rows):
    """Shared snapshot callback timing. Exposures alone cannot give output Hz or latency."""
    if len(rows) < 2 or any("shared_output_monotonic_s" not in r or "shared_output_perf_s" not in r for r in rows):
        return dict(available=False)
    t = np.array([r["shared_output_perf_s"] for r in rows])
    age = 1000.*np.array([r["shared_output_monotonic_s"] - r["observed_at_s"] for r in rows])
    correctness = None
    if all("order_complete" in r for r in rows):
        correctness = np.array([r["order_complete"] for r in rows], dtype=bool)
    t -= t[0]
    dt = np.diff(t)
    if not np.isfinite(t).all() or not np.isfinite(age).all() or np.any(dt <= 0):
        raise ValueError("Expected finite, increasing output times")
    windows = []
    for i in range(int(t[-1] // 10)):
        start = 10. * i
        take = (t >= start) & (t < start + 10.)
        count = int(np.sum(take))
        window = dict(start_s=start, count=count, output_hz=count / 10.)
        if correctness is not None:
            window["ordered_stacks_hz"] = int(np.sum(correctness[take])) / 10.
        windows.append(window)
    return dict(available=True, span_s=float(t[-1]), output_hz=float((len(t)-1)/t[-1]),
                latency_ms_p50_p95=np.percentile(age, [50,95]).tolist(),
                interval_ms_p50_p95_max=[*np.percentile(dt*1000., [50,95]).tolist(), float(1000.*dt.max())],
                gaps_over_66_7ms=int(np.sum(dt > 1/15)), complete_10s_windows=windows,
                ordered_stacks_hz=float((len(t)-1)/t[-1]*correctness.mean()) if correctness is not None else None,
                endpoint="Oldest submitted camera capture to first local shared snapshot callback, excluding warmup; gaps use perf_counter.")


def summarize(rows, layout):
    if not rows:
        return dict(fresh_cohorts=0, note="No fresh fused camera cohort")
    centers = footprints(rows, layout)
    n = np.array(layout["table_normal_xyz"])
    side = 1000. * layout["cube_side_m"]
    height_tol = 1000. * layout["observation_tolerance_m"]["height"]
    alignment_tol = 1000. * layout["observation_tolerance_m"]["planar"]
    stats = [dict(patterns=Counter(), levels=[Counter() for _ in range(3)],
                  color_xyz={c: [] for c in COLORS}, aligned=0, seen=0) for _ in centers]
    all_aligned = 0
    all_visible = 0
    color_counts = [tuple(row["counts"][c] for c in COLORS) for row in rows]
    per_frame = []
    order_complete_frames = 0
    order_histogram = Counter()
    order_counts_by_site = {s["id"]: Counter() for s in layout["sites"]}
    site_centers = 1000. * np.array([s["surface_center_xyz"] for s in layout["sites"]])
    for row, counts in zip(rows, color_counts):
        stacks = row.get("observed_stacks")
        if stacks is None:
            stacks = observed_stacks(row["tracks"], n, side)
        order_complete_frames += int(matches_stack_task(stacks, layout))
        signatures = [pattern(s["levels"]) + ("" if s["contiguous"] else "?") for s in stacks]
        order_histogram[" | ".join(sorted(signatures)) or "(empty)"] += 1
        # Label the already identified columns for this static experiment. A
        # nonunique nearest site has no named per-site result. This labelling
        # never affects the geometry or the overall order metric.
        named = {s["id"]: [] for s in layout["sites"]}
        for tower, label in zip(stacks, signatures):
            delta = tower["center_xyz_mm"] - site_centers
            nearest = np.argmin(np.linalg.norm(delta - np.outer(delta @ n,n), axis=1))
            named[layout["sites"][nearest]["id"]].append(label)
        for key, labels in named.items():
            if len(labels) == 1:
                label = labels[0]
            else:
                label = "(multiple)" if labels else "(empty)"
            order_counts_by_site[key][label] += 1
        slots = [[[] for _ in range(3)] for _ in centers]
        seen = set()
        for t in row["tracks"]:
            if not centers:
                continue
            p = np.array(t["xyz_mm"])
            delta = p - centers
            heights = delta @ n
            planar = delta - np.outer(heights, n)
            distances = np.linalg.norm(planar, axis=1)
            k = int(np.argmin(distances))
            if distances[k] > .6 * side:
                continue
            seen.add(k)
            stats[k]["color_xyz"][t["color"]].append(t["xyz_mm"])
            level = int(np.argmin(abs(heights[k] - side * np.arange(.5, 3.5))))
            if abs(heights[k] - (level + .5) * side) <= height_tol:
                slots[k][level].append((t, planar[k]))
        found, ordered = [], []
        for k, levels in enumerate(slots):
            labels = [s[0][0]["color"] if len(s)==1 else "ambiguous" if s else "unobserved" for s in levels]
            names = pattern(labels)
            for i, c in enumerate(labels):
                stats[k]["levels"][i][c] += 1
            stats[k]["patterns"][names] += 1
            stats[k]["seen"] += int(k in seen)
            aligned = labels == list(COLORS) and all(
                np.linalg.norm(levels[i][0][1]-levels[i-1][0][1]) <= alignment_tol for i in (1, 2))
            stats[k]["aligned"] += int(aligned)
            ordered.append(aligned)
            found.append(names)
        all_visible += int(counts == (3,3,3) and found == ["R/G/B"]*3)
        all_aligned += int(counts == (3,3,3) and len(ordered) == 3 and all(ordered))
        per_frame.append(found)
    actual = []
    for index, (center, stat) in enumerate(zip(centers, stats), 1):
        site_dist = {s["id"]: float(np.linalg.norm(
            np.cross(center - np.array(s["surface_center_xyz"])*1000, n))) for s in layout["sites"]}
        color_xyz = {}
        for c, positions in stat["color_xyz"].items():
            if positions:
                a = np.array(positions)
                median = np.median(a, axis=0)
                color_xyz[c] = dict(n_observations=len(a), median_xyz_mm=median.tolist(),
                                    height_above_table_mm=float((median-center)@n),
                                    p90_distance_from_median_mm=float(np.percentile(np.linalg.norm(a-median, axis=1), 90)))
        actual.append(dict(cluster_id=f"T{index}", surface_xyz_mm=center.tolist(), seen_frames=stat["seen"],
                           site_distance_mm=site_dist, patterns=dict(stat["patterns"].most_common()),
                           level_votes=stat["levels"], rgb_aligned_frames=stat["aligned"], color_xyz=color_xyz))
    design = {}
    for i, site in enumerate(layout["sites"]):
        design[site["id"]] = dict(patterns=histogram(pattern(r["sites"][i]["levels"]) for r in rows),
                                  matched_frames=sum(r["sites"][i]["matched"] for r in rows))
    joint_states = [(c, tuple(p)) for c, p in zip(color_counts, per_frame)]
    modal = Counter(joint_states).most_common(1)[0][0]
    typical_index = min((i for i,k in enumerate(joint_states) if k == modal), key=lambda i: abs(i-len(rows)/2))
    typical = dict(rows[typical_index], discovered_patterns=per_frame[typical_index])
    return dict(fresh_cohorts=len(rows), exposure_span_s=rows[-1]["observed_at_s"]-rows[0]["observed_at_s"],
                cube_side_mm=side, discovered_footprint_radius_mm=.6*side, minimum_footprint_time_fraction=.10,
                height_tolerance_mm=height_tol, adjacent_alignment_mm=alignment_tol, frame="ots_world",
                count_histogram_rgb=histogram("/".join(map(str,k)) for k in color_counts),
                order_complete_frames=order_complete_frames,
                order_rate_fraction=order_complete_frames/len(rows),
                observed_order_histogram=dict(order_histogram.most_common()),
                order_histogram_by_nearest_site=order_counts_by_site,
                order_grouping=dict(planar_radius_mm=.6*side, minimum_adjacent_height_mm=.5*side,
                                    maximum_adjacent_height_mm=1.5*side),
                timing=publication_timing(rows),
                frames_three_each=color_counts.count((3,3,3)), designed_sites=design,
                designed_complete_frames=sum(r["complete"] for r in rows), detected_footprints=actual,
                observed_three_rgb_frames=all_visible, observed_three_aligned_rgb_frames=all_aligned,
                representative_cohort=typical)


def plot(report, layout, output):
    if not report["fresh_cohorts"]:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (top, profile) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    t = report["representative_cohort"]
    n = np.array(layout["table_normal_xyz"])
    origin = 1000.*np.array(layout["sites"][0]["surface_center_xyz"])
    palette = {"red":"#e23b34", "green":"#358150", "blue":"#306fc2"}
    for color in COLORS:
        p = np.array([tr["xyz_mm"] for tr in t["tracks"] if tr["color"]==color])
        if len(p):
            top.scatter(p[:,0], p[:,2], color=palette[color], label=color, marker="o", alpha=.85)
            profile.scatter(p[:,0], (p-origin)@n, color=palette[color], marker="s")
    for site in layout["sites"]:
        x,_,z = np.array(site["surface_center_xyz"])*1000
        top.scatter(x,z,color="gray",marker="+")
        top.annotate(site["id"], (x,z), xytext=(-15,7), textcoords="offset points", color="gray")
    for cluster in report["detected_footprints"]:
        x,_,z = cluster["surface_xyz_mm"]
        top.add_patch(plt.Circle((x,z),report["discovered_footprint_radius_mm"], fill=False,color="#555"))
        top.annotate(cluster["cluster_id"], (x,z), xytext=(7,-12), textcoords="offset points")
    for i in range(3):
        profile.axhline((i+.5)*report["cube_side_mm"], color="gray", linewidth=.6, linestyle="--")
    top.set(xlabel="OTS X (mm)", ylabel="OTS Z (mm)", title="Tabletop view")
    top.axis("equal")
    if t["tracks"]:
        top.legend()
    profile.set(xlabel="OTS X (mm)", ylabel="Height above surveyed table (mm)", title="Layer heights")
    fig.suptitle("Representative simultaneous camera-fusion observation")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


async def capture(cfg, layout, folder, seconds):
    from holosync.stack9_camera import observe
    previous = None
    health = Counter()
    with (
        (folder/"frames.jsonl").open("x", encoding="utf8") as frames,
        (folder/"views.jsonl").open("x", encoding="utf8") as views,
        (folder/"triangulation.jsonl").open("x", encoding="utf8") as intersections,
    ):
        def snapshot(message):
            nonlocal previous
            output_perf = time.perf_counter()
            output_mono = time.monotonic()
            report = assess_snapshot(layout, message)
            if report["status"] in ("no_fresh_scene","frame_mismatch"):
                health[report["status"]] += 1
                return
            t = message["observed_at_s"]
            if previous is not None and t <= previous:
                return
            previous = t
            print(json.dumps(dict(observed_at_s=t, shared_output_monotonic_s=output_mono,
                                  shared_output_perf_s=output_perf, **report), allow_nan=False), file=frames)

        def event(kind, data):
            if kind in ("camera_observations", "camera_rgb_regions"):
                obs = data["message"]
                row = dict(sensor=obs["sensor_id"], cohort=data["cohort"], observed_at_s=obs["observed_at_s"],
                           source_capture_at_s=data["source_capture_at_s"], frame_id=obs["frame_id"],
                           measurement=kind)
                field = "regions" if kind == "camera_rgb_regions" else "detections"
                row[field] = obs[field]
                source = data.get("source", {})
                if "parallel_depth_status" in source:
                    row.update(parallel_depth_status=source["parallel_depth_status"],
                               depth_projection_ms=source.get("parallel_depth_projection_ms"),
                               depth_capture_at_s=source.get("depth_capture_monotonic_s"),
                               rgb_depth_skew_s=source.get("rgb_depth_skew_s"),
                               received_at_s=source.get("received_at_s"),
                               color_frame_number=source.get("color_frame_number"),
                               depth_frame_number=source.get("depth_frame_number"))
                print(json.dumps(row, allow_nan=False), file=views)
            elif kind == "rgb_triangulation":
                print(json.dumps(data, allow_nan=False), file=intersections)
            elif kind == "capture_rejected":
                health[data.get("reason","rejected")] += 1
        await observe(cfg, snapshot, duration=seconds, on_event=event)
    write_json(folder/"capture_health.json", dict(health))


def main():
    from holosync.stack9_camera import RGB_RESOLUTIONS
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Capture into a new directory")
    mode.add_argument("--replay", type=Path, help="Analyze existing frames.jsonl and layout.json offline")
    p.add_argument("--rig", type=Path)
    p.add_argument("--covariance", type=Path)
    p.add_argument("--seconds", type=float, default=40)
    p.add_argument("--parallel-depth", action="store_true",
                   help="Select between multiview RGB and same-frame measured depth, observer only")
    p.add_argument("--rgb-resolution", choices=RGB_RESOLUTIONS, help="Native RGB resolution for a new rgb_multiview capture")
    p.add_argument("--frontend", choices=("rgb_multiview","rgbd_supported"), default="rgb_multiview",
                   help="Frontend for a new capture (default: rgb_multiview)")
    p.add_argument("--layout", type=Path, default=ROOT/"configs/rgb_stack9.station01.json")
    args = p.parse_args()
    if args.replay:
        if args.rgb_resolution or args.parallel_depth:
            p.error("--rgb-resolution and --parallel-depth only apply to new captures")
        folder = args.replay.resolve()
        layout = load_layout(folder/"layout.json")
    else:
        if not np.isfinite(args.seconds) or args.seconds <= 0:
            p.error("Choose a positive duration")
        from holosync.stack9_camera import configuration
        layout = load_layout(args.layout)
        try:
            cfg = configuration(args.rig, args.covariance, full_view=True, frontend_mode=args.frontend,
                                rgb_resolution=args.rgb_resolution, layout=layout, parallel_depth=args.parallel_depth)
        except ValueError as exc:
            p.error(str(exc))
        if (cfg["world_reference"]["calibration_id"] != layout["calibration_id"] or
                abs(cfg["cube_size_m"] - layout["cube_side_m"]) > 1e-9):
            p.error("The stack layout and measured camera rig reference or cube size differ")
        folder = args.output.resolve()
        folder.mkdir(parents=True, exist_ok=False)
        cfg["acquisition"].update(d1_evidence_dir=str(folder/"images"), d1_evidence_hz=.15)
        write_json(folder/"layout.json", layout)
        write_json(folder/"config.json", cfg)
        write_json(folder/"session.json", dict(started=datetime.now().astimezone().isoformat(),
                   duration_requested_s=args.seconds, frontend=args.frontend, parallel_depth=args.parallel_depth,
                   rig_path=str(args.rig.resolve()) if args.rig else None,
                   covariance_path=str(args.covariance.resolve()) if args.covariance else None))
        asyncio.run(capture(cfg, layout, folder, args.seconds))
    with (folder/"frames.jsonl").open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    report = summarize(rows, layout)
    write_json(folder/"report.json", report)
    plot(report, layout, folder/"representative.png")
    print("Fresh cohorts:", report["fresh_cohorts"], "| Report:", folder/"report.json")
    if report["fresh_cohorts"]:
        print("Count histogram RGB:", report["count_histogram_rgb"])
        print("Observed three RGB stacks by relative layer order:", report["order_complete_frames"])
        print("All stacks matched fixed task sites:", report["designed_complete_frames"])
        print("Local shared snapshot timing:", report["timing"])
        for item in report["detected_footprints"]:
            print(item["cluster_id"], np.round(item["surface_xyz_mm"],1), list(item["patterns"].items())[:3])
    return 0 if rows else 2


if __name__ == "__main__":
    sys.exit(main())
