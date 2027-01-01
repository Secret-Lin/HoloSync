"""Local calibrated rig -> original fusion engine -> collaborative task state."""
from collections import Counter
import math
import time

from .research_fusion import RGB_RIG_SOURCE


def _check_group(board, frames, observed, max_age):
    stamp = round(observed, 6)
    if board._last_consumed_capture is not None and stamp <= board._last_consumed_capture:
        raise ValueError("Duplicate or reordered research cohort")
    if (len(frames) != len(board.expected_camera_ids)
            or {f.sensor_id for f in frames} != board.expected_camera_ids
            or not frames or abs(min(f.observed_at_s for f in frames) - observed) > 1e-6):
        raise ValueError("Expected a complete cohort with its oldest camera timestamp")
    age_limit = min(max_age, board.scene_max_age_s)
    if not -.02 <= board.clock() - observed <= age_limit:
        raise ValueError("Stale or future research cohort")
    return stamp, age_limit


def _depth_track(board, d, observed, radius):
    nearby = [key for key,t in board.tracks.items()
              if t["color"] == d["color"] and 0 <= observed-t["last_seen"] <= board.lost_timeout_s
              and math.dist(t["position"], d["position"]) <= radius]
    return nearby[0] if len(nearby) == 1 else None


def corroborated_depth(board, intersections, candidates, observed, side):
    """A single-camera fallback can maintain a recent location, not initialize one.

    Use recent tracks only as a gate. Never copy their coordinates as a current
    measurement or match by a permanent ID. Keep uncertain candidates in the
    per-camera logs, outside the shared scene.
    """
    if not candidates:
        return []
    radius = min(board.association_radius_m, .5*side)
    possible = {}
    for d in candidates:
        i = _depth_track(board, d, observed, radius)
        if i is None or d["quality"] < board.quality_threshold:
            continue
        if any(item["color"] == d["color"] and
               math.dist(item["position"], board.tracks[i]["position"]) <= radius for item in intersections):
            continue
        if i in possible:
            possible[i] = None  # Two competing positions for one prior location.
        else:
            possible[i] = d
    return [v for v in possible.values() if v is not None]


def select_rig_measurements(board, solver, frames, regions, joint, owners, observed, side, plane,
                            *, skew, earliest):
    """Select one graph factor per object from correlated RGB / RGB-D options.

    Only a multiview intersection can initialize a track. Depth may replace
    it on an established track, or keep that track alive during occlusion.
    A loser does not move the winning measurement or refresh its timestamp.
    """
    from .cube_depth_support import depth_options, ray_depth_checks, recover_touching

    def cost(item):
        return item["quality_decision"]["trace_m2"]

    def summary(item):
        return dict(sensors=item["sensors"], quality=item["quality"], trace_m2=cost(item))

    by_sensor = {f.sensor_id: f for f in frames}
    oldest, newest = observed, max(f.observed_at_s for f in frames)
    # Bind diagnostics before split recovery or a winning depth pose can
    # change the oldest capture. Never feed them to the pose selector.
    range_checks = ray_depth_checks(joint, regions, owners, frames, side, skew=skew,
                                    earliest=earliest, min_quality=board.quality_threshold)
    if any("depth_parts" in r for items in regions.values() for r in items):
        # Keep the raw recorder and the original fragment indices unchanged.
        joint, owners = list(joint), dict(owners)
        regions = {s: list(items) for s,items in regions.items()}
        oldest, newest = recover_touching(joint, regions, owners, frames, side, plane, skew=skew,
                                          earliest=earliest, tolerance=board.fusion_radius_m)
    winners = [solver.score_centroid(item) for item in joint]
    for item in winners:
        item["quality_decision"].update(reason="rgb_only", alternatives=[])
    depth = []
    radius = min(board.association_radius_m, .5*side)
    for owner, raw in depth_options(joint, regions, owners, frames, side, plane, skew=skew, earliest=earliest):
        if raw["quality"] < board.quality_threshold:
            continue
        layer = raw.get("adjacent_layer")
        if layer and not (layer["neighbor_quality"] >= board.quality_threshold
                          and layer["neighbor_depth_quality"] >= board.quality_threshold):
            continue
        key = _depth_track(board, raw, observed, radius)
        depth.append((owner, solver.score_centroid(raw), key))

    # Strongest candidates reserve the skew budget first. Two separately
    # acceptable exposures can still violate the *joint* skew constraint.
    singles, replacements, used_tracks = [], {}, set()
    for owner, d, key in sorted(depth, key=lambda pair: (cost(pair[1]), pair[1]["sensors"])):
        when = d["depth_capture_at_s"]
        if max(newest, when)-min(oldest, when) > skew:
            continue
        if owner is not None:
            rgb = winners[owner]
            decision = replacements.get(owner, rgb)["quality_decision"]
            gap = math.dist(d["position"], rgb["position"])
            entry = dict(summary(d), distance_m=gap)
            decision["alternatives"].append(entry)
            if owner in replacements:
                continue
            if (d["color"] != rgb["color"] or gap > board.fusion_radius_m
                    or any(i != owner and math.dist(d["position"], r["position"]) < .90*side
                           for i,r in enumerate(joint))):
                entry["rejected"] = "inconsistent_depth"
                continue
            if key is None:
                entry["rejected"] = "requires_track"
                continue
            decision["reason"] = "min_variance"
            if rgb["quality"] >= board.quality_threshold and cost(rgb) <= cost(d):
                continue
        elif key is None or any(r["color"] == d["color"] and
                                math.dist(r["position"], board.tracks[key]["position"]) <= radius for r in joint):
            continue
        if key in used_tracks or any(math.dist(d["position"], other["position"]) < .90*side for other in singles):
            continue
        if owner is None:
            d["quality_decision"].update(reason="depth_only", alternatives=[])
            if "adjacent_layer" in d:
                d["quality_decision"]["adjacent_layer"] = d["adjacent_layer"]
        else:
            replacements[owner] = d
            d["quality_decision"].update(reason="min_variance" if rgb["quality"] >= board.quality_threshold
                                          else "rgb_below_threshold",
                                          alternatives=[*decision["alternatives"][:-1],
                                                        dict(summary(rgb), distance_m=gap)])
        used_tracks.add(key)
        singles.append(d)
        oldest, newest = min(oldest, when), max(newest, when)
        frame = by_sensor[d["sensors"][0]]
        frame.observed_at_s = min(frame.observed_at_s, when)
    for i, checks in range_checks.items():
        decision = winners[i]["quality_decision"]
        if i in replacements or decision["reason"] != "rgb_only":
            continue
        # The depth checks must fit the final cohort, including the selected
        # depth factors for other objects, without extending its timestamp.
        stamps = [oldest, newest, *(v["depth_at_s"] for v in checks.values())]
        if max(stamps)-min(stamps) <= skew:
            decision["ray_depth"] = checks
            decision["ray_depth_cohort_s"] = round(oldest, 6)
    return [r for i,r in enumerate(winners) if i not in replacements], singles


async def fuse_research_cohort(board, solver, frames, detections, observed, sequence, recorder, max_age):
    """Caller serializes board updates. No external socket can inject a solved pose."""
    stamp, age_limit = _check_group(board, frames, observed, max_age)
    if len(frames) != len(detections):
        raise ValueError("Expected one detection list per camera frame")
    batches = {}
    for f, items in zip(frames, detections):
        batch = []
        for item in items:
            view = board._detection(item)
            view.update(observed_at_s=f.observed_at_s, received_at_s=f.received_at_s)
            for field in ("rotation_xyzw", "covariance", "detector"):
                if field in item:
                    view[field] = item[field]
            batch.append(view)
        batches[f.sensor_id] = dict(time=stamp, detections=batch)
    await _fuse_batches(board, solver, frames, observed, sequence, recorder, stamp, age_limit, batches)


async def fuse_triangulated_cohort(board, solver, frames, triangulated, observed, sequence, recorder, max_age,
                                   *, depth_supplements=()):
    """Track joint centroids. Each distinct matched set of camera rays is one observation."""
    stamp, age_limit = _check_group(board, frames, observed, max_age)
    by_sensor = {f.sensor_id: f for f in frames}
    joint = []
    for item in triangulated:
        view = board._detection(item)
        sensors = item["sensors"]
        if (not isinstance(sensors, (tuple, list)) or len(sensors) < 2
                or len(set(sensors)) != len(sensors) or not set(sensors) <= by_sensor.keys()):
            raise ValueError("RGB intersection needs at least two distinct capture cameras")
        captures = {}
        for sensor in sorted(sensors):
            frame = by_sensor[sensor]
            meta = getattr(frame, "metadata", None) or {}
            captured = meta.get("color_capture_monotonic_s", frame.observed_at_s)
            if not math.isfinite(captured):
                raise ValueError("Nonfinite RGB exposure time")
            captures[sensor] = captured
        view.update(observed_at_s=min(captures.values()),
                    received_at_s=max(by_sensor[s].received_at_s for s in sensors),
                    triangulation=dict(frame_id=board.frame_id, contributing_sensor_ids=list(captures),
                                       image_capture_times_s=captures,
                                       position_m=list(view["position"])))
        if item.get("covariance_m2") is not None:
            view["covariance"] = item["covariance_m2"]
            view["triangulation"]["measurement_covariance_m2"] = [list(row) for row in view["covariance"]]
        if "quality_decision" in item:
            view["triangulation"]["quality_decision"] = item["quality_decision"]
        if item.get("table_support_used"):
            view["triangulation"]["table_support_used"] = True
        if item.get("joined_fragment_sensors"):
            view["triangulation"]["joined_fragment_sensors"] = list(item["joined_fragment_sensors"])
        if item.get("depth_split_times_s"):
            split = item["depth_split_times_s"]
            for sensor, when in split.items():
                frame = by_sensor.get(sensor)
                meta = getattr(frame, "metadata", None) or {}
                if (sensor not in captures or meta.get("parallel_depth_status") != "ready"
                        or meta.get("color_frame_number") != frame.sequence
                        or meta.get("depth_frame_number") is None
                        or not math.isfinite(when) or when != meta.get("depth_capture_monotonic_s")
                        or when < observed-1e-6):
                    raise ValueError("Split silhouette needs matching current depth")
            view["observed_at_s"] = min(view["observed_at_s"], *split.values())
            view["triangulation"]["depth_split_times_s"] = dict(split)
        if item.get("ray_rms_m") is not None:
            residual = float(item["ray_rms_m"])
            if not math.isfinite(residual) or residual < 0.:
                raise ValueError("Invalid ray intersection residual")
            view["triangulation"]["ray_rms_m"] = residual
        joint.append(view)
    # A cohort of already matched intersections is one batch of distinct
    # objects. This reuses temporal handle association without merging them.
    batches = {RGB_RIG_SOURCE: dict(time=stamp, detections=joint)}
    for item in depth_supplements:
        sensors = item.get("sensors", [])
        if (item.get("measurement_source") != "single_rgbd" or len(sensors) != 1
                or sensors[0] not in by_sensor):
            raise ValueError("Expected one real camera for a depth supplement")
        sensor = sensors[0]
        frame = by_sensor[sensor]
        meta = frame.metadata
        color_at = meta["color_capture_monotonic_s"]
        depth_at = item["depth_capture_at_s"]
        if (meta.get("parallel_depth_status") != "ready"
                or meta.get("depth_capture_monotonic_s") != depth_at
                or meta.get("depth_frame_number") != item["depth_frame_number"]
                or item["color_frame_number"] != frame.sequence
                or not math.isfinite(depth_at) or not math.isfinite(color_at)
                or min(color_at, depth_at) < observed-1e-6):
            raise ValueError("Depth supplement must come from the current RGB-D exposure")
        view = board._detection(item)
        view.update(observed_at_s=min(color_at, depth_at), received_at_s=frame.received_at_s,
                    covariance=item["covariance_m2"], depth_capture_at_s=depth_at,
                    color_capture_at_s=color_at, samples=item["samples"])
        if "quality_decision" in item:
            view["quality_decision"] = item["quality_decision"]
        batches.setdefault(sensor, dict(time=stamp, detections=[]))["detections"].append(view)
    await _fuse_batches(board, solver, frames, observed, sequence, recorder, stamp, age_limit, batches,
                        joint_rgb=True)


async def _fuse_batches(board, solver, frames, observed, sequence, recorder, stamp, age_limit, batches,
                        joint_rgb=False):
    # Only an original measurement is a solver input; a temporary association
    # center computed across independent views is never submitted as a factor.
    clusters, assigned, _ = board._associate_batches(board.clock(), batches)
    objects = []
    for i, cluster in enumerate(clusters):
        if i not in assigned:
            if joint_rgb and RGB_RIG_SOURCE not in cluster["views"]:
                continue  # Never spawn a new shared track from a lone RGB-D sample.
            assigned[i] = f"cube-{board._next_track:06d}"
            board._next_track += 1
        objects.append(dict(name=assigned[i], color=cluster["color"], views=cluster["views"]))
    start = time.perf_counter()
    try:
        results = await solver.solve(sequence, objects)
    except ValueError as exc:
        raise RuntimeError("Original fusion rejected a pose, stopping this session") from exc
    solved_at = time.perf_counter()
    elapsed = (solved_at - start) * 1000
    now = board.clock()
    if now - observed > age_limit:
        # The native graph has already advanced. Do not silently reuse it after
        # rejecting a completed update, or publish the just-expired estimate.
        raise RuntimeError("Research result expired during fusion. Restart this session.")
    if not results.keys() <= set(assigned.values()):
        raise RuntimeError("Unexpected research object handle")
    solved, names = [], {}
    for obj in objects:
        name = obj["name"]
        if name not in results:
            continue
        r = results[name]
        sensors = r["sensors"]
        if not sensors or not set(sensors) <= obj["views"].keys():
            raise RuntimeError("Invalid research support")
        raw = {}
        if joint_rgb and RGB_RIG_SOURCE in obj["views"]:
            if sensors != [RGB_RIG_SOURCE]:
                raise RuntimeError("Unexpected native support for a joint RGB measurement")
            v = obj["views"][RGB_RIG_SOURCE]
            provenance = v["triangulation"]
            result = dict(r, sensors=provenance["contributing_sensor_ids"], triangulation=provenance)
            quality = v["quality"]
        else:
            result = dict(r)
            raw = {s: dict(position=obj["views"][s]["position"], observed_at_s=stamp,
                           source_capture_at_s=obj["views"][s]["observed_at_s"]) for s in sensors}
            if joint_rgb:
                for s in sensors:
                    view = obj["views"][s]
                    raw[s].update(measurement_source="single_rgbd", depth_capture_at_s=view["depth_capture_at_s"],
                                  color_capture_at_s=view["color_capture_at_s"], samples=view["samples"])
                    if "quality_decision" in view:
                        raw[s].update(quality_decision=view["quality_decision"],
                                      measurement_covariance_m2=view["covariance"])
            quality = sum(obj["views"][s]["quality"] for s in sensors)/len(sensors)
        names[len(solved)] = name
        solved.append(dict(result, fusion_backend="research", color=obj["color"], times=[stamp],
                           quality=quality, camera_observations=raw))
    if recorder is not None:
        joint_stats = {}
        if joint_rgb:
            intersections = [o for o in objects if RGB_RIG_SOURCE in o["views"]]
            joint_stats = dict(input_joint_centroids=len(intersections),
                               input_depth_supplements=len(objects)-len(intersections),
                               input_image_supports=sum(len(obj["views"][RGB_RIG_SOURCE]["triangulation"]
                                                            ["contributing_sensor_ids"]) for obj in intersections))
        recorder.write("research_output", cohort=sequence, observed_at_s=observed, output_at_s=now,
                       solver_ms=elapsed, solved_perf_s=solved_at, objects=len(solved), observations=sum(len(o["views"]) for o in objects),
                       multiview=sum(len(r["sensors"]) >= 2 for r in solved),
                       health=dict(Counter(r["health"] for r in solved)), **joint_stats)
    board._last_consumed_capture = stamp
    board._scene_expired = False
    board._fusion_audit["consumed_cohorts"] += 1
    board._fusion_audit["last_cohort"] = dict(observed_at_s=stamp, applied_at_s=now,
        first_arrived_at_s=min(f.received_at_s for f in frames), complete=True, missing_camera_ids=[],
        detection_count=sum(len(b["detections"]) for b in batches.values()),
        fusion_backend="research", solved_objects=len(solved))
    board._apply_clusters(now, solved, names, stamp)
    board._advance_operations(now)
    board.revision += 1
