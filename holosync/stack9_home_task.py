"""One measured pick and place per camera-clear Home observation.

Home supplies the task and obstacle map until confirmed return to station Home.
The optical monitor is retained for offline review of earlier recordings.
"""
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np

from .spatial import RigidTransform
from .stack9_human_review import review_conflict
from .stack9_local import evaluate_local
from .stack9_scope import TransferScope
from .stack9_twin import _window


def camera_centers_mm(cfg):
    """RGB optical origins in OTS mm. Never substitute the depth camera origin."""
    world = RigidTransform(**cfg["world_reference"]["ots_from_workcell"])
    centers = {}
    evidence = cfg.get("acquisition", {}).get("d1_evidence_dir")
    if not evidence:
        return centers
    for c in cfg["cameras"]:
        sensor = c["sensor_id"]
        try:
            with (Path(evidence)/sensor/"frames.jsonl").open(encoding="utf-8-sig") as stream:
                frame = json.loads(stream.readline())
            meta = frame["source"]
            if frame["sensor_id"] != sensor or meta["serial"] != c["serial"]:
                continue
            rotation = np.asarray(meta["depth_to_color_rotation"],dtype=float)
            translation = np.asarray(meta["depth_to_color_translation_m"],dtype=float)
            if (rotation.shape != (3,3) or translation.shape != (3,)
                    or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-5)
                    or np.linalg.det(rotation) < 0 or not np.isfinite(translation).all()):
                continue
            mount = world.compose(RigidTransform(**c["T_workcell_camera"]))
            centers[sensor] = 1000*np.asarray(mount.point(-rotation.T @ translation))
        except (OSError, ValueError, KeyError, TypeError):
            # No optical metadata means no two-ray exemption for this camera.
            continue
    return centers


def optical_evidence(track):
    """Same optical provenance for the live IPC rows and the archived track log."""
    tri = track.get("triangulation") or {}
    if not tri:
        for observation in (track.get("camera_observations") or {}).values():
            if observation.get("measurement_source")=="single_rgbd":
                return dict(measurement_source="single_rgbd",sensors=track.get("sensors",[]),
                            quality_decision=observation.get("quality_decision") or {})
        return {}
    decision = tri.get("quality_decision") or {}
    result = dict(sensors=tri.get("contributing_sensor_ids", track.get("sensors", [])),
                  measurement_source="rgb_multiview", quality_decision=decision)
    if "ray_depth" in decision or tri.get("image_capture_times_s"):
        result["image_capture_times_s"] = tri.get("image_capture_times_s", {})
    return result


class HomeTask:
    def __init__(self, layout, geometry, inventory, move, home_check, *, camera_centers, now,
                 home_ots_mm=None, number=1, origin="station_home"):
        if home_check["valid"] is not True or origin not in ("station_home", "work_resume"):
            raise ValueError("A fresh stopped observation is required to commit a transfer")
        e = home_check["evidence"]
        self.scope = TransferScope(layout, geometry, move, home_ots_mm)
        self.tol = self.scope.tol
        if (e.get("scope"), e.get("site"), e.get("layer"), e.get("source_id"), e.get("source_color")) != (
                "pick", move["site"], move["layer"], move["object_id"], move["color"]):
            raise ValueError("Home check belongs to another transfer")
        frames = _window(layout, inventory, e, self.tol, now)
        if move["layer"] == 2 and e.get("covered_base_observations"):
            # The operator confirmed an existing stack, not the destination.
            # Recompute the role split and check raw positions against the
            # committed Home corridor, including the outbound/return legs.
            from .stack9_incremental import collaboration_roles
            roles, bases, middle, support = collaboration_roles(
                layout, geometry, inventory, move, e["window_observations"], placed=False)
            if (origin != "station_home" or "nominal_stack" not in move or middle or support is not None
                    or bases != e["covered_base_observations"] or roles != e.get("role_observations")
                    or any(self.scope.region(inventory["base_reviews"][site]["xyz_mm"])
                           or any(self.scope.region(point["xyz_mm"]) for point in points)
                           for site, points in bases.items())):
                raise ValueError("Reviewed base intersects or does not match the Home transfer")
        if "s4_trial" in move or "nominal_stack" in move:
            from .twin_s4 import check_support
            if origin != "station_home" or ("s4_trial" in move and number != 1):
                raise ValueError("Nominal trials must depart directly from station Home")
            check_support(layout,move,frames,evidence=e)
        source = [i for i, t in enumerate(inventory["tracks"]) if t["color"] == move["color"]
                  and math.dist(t["xyz_mm"], self.scope.source) <= self.tol]
        if len(source) != 1 or any(source[0] not in f or
                math.dist(f[source[0]]["xyz_mm"], self.scope.source) > self.tol for f in frames):
            raise ValueError("Missing measured Home source")
        self.layout, self.geometry, self.centers = layout, geometry, camera_centers
        self.inventory, self.move, self.check = deepcopy((inventory, move, home_check))
        self.summary = dict(number=number, origin=origin, committed_at_s=now,
                            exposure_s=e["last_exposure_s"], source_id=move["object_id"],
                            site=move["site"], layer=move["layer"])
        self.known = self.inventory["tracks"]
        self.source = source[0]
        # Only positively measured, independent Home locations may explain a
        # two-view ambiguity. Held obstacles cannot supply either ray.
        self.seen = {i: f[i]["xyz_mm"] for f in frames for i in f}
        self.last_conflict = None
        self.unresolved = None

    def record(self, transfer):
        return dict(self.summary, move=self.move, path=asdict(transfer), inventory=self.inventory,
                    check=self.check, motion_authorized=False)

    def _crossing(self, t, *, stamp, fence, now):
        """Recognise rays from two different, already measured same-colour cubes.

        A ray match alone is insufficient. Require depth disagreement consistent
        with the *farther* measured cube in multiple fresh exposures. Never
        suppress a point inside a protected column or transit corridor.
        """
        p = np.asarray(t["xyz_mm"], dtype=float)
        sensors = t.get("sensors", ())
        decision = t.get("quality_decision") or {}
        if (len(sensors) != 2 or len(set(sensors)) != 2 or
                t.get("measurement_source") != "rgb_multiview" or
                decision.get("reason") != "rgb_only" or self.scope.region(p) is not None):
            return None
        side = self.scope.side
        height = (p-self.scope.datum) @ self.scope.normal
        if not .5*side + self.scope.height_tol < height < 3*side:
            return None
        indices, depth = [], {}
        for sensor in sorted(sensors):
            if sensor not in self.centers:
                return None
            direction = p-self.centers[sensor]
            length = np.linalg.norm(direction)
            if not math.isfinite(length) or length <= side:
                return None
            direction /= length
            hits = []
            for i, point in self.seen.items():
                if self.known[i]["color"] != t["color"]:
                    continue
                delta = point-p
                distance = float(delta @ direction)
                if distance > side and np.linalg.norm(delta-distance*direction) <= self.tol:
                    hits.append((i, distance))
            if len(hits) != 1:
                return None
            i, distance = hits[0]
            indices.append(i)
            for alt in decision.get("alternatives", ()):
                if alt.get("sensors") != [sensor]:
                    continue
                gap = alt.get("distance_m", 0)*1000
                if (alt.get("rejected") != "inconsistent_depth" or not math.isfinite(gap)
                        or abs(gap-distance) > side/2):
                    return None
            # A rejected pose is only an additional consistency check. Its
            # Euclidean gap cannot distinguish foreground from background.
            sample = decision.get("ray_depth", {}).get(sensor)
            if not sample or decision.get("ray_depth_cohort_s") != stamp:
                continue
            color_at = sample["color_at_s"]
            depth_at = sample["depth_at_s"]
            if (color_at != t.get("image_capture_times_s", {}).get(sensor)
                    or not fence <= depth_at <= now or not fence <= color_at <= now
                    or sample["depth_frame"] is None):
                continue
            signed = 1000*sample["signed_gap_m"]
            rgb_range = 1000*sample["rgb_range_m"]
            # Positions in the scene are filtered. Check the raw and filtered
            # crossing against the same farther Home location along this ray.
            if not (abs(rgb_range-length) <= self.tol and signed > 0
                    and abs(signed-distance) <= side/2
                    and abs(rgb_range+signed-length-distance) <= side/2):
                return None
            depth[sensor] = sample
        if len(set(indices)) != 2:
            return None
        return (tuple(sorted(sensors)), tuple(indices)), depth

    def screen(self, rows, *, now, max_age_s, after=None, checkpoint=None):
        """Positive-only conflict monitor. Missing observations never become live XYZ."""
        rows = list(rows)[-7:]
        stamps = [r["observed_at_s"] for r in rows]
        self.unresolved = None
        last = stamps[-1] if stamps else None
        e = dict(scope="home_task_guard", home_task=dict(self.summary), checked_at_s=now,
                 last_exposure_s=last, age_ms=None if last is None else (now-last)*1000,
                 max_age_ms=max_age_s*1000, stable_cohorts=0, required_cohorts=7,
                 window_observations=[], checkpoint=checkpoint)

        def refuse(reason, item=None, retry=True):
            if item is not None:
                if "observed_at_s" not in item:
                    item = dict(item,observed_at_s=last)
                e["conflict"] = item
                self.last_conflict = (reason, deepcopy(item))
            return dict(valid=False, retry=retry, reason=reason, evidence=e)

        if any(r.get("status") == "frame_mismatch" for r in rows):
            return refuse("Home task camera coordinate frame changed", retry=False)
        if self.last_conflict:
            return refuse(*self.last_conflict)
        # A work-pose RESUME has already been remeasured after both operator
        # boundaries. There is no transit to wait through before before_vm.
        fence = (self.check["evidence"]["window_observations"][0]["observed_at_s"]
                 if self.summary["origin"] == "work_resume" else self.summary["committed_at_s"])
        if after is not None:
            fence = max(fence, math.nextafter(after, math.inf))
        if (len(rows) != 7 or not fence <= stamps[0] <= last <= now <= stamps[0]+max_age_s
                or any(a >= b for a,b in zip(stamps, stamps[1:]))
                or any(r.get("status") == "no_fresh_scene" for r in rows)):
            return refuse("Waiting for fresh safety observations")
        # Resolve by occupied location, never by the temporary camera handle.
        ambiguous, consumed = {}, set()
        observations, maps = [], []
        for r in rows:
            ids, occupied, bound = set(), set(), []
            known = list(self.known)
            for t in r["tracks"]:
                p = t["xyz_mm"]
                if len(p) != 3 or not all(map(math.isfinite, p)) or t["object_id"] in ids:
                    return refuse("Invalid or duplicate camera observation", retry=False)
                ids.add(t["object_id"])
                slots = [i for i,k in enumerate(self.known) if k["color"] == t["color"]
                         and math.dist(p, k["xyz_mm"]) <= self.tol]
                if not slots:
                    candidate = self._crossing(t, stamp=r["observed_at_s"],
                                               fence=max(fence, now-max_age_s), now=now)
                    if candidate is None:
                        return refuse(f"Unexpected {t['color']} {t['object_id']} near "
                                      f"{self.scope.region(p) or 'obstacle map'}",
                                      dict(t, observed_at_s=r["observed_at_s"]))
                    pair, depth = candidate
                    group = ambiguous.setdefault(pair, dict(xyz_mm=p, exposures=[], depth_votes=0,
                            depth_sensors=[], depth_checks=[], object_id=t["object_id"], slots=list(pair[1])))
                    if (math.dist(group["xyz_mm"], p) > self.tol or
                            r["observed_at_s"] in group["exposures"]):
                        return refuse("Conflicting two-view detections", t)
                    group["exposures"].append(r["observed_at_s"])
                    for sensor, sample in depth.items():
                        keys = {(pair, sensor, k, sample[k]) for k in ("depth_at_s", "depth_frame") if k in sample}
                        if not consumed.isdisjoint(keys):
                            return refuse("Repeated depth frame in two-view check")
                        consumed.update(keys)
                        group["depth_checks"].append(dict(sensor=sensor, exposure_s=r["observed_at_s"], **sample))
                    group["depth_votes"] += int(bool(depth))
                    group["depth_sensors"] = sorted(set(group["depth_sensors"]).union(depth))
                    continue
                if len(slots) != 1 or slots[0] in occupied:
                    return refuse("Ambiguous location in committed obstacle map", t)
                i = slots[0]
                if i == self.source and math.dist(p, self.scope.source) > self.tol:
                    return refuse("Pick source shifted since Home", t)
                occupied.add(i)
                bound.append(t)
                known[i] = dict(known[i], xyz_mm=p)
            observations.append(dict(observed_at_s=r["observed_at_s"], tracks=bound))
            maps.append(known)
        e["two_view_ambiguities"] = list(ambiguous.values())
        for group in ambiguous.values():
            if group["depth_votes"] < 2 or len(group["depth_sensors"]) != 2:
                # Keep the suspect location for a stopped UI only. An incomplete
                # depth check is not a measured blocker or a relocation request.
                self.unresolved = dict(group, color=self.known[group["slots"][0]]["color"],
                                       observed_at_s=group["exposures"][-1], unverified=True)
                return refuse("Two-view intersection needs independent depth checks")
        if not any(s["tracks"] for s in observations):
            return refuse("No usable camera observations in the workcell")
        e.update(window_observations=observations, tracks=observations[-1]["tracks"])
        conflict = review_conflict(self.layout, self.inventory, observations)
        if conflict:
            return refuse(conflict, observations[-1])
        review = self.scope.review(self.inventory, observations)
        if review["conflicts"]:
            return refuse("New obstacle in the committed path", review["conflicts"][0])
        # Check all occupied locations together, including covered supports.
        # This is a conservative geometry test, never a measured camera row.
        for row, known in zip(observations, maps):
            roles, issue = evaluate_local(self.layout, self.geometry, dict(tracks=known), self.move)
            if roles is None:
                return refuse(issue, row)
        e.update(stable_cohorts=7, transfer_review=review)
        return dict(valid=True, retry=False, reason="Committed Home task, no new conflict", evidence=e)
