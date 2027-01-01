"""Observation-driven, color-count workflow for the collaborative cube demo.

Perception frontends submit detections without object IDs. This module fuses
recent camera batches, owns ephemeral track IDs, derives object states from the
current fused scene, and keeps color-level operations independent of tracks.
"""
from copy import deepcopy
import math
from statistics import median
from uuid import uuid4

from .spatial import RigidTransform


class ColorSortError(ValueError):
    pass


DEFAULT_TARGETS = {
    # Centers and table heights are intentionally deployment-configured.
    # A missing target means tracking works, but placement cannot be verified.
}


class ColorSortBoard:
    COLORS = {"red": 2, "green": 3, "blue": 4}

    def __init__(self, *, clock=None, targets=None, cube_size=0.04,
                 fusion_window_s=0.15, quality_threshold=0.55,
                 fusion_radius_m=0.018, association_radius_m=0.12,
                 lost_timeout_s=0.75, success_hold_s=0.4,
                 operation_timeout_s=60.0, manual_fail_threshold=0.7,
                 frame_id="ots_world", camera_transforms=None,
                 expected_camera_ids=None, cohort_wait_s=0.22,
                 support_xy_tolerance_m=None, scene_max_age_s=0.75,
                 position_filter_captures=1, support_history_window_s=0.8):
        import time
        self.clock = clock or time.monotonic
        self.targets = deepcopy(targets or {})
        self.camera_transforms = {}
        self.camera_frame_ids = {}
        for sensor, transform in (camera_transforms or {}).items():
            try:
                self.camera_transforms[sensor] = RigidTransform(transform["position"], transform["rotation"])
                self.camera_frame_ids[sensor] = transform.get("frame_id", sensor)
            except (KeyError, TypeError, ValueError) as exc:
                raise ColorSortError(f"invalid camera transform for {sensor}: {exc}") from exc
        self.cube_size = float(cube_size)
        self.fusion_window_s = float(fusion_window_s)
        self.quality_threshold = float(quality_threshold)
        self.fusion_radius_m = float(fusion_radius_m)
        self.association_radius_m = float(association_radius_m)
        self.lost_timeout_s = float(lost_timeout_s)
        self.success_hold_s = float(success_hold_s)
        self.operation_timeout_s = float(operation_timeout_s)
        self.manual_fail_threshold = float(manual_fail_threshold)
        self.frame_id = frame_id
        if expected_camera_ids is not None and (not isinstance(expected_camera_ids, (list, tuple, set))
                or not expected_camera_ids or any(not isinstance(sensor, str) or not sensor
                                                  for sensor in expected_camera_ids)):
            raise ColorSortError("expected_camera_ids must be a nonempty collection of sensor names")
        self.expected_camera_ids = frozenset(expected_camera_ids or ())
        self.cohort_wait_s = self._finite(cohort_wait_s, "cohort_wait_s")
        if self.cohort_wait_s < 0:
            raise ColorSortError("cohort_wait_s must be nonnegative")
        self.scene_max_age_s = self._finite(scene_max_age_s, "scene_max_age_s")
        if self.scene_max_age_s <= 0:
            raise ColorSortError("scene_max_age_s must be positive")
        if type(position_filter_captures) is not int or not 1 <= position_filter_captures <= 9:
            raise ColorSortError("position_filter_captures must be an integer in [1, 9]")
        self.position_filter_captures = position_filter_captures
        self.support_history_window_s = self._finite(support_history_window_s, "support_history_window_s")
        if self.support_history_window_s <= 0:
            raise ColorSortError("support_history_window_s must be positive")
        self.support_xy_tolerance_m = (None if support_xy_tolerance_m is None
            else self._finite(support_xy_tolerance_m, "support_xy_tolerance_m"))
        if self.support_xy_tolerance_m is not None and self.support_xy_tolerance_m <= 0:
            raise ColorSortError("support_xy_tolerance_m must be positive")
        self.session_id = str(uuid4())
        self.revision = 0
        self.batches = {}
        self.tracks = {}
        self.operations = {}
        self.manual_evidence = {}
        self._next_track = 1
        self._last_verified_counts = {color: 0 for color in self.COLORS}
        self._pending_cohorts = {}
        self._last_consumed_capture = None
        self._fusion_audit = {"mode": "capture_cohorts" if self.expected_camera_ids else "latest_batches",
                              "consumed_cohorts": 0, "partial_cohorts": 0,
                              "ignored_old_packets": 0, "expired_tracks": 0,
                              "conflict_dropped_tracks": 0, "quality_dropped_tracks": 0,
                              "distinct_layer_conflict_exemptions": 0,
                              "scene_age_dropped_tracks": 0, "scene_expirations": 0,
                              "multiplicity_certificates_formed": 0,
                              "multiplicity_certificates_revoked": 0,
                              "last_cohort": None}
        self._scene_expired = False

    @staticmethod
    def _finite(value, label):
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ColorSortError(f"{label} must be finite") from exc
        if not math.isfinite(result):
            raise ColorSortError(f"{label} must be finite")
        return result

    def _detection(self, value):
        if not isinstance(value, dict):
            raise ColorSortError("each detection must be an object")
        color = value.get("color")
        if color not in self.COLORS:
            raise ColorSortError("detection color must be red, green, or blue")
        pos = value.get("position")
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            raise ColorSortError("position must contain three coordinates in meters")
        position = [self._finite(v, "position") for v in pos]
        quality = self._finite(value.get("quality"), "quality")
        if not 0 <= quality <= 1:
            raise ColorSortError("quality must be in [0, 1]")
        return {"color": color, "position": position, "quality": quality}

    def submit_observations(self, device_id, message):
        """Accept one camera's complete current detection batch (without IDs)."""
        sensor_id = message.get("sensor_id")
        if not isinstance(sensor_id, str) or not 1 <= len(sensor_id) <= 64:
            raise ColorSortError("sensor_id must be 1..64 characters")
        if self.expected_camera_ids and sensor_id not in self.expected_camera_ids:
            raise ColorSortError("sensor_id is not in expected_camera_ids")
        source_frame = message.get("frame_id")
        transform = None
        if source_frame != self.frame_id:
            transform = self.camera_transforms.get(sensor_id)
            if transform is None:
                raise ColorSortError(f"no calibrated transform for sensor {sensor_id} into {self.frame_id}")
            if source_frame != self.camera_frame_ids[sensor_id]:
                raise ColorSortError(f"frame_id does not match configured camera frame for {sensor_id}")
        timestamp = self._finite(message.get("observed_at_s"), "observed_at_s")
        now = self.clock()
        if timestamp > now + 0.05 or now - timestamp > 2.0:
            raise ColorSortError("observation timestamp is future or stale")
        detections = message.get("detections")
        if not isinstance(detections, list) or len(detections) > 128:
            raise ColorSortError("detections must be a list of at most 128 items")
        batch = [self._detection(item) for item in detections]
        if transform is not None:
            for detection in batch:
                detection["position"] = list(transform.point(detection["position"]))
        camera_batch = {"device_id": device_id, "time": timestamp, "detections": batch}
        if self.expected_camera_ids:
            # Synchronized cameras declare a shared capture timestamp. Waiting
            # starts at receipt of the first packet, not at capture time.
            capture_key = round(timestamp, 6)
            if self._last_consumed_capture is not None and capture_key <= self._last_consumed_capture:
                self._fusion_audit["ignored_old_packets"] += 1
            else:
                cohort = self._pending_cohorts.setdefault(capture_key,
                    {"first_arrived_at_s": now, "batches": {}})
                cohort["batches"][sensor_id] = camera_batch
        else:
            self.batches[sensor_id] = camera_batch
        self._fuse(now)
        self._advance_operations(now)
        self.revision += 1
        return self.snapshot()

    @staticmethod
    def _distance(a, b):
        return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))

    def _different_observed_layers(self, left, right):
        """Two valid observed stack layers are not alternative poses of one cube."""
        left_layer, right_layer = self._target_layer(left), self._target_layer(right)
        return left_layer is not None and right_layer is not None and left_layer != right_layer

    def _association_compatible(self, track, cluster):
        # A currently stationary target-layer track cannot be stolen by a
        # distinct observed layer merely because the 12 cm motion gate admits
        # both. No stable physical identity is promised across a disappearance.
        if cluster.get("times") and max(cluster["times"]) - track["last_seen"] > self.lost_timeout_s:
            return False
        return (track.get("moving", False)
                or not self._different_observed_layers(track, cluster))

    def _measurement_estimate(self, track, cluster):
        position, observed_at = list(cluster["position"]), max(cluster["times"])
        history = track.setdefault("_measurement_history", [])
        if history and observed_at <= history[-1]["observed_at_s"]:
            if self.expected_camera_ids or observed_at < history[-1]["observed_at_s"]:
                return
            # Legacy asynchronous fusion can add another camera at the same
            # capture timestamp. Replace that estimate; do not count it as a
            # new temporal sample or leave the first camera's position frozen.
            history.pop()
        previous = list(track["position"])
        prior_spread = max((self._distance(previous, row["position"]) for row in history), default=0.)
        raw_jump = bool(history and (
            self._distance(history[-1]["position"], position) > self.fusion_radius_m
            or self._distance(previous, position) > .01 + prior_spread))
        if raw_jump:
            history.clear()
        history.append({"observed_at_s": observed_at, "position": position})
        del history[:-self.position_filter_captures]
        external = cluster.get("fusion_backend") == "research"
        estimate = position[:] if external else [median(row["position"][axis] for row in history) for axis in range(3)]
        coherent_motion = False
        if len(history) >= 3:
            delta = [history[-1]["position"][axis] - history[0]["position"][axis] for axis in range(3)]
            span = history[-1]["observed_at_s"] - history[0]["observed_at_s"]
            distance = math.sqrt(sum(value * value for value in delta))
            # A causal median must not hide a small, consistent drift. Compare
            # measured trend over the unchanged stability duration/10 mm gate.
            coherent_motion = (span > 0 and distance * self.success_hold_s / span > .01
                and all(sum((right["position"][axis] - left["position"][axis]) * delta[axis]
                            for axis in range(3)) > 0 for left, right in zip(history, history[1:])))
        track["previous_position"] = previous
        track["position"] = estimate
        track["measurement_position"] = position
        track["moving"] = raw_jump or coherent_motion or self._distance(previous, estimate) > .01
        track["position_estimator"] = {"method": "FusionManager/iSAM2" if external else "causal_coordinate_median",
            "new_capture_count": len(history), "oldest_capture_at_s": history[0]["observed_at_s"],
            "latest_capture_at_s": observed_at, "raw_jump_reset": raw_jump,
            "coherent_motion": coherent_motion,
            "observed_spread_m": max(self._distance(estimate, row["position"]) for row in history)}

    def _fuse(self, now):
        if self.expected_camera_ids:
            for capture, cohort in sorted(list(self._pending_cohorts.items())):
                complete = self.expected_camera_ids.issubset(cohort["batches"])
                if not complete and now - cohort["first_arrived_at_s"] < self.cohort_wait_s:
                    # Preserve temporal order if a newer complete group arrives
                    # before an older group has reached its partial deadline.
                    break
                del self._pending_cohorts[capture]
                self._last_consumed_capture = capture
                self._fusion_audit["consumed_cohorts"] += 1
                self._fusion_audit["partial_cohorts"] += not complete
                self._fusion_audit["last_cohort"] = {
                    "observed_at_s": capture, "applied_at_s": now,
                    "first_arrived_at_s": cohort["first_arrived_at_s"],
                    "complete": complete,
                    "missing_camera_ids": sorted(self.expected_camera_ids.difference(cohort["batches"])),
                    "detection_count": sum(len(batch["detections"]) for batch in cohort["batches"].values())}
                self._fuse_batches(now, cohort["batches"])
                self._scene_expired = False
            # Polling can expire genuinely old tracks but cannot re-consume a
            # frame, clear motion evidence or refresh a stability anchor.
            self._expire_tracks(self._last_consumed_capture if self._last_consumed_capture is not None else now)
            self._expire_scene(now)
            self._derive_states(now)
            return
        recent_batches = {sensor: batch for sensor, batch in self.batches.items()
                          if 0.0 <= now - batch["time"] <= 2.0}
        self._fuse_batches(now, recent_batches)

    def _expire_tracks(self, now):
        for track_id, track in list(self.tracks.items()):
            if now - track["last_seen"] > self.lost_timeout_s:
                del self.tracks[track_id]
                self.manual_evidence.pop(track_id, None)
                self._fusion_audit["expired_tracks"] += 1

    def _expire_scene(self, now):
        if (self.expected_camera_ids and self._last_consumed_capture is not None
                and now - self._last_consumed_capture > self.scene_max_age_s):
            if not self._scene_expired:
                self._fusion_audit["scene_expirations"] += 1
            self._fusion_audit["scene_age_dropped_tracks"] += len(self.tracks)
            self.tracks.clear()
            self.manual_evidence.clear()
            self._scene_expired = True

    def _fuse_batches(self, now, recent_batches):
        clusters, assigned, newest_capture = self._associate_batches(now, recent_batches)
        self._apply_clusters(now, clusters, assigned, newest_capture)

    def _associate_batches(self, now, recent_batches):
        """Assign ephemeral handles. Keep individual views for external pose solvers."""
        samples = []
        newest_capture = max((batch["time"] for batch in recent_batches.values()), default=-math.inf)
        # Resolve current evidence atomically before applying wall-time expiry.
        # A fresh group arriving on the same control tick as the age boundary
        # must not lose a valid association merely due to statement ordering.
        # Actual observation gaps still expire here; unmatched/stale tracks
        # are always removed against `now` before publishing below.
        self._expire_tracks(newest_capture if self.expected_camera_ids else now)
        for sensor, batch in recent_batches.items():
            if newest_capture - batch["time"] <= self.fusion_window_s:
                for detection in batch["detections"]:
                    samples.append((sensor, batch["time"], detection))
        samples.sort(key=lambda row: (-row[2]["quality"], row[0]))
        clusters = []
        for sensor, timestamp, detection in samples:
            choice = None
            for cluster in clusters:
                if cluster["color"] != detection["color"]:
                    continue
                # A complete camera batch contains distinct detections. Never
                # merge two objects from one view into one fused object.
                if sensor in cluster["sensors"]:
                    continue
                center = cluster["position"]
                if self._distance(center, detection["position"]) <= self.fusion_radius_m:
                    choice = cluster
                    break
            if choice is None:
                clusters.append({"color": detection["color"], "position": list(detection["position"]),
                                 "quality": detection["quality"], "sensors": {sensor},
                                 "times": [timestamp], "weights": [detection["quality"]], "views": {sensor: detection},
                                 "camera_observations": {sensor: {"position": list(detection["position"]),
                                                                  "observed_at_s": timestamp}}})
            else:
                old_weight = sum(choice["weights"])
                total = old_weight + detection["quality"]
                choice["position"] = [(choice["position"][i] * old_weight + detection["position"][i] * detection["quality"]) / total
                                       for i in range(3)]
                choice["quality"] = min(1.0, total / len(choice["weights"] + [detection["quality"]]))
                choice["sensors"].add(sensor)
                choice["views"][sensor] = detection
                choice["times"].append(timestamp)
                choice["weights"].append(detection["quality"])
                choice["camera_observations"][sensor] = {"position": list(detection["position"]),
                                                         "observed_at_s": timestamp}

        # If two camera batches disagree about the location of what would be
        # the same extant track, neither estimate refreshes that track. This
        # lets the normal loss gate expire it instead of manufacturing a jump.
        conflicted = set()
        conflicted_tracks = set()
        for left in range(len(clusters)):
            for right in range(left + 1, len(clusters)):
                a, b = clusters[left], clusters[right]
                if a["color"] != b["color"] or a["sensors"] & b["sensors"]:
                    continue
                if self._distance(a["position"], b["position"]) <= self.fusion_radius_m:
                    continue
                if self._different_observed_layers(a, b):
                    self._fusion_audit["distinct_layer_conflict_exemptions"] += 1
                    continue
                for track_id, track in self.tracks.items():
                    if track["color"] != a["color"]:
                        continue
                    da = self._distance(track["position"], a["position"])
                    db = self._distance(track["position"], b["position"])
                    if da <= self.association_radius_m and db <= self.association_radius_m:
                        # Do not call it a conflict if each sample is clearly
                        # closer to a different existing same-color track.
                        nearest_a = min((self._distance(t["position"], a["position"]), key)
                                        for key, t in self.tracks.items() if t["color"] == a["color"])[1]
                        nearest_b = min((self._distance(t["position"], b["position"]), key)
                                        for key, t in self.tracks.items() if t["color"] == b["color"])[1]
                        if nearest_a == nearest_b == track_id:
                            conflicted.update((left, right))
                            conflicted_tracks.add(track_id)
                        break
        rejected = {index for index, cluster in enumerate(clusters)
                    if cluster["quality"] < self.quality_threshold}
        rejected_track_ids = set(conflicted_tracks)
        for index in rejected:
            cluster = clusters[index]
            matches = [(self._distance(track["position"], cluster["position"]), track_id)
                       for track_id, track in self.tracks.items()
                       if track["color"] == cluster["color"] and
                       self._association_compatible(track, cluster) and
                       self._distance(track["position"], cluster["position"]) <= self.association_radius_m]
            if matches:
                rejected_track_ids.add(min(matches)[1])
        # A rejected fused quality or a known multi-camera position conflict is
        # an explicit disappearance, not a stale pose retained through a grace
        # period. Ordinary absence still uses lost_timeout_s below.
        for track_id in rejected_track_ids:
            self._fusion_audit["conflict_dropped_tracks" if track_id in conflicted_tracks else "quality_dropped_tracks"] += 1
            self.tracks.pop(track_id, None)
            self.manual_evidence.pop(track_id, None)
        clusters = [cluster for index, cluster in enumerate(clusters)
                    if index not in conflicted and index not in rejected]

        # Resolve the closest candidate pairs across the whole batch first.
        # Iterating clusters by detector quality can otherwise let a farther
        # new layer steal the ID needed by a nearly unchanged old observation.
        pairs = sorted((self._distance(track["position"], cluster["position"]), track_id, index)
            for index, cluster in enumerate(clusters) for track_id, track in self.tracks.items()
            if track["color"] == cluster["color"] and self._association_compatible(track, cluster)
            and self._distance(track["position"], cluster["position"]) <= self.association_radius_m)
        assigned, assigned_tracks = {}, set()
        for _, track_id, index in pairs:
            if index not in assigned and track_id not in assigned_tracks:
                assigned[index] = track_id
                assigned_tracks.add(track_id)
        return clusters, assigned, newest_capture

    def _apply_clusters(self, now, clusters, assigned, newest_capture):
        for index, cluster in enumerate(clusters):
            if index in assigned and assigned[index] in self.tracks:
                track_id = assigned[index]
                track = self.tracks[track_id]
                self._measurement_estimate(track, cluster)
                track["quality"] = cluster["quality"]
                track["last_seen"] = max(cluster["times"])
                track["sensors"] = sorted(cluster["sensors"])
                track["camera_observations"] = deepcopy(cluster["camera_observations"])
            else:
                track_id = assigned.get(index)
                if track_id is None:
                    track_id = f"cube-{self._next_track:06d}"
                    self._next_track += 1
                self.tracks[track_id] = {"object_id": track_id, "color": cluster["color"],
                                         "position": list(cluster["position"]),
                                         "quality": cluster["quality"],
                                         "first_seen": max(cluster["times"]),
                                         "last_seen": max(cluster["times"]),
                                         "sensors": sorted(cluster["sensors"]),
                                         "camera_observations": deepcopy(cluster["camera_observations"]),
                                         "stable_since": None, "moving": False, "status": "available"}
                self._measurement_estimate(self.tracks[track_id], cluster)
            if cluster.get("fusion_backend") == "research":
                track = self.tracks[track_id]
                track.update(fusion_backend="research", fusion_health=cluster["health"],
                             position_covariance_m2=cluster["covariance"])
                if "triangulation" in cluster:
                    track["triangulation"] = deepcopy(cluster["triangulation"])
                else:
                    track.pop("triangulation", None)
                if "rotation_xyzw" in cluster:
                    track["rotation_xyzw"] = cluster["rotation_xyzw"]
                else:
                    track.pop("rotation_xyzw", None)
        self._expire_tracks(newest_capture if self.expected_camera_ids else now)
        self._derive_states(now)

    def _target_layer(self, track):
        target = self.targets.get(track["color"])
        if not isinstance(target, dict):
            return None
        try:
            center = [float(v) for v in target["center"]]
            xy_tolerance = float(target.get("xy_tolerance_m", self.cube_size * 0.65))
            surface_z = float(target["surface_z_m"])
        except (KeyError, TypeError, ValueError):
            return None
        x, y, z = track["position"]
        if math.hypot(x-center[0], y-center[1]) > xy_tolerance:
            return None
        layer = round((z - surface_z - self.cube_size / 2) / self.cube_size)
        expected_z = surface_z + self.cube_size / 2 + layer * self.cube_size
        if layer < 0 or abs(z - expected_z) > float(target.get("z_tolerance_m", self.cube_size * 0.25)):
            return None
        return layer

    def _target_lane(self, track):
        x, y, _ = track["position"]
        candidates = []
        for color, target in self.targets.items():
            try:
                center = [float(v) for v in target["center"]]
                tolerance = float(target.get("xy_tolerance_m", self.cube_size * 0.65))
            except (KeyError, TypeError, ValueError):
                continue
            distance = math.hypot(x-center[0], y-center[1])
            if distance <= tolerance:
                candidates.append((distance, color))
        return min(candidates)[1] if candidates else None

    def _placement_counterevidence(self, track, layer):
        """Distinguish a resolved outside measurement from boundary noise.

        This changes the observation model, not the target geometry: the
        estimated position must still satisfy the original cell bounds.
        Noise is estimated from earlier real captures and current cameras.
        The newest sample cannot inflate its own historical noise estimate.
        """
        target = self.targets[track["color"]]
        center = target["center"]
        xy_tolerance = float(target.get("xy_tolerance_m", self.cube_size * .65))
        z_tolerance = float(target.get("z_tolerance_m", self.cube_size * .25))
        expected_z = float(target["surface_z_m"]) + self.cube_size * (.5 + layer)
        measured = track["measurement_position"]
        boundary = ("xy" if math.hypot(measured[0] - center[0], measured[1] - center[1]) - xy_tolerance
                    >= abs(measured[2] - expected_z) - z_tolerance else "z")

        def violation(position):
            # Estimate noise along the boundary actually challenged now. A
            # nearby, constant XY edge must not hide previous Z variation.
            if boundary == "xy":
                return math.hypot(position[0] - center[0], position[1] - center[1]) - xy_tolerance
            return abs(position[2] - expected_z) - z_tolerance

        raw_violation = violation(track["measurement_position"])
        prior = [violation(row["position"]) for row in track.get("_measurement_history", [])
                 if row["observed_at_s"] < track["last_seen"]]
        views = [violation(row["position"]) for row in track.get("camera_observations", {}).values()
                 if abs(row["observed_at_s"] - track["last_seen"]) < 1e-6]

        def variance(values):
            if len(values) < 2:
                return None
            mean = sum(values) / len(values)
            return sum((value - mean) ** 2 for value in values) / (len(values) - 1)

        temporal_variance, view_variance = variance(prior), variance(views)
        scales = ([math.sqrt(temporal_variance)] if temporal_variance is not None else [])
        if view_variance is not None:
            scales.append(math.sqrt(view_variance / len(views)))
        margin = 2 * max(scales) if scales else None
        estimator = track.get("position_estimator", {})
        resolved = (estimator.get("raw_jump_reset", False) or estimator.get("coherent_motion", False)
                    or (margin is not None and raw_violation > margin + 1e-9))
        return {"contradiction": bool(resolved), "raw_outside_distance_m": max(0., raw_violation),
                "boundary": boundary,
                "measurement_noise_margin_m": margin, "prior_capture_count": len(prior),
                "current_camera_count": len(views),
                "reason": "resolved_new_outside_evidence" if resolved else "boundary_measurement_within_estimated_noise",
                "formal_coverage_guarantee": False}

    def _multiplicity_certificate_invalid_reason(self, upper, certificate):
        """A past simultaneous observation identifies two *continuous* tracks.

        This is distinctness evidence, not fresh placement evidence. Both
        tracks must still pass their original capture-age, quality, geometry
        and motion gates. The original 10 mm stationary bound is measured
        against fixed certificate anchors, never against a rolling reference.
        """
        lower = self.tracks.get(certificate["lower_object_id"])
        if lower is None:
            return "support_track_disappeared"
        reference = self._last_consumed_capture
        if reference is None:
            reference = max(upper["last_seen"], lower["last_seen"])
        for role, track in (("upper", upper), ("lower", lower)):
            if track["object_id"] != certificate[role + "_object_id"]:
                return role + "_identity_changed"
            if reference - track["last_seen"] > self.lost_timeout_s + 1e-9:
                return role + "_observation_expired"
            if track["quality"] < self.quality_threshold:
                return role + "_quality_rejected"
            if (track.get("moving") or track.get("latest_measurement_placement_conflict")
                    or track.get("position_estimator", {}).get("raw_jump_reset")
                    or track.get("position_estimator", {}).get("coherent_motion")):
                return role + "_motion_or_placement_counterevidence"
            if self._target_layer(track) != certificate[role + "_layer"]:
                return role + "_placement_layer_changed"
            if self._distance(track["position"], certificate[role + "_anchor_m"]) > .01:
                return role + "_stationary_anchor_exceeded"
            if sum(self.manual_evidence.get(track["object_id"], {}).values()) >= self.manual_fail_threshold:
                return role + "_manual_failure"
        return None

    def _support_evidence(self, upper, lower):
        """Check relative XY with same-capture, same-camera observations only.

        Shared camera translation cancels in each relative displacement. The
        observed cross-camera spread is an empirical envelope, not a claimed
        probability bound or a bound on unknown calibration error.
        """
        pairs = []
        upper_views = upper.get("camera_observations", {})
        lower_views = lower.get("camera_observations", {})
        for sensor in sorted(upper_views.keys() & lower_views.keys()):
            a, b = upper_views[sensor], lower_views[sensor]
            if abs(a["observed_at_s"] - b["observed_at_s"]) > 1e-6:
                continue
            pairs.append((sensor, [a["position"][axis] - b["position"][axis] for axis in (0, 1)]))
        reference = self._last_consumed_capture
        if reference is None:
            reference = max(upper["last_seen"], lower["last_seen"])
        stored = upper.get("_support_history")
        if not stored or stored["support_object_id"] != lower["object_id"]:
            stored = {"support_object_id": lower["object_id"], "samples": [], "negative_evidence": {}}
            upper["_support_history"] = stored
        history = stored["samples"]
        if upper.get("moving") or lower.get("moving"):
            history.clear()
        known = {(row["camera_id"], row["observed_at_s"]) for row in history}
        for sensor, delta in pairs:
            captured = upper_views[sensor]["observed_at_s"]
            if (sensor, captured) not in known:
                history.append({"camera_id": sensor, "observed_at_s": captured, "delta_xy_m": delta})
        history[:] = [row for row in history if reference - row["observed_at_s"] <= self.support_history_window_s + 1e-9]
        captures = sorted({row["observed_at_s"] for row in history})
        result = {"status": "unknown", "support_object_id": lower["object_id"],
                  "camera_ids": [sensor for sensor, _ in pairs],
                  "pair_count": len(pairs), "tolerance_m": self.support_xy_tolerance_m,
                  "history_pair_count": len(history), "distinct_capture_count": len(captures),
                  "latest_pair_at_s": captures[-1] if captures else None,
                  "history_window_s": self.support_history_window_s,
                  "reason": "insufficient_same_capture_camera_pairs"}
        current_pairs = [(sensor, delta) for sensor, delta in pairs
                         if abs(upper_views[sensor]["observed_at_s"] - reference) <= 1e-6]
        negative = stored["negative_evidence"]
        if self.support_xy_tolerance_m is not None:
            for sensor, delta in current_pairs:
                if math.hypot(*delta) <= self.support_xy_tolerance_m:
                    negative.pop(sensor, None)
            for sensor in list(negative):
                if reference - negative[sensor]["observed_at_s"] > self.lost_timeout_s:
                    del negative[sensor]
            if len(current_pairs) >= 2:
                current_mean = [sum(delta[axis] for _, delta in current_pairs) / len(current_pairs) for axis in (0, 1)]
                current_spread = max(math.hypot(delta[0] - current_mean[0], delta[1] - current_mean[1])
                                     for _, delta in current_pairs)
                if math.hypot(*current_mean) - current_spread > self.support_xy_tolerance_m:
                    for sensor, delta in current_pairs:
                        negative[sensor] = {"observed_at_s": reference, "offset_m": math.hypot(*delta),
                                            "reason": "current_pair_envelope_outside_tolerance"}
            if negative:
                result.update(status="invalid", reason="unresolved_recent_pair_counterevidence",
                              negative_evidence=deepcopy(negative))
                return result
        if upper.get("moving") or lower.get("moving"):
            result["reason"] = "relative_estimator_requires_stationary_tracks"
            return result
        if self.support_xy_tolerance_m is None and self.expected_camera_ids:
            certificate = upper.get("multiplicity_certificate")
            if certificate is not None and certificate["lower_object_id"] == lower["object_id"]:
                certificate["validated_through_capture_s"] = reference
                certificate["upper_observed_at_s"] = upper["last_seen"]
                certificate["lower_observed_at_s"] = lower["last_seen"]
                result.update(status="verified", reason="continuous_track_multiplicity_certificate",
                              certificate=deepcopy(certificate))
                return result
        # Even when the optional 12 mm support test is disabled, distinct layer
        # heights alone do not prove two objects. Require actual same-view,
        # same-frame co-observation, with a finite evidence lifetime.
        required_captures = 1 if self.support_xy_tolerance_m is None else 3
        evidence_age_gate = self.lost_timeout_s if self.support_xy_tolerance_m is None else self.success_hold_s
        if (len(captures) < required_captures or reference - captures[-1] > evidence_age_gate + 1e-9
                or reference - min(upper["last_seen"], lower["last_seen"]) > evidence_age_gate + 1e-9):
            return result
        if self.support_xy_tolerance_m is None:
            result.update(status="verified", reason="recent_same_frame_multiplicity_evidence")
            if self.expected_camera_ids:
                certificate = {"upper_object_id": upper["object_id"],
                    "lower_object_id": lower["object_id"],
                    "upper_layer": self._target_layer(upper), "lower_layer": self._target_layer(lower),
                    "upper_anchor_m": list(upper["position"]), "lower_anchor_m": list(lower["position"]),
                    "stationary_bound_m": .01, "formed_at_capture_s": reference,
                    "joint_observation_capture_s": captures[-1],
                    "joint_observation_camera_ids": sorted({row["camera_id"] for row in history
                        if row["observed_at_s"] == captures[-1]}),
                    "validated_through_capture_s": reference,
                    "upper_observed_at_s": upper["last_seen"], "lower_observed_at_s": lower["last_seen"]}
                upper["multiplicity_certificate"] = certificate
                self._fusion_audit["multiplicity_certificates_formed"] += 1
                result["certificate"] = deepcopy(certificate)
            return result
        camera_ids = sorted({row["camera_id"] for row in history})
        cameras = []
        within_sum, within_dof = 0., 0
        for sensor in camera_ids:
            values = [row["delta_xy_m"] for row in history if row["camera_id"] == sensor]
            center = [sum(value[axis] for value in values) / len(values) for axis in (0, 1)]
            squared = sum(sum((value[axis] - center[axis]) ** 2 for axis in (0, 1)) for value in values)
            within_sum += squared
            within_dof += len(values) - 1
            cameras.append({"camera_id": sensor, "count": len(values), "mean_xy_m": center,
                            "variance_trace_m2": squared / (len(values) - 1) if len(values) > 1 else None})
        if within_dof == 0:
            result["reason"] = "insufficient_repeated_camera_samples_for_mean_uncertainty"
            return result
        total = len(history)
        mean = [sum(item["count"] * item["mean_xy_m"][axis] for item in cameras) / total for axis in (0, 1)]
        offset = math.hypot(*mean)
        pooled_variance = within_sum / within_dof
        random_variance = sum((item["count"] / total) ** 2
            * (item["variance_trace_m2"] if item["variance_trace_m2"] is not None else pooled_variance)
            / item["count"] for item in cameras)
        # Cameras in the same capture do not buy extra independent time samples.
        random_variance *= total / len(captures)
        mean_sem = math.sqrt(max(0., random_variance))
        between_views = math.sqrt(sum(item["count"] / total * sum(
            (item["mean_xy_m"][axis] - mean[axis]) ** 2 for axis in (0, 1)) for item in cameras))
        # The random component is uncertainty of the stationary relative MEAN,
        # not the raw measurement spread. The fixed between-camera disagreement
        # is deliberately not divided by sqrt(N). This is an empirical model
        # margin, not a worst-case bound on unobserved common systematic bias.
        spread = 2 * mean_sem + between_views
        lower_bound, upper_bound = max(0., offset - spread), offset + spread
        result.update({"relative_xy_m": mean, "offset_m": offset,
                       "observed_spread_m": spread, "observed_envelope_m": [lower_bound, upper_bound],
                       "estimator": "stationary_relative_mean_temporal_SEM_plus_between_camera_RMS",
                       "mean_standard_error_m": mean_sem,
                       "mean_noise_margin_multiplier": 2.0,
                       "between_camera_mean_rms_m": between_views,
                       "camera_estimates": cameras,
                       "independent_capture_count": len(captures),
                       "mean_uncertainty_assumptions": "stationary relative pose; independent random capture noise; unknown common differential bias is not bounded",
                       "formal_coverage_guarantee": False})
        if any(math.hypot(*delta) > self.support_xy_tolerance_m + spread for _, delta in current_pairs):
            result["reason"] = "new_pair_contradicts_estimated_support"
            return result
        if upper_bound <= self.support_xy_tolerance_m:
            result.update(status="verified", reason="observed_envelope_within_tolerance")
        elif lower_bound > self.support_xy_tolerance_m:
            result.update(status="invalid", reason="observed_envelope_outside_tolerance")
        else:
            result["reason"] = "observed_envelope_crosses_tolerance"
        return result

    def _derive_states(self, now):
        by_color_layer = {color: {} for color in self.COLORS}
        for track in self.tracks.values():
            previous_layer = track.get("placement_layer")
            track["status"] = "available"
            track["placement_layer"] = None
            track["region"] = "other"
            track["moving"] = bool(track.get("moving", False))
            if self.support_xy_tolerance_m is not None or self.expected_camera_ids:
                track["support_check"] = None
            lane = self._target_lane(track)
            if lane is not None:
                track["region"] = "target"
                if lane != track["color"]:
                    track["status"] = "fail"
                    track["placement_layer"] = None
                    track["stable_since"] = None
                    continue
            layer = self._target_layer(track)
            track["latest_measurement_placement_conflict"] = False
            track["placement_counterevidence"] = None
            if layer is not None and "measurement_position" in track:
                measured_layer = self._target_layer({**track, "position": track["measurement_position"]})
                if measured_layer != layer:
                    counterevidence = self._placement_counterevidence(track, layer)
                    track["placement_counterevidence"] = counterevidence
                    if counterevidence["contradiction"]:
                        track["latest_measurement_placement_conflict"] = True
                        track["status"] = "fail"
                        track["region"] = "target"
                        track["stable_since"] = None
                        continue
            if layer is not None:
                track["region"] = "target"
                track["placement_layer"] = layer
                if previous_layer != layer:
                    track["stable_since"] = None
                by_color_layer[track["color"]].setdefault(layer, []).append(track)
            else:
                track["stable_since"] = None
        # Invalidate even when a current contradiction prevents a track from
        # entering the stack walk below. Old pair history must not recreate a
        # certificate after a move, merge, disappearance or manual rejection.
        for track in self.tracks.values():
            certificate = track.get("multiplicity_certificate")
            if certificate is None:
                continue
            reason = self._multiplicity_certificate_invalid_reason(track, certificate)
            if reason is not None:
                track.pop("multiplicity_certificate", None)
                track.pop("_support_history", None)
                track["multiplicity_certificate_revocation"] = {
                    "reason": reason, "observed_at_s": self._last_consumed_capture,
                    "lower_object_id": certificate["lower_object_id"]}
                self._fusion_audit["multiplicity_certificates_revoked"] += 1
        valid_placement_ids = set()
        for color, layers in by_color_layer.items():
            lower_verified = True
            supporting_track = None
            for layer in range(len(layers)):
                candidates = layers.get(layer, [])
                if not candidates:
                    break
                # Competing objects at one stack level are ambiguous, not success.
                if len(candidates) != 1:
                    for track in candidates:
                        track["status"] = "fail"
                        track["stable_since"] = None
                    break
                track = candidates[0]
                track_id = track["object_id"]
                valid_placement_ids.add(track_id)
                if (self.support_xy_tolerance_m is not None or self.expected_camera_ids) and supporting_track is not None:
                    support = self._support_evidence(track, supporting_track)
                    track["support_check"] = support
                    if support["status"] != "verified":
                        track["stable_since"] = None
                        if support["status"] == "invalid":
                            track["status"] = "fail"
                        lower_verified = False
                        supporting_track = track
                        continue
                if track["stable_since"] is None:
                    track["stable_since"] = track["last_seen"]
                    track["stable_position"] = list(track["position"])
                if (track.get("moving") or self._distance(
                        track.get("stable_position", track["position"]), track["position"]) > 0.01):
                    track["stable_since"] = track["last_seen"]
                    track["stable_position"] = list(track["position"])
                evidence = min(1.0, sum(self.manual_evidence.get(track_id, {}).values()))
                verified = (track["last_seen"] - track["stable_since"] >= self.success_hold_s
                            and evidence < self.manual_fail_threshold and lower_verified)
                if verified:
                    track["status"] = "succeed"
                lower_verified = verified
                supporting_track = track
        for track_id, track in self.tracks.items():
            evidence = min(1.0, sum(self.manual_evidence.get(track_id, {}).values()))
            if evidence >= self.manual_fail_threshold:
                track["status"] = "fail"
                track["stable_since"] = None
            elif track["status"] == "available" and any(
                    op["color"] == track["color"] and op["status"] == "processing" and
                    (track.get("moving") or op.get("recovery_object_id") == track_id)
                    for op in self.operations.values()):
                track["status"] = "processing"
            elif (track["status"] == "available" and track["region"] == "target"
                  and track_id not in valid_placement_ids):
                # A wrong height, a gap, or an invalid support relationship is a
                # misplaced cube; human recovery is required.
                track["status"] = "fail"
                track["stable_since"] = None
        # Manual fail and malformed placement override visual success, so the
        # workflow vector must be recomputed from final current object states.
        counts = {color: 0 for color in self.COLORS}
        for color, layers in by_color_layer.items():
            for layer in range(len(layers)):
                candidates = layers.get(layer, [])
                if len(candidates) != 1 or candidates[0]["status"] != "succeed":
                    break
                counts[color] += 1
        self._current_counts = counts

    def start_operation(self, actor, color):
        if color not in self.COLORS:
            raise ColorSortError("color must be red, green, or blue")
        now = self.clock()
        operation_id = str(uuid4())
        baseline = getattr(self, "_current_counts", {}).get(color, 0)
        # Allocate count levels, not transient positive deltas. If the current
        # stack disappears and reappears while an operation is in flight, that
        # restoration must not credit the same level to a second operation.
        outstanding = [op.get("required_count", 0) for op in self.operations.values()
                       if op["color"] == color and op["status"] in ("processing", "awaiting_review")]
        required = max([baseline, *outstanding]) + 1
        operation = {"operation_id": operation_id, "actor": actor, "color": color,
                     "source": "start", "target": color, "status": "processing",
                     "started_at_s": now, "deadline_s": now + self.operation_timeout_s,
                     "baseline_count": baseline, "required_count": required,
                     "note": f"{actor} moving a {color} cube from start to {color} stack"}
        self.operations[operation_id] = operation
        self.revision += 1
        return deepcopy(operation)

    def end_operation(self, actor, operation_id, reason=None):
        operation = self.operations.get(operation_id)
        if operation is None or operation["actor"] != actor:
            raise ColorSortError("operation not found for this participant")
        if operation["status"] != "processing":
            raise ColorSortError("operation is not processing")
        operation["status"] = "awaiting_review"
        operation["ended_at_s"] = self.clock()
        operation["reason"] = str(reason or "manually ended; verification required")[:256]
        self.revision += 1
        return deepcopy(operation)

    def review_operation(self, actor, operation_id, decision, reason=None):
        operation = self.operations.get(operation_id)
        if operation is None or operation["status"] != "awaiting_review":
            raise ColorSortError("operation is not awaiting review")
        if decision == "resume":
            operation["status"] = "processing"
            operation["deadline_s"] = self.clock() + self.operation_timeout_s
            operation.pop("ended_at_s", None)
        elif decision == "cancel":
            operation["status"] = "cancelled"
            operation["ended_at_s"] = self.clock()
            # A cancelled, uncredited operation gives its reserved count level
            # back to later operations, but never below their own start count.
            released_level = operation.get("required_count", 1)
            later = sorted((op for op in self.operations.values()
                            if op["color"] == operation["color"] and
                            op["status"] in ("processing", "awaiting_review") and
                            op.get("required_count", 0) > released_level),
                           key=lambda op: op["required_count"])
            # Never recycle a count already credited to another operation
            # during this operation's lifetime, including a later operation
            # that completed while this one was awaiting review.
            credited = [op.get("required_count", 0) for op in self.operations.values()
                        if op["color"] == operation["color"] and op["status"] == "succeeded"
                        and op.get("ended_at_s", -math.inf) >= operation["started_at_s"]]
            previous_level = max([released_level - 1, *credited])
            for later_op in later:
                later_op["required_count"] = max(later_op.get("baseline_count", 0) + 1,
                                                  previous_level + 1,
                                                  later_op["required_count"] - 1)
                previous_level = later_op["required_count"]
        else:
            raise ColorSortError("decision must be resume or cancel")
        operation["reviewed_by"] = actor
        operation["reason"] = str(reason or "")[:256]
        self.revision += 1
        return deepcopy(operation)

    def recover_object(self, actor, object_id, reason=None, *, require_release_verification=False):
        track = self.tracks.get(object_id)
        if track is None or track["status"] != "fail":
            raise ColorSortError("object is not a currently visible failed track")
        self.manual_evidence.pop(object_id, None)
        track["status"] = "processing"
        operation = self.start_operation(actor, track["color"])
        operation["recovery_object_id"] = object_id
        operation["reason"] = str(reason or "human recovery")[:256]
        if require_release_verification:
            operation["requires_release_verification"] = True
        self.operations[operation["operation_id"]] = operation
        self.revision += 1
        return deepcopy(operation)

    def confirm_verified_recovery(self, actor, operation_id):
        """Commit a managed recovery after its coordinator verifies withdrawal and the new scene."""
        op = self.operations.get(operation_id)
        if (not op or op["actor"] != actor or not op.get("requires_release_verification")
                or op["status"] != "processing"
                or self.clock() >= op["deadline_s"]
                or self._current_counts.get(op["color"], 0) < op["required_count"]):
            raise ColorSortError("robot recovery is not eligible for verified completion")
        op.update(status="succeeded", ended_at_s=self.clock())
        self.revision += 1
        return deepcopy(op)

    def _record_manual_evidence(self, subject, actor, confidence):
        """One vote per reporter and subject, shared by track and task reviews."""
        confidence = self._finite(confidence, "confidence")
        if not 0 <= confidence <= 1:
            raise ColorSortError("confidence must be in [0, 1]")
        reports = self.manual_evidence.setdefault(subject, {})
        reports[actor] = max(reports.get(actor, 0.0), confidence)
        return min(1.0, sum(reports.values()))

    def manual_feedback(self, actor, object_id, verdict, confidence, reason=None):
        track = self.tracks.get(object_id)
        if track is None:
            raise ColorSortError("object track is not currently visible")
        if verdict != "fail":
            raise ColorSortError("manual verdict must be fail")
        evidence = self._record_manual_evidence(object_id, actor, confidence)
        self._derive_states(self.clock())
        self.revision += 1
        return {"object_id": object_id, "status": track["status"], "evidence": evidence,
                "threshold": self.manual_fail_threshold, "reporter": actor,
                "reason": str(reason or "")[:256]}

    def _advance_operations(self, now):
        for color in self.COLORS:
            current = self._current_counts.get(color, 0)
            pending = [op for op in self.operations.values()
                       if op["color"] == color and op["status"] == "processing"]
            pending.sort(key=lambda op: op["started_at_s"])
            for operation in pending:
                if current >= operation["required_count"] and not operation.get("requires_release_verification"):
                    operation["status"] = "succeeded"
                    operation["ended_at_s"] = now
                elif now >= operation["deadline_s"]:
                    operation["status"] = "awaiting_review"
                    operation["ended_at_s"] = now
                    operation["reason"] = "operation timeout; review required"
            self._last_verified_counts[color] = current

    def poll(self):
        now = self.clock()
        before_tracks = deepcopy(self.tracks)
        before_operations = deepcopy(self.operations)
        before_counts = deepcopy(getattr(self, "_current_counts", {}))
        self._fuse(now)
        self._advance_operations(now)
        if (before_tracks != self.tracks or before_operations != self.operations or
                before_counts != self._current_counts):
            self.revision += 1
        return self.snapshot()

    def snapshot(self):
        counts = getattr(self, "_current_counts", {color: 0 for color in self.COLORS})
        tracks = deepcopy(sorted(self.tracks.values(), key=lambda item: item["object_id"]))
        now = self.clock()
        for track in tracks:
            track.pop("_measurement_history", None)
            track.pop("_support_history", None)
            track["observation_age_s"] = max(0., now - track["last_seen"])
            if self.expected_camera_ids and self._last_consumed_capture is not None:
                track["missing_capture_duration_s"] = max(0., self._last_consumed_capture - track["last_seen"])
        return {"type": "color_sort_snapshot", "color_sort_session_id": self.session_id,
                "revision": self.revision, "frame_id": self.frame_id,
                "observed_at_s": self._last_consumed_capture,
                "scene_age_s": (None if self._last_consumed_capture is None else max(0., now - self._last_consumed_capture)),
                "scene_fresh": (None if not self.expected_camera_ids else
                                self._last_consumed_capture is not None and not self._scene_expired),
                "fusion_audit": {**deepcopy(self._fusion_audit),
                                 "pending_cohort_count": len(self._pending_cohorts),
                                 "lost_timeout_timebase": "capture" if self.expected_camera_ids else "wall",
                                 "lost_timeout_s": self.lost_timeout_s,
                                 "cohort_wait_s": self.cohort_wait_s if self.expected_camera_ids else None,
                                 "scene_max_age_s": self.scene_max_age_s if self.expected_camera_ids else None,
                                 "position_filter_captures": self.position_filter_captures,
                                 "support_xy_tolerance_m": self.support_xy_tolerance_m,
                                 "support_history_window_s": self.support_history_window_s,
                                 "multiplicity_mode": ("continuous_stationary_tracks_after_joint_observation"
                                     if self.expected_camera_ids and self.support_xy_tolerance_m is None
                                     else "recent_joint_observation"),
                                 "expected_camera_ids": sorted(self.expected_camera_ids)},
                "goal": deepcopy(self.COLORS), "progress": deepcopy(counts),
                "complete": all(counts[c] == self.COLORS[c] for c in self.COLORS),
                "tracks": tracks,
                "operations": deepcopy(sorted(self.operations.values(), key=lambda item: item["started_at_s"]))}
