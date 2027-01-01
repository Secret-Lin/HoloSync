"""Station registration and coherent, stationary camera evidence for RGB stack transfers."""
from collections import Counter, deque
from copy import deepcopy
import math
from pathlib import Path
import time

import numpy as np

from .rgb_stack9 import COLORS, cube_count, goal_scope, site_count
from .stack9_column import ColumnRules
from .rizon_registration import load_registration
from .spatial import RigidTransform
from .stack9_local import ConfirmedSupport, evaluate_local, measured_height_window
from .station_init import DEFAULT_STATION, read_json, read_measurement, resolve_file
from .workcell_registration import measurement_digest


def load_base_context(layout, path=DEFAULT_STATION):
    station = read_json(path)
    robot = station["robot"]
    serial = robot["configured_tcp"]["robot_serial"]
    if layout["world_reference_id"] != station["ots_reference_id"]:
        raise ValueError("Layout and station name different OTS world revisions")
    if robot.get("robot_serial") != serial or robot.get("source_frame") != "rizon_base":
        raise ValueError("No accepted static Rizon base registration bound to this station and tool")
    registration_path = resolve_file(Path(path).parent, robot["registration"])
    fit = load_registration(registration_path, robot_serial=serial, source_frame="rizon_base",
                            ots_reference_id=station["ots_reference_id"])
    worksheet = station.get("measurements", {}).get("robot")
    if worksheet:
        data = read_measurement(resolve_file(Path(path).parent, worksheet))
        if data is not None and measurement_digest(data) != fit["source_sha256"]:
            raise ValueError("Current station robot measurements differ from the accepted registration")
    return RigidTransform(**fit["robot_from_ots"]), dict(path=str(registration_path),
            serial=serial, calibration_id=fit["calibration_id"], world=station["ots_reference_id"])


class StationaryScene:
    """Coherent exposures for both a full inventory and a single transfer."""
    def __init__(self, layout, *, max_age_s, window=7):
        self.layout = layout
        self.per_color = site_count(layout)
        self.total_cubes = cube_count(layout)
        self.max_age_s = max_age_s
        self.rows = deque(maxlen=window)
        self.exposures = deque(maxlen=window)
        self.recent = deque(maxlen=window)
        self._supports = {}
        self.review_epoch = 0
        # A planned camera pause for one transfer clears recent first.
        # An unexpected gap or bad reference also retires human task receipts.
        self.continuity_epoch = 0
        self.rgb_origins_mm = {}
        self.rgb_skew_s = 0.
        self._pending_placement = set()
        self._invalidated_at = {}
        self.last_timestamp = None
        self.latest = None
        self.total = 0
        self.correct_count = 0
        self.tolerance_mm = 1000 * min(layout["observation_tolerance_m"].values())
        self.window_reset = "waiting for first cohort"
        self.reset_counts = Counter()
        self.last_reset = None
        self.external_veto = None
        self.best_stable_cohorts = 0
        # Optional read-only observer. Keep all sensor work outside the camera thread.
        from .stack9_operator import current_operator
        observer = current_operator.get()
        if observer is not None:
            observer.watch(self)

    def clear_operator_support(self):
        """A new handoff or a committed departure consumes a named response."""
        for site,record in list(self._supports.items()):
            if record.operator_review:
                del self._supports[site]

    def accept_operator_support(self, receipt):
        """Attach the corroborated support to this stopped observation session only.

        A preview runs on a copy of the scene. Bind its decision back to the
        live scene only with overlap, accounting for all intervening samples.
        """
        from .stack9_human_review import support_receipt
        item, = receipt["items"]
        site = item["site"]
        checked = support_receipt(dict(scope="support",items=[receipt["prompt"]]),
                                  item,receipt["done_at_s"],self.tolerance_mm)
        if (checked is None or receipt["scope"]!="support" or receipt["motion_authorized"] is not False
                or site in self._pending_placement or receipt["epoch"]!=self.review_epoch
                or item["first_exposure_s"] <= self._invalidated_at.get(site,-math.inf)
                or not any(r["observed_at_s"]==item["observed_at_s"] for r in self.recent)):
            return False
        witness = ConfirmedSupport(site,item["first_exposure_s"],item["observed_at_s"],
            tuple(item["historical_xyz_mm"]),tuple(item["green_xyz_mm"]),item["observed_at_s"],
            operator_review=receipt)
        rules = ColumnRules(self.layout)
        if not (rules.inside_registered(site,witness.red_mm,0)
                and rules.inside_registered(site,witness.green_mm,1)):
            return False
        for r in self.recent:
            if r["observed_at_s"]>item["observed_at_s"]:
                witness.observe(r,self.layout,self.recent.maxlen,self.max_age_s)
        if witness.invalid or witness.conflict_count:
            return False
        self.clear_operator_support()
        self._supports[site] = witness
        return True

    def invalidate_site(self, site, reason, *, transfer=False):
        """Discard this site's evidence on intervention. Other stacks remain independent."""
        if site not in {s["id"] for s in self.layout["sites"]}:
            raise ValueError("Unknown stack site")
        if site in self._supports:
            self._supports[site].invalid = reason or "intervention"
        if self.last_timestamp is not None:
            self._invalidated_at[site] = self.last_timestamp
        if transfer:
            self._pending_placement.add(site)

    def _observe_supports(self, row):
        # Sampling is independent of dispatch: cycling through candidate moves
        # cannot erase a different site's evidence or refresh its timestamp.
        for site in self.layout.get("sites", ()):
            name = site["id"]
            if name in self._pending_placement:
                continue
            support = self._supports.get(name)
            if support and not support.invalid:
                support.observe(row, self.layout, self.recent.maxlen, self.max_age_s)
                if support.invalid:
                    self.invalidate_site(name, support.invalid)
                continue
            # Archived site labels may predate support-relative placement.
            # Always derive the two-layer witness from measured positions.
            if (len(self.recent) != self.recent.maxlen or
                    self.recent[0]["observed_at_s"] <= self._invalidated_at.get(name, -math.inf) or
                    self.last_timestamp - self.recent[0]["observed_at_s"] > self.max_age_s):
                continue
            measured = ConfirmedSupport.measure(self.layout, site, self.recent, self.tolerance_mm)
            if measured:
                self._supports[name] = measured

    def finish_stopped_placement(self, site):
        """A human-reviewed tower must never be used as a measured support pair."""
        self._pending_placement.discard(site)
        self._supports.pop(site, None)

    def _reset(self, kind, reason, observed_at_s, **details):
        # Count each trigger, including rejected cohorts when the window was already empty.
        self.reset_counts[kind] += 1
        self.last_reset = dict(kind=kind, observed_at_s=observed_at_s,
                               previous_stable_cohorts=len(self.rows), **details)
        self.window_reset = reason
        self.rows.clear()
        self.exposures.clear()

    def stopped_recheck(self,cutoff):
        """Only after a new operator DONE at a verified stop, never on a camera timeout."""
        if self.external_veto and self.external_veto["observed_at_s"]<cutoff:
            self.external_veto=None

    def add(self, row):
        # An unexplained external contact cannot become a pick, nor disappear
        # by rolling out of seven frames. Retire any outstanding READY evidence.
        if row.get("obstacle_conflicts") or row.get("status")=="external_obstacle":
            hit=row["obstacle_conflicts"][0]
            first = (self.external_veto or {}).get("first_hit",hit)
            self.external_veto=dict(observed_at_s=row["observed_at_s"],hit=hit,first_hit=first,
                reason=f"External obstacle | OTS mm {np.round(hit['xyz_mm'],1).tolist()} | Check from outside")
        if self.external_veto:
            if self.latest is not None or self.window_reset!=self.external_veto["reason"]:
                self._supports.clear()
                self.review_epoch+=1
                self.continuity_epoch+=1
                self._reset("external_obstacle",self.external_veto["reason"],row.get("observed_at_s"))
                self.recent.clear()
                self.latest=None
            return
        if row.get("status") in ("no_fresh_scene", "frame_mismatch"):
            self._supports.clear()
            self.review_epoch += 1
            self.continuity_epoch += 1
            self._reset(row["status"], row["status"], row.get("observed_at_s"))
            self.recent.clear()
            # A delayed duplicate of a rejected exposure cannot be new evidence.
            invalid_time = row.get("observed_at_s")
            if invalid_time is not None and math.isfinite(invalid_time):
                if self.last_timestamp is None or invalid_time > self.last_timestamp:
                    self.last_timestamp = invalid_time
            self.latest = None
            return
        t = row["observed_at_s"]
        if self.last_timestamp is not None and t <= self.last_timestamp:
            return
        if self.last_timestamp is not None and t - self.last_timestamp > self.max_age_s:
            if self.recent:
                self.continuity_epoch += 1
            self._supports.clear()
            self.review_epoch += 1
            self._reset("exposure_gap", "gap between exposures", t,
                        gap_ms=(t-self.last_timestamp)*1000., limit_ms=self.max_age_s*1000.)
            self.recent.clear()
        self.last_timestamp = t
        self.latest = row
        self.recent.append(row)
        self._observe_supports(row)
        self.total += 1
        tracks = {x["object_id"]: x for x in row["tracks"]}
        if (len(tracks) != self.total_cubes or len(row["tracks"]) != self.total_cubes
                or any(row["counts"][c] != self.per_color for c in COLORS)):
            self._reset("counts", "incomplete or duplicate cube observations", t,
                        counts=dict(row["counts"]), unique_handles=len(tracks),
                        handles_by_color={c: [v["object_id"] for v in row["tracks"] if v["color"] == c]
                                          for c in COLORS})
            return
        self.correct_count += 1
        if self.rows:
            reference = self.rows[0]
            if tracks.keys() != reference.keys():
                self._reset("handles", "track handles changed between exposures", t,
                            disappeared=[reference[k] for k in reference if k not in tracks],
                            appeared=[tracks[k] for k in tracks if k not in reference])
            else:
                for k, track in tracks.items():
                    prior = reference[k]
                    if prior["color"] != track["color"]:
                        self._reset("color", "track color changed between exposures", t, object_id=k,
                                    before_color=prior["color"], color=track["color"])
                        break
                    displacement = math.dist(track["xyz_mm"], prior["xyz_mm"])
                    if displacement > self.tolerance_mm:
                        self._reset("position", "track position changed between exposures", t, object_id=k,
                                    color=track["color"], displacement_mm=displacement, limit_mm=self.tolerance_mm,
                                    before_xyz_mm=prior["xyz_mm"], xyz_mm=track["xyz_mm"])
                        break
        self.rows.append(tracks)
        self.exposures.append(t)
        self.best_stable_cohorts = max(self.best_stable_cohorts, len(self.rows))

    def stable(self, *, now=None, newer_than=None):
        now = time.monotonic() if now is None else now
        if (len(self.rows) != self.rows.maxlen or self.latest is None
                or not 0 <= now-self.last_timestamp <= self.max_age_s
                or (newer_than is not None and self.exposures[0] <= newer_than)):
            return None
        # Use a real single cohort so tracks, slots and completeness describe the same exposure.
        return self.latest

    def stationary_inventory(self, *, now=None, newer_than=None):
        """Account for all physical locations in a short, motion-free camera window.

        Each color must show all its locations together at least once. The
        three color witnesses can come from different exposures.
        """
        now = time.monotonic() if now is None else now
        rows = list(self.recent)
        if (len(rows) != self.recent.maxlen or not 0 <= now - rows[0]["observed_at_s"] <= self.max_age_s
                or rows[-1]["observed_at_s"] > now
                or (newer_than is not None and rows[0]["observed_at_s"] <= newer_than)):
            return None
        anchors, tracks = {}, []
        for color in COLORS:
            witness = next((r for r in reversed(rows) if r["counts"][color] == self.per_color), None)
            if witness is None:
                return None
            anchors[color] = witness["observed_at_s"]
            same_color = [t for t in witness["tracks"] if t["color"] == color]
            if (len(same_color) != self.per_color or
                    len({t["object_id"] for t in same_color}) != self.per_color):
                return None
            for index, t in enumerate(same_color):
                tracks.append(dict(t, object_id=f"inventory-{color}-{index+1}", measured_handle=t["object_id"],
                                   measured_at_s=witness["observed_at_s"]))
        if any(math.dist(a["xyz_mm"], b["xyz_mm"]) <= 2*self.tolerance_mm
               for i, a in enumerate(tracks) for b in tracks[:i]):
            return None
        anchor = dict(scope="stationary_inventory_window", status="in_progress", complete=False,
                      observed_at_s=rows[-1]["observed_at_s"], first_exposure_s=rows[0]["observed_at_s"],
                      color_witness_at_s=anchors, counts={c: self.per_color for c in COLORS}, tracks=tracks)
        hits = Counter()
        for row in rows:
            matched = match_observed_positions(anchor, row, self.tolerance_mm)
            if matched is None:
                return None
            hits.update(matched)
        if not all(hits[i] > len(rows) // 2 for i in range(self.total_cubes)):
            return None
        anchor["observations_per_position"] = [hits[i] for i in range(self.total_cubes)]
        return anchor

    def final_stacks(self, *, now=None, newer_than=None):
        """Verify each physical RGB stack in the same fresh window, independently of visibility elsewhere."""
        return self._goal_window(now=now, newer_than=newer_than)

    def stopped_goal_review(self, geometry, inventory, *, now, newer_than=None):
        """Describe exactly which internal layers need a *new* stopped review.

        This deliberately never returns a complete goal. Only the stopped
        console can compare the pre-prompt request with a post-DONE window.
        """
        result = self._goal_window(now=now, newer_than=newer_than, review=(geometry, inventory))
        return result if result and result.get("missing_layers") else None

    def _goal_window(self, *, now, newer_than, review=None):
        now = time.monotonic() if now is None else now
        rows = list(self.recent)
        if (len(rows) != self.recent.maxlen or not 0 <= now - rows[0]["observed_at_s"] <= self.max_age_s
                or rows[-1]["observed_at_s"] > now
                or (newer_than is not None and rows[0]["observed_at_s"] <= newer_than)):
            return None
        normal = np.asarray(self.layout["table_normal_xyz"])
        side = 1000 * self.layout["cube_side_m"]
        rules = ColumnRules(self.layout)
        witnesses, centers_mm, missing = {}, {}, []
        if any(len({t["object_id"] for t in r["tracks"]}) != len(r["tracks"]) for r in rows):
            return None
        goal_ids = [set() for _ in rows]
        assigned = [Counter() for _ in rows]
        for site in self.layout["sites"]:
            surface = np.asarray(site["surface_center_xyz"]) * 1000
            reference, stamps = {}, []
            for j, row in enumerate(rows):
                seen = {}
                for t in row["tracks"]:
                    point = np.asarray(t["xyz_mm"])
                    delta = point - surface
                    h = delta @ normal
                    if rules.lateral(delta) > rules.limit:
                        continue
                    level = round(h / side - .5)
                    handle = (t["color"], t["object_id"])
                    if (level not in range(3) or t["color"] != COLORS[level] or level in seen or handle in goal_ids[j]
                            or not rules.candidate(delta,level,site["id"])):
                        return None
                    if level in reference and np.linalg.norm(point - reference[level]) > self.tolerance_mm:
                        return None
                    reference.setdefault(level, point)
                    seen[level] = point
                    goal_ids[j].add(handle)
                    assigned[j][t["color"]] += 1
                for lower in (0, 1):
                    if lower in seen and lower + 1 in seen:
                        if not rules.aligned(seen[lower],seen[lower+1]):
                            return None
                if 0 in seen and 2 in seen and not rules.bounded(seen[0],seen[2]):
                    return None
                if len(seen) == 3:
                    stamps.append(row["observed_at_s"])
                    centers_mm[site["id"]] = {color: seen[k].tolist() for k, color in enumerate(COLORS)}
            if len(stamps) <= len(rows) // 2:
                if review is None:
                    return None
                from .stack9_human_review import assess_hidden_layer
                geometry, inventory = review
                item = assess_hidden_layer(self.layout, geometry, inventory, None, rows,
                    site=site["id"], now=now, after=newer_than, max_age_s=self.max_age_s)
                if not item:
                    return None
                missing.append(item)
            witnesses[site["id"]] = stamps
        known_handles = set.union(*goal_ids)
        for j, row in enumerate(rows):
            if missing and len(goal_ids[j]) != len(row["tracks"]):
                return None  # Human testimony cannot explain an extra object outside the stacks.
            if any(row["counts"][color] == self.per_color and assigned[j][color] < self.per_color
                   for color in COLORS):
                return None  # All cubes of this color measured, one is positively off its stack.
            if any((t["color"], t["object_id"]) in known_handles - goal_ids[j] for t in row["tracks"]):
                return None  # A measured goal handle moved out of its footprint.
        return dict(complete=not missing, scope="stopped_goal_review" if missing else goal_scope(self.layout),
                    **({"missing_layers":missing} if missing else {}), observed_at_s=rows[-1]["observed_at_s"],
                    first_exposure_s=rows[0]["observed_at_s"], exposures=len(rows),
                    rgb_stack_exposures_s=witnesses, last_witness_centers_mm=centers_mm, frame=self.layout["frame"])

    def inventory_inspection(self, now=None):
        now = time.monotonic() if now is None else now
        inventory = self.stationary_inventory(now=now)
        rows = list(self.recent)
        latest = self.latest or {}
        stamps = {c: [r["observed_at_s"] for r in rows if r["counts"][c] == self.per_color] for c in COLORS}
        evidence = dict(scope="stationary_inventory_window", checked_at_s=now, last_exposure_s=self.last_timestamp,
                        window_cohorts=len(rows), required_cohorts=self.recent.maxlen, color_witnesses_s=stamps,
                        required_observations_per_position=self.recent.maxlen//2 + 1, max_age_ms=self.max_age_s*1000,
                        counts=latest.get("counts", {}), tracks=latest.get("tracks", []))
        if rows:
            first, last = rows[0]["observed_at_s"], rows[-1]["observed_at_s"]
            evidence.update(oldest_age_ms=round(1000*(now-first), 1),
                            latest_age_ms=round(1000*(now-last), 1),
                            window_span_ms=round(1000*(last-first), 1),
                            window_hz=round((len(rows)-1)/(last-first), 2) if last > first else None)
        if inventory:
            reason = f"Each color's {self.per_color} distinct positions corroborated across fresh stationary exposures"
            evidence["observations_per_position"] = inventory["observations_per_position"]
        elif self.latest is None or len(rows) < self.recent.maxlen:
            reason = "Waiting for a fresh calibrated inventory window"
        elif not 0 <= now - rows[0]["observed_at_s"] <= self.max_age_s:
            reason = "Inventory exposure window is stale"
        elif missing := [c for c in COLORS if not stamps[c]]:
            reason = f"Waiting for all {self.per_color} of each color in a shared exposure: " + ", ".join(missing)
        else:
            reason = "Cube positions conflict, overlap, or lack repeated observations within the inventory window"
        return inventory, dict(valid=inventory is not None, retry=self.window_reset != "frame_mismatch" or bool(latest),
                               reason=reason, evidence=evidence)

    def inspection(self, now=None):
        """Take one snapshot of the stability decision and the measurements that explain it."""
        now = time.monotonic() if now is None else now
        row = self.stable(now=now)
        latest = self.latest or {}
        age = now - self.last_timestamp if self.last_timestamp is not None else None
        count, window = len(self.rows), self.rows.maxlen
        evidence = dict(checked_at_s=now, last_exposure_s=self.last_timestamp,
                        age_ms=None if age is None else round(age * 1000, 1),
                        max_age_ms=self.max_age_s * 1000, stable_cohorts=count, required_cohorts=window,
                        window_reset=self.window_reset, counts=latest.get("counts", {}), tracks=latest.get("tracks", []),
                        best_stable_cohorts=self.best_stable_cohorts, total_cohorts=self.total,
                        count_correct_cohorts=self.correct_count, position_tolerance_mm=self.tolerance_mm,
                        reset_counts=dict(self.reset_counts), last_reset=self.last_reset)
        if row is not None:
            reason = "fresh stable camera cohort"
        elif not latest:
            reason = self.window_reset
        elif age is not None and not 0 <= age <= self.max_age_s:
            reason = f"exposure age {age*1000:.1f} ms outside [0, {self.max_age_s*1000:.1f}] ms"
        else:
            reason = f"stable cohorts {count}/{window}, counts {evidence['counts']}, last reset: {self.window_reset}"
        return row, dict(valid=row is not None, retry=row is None and reason != "frame_mismatch",
                         reason=reason, evidence=evidence)

    def intervention_placement(self, geometry, move, *, now, newer_than):
        """A person may have added more legal layers above a pending release.

        Still require the original layer, an empty old pick position and
        measured, aligned supports in every post-confirmation exposure.
        """
        normal = np.asarray(self.layout["table_normal_xyz"])
        level = move["layer"] - 1
        for top in range(level,len(COLORS)):
            if "nominal_stack" in move or "s4_trial" in move:
                # An added layer changes the observed column only. The
                # registered command and its bound payload stay on their
                # original layer, including when a previous check failed.
                current, check = self.local_inspection(
                    geometry,move,placed=True,now=now,newer_than=newer_than,
                    _observed_layer=top+1 if top>level else None)
            else:
                target = np.asarray(move["place_center_ots_m"]) + (top-level)*self.layout["cube_side_m"]*normal
                extended = dict(move, color=COLORS[top], layer=top+1, place_center_ots_m=target.tolist())
                current, check = self.local_inspection(geometry,extended,placed=True,now=now,newer_than=newer_than)
            if current:
                return check["evidence"]["measured_roles"][level], None
            if top == level:
                reason = check["reason"]
        return None, reason

    def local_inspection(self, geometry, move, *, placed=False, now=None, newer_than=None, checkpoint=None,
                         _observed_layer=None, review_inventory=None):
        """Match fresh exposures to the current source and stack, independent of inventory."""
        if self.external_veto:
            return None,dict(valid=False,retry=False,reason=self.external_veto["reason"],
                             external_veto=deepcopy(self.external_veto))
        now = time.monotonic() if now is None else now
        site = move["site"]
        if site in self._invalidated_at:
            newer_than = max(self._invalidated_at[site], newer_than if newer_than is not None else -math.inf)
        blue = not placed and move["layer"] == 3 and move["color"] == "blue"
        rows, obstacles, middles, answer = self.recent, {}, {}, None
        if (review_inventory
                and ((move["color"]=="blue" and move["layer"]==3)
                     or (move["color"]=="green" and move["layer"]==2 and review_inventory.get("base_reviews")))
                and "nominal_stack" in move
                and len(rows)==7 and _observed_layer is None):
            from .stack9_incremental import collaboration_roles
            rows, obstacles, middles, answer = collaboration_roles(self.layout,geometry,review_inventory,
                                                          move,self.recent,placed=placed)
        witness = answer or (self._supports.get(site) if blue else None)
        support = witness if witness and witness.status(now) == "available" else None
        roles = []
        references = {}
        reason = self.window_reset if self.latest is None else "collecting consecutive local observations"
        observations = []
        for row in rows:
            timestamp = row["observed_at_s"]
            if newer_than is not None and timestamp <= newer_than:
                reason = "waiting for new exposures after the transfer"
                continue
            if not 0 <= now - timestamp <= self.max_age_s:
                roles.clear()
                references.clear()
                reason = f"exposure age {(now-timestamp)*1000:.1f} ms outside the freshness window"
                continue
            observations.append(dict(observed_at_s=timestamp, tracks=row["tracks"]))
            tracks, issue = evaluate_local(self.layout, geometry, row, move, placed=placed, support=support,
                                           observed_layer=_observed_layer)
            if tracks is None:
                roles.clear()
                references.clear()
                reason = issue
                continue
            # A real red observation may alternate with a covered base. Track
            # stability per measured role, never inject a historical XYZ into a row.
            if any(t["color"] in references and math.dist(references[t["color"]], t["xyz_mm"]) > self.tolerance_mm
                   for t in tracks):
                roles.clear()
                references.clear()
                reason = "local track position or color changed between exposures"
            for track in tracks:
                references.setdefault(track["color"], track["xyz_mm"])
            roles.append(tracks)

        window = self.recent.maxlen
        height_consensus = None
        if not obstacles and _observed_layer is None and len(roles) < window and len(observations) == window:
            reviewed = measured_height_window(self.layout, geometry, self.recent, move, placed=placed)
            if reviewed:
                roles, height_consensus = reviewed
        covered = sum(len(r) == 2 for r in roles) if support else 0
        stable = len(roles)
        if covered and any(
                math.dist(r[-2 if placed else -1]["xyz_mm"], support.green_mm) > self.tolerance_mm or
                (len(r) == 3 and math.dist(r[1]["xyz_mm"], support.red_mm) > self.tolerance_mm)
                for r in roles):
            stable, reason = 0, "Visible support moved during partial occlusion"
        valid = stable == window
        if (valid and not placed and move["layer"] == 2 and move["color"]=="green"
                and review_inventory and review_inventory.get("base_reviews")
                and set(review_inventory["base_reviews"]) - obstacles.keys()):
            valid, reason = False, "Named remote red/green evidence changed before departure"
        if not placed and site in self._pending_placement:
            valid, reason = False, "Waiting for a fresh post-transfer placement check"
        if valid and placed:
            self._pending_placement.discard(site)
            self._supports.pop(site, None)
            if move["layer"] == 2 and height_consensus is None and _observed_layer is None:
                # All seven rows are strict, fresh post-return red/green observations.
                self._supports[site] = ConfirmedSupport.from_window(site, self.recent, roles)
        latest = self.latest or {}
        age = None if self.last_timestamp is None else (now-self.last_timestamp)*1000
        evidence = dict(scope="placement" if placed else "pick", site=move["site"], layer=move["layer"],
                        source_id=move["object_id"], source_color=move["color"],
                        checked_at_s=now, last_exposure_s=self.last_timestamp,
                        age_ms=None if age is None else round(age, 1), max_age_ms=self.max_age_s*1000.,
                        stable_cohorts=stable, required_cohorts=window, position_tolerance_mm=self.tolerance_mm,
                        counts=latest.get("counts", {}), tracks=latest.get("tracks", []),
                        window_observations=observations)
        if valid:
            evidence["measured_roles"] = roles[-1]
            if height_consensus is not None:
                evidence["height_consensus"] = height_consensus
        if obstacles:
            evidence.update(covered_base_observations=obstacles,role_observations=observations,
                            window_observations=[dict(observed_at_s=r["observed_at_s"],tracks=r["tracks"])
                                                 for r in self.recent])
            if middles:
                evidence["covered_middle_observations"]=middles
        if blue or (placed and move["layer"] == 2) or answer:
            memory = answer or self._supports.get(site)
            evidence["support_memory"] = (memory.evidence(now, used=bool(valid and covered)) if memory else
                                          dict(status="unavailable", used=False))
            evidence["support_memory"]["covered_cohorts"] = covered if valid else 0
        detail = "fresh stable local camera evidence" if valid else f"local cohorts {stable}/{window}: {reason}"
        if valid and covered:
            detail = "fresh stable blue source and green top with previously confirmed red base"
            if support.operator_review:
                detail = "fresh blue and green with named operator check of historical red"
        check = dict(valid=valid, retry=not valid and reason != "frame_mismatch", reason=detail, evidence=evidence)
        return self.latest if valid else None, check


def match_observed_positions(inventory, observed, tolerance_mm):
    """Map a partial cohort to known locations; any unexplained detection invalidates it."""
    matches = set()
    seen_ids = set()
    for track in observed["tracks"]:
        candidates = [i for i, known in enumerate(inventory["tracks"])
                      if track["color"] == known["color"]
                      and math.dist(track["xyz_mm"], known["xyz_mm"]) <= tolerance_mm]
        if len(candidates) != 1 or candidates[0] in matches or track["object_id"] in seen_ids:
            return None
        matches.add(candidates[0])
        seen_ids.add(track["object_id"])
    return matches


def _match_scene(layout, before, current):
    """Bind each saved handle to a unique fresh observation by color and position."""
    expected = cube_count(layout)
    if current is None or len(before["tracks"]) != expected or len(current["tracks"]) != expected:
        return None, f"Need {expected} observations in both locked and current scenes"
    tol = 1000 * min(layout["observation_tolerance_m"].values())
    rebound = {}
    for old in before["tracks"]:
        distances = [(math.dist(t["xyz_mm"], old["xyz_mm"]), t["object_id"])
                     for t in current["tracks"] if t["color"] == old["color"]]
        candidates = [track_id for distance, track_id in distances if distance <= tol]
        if len(candidates) != 1 or candidates[0] in rebound.values():
            nearest = f"{min(distances)[0]:.1f} mm" if distances else "unobserved"
            return None, (f"{old['object_id']} ({old['color']}) cannot be uniquely matched within {tol:g} mm; "
                          f"nearest same-color center: {nearest}")
        rebound[old["object_id"]] = candidates[0]
    return rebound, None


def match_scene(layout, before, current):
    return _match_scene(layout, before, current)[0]


def selection_issue(layout, geometry, before, current, move):
    """Check the locked TCP targets against neighbors at their latest observed positions."""
    from .stack9_pick_plan import FingerClearance
    rebound, issue = _match_scene(layout, before, current)
    if issue:
        return issue
    if move["object_id"] not in rebound:
        return "Selected cube is missing from the locked scene"
    n = np.array(layout["table_normal_xyz"])
    side = 1000 * layout["cube_side_m"]
    clearance = FingerClearance(geometry, side, n)
    source = 1000 * np.array(move["source_center_ots_m"])
    target = 1000 * np.array(move["place_center_ots_m"])
    site = next(s for s in layout["sites"] if s["id"] == move["site"])
    surface = 1000 * np.array(site["surface_center_xyz"])
    tol = layout["observation_tolerance_m"]
    rules = ColumnRules(layout)
    if not rules.inside_registered(move["site"],target,move["layer"]-1):
        return f"Destination outside registered column at {move['site']}"
    supports = {}
    for t in current["tracks"]:
        pos = np.array(t["xyz_mm"])
        height = (pos-surface) @ n
        if t["object_id"] == rebound[move["object_id"]]:
            if layout.get("layout_kind") == "surveyed_panels":
                from .stack9_station_profile import survey_for, footprint_info
                pick = footprint_info(layout,survey_for(layout),pos*.001)
                if pick["issue"]:
                    return f"Pick review at source | {pick['issue']}"
                height = pick["height_above_mm"]
            if abs(height - .5*side) > 1000*tol["height"]:
                return f"Selected source height {height:.1f} mm differs from nominal {side/2:.1f} mm"
            continue
        if clearance.blocks(source, pos):
            return f"Pick clearance blocked by {t['object_id']} ({t['color']})"
        level = round(height/side - .5)
        if (0 <= level < move["layer"]-1 and level not in supports
                and t["color"] == layout["layers_bottom_to_top"][level]
                and rules.candidate(pos-surface,level,move["site"])):
            supports[level] = pos
            continue
        if clearance.blocks(target, pos):
            return f"Place clearance or support at {move['site']} blocked by {t['object_id']} ({t['color']})"
    if len(supports) != move["layer"]-1:
        return f"Expected {move['layer']-1} supporting layers at {move['site']}, saw {len(supports)}"
    if supports and not rules.chain([supports[i] for i in range(len(supports))]+[target]):
        return f"Observed supports at {move['site']} do not align with the planned destination"
    return None


def selection_current(layout, geometry, before, current, move):
    return selection_issue(layout, geometry, before, current, move) is None


def placement_seen(layout, before, after, move):
    """Check the selected source vacated, the layer filled and other blocks retained.

    Handles can expire during transport. Only the before/after states use spatial matching.
    """
    from scipy.optimize import linear_sum_assignment
    count = site_count(layout)
    if not after or any(after["counts"][c] != count for c in COLORS):
        return False
    expected = deepcopy(before["tracks"])
    source = [t for t in expected if t["object_id"] == move["object_id"] and t["color"] == move["color"]]
    if len(source) != 1:
        return False
    layer = move["layer"]
    rules = ColumnRules(layout)
    surface = 1000*np.asarray(next(s["surface_center_xyz"] for s in layout["sites"] if s["id"]==move["site"]))
    points = []
    for k in range(layer):
        hits = [t for t in after["tracks"] if rules.candidate(np.asarray(t["xyz_mm"])-surface,k,move["site"])]
        if len(hits)!=1 or hits[0]["color"] != COLORS[k]:
            return False
        points.append(hits[0]["xyz_mm"])
    if not rules.chain(points) or move["color"]!=COLORS[layer-1]:
        return False
    if any(rules.within(np.subtract(t["xyz_mm"],source[0]["xyz_mm"]))
           for t in after["tracks"]):
        return False
    # Match the unaffected locations. The moved slot must now be at
    # the independently verified actual layer, not at a second absolute target.
    source[0]["xyz_mm"] = points[-1]
    normal = np.array(layout["table_normal_xyz"])
    tol = layout["observation_tolerance_m"]
    for color in COLORS:
        old = np.array([t["xyz_mm"] for t in expected if t["color"] == color])
        new = np.array([t["xyz_mm"] for t in after["tracks"] if t["color"] == color])
        if old.shape != (count,3) or new.shape != (count,3):
            return False
        delta = new[None,:,:] - old[:,None,:]
        height = delta @ normal
        planar = np.linalg.norm(delta - height[:,:,None]*normal, axis=2)
        ok = (np.abs(height) <= 1000*tol["height"]) & (planar <= 1000*tol["planar"])
        rows, cols = linear_sum_assignment(~ok)
        if not ok[rows, cols].all():
            return False
    return True


def single_red_outcome(layout, before, after, move):
    """Identify the remaining red after matching the untouched reds, even on a missed placement."""
    from itertools import permutations
    if after is None or (move["color"], move["site"], move["layer"]) != ("red", "S1", 1):
        return None
    other = [t["xyz_mm"] for t in before["tracks"] if t["color"] == "red" and t["object_id"] != move["object_id"]]
    reds = [t for t in after["tracks"] if t["color"] == "red"]
    count = site_count(layout)
    if len(other) != count - 1 or len(reds) != count:
        return None
    xyz = np.array([t["xyz_mm"] for t in reds])
    n = np.array(layout["table_normal_xyz"])
    tol = layout["observation_tolerance_m"]
    diff = xyz[None,:,:]-np.array(other)[:,None,:]
    near = (np.abs(diff @ n) <= 1000*tol["height"]) & (
        np.linalg.norm(np.cross(diff,n), axis=2) <= 1000*tol["planar"])
    remaining = {order[-1] for order in permutations(range(count))
                 if all(near[j,k] for j,k in enumerate(order[:-1]))}
    if len(remaining) != 1:
        return None
    k = remaining.pop()
    delta = xyz[k] - 1000*np.array(move["place_center_ots_m"])
    return dict(object_id=reds[k]["object_id"], observed_xyz_mm=xyz[k].tolist(),
                observed_minus_goal_ots_mm=delta.tolist(), planar_error_mm=float(np.linalg.norm(np.cross(delta,n))),
                height_error_mm=float(delta @ n), source_to_final_mm=float(
                    np.linalg.norm(xyz[k] - 1000*np.array(move["source_center_ots_m"]))))
