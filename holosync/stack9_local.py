"""Spatial evidence for a Stack9 transfer. Historical support never becomes a track."""
from dataclasses import dataclass
import math

import numpy as np

from .rgb_stack9 import site_count
from .stack9_pick_plan import FingerClearance
from .stack9_column import ColumnRules


def is_placement_review(reason):
    """A positive conflict warrants review. This is never permission to enter."""
    if not isinstance(reason, str):
        return False
    if reason.startswith("local cohorts "):
        reason = reason.partition(": ")[2]
    return reason.startswith(("Placement review at ", "Place clearance at ",
                              "Place clearance or support at ", "Old pick location is still occupied"))


def placement_feedback(layout, move, rows):
    """Explain a stopped placement with camera offsets. Never supplies an accepted track."""
    normal = np.asarray(layout["table_normal_xyz"])
    side = layout["cube_side_m"]*1000
    rules = ColumnRules(layout)
    planar, vertical = rules.radius(move["layer"]-1), rules.height
    site = next(s for s in layout["sites"] if s["id"] == move["site"])
    level = move["layer"]
    nominal = 1000*np.asarray(site["surface_center_xyz"]) + (level-.5)*side*normal
    target = 1000*np.asarray(move["place_center_ots_m"])

    def horizontal(d):
        return d - normal*(d @ normal)

    def nearby(row, color, at):
        # A wider search for explaining a near miss ONLY. Never pick among
        # multiple alternatives or infer an occluded lower layer.
        points = []
        for track in row["tracks"]:
            if track["color"] != color:
                continue
            point = np.asarray(track["xyz_mm"],dtype=float)
            delta = point-at
            if abs(delta @ normal) < side/2 and np.linalg.norm(horizontal(delta)) < side:
                points.append(point)
        return points

    offsets, supports = [], []
    ambiguous = 0
    for row in rows:
        points = nearby(row,move["color"],nominal)
        if len(points) != 1:
            ambiguous += int(len(points)>1)
            continue
        offsets.append(points[0]-nominal)
        if level > 1:
            below = nearby(row,layout["layers_bottom_to_top"][level-2],nominal-side*normal)
            if len(below) == 1:
                supports.append(horizontal(points[0]-below[0]))
    info = dict(site=move["site"],layer=level,color=move["color"],frames=len(rows),
                unique_nearby=len(offsets),ambiguous=ambiguous,diagnostic_only=True,
                planar_limit_mm=planar,height_limit_mm=vertical)
    prefix = f"CAMERA | {move['site']} L{level} {move['color']}"
    if not rows or len(offsets) != len(rows):
        return dict(info, message=f"{prefix} | unique nearby {len(offsets)}/{len(rows)}, "
                    f"ambiguous {ambiguous} | no reliable offset")
    delta = np.asarray(offsets)
    if np.max(np.linalg.norm(delta-delta[0],axis=1)) > min(planar,vertical):
        return dict(info,message=f"{prefix} | nearby detections unstable | no reliable offset")
    distance = np.array([np.linalg.norm(horizontal(d)) for d in delta])
    heights = delta @ normal
    info.update(site_planar_mm=float(np.median(distance)),height_error_mm=float(np.median(heights)),
                outside_site_frames=int(np.count_nonzero((distance>planar) | (np.abs(heights)>vertical))),
                planned_planar_mm=float(np.median([np.linalg.norm(horizontal(d+nominal-target)) for d in delta])))
    message = (f"{prefix} seen {len(rows)}/{len(rows)} | outside site {info['outside_site_frames']}/{len(rows)}"
               f" | planar {info['site_planar_mm']:.1f}/{planar:g} mm | height {info['height_error_mm']:+.1f} mm")
    if len(supports) == len(rows):
        off = np.median(supports,axis=0)
        gaps = np.linalg.norm(supports,axis=1)
        info.update(relative_to_support_ots_mm=off.tolist(),support_planar_mm=float(np.median(gaps)),
                    support_limit_mm=rules.planar,misaligned_frames=int(np.count_nonzero(gaps>rules.planar)))
        message += (f" | layer offset {info['support_planar_mm']:.1f}/{rules.planar:g} mm"
                    f" | minus support OTS X {off[0]:+.1f}, Z {off[2]:+.1f} mm")
    return dict(info,message=message)


def _column_issue(clearance, point, track, center, surface, side, height_tol, site_id, *, pick=False):
    """Classify an additional observation in the pick or placement column.

    The placement volume runs from the surveyed table to the top of the
    requested stack. Expand the measured cube's vertical extent by the height
    tolerance. An overhead point outside this volume can still intersect a
    descending tool or arm, so it requires review, even after release.
    """
    if not clearance.blocks(center, point):
        return None
    normal = clearance.normal
    height = float((point - surface) @ normal)
    offset = point - center
    lateral = float(np.linalg.norm(offset - (offset @ normal) * normal))
    top = float((center - surface) @ normal) + side / 2
    bottom = height - side / 2
    track_name = f"{track['object_id']} ({track['color']})"
    detail = f"center {height:.1f} mm above table, lateral {lateral:.1f} mm"
    if bottom > top + height_tol or bottom < -height_tol:
        action = "Pick review at source" if pick else f"Placement review at {site_id}"
        issue = "overhead observation" if bottom > top else "inconsistent table height"
        return f"{action} | {issue} | {track_name} | {detail} | do not reach in"
    region = "Pick clearance" if pick else f"Place clearance at {site_id}"
    return f"{region} blocked by {track_name} | {detail}"


@dataclass
class ConfirmedSupport:
    """A measured support pair bound to a physical stack in this camera session."""
    site: str
    first_exposure_s: float
    observed_at_s: float
    red_mm: tuple
    green_mm: tuple
    last_seen_s: float
    conflict_count: int = 0
    invalid: str = ""
    # Only a named operator + camera check has a receipt. It must never be
    # reported as a simultaneous red/green camera measurement.
    operator_review: dict | None = None

    @classmethod
    def from_window(cls, site, rows, pairs):
        def center(role):
            return tuple(np.median([s[role]["xyz_mm"] for s in pairs], axis=0).tolist())
        stamp = rows[-1]["observed_at_s"]
        return cls(site, rows[0]["observed_at_s"], stamp, center(0), center(1), stamp)

    @classmethod
    def measure(cls, layout, site, rows, tolerance):
        """Only seven actual, aligned two-layer observations can establish support."""
        surface = 1000 * np.asarray(site["surface_center_xyz"])
        rules = ColumnRules(layout)
        pairs = []
        for row in rows:
            pair = {}
            for track in row["tracks"]:
                delta = np.asarray(track["xyz_mm"]) - surface
                if rules.lateral(delta) > rules.limit:
                    continue
                color = track["color"]
                if color not in ("red", "green") or color in pair:
                    return None
                level = 0 if color=="red" else 1
                if (not rules.candidate(delta,level)
                        or not rules.inside_registered(site["id"],track["xyz_mm"],level)):
                    return None
                pair[color] = track
            if len(pair) != 2 or pair["red"]["object_id"] == pair["green"]["object_id"]:
                return None
            samples = (pair["red"], pair["green"])
            if pairs and any(math.dist(a["xyz_mm"], b["xyz_mm"]) > tolerance
                             for a, b in zip(samples, pairs[0])):
                return None
            if not rules.aligned(samples[0]["xyz_mm"],samples[1]["xyz_mm"]):
                return None
            pairs.append(samples)
        result = cls.from_window(site["id"], rows, pairs)
        if any(result.conflicts(row["tracks"], layout) for row in rows):
            return None
        return result

    def conflicts(self, tracks, layout):
        """A visible displacement is not an occlusion, even if the handle changed."""
        tol = layout["observation_tolerance_m"]
        normal = np.asarray(layout["table_normal_xyz"])
        height = 1000 * tol["height"]
        side = 1000 * layout["cube_side_m"]
        red_count = base_count = top_count = 0
        for track in tracks:
            red = track["color"] == "red"
            red_count += red
            delta = np.asarray(track["xyz_mm"]) - self.red_mm
            rise = delta @ normal
            lateral = np.linalg.norm(delta - rise * normal)
            if abs(rise) <= side / 2 and lateral <= side:
                if not red or np.linalg.norm(delta) > min(1000 * tol["planar"], height):
                    return True
                base_count += 1
            elif side / 2 < rise <= 2.5 * side and lateral <= 1000 * tol["planar"]:
                if track["color"] != "green" or abs(rise - side) > height:
                    return True
                top_count += 1
        total_red = site_count(layout)
        return (base_count > 1 or top_count > 1 or red_count > total_red
                or (red_count == total_red and not base_count))

    def observe(self, row, layout, window, max_gap_s):
        if self.invalid:
            return
        stamp = row["observed_at_s"]
        if stamp - self.last_seen_s > max_gap_s:
            self.invalid = "lost sight of both support layers"
            return
        tracks = row["tracks"]
        tol = 1000 * min(layout["observation_tolerance_m"].values())

        def seen(color, center):
            return any(t["color"] == color and math.dist(t["xyz_mm"], center) <= tol for t in tracks)

        red = seen("red", self.red_mm)
        green = seen("green", self.green_mm)
        # A shifted top cannot witness a hidden base. A still visible base can
        # establish its own location while the live top is being reacquired.
        contrary = self.conflicts(tracks, layout)
        if not red and not green:
            contrary |= any(math.dist(t["xyz_mm"], self.green_mm) < layout["cube_side_m"] * 1000
                            for t in tracks)
        if (red or green) and not contrary:
            self.last_seen_s = stamp
        self.conflict_count = self.conflict_count + 1 if contrary else 0
        if self.conflict_count >= window:
            self.invalid = "conflicting support observations"

    def status(self, now):
        return self.invalid or ("available" if now >= self.observed_at_s else "invalid clock")

    def evidence(self, now, used=False):
        return dict(status=self.status(now), site=self.site, used=used, age_s=now - self.observed_at_s,
                    **(dict(source="operator_and_camera", support_review=self.operator_review,
                            red_measured_at_s=self.operator_review["items"][0]["historical_observed_at_s"])
                       if self.operator_review else {}),
                    first_exposure_s=self.first_exposure_s, observed_at_s=self.observed_at_s,
                    last_consistent_exposure_s=self.last_seen_s,
                    red_xyz_mm=self.red_mm, green_xyz_mm=self.green_mm)


def evaluate_local(layout, geometry, row, move, *, placed=False, support=None, observed_layer=None):
    """Return tracks in role order (source if picking, then the observed stack) or an issue.

    The caller handles exposure freshness and the multi-cohort stability window. The
    destination's empty space can only be assessed against currently visible tracks.
    """
    return _measure_local(layout, geometry, row, move, placed, support, observed_layer=observed_layer)


def measured_height_window(layout, geometry, rows, move, *, placed):
    """Second pass for a marginal vertical gap only. Never substitute a remembered base."""
    depth = move["layer"] if placed else move["layer"]-1
    if len(rows) != 7 or depth < 2:
        return None
    roles = []
    for row in rows:
        if len({t["object_id"] for t in row["tracks"]}) != len(row["tracks"]):
            return None
        # Retain every single-frame occupancy, colour, height-band and
        # clearance check. Test the inter-layer edges together below.
        measured, _ = _measure_local(layout, geometry, row, move, placed, None, defer_edges=True)
        if measured is None:
            return None
        roles.append(measured)
    rules = ColumnRules(layout)
    points = np.asarray([[t["xyz_mm"] for t in group] for group in roles])
    if not placed:
        source = points[:,0]
        if np.any(np.linalg.norm(source[:,None]-source[None,:],axis=2) > min(rules.planar,rules.height)):
            return None
    consensus = rules.height_consensus(points[:,-depth:], [r["observed_at_s"] for r in rows])
    return (roles, consensus) if consensus else None


def _measure_local(layout, geometry, row, move, placed, support, *, defer_edges=False, observed_layer=None):
    if not row or row.get("status") in ("no_fresh_scene", "frame_mismatch") or "tracks" not in row:
        return None, "No calibrated camera cohort"
    normal = np.asarray(layout["table_normal_xyz"])
    side = layout["cube_side_m"] * 1000
    planar_tol = layout["observation_tolerance_m"]["planar"] * 1000
    height_tol = layout["observation_tolerance_m"]["height"] * 1000
    clearance = FingerClearance(geometry, side, normal)
    source = np.asarray(move["source_center_ots_m"]) * 1000
    target = np.asarray(move["place_center_ots_m"]) * 1000
    clearance_points = [target]
    if "s4_trial" in move:
        from .stack9_green_trial import validate_trial_move
        predicted = 1000*validate_trial_move(layout,move)
        target = 1000*np.asarray(move["s4_trial"]["support_goal_ots_m"])
        clearance_points.extend([target,predicted])
    elif "nominal_stack" in move:
        from .stack9_nominal import validate_nominal_move, placement_reference
        predicted = 1000*validate_nominal_move(layout,move)
        target = 1000*np.asarray(placement_reference(move))
        clearance_points.extend([target,predicted])
    site = next(s for s in layout["sites"] if s["id"] == move["site"])
    surface = np.asarray(site["surface_center_xyz"]) * 1000
    source_surface = surface
    layer = move["layer"]
    colors = layout["layers_bottom_to_top"]
    if not 1 <= layer <= len(colors) or move["color"] != colors[layer - 1]:
        return None, f"Invalid requested color or layer at {site['id']}"
    nominal_red = placed and "nominal_stack" in move and layer == 1
    if observed_layer is not None:
        if not placed or not layer < observed_layer <= len(colors):
            raise ValueError("Only placement inspection can observe additional layers")
        layer = observed_layer
    named_base = (support is not None and
                  (support.operator_review or {}).get("scope")=="collaboration_turn")
    if (placed and not named_base) or layer != 3 or (support is not None and (support.site != site["id"] or support.invalid)):
        support = None

    rules = ColumnRules(layout)
    if site["id"] in rules.reviewed and not placed:
        if layer == 1 or not rules.inside_registered(site["id"],target,layer-1):
            return None, f"Destination outside registered column at {site['id']}"
    tracks = row["tracks"]
    centers = [np.asarray(t["xyz_mm"], dtype=float) for t in tracks]
    if any(p.shape != (3,) or not np.isfinite(p).all() for p in centers):
        return None, f"Placement review at {site['id']} | invalid camera coordinates"
    source_matches = [i for i, (t, p) in enumerate(zip(tracks, centers))
                      if t["color"] == move["color"] and np.linalg.norm(p - source) <= min(planar_tol, height_tol)]
    required = []
    selected = None
    if placed:
        if any(rules.within(p - source) for p in centers):
            return None, "Old pick location is still occupied"
        if nominal_red and any(rules.lateral(p-source) <= rules.side/2 for p in centers):
            return None, "Old pick location is still occupied. Check for a single shared footprint"
    else:
        if len(source_matches) != 1:
            return None, f"Expected one {move['color']} at the locked pick location, saw {len(source_matches)}"
        selected, = source_matches
        if layout.get("layout_kind") == "surveyed_panels":
            from .stack9_station_profile import survey_for, footprint_info
            survey = survey_for(layout)
            pick = footprint_info(layout,survey,centers[selected]*.001)
            if pick["issue"]:
                return None, f"Pick review at source | {pick['issue']}"
            source_surface = 1000*np.asarray(pick["surface_center_xyz"])
        if abs((centers[selected] - source_surface) @ normal - .5 * side) > height_tol:
            return None, "Selected source height differs from a tabletop cube"
        required.append(tracks[selected])

    stack = []
    covered = False
    for level in range(layer if placed else layer - 1):
        if nominal_red and level == 0:
            # A prediction is only a search reference. Keep the original
            # absolute footprint and the independent relative/height gates.
            matches = [i for i,p in enumerate(centers)
                       if rules.lateral(p-target)<=rules.limit and abs((p-target)@normal)<=rules.height
                       and rules.within(p-predicted)]
            if len(matches)==1:
                t = tracks[matches[0]]
                if not t.get("object_id") or t.get("visible") is False or t.get("evidence")=="held_obstacle":
                    return None, f"Placement review at {site['id']} | missing live red"
        else:
            matches = [i for i, p in enumerate(centers) if i != selected and rules.candidate(p-surface,level)
                       and rules.inside_registered(site["id"],p,level)]
        if level == 0 and not matches and support is not None:
            if not rules.inside_registered(site["id"],support.red_mm,0):
                return None, "Confirmed red base outside registered column"
            # A newly observed blue belongs to the placement being checked;
            # its role, height, alignment and original position are tested below.
            if support.conflicts([t for t in tracks if not (placed and named_base and t["color"]=="blue"
                    and rules.candidate(np.subtract(t["xyz_mm"],surface),2,site["id"]))], layout):
                return None, "Current observations contradict the confirmed red base"
            if clearance.blocks(source, np.asarray(support.red_mm)):
                return None, "Pick clearance blocked by the confirmed red base"
            covered = True
            continue
        if len(matches) != 1 or tracks[matches[0]]["color"] != colors[level]:
            return None, f"Expected one {colors[level]} at {site['id']} layer {level + 1}"
        i, = matches
        if covered and level==1 and (math.dist(centers[i], support.green_mm) > min(planar_tol, height_tol)
                        or not rules.aligned(support.red_mm,centers[i])):
            return None, "Live green support shifted from the confirmed red/green pair"
        if stack and not defer_edges and not rules.aligned(centers[stack[-1]],centers[i]):
            return None, f"Observed layers {level} and {level + 1} at {site['id']} are misaligned"
        if level==2 and not rules.bounded(support.red_mm if covered else centers[stack[0]],centers[i]):
            return None, f"Top-to-base offset at {site['id']} exceeds {rules.limit:g} mm"
        stack.append(i)
    if stack and not placed:
        # Before motion the support must still be under the locked drop.
        # After release the actual lower neighbour is the placement reference.
        if not rules.within(centers[stack[-1]] - (target - side * normal)):
            return None, f"Observed top of {site['id']} differs from the locked placement location"
        if len(clearance_points)>1 and not rules.aligned(centers[stack[-1]],predicted):
            return None, f"Predicted landing no longer aligned with the observed support at {site['id']}"
        if layer==3 and "nominal_stack" in move and not rules.bounded(
                support.red_mm if covered else centers[stack[0]],predicted):
            return None, f"Predicted blue exceeds measured bottom footprint at {site['id']}"
        if layer == 3 and not rules.bounded(support.red_mm if covered else centers[stack[0]],target):
            return None, f"Planned top-to-base offset at {site['id']} exceeds {rules.limit:g} mm"
    for i, (t, p) in enumerate(zip(tracks, centers)):
        if i == selected:
            continue
        if not placed:
            issue = _column_issue(clearance, p, t, source, source_surface, side, height_tol, site["id"], pick=True)
            if issue:
                return None, issue
        if i not in stack:
            for column in clearance_points:
                issue = _column_issue(clearance, p, t, column, surface, side, height_tol, site["id"])
                if issue:
                    return None, issue

    required.extend(tracks[i] for i in stack)
    if len({t["object_id"] for t in required}) != len(required):
        return None, "The same camera handle was reported in different required roles"
    if covered:
        return required, "Live blue and green matched with confirmed red base"
    return required, "Selected cube and destination confirmed" if not placed else "Placement confirmed"
