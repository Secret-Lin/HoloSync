"""One S4 green release. Keep the TCP command, support and landing hypothesis distinct."""
from copy import deepcopy
import math
from pathlib import Path

import numpy as np

from .stack9_column import ColumnRules
from .stack9_reviewed_layout import registered_layout, reviewed_sites
from .stack9_surface import qr_axes
from .station_init import write_json


def _vector(value, size=3):
    p = np.asarray(value, dtype=float)
    if p.shape != (size,) or not np.isfinite(p).all():
        raise ValueError("Invalid S4 trial vector")
    return p


def _geometry(layout):
    original = registered_layout(layout)
    if original.get("layout_kind") != "surveyed_panels" or "S4" not in reviewed_sites(layout):
        raise ValueError("S4 trial requires a measured, reviewed S4 base on the surveyed station")
    origin, = (s["surface_center_xyz"] for s in original["sites"] if s["id"] == "S4")
    normal = _vector(original["table_normal_xyz"])
    _, axes = qr_axes(original["qr_corners_ots_mm"], normal)
    return _vector(origin) + 1.5 * original["cube_side_m"] * normal, axes


def validate_trial_move(layout, move):
    """Validate, then return the predicted block centre in OTS metres, never a TCP command."""
    if (move.get("site") != "S4" or move.get("color") != "green"
            or type(move.get("layer")) is not int or move["layer"] != 2):
        raise ValueError("Only S4 layer 2 green is allowed")
    nominal, axes = _geometry(layout)
    spec = move["s4_trial"]
    command = _vector(move["place_center_ots_m"])
    support_goal = _vector(spec["support_goal_ots_m"])
    predicted = _vector(spec["predicted_center_ots_m"])
    bias = _vector(spec["bias_qr_mm"],2)
    rules = ColumnRules(layout)
    support, = move["support_centers_ots_m"]
    red = 1000*_vector(support)
    anchor, = (1000*_vector(s["surface_center_xyz"]) for s in layout["sites"] if s["id"] == "S4")
    if (math.dist(command,nominal)>1.e-9 or math.dist(predicted,nominal+(bias@axes)*.001)>1.e-9
            or np.linalg.norm(bias)>rules.limit or not rules.candidate(red-anchor,0,"S4")
            or rules.lateral(support_goal*1000-red)>1.e-6
            or not rules.inside_registered("S4",command*1000,1)
            or not rules.candidate(command*1000-anchor,1,"S4")):
        raise ValueError("Invalid original S4 command, measured red or predicted offset")
    for point in (support_goal*1000,predicted*1000):
        if not rules.candidate(point-anchor,1,"S4") or not rules.aligned(red,point):
            raise ValueError("S4 predicted landing or support target outside reviewed column")
    return predicted


def bind_trial_move(layout, move, bias_qr_mm):
    """Bind the normal support-aligned proposal to this single nominal-command experiment."""
    if "s4_trial" in move:
        raise ValueError("S4 proposal is already bound")
    command, axes = _geometry(layout)
    bias = _vector(bias_qr_mm,2)
    result = deepcopy(move)
    result["s4_trial"] = dict(bias_qr_mm=bias.tolist(),support_goal_ots_m=result["place_center_ots_m"],
                              predicted_center_ots_m=(command+(bias@axes)*.001).tolist())
    result["place_center_ots_m"] = command.tolist()
    validate_trial_move(layout,result)
    return result


def relative_measurement(layout, move, window, *, after):
    """One relative separation from simultaneous, visible post-Home pairs only."""
    rows = list(window)
    stamps = [row["observed_at_s"] for row in rows]
    if (len(rows)!=7 or not all(math.isfinite(t) for t in [after,*stamps])
            or not after < stamps[0] or any(a>=b for a,b in zip(stamps,stamps[1:]))):
        raise ValueError("Need seven fresh exposures after return to Home")
    command, axes = _geometry(layout)
    predicted = validate_trial_move(layout,move)
    rules = ColumnRules(layout)
    anchor, = (1000*_vector(s["surface_center_xyz"]) for s in layout["sites"] if s["id"]=="S4")
    source = 1000*_vector(move["source_center_ots_m"])
    pairs = []
    for row in rows:
        if any(row.get(k,layout[v])!=layout[v] for k,v in (("frame_id","frame"),("calibration_id","calibration_id"))):
            raise ValueError("S4 camera reference changed")
        if any(rules.within(_vector(t["xyz_mm"])-source) for t in row["tracks"]):
            raise ValueError("Green source not clear")
        pair = []
        for i,color in enumerate(("red","green")):
            # A wider diagnostic association is useful for near misses. This
            # never supplies a placement receipt or authorizes a second action.
            hits = []
            for track in row["tracks"]:
                p = _vector(track["xyz_mm"])
                d = p-anchor
                if (rules.lateral(d)<rules.side and
                        abs(d@rules.normal-(i+.5)*rules.side)<rules.side/2):
                    hits.append(track)
            if (len(hits)!=1 or hits[0]["color"]!=color or hits[0].get("visible") is False
                    or hits[0].get("evidence")=="held_obstacle"):
                raise ValueError("Need unique visible red and green in each S4 frame")
            pair.append(_vector(hits[0]["xyz_mm"]))
        pairs.append(pair)
    pts = np.asarray(pairs)
    if np.max(np.linalg.norm(pts[:,None]-pts[None,:],axis=-1))>min(rules.planar,rules.height):
        raise ValueError("S4 measurements changed during the post-Home window")
    delta = pts[:,1]-pts[:,0]
    xy = delta@axes.T
    gap = delta@rules.normal
    median = np.median(xy,axis=0)
    error = axes@(pts[-1,1]-1000*command)
    residual = axes@(pts[-1,1]-1000*predicted)
    return dict(observed_at_s=stamps,red_ots_mm=pts[-1,0].tolist(),green_ots_mm=pts[-1,1].tolist(),
                green_minus_red_qr_mm=xy[-1].tolist(),planar_mm=math.hypot(*xy[-1]),
                gap_mm=float(gap[-1]),gap_error_mm=float(gap[-1]-rules.side),
                median_delta_qr_mm=median.tolist(),median_planar_mm=math.hypot(*median),
                median_gap_mm=float(np.median(gap)),delta_qr_per_frame_mm=xy.tolist(),
                green_minus_nominal_qr_mm=error.tolist(),green_minus_prediction_qr_mm=residual.tolist(),
                prediction_error_mm=math.hypot(*residual),diagnostic_only=True)


class GreenTrial:
    """A single use ledger shared across stopped reviews, including RESUME ONE."""
    depths = {"S1":1,"S2":1,"S3":1,"S4":1}

    def __init__(self, layout, checkpoint, root):
        from .stack9_reviewed_layout import reviewed_layout
        if (checkpoint.get("pending") or checkpoint.get("motion_authorized") is not False
                or checkpoint.get("entry_authorized") is not False):
            raise ValueError("Expected a stopped, unarmed four-red checkpoint")
        offsets = checkpoint["evidence"]["red_offsets_qr_mm"]
        reviews = checkpoint["inventory"]["layer_reviews"]
        if set(offsets)!=self.depths.keys() or set(reviews)!=self.depths.keys():
            raise ValueError("Need all four red bases and four independent landing measurements")
        view = reviewed_layout(layout,reviews)
        if any(item["layer"]!=1 or item["color"]!="red" for item in reviews.values()):
            raise ValueError("Only reviewed red bases may start the S4 trial")
        vectors = [_vector(offsets[k],2) for k in self.depths]
        limit = ColumnRules(layout).limit
        if any(np.linalg.norm(v)>limit for v in vectors):
            raise ValueError("Invalid historical red landing")
        self.bias = np.mean(vectors,axis=0).tolist()
        self.nominal,axes = _geometry(view)
        self.predicted = self.nominal+(self.bias@axes)*.001
        self.path = Path(root)/"s4_green_trial.json"
        self.move = None
        self.receipt = False
        self.data = dict(checkpoint=str(checkpoint["source"]),source_offsets_qr_mm=offsets,
                         bias_qr_mm=self.bias,original_goal_ots_m=self.nominal.tolist(),
                         predicted_center_ots_m=self.predicted.tolist(),motion_authorized=False,
                         goal_confirmed=False,measurement=None,returned_home=False,placement_verified=False)
        self.save("AWAITING_RECOVERY")

    def save(self, status):
        write_json(self.path,dict(self.data,status=status,move=self.move),replace=status!="AWAITING_RECOVERY")

    def prepare(self, layout, plan):
        if self.move or plan["site_prefix_layers"]!=self.depths:
            plan.update(status="blocked",candidates=[],moves=[],reasons=["Expected four verified red bases only"])
            return
        moves = [bind_trial_move(layout,m,self.bias) for m in plan["candidates"]]
        plan.update(candidates=moves,moves=moves[:1])

    def require(self, layout, move, depths):
        if (self.move or depths!=self.depths or move["s4_trial"]["bias_qr_mm"]!=self.bias
                or math.dist(validate_trial_move(layout,move),self.predicted)>1.e-9
                or math.dist(move["place_center_ots_m"],self.nominal)>1.e-9):
            raise ValueError("Unbound or consumed S4 green trial")

    def commit(self, layout, move, depths):
        self.require(layout,move,depths)
        self.move = deepcopy(move)
        self.save("COMMITTED")

    def observe(self, layout, move, window, *, after, accepted, reason):
        if not self.move or self.move!=move or self.data["returned_home"]:
            raise ValueError("S4 release does not match the committed pick")
        self.data.update(returned_home=True,placement_verified=bool(accepted),camera_reason=reason)
        try:
            self.data["measurement"] = relative_measurement(layout,move,window,after=after)
        except (ValueError,TypeError,KeyError) as exc:
            self.data["measurement_error"] = str(exc)
        self.save("HOME_OBSERVED")

    def verify_stop(self, result, pending):
        if (not self.data["returned_home"] or not self.data["placement_verified"]
                or not self.data["measurement"] or pending or not result.get("complete")
                or result.get("status")!="STOP_CONFIRMED" or result.get("phase")!="COMPLETE"
                or result.get("exit_code")!=0 or not result.get("station_home_sample")
                or result.get("start_confirmed") is not True or result.get("transfer_number")!=1
                or [x for x in result.get("acknowledged",()) if x in ("OPEN","CLOSE")]!=["OPEN","CLOSE","OPEN"]
                or any(result.get(k) for k in ("controller_status_before_stop","following_fault",
                                              "orientation_fault","lateral_fault"))):
            raise ValueError("Missing clean S4 measurement or stopped Home receipt")
        self.receipt = True

    def finish(self, success):
        complete = success and self.receipt
        status = "S4_GREEN_COMPLETE" if complete else "S4_GREEN_INCOMPLETE"
        self.save(status)
        m = self.data["measurement"]
        if m:
            x,y = m["green_minus_red_qr_mm"]
            print(f"S4 | green - red QR right {x:+.2f}, down {y:+.2f} mm | "
                  f"planar {m['planar_mm']:.2f} mm | gap {m['gap_mm']:.2f} mm | "
                  f"prediction error {m['prediction_error_mm']:.2f} mm",flush=True)
        elif self.data.get("measurement_error"):
            print("S4 measurement unavailable |",self.data["measurement_error"],flush=True)
        print(f"{status} | {self.path}",flush=True)
        return 0 if complete else 2
