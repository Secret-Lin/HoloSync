"""Bounded, station-local red test. Never grants motion or corrects a target."""
from copy import deepcopy
import math
from pathlib import Path

import numpy as np

from .stack9_column import ColumnRules
from .stack9_red_offsets import format_summary, measurement, summarize
from .stack9_reviewed_layout import registered_layout
from .station_init import read_json, write_json


class RedTrial:
    """One ledger across all stopped handoffs in a single process."""
    sites = ("S2", "S3", "S4")

    def __init__(self, layout, checkpoint, root):
        self.original = deepcopy(registered_layout(layout))
        self.rules = ColumnRules(self.original)
        self.targets = {s["id"]: 1000*np.asarray(s["surface_center_xyz"]) +
                        .5*self.rules.side*self.rules.normal for s in self.original["sites"]}
        move = checkpoint.get("pending") or {}
        if (set(self.targets) != {"S1", *self.sites} or self.original.get("layout_kind")!="surveyed_panels"
                or move.get("site")!="S1" or not self._original_red(move)
                or checkpoint.get("motion_authorized") is not False
                or checkpoint.get("entry_authorized") is not False):
            raise ValueError("Red trial requires a stopped surveyed checkpoint with S1 red awaiting confirmation")
        self.reference = deepcopy(move)
        self.source = str(checkpoint["source"])
        self.path = Path(root)/"red_repeatability.json"
        self.committed = {}
        self.records = {}
        self.before_review = {}
        # Use the same post-return window for S1 as for subsequent releases.
        # It is historical evidence only. A new named confirmation is mandatory.
        first = Path(self.source)/"move_01_S1_red"
        old = read_json(first/"home_task.json")["move"]
        if any(old[k] != v for k,v in self.reference.items()):
            raise ValueError("Red trial requires S1 to be the first and only past transfer")
        proof = read_json(first/"camera_result.json")["camera_check"]["evidence"]
        if (proof["scope"] != "placement" or proof["source_id"] != move["object_id"]
                or proof["site"] != "S1" or proof["layer"] != 1 or proof["source_color"] != "red"):
            raise ValueError("Missing original S1 placement observations")
        self.before_review["S1"] = self._measurement(move,proof["window_observations"],"original_release")
        self._save("AWAITING_S1")

    def _original_red(self, move):
        site = move.get("site")
        if (site not in self.targets or type(move.get("layer")) is not int
                or move["layer"] != 1 or move.get("color") != "red"):
            return False
        xyz = np.asarray(move.get("place_center_ots_m"),dtype=float)
        return xyz.shape == (3,) and math.dist(1000*xyz,self.targets[site]) <= 1.e-6

    @property
    def finished(self):
        return set(self.records) == set(self.targets) and set(self.committed) == set(self.sites)

    def eligible(self, move):
        if (not self._original_red(move) or move["site"] not in self.sites
                or move["site"] in self.committed or set(self.records) != {"S1", *self.committed}):
            return False
        source = np.asarray(move.get("source_center_ots_m"),dtype=float)*1000
        if source.shape != (3,) or not np.isfinite(source).all():
            return False
        # Track handles can change. A measured bottom must not become a loose
        # source just because its latest observation jittered out of a band.
        return all(self.rules.lateral(source-item["observed_ots_mm"]) > self.rules.side/2
                   for item in self.records.values())

    def require(self, move):
        if not self.eligible(move):
            raise ValueError("Red trial permits only one fixed bottom-red transfer each to S2, S3 and S4")

    def check_depths(self, depths):
        if depths != {s:int(s in self.records) for s in self.targets}:
            raise ValueError("Red trial stopped. Observed bases differ from the recorded red placements.")

    def commit(self, move):
        self.require(move)
        self.committed[move["site"]] = deepcopy(move)
        self._save("COMMITTED")

    def _measurement(self, move, window, source):
        rows = list(window)
        stamps = [row["observed_at_s"] for row in rows]
        if (len(rows)!=7 or not all(map(math.isfinite,stamps))
                or any(a>=b for a,b in zip(stamps,stamps[1:]))):
            raise ValueError("Need seven ordered placement exposures")
        tracks = []
        target = self.targets[move["site"]]
        for row in rows:
            hits = []
            for t in row["tracks"]:
                if t["color"]!="red":
                    continue
                delta = np.asarray(t["xyz_mm"])-target
                if (self.rules.lateral(delta)<=self.rules.limit
                        and abs(delta@self.rules.normal)<=self.rules.height):
                    hits.append(t)
            if len(hits)!=1:
                raise ValueError("No unique measured bottom red for this placement")
            if any(math.dist(hits[0]["xyz_mm"],t["xyz_mm"]) > min(self.rules.planar,self.rules.height)
                   for t in tracks):
                raise ValueError("Red release observation is not stable")
            tracks.append(hits[0])
        return measurement(self.original,move,tracks,stamp=stamps[-1],source=source)

    def awaiting_review(self, move, window):
        """Preserve the pre-intervention observation. Never promote it to a receipt."""
        try:
            sample = self._measurement(move,window,"before_human_review")
        except (KeyError,ValueError,TypeError):
            sample = None
        self.before_review[move["site"]] = sample
        self._save("AWAITING_PLACEMENT")

    def record(self, move, window, *, source):
        site = move["site"]
        expected = self.reference if site=="S1" else self.committed.get(site)
        if (site in self.records or expected != move or not self._original_red(move)
                or (site=="S1") != (source=="checkpoint_confirmed")):
            raise ValueError("Red measurement does not match the pending transfer")
        row = self._measurement(move,window,source)
        # A manual correction is useful for task progress but cannot establish
        # where the robot originally released the cube.
        if site in self.before_review:
            initial = self.before_review[site]
            row["use_for_statistics"] = bool(initial and
                math.dist(row["observed_ots_mm"],initial["observed_ots_mm"])
                <= min(self.rules.planar,self.rules.height))
        else:
            row["use_for_statistics"] = True
        self.records[site] = row
        self._save("MEASURED")
        measured = self.before_review.get(site) or row
        x,y = measured["delta_qr_mm"]
        angle = "--" if measured["angle_deg"] is None else f"{measured['angle_deg']:.1f} deg"
        print(f"RED {site} | QR right {x:+.2f}, down {y:+.2f} mm | "
              f"offset {measured['planar_mm']:.2f} mm | {angle}" +
              ("" if row["use_for_statistics"] else " | corrected or unverified, excluded"),flush=True)

    def _samples(self):
        return [self.before_review.get(s) or row for s,row in self.records.items()
                if row["use_for_statistics"]]

    def _save(self, status):
        samples = self._samples()
        write_json(self.path,dict(status=status,checkpoint=self.source,records=self.records,
                   original_targets_ots_mm={s:v.tolist() for s,v in self.targets.items()},
                   committed=self.committed,before_review=self.before_review,
                   samples_used={r["site"]:r for r in samples},
                   statistics=summarize(samples),motion_authorized=False,
                   goal_confirmed=False),replace=status!="AWAITING_S1")

    def finish(self, success):
        complete = success and self.finished
        status = "RED_TRIAL_COMPLETE" if complete else "RED_TRIAL_INCOMPLETE"
        self._save(status)
        print(f"{status} | {len(self.records.keys() & set(self.sites))}/3 | {self.path}",flush=True)
        print(format_summary(self._samples()),flush=True)
        return 0 if complete else 2
