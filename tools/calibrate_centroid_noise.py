"""Estimate a camera-level noise model from a separate stationary multi-view dwell.

Uses raw anonymous detections only. No OTS labels, no fused pose, no position
correction. Keep this calibration separate from the benchmark to be scored.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def fit(samples, sensors, radius_m, floor_mm, min_count=30):
    if len(sensors) < 3 or not np.isfinite(floor_mm) or floor_mm <= 0:
        raise ValueError("Need >=3 cameras and a positive uncertainty floor")
    if not np.isfinite(radius_m) or radius_m <= 0 or min_count < 2:
        raise ValueError("Invalid stationary grouping settings")
    # Group separately per view first. Do not depend on solver quality or support.
    groups = defaultdict(list)
    for sensor, stamp, item in samples:
        key = (sensor, item["color"])
        p = np.asarray(item["position"],float)
        if p.shape != (3,) or not np.isfinite(p).all() or sensor not in sensors:
            raise ValueError("Invalid position or sensor")
        near = [g for g in groups[key] if np.linalg.norm(p-g["mean"]) <= radius_m]
        if len(near) > 1 or (near and stamp in near[0]["samples"]):
            continue  # ambiguous or duplicate
        if not near:
            groups[key].append(dict(mean=p.copy(),samples={stamp:p}))
        else:
            g = near[0]
            g["samples"][stamp] = p
            g["mean"] += (p-g["mean"])/len(g["samples"])
    eligible = {k:[g for g in v if len(g["samples"])>=min_count] for k,v in groups.items()}
    matched = defaultdict(list)
    for (sensor,color), anchors in eligible.items():
        if sensor != sensors[0]:
            continue
        for anchor in anchors:
            candidates = [[g for g in eligible.get((s,color),[])
                           if np.linalg.norm(g["mean"]-anchor["mean"]) <= radius_m] for s in sensors]
            if any(len(c)!=1 for c in candidates):
                continue
            group = [c[0] for c in candidates]
            if any(sum(np.linalg.norm(a["mean"]-g["mean"])<=radius_m for a in anchors)!=1 for g in group):
                continue
            common = sorted(set.intersection(*(set(g["samples"]) for g in group)))
            if len(common) < min_count:
                continue
            arrays = [np.array([g["samples"][k] for k in common]) for g in group]
            for arr in arrays:
                h = max(1, len(arr)//3)
                if np.linalg.norm(arr[:h].mean(0)-arr[-h:].mean(0)) > radius_m/2:
                    raise ValueError("Position drift during calibration. Repeat with static targets.")
            center = np.median([arr.mean(0) for arr in arrays],axis=0)
            for s, arr in zip(sensors, arrays):
                matched[s].append((arr, arr.mean(0)-center))
    result = {}
    for sensor in sensors:
        pairs = matched[sensor]
        if not pairs:
            raise ValueError(f"No common stable observations for {sensor}")
        n = sum(len(arr) for arr,_ in pairs)
        scatter = sum((arr-arr.mean(0)).T @ (arr-arr.mean(0)) for arr,_ in pairs)/(n-len(pairs))
        # Keep systematic inter-camera disagreement separate from repeatability.
        cross = np.mean([np.outer(delta,delta) for _,delta in pairs],axis=0)
        cov = scatter + cross + np.eye(3)*(floor_mm/1000.)**2
        result[sensor]=dict(sample_count=n, targets=len(pairs), within_m2=scatter.tolist(),
                            cross_view_second_moment_m2=cross.tolist(), covariance_m2=cov.tolist())
    return result


def calibrate(path, floor_mm=1.):
    run = json.loads(path.read_text(encoding="utf8"))
    folder = path.with_suffix(".events")
    cfg = json.loads((folder/"config.json").read_text(encoding="utf8"))
    if (not run["valid_measurement"] or cfg["frame_id"] != "workcell_z_up"
            or cfg["frontend"]["mode"] != run["mode"]):
        raise ValueError("Expected a recorded valid workcell run")
    use = {e["cohort"] for e in run["research_outputs"] if run["start"] <= e["output_at_s"] < run["end"]}
    cams = {c["sensor_id"]:c for c in cfg["cameras"]}
    fields = ("serial","color_profile","depth_profile","T_workcell_camera")
    def samples():
        with (folder/"events.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                e=json.loads(line)
                if e["event"]!="camera_observations" or e["cohort"] not in use:
                    continue
                msg=e["message"]
                s=msg["sensor_id"]
                if e["source"]["serial"]!=cams[s]["serial"] or e["source"]["color_timestamp_domain"]!="global_time":
                    raise ValueError("Camera binding or timestamp mismatch")
                for item in msg["detections"]:
                    yield s,e["cohort"],item
    rows=fit(samples(),list(cams),cfg["fusion"]["fusion_radius_m"],floor_mm)
    for s,c in cams.items():
        rows[s].update({k:c[k] for k in fields})
    return dict(schema_version=1,frame_id=cfg["frame_id"],mode=run["mode"],cameras=rows,
                floor_mm=floor_mm,source_run=path.name,source_sha256=sha256(path.read_bytes()).hexdigest(),
                model="pooled within-target scatter + view disagreement second moment + isotropic variance floor",
                limits="Stationary local estimate. Shared bias and motion not identifiable. No OTS fit.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--floor-mm",type=float,default=1.)
    args=p.parse_args()
    out=calibrate(args.run,args.floor_mm)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(out,f,indent=2,allow_nan=False)
    for s,r in out["cameras"].items():
        print(s,r["targets"],r["sample_count"],"sigma XYZ mm",np.round(1000*np.sqrt(np.diag(r["covariance_m2"])),3))
