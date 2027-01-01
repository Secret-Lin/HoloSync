"""Inspect the station01 RGB tower layout or observe it with the fixed RGB-D cameras."""
import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from holosync.rgb_stack9 import COLORS, SHORT, assess_snapshot, load_layout


def _source(track):
    """Identify the measurement that reached fusion, independently of the capture settings."""
    evidence = track.get("triangulation")
    if evidence:
        return "rgb_multiview", evidence
    for view in track.get("camera_observations", {}).values():
        if view.get("measurement_source") == "single_rgbd":
            return "single_rgbd", view
    return None, {}


def _selection(track):
    """Show the actual winner, not whether the camera acquired depth."""
    kind, evidence = _source(track)
    decision = evidence.get("quality_decision")
    if not decision:
        return ""
    source = "RGB" if kind == "rgb_multiview" else "RGB-D"
    sensors = "+".join(track["sensors"])
    return f" {source}({sensors}) {decision['reason']} gamma={decision['gamma']:.2f}"


def _brief(report):
    missing = report["status"] in ("no_fresh_scene", "frame_mismatch")
    counts = " ".join(f"{SHORT[c]}={'?' if missing else report['counts'][c]}" for c in COLORS)
    sites = []
    for site in report["sites"]:
        levels = "/".join(SHORT[c] for c in site["levels"])
        if site["levels"] == list(COLORS) and not site["matched"]:
            levels += "!"
        sites.append(f"{site['id']} {levels}")
    return counts + " | " + "  ".join(sites) + (" | " + report["status"] if missing else "")


class TrackLog:
    """One row per fresh fusion cohort. The caller owns the text stream."""
    def __init__(self, stream, layout, frontend_mode):
        self.stream = stream
        self.layout = layout
        self.frontend_mode = frontend_mode
        self.last_capture = None

    def write(self, snapshot, report, now=None):
        stamp = snapshot.get("observed_at_s")
        if (report["status"] in ("no_fresh_scene", "frame_mismatch") or stamp is None
                or (self.last_capture is not None and stamp <= self.last_capture)):
            return False
        if now is None:
            now = time.monotonic()
        by_id = {t["object_id"]: t for t in snapshot["tracks"]}
        def detailed(item):
            track = by_id[item["object_id"]]
            source, evidence = _source(track)
            if source is None and self.frontend_mode == "rgbd_supported":
                source = "rgbd_supported"
            details = dict(item, sensors=track.get("sensors", []), measurement_source=source,
                           quality=track.get("quality"), quality_decision=evidence.get("quality_decision"))
            for key in ("triangulation", "camera_observations", "fusion_backend",
                        "fusion_health", "position_covariance_m2"):
                if key in track:
                    details[key] = track[key]
            return details
        row = dict(report, tracks=[detailed(t) for t in report["tracks"]],
                   observed_at_s=stamp, shared_output_monotonic_s=now,
                   logged_at=datetime.now().astimezone().isoformat(), frame_id=self.layout["frame"],
                   calibration_id=self.layout["calibration_id"])
        if report.get("non_task_observations"):
            row["non_task_observations"] = [detailed(t) for t in report["non_task_observations"]]
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=self.stream)
        self.last_capture = stamp
        return True


def _watch(config, layout, folder, seconds):
    from holosync.stack9_camera import observe
    from holosync.stack9_observation_scope import ObservationScope
    scope = ObservationScope(layout)

    folder.mkdir(parents=True)
    with ((folder/"tracks.jsonl").open("x", encoding="utf8", buffering=1) as log,
          (folder/"camera-status.log").open("x", encoding="utf8", buffering=1) as status):
        print(f"Logs | {folder}", flush=True)
        logger = TrackLog(log, layout, config["frontend"]["mode"])
        last_line = None
        in_place = sys.stdout.isatty()

        def show(snapshot):
            nonlocal last_line
            now = time.monotonic()
            report = scope.apply(assess_snapshot(layout, snapshot))
            missing = report["status"] in ("no_fresh_scene", "frame_mismatch")
            if not missing and not logger.write(snapshot, report, now):
                return  # The heartbeat can repeat the last exposure.
            line = _brief(report)
            if report.get("obstacle_conflicts"):
                line += " | External obstacle, review required"
            if line != last_line:
                if in_place:
                    print("\r" + line.ljust(len(last_line or "")), end="", flush=True)
                else:
                    print(line, flush=True)
                if missing:
                    print(f"monotonic_s={now:.6f} {report['status']}", file=status)
                last_line = line

        try:
            asyncio.run(observe(config, show, duration=seconds, cohort_stream=status))
        except KeyboardInterrupt:
            pass
        finally:
            if in_place and last_line:
                print()


def main(argv=None):
    from holosync.stack9_camera import RGB_RESOLUTIONS, configuration
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sites", "watch"))
    parser.add_argument("--layout", type=Path, default=ROOT/"configs/rgb_stack9.station01.json")
    parser.add_argument("--seconds", type=float, help="Camera observation duration (default: until Ctrl+C)")
    parser.add_argument("--show-tracks", action="store_true", help="Compatibility flag. watch always saves details to tracks.jsonl")
    parser.add_argument("--parallel-depth", action="store_true",
                        help="Compare same-frame RGB-D and multiview RGB by quality and uncertainty")
    parser.add_argument("--rgb-resolution", choices=RGB_RESOLUTIONS, help="Native resolution for RGB watch (default: 848x480)")
    parser.add_argument("--frontend", choices=("rgb_multiview", "rgbd_supported"), default="rgb_multiview",
                        help="Synchronized color-ray intersections (default) or legacy per-camera RGB-D")
    args = parser.parse_args(argv)
    if args.seconds is not None and (args.mode != "watch" or not 0 < args.seconds < float("inf")):
        parser.error("--seconds requires watch and a positive finite duration")
    if args.show_tracks and args.mode != "watch":
        parser.error("--show-tracks requires watch")
    if args.rgb_resolution and (args.mode != "watch" or args.frontend != "rgb_multiview"):
        parser.error("--rgb-resolution requires watch and the rgb_multiview frontend")
    if args.parallel_depth and (args.mode != "watch" or args.frontend != "rgb_multiview"):
        parser.error("--parallel-depth requires watch and the rgb_multiview frontend")
    layout = load_layout(args.layout)
    if args.mode == "sites":
        normal = np.array(layout["table_normal_xyz"])
        print("Task goal sites | OTS/world XYZ mm | surface and planned cube centers from bottom to top", flush=True)
        for site in layout["sites"]:
            surface = 1000. * np.array(site["surface_center_xyz"])
            centers = [surface + normal * (i + .5) * 1000. * layout["cube_side_m"] for i in range(3)]
            print(site["id"], " ".join(f"{name}={np.round(p, 1).tolist()}"
                                       for name, p in zip(("surface", "R", "G", "B"), [surface, *centers])))
        return
    config = configuration(frontend_mode=args.frontend, rgb_resolution=args.rgb_resolution, layout=layout,
                           parallel_depth=args.parallel_depth)
    if config["world_reference"]["calibration_id"] != layout["calibration_id"]:
        parser.error("Camera calibration and stack layout reference differ")
    if not np.isclose(config["cube_size_m"], layout["cube_side_m"], atol=1e-9, rtol=0):
        parser.error("Camera detection and stack layout cube sizes differ")
    folder = ROOT / "artifacts/rgb_stack9" / ("watch_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    _watch(config, layout, folder, args.seconds)


if __name__ == "__main__":
    main()
