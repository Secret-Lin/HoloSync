"""Single-process real-camera + HoloSync service. No robot control SDK."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
from datetime import datetime
import json
import hashlib
import importlib.metadata
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from websockets.asyncio.server import serve
from holosync.color_sort_hardware import (HardwareCollaborationServer, JsonlRecorder,
    camera_loop, list_realsense_devices, validate_config)


async def run(config, host, port, output, duration=None, *, station_status=None):
    recorder = JsonlRecorder(output, config)
    source_paths = ["holosync/color_sort_hardware.py", "holosync/color_sort.py", "holosync/color_sort_rgb.py",
                    "holosync/cube_depth.py", "holosync/cube_rgb_tabletop.py","holosync/cube_rgbd_robust.py",
                    "holosync/server.py", "tools/run_color_sort_hardware.py", "holosync/camera_worker.py",
                    "holosync/fast_projection.py", "holosync/fast_projection_native/project.cpp"]
    if config.get("fusion_backend", "research") == "research":
        source_paths.extend(["holosync/research_fusion.py", "holosync/research_workflow.py",
                             "holosync/pose_observation.py", "holosync/measurement_covariance.py"])
    manifest = {"schema_version": 1, "mode": "real_rgbd_observer_only", "hardware_validated": False,
                "configured_camera_count": len(config["cameras"]), "frame_id": config["frame_id"],
                "sources_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_paths},
                "packages": {name: importlib.metadata.version(name) for name in
                             ("numpy", "scipy", "pyrealsense2", "opencv-contrib-python-headless", "websockets")},
                "source_clock_semantics": "SDK global frame-time estimate mapped to same-host monotonic; not verified exposure synchronization"}
    manifest["frontend"] = config.get("frontend", {"mode":"rgbd_original"})
    manifest["fusion_backend"] = config.get("fusion_backend", "research")
    if manifest["frontend"].get("mode") == "rgb_tabletop":
        manifest["mode"] = "real_rgb_single_layer_observer_only"
    if station_status is not None:
        manifest["station_init"] = station_status
    (recorder.folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    service = HardwareCollaborationServer(config, recorder)
    recorder.write("session_started", session_id=service.color_sort.session_id,
                   frame_id=config["frame_id"], robot_mode="observer_only", hardware_validated=False)
    try:
        async with serve(service.handle, host, port, max_size=65536, max_queue=16,
                         ping_interval=10, ping_timeout=10):
            print(f"HoloSync + real RGB-D: ws://{host}:{port}", flush=True)
            print(f"Recording: {Path(output).resolve()}", flush=True)
            print(f"Color task session: {service.color_sort.session_id}", flush=True)
            print("Do not start the old start_server.ps1 at the same time.", flush=True)
            watcher = asyncio.create_task(service.watch_tasks())
            try:
                await camera_loop(service, config, recorder, stop_after_s=duration)
            finally:
                watcher.cancel()
                with suppress(asyncio.CancelledError):
                    await watcher
    finally:
        service.color_sort.poll()
        recorder.write("session_stopped", final_snapshot=service.world_snapshot())
        recorder.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    setup = parser.add_mutually_exclusive_group()
    setup.add_argument("--station", type=Path, help="Reusable laboratory manifest (default: configs/station.local.json)")
    setup.add_argument("--config", type=Path, help="Existing standalone camera/observer workflow with an explicit hardware config")
    parser.add_argument("--world", action="append", default=[], metavar="DEVICE_ID=WORLD_ID",
                        help="Verify current headset worlds for the full registered station; repeat for each configured headset")
    parser.add_argument("--host", default="127.0.0.1", help="Explicit private LAN address for headsets")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backend", choices=("research", "holosync"),
                        help="Override fusion_backend. Default is original FusionManager/iSAM2.")
    parser.add_argument("--research-platform-path", type=Path)
    parser.add_argument("--measurement-covariance", type=Path)
    parser.add_argument("--low-latency", action=argparse.BooleanOptionalAction, default=None,
                        help="Use isolated RGB-D camera processes and accelerated projection and detection")
    parser.add_argument("--process-hz", type=float, help="Override the rig's processing rate (0.5 to 30 Hz)")
    parser.add_argument("--pipelined", action=argparse.BooleanOptionalAction, default=None,
                        help="Overlap SDK reads with detection, using bounded queues")
    parser.add_argument("--duration", type=float, help="Optional capture duration in seconds")
    parser.add_argument("--list-devices", action="store_true", help="Inventory only; never starts streams")
    parser.add_argument("--check-config", action="store_true", help="Validate measured geometry and calibration without hardware")
    args = parser.parse_args(argv)
    if args.list_devices:
        print(json.dumps(list_realsense_devices(), indent=2, ensure_ascii=False))
        return
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("duration must be positive")
    status = None
    if args.config is None:
        from holosync.station_init import check_station, parse_worlds
        path = args.station or ROOT / "configs/station.local.json"
        if not path.is_file():
            parser.error(f"Missing station {path}. Start with tools/init_station.py --station \"{path}\" --create")
        worlds = parse_worlds(args.world)
        status = check_station(path, current_worlds=worlds)
        known_invalid = any(row["state"] == "action_required" for row in status["checks"])
        if not status["static_ready"] or known_invalid or (worlds and not status["ready"]):
            for row in status["checks"]:
                print(f"{row['component']} [{row['state']}]: {row['detail']}", file=sys.stderr)
            parser.error(f"Complete pending registrations with tools/init_station.py --station \"{path}\"")
        config_path = Path(status["hardware_config"])
        print("Reusing verified station registration files.", flush=True)
        if not status["ready"]:
            print("Headset session registration must match the live local world before spatial guidance.", flush=True)
    else:
        if args.world:
            parser.error("--world requires station mode")
        config_path = args.config
    if not config_path.is_file():
        parser.error(f"Missing {config_path}; provide measured station hardware geometry")
    raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if args.backend:
        raw["fusion_backend"] = args.backend
    if args.research_platform_path:
        raw["research_platform_path"] = str(args.research_platform_path.resolve())
    if args.measurement_covariance:
        raw["measurement_covariance"] = str(args.measurement_covariance.resolve())
    if args.process_hz is not None:
        raw.setdefault("acquisition", {})["process_hz"] = args.process_hz
    if args.low_latency is not None:
        raw.setdefault("acquisition", {})["low_latency"] = args.low_latency
    if args.pipelined is not None:
        raw.setdefault("acquisition", {})["pipelined"] = args.pipelined
    config = validate_config(raw, config_path.parent)
    if args.check_config:
        print(f"Configuration accepted: {len(config['cameras'])} cameras; frame={config['frame_id']}; observer-only robot")
        return
    output = args.output or ROOT / "artifacts/color_sort_hardware" / datetime.now().strftime("%Y%m%d_%H%M%S")
    asyncio.run(run(config, args.host, args.port, output, args.duration, station_status=status))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Hardware workflow stopped: {exc}", file=sys.stderr)
        raise SystemExit(2)
