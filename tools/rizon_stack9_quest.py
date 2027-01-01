"""Quest operator for station01. The original Stack9 launcher owns every motion."""
import argparse
from contextlib import nullcontext
from datetime import datetime
from ipaddress import IPv4Address
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from holosync.quest_stack_operator import QuestOperator
from holosync.quest_stack_pose import DEFAULT_CONFIG, QuestStackPose
from holosync.quest_stack_preview import PREVIEW_CONFIG, PREVIEW_CUBES, PreviewPose, preview_layout
from holosync.stack9_operator import operator_session
from holosync.stack9_shared import Stack9Session
from tools import rizon_stack9 as stack9


HISTORICAL_S1 = ROOT / "artifacts/rgb_stack9/s1_witness"


def address(value):
    ip = IPv4Address(value)
    if ip.is_multicast or ip.is_unspecified or ip.is_reserved:
        raise argparse.ArgumentTypeError("Use the specific IPv4 address on the lab LAN")
    return str(ip)


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo",action="store_true",help="Rehearse operator prompts, no robot, OTS or fixed camera. Receives local Quest RGB-D.")
    mode.add_argument("--sensors",action="store_true",help="Inspect Quest RGB-D and OTS overlays. No robot.")
    mode.add_argument("--check",action="store_true",help="Three-camera preflight and Quest status. No robot.")
    mode.add_argument("--run",action="store_true",help="Supervised batch with local PC START. The headset is not a stop device.")
    parser.add_argument("--layout",choices=("between-tags","surveyed"),default="between-tags",
                        help="Use surveyed for the two-panel, single-QR station.")
    parser.add_argument("--bind",required=True,type=address,help="PC IPv4 on the dedicated headset LAN")
    parser.add_argument("--quest-host",required=True,type=address,help="Paired headset IPv4")
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--with-fixed",action="store_true",help="Also run the three RealSense cameras in --sensors, to measure agreement.")
    parser.add_argument("--show-markers",action="store_true",
                        help="Diagnostic only with --sensors. Show live cubes in preview, or registered sites otherwise.")
    parser.add_argument("--telemetry-port",type=int,default=42123)
    pose = parser.add_mutually_exclusive_group()
    pose.add_argument("--pose-config",type=Path,default=DEFAULT_CONFIG)
    pose.add_argument("--preview",action="store_true",
                      help="Only with --sensors. Use the selected provisional Quest mount and live cubes, no stack goals.")
    pose.add_argument("--panel-only",action="store_true",
                      help="Explicit non-spatial interface: paired task prompts and local RGB-D diagnostics only.")
    pose.add_argument("--candidate-overlay",action="store_true",
                      help="Show approximate task arrows with the selected Quest mount. Fixed cameras alone locate cubes.")
    parser.add_argument("--survey-layout",type=Path,
                        help="Only with --sensors --preview. Use a checked panel survey and preview its four sites.")
    parser.add_argument("--s1-session",type=Path,help="Historical witness for between-tags only")
    parser.add_argument("--resume-session",type=Path)
    parser.add_argument("--recheck-bases-from",type=Path,metavar="SESSION",
                        help="Replay verified placements and re-measure all 12 cubes at Home.")
    parser.add_argument("--nominal-stack",action="store_true",
                        help="Use the original S1-S4 commands for a fresh surveyed 12-cube task.")
    parser.add_argument("--collaboration-demo",action="store_true",
                        help="Surveyed task with three stopped human turns. Resume a cancelled turn with --resume-session.")
    parser.add_argument("--max-moves",type=int)
    parser.add_argument("--enable",action="store_true")
    parser.add_argument("--twin-preview", action="store_true",
                        help="Show the next simulated arm action or a blocked pose in Quest. Display only.")
    parser.add_argument("--record-quest", action="store_true",
                        help="Archive paired Quest RGB-D, exposure poses and operator events on this PC.")
    parser.add_argument("--demo-pause-after", type=int, metavar="N",
                        help="Invite a supervised rearrangement at stopped Home after N robot placements.")
    parser.add_argument("--collision-demo",action="store_true",
                        help="Preview measured interference at the stopped blue rearrangement, before replan.")
    parser.add_argument("--demo-obstacle", action="store_true",
                        help="Only for --check with --twin-preview. Show a simulated obstructed path.")
    parser.add_argument("--wait-seconds",type=float,default=25.)
    args = parser.parse_args(argv)
    if args.recheck_bases_from and (not args.collaboration_demo or args.resume_session):
        parser.error("--recheck-bases-from needs --collaboration-demo without --resume-session")
    if args.collision_demo and not (args.run and args.collaboration_demo and args.twin_preview):
        parser.error("--collision-demo requires --run --collaboration-demo --twin-preview")
    if args.collaboration_demo:
        if (args.layout!="surveyed" or not (args.check or args.run)
                or args.max_moves is not None
                or args.demo_pause_after is not None or args.demo_obstacle):
            parser.error("--collaboration-demo requires --layout surveyed --check or --run "
                         "without a move limit or other demo")
        args.nominal_stack = True
    if args.nominal_stack and (args.layout!="surveyed" or not (args.check or args.run)
                               or (args.resume_session is not None and not args.collaboration_demo)):
        parser.error("--nominal-stack requires surveyed --check or --run. Only a collaboration turn may resume.")
    if args.twin_preview and (not (args.run or args.check) or args.panel_only):
        parser.error("--twin-preview requires --run or --check and an OTS overlay")
    if args.demo_obstacle and not (args.check and args.twin_preview):
        parser.error("--demo-obstacle is restricted to --check --twin-preview")
    if args.demo_pause_after is not None and (not args.run or not 1 <= args.demo_pause_after <= 11
            or args.max_moves is not None and args.max_moves <= args.demo_pause_after):
        parser.error("--demo-pause-after requires --run, 1..11 and remaining robot steps")
    if not args.run and (args.enable or args.resume_session is not None or args.max_moves is not None):
        parser.error("--enable, --max-moves and --resume-session require --run")
    if args.with_fixed and not args.sensors:
        parser.error("--with-fixed requires --sensors")
    if args.preview and not args.sensors:
        parser.error("--preview is only for --sensors, never a motion or station check")
    if args.survey_layout is not None and not (args.preview and args.sensors):
        parser.error("--survey-layout requires --sensors --preview")
    if args.layout=="surveyed" and (args.demo or args.preview or args.s1_session is not None):
        parser.error("--layout surveyed cannot use a demo, preview or historical --s1-session")
    if args.panel_only and not (args.layout=="surveyed" and (args.run or args.check)):
        parser.error("--panel-only requires --layout surveyed and --check or --run")
    if args.candidate_overlay and not (args.layout=="surveyed" and (args.run or args.check)):
        parser.error("--candidate-overlay requires --layout surveyed and --check or --run")
    if args.show_markers and not args.sensors:
        parser.error("--show-markers requires --sensors")
    if not all(1<=p<=65535 for p in (args.port,args.telemetry_port)) or args.port==5001:
        parser.error("Invalid port or conflicting TCP ports")
    if args.max_moves is not None and args.max_moves<1:
        parser.error("--max-moves must be positive")
    if not 0<args.wait_seconds<float("inf"):
        parser.error("Invalid --wait-seconds")
    return args


def station_args(args):
    if not (args.run or args.check):
        raise ValueError("No fixed camera station in this mode")
    result = ["--run" if args.run else "--check","--digital-twin","--layout",args.layout,
              "--stack9-trial","--wait-seconds",str(args.wait_seconds)]
    if args.layout=="between-tags":
        result.extend(["--s1-session",str(args.s1_session or HISTORICAL_S1)])
    if args.nominal_stack:
        result.append("--nominal-stack")
    if args.collaboration_demo:
        result.append("--collaboration-demo")
    if getattr(args,"recheck_bases_from",None):
        result.extend(["--recheck-bases-from",str(args.recheck_bases_from)])
    if getattr(args,"collision_demo",False):
        result.append("--collision-demo")
    if args.run:
        result.extend(["--share-host",args.bind,"--share-port",str(args.port)])
        if args.enable:
            result.append("--enable")
        for flag, value in (("--resume-session",args.resume_session),("--max-moves",args.max_moves)):
            if value is not None:
                result.extend([flag,str(value)])
    return result


def panel_device_id(selection_path, layout):
    """Use the device identity recorded for this station, never its candidate pose."""
    from holosync.station_init import read_json
    selection = read_json(selection_path)
    if selection.get("kind") != "quest_sensor_preview" or selection.get("schema_version") != 1:
        raise ValueError("Expected a recorded Quest device selection")
    path = (selection_path.parent / selection["report"]).resolve()
    if (not path.is_relative_to(selection_path.parent.resolve()) or len(path.parents)<5
            or path.parents[3].name!="calibration_v2" or path.name!="calibration_report.json"):
        raise ValueError("Invalid Quest capture location")
    report = read_json(path)
    session = path.parents[4]
    capture = read_json(session/"session.json")
    device = report["device_id"]
    if (not isinstance(device,str) or not device or len(device)>64 or not device.isascii()
            or not device.isprintable() or path.parents[2].name!=device
            or path.parent.name!=selection["calibration_id"] or selection["calibration_id"]!=report["calibration_id"]
            or Path(report["session"]).resolve()!=session
            or list(read_json(session/"devices/index.json"))!=[device]
            or capture.get("kind")!="quest_stack_capture" or not capture.get("capture_finished_utc")
            or capture["station_id"]!=layout["station_id"]
            or capture["workcell_calibration_id"]!=layout["calibration_id"]
            or not report["ots_reference_id"]==capture["ots_reference_id"]==layout["world_reference_id"]):
        raise ValueError("Quest device record and selected station differ")
    return device


def rehearsal_context():
    """Four virtual columns for the prompt rehearsal, deliberately outside ots_world."""
    name = "quest_rehearsal_v1"
    layout = dict(frame=name,calibration_id=name,position_units="m",cube_side_m=.0295,
                  table_normal_xyz=[0.,1.,0.],layers_bottom_to_top=["red","green","blue"],
                  observation_tolerance_m=dict(planar=.010,height=.009),
                  sites=[dict(id=f"S{i+1}",surface_center_xyz=[.1*i,0.,0.]) for i in range(4)])
    # QuestOperator needs a basis even without a mount. Both virtual frames coincide.
    # No tracked pose, fixed observations, marker targets or station binding exist here.
    cfg = dict(world_reference=dict(calibration_id=name,transform_available=False,
                                    ots_from_workcell=dict(position=[0.,0.,0.],rotation=[0.,0.,0.,1.])),
               fusion=dict(quality_threshold=.55,fusion_radius_m=.014,scene_max_age_s=.75))
    return layout,cfg


def rehearsal(session, op):
    """Exercise the same prompt reader, evidence gate and operator panel, with no launcher."""
    from tools.stack9_takeover import prompt
    from tools.rizon_session import console_keys

    print("DEMO | Simulated S2 review. No physical action. Select DONE, then RESUME or RESUME ONE.",flush=True)
    move = dict(site="S2",layer=3,color="blue",object_id="demo-blue")
    levels = dict(S1=3,S2=2,S3=3,S4=3)
    session.update("HUMAN_TAKEOVER",depths=levels,reason="DEMO ONLY. Test DONE and RESUME. Do not move anything.")
    op.review({},dict(category="demo"))
    with console_keys(single_press=True) as key:
        result = prompt(key,"DONE",allow_all=True)
        if isinstance(result,tuple):
            question = session.ask(time.monotonic())
            op.review(dict(review_request=question),dict(category="final"))
            session.confirm(question,prompt(key,"DONE"))
        else:
            session.update("READY",move=move,depths=levels)
            op.ready(move)
            prompt(key,"RESUME")
            session.update("PROCESSING",move=move,depths=levels)
            time.sleep(2)
            session.update("VERIFYING",move=move)
            time.sleep(1)
            session.verified()
    print("DEMO COMPLETE | No robot session.",flush=True)
    time.sleep(2)
    return 0


def monitor(args, op, path, cfg):
    print("Read-only camera monitor | Ctrl+C to exit.", flush=True)
    source = (stack9.CameraFeed(cfg,op.layout,cohort_log=path/"camera-status.log",isolated=True)
              if args.with_fixed else nullcontext())
    with source as feed:
        while True:
            if feed is not None and feed.failure:
                raise RuntimeError(str(feed.failure))
            status = op.vision.status()
            last = op.evidence
            line = status["message"]
            if args.preview:
                line += " | OTS " + op.poses.diagnostic()
            if not status["active"]:
                line += " | "+status.get("reason","")[:96]
            if feed is not None:
                row = feed.scene.latest
                line += f" | fixed={len(row['tracks']) if row and feed.camera_alive() else '--'}"
                if last and status["active"] and status.get("sequence")==last["sequence"]:
                    errors = [i["residual_mm"] for i in last["observations"] if "residual_mm" in i]
                    line += f" | matched={len(errors)}"
                    if errors:
                        line += " | separation mm "+", ".join(f"{n:.1f}" for n in errors)
            print(line,flush=True)
            time.sleep(2)


def commissioning(args, op, cfg):
    path = ROOT/"artifacts/quest_stack9"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path.mkdir(parents=True)
    print("Quest log |",path,flush=True)
    op.show_markers = args.show_markers
    if args.preview:
        op.preview_fixed = args.with_fixed
        source = "Fixed cameras" if args.with_fixed else "Quest RGB-D"
        display = f"Up to {PREVIEW_CUBES} live cubes." if args.show_markers else "No task markers."
        if args.survey_layout is not None:
            display = "S1-S4 base layer." if args.show_markers else "No task markers."
            op.override = ("SENSORS","Survey preview | " + source,
                           f"Unverified mount. {display} No robot commands.")
        else:
            op.override = ("SENSORS","Preview only | " + source,
                           f"Unverified mount. {display} No stack goals or robot commands.")
        print("PREVIEW ONLY | rejected rotation fit |",op.poses.spec["calibration_id"],"|",source,flush=True)
    elif args.sensors:
        op.override = ("SENSORS","Quest RGB-D and OTS","Check the four site markers against the real table. No robot."
                       if args.show_markers else "Sensor check only. No task markers or robot commands.")
    with Stack9Session(path,op.layout,host=args.bind,port=args.port) as session:
        if args.demo:
            return rehearsal(session,op)
        if args.sensors:
            return monitor(args,op,path,cfg)
        op.override = ("PREFLIGHT","Fixed cameras and Quest",
                       "Checking surveyed sites and inventory. No robot." if args.layout=="surveyed" else
                       "Checking QR and fixed camera inventory. No robot.")
        code = stack9.main(station_args(args))
        result = "Station preflight passed" if code==0 else "Station preflight failed"
        if args.demo_obstacle and op.twin.demo_clip:
            op.twin.preflight = op.twin.demo_clip
            op.override = ("CHECK","Simulation | virtual obstacle",
                           "Orange cube is virtual. Red ring shows a predicted risk. No physical motion.")
            print(result, "| SIMULATION | Virtual obstruction for 15 s. No motion.",flush=True)
            time.sleep(15)
            return code
        if args.demo_obstacle:
            print("No verified virtual example. Showing actual check only.",flush=True)
        if args.twin_preview and op.twin and op.twin.preflight:
            op.override = ("CHECK", result, "Simulated candidate for 15 s. No robot. Keep cubes still.")
            print(result, "| Digital Twin for 15 s | No robot.", flush=True)
            time.sleep(15)
            op.check_target = None
            return code
        if code==0 and op.check_target:
            move = op.check_target
            label = f"{move['color'].upper()} -> {move['site']} L{move['layer']}"
            op.override = ("CHECK","Preview | "+label,
                           "Approximate arrow. Fixed snapshot for 15 s. No motion. Keep cubes still.")
            print(result,"| Approximate source arrow for 15 s |",label,"| No robot.",flush=True)
            time.sleep(15)
            op.check_target = None
            return code
        op.override = ("CHECK",result,"Fixed cameras only. Quest panel has no spatial markers." if args.panel_only
                       else "Fixed-camera preflight only. Review Quest quality separately on PC.")
        print(result,"|",op.vision.status()["message"],flush=True)
        time.sleep(2)
        return code


def main(argv=None):
    args = parse(argv)
    try:
        panel_id = None
        if args.demo:
            layout,cfg = rehearsal_context()
            binding = nullcontext()
            mode = "DEMO"
        elif args.preview:
            from tools.quest_stack_pose import active_workcell
            station = active_workcell()
            if args.survey_layout is not None:
                from holosync.quest_stack_preview import survey_preview
                layout = survey_preview(args.survey_layout,station)
                cfg = stack9.configuration(layout=layout,full_view=True,frontend_mode="rgb_multiview",
                                           rgb_resolution="1920x1080",parallel_depth=True)
            else:
                cfg = stack9.configuration(full_view=True,frontend_mode="rgb_multiview",
                                           rgb_resolution="1920x1080",parallel_depth=True)
                layout = preview_layout(station,cfg)
            binding = PreviewPose(PREVIEW_CONFIG,station)
            mode = "PREVIEW"
        else:
            layout = stack9.load_layout(stack9.LAYOUTS[args.layout])
            cfg = stack9.configuration(layout=layout,full_view=True,frontend_mode="rgb_multiview",
                                       rgb_resolution="1920x1080",parallel_depth=True)
            mode = "SENSORS" if args.sensors else "CHECK" if args.check else "LIVE"
            if args.candidate_overlay:
                from holosync.stack9_station_profile import survey_for
                survey_for(layout)
                stack9.check_camera_reference(cfg,layout)
                panel_id = panel_device_id(PREVIEW_CONFIG,layout)
                binding = PreviewPose(PREVIEW_CONFIG,layout)
                print("Quest | Approximate arrows only |",binding.spec["body_name"],
                      "ID",binding.spec["rigid_body_id"],"| fixed cameras locate cubes.",flush=True)
            elif args.panel_only:
                panel_id = panel_device_id(PREVIEW_CONFIG,layout)
                binding = nullcontext()
                print("Quest panel |",panel_id,"| fixed cameras only. No spatial markers. RGB-D local diagnostics.",flush=True)
            else:
                if not args.pose_config.is_file():
                    raise ValueError(f"Quest mount missing: {args.pose_config}. Run tools/quest_stack_pose.py calibrate first or use --demo.")
                binding = QuestStackPose(args.pose_config,layout)
        with binding as poses:
            # A candidate is for display/archiving only, never spatial input to the shared task.
            op = QuestOperator(layout,cfg,quest_host=args.quest_host,mode=mode,
                               poses=None if args.candidate_overlay else poses,
                               display_poses=poses if args.candidate_overlay else None,
                               telemetry_port=args.telemetry_port,panel_device_id=panel_id,
                               record_quest=args.record_quest)
            op.demo_pause_after = args.demo_pause_after
            if args.twin_preview:
                op.enable_twin_preview()
                op.twin.demo_requested = args.demo_obstacle
            with operator_session(op):
                if args.run:
                    return stack9.main(station_args(args))
                return commissioning(args,op,cfg)
    except (KeyboardInterrupt,EOFError):
        print("Quest session closed.")
        return 130
    except (ValueError,KeyError,OSError,RuntimeError) as exc:
        print("Quest Stack9 |",exc,file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
