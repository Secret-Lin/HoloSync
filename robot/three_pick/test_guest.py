"""Linux-only offline protocol tests. Never invoke launch.sh or a live binary."""
import json
import math
import queue
import subprocess
import threading
import time
import unittest


class PickGuest(unittest.TestCase):
    def persistent(self, *, enable=False, scenario=None):
        """The actual segmented protocol on one pipe and one fixture Device."""
        scene=scenario or ("enable-route-observe" if enable else "route-observe")
        argv=["./pick_fixture",scene,"--stack9-persistent"]+(["--enable"] if enable else [])
        proc=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        replies=queue.Queue()
        def read():
            for line in proc.stdout:
                replies.put(line.decode("ascii").strip())
            replies.put(None)
        reader=threading.Thread(target=read,daemon=True)
        reader.start()
        def close():
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=3)
            reader.join(timeout=1)
            proc.stdout.close()
            proc.stdin.close()
        self.addCleanup(close)
        def get():
            return replies.get(timeout=8)
        def send(line):
            proc.stdin.write((line+"\n").encode("ascii"))
            proc.stdin.flush()
        def segment(index,kind,actions,rc=0,moving="PONG",feedback=None,hold_review=False):
            send(f"BEGIN {index} {kind}")
            pending=iter(actions)
            rows=[]
            seq=0
            review_id=None
            verify_feedback=scene.startswith("route-task-recheck-") and kind=="station-task"
            last_id=0
            last_before=None
            stopped=False
            end=time.monotonic()+95
            while True:
                line=get()
                if line is None or time.monotonic()>end:
                    self.fail(f"Missing PK END at segment {index}: {rows[-12:]}")
                if line.startswith("PK END "):
                    self.assertEqual(line,f"PK END {index} {rc}",rows[-12:])
                    self.assertEqual(list(pending),[],rows[-12:])
                    return rows
                if not line.startswith(("PK STATE ","PK WRENCH ")):
                    rows.append(line)
                if line.startswith("PK REFERENCE ") and " q_rad=" in line:
                    review_id=dict(e.split("=",1) for e in line.split()[2:])["sample_seq"]
                if verify_feedback and line.startswith("PK WRENCH "):
                    sample=json.loads(line[len("PK WRENCH "):])
                    self.assertEqual(sample["sample_id"],last_id+1)
                    last_id=sample["sample_id"]
                    if sample["read_phase"]=="before_exchange":
                        last_before=(sample["seq"],sample["guest_ns"])
                if line.startswith("PK STATE ") and not stopped:
                    seq+=1
                    _,_,current,phase,*_=line.split()
                    self.assertEqual(current,str(seq))
                    if feedback is not None:
                        feedback.append(line.split())
                    if verify_feedback and phase in ("IDLE","ACTIVE"):
                        self.assertEqual(line.split()[11],"JQ")
                        self.assertEqual(last_before,(seq,int(line.split()[12])))
                    if kind=="station-open":
                        self.assertEqual(phase,"IDLE")
                        self.assertEqual(line.split()[11],"JQ")
                    if phase in ("ENABLING","WAIT_STABLE","SETTLING","STARTING"):
                        command="PONG"
                    elif hold_review and phase=="ACTIVE":
                        command="PONG"
                    elif phase=="MOVING":
                        command=moving
                    else:
                        command=next(pending,"STOP")
                    op,_,args=command.partition(" ")
                    if op=="ROUTE_STEP" and review_id is not None:
                        if not args:
                            args="ARM_OK "+review_id
                        elif args=="OMIT":
                            args=""
                        review_id=None
                    if op=="STOP":
                        send(op)
                        stopped=True
                    else:
                        try:
                            send(f"{op} {seq}"+(" "+args if args else ""))
                        except BrokenPipeError:
                            # An injected send/stop failure can close stdin while
                            # the final heartbeat is in transit. Drain stdout and
                            # still require the exact error receipt and PK END.
                            if rc not in (2,3) or phase!="MOVING" or op!="PONG":
                                raise
                            stopped=True
                            try:
                                proc.stdin.close()
                            except BrokenPipeError:
                                pass
        self.assertEqual(get(),"PK PERSISTENT STACK9_V18")
        return proc,send,get,segment

    def open_receipt(self,rows,count):
        writes=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ") and '"FIXTURE_OPEN_IO"' in r]
        self.assertEqual([(r["io_writes"],r["port"],r["high"]) for r in writes],
                         [(1,1,1),(2,8,0)][:count])
        reports=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ") and '"FIXTURE_ROUTE_IO"' in r]
        self.assertEqual([r["io_writes"] for r in reports],[count])
        self.assertFalse(any(r.startswith(("PK SWITCH ","PK RATE ")) for r in rows))

    def test_station_open_stopped_home_only_then_task(self):
        proc,send,get,segment=self.persistent(enable=True)
        home=segment(1,"station-start-open",["ENABLE","VERIFY_HOME"]+["PONG"]*7)
        self.assertIn("PK FEATURE STATION_START_V2",home)
        self.assertEqual(home[-1],"PK STOP_CONFIRMED")
        self.open_receipt(home,0)
        wait=["PONG"]*16
        opened=segment(2,"station-open",["PONG"]*11+["HOME_POWER"]+wait+["HOME_OPEN"]+wait)
        self.assertEqual(opened[-1],"PK STOP_CONFIRMED")
        self.assertIn("PK FEATURE STATION_OPEN_V1",opened)
        self.assertIn("PK READY HOME_V2",opened)
        self.assertEqual([r for r in opened if r.startswith("PK HOME_TCP ")],
                         [r for r in home if r.startswith("PK HOME_TCP ")])
        self.assertEqual([r.split()[-1] for r in opened if r.startswith("PK DONE ")],
                         ["HOME_POWER","HOME_OPEN"])
        self.open_receipt(opened,2)
        # Waiting for vision at the start of the first task is still a clean
        # handoff. Its IDLE state must not replay either Home output.
        hold=segment(3,"station-task",["SMOOTH","ROUTE_STEP"]+["PONG"]*9+["JOIN_WORK"])
        self.assertEqual(hold[-1],"PK STOP_CONFIRMED")
        self.assertIn("io_writes=2 "," ".join(hold))
        send("QUIT")
        self.assertEqual(get(),"PK BYE")
        self.assertEqual(proc.wait(timeout=2),0)

    def test_station_open_not_implicitly_authorized_or_skippable(self):
        for first,bad in (("station-start","station-open"),("station-start-open","station-task"),
                          ("station-start-open","work-entry")):
            with self.subTest(first=first,bad=bad):
                proc,send,get,segment=self.persistent()
                home=segment(1,first,["VERIFY_HOME"]+["PONG"]*7)
                self.assertEqual(home[-1],"PK STOP_CONFIRMED")
                self.open_receipt(home,0)
                send(f"BEGIN 2 {bad}")
                self.assertEqual(get(),"PK ERROR unexpected_segment")
                self.assertEqual(get(),"PK NOT_STARTED")
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def test_station_open_order_settling_and_interruption(self):
        stable=["PONG"]*11
        powered=stable+["HOME_POWER"]
        ready=powered+["PONG"]*16
        for actions,count in ((["HOME_POWER"],0), (stable+["HOME_OPEN"],0),
                              (stable+["CLOSE"],0), (stable+["SMOOTH"],0),
                              (powered,1), (powered+["HOME_OPEN"],1),
                              (ready+["HOME_POWER"],1), (ready+["HOME_OPEN"],2),
                              (ready+["HOME_OPEN"]+["PONG"]*16+["HOME_OPEN"],2)):
            with self.subTest(command=actions[-1],length=len(actions)):
                proc,_,get,segment=self.persistent()
                home=segment(1,"station-start-open",["VERIFY_HOME"]+["PONG"]*7)
                self.assertEqual(home[-1],"PK STOP_CONFIRMED")
                self.open_receipt(home,0)
                rows=segment(2,"station-open",actions,rc=2)
                self.open_receipt(rows,count)
                self.assertEqual([r.split()[-1] for r in rows if r.startswith("PK DONE ")],
                                 ["HOME_POWER","HOME_OPEN"][:count])
                self.assertTrue(any(r.startswith("PK ERROR ") for r in rows))
                self.assertEqual(rows[-1],"PK STOP_UNCONFIRMED" if count else "PK NOT_STARTED")
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def test_station_open_pose_loss_or_io_error_never_retries(self):
        for scenario in ("drift","failed"):
            with self.subTest(scenario=scenario):
                proc,_,get,segment=self.persistent(scenario="route-task-home-open-"+scenario)
                home=segment(1,"station-start-open",["VERIFY_HOME"]+["PONG"]*7)
                self.assertEqual(home[-1],"PK STOP_CONFIRMED")
                actions=["PONG"]*11+["HOME_POWER"]
                if scenario=="failed":
                    actions+=["PONG"]*16+["HOME_OPEN"]
                rows=segment(2,"station-open",actions,rc=2)
                self.open_receipt(rows,1)
                # Drift on the immediate post-write read invalidates even
                # HOME_POWER. A second-write error retains only its first ACK.
                self.assertEqual([r.split()[-1] for r in rows if r.startswith("PK DONE ")],
                                 [] if scenario=="drift" else ["HOME_POWER"])
                self.assertEqual(rows[-1],"PK STOP_UNCONFIRMED")
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def test_persistent_station_round_trip_with_idle_review(self):
        proc,send,get,segment=self.persistent(enable=True)
        def check(n,kind,actions):
            rows=segment(n,kind,actions)
            self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
            self.assertEqual(rows.count("PK READY HOME_V2"),1)
            self.assertFalse(any(r.startswith("PK ERROR ") for r in rows))
            acks=[r.split()[3] for r in rows if r.startswith("PK DONE ")]
            self.assertEqual(acks,["START" if a=="SMOOTH" else a.split()[0]
                                   for a in actions if a!="PONG"])
            return rows
        home=check(1,"station-home",["ENABLE","VERIFY_HOME"])
        self.assertIn("PK FEATURE STATION_HOME_V2",home)
        route=["SMOOTH"]+["ROUTE_STEP"]*2
        entry=check(2,"work-entry",route)
        self.assertIn("PK FEATURE WORK_ENTRY_V2",entry)
        self.assertIn("io_writes=0"," ".join(entry))
        hold=check(3,"camera-stack-batch",["PONG"]*3)
        self.assertNotIn("PK SWITCH"," ".join(hold))
        self.assertFalse(any(r.startswith("PK FIXTURE_ROUTE") for r in hold))
        # Match the live stack dispatch: all 12 phases followed by a new
        # stopped handoff. Short, nonzero test segments near the work pose.
        x,y,z=.6984051861958523,-.04069468507627347,.160
        def xyz(op,dx=0,dz=0):
            return f"STACK_{op} {x+dx:.12f} {y:.12f} {z+dz:.12f}"
        wait=["PONG"]*16
        transfer=(["START","POWER"]+wait+["OPEN"]+wait+
                  [xyz("UP"),xyz("ACROSS",.003),xyz("DOWN",.003,-.003),"CLOSE"]+wait+
                  [xyz("UP",.003),xyz("ACROSS",.006),xyz("DOWN",.006,-.003),"OPEN"]+wait+
                  [xyz("UP",.006),xyz("ACROSS")])
        work=check(4,"camera-stack-batch",transfer)
        self.assertIn("PK FEATURE CAMERA_STACK_BATCH_V9",work)
        self.assertIn("io_writes=4"," ".join(work))
        back=check(5,"station-home",route)
        self.assertIn("io_writes=4"," ".join(back))
        send("QUIT")
        self.assertEqual(get(),"PK BYE")
        self.assertEqual(proc.wait(timeout=2),0)

    def test_persistent_no_skipped_replayed_or_pipelined_segment(self):
        for bad in ("BEGIN 1 station-home","BEGIN 2 camera-stack-batch",
                    "BEGIN 3 work-entry","BEGIN 2 work-entry --enable",
                    "BEGIN 3 station-task","BEGIN 2 station-task --enable",
                    "BEGIN 2 work-entry\nSTART 1"):
            with self.subTest(frame=bad):
                proc,send,get,segment=self.persistent()
                rows=segment(1,"station-home",["VERIFY_HOME"])
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                send(bad)
                self.assertRegex(get(),"^PK ERROR (unexpected_segment|pipelined_segment)$")
                self.assertEqual(get(),"PK NOT_STARTED")
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def test_station_task_s2_red_one_switch_and_one_stop(self):
        self.check_s2_task(False)

    def test_station_task_s2_fault_stops_even_when_reread_recovers(self):
        self.check_s2_task(True)

    def test_station_task_readiness_at_switch_and_action_boundary(self):
        for scene,count in (("switch",0),("boundary",1)):
            with self.subTest(scene=scene):
                proc,_,get,segment=self.persistent(scenario="route-task-"+scene+"-not-ready")
                segment(1,"station-start",["VERIFY_HOME"])
                actions=["SMOOTH","ROUTE_STEP"]+["PONG"]*9+["JOIN_WORK"] if count else ["SMOOTH"]
                rows=segment(2,"station-task",actions,rc=2)
                self.assertIn("PK ERROR not_operational",rows)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                self.assertIn("io_writes=0 "," ".join(rows))
                completed=[r.split()[3] for r in rows if r.startswith("PK DONE ")]
                self.assertEqual(completed,["START","ROUTE_STEP","JOIN_WORK"] if count else [])
                hit,=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ") and
                      "CONTROLLER_NOT_OPERATIONAL" in r]
                self.assertIs(hit["guard"]["operational"],False)
                self.assertIsNone(hit["motion_op"])
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def task_traverse(self,target="0.642404509007 0.036719054306 0.145581042610"):
        return (["SMOOTH","ROUTE_STEP"]+["PONG"]*9+["JOIN_WORK","POWER"]+["PONG"]*16+
                ["OPEN"]+["PONG"]*16+
                ["STACK_UP 0.315493611535 -0.291990488534 0.160000000000","STACK_ACROSS "+target])

    def test_station_task_recheck_release_s4(self):
        # pick_20261218_165337_669440: first red -> S4, failed at OPEN+6.
        # The final withdrawal and return were never issued on hardware.
        proc,send,get,segment=self.persistent(scenario="route-task-recheck-release")
        segment(1,"station-start",["VERIFY_HOME"])
        source="0.417413853074 0.062940801749 0.144698742948"
        low="0.417944642133 0.063474322995 0.025201112100"
        dest="0.519484144795 0.246035885590 0.145969587486"
        target="0.520014933854 0.246569406836 0.026471956638"
        home="0.315493611535 -0.291990488534 0.160000000000"
        wait=["PONG"]*16
        actions=(self.task_traverse(source)+["STACK_DOWN "+low,"CLOSE"]+wait+
                 ["STACK_UP "+source,"STACK_ACROSS "+dest,"STACK_DOWN "+target,"OPEN"]+wait+
                 ["STACK_UP "+dest,"STACK_ACROSS "+home]+["PONG"]*9+["JOIN_HOME","ROUTE_STEP"])
        rows=segment(2,"station-task",actions)
        self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
        done=[(int(r.split()[2]),r.split()[3]) for r in rows if r.startswith("PK DONE ")]
        self.assertEqual([op for _,op in done],
                         ["START" if a=="SMOOTH" else a.split()[0] for a in actions if a!="PONG"])
        self.assertEqual(sum(r.startswith("PK SWITCH ") for r in rows),1)
        self.assertIn("io_writes=4 "," ".join(rows))
        event,=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ") and "STACK9_READY_RECHECK" in r]
        self.assertEqual(event["seq"],max(seq for seq,op in done if op=="OPEN")+6)
        self.assertEqual(event["read_phase"],"after_exchange")
        self.assertEqual(event["last_started_action_index"],9)
        self.assertFalse(event["initial_operational"])
        self.assertTrue(event["recovered"])
        self.assertEqual(event["ready_samples"],3)
        elapsed=event["completed_guest_ns"]-event["guest_ns"]
        self.assertGreaterEqual(elapsed,15_000_000)
        self.assertLess(elapsed,40_000_000)
        send("QUIT")
        self.assertEqual(get(),"PK BYE")
        self.assertEqual(proc.wait(timeout=2),0)

    def test_station_task_recheck_before_and_after(self):
        for scene,phase in (("before","before_exchange"),("io","after_exchange")):
            with self.subTest(scene=scene):
                proc,send,get,segment=self.persistent(scenario="route-task-recheck-"+scene)
                segment(1,"station-start",["VERIFY_HOME"])
                # Request OPEN on the 17th heartbeat after POWER.
                actions=["SMOOTH","ROUTE_STEP"]+["PONG"]*9+["JOIN_WORK","POWER"]+["PONG"]*16+["OPEN"]
                rows=segment(2,"station-task",actions)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                self.assertIn("io_writes=2 "," ".join(rows))
                event,=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ") and "STACK9_READY_RECHECK" in r]
                self.assertEqual(event["read_phase"],phase)
                self.assertTrue(event["recovered"])
                self.assertEqual(event["ready_samples"],3)
                send("QUIT")
                self.assertEqual(get(),"PK BYE")
                self.assertEqual(proc.wait(timeout=2),0)

    def test_station_task_recheck_no_retry_after_abnormality(self):
        for scene,reason in (("persistent","not_operational"),("repeat","not_operational"),
                             ("again","not_operational"),("fault","fault"),("mode","unexpected_robot_mode"),
                             ("force","wrench_limit"),("speed","speed_limit"),("drift","unstable_task_boundary"),
                             ("timeout","handoff_recheck_timeout"),("stale","stale_reply"),("cancel",None)):
            with self.subTest(scene=scene):
                proc,_,get,segment=self.persistent(scenario="route-task-recheck-"+scene)
                segment(1,"station-start",["VERIFY_HOME"])
                actions=["SMOOTH","ROUTE_STEP"]+["PONG"]*9+["JOIN_WORK","POWER"]
                actions+=["PONG"]*16+["OPEN"] if scene in ("stale","cancel") else ["PONG"]
                rows=segment(2,"station-task",actions,rc=0 if scene=="cancel" else 2)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                if reason:
                    self.assertIn("PK ERROR "+reason,rows)
                self.assertIn("io_writes=1 "," ".join(rows))
                self.assertFalse(any(r.startswith("PK DONE ") and r.endswith(" OPEN") for r in rows))
                event,=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ") and "STACK9_READY_RECHECK" in r]
                self.assertEqual(event["recovered"],scene=="again")
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def test_station_task_mode_required_at_switch_and_action_boundary(self):
        for scene in ("switch","boundary"):
            with self.subTest(scene=scene):
                proc,_,get,segment=self.persistent(scenario="route-task-"+scene+"-mode")
                segment(1,"station-start",["VERIFY_HOME"])
                actions=["SMOOTH"]
                if scene=="boundary":
                    actions+=["ROUTE_STEP"]+["PONG"]*9+["JOIN_WORK"]
                rows=segment(2,"station-task",actions,rc=2)
                self.assertIn("PK ERROR unexpected_robot_mode",rows)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                self.assertIn("io_writes=0 "," ".join(rows))
                hit,=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ") and
                      "CONTROLLER_STATUS_ERROR" in r]
                self.assertEqual(hit["guard"]["mode"],"UNKNOWN")
                self.assertIs(hit["guard"]["fault"],False)
                self.assertIsNone(hit["motion_op"])
                self.assertEqual(hit["status"]["mode"],"NRT_CARTESIAN_MOTION_FORCE_BASE")
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def stop_diagnostic(self,rows):
        event,=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ") and
                "STOP_DIAGNOSTIC" in r]
        self.assertGreaterEqual(event["elapsed_ms"],0.)
        self.assertEqual(event["idle_streak"],0)
        return event

    def test_station_task_send_rejection_then_stop_error_preserves_both(self):
        proc,_,get,segment=self.persistent(scenario="route-task-send-error")
        segment(1,"station-start",["VERIFY_HOME"])
        rows=segment(2,"station-task",self.task_traverse(),rc=3)
        self.assertIn("PK ERROR fixture_send_mode_rejected",rows)
        self.assertFalse(any(r.startswith("PK DONE ") and r.endswith(" STACK_ACROSS") for r in rows))
        self.assertEqual(rows[-1],"PK STOP_UNCONFIRMED")
        event=self.stop_diagnostic(rows)
        self.assertEqual((event["outcome"],event["phase"]),("exception","stop"))
        self.assertEqual(event["exception_type"],"flexiv::ExecutionException")
        self.assertEqual(event["error"],'stop rejected: "unknown"\\mode\nfixture')
        self.assertGreaterEqual(event["stop_ms"],0.)
        self.assertLessEqual(event["stop_ms"],event["elapsed_ms"])
        self.assertIs(event["post_status"]["stopped"],False)
        self.assertIs(event["stop_returned"],False)
        self.assertEqual(event["polls"],0)
        self.assertIsNone(get())
        self.assertEqual(proc.wait(timeout=2),3)

    def test_station_task_entry_protections(self):
        for scene,reason in (("estop","estop_not_released"),
                             ("recovery","recovery"),("disconnect","disconnected")):
            with self.subTest(scene=scene):
                proc,_,get,segment=self.persistent(scenario="route-task-"+scene)
                segment(1,"station-start",["VERIFY_HOME"])
                rc=3 if scene=="disconnect" else 2
                rows=segment(2,"station-task",self.task_traverse(),rc=rc)
                self.assertIn("PK ERROR "+reason,rows)
                self.assertEqual(rows[-1],"PK STOP_UNCONFIRMED" if rc==3 else "PK STOP_CONFIRMED")
                self.assertEqual([r.split()[3] for r in rows if r.startswith("PK DONE ")],
                                 ["START","ROUTE_STEP","JOIN_WORK","POWER","OPEN","STACK_UP"])
                hit,=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ") and
                      "CONTROLLER_STATUS_ERROR" in r]
                self.assertEqual(hit["motion_op"],"STACK_ACROSS")
                self.assertIsNone(hit["guard"]["operational"])
                if scene=="disconnect":
                    event=self.stop_diagnostic(rows)
                    self.assertEqual((event["outcome"],event["phase"]),("disconnected","precheck"))
                    self.assertIs(event["stop_returned"],False)
                    self.assertEqual(event["polls"],0)
                    self.assertIsNone(event["stop_ms"])
                    self.assertIs(event["post_status"]["connected"],False)
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),rc)

    def test_station_task_tool_only_at_connection_start(self):
        for kind in ("transient","angle","persistent","arrival"):
            with self.subTest(kind=kind):
                proc,send,get,segment=self.persistent(scenario="route-task-tool-"+kind)
                start=segment(1,"station-start",["VERIFY_HOME"])
                self.assertEqual(sum("STATION_TOOL_VERIFIED" in r for r in start),1)
                rows=segment(2,"station-task",self.task_traverse("0.345493611535 -0.291990488534 0.160000000000"))
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                self.assertTrue(any(r.startswith("PK DONE ") and r.endswith(" STACK_ACROSS") for r in rows))
                self.assertFalse(any("STACK_TOOL_" in r or "STATION_TOOL_VERIFIED" in r or
                                     r.startswith("PK ERROR ") for r in rows))
                injection,=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ") and "FIXTURE_TOOL_SAMPLES" in r]
                self.assertGreaterEqual(injection["injections"],2 if kind in ("persistent","arrival") else 1)
                send("QUIT")
                self.assertEqual(get(),"PK BYE")
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),0)

    def test_station_task_wrong_startup_tool_blocks_motion(self):
        proc,_,get,segment=self.persistent(scenario="route-wrong-tool")
        rows=segment(1,"station-start",[],rc=2)
        self.assertIn("PK ERROR route_wrong_tool",rows)
        self.assertFalse(any(r.startswith(("PK DONE ","PK STATE ")) for r in rows))
        self.assertIsNone(get())
        self.assertEqual(proc.wait(timeout=2),2)

    def test_station_task_tool_sample_does_not_mask_force_limit(self):
        proc,_,get,segment=self.persistent(scenario="route-task-tool-force")
        segment(1,"station-start",["VERIFY_HOME"])
        rows=segment(2,"station-task",self.task_traverse("0.345493611535 -0.291990488534 0.160000000000"),rc=2)
        self.assertIn("PK ERROR wrench_limit",rows)
        self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
        self.assertIn("io_writes=2 "," ".join(rows))
        self.assertFalse(any(r.startswith("PK DONE ") and r.endswith(" STACK_ACROSS") for r in rows))
        self.assertIsNone(get())
        self.assertEqual(proc.wait(timeout=2),2)

    def test_station_task_transient_tilt_completes_all_three_translation_types(self):
        proc,send,get,segment=self.persistent(scenario="route-task-tilt")
        segment(1,"station-start",["VERIFY_HOME"])
        src="0.345493611535 -0.291990488534 0.160000000000"
        low="0.345493611535 -0.291990488534 0.134661367910"
        dest="0.349493611535 -0.291990488534 0.160000000000"
        dest_low="0.349493611535 -0.291990488534 0.134661367910"
        home="0.315493611535 -0.291990488534 0.160000000000"
        wait=["PONG"]*16
        actions=(self.task_traverse(src)+["STACK_DOWN "+low,"CLOSE"]+wait+
                 ["STACK_UP "+src,"STACK_ACROSS "+dest,"STACK_DOWN "+dest_low,"OPEN"]+wait+
                 ["STACK_UP "+dest,"STACK_ACROSS "+home]+["PONG"]*9+["JOIN_HOME","ROUTE_STEP"])
        rows=segment(2,"station-task",actions)
        self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
        self.assertIn("io_writes=4 "," ".join(rows))
        self.assertFalse(any("STACK_ORIENTATION_LIMIT" in r or r.startswith("PK ERROR ") for r in rows))
        done=[(int(r.split()[2]),r.split()[3]) for r in rows if r.startswith("PK DONE ")]
        self.assertEqual([kind for _,kind in done],
                         ["START" if a=="SMOOTH" else a.split()[0] for a in actions if a!="PONG"])
        crossings=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ") and
                   "STACK_ORIENTATION_TRANSIENT" in r]
        self.assertEqual([e["motion_seq"] for e in crossings],[done[i][0] for i in (6,7,9)])
        self.assertEqual([e["read_phase"] for e in crossings],
                         ["after_exchange","before_exchange","after_exchange"])
        for event in crossings:
            self.assertAlmostEqual(event["tcp_deg"],.83,places=4)
            self.assertAlmostEqual(event["nominal_error_deg"],1.01,places=4)
            self.assertEqual(event["limit_deg"],1.)
            self.assertEqual(event["over_limit_reads"],3)
            self.assertAlmostEqual(event["peak_command_error_deg"],.91,places=4)
            self.assertAlmostEqual(event["peak_nominal_error_deg"],1.09,places=4)
        # Short, unsplit return. The four high holds retain the measured
        # 0.18 deg lock. Only the last empty traverse removes it.
        traces=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ")]
        def rotation(event):
            return event["command_tcp_m_xyzw"][3:]
        locked,=[e["tcp_m_xyzw"][3:] for e in traces if e["event"]=="LOCKED"]
        high=[e for e in traces if e["event"]=="TASK_OVERHEAD"]
        self.assertEqual(len(high),4)
        self.assertTrue(all(math.dist(rotation(e),locked)<1.e-9 for e in high))
        self.assertFalse(any(e["event"]=="TASK_MIDPOINT" for e in traces))
        joined,=[e for e in traces if e["event"]=="JOIN_HOME"]
        nominal=[.4113519899581298,.911473835443835,.002097756193219379,.0007662099877919922]
        self.assertGreater(math.dist(locked,nominal),.001)
        self.assertLess(math.dist(rotation(joined),nominal),1.e-9)
        self.assertLess(math.dist(joined["tcp_m_xyzw"][3:],nominal),1.e-9)
        send("QUIT")
        self.assertEqual(get(),"PK BYE")
        self.assertEqual(proc.wait(timeout=2),0)

    def test_station_task_traverse_tilt_log_and_leg_envelope(self):
        for scene,reason,target in (("tilt-end","stack_home_orientation","0.345493611535 -0.291990488534 0.160000000000"),
                                    ("long","stack_segment_envelope","-.9 -.26 .1427")):
            with self.subTest(scene=scene):
                proc,_,get,segment=self.persistent(scenario="route-task-"+scene)
                segment(1,"station-start",["VERIFY_HOME"])
                actions=self.task_traverse(target) if target else self.task_traverse()
                rows=segment(2,"station-task",actions,rc=2)
                self.assertIn("PK ERROR "+reason,rows)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                self.assertFalse(any(r.startswith("PK DONE ") and r.endswith(" STACK_ACROSS") for r in rows))
                if scene=="tilt-end":
                    event,=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ") and
                            "STACK_ORIENTATION_LIMIT" in r]
                    self.assertIn("io_writes=2 "," ".join(rows))
                    self.assertLess(math.dist(event["tcp_m_xyzw"][:3],list(map(float,target.split()))),1.e-9)
                    self.assertEqual(event["reference_kind"],"sent")
                    self.assertAlmostEqual(event["tcp_deg"],.83,places=4)
                    self.assertAlmostEqual(event["nominal_error_deg"],1.01,places=4)
                    nominal=event["nominal_rotation_xyzw"]
                    target=list(map(float,next(r.split()[2] for r in rows if r.startswith("PK HOME_TCP ")).split(",")))
                    self.assertEqual(nominal,target[3:])
                    dot=sum(x*y for x,y in zip(nominal,event["command_tcp_m_xyzw"][3:]))
                    self.assertAlmostEqual(math.degrees(2*math.acos(abs(dot))),.18,places=4)
                    self.assertEqual(event["limit_deg"],1.)
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def test_station_task_stopped_review_resume_then_next_task(self):
        proc,send,get,segment=self.persistent()
        segment(1,"station-start",["VERIFY_HOME"])
        steps=["ROUTE_STEP"]
        settle=["PONG"]*9
        enter=["SMOOTH"]+steps+settle+["JOIN_WORK"]
        # A simulated veto at the empty observation Home is a real stop.
        hold=segment(2,"station-task",enter)
        self.assertEqual(hold[-1],"PK STOP_CONFIRMED")
        self.assertIn("io_writes=0"," ".join(hold))
        x,y,z=.31549361153546696,-.2919904885344351,.160
        def xyz(op,dx=0,dz=0):
            return f"STACK_{op} {x+dx:.12f} {y:.12f} {z+dz:.12f}"
        wait=["PONG"]*16
        transfer=(["POWER"]+wait+["OPEN"]+wait+
                  [xyz("UP"),xyz("ACROSS",.003),xyz("DOWN",.003,-.003),"CLOSE"]+wait+
                  [xyz("UP",.003),xyz("ACROSS",.006),xyz("DOWN",.006,-.003),"OPEN"]+wait+
                  [xyz("UP",.006),xyz("ACROSS")]+settle+["JOIN_HOME"]+steps)
        resumed=segment(3,"station-resume",["SMOOTH","ROUTE_STEP"]+settle+["JOIN_WORK"]+transfer)
        self.assertIn("PK FEATURE STATION_RESUME_V2",resumed)
        self.assertEqual([r.split()[4] for r in resumed if r.startswith("PK ROUTE ")],
                         ["LOCK","LOCK"])
        self.assertIn("io_writes=4"," ".join(resumed))
        again=segment(4,"station-task",enter+transfer)
        self.assertIn("io_writes=8"," ".join(again))
        for rows in (hold,resumed,again):
            self.assertEqual(sum(r.startswith("PK SWITCH ") for r in rows),1)
            self.assertEqual(rows.count("PK STOP_CONFIRMED"),1)
        send("QUIT")
        self.assertEqual(get(),"PK BYE")
        self.assertEqual(proc.wait(timeout=2),0)

    def check_s2_task(self,inject_fault):
        # Recorded STACK endpoints from pick_20261216_214119_837393. The
        # return and S1 entry status windows are synthetic. Verify a real
        # fault independently of the readiness getter that is no longer polled.
        proc,send,get,segment=self.persistent(scenario="route-task-fault" if inject_fault else "route-task-monitor")
        home=segment(1,"station-start",["VERIFY_HOME"])
        self.assertEqual(home[-1],"PK STOP_CONFIRMED")
        self.assertFalse(any(r.startswith("PK SWITCH ") for r in home))
        def pose(line):
            return list(map(float,line.split()[-1].split(",")))
        park=pose(next(r for r in home if r.startswith("PK HOME_TCP ")))
        overhead="0.315493611535 -0.291990488534 0.160000000000"
        source_up="0.642404509007 0.036719054306 0.145581042610"
        source="0.642935298066 0.037252575552 0.026083411875"
        dest_up="0.639486564404 0.246534548461 0.146504845116"
        dest="0.640017353463 0.247068069706 0.027007214381"
        # The S2 contact point lies outside a single 600 mm ball around
        # Home. Its return to Home gets one statically verified midpoint.
        self.assertGreater(math.dist(park[:3],list(map(float,dest.split()))),.600)
        wait=["PONG"]*16
        settle=["PONG"]*9
        steps=["ROUTE_STEP"]
        transfer=(["POWER"]+wait+["OPEN"]+wait+
                  ["STACK_UP "+overhead,"STACK_ACROSS "+source_up,"STACK_DOWN "+source,"CLOSE"]+wait+
                  ["STACK_UP "+source_up,"STACK_ACROSS "+dest_up,"STACK_DOWN "+dest,"OPEN"]+wait+
                  ["STACK_UP "+dest_up,"STACK_ACROSS "+overhead])
        actions=["SMOOTH"]+steps+settle+["JOIN_WORK"]+transfer
        if not inject_fault:
            actions+=settle+["JOIN_HOME"]+steps
        rows=segment(2,"station-task",actions,rc=2 if inject_fault else 0)
        self.assertIn("PK FEATURE STATION_TASK_V2",rows)
        self.assertEqual(rows.count("PK READY HOME_V2"),1)
        self.assertEqual(sum(r.startswith("PK SWITCH ") for r in rows),1)
        self.assertEqual(sum(r.startswith("PK MODE_MS ") for r in rows),1)
        self.assertEqual(rows.count("PK STOP_CONFIRMED"),1)
        self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
        self.assertFalse(any("STOP_DIAGNOSTIC" in r for r in rows))
        stops=[r for r in rows if r.startswith("PK FIXTURE_ROUTE ")]
        self.assertEqual(len(stops),1)
        self.assertIn("io_writes=4 ",stops[0])
        self.assertEqual([r.split()[3] for r in rows if r.startswith("PK DONE ")],
                         ["START" if a=="SMOOTH" else a.split()[0]
                          for a in (actions[:-1] if inject_fault else actions) if a!="PONG"])
        route=[r for r in rows if r.startswith("PK ROUTE ")]
        if inject_fault:
            self.assertEqual(len(route),1)
            self.assertIn("PK ERROR fault",rows)
            traces=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ")]
            [failure]=[e for e in traces if e["event"]=="CONTROLLER_STATUS_ERROR"]
            self.assertIs(failure["guard"]["fault"],True)
            self.assertIsNone(failure["guard"]["operational"])
            self.assertIs(failure["status"]["fault"],False)
            self.assertIs(failure["status"]["operational"],True)
            self.assertEqual(failure["status"]["mode"],"NRT_CARTESIAN_MOTION_FORCE_BASE")
            self.assertEqual(failure["last_started_action_index"],11)
            self.assertEqual(failure["motion_op"],"STACK_ACROSS")
            self.assertEqual(failure["jaw_last_command"],"OPEN")
            self.assertIsNone(get())
            self.assertEqual(proc.wait(timeout=2),2)
            return
        counters,=[r for r in rows if r.startswith("PK FIXTURE_MONITOR ")]
        entry,back,readiness,modes=map(int,counters.split()[2:])
        self.assertGreater(entry,1)
        self.assertGreater(back,1)
        self.assertEqual(readiness,0)
        self.assertEqual(modes,0)
        self.assertFalse(any(r.startswith("PK ERROR ") for r in rows))
        self.assertEqual([r.split()[4] for r in route],["LOCK","LOCK"])
        work=pose(next(r for r in rows if r.startswith("PK HOME_TCP ")))
        self.assertLess(math.dist(work[:3],list(map(float,overhead.split()))),1e-9)
        self.assertEqual(work,park)
        self.assertEqual(pose(route[0]),work)
        self.assertEqual(pose(route[-1]),park)
        self.assertFalse(any("op=HOME_TURN " in r for r in rows))
        # The final measured pose is wxyz, unlike the xyzw PK HOME_TCP.
        final=list(map(float,stops[0].split(" tcp=")[1].split(",")))
        self.assertLess(math.dist(final[:3],park[:3]),1e-10)
        q=final[4:]+[final[3]]
        self.assertAlmostEqual(abs(sum(a*b for a,b in zip(q,park[3:]))),1.,places=9)
        translations=[r for r in self.rates("\n".join(rows)) if r["op"].startswith("STACK_")]
        self.assertTrue(all(r["clock"]=="guest_5ms" for r in translations))
        crossing=[r["seq"] for r in translations if r["op"]=="STACK_ACROSS"]
        self.assertEqual(len(crossing),4)
        self.assertEqual(crossing[-1],crossing[-2])
        self.assertEqual(len(set(crossing)),3)
        traces=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ")]
        overheads=[t for t in traces if t["event"]=="TASK_OVERHEAD"]
        self.assertEqual(len(overheads),4)
        for item,xyz in zip(overheads,(source_up,source_up,dest_up,dest_up)):
            self.assertLess(math.dist(item["tcp_m_xyzw"][:3],list(map(float,xyz.split()))),1e-9)
        mid,=[t for t in traces if t["event"]=="TASK_MIDPOINT"]
        self.assertLess(math.dist(mid["tcp_m_xyzw"][:3],[(x+y)*.5 for x,y in zip(
            park[:3],map(float,dest_up.split()))]),1e-9)
        self.assertAlmostEqual(max(float(r["peak_mm_s"]) for r in translations),80.)
        send("QUIT")
        self.assertEqual(get(),"PK BYE")
        self.assertEqual(proc.wait(timeout=2),0)

    def assert_task_rejected(self,commands,reason):
        proc,_,get,segment=self.persistent()
        home=segment(1,"station-home",["VERIFY_HOME"])
        self.assertEqual(home[-1],"PK STOP_CONFIRMED")
        rows=segment(2,"station-task",commands,rc=2)
        self.assertIn("PK ERROR "+reason,rows)
        self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
        self.assertEqual(sum(r.startswith("PK SWITCH ") for r in rows),1)
        stops=[r for r in rows if r.startswith("PK FIXTURE_ROUTE ")]
        self.assertEqual(len(stops),1)
        self.assertIn("io_writes=0 ",stops[0])
        self.assertFalse(any(r.endswith(" "+commands[-1]) and r.startswith("PK DONE ") for r in rows))
        self.assertIsNone(get())
        self.assertEqual(proc.wait(timeout=2),2)

    def test_station_task_no_skipping_work_or_shortcut_from_home(self):
        for op in ("JOIN_WORK","JOIN_HOME"):
            with self.subTest(op=op):
                self.assert_task_rejected(["SMOOTH"]+["PONG"]*9+[op],"task_boundary_unsafe")

    def test_station_task_no_join_without_stationary_window_after_lock(self):
        self.assert_task_rejected(["SMOOTH","ROUTE_STEP","JOIN_WORK"],"task_boundary_unsafe")

    def test_station_task_no_stack_next_while_active(self):
        self.assert_task_rejected(["SMOOTH","ROUTE_STEP"]+["PONG"]*9+
                                  ["JOIN_WORK","STACK_NEXT"],"station_return_required")

    def test_persistent_error_and_incomplete_stops_end_authority(self):
        for commands,reason in ((["POWER"],"route_only"),([],"PK NOT_STARTED")):
            with self.subTest(commands=commands):
                proc,_,get,segment=self.persistent()
                rows=segment(1,"station-home",commands,rc=2)
                self.assertIn(reason," ".join(rows))
                self.assertEqual(rows[-1],"PK NOT_STARTED")
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def test_persistent_disconnect_while_parked_cannot_restart(self):
        proc,_,get,segment=self.persistent()
        rows=segment(1,"station-home",["VERIFY_HOME"])
        self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
        proc.stdin.close()
        self.assertRegex(get(),"^PK ERROR persistent_(input_closed|eof)$")
        self.assertEqual(proc.wait(timeout=2),2)

    def test_persistent_station_start_151729_returns_to_home_once(self):
        # The original measured TCP was 7.207 mm and 0.9635 deg from work.
        # This run uses the simulated device and no recorded motion commands.
        start=[.6933348178863525,-.04040280357003212,.14037100970745087,
               .41125595805601023,.9114942006916875,-.002110463346357912,-.006511913184190864]
        self.check_measured_station_start("route-measured",start,.963457,enable=True,via_work=False)

    def test_persistent_station_start_from_legacy_park(self):
        # First START after switching to V3. The old parked attitude is real
        # work to correct once, not a valid VERIFY_HOME or a per-task turn.
        start=[.3155626654624939,-.29192107915878296,.12711511552333832,
               .47663993234389807,.8789818395889495,-.010846938141081902,-.009361864183701189]
        self.check_measured_station_start("route-park-turn-monitor",start,8.568348,enable=False,via_work=False)

    def test_persistent_station_start_keeps_locked_attitude_within_arrival_limit(self):
        for scene,kinds in (("route-high-offset",["ACROSS","LOCK"]),
                            ("route-high-residual",["ACROSS","TURN","LOCK"]),
                            ("route-low",["UP","ACROSS","LOCK"])):
            with self.subTest(scene=scene):
                proc,send,get,segment=self.persistent(scenario=scene)
                rows=segment(1,"station-start",["SMOOTH"]+["ROUTE_STEP"]*len(kinds))
                route=[r.split() for r in rows if r.startswith("PK ROUTE ")]
                self.assertEqual([r[4] for r in route],kinds)
                target=list(map(float,route[-1][5].split(",")))
                self.assertLess(math.dist(target[:3],[.31549361153546696,-.2919904885344351,.160]),1e-10)
                if scene=="route-high-offset":
                    # The locked attitude is 0.18 deg from nominal. LOCK
                    # verifies actual feedback, never commands a correction.
                    q=list(map(float,route[0][5].split(",")))[3:]
                    self.assertAlmostEqual(math.degrees(2*math.acos(abs(sum(
                        x*y for x,y in zip(q,target[3:]))))),.18,places=5)
                    stopped=next(r for r in rows if r.startswith("PK FIXTURE_ROUTE "))
                    tcp=list(map(float,stopped.split(" tcp=")[1].split(",")))
                    self.assertLess(math.dist(q,tcp[4:]+[tcp[3]]),1e-10)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                send("QUIT")
                self.assertEqual(get(),"PK BYE")
                self.assertEqual(proc.wait(timeout=2),0)

    def test_persistent_station_start_214334_via_work(self):
        start=[.6548309922218323,.1753915548324585,.1458730399608612,
               .4118013471722039,.9112658103261717,-.003367602432910157,.0017124986416488578]
        for enable in (False,True):
            with self.subTest(enable=enable):
                self.check_measured_station_start("route-measured-214334",start,.638131,
                                                  enable=enable,via_work=True)

    def test_persistent_v13_previous_and_higher_home(self):
        # The V12 observation point is now 17.34 mm below Home. Start with
        # no opening IO until V13 Home has been reached and verified. From
        # above Home preserve Z during the crossing, only then descend.
        for scene,kinds in (("route-previous-v12",["UP","LOCK"]),
                            ("route-above-v13",["ACROSS","DOWN","LOCK"])):
            with self.subTest(scene=scene):
                proc,send,get,segment=self.persistent(scenario=scene)
                rows=segment(1,"station-start-open",["SMOOTH","PONG"]+["ROUTE_STEP"]*len(kinds))
                steps=[r.split() for r in rows if r.startswith("PK ROUTE ")]
                self.assertEqual([r[4] for r in steps],kinds)
                poses=[list(map(float,r[5].split(","))) for r in steps]
                if kinds[0]=="ACROSS":
                    self.assertAlmostEqual(poses[0][2],.190,places=10)
                for p in poses[-2:]:
                    self.assertLess(math.dist(p[:3],[.31549361153546696,-.2919904885344351,.160]),1.e-10)
                self.assertIn("io_writes=0",next(r for r in rows if r.startswith("PK FIXTURE_ROUTE ")))
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                send("QUIT")
                self.assertEqual(get(),"PK BYE")
                self.assertEqual(proc.wait(timeout=2),0)

    def test_station_start_214334_rejects_overall_envelope(self):
        # Standalone --station-start still uses its original start. Only
        # the V9 persistent station-start gets measured per-leg references.
        rc,_,log=self.run_guest(["SMOOTH","ROUTE_STEP"],"route-measured-214334-over",station_start=True)
        self.assertEqual(rc,2,log[-900:])
        self.assertIn("PK ERROR entry_outside_overhead_envelope",log)
        self.assertNotIn("PK SWITCH ",log)
        self.assertNotIn("PK ROUTE ",log)
        self.assertTrue(log.endswith("PK NOT_STARTED"))

    def test_persistent_station_start_190300_long_s1(self):
        self.check_s1_entry("190300",[.699744701385498,.2472112774848938,.07724685221910477],
                            667.25971555081)

    def test_persistent_station_start_190242_long_s1(self):
        self.check_s1_entry("190242",[.6997442245483398,.24721409380435944,.07724644243717194],
                            667.26176760341)

    def check_s1_entry(self,stamp,start,home_distance_mm):
        # Protocol/trajectory replay only. This fixture never approves the
        # physical workstation clearance, which the Windows host checks first.
        proc,send,get,segment=self.persistent(scenario="route-measured-"+stamp)
        kinds=["UP","VIA_WORK","ACROSS","TURN","LOCK"]
        rows=segment(1,"station-start",["SMOOTH"]+["ROUTE_STEP"]*len(kinds))
        self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
        self.assertEqual(sum(r.startswith("PK SWITCH ") for r in rows),1)
        self.assertEqual([r.split()[3] for r in rows if r.startswith("PK DONE ")],
                         ["START"]+["ROUTE_STEP"]*len(kinds))
        self.assertIn("io_writes=0",next(r for r in rows if r.startswith("PK FIXTURE_ROUTE ")))
        route=[r.split() for r in rows if r.startswith("PK ROUTE ")]
        self.assertEqual([r[4] for r in route],kinds)
        poses=[list(map(float,r[5].split(","))) for r in route]
        home=[.31549361153546696,-.2919904885344351,.160]
        work=[.6984051861958523,-.04069468507627347,.160]
        high=home[:2]+[work[2]]
        self.assertAlmostEqual(1000*math.dist(start,home),home_distance_mm,places=6)
        for goal,xyz in zip(poses,[start[:2]+[work[2]],work,high,high,home]):
            self.assertLess(math.dist(goal[:3],xyz),1e-10)
        events=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ")]
        original,=[r for r in events if r["event"]=="ROUTE_PREFLIGHT"]
        self.assertLess(math.dist(original["tcp_m_xyzw"][:3],start),1e-10)
        self.assertLess(math.dist(original["flange_m_xyzw"][:3],
                                  [.700043261051178,.2468680590391159,.27724623680114746]),1e-10)
        anchors=[r for r in events if r["event"]=="ENTRY_ANCHOR"]
        self.assertEqual(len(anchors),len(kinds)-1)
        for i,(prev,now) in enumerate(zip([original]+anchors,anchors)):
            self.assertGreaterEqual(now["guest_ns"]-prev["guest_ns"],150_000_000)
            self.assertLess(math.dist(now["command_tcp_m_xyzw"],poses[i]),1e-9)
            self.assertLess(math.dist(now["tcp_m_xyzw"],poses[i]),1e-9)
            self.assertLessEqual(math.dist(prev["tcp_m_xyzw"][:3],poses[i][:3]),.550)
            self.assertLessEqual(math.dist(prev["flange_m_xyzw"][:3],now["flange_m_xyzw"][:3]),.600)
        for goal in poses[:3]:
            self.assertLess(math.dist(goal[3:],original["tcp_m_xyzw"][3:]),1e-9)
        self.assertLess(math.dist(poses[-1],poses[-2]),1e-9)
        send("QUIT")
        self.assertEqual(get(),"PK BYE")
        self.assertIsNone(get())
        self.assertEqual(proc.wait(timeout=2),0)

    def test_station_start_anchor_rejects_unstable_and_out_of_range_feedback(self):
        for suffix,reason,completed in (("unstable","unstable_task_boundary",0),
                                        ("tcp-over","measured_envelope",1),
                                        ("flange-over","measured_envelope",1)):
            with self.subTest(suffix=suffix):
                proc,_,get,segment=self.persistent(scenario="route-measured-190300-"+suffix)
                rows=segment(1,"station-start",["SMOOTH"]+["ROUTE_STEP"]*(completed+1),rc=2)
                self.assertIn("PK ERROR "+reason,rows)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                self.assertEqual(sum("ENTRY_ANCHOR" in r for r in rows),completed)
                self.assertEqual([r.split()[3] for r in rows if r.startswith("PK DONE ")],
                                 ["START"]+["ROUTE_STEP"]*completed)
                self.assertIn("io_writes=0",next(r for r in rows if r.startswith("PK FIXTURE_ROUTE ")))
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def test_measured_132118_route_declaration_and_near_30_degree_split(self):
        # Only the preflight packet exists. Model zero change through enable
        # and switching. Never send ARM_OK, ROUTE_STEP, or any gripper command.
        observed=[.28980547189712524,-.3121536076068878,.1065673828125,
                  .24421025913852223,.9696273247856013,-.00601705771571043,.012165335057437795]
        flange=[.28567492961883545,-.3086315393447876,.30649369955062866,*observed[3:]]
        joints=[-.31198233366012573,-.10661894083023071,-.24422504007816315,2.483793258666992,
                .03778283670544624,1.025349736213684,-.09672810137271881]
        def angle(a,b):
            dot=abs(sum(x*y for x,y in zip(a[3:],b[3:])))
            return math.degrees(2*math.acos(min(1.,dot/math.hypot(*a[3:])/math.hypot(*b[3:]))))
        for enable,tag,degrees,per_group in ((False,"",20.3693022389,4),(True,"",20.3693022389,4),
                                              (False,"-near30",29.9,6)):
            with self.subTest(enable=enable,angle=degrees):
                scene=("enable-" if enable else "")+"route-measured-132118"+tag
                proc,send,get,segment=self.persistent(enable=enable,scenario=scene)
                rows=segment(1,"station-start-open",(["ENABLE"] if enable else [])+["SMOOTH","PONG"])
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                self.assertEqual(any(r.startswith("PK ENABLE_STABLE ") for r in rows),enable)
                self.assertFalse(any(r.startswith(("PK ERROR ","PK RATE ")) or
                                     "FIXTURE_FIRST_SEND" in r for r in rows))
                stop,=[r for r in rows if r.startswith("PK FIXTURE_ROUTE ")]
                self.assertIn("sends=0 io_writes=0",stop)
                traces=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ")]
                locked,=[s for s in traces if s["event"]=="LOCKED"]
                start=locked["tcp_m_xyzw"]
                if not tag:
                    for name in ["ROUTE_PREFLIGHT","LOCKED"]+(["ROUTE_SETTLED"] if enable else []):
                        sample,=[s for s in traces if s["event"]==name]
                        for key,expected in (("tcp_m_xyzw",observed),("flange_m_xyzw",flange),("q_rad",joints)):
                            self.assertLess(math.dist(sample[key],expected),1e-10)
                target=list(map(float,next(r.split()[2] for r in rows if r.startswith("PK HOME_TCP ")).split(",")))
                self.assertAlmostEqual(angle(start,target),degrees,places=5)
                route=[r.split() for r in rows if r.startswith("PK ROUTE ")]
                self.assertEqual([r[4] for r in route],["UP","ACROSS"]+["TURN"]*(2*per_group)+["LOCK"])
                points=[list(map(float,r[5].split(","))) for r in route]
                self.assertLess(math.dist(points[0][:3],observed[:2]+[.160]),1e-10)
                self.assertTrue(all(angle(p,start)<1e-5 for p in points[:2]))
                self.assertTrue(all(math.dist(p[:3],target[:3])<1e-10 for p in points[1:]))
                mid=points[1+per_group]
                for begin,end in ((points[1],mid),(mid,target)):
                    self.assertAlmostEqual(angle(begin,end),degrees/2,places=5)
                    self.assertLessEqual(angle(begin,end),15.)
                for group in range(2):
                    i=1+group*per_group
                    for step in range(per_group):
                        turn=angle(points[i+step],points[i+step+1])
                        self.assertLessEqual(turn,2.95+1e-6)
                        self.assertAlmostEqual(turn,min(2.95,degrees/2-2.95*step),places=5)
                self.assertLess(angle(points[-2],target),1e-5)
                self.assertEqual(points[-1],target)
                send("QUIT")
                self.assertEqual(get(),"PK BYE")
                self.assertEqual(proc.wait(timeout=2),0)

    def test_measured_132118_rejects_over_30_or_wrong_entry(self):
        for tag,kind in (("-over30","station-start-open"),("","station-start")):
            with self.subTest(angle_control=tag,entry=kind):
                proc,_,get,segment=self.persistent(scenario="route-measured-132118"+tag)
                rows=segment(1,kind,[],rc=2)
                self.assertIn("PK ERROR entry_outside_overhead_envelope",rows)
                self.assertEqual(rows[-1],"PK NOT_STARTED")
                self.assertFalse(any(r.startswith(("PK RATE ","PK ROUTE ","PK SWITCH ","PK DONE ")) for r in rows))
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def test_reviewed_station_start_222945_keeps_one_authorization(self):
        start=[.2919491231441498,-.3186796009540558,.10962994396686554,
               .23939667642116547,.9707241058349609,-.011127840727567673,.016126537695527077]
        start[3:]=[v/math.hypot(*start[3:]) for v in start[3:]]
        self.check_measured_station_start("route-measured-222945",start,20.999967428,
                                          enable=True,via_work=False,reviewed=True)

    def check_settled_230151(self,shift):
        # Both starts must produce the same locked TCP and two turn groups.
        # The shift case has an intentionally different, synthetic pre-release pose.
        start=[.2905704081058502,-.31664595007896423,.10886217653751373,
               .2471199482679367,.9688371419906616,-.007260320708155632,.015282884240150452]
        flange=[.28536733984947205,-.31232088804244995,.3087479770183563,
                .24711667001247406,.9688379764556885,-.007261679042130709,.01528394129127264]
        for pose in (start,flange):
            pose[3:]=[v/math.hypot(*pose[3:]) for v in pose[3:]]
        scene="route-measured-230151"+("-shift" if shift else "")
        rows=self.check_measured_station_start(scene,start,20.0581618164,
                                               enable=shift,via_work=False,reviewed=True)
        traces=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ")]
        locked,=[s for s in traces if s["event"]=="LOCKED"]
        self.assertLess(math.dist(locked["flange_m_xyzw"],flange),1e-10)
        if shift:
            before,=[s["tcp_m_xyzw"] for s in traces if s["event"]=="ROUTE_PREFLIGHT"]
            self.assertAlmostEqual(1000*math.dist(before[:3],start[:3]),2.574113,places=5)
            dot=abs(sum(a*b for a,b in zip(before[3:],start[3:])))
            self.assertAlmostEqual(math.degrees(2*math.acos(dot)),.91773527,places=5)
            stable,=[i for i,r in enumerate(rows) if r.startswith("PK ENABLE_STABLE ")]
            switch,=[i for i,r in enumerate(rows) if r.startswith("PK SWITCH ")]
            self.assertLess(stable,switch)
            self.assertFalse(any(r.startswith(("PK REFERENCE ","PK ROUTE ","PK RATE ")) for r in rows[:stable]))

    def test_reviewed_station_start_230151_already_operational(self):
        self.check_settled_230151(False)

    def test_reviewed_station_start_230151_replanned_after_release(self):
        self.check_settled_230151(True)

    def test_reviewed_station_start_230151_rejects_crossed_joints_and_release_drift(self):
        # The independently checked pre-switch records still have to match.
        for suffix,actions,reason in (("cross",[],"entry_reviewed_joint_mismatch"),
                                      ("over",["ENABLE"],"enable_pose_shift"),
                                      ("drift",["ENABLE"],"enable_pose_shift")):
            with self.subTest(suffix=suffix):
                enable="ENABLE" in actions
                scene=("enable-" if enable else "")+"route-measured-230151-"+suffix
                proc,_,get,segment=self.persistent(enable=enable,scenario=scene)
                rows=segment(1,"station-start-open",actions,rc=2)
                self.assertIn("PK ERROR "+reason,rows)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED" if actions else "PK NOT_STARTED")
                self.assertFalse(any(r.startswith(("PK RATE ","PK ROUTE ","PK DONE ")) for r in rows))
                if actions:
                    stop,=[r for r in rows if r.startswith("PK FIXTURE_ROUTE ")]
                    self.assertIn("sends=0 io_writes=0",stop)
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def test_reviewed_station_start_222945_guarded_before_switch(self):
        envelope="entry_outside_overhead_envelope"
        joints="entry_reviewed_joint_mismatch"
        for suffix,kind,actions,reason in (
                ("","station-start",[],envelope),
                ("-position","station-start-open",[],envelope),
                ("-joints","station-start-open",[],joints),
                ("-release","station-start-open",["ENABLE"],joints)):
            with self.subTest(suffix=suffix):
                enable=suffix=="-release"
                scene=("enable-" if enable else "")+"route-measured-222945"+suffix
                proc,_,get,segment=self.persistent(enable=enable,scenario=scene)
                rows=segment(1,kind,actions,rc=2)
                self.assertIn("PK ERROR "+reason,rows)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED" if actions else "PK NOT_STARTED")
                self.assertFalse(any(r.startswith(("PK RATE ","PK ROUTE ","PK DONE ")) for r in rows))
                stops=[r for r in rows if r.startswith("PK FIXTURE_ROUTE ")]
                self.assertEqual(len(stops),int(bool(actions)))
                if actions:
                    self.assertIn("sends=0 io_writes=0",stops[0])
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def test_nrt_switch_stable_measured_joint_sample_waits_for_arm_review(self):
        # Post-switch q changes are synthetic. No ROUTE_STEP or gripper command
        # is authorized here. IDLE and ACTIVE use the real wire protocol.
        for suffix,axis,retained in (("230151-transient",4,False),("230151-switch",4,True),
                                     ("222945-switch",2,True),("232321",4,True)):
            with self.subTest(scenario=suffix):
                proc,send,get,segment=self.persistent(scenario="route-measured-"+suffix)
                states=[]
                rows=segment(1,"station-start-open",["SMOOTH"]+["PONG"]*4,feedback=states)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                self.assertFalse(any(r.startswith(("PK RATE ","PK ERROR ")) for r in rows))
                stop,=[r for r in rows if r.startswith("PK FIXTURE_ROUTE ")]
                self.assertIn("sends=0 io_writes=0",stop)
                phases=[s[3] for s in states]
                self.assertEqual(phases[-15:],["SETTLING"]*7+["STARTING"]*3+["ACTIVE"]*5)
                traces=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ")]
                samples=[s for s in traces if s["event"]=="SWITCH_SAMPLE"]
                self.assertGreaterEqual(len(samples),20)
                self.assertTrue(all(len(s["q_rad"])==7 for s in samples))
                locked,=[s for s in traces if s["event"]=="LOCKED"]
                ref,=[r for r in rows if r.startswith("PK REFERENCE ")]
                fields=dict(e.split("=",1) for e in ref.split()[2:])
                joints=list(map(float,fields["q_rad"].split(",")))
                self.assertLess(math.dist(joints,locked["q_rad"]),1e-10)
                self.assertLess(math.dist(joints,samples[-1]["q_rad"]),1e-10)
                initial=list(map(float,states[0][13:20]))
                self.assertAlmostEqual(math.degrees(samples[0]["q_rad"][axis]-initial[axis]),.251,places=6)
                self.assertAlmostEqual(math.degrees(joints[axis]-initial[axis]),.251 if retained else 0.,places=6)
                for state in states[-5:]:
                    self.assertEqual(state[11],"JQ")
                    self.assertLess(math.dist(list(map(float,state[13:20])),joints),1e-10)
                    self.assertLess(math.dist(list(map(float,state[20:27])),locked["tcp_m_xyzw"]),1e-10)
                if suffix=="230151-transient":
                    self.assertIn("WAIT_STABLE",phases)
                if suffix=="232321":
                    measured=[.29084640741348267,-.3166721761226654,.10863201320171356,
                              .24737632109471377,.9687714512042925,-.0076936208129368576,.015087719905973908]
                    self.assertLess(math.dist(locked["tcp_m_xyzw"],measured),1e-10)
                    lift=next(r.split() for r in rows if r.startswith("PK ROUTE "))
                    self.assertEqual(lift[4],"UP")
                    point=list(map(float,lift[5].split(",")))
                    self.assertLess(math.dist(point[:2]+point[3:],measured[:2]+measured[3:]),1e-10)
                send("QUIT")
                self.assertEqual(get(),"PK BYE")
                self.assertEqual(proc.wait(timeout=2),0)

    def test_nrt_134300_tenth_pair_drift_restarts_all_ten_before_first_send(self):
        # First 19 reads from pick_20261227_134300_775923. In the second case
        # delay the drift to the after-read, after STARTING was acknowledged.
        for scenario,enable,starting in (("enable-route-measured-134300",True,2),
                                         ("route-measured-134300-after",False,3)):
            with self.subTest(scenario=scenario):
                proc,send,get,segment=self.persistent(enable=enable,scenario=scenario)
                feedback=[]
                prefix=["ENABLE"] if enable else []
                rows=segment(1,"station-start-open",prefix+["SMOOTH","PONG","ROUTE_STEP"],
                             feedback=feedback)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                self.assertEqual([r.split()[3] for r in rows if r.startswith("PK DONE ")],
                                 prefix+["START","ROUTE_STEP"])
                self.assertEqual(sum(r.startswith("PK SWITCH ") for r in rows),1)
                phases=[s[3] for s in feedback]
                settling=phases[phases.index("SETTLING"):phases.index("ACTIVE")]
                self.assertEqual(settling,["SETTLING"]*7+["STARTING"]*starting+
                                 ["WAIT_STABLE"]+["SETTLING"]*7+["STARTING"]*3)
                traces=[json.loads(r[9:]) for r in rows if r.startswith("PK TRACE ")]
                samples=[s for s in traces if s["event"]=="SWITCH_SAMPLE"]
                self.assertEqual(len(samples),2*len(settling))
                for i,expected in ((0,-.25642),(2,.26041)):
                    self.assertLess(abs(math.degrees(samples[17]["q_rad"][i]-samples[0]["q_rad"][i])),.25)
                    self.assertAlmostEqual(math.degrees(samples[18 if enable else 19]["q_rad"][i]-
                                                        samples[0]["q_rad"][i]),expected,places=5)
                locked,=[s for s in traces if s["event"]=="LOCKED"]
                self.assertEqual(locked["seq"],samples[-1]["seq"])
                self.assertGreaterEqual(samples[-1]["guest_ns"]-samples[-20]["guest_ns"],250_000_000)
                for key in ("q_rad","tcp_m_xyzw","flange_m_xyzw"):
                    self.assertEqual(locked[key],samples[-1][key])
                ref,=[r for r in rows if r.startswith("PK REFERENCE ")]
                self.assertEqual(int(dict(e.split("=",1) for e in ref.split()[2:])["sample_seq"]),
                                 locked["seq"])
                sent,=[s for s in traces if s["event"]=="FIXTURE_FIRST_SEND"]
                self.assertGreater(sent["guest_ns"],locked["guest_ns"])
                self.assertEqual(sent["io_writes"],0)
                send("QUIT")
                self.assertEqual(get(),"PK BYE")
                self.assertEqual(proc.wait(timeout=2),0)

    def test_initial_up_tcp_xy_radius_at_and_below_six_mm(self):
        for suffix,rc in (("limit",2),("below",0)):
            with self.subTest(offset=suffix):
                proc,send,get,segment=self.persistent(scenario="route-measured-134300-xy-"+suffix)
                rows=segment(1,"station-start-open",["SMOOTH","PONG","ROUTE_STEP"],rc=rc)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                self.assertTrue(any("io_writes=0" in r for r in rows))
                if rc:
                    self.assertIn("PK ERROR home_up_tcp_xy_limit",rows)
                    self.assertTrue(any("HOME_UP_XY_LIMIT" in r for r in rows))
                    self.assertFalse(any(r.endswith(" ROUTE_STEP") for r in rows))
                    self.assertIsNone(get())
                else:
                    self.assertTrue(any(r.startswith("PK DONE ") and r.endswith(" ROUTE_STEP") for r in rows))
                    send("QUIT")
                    self.assertEqual(get(),"PK BYE")
                self.assertEqual(proc.wait(timeout=2),rc)

    def test_nrt_134300_retries_never_extend_deadline_or_mask_force_trip(self):
        for suffix,reason in (("repeat","route_settle_timeout"),("force","wrench_limit")):
            with self.subTest(suffix=suffix):
                proc,_,get,segment=self.persistent(scenario="route-measured-134300-"+suffix)
                feedback=[]
                rows=segment(1,"station-start-open",["SMOOTH"],rc=2,feedback=feedback)
                self.assertIn("PK ERROR "+reason,rows)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                self.assertTrue(any("sends=0 io_writes=0" in r for r in rows))
                self.assertFalse(any(r.startswith(("PK REFERENCE ","PK ROUTE ","PK RATE ")) for r in rows))
                phases=[s[3] for s in feedback]
                self.assertNotIn("ACTIVE",phases)
                self.assertIn("STARTING",phases)
                if suffix=="repeat":
                    self.assertGreaterEqual(phases.count("WAIT_STABLE"),2)
                else:
                    self.assertNotIn("WAIT_STABLE",phases)
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def test_station_start_requires_fresh_arm_review_before_first_command(self):
        for bad in ("ROUTE_STEP OMIT","ROUTE_STEP ARM_OK 1"):
            with self.subTest(bad=bad):
                proc,_,get,segment=self.persistent(scenario="route-measured-134300")
                rows=segment(1,"station-start-open",["SMOOTH","PONG",bad],rc=2)
                self.assertIn("PK ERROR missing_entry_review",rows)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                self.assertTrue(any("sends=0 io_writes=0" in r for r in rows))
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def test_nrt_switch_unstable_or_drifting_feedback_cannot_move(self):
        for suffix,reason in (("jitter","route_settle_timeout"),("busy","route_settle_timeout"),
                              ("review-drift","entry_review_drift")):
            with self.subTest(scenario=suffix):
                proc,_,get,segment=self.persistent(scenario="route-measured-230151-"+suffix)
                states=[]
                rows=segment(1,"station-start-open",["SMOOTH"],rc=2,feedback=states,hold_review=True)
                self.assertIn("PK ERROR "+reason,rows)
                self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
                stop,=[r for r in rows if r.startswith("PK FIXTURE_ROUTE ")]
                self.assertIn("sends=0 io_writes=0",stop)
                self.assertFalse(any(r.startswith("PK RATE ") for r in rows))
                phases=[s[3] for s in states]
                if suffix=="review-drift":
                    self.assertIn("ACTIVE",phases)
                else:
                    self.assertIn("WAIT_STABLE",phases)
                    self.assertNotIn("ACTIVE",phases)
                    self.assertFalse(any(r.startswith(("PK REFERENCE ","PK ROUTE ")) for r in rows))
                self.assertIsNone(get())
                self.assertEqual(proc.wait(timeout=2),2)

    def check_measured_station_start(self,scene,start,turn_deg,*,enable,via_work,reviewed=False):
        proc,send,get,segment=self.persistent(enable=enable,scenario=("enable-" if enable else "")+scene)
        groups=2 if reviewed else 1
        turns=groups*math.ceil(turn_deg/groups/2.95)
        kinds=["UP"]+(["VIA_WORK"] if via_work else [])+["ACROSS"]+["TURN"]*turns+["LOCK"]
        prefix=["ENABLE"] if enable else []
        rows=segment(1,"station-start-open" if reviewed else "station-start",
                     prefix+["SMOOTH"]+(["PONG"]*4 if reviewed else [])+["ROUTE_STEP"]*len(kinds))
        self.assertIn("PK FEATURE STATION_START_V2",rows)
        self.assertEqual(any(r.startswith("PK ENABLE_STABLE ") for r in rows),enable)
        self.assertEqual(rows[-1],"PK STOP_CONFIRMED")
        self.assertEqual([r.split()[3] for r in rows if r.startswith("PK DONE ")],
                         prefix+["START"]+["ROUTE_STEP"]*len(kinds))
        route=[r.split() for r in rows if r.startswith("PK ROUTE ")]
        self.assertEqual([r[2:5] for r in route],[[str(i+1),str(len(kinds)),k] for i,k in enumerate(kinds)])
        poses=[list(map(float,r[5].split(","))) for r in route]
        target=list(map(float,next(r.split()[2] for r in rows if r.startswith("PK HOME_TCP ")).split(",")))
        ref=next(r for r in rows if r.startswith("PK REFERENCE "))
        locked=list(map(float,next(s.split("=")[1] for s in ref.split() if s.startswith("tcp_m_xyzw=")).split(",")))
        self.assertLess(math.dist(locked,start),1e-10)
        def angle(a,b):
            q=abs(sum(x*y for x,y in zip(a[3:],b[3:])))
            return math.degrees(2*math.acos(min(1.,q/math.hypot(*a[3:])/math.hypot(*b[3:]))))
        self.assertAlmostEqual(angle(start,target),turn_deg,places=4)
        if via_work:
            self.assertAlmostEqual(1000*math.dist(start[:3],target[:3]),577.7503,places=4)
            self.assertLess(math.dist(poses[1][:3],[.6984051861958523,-.04069468507627347,.160]),1e-10)
        across=2 if via_work else 1
        self.assertLess(math.dist(poses[0][:3],start[:2]+[.160]),1e-10)
        self.assertLess(math.dist(poses[across][:3],[.31549361153546696,-.2919904885344351,.160]),1e-10)
        for prev,goal in zip([start]+poses,poses):
            self.assertLessEqual(math.dist(prev[:3],goal[:3]),.550)
            self.assertLessEqual(math.dist(start[:3],goal[:3]),.600)
        lines=[r["op"] for r in self.rates("\n".join(rows)) if r["op"].startswith("STACK_")]
        self.assertEqual(lines,["STACK_UP"]+["STACK_ACROSS"]*across)
        for p in poses[:across+1]:
            self.assertLess(angle(p,start),1e-5)
        if reviewed:
            self.assertEqual(sum("ENTRY_ANCHOR" in r for r in rows),len(kinds)-1)
            midpoint=poses[across+turns//2]
            for endpoint in (start,target):
                self.assertAlmostEqual(angle(midpoint,endpoint),turn_deg/2,places=4)
                self.assertLessEqual(angle(midpoint,endpoint),15.)
        for i in range(across+1,across+1+turns):
            self.assertEqual(poses[i][:3],poses[across][:3])
            end=midpoint if reviewed and i<=across+turns//2 else target
            self.assertAlmostEqual(angle(poses[i-1],poses[i]),min(2.95,angle(poses[i-1],end)),places=4)
        self.assertEqual(poses[-2][:3],target[:3])
        self.assertLess(angle(poses[-2],target),1e-5)
        self.assertEqual(poses[-1],target)
        final=next(r for r in rows if r.startswith("PK FIXTURE_ROUTE "))
        self.assertIn("io_writes=0",final)
        wxyz=list(map(float,final.split(" tcp=")[1].split(",")))
        self.assertLess(math.dist(wxyz[:3],target[:3]),1e-10)
        self.assertLess(angle(wxyz[:3]+wxyz[4:]+[wxyz[3]],target),1e-5)
        if scene=="route-park-turn-monitor":
            monitor,=[r for r in rows if r.startswith("PK FIXTURE_TURN_MONITOR ")]
            faults,modes=map(int,monitor.split()[2:])
            self.assertGreater(faults,1)
            self.assertEqual(modes,0)
        # No second operator entry once a batch is underway.
        send("BEGIN 2 station-start")
        self.assertEqual(get(),"PK ERROR unexpected_segment")
        self.assertEqual(get(),"PK NOT_STARTED")
        self.assertIsNone(get())
        self.assertEqual(proc.wait(timeout=2),2)
        return rows

    def run_guest(self, actions=(), scenario="normal", moving="PONG", *,
                  allow_enable=False, enabling="PONG", starting="PONG", cancel_switch=False,
                  inward=False, keyboard=False, home_first=False, park_only=False, park_via_home=False,
                  camera_stack=False, stack_batch=False, stack9_home=False, station_home=False, work_entry=False,
                  recover_home=False, station_start=False):
        routed = station_home or work_entry or recover_home or station_start
        argv = (["./pick_fixture", scenario] + (["--inward"] if inward else []) +
                (["--keyboard"] if keyboard else []) + (["--home-first"] if home_first else []) +
                (["--stack9-home"] if stack9_home else []) +
                (["--station-home"] if station_home else []) + (["--work-entry"] if work_entry else []) +
                (["--station-start"] if station_start else []) +
                (["--recover-home"] if recover_home else []) +
                (["--park-only"] if park_only else []) + (["--park-via-home"] if park_via_home else []) +
                (["--camera-stack"] if camera_stack else []) +
                (["--camera-stack-batch"] if stack_batch else []) +
                (["--enable"] if allow_enable else []))
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True, bufsize=1)
        lines = queue.Queue()

        def reader():
            for line in proc.stdout:
                lines.put(line.strip())
            lines.put(None)

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        pending, states, log = iter(actions), [], []
        outstanding = {}
        switch_seq = None
        checks = settle_checks = 0
        last_joint_ns = 0
        last_transition = None
        end = time.monotonic() + (95 if park_only or park_via_home or stack_batch or routed else
                                  70 if inward or keyboard or camera_stack or any(x in actions for x in ("CYCLE","CYCLE2","SMOOTH")) else
                                  22 if scenario in ("enable-stuck", "turn-tcp-angle", "enable-stack9-moving",
                                                     "enable-stack9-unsteady") else 12)
        stopped = False
        try:
            while True:
                line = lines.get(timeout=max(.01, end-time.monotonic()))
                if line is None:
                    break
                self.assertTrue(line.startswith("PK "), line)
                log.append(line)
                if line.startswith("PK SWITCH "):
                    _, _, switch_seq = line.split()
                    self.assertEqual(outstanding.get(switch_seq), "START", log)
                    if cancel_switch:
                        # Interrupt while the fixture is inside the blocking SDK call.
                        time.sleep(.1)
                        proc.stdin.write("STOP\n")
                        proc.stdin.flush()
                        stopped = True
                    continue
                if line.startswith("PK DONE "):
                    _, _, done_seq, op = line.split()
                    self.assertEqual(outstanding.pop(done_seq, None), op, log)
                    if op == "START":
                        self.assertEqual(done_seq, switch_seq, log)
                        self.assertGreaterEqual(checks, 3, log)
                        switch_seq = None
                    continue
                if not line.startswith("PK STATE ") or stopped:
                    continue
                fields = line.split()
                seq, phase = fields[2:4]
                if (stack9_home or stack_batch or routed) and phase in ("IDLE","ACTIVE"):
                    self.assertEqual(len(fields),27)
                    self.assertEqual(fields[11],"JQ")
                    self.assertGreater(int(fields[12]),last_joint_ns)
                    last_joint_ns=int(fields[12])
                    self.assertTrue(all(math.isfinite(float(v)) for v in fields[13:]))
                    self.assertAlmostEqual(math.hypot(*map(float, fields[23:])),1.,places=6)
                else:
                    self.assertEqual(len(fields),11)
                if last_transition is not None:
                    prior, sent = last_transition
                    if (prior,phase) in (("ENABLING","IDLE"),("IDLE","STARTING"),("STARTING","ACTIVE")):
                        self.assertGreaterEqual(time.monotonic()-sent, .025,
                                                f"Unpaced transition {prior} -> {phase}")
                self.assertEqual(int(seq), len(states)+1)
                states.append(tuple(map(float, fields[4:11])))
                if phase == "STARTING":
                    self.assertIsNotNone(switch_seq, log)
                    if routed:
                        self.assertEqual(settle_checks,7,log)
                    checks += 1
                elif phase=="SETTLING":
                    self.assertTrue((inward or routed) and
                                    switch_seq is not None and checks==0,log)
                    settle_checks += 1
                elif switch_seq is not None:
                    self.fail(f"Unexpected {phase} before START was acknowledged")
                command = (moving if phase == "MOVING" else
                           starting if phase in ("STARTING","SETTLING") else
                           enabling if phase == "ENABLING" else next(pending, "STOP"))
                if callable(command):
                    command = command()
                if command == "EOF":
                    proc.stdin.close()
                    stopped = True
                    continue
                if command == "timeout":
                    stopped = True
                    continue
                if command in ("stale","stale-enable"):
                    time.sleep(.2)
                    command = "ENABLE" if command == "stale-enable" else "POWER"
                op, _, args = command.partition(" ")
                if op not in ("STOP", "PONG", "invalid"):
                    outstanding[seq] = "START" if op in ("CYCLE","CYCLE2","SMOOTH") else op
                reply = op + " " + seq + (" " + args if args else "")
                if command == "STOP":
                    reply, stopped = "STOP", True
                if command == "invalid":
                    reply = "PONG 98765"
                last_transition = (phase, time.monotonic())
                proc.stdin.write(reply+"\n")
                proc.stdin.flush()
            rc = proc.wait(timeout=2)
            return rc, states, "\n".join(log)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            thread.join(timeout=1)
            proc.stdout.close()
            proc.stdin.close()

    def stack_actions(self, *, stationary=False):
        wait = ["PONG"] * 16
        x,y,z=.6985918879508972,-.04050702229142189,.10345160961151123
        def to(op, dx, dz):
            if stationary:
                dx=dz=0
            return f"STACK_{op} {x+dx:.12f} {y:.12f} {z+dz:.12f}"
        initial=["START","POWER"]+wait+["OPEN"]+wait
        cycle=([to("UP",0,.004),to("ACROSS",.003,.004),to("DOWN",.003,0),"CLOSE"]+
               wait+[to("UP",.003,.004),to("ACROSS",.006,.004),to("DOWN",.006,.001),"OPEN"]+
               wait+[to("UP",.006,.004),to("ACROSS",0,.004)])
        return initial,cycle

    def test_camera_stack_one_supervised_transfer(self):
        initial,cycle=self.stack_actions()
        actions=initial+cycle
        rc,_,log=self.run_guest(actions,"park",camera_stack=True)
        self.assertEqual(rc,0,log[-1800:])
        self.assertIn("PK FEATURE CAMERA_STACK_V1",log)
        self.assertEqual([s.split()[3] for s in log.splitlines() if s.startswith("PK DONE ")],
                         [s.split()[0] for s in actions if s!="PONG"])
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
        self.assertNotIn("CONTROLLER_NOT_OPERATIONAL", log)
        self.assertNotIn("PK WRENCH ",log)
        self.assertTrue(all("peak_mm_s" not in row for row in self.rates(log)))

    @staticmethod
    def rates(log):
        return [dict(item.split("=") for item in line.split()[2:])
                for line in log.splitlines() if line.startswith("PK RATE ")]

    def stack_speed_actions(self):
        initial,_=self.stack_actions()
        x,y,z=.6985918879508972,-.04050702229142189,.10345160961151123
        return initial+[f"STACK_UP {x} {y} {z+.120}", f"STACK_ACROSS {x+.100} {y} {z+.120}",
                        f"STACK_DOWN {x+.100} {y} {z}"]

    def test_stack9_speed_and_step_limits_on_lift_traverse_and_descent(self):
        rc,states,log=self.run_guest(self.stack_speed_actions(),"stack-speed-nominal",stack_batch=True)
        self.assertEqual(rc,0,log[-1800:])
        self.assertIn("PK FEATURE CAMERA_STACK_BATCH_V9",log)
        self.assertIn("PK FIXTURE_SPEED slow=1 fast=1 across=1",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
        rates=self.rates(log)
        self.assertEqual([row["op"] for row in rates],["STACK_UP","STACK_ACROSS","STACK_DOWN"])
        length=.120
        slow=.020
        slope=.040
        fast=math.sqrt((length-.020)*slope+.5*slow*slow)
        blend=(fast-slow)/slope
        ramp=fast/slope
        planned=slow/.020+.5*slow/slope+blend+ramp
        across_fast=math.sqrt(.100*slope)
        across_ramp=across_fast/slope
        for row,seconds,peak in zip(rates,(planned,.100/across_fast+across_ramp,planned),
                                    (fast,across_fast,fast)):
            self.assertAlmostEqual(float(row["peak_mm_s"]),peak*1000,places=4)
            self.assertAlmostEqual(float(row["planned_s"]),seconds,places=5)
            self.assertGreater(float(row["hz"]),130.)
            self.assertLessEqual(float(row["max_step_mm"]),.400001)
        # Telemetry can be sparser than the actual calls to the RDK fixture.
        # Assert the full per-point profile, including near-table steps.
        states=[tuple(map(float,line.split()[2:])) for line in log.splitlines()
                if line.startswith("PK FIXTURE_POINT ")]
        self.assertEqual(len(states),sum(int(r["sends"]) for r in rates))
        x0,z0=.6985918879508972,.10345160961151123
        states.insert(0,(x0,-.04050702229142189,z0))
        self.assertAlmostEqual(states[-1][0]-x0,.100,places=8)
        self.assertAlmostEqual(states[-1][2],z0,places=8)
        self.assertAlmostEqual(max(s[2] for s in states)-z0,.120,places=8)
        edges=list(zip(states,states[1:]))
        self.assertLessEqual(max(math.dist(a[:3],b[:3]) for a,b in edges),.000400001)
        self.assertGreater(max(b[0]-a[0] for a,b in edges),.00018)
        for sign in (-1,1):
            steps=[(a[2]-z0,sign*(b[2]-a[2])) for a,b in edges if sign*(b[2]-a[2])>0.]
            near=[step for h,step in steps if .004<h<.019]
            self.assertGreater(max(near),.000045)
            self.assertLessEqual(max(near),.000100001)
            self.assertGreater(max(step for h,step in steps if .060<h<.070),.00018)

    def test_stack9_measured_overspeed_stops_lift_at_each_plateau(self):
        for scenario,fast in (("stack-speed-low-limit",0),("stack-speed-high-limit",1)):
            with self.subTest(scenario=scenario):
                rc,_,log=self.run_guest(self.stack_speed_actions(),scenario,stack_batch=True)
                self.assertEqual(rc,2,log[-1600:])
                speed=120 if fast else 60
                self.assertIn(f"PK SPEED_LIMIT tcp_mm_s={speed} limit_mm_s={speed} ",log)
                self.assertIn("PK ERROR speed_limit",log)
                self.assertIn(f"PK FIXTURE_SPEED slow=1 fast={fast} across=0",log)
                self.assertNotRegex(log,r"PK DONE \d+ STACK_")
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_stack9_limit_below_both_plateaus(self):
        # Synthetic 29.9 and 59.9 mm/s feedback, no change to the commands.
        rc,_,log=self.run_guest(self.stack_speed_actions()[:-2],"stack-speed-below",stack_batch=True)
        self.assertEqual(rc,0,log[-1200:])
        self.assertIn("PK FIXTURE_SPEED slow=1 fast=1 across=0",log)
        self.assertRegex(log,r"PK DONE \d+ STACK_UP")
        self.assertAlmostEqual(float(self.rates(log)[0]["peak_mm_s"]),
                               math.sqrt(.100*.040+.5*.020*.020)*1000,places=4)

    def test_stack9_overspeed_on_horizontal_cruise_stops_before_descent(self):
        rc,_,log=self.run_guest(self.stack_speed_actions(),"stack-speed-across-over",stack_batch=True)
        self.assertEqual(rc,2,log[-1200:])
        self.assertIn("PK SPEED_LIMIT tcp_mm_s=120.1 limit_mm_s=120 ",log)
        self.assertRegex(log,r"stack9_reference_mm_s=62\.")
        self.assertIn("PK FIXTURE_SPEED slow=1 fast=1 across=1",log)
        self.assertIn("PK ERROR speed_limit",log)
        self.assertNotRegex(log,r"PK DONE \d+ STACK_(ACROSS|DOWN)")
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_stack9_doubles_entire_dynamic_threshold_in_blend(self):
        rc,_,log=self.run_guest(self.stack_speed_actions(),"stack-speed-blend",stack_batch=True)
        self.assertEqual(rc,2,log[-1200:])
        trip=next(row for row in log.splitlines() if row.startswith("PK SPEED_LIMIT "))
        fields=dict(item.split("=") for item in trip.split()[2:])
        v=float(fields["stack9_reference_mm_s"])
        self.assertTrue(20.<v<30.)
        self.assertAlmostEqual(float(fields["limit_mm_s"]),2*(v+10.),delta=.00003)
        self.assertIn("PK ERROR speed_limit",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_stack9_angular_and_non_translation_guards_unchanged(self):
        for scenario,ops,options,expected in (
                ("stack-speed-angular",self.stack_speed_actions(),dict(stack_batch=True),
                 "tcp_mm_s=80 limit_mm_s=120 angular_rad_s=0.08"),
                ("home-first-settle-speed",["SMOOTH","ENTRY_LINE"],dict(stack9_home=True),
                 "tcp_mm_s=15 limit_mm_s=15 "),
                ("stack-speed-low-limit",self.stack_speed_actions(),dict(camera_stack=True),
                 "tcp_mm_s=30 limit_mm_s=15 ")):
            with self.subTest(scenario=scenario):
                rc,_,log=self.run_guest(ops,scenario,**options)
                self.assertEqual(rc,2,log[-1200:])
                self.assertIn("PK SPEED_LIMIT "+expected,log)
                self.assertIn("PK ERROR speed_limit",log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_camera_stack_rejects_premature_close(self):
        rc,_,log=self.run_guest(["START","CLOSE"],"park",camera_stack=True)
        self.assertEqual(rc,2,log[-1200:])
        self.assertIn("PK ERROR stack_phase_order",log)

    def wrench_rows(self,log):
        rows = [json.loads(line[len("PK WRENCH "):]) for line in log.splitlines()
                if line.startswith("PK WRENCH ")]
        self.assertTrue(rows,log[-1000:])
        previous_ns = 0
        for i,row in enumerate(rows,1):
            self.assertEqual(row["sample_id"],i)
            self.assertGreaterEqual(row["guest_ns"],previous_ns)
            previous_ns = row["guest_ns"]
            self.assertGreater(row["guest_unix_ns"],0)
            base = row["ext_wrench_base_N_Nm"]
            self.assertEqual(len(base),6)
            self.assertAlmostEqual(row["force_N"],math.hypot(*base[:3]))
            self.assertAlmostEqual(row["torque_Nm"],math.hypot(*base[3:]))
        return rows

    def wrench_trip(self,log):
        rows = self.wrench_rows(log)
        self.assertFalse(any(r["force_limit_hit"] or r["torque_limit_hit"] for r in rows[:-1]))
        hit = rows[-1]
        self.assertTrue(hit["force_limit_hit"] or hit["torque_limit_hit"])
        traces = [json.loads(line[9:]) for line in log.splitlines() if line.startswith("PK TRACE ")]
        trips = [e for e in traces if e["event"]=="WRENCH_LIMIT"]
        self.assertEqual(len(trips),1,log[-1200:])
        event = trips[0]
        self.assertEqual(event["reason"],"wrench_limit")
        self.assertEqual(event["capture_phase"],"before_stop")
        self.assertEqual(event["force_limit_N"],10.)
        self.assertEqual(event["torque_limit_Nm"],1.5)
        for key in ("sample_id","read_phase","stage","seq","force_N","torque_Nm",
                    "force_limit_hit","torque_limit_hit"):
            self.assertEqual(event[key],hit[key],key)
        for key in ("ext_wrench_base_N_Nm","ext_wrench_tcp_N_Nm"):
            self.assertEqual(event["trigger_feedback"][key],hit[key],key)
        self.assertIn("PK ERROR wrench_limit",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log[-1200:])
        return event

    def test_stack9_descent_wrench_snapshot_keeps_the_exact_crossing_sample(self):
        initial, cycle = self.stack_actions(stationary=True)
        # Move only the first empty-jaw descent, with two stationary endpoints.
        cycle[2] = "STACK_DOWN 0.698591887951 -0.040507022291 0.099451609612"
        for case in ("force","torque","partial"):
            with self.subTest(case=case):
                rc,_,log = self.run_guest(initial + cycle, "stack-wrench-"+case,stack_batch=True)
                self.assertEqual(rc,2,log[-1200:])
                event = self.wrench_trip(log)
                self.assertNotRegex(log,r"PK DONE \d+ (STACK_DOWN|CLOSE)")
                self.assertLess(log.index("PK FIXTURE_STOP io_writes=2"),log.index('"WRENCH_LIMIT"'))
                self.assertEqual(event["stage"],"active")
                self.assertEqual(event["motion_op"],"STACK_DOWN")
                self.assertEqual(event["part"],1)
                self.assertEqual(event["last_started_action_index"],4)
                self.assertEqual(event["jaw_last_command"],"OPEN")
                self.assertEqual(event["read_phase"],"after_exchange" if case=="torque" else "before_exchange")
                self.assertIs(event["force_limit_hit"],case!="torque")
                self.assertIs(event["torque_limit_hit"],case!="force")
                self.assertEqual(event["force_N"],0. if case=="torque" else 10.)
                self.assertEqual(event["torque_Nm"],{"force":0.,"torque":1.5,"partial":1.6}[case])
                trigger = event["trigger_feedback"]
                self.assertEqual(trigger["tau_ext_Nm"],[.5]*7)
                self.assertEqual(trigger["dq_rad_s"],[.01]*7)
                self.assertLess(trigger["tcp_base_m_xyzw"][2],.102452)
                self.assertGreater(trigger["tcp_base_m_xyzw"][2],.09945)
                self.assertEqual(len(trigger["ext_wrench_tcp_N_Nm"]),6)
                self.assertIs(event["feedback_read_ok"],case!="partial")
                self.assertEqual(event["feedback"]["ext_wrench_base_N_Nm"],
                                 None if case=="partial" else [0.]*6)

    def test_stack9_home_wrench_trigger_before_line_completion(self):
        rc,_,log=self.run_guest(["SMOOTH","ENTRY_LINE"],"home-first-wrench",stack9_home=True)
        self.assertEqual(rc,2,log[-1200:])
        event = self.wrench_trip(log)
        self.assertEqual(event["force_N"],10.)
        self.assertEqual(event["trigger_feedback"]["ext_wrench_base_N_Nm"],[6.,-8.,0.,0.,0.,0.])
        self.assertEqual(event["feedback"]["ext_wrench_base_N_Nm"],[0.]*6)
        self.assertIn("PK FIXTURE_STOP io_writes=0",log)
        self.assertNotRegex(log,r"PK DONE \d+ ENTRY_LINE")

    def test_stack_loaded_lift_records_first_operational_loss_before_stop(self):
        initial, cycle = self.stack_actions(stationary=True)
        # First three endpoints coincide. Move only the loaded lift, reproducing
        # the affected stack phase without the full workstation travel time.
        loaded_lift = next(i for i, op in enumerate(cycle)
                           if i > cycle.index("CLOSE") and op.startswith("STACK_UP"))
        cycle[loaded_lift] = "STACK_UP 0.698591887951 -0.040507022291 0.107451609612"
        for scenario in ("stack-operational-loss", "stack-operational-loss-partial"):
            with self.subTest(scenario=scenario):
                start_ns = time.time_ns()
                rc, _, log = self.run_guest(initial + cycle, scenario, stack_batch=True)
                end_ns = time.time_ns()
                self.assertEqual(rc, 2, log[-2000:])
                lines = log.splitlines()
                self.assertIn("PK ERROR not_operational", lines)
                self.assertEqual(lines[-1], "PK STOP_CONFIRMED")
                self.assertEqual([s.split()[3] for s in lines if s.startswith("PK DONE ")],
                                 ["START", "POWER", "OPEN", "STACK_UP", "STACK_ACROSS", "STACK_DOWN", "CLOSE"])
                stop_index = lines.index("PK FIXTURE_STOP io_writes=3")
                diagnostics = [(i, json.loads(s[9:])) for i,s in enumerate(lines) if s.startswith("PK TRACE ")]
                [(index, event)] = [(i, e) for i, e in diagnostics if e["event"]=="CONTROLLER_NOT_OPERATIONAL"]
                self.assertLess(stop_index, index, "Diagnostic output should follow the device stop")
                self.assertEqual(event["reason"], "not_operational")
                self.assertEqual(event["capture_phase"], "before_stop")
                self.check_mode_history(event)
                self.assertIsNone(event["guard"]["mode"])
                self.assertIs(event["mode_history"][-2]["mode_read"], False)
                self.assertIs(event["mode_history"][-1]["mode_read"], True)
                self.assertLessEqual(event["set_mode_request_guest_ns"], event["set_mode_return_guest_ns"])
                self.assertLessEqual(event["set_mode_return_guest_ns"], event["guest_ns"])
                self.assertLessEqual(event["guest_ns"], event["mode_reread_guest_ns"])
                self.assertLessEqual(event["mode_reread_guest_ns"], event["operational_reread_guest_ns"])
                self.assertLessEqual(event["operational_reread_guest_ns"], event["stop_call_guest_ns"])
                self.assertLessEqual(start_ns, event["guest_unix_ns"])
                self.assertLessEqual(event["guest_unix_ns"], end_ns)
                self.assertGreater(event["guest_ns"], 0)
                self.assertGreaterEqual(event["capture_elapsed_ns"], 0)
                self.assertEqual(event["stage"], "active")
                self.assertIn(event["read_phase"], ("before_exchange", "after_exchange"))
                self.assertEqual(event["motion_op"], "STACK_UP")
                self.assertEqual(event["part"], 1)
                self.assertEqual(event["last_started_action_index"], 6)
                self.assertEqual(event["jaw_last_command"], "CLOSE")
                self.assertGreater(event["seq"], event["motion_seq"])
                self.assertGreater(event["motion_seq"], 0)
                self.assertIs(event["guard"]["operational"], False)
                self.assertIs(event["guard"]["estop_released"], True)
                self.assertIs(event["guard"]["fault"], False)
                self.assertIs(event["status"]["connected"], True)
                self.assertIs(event["status"]["stopped"], False)
                self.assertEqual(event["status"]["mode"], "NRT_CARTESIAN_MOTION_FORCE_BASE")
                partial = scenario.endswith("partial")
                self.assertIs(event["feedback_read_ok"], not partial)
                self.assertIs(event["status"]["busy"], None if partial else False)
                last_good = event["last_good_loop_feedback"]
                self.assertLessEqual(last_good["seq"], event["seq"])
                self.assertLessEqual(last_good["guest_ns"], event["guest_ns"])
                self.assertIsNotNone(last_good["feedback"]["tcp_base_m_xyzw"])
                if partial:
                    self.assertIsNone(event["feedback"]["tcp_base_m_xyzw"])
                    self.assertIsNone(event["feedback"]["tau_ext_Nm"])
                else:
                    feedback = event["feedback"]
                    self.assertGreaterEqual(feedback["tcp_base_m_xyzw"][2], .10445)
                    self.assertLess(feedback["tcp_base_m_xyzw"][2], .10745)
                    self.assertEqual(feedback["q_rad"], [0.] * 7)
                    self.assertEqual(feedback["dq_rad_s"], [.01] * 7)
                    self.assertEqual(feedback["tau_Nm"], [2.] * 7)
                    self.assertEqual(feedback["tau_ext_Nm"], [.5] * 7)
                    self.assertEqual(feedback["ext_wrench_base_N_Nm"], [1., 2., 3., .1, .2, .3])

    def test_stack_batch_wait_and_two_transfers_one_start(self):
        initial,cycle=self.stack_actions()
        actions=initial+cycle+["PONG"]*35+["STACK_NEXT"]+cycle+["PONG"]*4
        rc,_,log=self.run_guest(actions,"park",stack_batch=True)
        self.assertEqual(rc,0,log[-1800:])
        self.assertIn("PK FEATURE CAMERA_STACK_BATCH_V9",log)
        short_lifts=[row for row in self.rates(log) if row["op"]=="STACK_UP"]
        self.assertTrue(short_lifts)
        self.assertTrue(all(float(row["peak_mm_s"])<=10. for row in short_lifts))
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
        self.assertEqual([s.split()[3] for s in log.splitlines() if s.startswith("PK DONE ")],
                         [s.split()[0] for s in actions if s!="PONG"])

    def test_stack_batch_never_rolls_over_before_camera_confirm(self):
        initial,cycle=self.stack_actions()
        for actions,reason in ((["START","STACK_NEXT"],"stack_next_before_return"),
                               (initial+cycle+["PONG"]*8+["POWER"],"stack_phase_order"),
                               (initial+cycle[:-1]+["STACK_ACROSS 0.710 -0.0405 0.10745"],"stack_overhead_changed")):
            with self.subTest(reason=reason):
                rc,_,log=self.run_guest(actions,"park",stack_batch=True)
                self.assertEqual(rc,2,log[-1500:])
                self.assertIn("PK ERROR "+reason,log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_stack_batch_repeats_only_on_explicit_stack_next_past_nine_and_twelve(self):
        # The two-transfer test exercises actual interpolated trajectories.
        # For the count boundary keep the fixture stationary at each endpoint.
        initial,cycle=self.stack_actions(stationary=True)
        actions=initial+cycle+(["PONG","STACK_NEXT"]+cycle)*12
        rc,_,log=self.run_guest(actions,"park",stack_batch=True)
        self.assertEqual(rc,0,log[-1500:])
        self.assertIn("PK FEATURE CAMERA_STACK_BATCH_V9",log)
        acks=[s.split()[3] for s in log.splitlines() if s.startswith("PK DONE ")]
        self.assertEqual(acks,[s.split()[0] for s in actions if s!="PONG"])
        self.assertEqual(acks.count("START"),1)
        self.assertEqual(acks.count("POWER"),1)
        self.assertEqual(acks.count("STACK_NEXT"),12)
        self.assertEqual(acks.count("CLOSE"),13)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def check_route(self, scenario, kinds, *, work=False, enable=False, recover=False):
        actions=(["ENABLE"] if enable else [])+["SMOOTH"]+["ROUTE_STEP"]*len(kinds)
        rc,_,log=self.run_guest(actions,scenario,station_home=not (work or recover),work_entry=work,
                                allow_enable=enable,recover_home=recover)
        self.assertEqual(rc,0,[r for r in log.splitlines() if r.startswith("PK ERROR ")]+[log[-1600:]])
        rows=log.splitlines()
        feature="HOME_RECOVERY_V1" if recover else "WORK_ENTRY_V2" if work else "STATION_HOME_V2"
        self.assertIn("PK FEATURE "+feature,rows)
        self.assertEqual(log.count(" SETTLING "),7)
        self.assertEqual(log.count(" STARTING "),3)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
        if enable:
            self.assertIn("PK ENABLE_STABLE ",log)
        self.assertIn("PK WRENCH ",log)
        self.assertEqual([r.split()[3] for r in rows if r.startswith("PK DONE ")],
                         ["START" if s=="SMOOTH" else s for s in actions])
        route=[r.split() for r in rows if r.startswith("PK ROUTE ")]
        self.assertEqual([r[2:5] for r in route],[[str(i+1),str(len(kinds)),k] for i,k in enumerate(kinds)])
        def decode(raw):
            return list(map(float,raw.split(",")))
        target=decode(next(r.split()[2] for r in rows if r.startswith("PK HOME_TCP ")))
        ref=next(r for r in rows if r.startswith("PK REFERENCE "))
        p=decode(next(s.split("=")[1] for s in ref.split() if s.startswith("tcp_m_xyzw=")))
        def angle(a,b):
            dot=abs(sum(x*y for x,y in zip(a[3:],b[3:])))
            return math.degrees(2*math.acos(min(1.,dot/math.hypot(*a[3:])/math.hypot(*b[3:]))))
        above=[.31549361153546696,-.2919904885344351,.14266136790970832]
        grip=[.6984051861958523,-.04069468507627347,.14548415909660953]
        park=[.3155626654624939,-.29192107915878296,.12711511552333832]
        self.assertEqual(target[:3],grip if work else park)
        if recover:
            self.assertLessEqual(math.dist(p[:3],park),.003)
            self.assertLessEqual(angle(p,target),.5)
            if scenario=="route-recover-shift":
                self.assertGreater(math.dist(p[:3],park),.002)
            elif scenario in ("route-recover-223038","route-recover-223058"):
                self.assertAlmostEqual(1000*math.dist(p[:3],park),1.775,places=3)
                self.assertAlmostEqual(angle(p,target),.262,places=3)
        for row in route:
            kind,goal=row[4],decode(row[5])
            self.assertEqual(len(goal),7)
            if kind=="TURN":
                self.assertEqual(goal[:3],p[:3])
                self.assertAlmostEqual(angle(goal,p),min(2.95,angle(p,target)),places=4)
                self.assertAlmostEqual(angle(goal,target),max(0.,angle(p,target)-2.95),places=4)
            elif kind=="LOCK":
                self.assertEqual(goal,target)
                self.assertLess(math.dist(p[:3],target[:3]),1e-10)
                self.assertLess(angle(p,target),1e-5)
            else:
                xyz={"UP":above if work else grip, "ACROSS":grip if work else above,"DOWN":park,"CENTER":park}
                self.assertEqual(goal[:3],xyz[kind])
                self.assertLess(angle(p,goal),1e-5)
            p=goal
        rates=self.rates(log)
        lines=[r for r in rates if r["op"].startswith("STACK_")]
        if recover:
            self.assertEqual(len(rates),len(kinds)-1)
            self.assertTrue(all(int(r["sends"])>0 for r in rates))
            self.assertEqual([r["op"] for r in lines],["STACK_ACROSS"] if "CENTER" in kinds else [])
        else:
            self.assertEqual([r["op"][6:] for r in lines],[k for k in kinds if k in ("UP","ACROSS","DOWN")])
        self.assertTrue(all(r["clock"]=="guest_5ms" and float(r["max_step_mm"])<=.400001 for r in lines))
        final=next(r for r in rows if r.startswith("PK FIXTURE_ROUTE "))
        self.assertIn("io_writes=0",final)
        measured=decode(final.split(" tcp=")[1])
        self.assertLess(math.dist(measured[:3],target[:3]),1e-10)
        self.assertLess(angle(measured[:3]+measured[4:]+[measured[3]],target),1e-5)
        if kinds==["LOCK"]:
            self.assertIn("sends=0 ",final)
            self.assertFalse(rates)

    def test_recover_home_recorded_starts_shift_and_single_axis(self):
        for case,kinds in (("223038",["CENTER","TURN","LOCK"]),
                           ("223058",["CENTER","TURN","LOCK"]),
                           ("shift",["CENTER","TURN","LOCK"]),
                           ("xyz-only",["CENTER","LOCK"]),
                           ("angle-only",["TURN","LOCK"])):
            with self.subTest(case=case):
                self.check_route("route-recover-"+case,kinds,recover=True)

    def test_recover_home_does_not_change_normal_route_entry(self):
        for work in (False,True):
            with self.subTest(work=work):
                rc,_,log=self.run_guest(["SMOOTH"],"route-recover-223058",station_home=not work,work_entry=work)
                self.assertEqual(rc,2,log[-500:])
                self.assertIn("PK ERROR route_start_mismatch",log)
                self.assertNotIn("PK SWITCH ",log)
                self.assertTrue(log.endswith("PK NOT_STARTED"))

    def test_recover_home_rejects_invalid_starts_without_movement(self):
        for case,reason in (("outside","recovery_outside_home"),("angle-over","recovery_outside_home"),
                            ("joint","recovery_joint_mismatch"),("already","recovery_already_home"),
                            ("wrong-tool","route_wrong_tool"),("switch-over","recovery_outside_home")):
            with self.subTest(case=case):
                rc,_,log=self.run_guest(["SMOOTH","ROUTE_STEP"],"route-recover-"+case,recover_home=True)
                self.assertEqual(rc,2,log[-900:])
                self.assertIn("PK ERROR "+reason,log)
                self.assertNotIn("PK ROUTE ",log)
                if case=="switch-over":
                    self.assertIn("PK FIXTURE_ROUTE sends=0 io_writes=0 ",log)
                    self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
                else:
                    self.assertNotIn("PK SWITCH ",log)
                    self.assertTrue(log.endswith("PK NOT_STARTED"))
        rc,_,log=self.run_guest(["ENABLE"],"route-recover-223058",recover_home=True,allow_enable=True)
        self.assertEqual(rc,2)
        self.assertIn("PK ERROR invalid_arguments",log)
        self.assertNotIn("PK READY ",log)

    def test_recover_home_only_accepts_declared_steps(self):
        for actions in (["VERIFY_HOME"],["POWER"],["ROUTE_STEP"],["START"],["SMOOTH","OPEN"],
                        ["SMOOTH","STACK_ACROSS .315 -.292 .127"],["SMOOTH","ROUTE_STEP 0 0 0"]):
            with self.subTest(actions=actions):
                rc,_,log=self.run_guest(actions,"route-recover-223058",recover_home=True)
                self.assertEqual(rc,2,log[-500:])
                reason="unexpected_arguments" if actions[-1].startswith("ROUTE_STEP ") else "route_only"
                self.assertIn("PK ERROR "+reason,log)
                if actions[0]=="SMOOTH":
                    self.assertIn("PK FIXTURE_ROUTE sends=0 io_writes=0 ",log)
                    self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
                else:
                    self.assertTrue(log.endswith("PK NOT_STARTED"))

    def test_recover_home_interrupt_never_advances_to_next_step(self):
        for case,moving,reason in (("force","PONG","wrench_limit"),
                                   ("joint-late","PONG","recovery_joint_mismatch"),
                                   ("223058","STOP",None)):
            with self.subTest(case=case):
                rc,_,log=self.run_guest(["SMOOTH"]+["ROUTE_STEP"]*3,
                                        "route-recover-"+case,recover_home=True,moving=moving)
                self.assertEqual(rc,2 if reason else 0,log[-700:])
                if reason:
                    self.assertIn("PK ERROR "+reason,log)
                self.assertNotRegex(log,r"PK DONE \d+ ROUTE_STEP")
                self.assertIn("io_writes=0",log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_station_home_from_low_lifts_before_crossing(self):
        self.check_route("route-low-offset",["UP","ACROSS","TURN","TURN","TURN","DOWN","LOCK"])

    def test_station_home_from_high_crosses_before_turning(self):
        self.check_route("route-high",["ACROSS","TURN","TURN","TURN","DOWN","LOCK"])

    def test_work_entry_from_station_lifts_before_crossing(self):
        self.check_route("route-park",["UP","ACROSS","TURN","TURN","TURN","LOCK"],work=True)

    def test_station_home_already_at_park_no_motion_or_io(self):
        self.check_route("enable-route-park",["LOCK"],enable=True)

    def test_verify_home_stays_idle_with_or_without_enable(self):
        for enable in (False,True):
            with self.subTest(enable=enable):
                scene="enable-route-park" if enable else "route-park"
                actions=(["ENABLE"] if enable else [])+["PONG"]*6+["VERIFY_HOME"]+["PONG"]*6
                rc,_,log=self.run_guest(actions,scene,station_home=True,allow_enable=enable)
                self.assertEqual(rc,0,log[-1200:])
                self.assertIn("PK FEATURE STATION_HOME_V2",log)
                self.assertEqual("PK ENABLE_STABLE " in log,enable)
                rows=log.splitlines()
                acks=[r.split()[3] for r in rows if r.startswith("PK DONE ")]
                self.assertEqual(acks,(["ENABLE"] if enable else [])+["VERIFY_HOME"])
                ack=next(i for i,r in enumerate(rows) if r.endswith(" VERIFY_HOME"))
                self.assertEqual([r.split()[3] for r in rows[ack+1:] if r.startswith("PK STATE ")],
                                 ["IDLE"]*7)
                self.assertNotIn("PK SWITCH ",log)
                self.assertNotIn("PK ROUTE ",log)
                self.assertNotIn("PK REFERENCE ",log)
                self.assertIn("PK FIXTURE_ROUTE sends=0 io_writes=0 ",log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_verify_home_rejects_other_starts_or_additional_commands(self):
        for scene,work in (("route-low",False),("route-high",False),("route-park",True)):
            with self.subTest(scene=scene,work=work):
                rc,_,log=self.run_guest(["VERIFY_HOME"],scene,station_home=not work,work_entry=work)
                self.assertEqual(rc,2,log[-1200:])
                self.assertIn("PK ERROR route_only",log)
                self.assertNotIn("PK DONE ",log)
                self.assertTrue(log.endswith("PK NOT_STARTED"))
        for request in ("VERIFY_HOME","SMOOTH","START","ROUTE_STEP","POWER","OPEN"):
            with self.subTest(request=request):
                rc,_,log=self.run_guest(["VERIFY_HOME","PONG",request],"route-park",station_home=True)
                self.assertEqual(rc,2,log[-1200:])
                self.assertIn("PK DONE 1 VERIFY_HOME",log)
                self.assertIn("PK ERROR route_only",log)
                self.assertNotIn("PK SWITCH ",log)
                self.assertIn("PK FIXTURE_ROUTE sends=0 io_writes=0 ",log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_work_entry_recovers_transient_angle_before_lock(self):
        # Stop as soon as the route is declared. No step was requested.
        rc,_,log=self.run_guest(["SMOOTH"],"route-work-transient",work_entry=True)
        self.assertEqual(rc,0,log[-1200:])
        self.assertIn("PK FEATURE WORK_ENTRY_V2",log)
        rows=[r.split() for r in log.splitlines() if r.startswith("PK STATE ")]
        self.assertEqual([r[3] for r in rows],["IDLE"]+["SETTLING"]*7+["STARTING"]*3+["ACTIVE"])
        park=(.47663993234389807,.8789818395889495,-.010846938141081902,-.009361864183701189)
        def angle(row):
            q=list(map(float,row[7:11]))
            dot=abs(sum(a*b for a,b in zip(park,q)))/math.hypot(*q)
            return math.degrees(2*math.acos(min(1.,dot)))
        self.assertAlmostEqual(angle(rows[0]),.19663,places=4)
        self.assertGreater(angle(rows[1]),.25)
        self.assertTrue(all(angle(r)<=.25 for r in rows[-4:]))
        self.assertIn("PK ROUTE 1 ",log)
        self.assertIn("PK FIXTURE_ROUTE sends=0 io_writes=0 ",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_work_entry_settling_preserves_limits_and_stop(self):
        for scenario,reply,reason in (
                ("route-work-persistent","PONG","route_start_mismatch"),
                ("route-work-force","PONG","wrench_limit"),
                ("route-work-unstable","PONG","unstable_start_reference"),
                ("route-work-transient","ROUTE_STEP","settling_requires_pong"),
                ("route-work-transient","STOP",None)):
            with self.subTest(scenario=scenario,reply=reply):
                rc,_,log=self.run_guest(["SMOOTH"],scenario,work_entry=True,starting=reply)
                self.assertEqual(rc,2 if reason else 0,log[-1200:])
                if reason:
                    self.assertIn("PK ERROR "+reason,log)
                self.assertIn(" SETTLING ",log)
                if scenario=="route-work-persistent":
                    self.assertEqual(log.count(" SETTLING "),7)
                self.assertNotIn(" STARTING ",log)
                self.assertNotIn("PK REFERENCE ",log)
                self.assertNotIn("PK ROUTE ",log)
                self.assertIn("PK FIXTURE_ROUTE sends=0 io_writes=0 ",log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_station_start_151729_stop_before_authorization_and_no_io(self):
        for enable in (False,True):
            with self.subTest(enable=enable):
                scene="enable-route-measured" if enable else "route-measured"
                rc,states,log=self.run_guest(["PONG","STOP"],scene,station_start=True,allow_enable=enable)
                self.assertEqual(rc,0,log[-900:])
                self.assertIn("PK FEATURE STATION_START_V2",log)
                self.assertEqual(len(states),2)
                self.assertNotIn("PK SWITCH ",log)
                self.assertNotIn("PK DONE ",log)
                self.assertNotIn("PK ROUTE ",log)
                self.assertTrue(log.endswith("PK NOT_STARTED"))
        for op in ("POWER","VERIFY_HOME","ROUTE_STEP"):
            with self.subTest(op=op):
                rc,_,log=self.run_guest([op],"route-measured",station_start=True)
                self.assertEqual(rc,2,log[-900:])
                self.assertIn("PK ERROR route_only",log)
                self.assertTrue(log.endswith("PK NOT_STARTED"))

    def test_station_start_151729_preserves_tool_envelope_and_drift_guards(self):
        for scene,reason in (("route-measured-radius","entry_outside_overhead_envelope"),
                             ("route-measured-wrong-tool","entry_wrong_tool"),
                             ("route-measured-switch-drift","start_deviation"),
                             ("enable-route-measured-drift","enable_pose_shift")):
            with self.subTest(scene=scene):
                enable=scene.startswith("enable-")
                actions=(["ENABLE"] if enable else [])+["SMOOTH","ROUTE_STEP"]
                rc,_,log=self.run_guest(actions,scene,station_start=True,allow_enable=enable)
                self.assertEqual(rc,2,log[-900:])
                self.assertIn("PK ERROR "+reason,log)
                self.assertNotIn("PK ROUTE ",log)
                if scene.endswith("-drift"):
                    self.assertIn("PK FIXTURE_ROUTE sends=0 io_writes=0 ",log)
                    self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
                else:
                    self.assertNotIn("PK SWITCH ",log)
                    self.assertTrue(log.endswith("PK NOT_STARTED"))

    def brake_tool_samples(self,log):
        samples=[json.loads(line[9:]) for line in log.splitlines()
                 if line.startswith("PK TRACE ") and "BRAKE_TOOL_SAMPLE" in line]
        enabling=[r for r in self.wrench_rows(log) if r["stage"]=="enabling"]
        self.assertGreater(len(samples),10)
        self.assertEqual(len(samples),len(enabling))
        for row,wrench in zip(samples,enabling):
            for field in ("sample_id","seq","read_phase","guest_ns"):
                self.assertEqual(row[field],wrench[field])
            self.assertEqual(len(row["tcp_m_xyzw"]),7)
            self.assertEqual(len(row["flange_m_xyzw"]),7)
            self.assertAlmostEqual(row["position_limit_mm"],.1)
            self.assertAlmostEqual(row["rotation_limit_deg"],.05)
        hit=samples[6]
        self.assertEqual(hit["read_phase"],"enable_before")
        self.assertIs(hit["operational"],False)
        self.assertIs(hit["tool_ok"],False)
        self.assertAlmostEqual(hit["position_error_mm"],.25)
        self.assertLess(hit["rotation_error_deg"],.001)
        self.assertAlmostEqual(hit["speed_mm_s"],25.61836851)
        self.assertAlmostEqual(hit["angular_rad_s"],.06843631833)
        self.assertTrue(all(r["tool_ok"] for r in samples[:6]))
        self.assertEqual([r["operational"] for r in samples[:10]],[False]*9+[True])
        self.assertIn("PK BRAKE_RELEASE samples=9 ready_seen=1 peak_mm_s=25.61836851 peak_rad_s=0.06843631833",log)
        return samples

    def test_station_start_153854_transient_tool_waits_then_starts_once(self):
        rc,_,log=self.run_guest(["ENABLE","SMOOTH","ROUTE_STEP"],"enable-route-measured-tool-transient",
                                station_start=True,allow_enable=True)
        self.assertEqual(rc,0,log[-1200:])
        samples=self.brake_tool_samples(log)
        self.assertTrue(all(s["tool_ok"] for s in samples[7:]))
        self.assertTrue(all(s["operational"] for s in samples[9:]))
        stable,=[r for r in log.splitlines() if r.startswith("PK ENABLE_STABLE ")]
        self.assertGreaterEqual(int(dict(x.split("=") for x in stable.split()[2:])["duration_ms"]),500)
        self.assertLess(log.index(stable),log.index("PK DONE 1 ENABLE"))
        self.assertLess(log.index("PK DONE 1 ENABLE"),log.index("PK SWITCH "))
        self.assertEqual(log.count("PK SWITCH "),1)
        self.assertEqual([r.split()[3] for r in log.splitlines() if r.startswith("PK DONE ")],
                         ["ENABLE","START","ROUTE_STEP"])
        self.assertRegex(log,r"PK FIXTURE_ROUTE sends=[1-9]\d* io_writes=0 ")
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_station_start_153854_persistent_or_preexisting_tool_mismatch(self):
        for suffix in ("persistent","preflight"):
            with self.subTest(suffix=suffix):
                rc,_,log=self.run_guest(["ENABLE","SMOOTH","ROUTE_STEP"],"enable-route-measured-tool-"+suffix,
                                        station_start=True,allow_enable=True)
                self.assertEqual(rc,2,log[-1200:])
                self.assertIn("PK ERROR entry_wrong_tool",log)
                self.assertNotIn("PK ENABLE_STABLE",log)
                self.assertNotIn("PK DONE ",log)
                self.assertNotIn("PK SWITCH ",log)
                if suffix=="preflight":
                    self.assertNotIn("PK BRAKE_RELEASE",log)
                    self.assertNotIn("BRAKE_TOOL_SAMPLE",log)
                    self.assertTrue(log.endswith("PK NOT_STARTED"))
                else:
                    samples=self.brake_tool_samples(log)
                    self.assertTrue(all(not s["tool_ok"] for s in samples[6:]))
                    self.assertTrue(all(s["operational"] for s in samples[9:]))
                    self.assertIn("PK FIXTURE_ROUTE sends=0 io_writes=0 ",log)
                    self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_station_start_153854_tool_mismatch_never_masks_other_guards(self):
        for suffix,reason in (("force","wrench_limit"),("speed","speed_limit"),("drift","enable_pose_shift")):
            with self.subTest(suffix=suffix):
                rc,_,log=self.run_guest(["ENABLE","SMOOTH","ROUTE_STEP"],"enable-route-measured-tool-"+suffix,
                                        station_start=True,allow_enable=True)
                self.assertEqual(rc,2,log[-1200:])
                self.assertIn("PK ERROR "+reason,log)
                self.assertNotIn("PK DONE ",log)
                self.assertNotIn("PK SWITCH ",log)
                self.assertIn("PK FIXTURE_ROUTE sends=0 io_writes=0 ",log)

    def test_station_start_151729_does_not_extend_automatic_return(self):
        rc,_,log=self.run_guest(["SMOOTH","ROUTE_STEP"],"route-measured",station_home=True)
        self.assertEqual(rc,2,log[-900:])
        self.assertIn("PK ERROR route_start_mismatch",log)
        self.assertNotIn("PK SWITCH ",log)
        self.assertTrue(log.endswith("PK NOT_STARTED"))

    def test_fixed_route_rejects_wrong_entry_before_motion(self):
        for scenario,work,enable,why in (
                ("route-over",False,False,"route_start_mismatch"),
                ("route-low-angle",False,False,"route_start_mismatch"),
                ("route-wrong-tool",False,False,"route_wrong_tool"),
                ("route-park-angle",True,False,"route_start_mismatch"),
                ("route-high",True,False,"route_start_mismatch"),
                ("route-park",True,True,"invalid_arguments"),
                ("enable-route-over",False,True,"route_start_mismatch"),
                ("enable-route-over-after",False,True,"route_start_mismatch"),
                ("route-switch-over",False,False,"route_start_mismatch")):
            with self.subTest(scenario=scenario):
                actions=(["ENABLE"] if enable else [])+["SMOOTH","ROUTE_STEP"]
                rc,_,log=self.run_guest(actions,scenario,station_home=not work,work_entry=work,allow_enable=enable)
                self.assertEqual(rc,2,log[-1200:])
                self.assertIn("PK ERROR "+why,log)
                self.assertNotIn("PK ROUTE ",log)
                if scenario in ("enable-route-over-after","route-switch-over"):
                    self.assertIn("PK FIXTURE_ROUTE sends=0 io_writes=0 ",log)
                    self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
                else:
                    self.assertTrue(log.endswith("PK NOT_STARTED"))

    def test_fixed_route_does_not_accept_host_endpoints_io_or_extra_steps(self):
        for requests,reason in ((["START"],"route_only"),(["ROUTE_STEP"],"route_only"),
                                (["SMOOTH","ROUTE_STEP 0 0 0"],"unexpected_arguments"),
                                (["SMOOTH","POWER"],"route_only"),
                                (["SMOOTH","STACK_ACROSS .4 0 .3"],"route_only"),
                                (["SMOOTH","ROUTE_STEP","ROUTE_STEP"],"route_step_unavailable")):
            with self.subTest(requests=requests):
                rc,_,log=self.run_guest(requests,"route-park",station_home=True)
                self.assertEqual(rc,2,log[-1200:])
                self.assertIn("PK ERROR "+reason,log)
                if requests[0]=="SMOOTH":
                    self.assertIn("PK FIXTURE_ROUTE sends=0 io_writes=0 ",log)
                    self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_fixed_route_stop_and_force_interrupt_before_next_waypoint(self):
        for scenario,reply,expected in (("route-low","STOP",0),("route-low","invalid",2),
                                        ("route-force","PONG",2)):
            with self.subTest(scenario=scenario,reply=reply):
                rc,_,log=self.run_guest(["SMOOTH","ROUTE_STEP"],scenario,station_home=True,moving=reply)
                self.assertEqual(rc,expected,log[-1200:])
                self.assertNotRegex(log,r"PK DONE \d+ ROUTE_STEP")
                if scenario=="route-force":
                    self.assertIn("PK ERROR wrench_limit",log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_park_only_returns_along_reverse_home_path(self):
        actions=["ENABLE","SMOOTH","PARK_TURN","PARK_TURN","PARK_TURN","PARK_LINE","PARK_LOCK"]
        rc,_,log=self.run_guest(actions,"enable-park",allow_enable=True,park_only=True)
        self.assertEqual(rc,0,log[-1500:])
        self.assertIn("PK FEATURE PARK_ONLY_V1",log)
        self.assertRegex(log,r"PK DONE \d+ PARK_LOCK\b")
        self.assertIn("PK PARK_JOINTS 0,0,0,0,0,0,0",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
        home=(.6985918879508972,-.04050702229142189,.10345160961151123)
        park=(.3155626654624939,-.29192107915878296,.12711511552333832)
        quat=(.47663992643356323,.8789818286895752,-.010846938006579876,-.009361864067614079)
        turns=0
        progress=0.
        for row in log.splitlines():
            if row.startswith("PK DONE ") and row.endswith(" PARK_TURN"):
                turns+=1
            if not row.startswith("PK STATE "):
                continue
            px,py,pz,x,y,z,w=map(float,row.split()[4:])
            tcp=(px+.4*(x*z+w*y),py+.4*(y*z-w*x),pz+.2*(1-2*(x*x+y*y)))
            if turns<3:
                self.assertLess(math.dist(tcp,home),1e-8)
            else:
                self.assertLess(math.dist((x,y,z,w),quat),1e-6)
                t=(tcp[0]-home[0])/(park[0]-home[0])
                self.assertGreaterEqual(t+1e-9,progress)
                self.assertLessEqual(t,1.+1e-9)
                self.assertLess(math.dist(tcp,[a+t*(b-a) for a,b in zip(home,park)]),1e-8)
                progress=t
        self.assertAlmostEqual(progress,1.,places=7)

    def test_park_only_guards(self):
        for scenario,actions,reason in (
                ("park-away",["SMOOTH"],"park_not_at_home"),
                ("inward-bad-tool",["SMOOTH"],"park_wrong_tool"),
                ("park",["SMOOTH","POWER"],"park_only"),
                ("park",["SMOOTH","PARK_LINE"],"park_turn_first"),
                ("park",["SMOOTH","PARK_LOCK"],"park_not_reached"),
                ("park",["SMOOTH","PARK_TURN 0 0 2"],"unexpected_arguments")):
            with self.subTest(scenario=scenario,actions=actions):
                rc,_,log=self.run_guest(actions,scenario,park_only=True)
                self.assertEqual(rc,2,log[-1500:])
                self.assertIn("PK ERROR "+reason,log)
                self.assertNotRegex(log,r"PK DONE \d+ PARK_(TURN|LINE|LOCK)\b")
                if scenario=="park-away":
                    entries=[row for row in log.splitlines() if row.startswith("PK PARK_START_ERROR ")]
                    self.assertEqual(len(entries),1,log)
                    fields=dict(part.split("=",1) for part in entries[0].split()[2:])
                    self.assertEqual((fields["stage"],fields["frame"]),("preflight","rizon_base"))
                    self.assertEqual(tuple(map(float,fields["tcp_m_xyzw"].split(","))),
                                     (.42,-.13,.46,1.,0.,0.,0.))
                    home=(.6985918879508972,-.04050702229142189,.10345160961151123)
                    self.assertAlmostEqual(float(fields["position_error_mm"]),
                                           1000*math.dist((.42,-.13,.46),home),places=7)
                    self.assertAlmostEqual(float(fields["rotation_error_deg"]),
                                           math.degrees(2*math.acos(.4113519899581298)),places=7)
                    self.assertEqual(float(fields["position_limit_mm"]),2.)
                    self.assertEqual(float(fields["rotation_limit_deg"]),.35)
                    self.assertLess(log.index(entries[0]),log.index("PK ERROR park_not_at_home"))

    def test_park_via_home_measured_offset_single_start(self):
        actions=["ENABLE","SMOOTH","ENTRY_LINE","ENTRY_TURN","ENTRY_LOCK",
                 "PARK_TURN","PARK_TURN","PARK_TURN","PARK_LINE","PARK_LOCK"]
        rc,_,log=self.run_guest(actions,"enable-park-via-home",allow_enable=True,park_via_home=True)
        self.assertEqual(rc,0,log[-1600:])
        rows=log.splitlines()
        self.assertIn("PK FEATURE PARK_VIA_HOME_V1",rows)
        self.assertEqual([r.split()[3] for r in rows if r.startswith("PK DONE ")],
                         ["START" if a=="SMOOTH" else a for a in actions])
        pivots=[r for r in rows if r.startswith("PK PARK_PIVOT ")]
        self.assertEqual(len(pivots),1)
        home=(.6985918879508972,-.04050702229142189,.10345160961151123)
        home_q=(.4113519899581298,.911473835443835,.002097756193219379,.0007662099877919922)
        pivot=tuple(map(float,pivots[0].split()[2].split(",")))
        self.assertLess(math.dist(pivot[:3],home),1e-8)
        self.assertLess(math.dist(pivot[3:],home_q),1e-7)
        locked=next(i for i,row in enumerate(rows) if row.startswith("PK DONE ") and row.endswith(" ENTRY_LOCK"))
        self.assertEqual(rows[locked-1],pivots[0])
        self.assertTrue(any(r.startswith("PK PARK_JOINTS ") for r in rows[locked:]))
        self.assertEqual(rows[-1],"PK STOP_CONFIRMED")

    def test_park_via_home_rejects_unauthorized_sequences(self):
        entry=["SMOOTH","ENTRY_LINE","ENTRY_TURN","ENTRY_LOCK"]
        for actions,reason in ((["SMOOTH","PARK_TURN"],"home_first_required"),
                               (["SMOOTH","POWER"],"home_first_required"),
                               (["SMOOTH","ENTRY_LINE","ENTRY_LOCK"],"entry_orientation"),
                               (entry+["ENTRY_LINE"],"park_only"),
                               (entry+["OPEN"],"park_only"),
                               (entry+["PARK_LINE"],"park_turn_first")):
            with self.subTest(actions=actions):
                rc,_,log=self.run_guest(actions,"park-via-home",park_via_home=True)
                self.assertEqual(rc,2,log[-1600:])
                self.assertIn("PK ERROR "+reason,log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
                self.assertNotRegex(log,r"PK DONE \d+ (PARK_LINE|OPEN|POWER)\b")

    def test_home_first_line_then_turn_at_tcp(self):
        ops=["SMOOTH","ENTRY_LINE","ENTRY_TURN","ENTRY_TURN","ENTRY_LOCK","POWER"]
        rc,_,log=self.run_guest(ops,"home-first",home_first=True)
        self.assertEqual(rc,0,log[-1500:])
        self.assertNotIn("PK WRENCH ",log)
        self.assert_home_entry(log, (.6985918879508972,-.04050702229142189,.10345160961151123))
        line=self.rates(log)[0]
        self.assertNotIn("peak_mm_s",line)
        self.assertLessEqual(float(line["max_step_mm"]),.150001)
        length=math.dist((.681,-.051,.111),(.6985918879508972,-.04050702229142189,.10345160961151123))
        self.assertGreater(float(line["seconds"]),length/.010+.45)

    def test_stack9_home_direct_high_entry_then_stop(self):
        actions = ["ENABLE", "SMOOTH", "ENTRY_LINE", "ENTRY_TURN", "ENTRY_LOCK"]
        rc, _, log = self.run_guest(actions, "enable-park-via-home", allow_enable=True, stack9_home=True)
        self.assertEqual(rc, 0, log[-1500:])
        self.assert_home_entry(log, (.6984051861958523,-.04069468507627347,.14548415909660953),stack9=True)
        self.assertEqual([row.split()[3] for row in log.splitlines() if row.startswith("PK DONE ")],
                         ["ENABLE", "START", "ENTRY_LINE", "ENTRY_TURN", "ENTRY_LOCK"])
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_stack9_home_from_station_home_no_turn_or_io(self):
        rc, _, log = self.run_guest(["SMOOTH", "ENTRY_LINE"], "park", stack9_home=True)
        self.assertEqual(rc, 0, log[-1500:])
        self.assert_home_entry(log, (.6984051861958523,-.04069468507627347,.14548415909660953),stack9=True)
        self.assertEqual([row.split()[3] for row in log.splitlines() if row.startswith("PK DONE ")],
                         ["START", "ENTRY_LINE"])
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_stack9_home_brakes_with_delayed_velocity_from_recorded_start(self):
        actions=["SMOOTH","ENTRY_LINE","ENTRY_TURN","ENTRY_LOCK"]
        rc,_,log=self.run_guest(actions,"home-first-delayed",stack9_home=True)
        self.assertEqual(rc,0,log[-1800:])
        self.assert_home_entry(log,(.6984051861958523,-.04069468507627347,.14548415909660953),
                               stack9=True)
        self.assertEqual([row.split()[3] for row in log.splitlines() if row.startswith("PK DONE ")],
                         ["START","ENTRY_LINE","ENTRY_TURN","ENTRY_LOCK"])
        delayed=[row for row in log.splitlines() if row.startswith("PK FIXTURE_DELAY ")]
        self.assertEqual(len(delayed),1)
        samples=dict(item.split("=") for item in delayed[0].split()[2:])
        self.assertGreater(float(samples["peak_mm_s"]),15.)
        self.assertGreater(float(samples["braking_lag_mm_s"]),4.)
        self.assertLess(float(samples["braking_lag_mm_s"]),10.)
        self.assertNotIn("PK ERROR",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_stack9_home_rejects_non_entry_actions(self):
        entry = ["SMOOTH", "ENTRY_LINE", "ENTRY_LOCK"]
        for actions, reason in ((["SMOOTH", "POWER"], "home_first_required"),
                                (["SMOOTH", "STACK_UP .69 -.04 .14"], "home_first_required"),
                                (["SMOOTH", "ENTRY_LOCK"], "entry_xyz_not_reached"),
                                (entry + ["POWER"], "stack9_home_only")):
            with self.subTest(actions=actions):
                rc, _, log = self.run_guest(actions, "park", stack9_home=True)
                self.assertEqual(rc, 2, log[-1200:])
                self.assertIn("PK ERROR " + reason, log)
                self.assertNotRegex(log, r"PK DONE \d+ (POWER|STACK_UP)\b")
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def assert_home_entry(self, log, home, *, stack9=False):
        self.assertIn("PK FEATURE "+("STACK9_HOME_V10" if stack9 else "HOME_FIRST_V2"),log)
        home_q = (.4113519899581298,.911473835443835,.002097756193219379,.0007662099877919922)
        advertised = [row.split()[2] for row in log.splitlines() if row.startswith("PK HOME_TCP ")]
        self.assertEqual(len(advertised), 1)
        self.assertEqual(tuple(map(float, advertised[0].split(","))), home + home_q)
        at_xyz=False
        first=None
        for line in log.splitlines():
            if line.startswith("PK DONE ") and line.endswith(" ENTRY_LINE"):
                at_xyz=True
            if not line.startswith("PK STATE "):
                continue
            px,py,pz,x,y,z,w=map(float,line.split()[4:11])
            tcp=(px+.4*(x*z+w*y),py+.4*(y*z-w*x),pz+.2*(1-2*(x*x+y*y)))
            if at_xyz:
                self.assertLess(math.dist(tcp,home),1e-8)
            else:
                if first is None:
                    first=tcp
                    orientation=(x,y,z,w)
                    axis=[b-a for a,b in zip(first,home)]
                    length_sq=sum(d*d for d in axis)
                self.assertLess(math.dist((x,y,z,w),orientation),1e-14)
                u=sum((p-a)*d for p,a,d in zip(tcp,first,axis))/length_sq
                u=max(0., min(1.,u))
                self.assertLess(math.dist(tcp,[a+u*d for a,d in zip(first,axis)]),1e-8)
        self.assertTrue(at_xyz)
        self.assertLess(math.dist((x,y,z,w),home_q),1e-7)
        if stack9:
            line=self.rates(log)[0]
            length=math.dist(first,home)
            peak=min(.080,math.sqrt(length*.040))
            self.assertAlmostEqual(float(line["peak_mm_s"]),peak*1000,places=4)
            self.assertAlmostEqual(float(line["planned_s"]),length/peak+peak/.040,places=5)
            self.assertGreater(float(line["max_step_mm"]),.90*peak*5.)
            self.assertLessEqual(float(line["max_step_mm"]),.400001)
            for turn in self.rates(log)[1:]:
                self.assertNotIn("peak_mm_s",turn)

    def test_home_line_accepts_measured_start_below_home(self):
        rc,states,log=self.run_guest(["SMOOTH","ENTRY_LINE"],"home-first-low",home_first=True)
        self.assertEqual(rc,0,log[-1200:])
        self.assertRegex(log,r"PK DONE \d+ ENTRY_LINE\b")
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log[-1200:])
        self.assertEqual(states[-1][3:],states[0][3:])
        # Fixed orientation makes flange displacement equal to TCP displacement.
        self.assertAlmostEqual(states[-1][2]-states[0][2],.10345160961151123-.10143434177405883,places=8)

    def check_mode_history(self,event):
        history=event["mode_history"]
        self.assertGreaterEqual(len(history),3)
        self.assertLessEqual(len(history),33)
        times=[sample["guest_ns"] for sample in history]
        self.assertEqual(times,sorted(times))
        self.assertEqual([s["source"] for s in history],["guard"]*(len(history)-2)+["trigger","reread"])
        self.assertEqual(history[-2]["guest_ns"],event["guest_ns"])
        self.assertEqual(history[-3]["mode"],event["guard"]["expected_mode"])
        for sample,name in zip(history[-2:],("guard","status")):
            self.assertEqual(sample["stage"],event["stage"])
            for field in ("mode","mode_id","operational","connected","estop_released","recovery",
                          "fault","busy","stopped"):
                self.assertEqual(sample[field],event[name][field])

    def test_work_entry_153914_transient_unknown_during_traverse(self):
        rc,_,log=self.run_guest(["SMOOTH","ROUTE_STEP","ROUTE_STEP"],"route-work-unknown",work_entry=True)
        self.assertEqual(rc,2,log[-1400:])
        self.assertIn("PK ERROR unexpected_robot_mode",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
        self.assertEqual([r.split()[3] for r in log.splitlines() if r.startswith("PK DONE ")],
                         ["START","ROUTE_STEP"])
        event,=[json.loads(r[9:]) for r in log.splitlines()
                if r.startswith("PK TRACE ") and "CONTROLLER_STATUS_ERROR" in r]
        self.assertEqual(event["motion_op"],"STACK_ACROSS")
        self.assertEqual(event["read_phase"],"after_exchange")
        self.assertEqual(event["guard"]["mode_id"],-1)
        self.assertEqual(event["guard"]["mode"],"UNKNOWN")
        self.assertIs(event["guard"]["operational"],True)
        self.assertEqual(event["status"]["mode"],event["guard"]["expected_mode"])
        self.check_mode_history(event)
        self.assertEqual(len(event["mode_history"]),33)

    def test_home_turn_records_transient_mode_change_before_stop(self):
        rc, _, log = self.run_guest(["SMOOTH", "ENTRY_LINE", "ENTRY_TURN"],
                                    "home-first-mode-loss", home_first=True)
        self.assertEqual(rc, 2, log[-2200:])
        lines = log.splitlines()
        self.assertEqual(lines[-1], "PK STOP_CONFIRMED")
        self.assertIn("PK ERROR unexpected_robot_mode", lines)
        self.assertEqual([line.split()[3] for line in lines if line.startswith("PK DONE ")],
                         ["START", "ENTRY_LINE"])
        [(index, event)] = [(i, json.loads(line[9:])) for i, line in enumerate(lines)
                            if line.startswith("PK TRACE ") and "CONTROLLER_STATUS_ERROR" in line]
        self.assertLess(lines.index("PK FIXTURE_STOP io_writes=0"), index)
        self.assertEqual(event["capture_phase"], "before_stop")
        self.assertEqual(event["reason"], "unexpected_robot_mode")
        self.assertEqual(event["stage"], "active")
        self.assertEqual(event["motion_op"], "HOME_TURN")
        self.assertGreater(event["guest_unix_ns"], 0)
        self.assertGreater(event["motion_seq"], 0)
        self.assertIs(event["guard"]["operational"], True)
        self.assertEqual(event["guard"]["expected_mode"], "NRT_CARTESIAN_MOTION_FORCE_BASE")
        self.assertEqual(event["guard"]["mode"], "IDLE")
        self.check_mode_history(event)
        self.assertNotEqual(event["guard"]["mode_id"], event["guard"]["expected_mode_id"])
        self.assertIs(event["status"]["operational"], True)
        self.assertEqual(event["status"]["mode"], event["guard"]["expected_mode"])
        self.assertTrue(event["feedback_read_ok"])
        self.assertEqual(event["feedback"]["q_rad"], [0.] * 7)
        self.assertEqual(event["feedback"]["ext_wrench_base_N_Nm"], [1., 2., 3., .1, .2, .3])

    def test_home_first_gates(self):
        for ops in (["SMOOTH","POWER"],["SMOOTH","ENTRY_TURN"],["SMOOTH","ENTRY_LOCK"],
                    ["SMOOTH","ENTRY_LINE","ENTRY_LOCK"]):
            rc,_,log=self.run_guest(ops,"home-first",home_first=True)
            self.assertEqual(rc,2,log[-600:])
            self.assertIn("PK ERROR ",log)

    def test_home_first_base_radius_boundary(self):
        actions=["SMOOTH"]
        rc,_,log=self.run_guest(actions,"home-first-radius-limit",home_first=True)
        self.assertEqual(rc,0,log[-1200:])
        self.assertIn(" START\n",log)
        rc,_,log=self.run_guest(actions,"home-first-radius-over",home_first=True)
        self.assertEqual(rc,2,log[-1200:])
        self.assertIn("PK ERROR tcp_base_radius",log)
        self.assertNotIn("PK SWITCH",log)

    def test_keyboard_base_radius_start_and_goal(self):
        rc,_,log=self.run_guest(["START"],"keyboard-radius-over",keyboard=True)
        self.assertEqual(rc,2,log[-1200:])
        self.assertIn("PK ERROR tcp_base_radius",log)
        self.assertNotIn("PK SWITCH",log)
        rc,_,log=self.run_guest(["START","JOG X- 1","JOG X+ 1","JOG X+ 1"],
                                "keyboard-radius-limit",keyboard=True)
        self.assertEqual(rc,2,log[-1200:])
        self.assertIn("PK ERROR tcp_base_radius",log)
        self.assertEqual(sum(line.startswith("PK DONE ") and line.endswith(" JOG")
                             for line in log.splitlines()),2)

    def test_keyboard_jogs_in_base_and_explicit_io(self):
        # The fixture has a fixed 200 mm TCP offset. Flange and TCP must
        # translate identically, including when the first jog precedes POWER.
        wait = ["PONG"] * 16
        actions = (["ENABLE","START","JOG X+ 1","JOG X- 5","POWER"] + wait +
                   ["CLOSE"] + wait + ["JOG Y- 1","JOG Z+ 10","OPEN"] + wait +
                   ["JOG Z- 5","JOG Y+ 5"])
        rc, states, log = self.run_guest(actions,"enable-keyboard",keyboard=True,allow_enable=True)
        self.assertEqual(rc,0,log[-600:])
        self.assertIn("PK FEATURE KEYBOARD_V1",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log[-600:])
        done = [line.split()[3] for line in log.splitlines() if line.startswith("PK DONE ")]
        self.assertEqual(done,[x.split()[0] for x in actions if x!="PONG"])
        offsets = [(1,0,0),(-4,0,0),(-4,-1,0),(-4,-1,10),(-4,-1,5),(-4,4,5)]
        index = 0
        for line in log.splitlines():
            if line.startswith("PK STATE "):
                index += 1
            elif line.startswith("PK DONE ") and line.endswith(" JOG"):
                # First fresh ACTIVE state after each completion.
                for axis,mm in enumerate(offsets.pop(0)):
                    self.assertAlmostEqual(states[index][axis]-states[0][axis],mm*.001,places=9)
        self.assertFalse(offsets)
        for pose in states:
            self.assertEqual(pose[3:],states[0][3:])
        rc,_,log = self.run_guest(["START","POWER"] + wait + ["OPEN"],"keyboard",keyboard=True)
        self.assertEqual(rc,0,log[-600:])
        self.assertIn(" OPEN\n",log)

    def test_keyboard_rejects_invalid_requests(self):
        for actions in (["JOG X+ 1"], ["START","JOG A+ 1"], ["START","JOG X 1"],
                        ["START","JOG X+ 2"], ["START","JOG Y+ -5"], ["START","JOG Z+ 1.0"],
                        ["START","JOG X+ 1 extra"], ["START","HOME_BEGIN"], ["START","TURN 1 0 0"],
                        ["START","MOVE 1 0 0"], ["START","OPEN"], ["START","CLOSE"],
                        ["START","POWER","JOG X+ 1"], ["START","POWER","OPEN"]):
            with self.subTest(actions=actions):
                rc,_,log = self.run_guest(actions,"keyboard",keyboard=True)
                self.assertEqual(rc,2,log[-600:])
                self.assertIn("PK ERROR ",log)
                self.assertNotIn(" MOVING ",log)
        rc,_,log = self.run_guest(["START","JOG X+ 1"],"normal",keyboard=True)
        self.assertEqual(rc,2,log[-600:])
        self.assertIn("PK ERROR ",log)
        self.assertNotIn(" MOVING ",log)

    def test_keyboard_mid_jog_stop_or_busy(self):
        for reply in ("STOP","JOG Y+ 1","POWER"):
            with self.subTest(reply=reply):
                replies = iter(["PONG"]*8 + [reply])
                rc,states,log = self.run_guest(["START","JOG X+ 10"],"keyboard",
                                               keyboard=True,moving=lambda: next(replies,"STOP"))
                self.assertEqual(rc,0 if reply=="STOP" else 2,log[-600:])
                if reply!="STOP":
                    self.assertIn("PK ERROR ",log)
                self.assertGreater(states[-1][0],states[0][0])
                self.assertLess(states[-1][0]-states[0][0],.010)
                self.assertNotIn(" JOG\n",log)
                self.assertEqual(log.count("PK DONE "),1)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log[-600:])

    def test_one_inward_line_no_io_or_second_command(self):
        rc,states,log = self.run_guest(["START","INWARD","INWARD"],"inward",inward=True)
        self.assertEqual(rc,2,log[-600:])
        self.assertIn("PK FEATURE INWARD_V2",log)
        self.assertIn("PK ERROR inward_unavailable",log)
        self.assertEqual(log.count(" INWARD\n"),1)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
        # Fixed tool and rotation mean the measured flange translates by exactly
        # the same vector as the controlled TCP. The ray originates at the TCP.
        x,y=.6985918879508972,-.04050702229142189
        for i,value in enumerate((x,y)):
            self.assertAlmostEqual(states[-1][i]-states[0][i],-.300*value/math.hypot(x,y),places=9)
        for p in states:
            # The mock reconstructs flange height from the normalized tool
            # quaternion. One rounding bit can change even for fixed TCP Z.
            self.assertAlmostEqual(p[2],states[0][2],delta=1e-12)
            self.assertEqual(p[3:],states[0][3:])

    def test_inward_switch_samples(self):
        rc,_,log=self.run_guest(["ENABLE","START"],"enable-inward",allow_enable=True,inward=True)
        self.assertEqual(rc,0,log[-600:])
        self.assertEqual(log.count(" SETTLING "),3)
        self.assertEqual(log.count(" STARTING "),3)
        self.assertIn("PK REFERENCE ",log)
        for reply in ("PONG","STOP","INWARD"):
            rc,_,log=self.run_guest(["START"],"inward-persistent",starting=reply,inward=True)
            self.assertEqual(rc,0 if reply=="STOP" else 2,log[-600:])
            self.assertIn(" SETTLING ",log)
            self.assertNotIn("PK REFERENCE ",log)
            self.assertNotIn(" MOVING ",log)
            self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
            if reply=="PONG":
                self.assertIn("inward_home_angle_not_settled",log)

    def test_inward_fails_closed(self):
        for scene,actions,reason in (
            ("normal",["START"],"inward_not_at_home"),
            ("inward-bad-tool",["START"],"inward_wrong_tool"),
            ("inward",["SMOOTH"],"inward_only"),
            ("inward",["START","POWER"],"inward_only"),
            ("inward",["START","INWARD 1 0 0"],"unexpected_arguments"),
            ("inward",["INWARD"],"inward_unavailable"),
        ):
            rc,_,log=self.run_guest(actions,scene,inward=True)
            self.assertEqual(rc,2,log[-600:])
            self.assertIn("PK ERROR "+reason,log)
        rc,_,log=self.run_guest(["START","INWARD"],"inward",moving="STOP",inward=True)
        self.assertEqual(rc,0,log[-600:])
        self.assertNotIn(" INWARD\n",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_pick(self):
        rc, states, log = self.run_guest(
            ["START","POWER","OPEN","MOVE 1 0 -1","CLOSE","MOVE 0 0 1","OPEN"])
        self.assertEqual(rc, 0, log)
        self.assertEqual(log.count(" MOVE"), 2)
        self.assertEqual(log.count("PK DONE "), 7)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
        self.assertEqual(states[0][3:], (1,0,0,0))
        self.assertAlmostEqual(states[-1][0], .421)
        self.assertAlmostEqual(states[-1][2], .56)
        self.assertGreater(len(states), 20)

    # The fixture exercises the same fresh-state heartbeat and IO settling
    # delay as the actual guest. No shortcut is compiled into the controller.
    settle = ["PONG"]*15
    cycle_ready = (["CYCLE","POWER"] + settle + ["OPEN"] + settle +
                   ["HOME_BEGIN","HOME_DONE"])
    cycle_grip = ["DESCEND 0 0 -1","CLOSE"] + settle
    cycle_release = (["MOVE 0 0 6","MOVE 0 0 -6","OPEN"] + settle +
                     ["HOME_BEGIN","HOME_LIFT 0 0 1"])

    def test_cycle_does_three_picks_once_and_retains_one_reference(self):
        actions = self.cycle_ready.copy()
        for i, offset in enumerate((1,-1,2)):
            if i:
                actions.append("NEXT")
            actions += [f"MOVE {offset} 0 0"] + self.cycle_grip + self.cycle_release
            actions += [f"HOME_MOVE {-offset} 0 0","HOME_DONE"]
        rc, states, log = self.run_guest(actions)
        self.assertEqual(rc,0,log)
        self.assertIn("PK READY HOME_V2\nPK FEATURE CYCLE_V4\nPK STATE 1 IDLE",log)
        self.assertEqual(log.count("PK SWITCH "),1,log)
        self.assertEqual(log.count("PK REFERENCE "),1,log)
        completed = [line.split()[3] for line in log.splitlines() if line.startswith("PK DONE ")]
        self.assertEqual(completed,["START"]+[x.split()[0] for x in actions[1:] if x!="PONG"])
        self.assertLess(math.dist(states[0][:3],states[-1][:3]),1e-9)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_cycle_alignment_rejects_accumulated_sag_and_bounds_ramp(self):
        # Same biased feedback on every segment would formerly accumulate
        # 4.158 mm by the tenth segment, tripping the host's 4 mm limit.
        for start,count in (("CYCLE",2),("CYCLE2",10)):
            actions = [start]+self.cycle_ready[1:]+["ALIGN 0 -10 0"]*count
            rc,_,log = self.run_guest(actions,scenario="align-sag")
            self.assertEqual(rc,0,log[-500:])
            records = [json.loads(line[9:]) for line in log.splitlines() if line.startswith("PK TRACE ")]
            done = [x for x in records if x["event"]=="ALIGN_DONE"]
            self.assertEqual(len(done),count)
            for i,entry in enumerate(done,1):
                self.assertAlmostEqual(entry["command_tcp_m_xyzw"][2],.460,places=8)
                self.assertAlmostEqual(entry["tcp_m_xyzw"][2],.459538,places=8)
                self.assertAlmostEqual(entry["tcp_m_xyzw"][1],-.13-.01*i,places=8)
            avg = (done[-1]["guest_ns"]-done[0]["guest_ns"])/1.e9/(count-1)
            print(f"fixture {start} 10 mm average {avg:.3f} s, fixed z error 0.462 mm",flush=True)
            if start=="CYCLE2":
                self.assertTrue(1.5 <= avg < 2.6,avg)
            else:
                self.assertTrue(3. <= avg < 4.5,avg)

    def test_smooth_long_lines_and_slow_approach(self):
        ready = ["SMOOTH"] + self.cycle_ready[1:]
        rc, states, log = self.run_guest(ready+["ALIGN 70 0 0","DESCEND 0 0 -40"])
        self.assertEqual(rc,0,log[-500:])
        rates = [dict(x.split("=") for x in line.split()[2:])
                 for line in log.splitlines() if line.startswith("PK RATE ")]
        self.assertEqual([x["op"] for x in rates],["ALIGN","DESCEND"])
        for rate in rates:
            self.assertLessEqual(float(rate["max_step_mm"]),.15001)
            self.assertGreater(float(rate["hz"]),65)
        self.assertAlmostEqual(states[-1][0]-states[0][0],.070,places=8)
        self.assertAlmostEqual(states[-1][2]-states[0][2],-.040,places=8)
        steps = [(b[0]-a[0])*1000 for a,b in zip(states,states[1:])
                 if .005 < a[0]-states[0][0] < .065]
        self.assertGreater(len(steps),380)
        self.assertGreater(min(steps),0.)
        near = [(a[2]-b[2])*1000 for a,b in zip(states,states[1:])
                if a[2]-states[-1][2] < .019]
        self.assertLessEqual(max(near),.07501)
        print("fixture SMOOTH",rates,flush=True)

    def test_smooth_rejects_oversize_and_obeys_stop(self):
        for action in ("ALIGN 411 0 0","HOME_MOVE 421 0 0","HOME_LIFT 0 0 121",
                       "DESCEND 0 0 -91","MOVE 13 0 0"):
            rc,_,log = self.run_guest(["SMOOTH",action])
            self.assertEqual(rc,2,log[-500:])
            self.assertIn("PK ERROR step_limit",log)
        ready = ["SMOOTH"] + self.cycle_ready[1:]
        rc,_,log = self.run_guest(ready+["ALIGN 200 0 0"],moving="STOP")
        self.assertEqual(rc,0,log[-500:])
        self.assertNotIn(" ALIGN\n",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_smooth_align_finishes_despite_transient_position_and_angle_lag(self):
        ready = ["SMOOTH"] + self.cycle_ready[1:]
        rc,states,log = self.run_guest(ready+["ALIGN 12 0 0"],"align-catchup")
        self.assertEqual(rc,0,log[-1000:])
        lagged = [p for p in states if p[1]-states[0][1] > .0004]
        self.assertGreater(len(lagged),5)
        self.assertGreater(abs(lagged[0][6]),math.sin(math.radians(.5)))
        self.assertAlmostEqual(states[-1][0]-states[0][0],.012,places=9)
        self.assertEqual(states[-1][1:],states[0][1:])
        self.assertRegex(log,r"PK DONE \d+ ALIGN")
        self.assertNotIn("TCP_FOLLOWING_LIMIT",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_cycle_limits_and_illegal_transitions(self):
        for actions,reason in (
                (["START","NEXT"],"cycle_next_unavailable"),
                (self.cycle_ready+["ALIGN 11 0 0"],"step_limit"),
                (self.cycle_ready+["DESCEND 0 0 -1","ALIGN 1 0 0"],"align_not_allowed"),
                (["CYCLE","NEXT"],"cycle_next_unavailable"),
                (["CYCLE","POWER","OPEN"],"cycle_io_settling"),
                (self.cycle_ready[:-2]+["MOVE 0 0 1"],"cycle_home_first"),
                (self.cycle_ready+["CLOSE"],"cycle_descent_first"),
                (self.cycle_ready+self.cycle_grip+["OPEN"],"cycle_return_first"),
                (self.cycle_ready+self.cycle_grip+["MOVE 6 0 0"],"cycle_vertical_only"),
                (self.cycle_ready+self.cycle_grip+["MOVE 0 0 1"],"cycle_lift_invalid"),
                (self.cycle_ready+self.cycle_grip+["MOVE 0 0 6","MOVE 0 0 -2"],"cycle_return_invalid")):
            with self.subTest(reason=reason):
                rc, _, log = self.run_guest(actions)
                self.assertEqual(rc,2,log)
                self.assertIn("PK ERROR "+reason,log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log)

    def test_cycle_fourth_pick_is_rejected(self):
        single = self.cycle_grip+self.cycle_release+["HOME_DONE","NEXT"]
        rc, _, log = self.run_guest(self.cycle_ready+single*3)
        self.assertEqual(rc,2,log)
        self.assertIn("PK ERROR cycle_next_unavailable",log)
        self.assertEqual(sum(line.endswith(" NEXT") for line in log.splitlines()),2)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_not_started(self):
        for scenario in ("wrong-id","busy","disabled","estop","nan","short"):
            rc, states, log = self.run_guest(scenario=scenario)
            self.assertEqual(rc, 2, log)
            self.assertFalse(states, log)
            self.assertIn("PK NOT_STARTED", log)
        rc, _, log = self.run_guest()
        self.assertEqual(rc, 0, log)
        self.assertIn("PK NOT_STARTED", log)

    def test_startup_diagnostics_and_warmup(self):
        for scenario, reason in (("offline","disconnected"),("startup-fault","fault"),
                                 ("recovery","recovery"),("estop","estop_not_released"),
                                 ("not-stopped","not_stopped"),("busy","busy"),
                                 ("moving","not_stationary"),("stuck-cold","telemetry_not_ready"),
                                 ("disabled","not_operational")):
            rc, states, log = self.run_guest(["ENABLE"],scenario,
                                             allow_enable=scenario != "disabled")
            self.assertEqual(rc,2,log)
            self.assertFalse(states,log)
            self.assertNotIn("PK READY",log)
            self.assertIn("PK ERROR " + reason,log)
            self.assertTrue(log.endswith("PK NOT_STARTED"),log)
            snapshots = [json.loads(line[9:]) for line in log.splitlines() if line.startswith("PK TRACE ")]
            faults = [s for s in snapshots if s["event"] == "CONTROLLER_NOT_OPERATIONAL"]
            if reason == "not_operational":
                self.assertEqual(len(faults), 1)
                self.assertIs(faults[0]["guard"]["operational"], False)
                self.assertEqual(faults[0]["status"]["mode"], "IDLE")
                self.assertIsNone(faults[0]["set_mode_request_guest_ns"])
                self.assertIsNone(faults[0]["set_mode_return_guest_ns"])
                self.assertIsNone(faults[0]["stop_call_guest_ns"])
                self.assertIs(faults[0]["mode_history"][-2]["mode_read"], False)
                self.assertEqual(faults[0]["mode_history"][-1]["mode"], "IDLE")
            else:
                self.assertEqual(faults, [])
            if reason in ("disconnected", "fault", "recovery", "estop_not_released", "not_stopped", "busy"):
                [event] = [s for s in snapshots if s["event"] == "CONTROLLER_STATUS_ERROR"]
                self.assertEqual(event["reason"], reason)
                self.assertEqual(event["capture_phase"], "before_stop")
        for scenario in ("normal","cold"):
            rc, _, log = self.run_guest(scenario=scenario,allow_enable=True)
            self.assertEqual(rc,0,log)
            self.assertIn("PK STATE 1 IDLE",log)
            self.assertNotIn("ENABLE",log)

    def test_explicit_enable_then_independent_start(self):
        rc, _, log = self.run_guest(["PONG","ENABLE","START","POWER","OPEN"],
                                    "disabled",allow_enable=True)
        self.assertEqual(rc,0,log)
        self.assertIn("PK STATE 1 DISABLED",log)
        self.assertIn("PK STATE 3 ENABLING",log)
        self.assertEqual(log.count(" ENABLE"),1,log)
        self.assertLess(log.index("PK DONE 2 ENABLE"),log.index(" IDLE "))
        self.assertLess(log.index(" IDLE "),log.index(" START"))
        self.assertEqual(log.count("PK DONE "),4,log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log)
        rc, _, log = self.run_guest(["ENABLE"],"disabled",allow_enable=True)
        self.assertEqual(rc,0,log)
        self.assertIn("PK DONE 1 ENABLE",log)
        self.assertNotIn(" ACTIVE ",log)
        self.assertEqual(log.count("PK DONE "),1,log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log)

    def test_enable_rejections(self):
        for op in ("STOP","START","POWER","stale-enable","invalid","timeout","EOF"):
            rc, _, log = self.run_guest([op],"disabled",allow_enable=True)
            self.assertEqual(rc,0 if op=="STOP" else 2,log)
            self.assertNotIn(" ENABLING ",log)
            self.assertNotIn("PK DONE",log)
            self.assertTrue(log.endswith("PK NOT_STARTED"),log)
        rc, _, log = self.run_guest(["ENABLE"],"enable-race",allow_enable=True)
        self.assertEqual(rc,2,log)
        self.assertIn("PK ERROR fault",log)
        self.assertTrue(log.endswith("PK NOT_STARTED"),log)
        for op in ("STOP","timeout","EOF","ENABLE","START","OPEN"):
            rc, _, log = self.run_guest(["ENABLE"],"disabled",allow_enable=True,enabling=op)
            self.assertEqual(rc,0 if op=="STOP" else 2,log)
            self.assertNotIn("PK DONE",log)
            self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log)
        rc, _, log = self.run_guest(["ENABLE","ENABLE"],"disabled",allow_enable=True)
        self.assertEqual(rc,2,log)
        self.assertEqual(log.count("PK DONE "),1,log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log)

    def test_stack9_joint_feedback_required_before_first_command(self):
        for scenario in ("joint-missing", "joint-nan"):
            rc,states,log=self.run_guest([],scenario,stack_batch=True)
            self.assertEqual(rc,2,log)
            self.assertEqual(states,[])
            self.assertIn("PK ERROR invalid_feedback",log)
            self.assertNotIn("PK DONE",log)

    def test_stack9_enable_settles_then_checks_new_home_line(self):
        actions = ["ENABLE"] + ["PONG"]*6 + ["SMOOTH","ENTRY_LINE"]
        rc,_,log = self.run_guest(actions, "enable-stack9-shift", stack9_home=True, allow_enable=True)
        self.assertEqual(rc,0,log[-1600:])
        self.assertIn("PK FEATURE STACK9_HOME_V10",log)
        lines = log.splitlines()
        rows = self.wrench_rows(log)
        self.assertTrue(all(r["seq"]==0 and r["read_phase"]=="warmup" for r in rows[:3]))
        self.assertIsNone(rows[0]["ext_wrench_tcp_N_Nm"])
        self.assertFalse(any(r["force_limit_hit"] or r["torque_limit_hit"] for r in rows))
        # The final STATE receives STOP, so its before-read is the last sample.
        pairs = [("enable_before","enable_after"),("start_before","start_after"),
                 ("before_exchange","after_exchange")]
        observed = {}
        first_ns = {}
        for row in rows[3:]:
            observed.setdefault(row["seq"],[]).append(row["read_phase"])
            first_ns.setdefault(row["seq"],row["guest_ns"])
        states = [s.split() for s in lines if s.startswith("PK STATE ")]
        self.assertEqual(len(observed),len(states))
        for i,fields in enumerate(states):
            phase = fields[3]
            before,after = pairs[0 if phase in ("DISABLED","ENABLING") else 1 if phase=="STARTING" else 2]
            if phase in ("IDLE","ACTIVE"):
                self.assertEqual(int(fields[12]),first_ns[int(fields[2])])
            reads=observed[int(fields[2])]
            ticks=len(reads)//2 if phase=="MOVING" else 1
            self.assertGreater(ticks,0)
            self.assertEqual(reads,[before] if i==len(states)-1 else [before,after]*ticks)
        summary, = [row for row in lines if row.startswith("PK ENABLE_STABLE ")]
        stats = dict(item.split("=") for item in summary.split()[2:])
        self.assertAlmostEqual(float(stats["shift_mm"]),3.,places=5)
        self.assertGreaterEqual(float(stats["duration_ms"]),500.)
        self.assertEqual(float(stats["peak_mm_s"]),8.)
        self.assertEqual([row.split()[3] for row in lines if row.startswith("PK DONE ")],
                         ["ENABLE","START","ENTRY_LINE"])
        self.assertLess(log.index(summary),log.index("PK DONE 1 ENABLE"))
        self.assertLess(log.index("PK DONE 1 ENABLE"),log.index("PK SWITCH "))
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_stack9_release_records_spike_before_ready_and_waits_for_fresh_quiet_window(self):
        rc,_,log = self.run_guest(["ENABLE"], "enable-stack9-spike", stack9_home=True, allow_enable=True)
        self.assertEqual(rc,0,log[-1600:])
        self.assertNotIn("PK SPEED_LIMIT",log)
        self.assertIn("PK BRAKE_RELEASE samples=9 ready_seen=1 peak_mm_s=35.26559 peak_rad_s=0.08515937",log)
        summary, = [row for row in log.splitlines() if row.startswith("PK ENABLE_STABLE ")]
        self.assertGreaterEqual(float(dict(x.split("=") for x in summary.split()[2:])["duration_ms"]),500.)
        self.assertIn("PK DONE 1 ENABLE",log)
        self.assertNotIn("PK SWITCH",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log[-1600:])

    def test_stack9_release_never_masks_first_ready_or_subsequent_speed_violation(self):
        for suffix,bit in (("first-ready",1),("ready-loss",0)):
            rc,_,log = self.run_guest(["ENABLE"], "enable-stack9-"+suffix,
                                      stack9_home=True, allow_enable=True)
            self.assertEqual(rc,2,log[-1200:])
            self.assertIn("PK SPEED_LIMIT",log)
            self.assertIn(f"operational={bit} ready_seen=1",log)
            self.assertIn("PK ERROR speed_limit",log)
            self.assertNotIn("PK DONE",log)
            self.assertNotIn("PK SWITCH",log)

    def test_stack9_brake_release_preserves_feedback_validation_and_other_workflows(self):
        rc,_,log = self.run_guest(["ENABLE"], "enable-stack9-bad-velocity",
                                  stack9_home=True, allow_enable=True)
        self.assertEqual(rc,2,log)
        self.assertIn("PK ERROR invalid_feedback",log)
        self.assertNotIn("PK DONE",log)
        rc,_,log = self.run_guest(["ENABLE"], "enable-stack9-speed",home_first=True, allow_enable=True)
        self.assertEqual(rc,2,log)
        self.assertIn("PK ERROR speed_limit",log)
        self.assertNotIn("PK BRAKE_RELEASE",log)

    def test_stack9_enable_second_read_resets_window(self):
        rc,_,log = self.run_guest(["ENABLE"], "enable-stack9-velocity", stack9_home=True, allow_enable=True)
        self.assertEqual(rc,0,log[-1600:])
        self.assertIn("peak_rad_s=0.04",log)
        self.assertGreaterEqual(log.count(" ENABLING "),19)
        self.assertIn("PK DONE 1 ENABLE",log)

    def test_stack9_enable_rejects_motion_and_io_while_settling(self):
        for cmd in ("SMOOTH","ENTRY_LINE","OPEN","ENABLE","STOP","EOF"):
            rc,_,log = self.run_guest(["ENABLE"], "enable-stack9-shift", stack9_home=True,
                                     allow_enable=True,enabling=cmd)
            self.assertEqual(rc,0 if cmd=="STOP" else 2,log)
            self.assertNotIn("PK DONE",log)
            self.assertNotIn("PK SWITCH",log)
            self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log)

    def test_stack9_enable_keeps_speed_load_drift_and_route_guards(self):
        for scenario,reason in (("speed","speed_limit"), ("force","wrench_limit"),
                                ("shift-over","enable_pose_shift"), ("route","entry_outside_overhead_envelope")):
            rc,_,log = self.run_guest(["ENABLE"], "enable-stack9-"+scenario, stack9_home=True,allow_enable=True)
            self.assertEqual(rc,2,log[-1200:])
            if scenario=="force":
                event=self.wrench_trip(log)
                self.assertEqual(event["force_N"],11.)
                self.assertEqual(event["read_phase"],"enable_before")
                self.assertEqual(event["stage"],"enabling")
            self.assertIn("PK ERROR "+reason,log)
            self.assertNotIn("PK DONE",log)
            self.assertNotIn("PK SWITCH",log)
            self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log)

    def assert_enable_timeout(self, scenario):
        rc,_,log = self.run_guest(["ENABLE"],scenario,stack9_home=True,allow_enable=True)
        self.assertEqual(rc,2,log[-800:])
        self.assertIn("timeout",log)
        self.assertNotIn("PK DONE",log)
        self.assertNotIn("PK SWITCH",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log[-800:])

    def test_stack9_enable_continuous_velocity_timeout(self):
        self.assert_enable_timeout("enable-stack9-moving")

    def test_stack9_enable_unstable_pose_timeout(self):
        self.assert_enable_timeout("enable-stack9-unsteady")

    def test_enable_fails_closed(self):
        for scenario, reason in (("enable-fault","fault"),("enable-throws","enable_failed"),
                                 ("enable-moving","not_stationary"),("enable-stuck","timeout")):
            rc, _, log = self.run_guest(["ENABLE"],scenario,allow_enable=True)
            self.assertEqual(rc,2,log)
            self.assertIn(reason,log)
            self.assertNotIn("PK DONE",log)
            self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log)

    def test_brake_release_and_slow_switch(self):
        rc, _, log = self.run_guest(["ENABLE","START"], "enable-transition", allow_enable=True)
        self.assertEqual(rc, 0, log)
        self.assertIn("PK DONE 1 ENABLE", log)
        self.assertLess(log.index("PK DONE 1 ENABLE"), log.index("PK SWITCH "), log)
        self.assertIn(" ACTIVE ", log)
        self.assertEqual(log.count("PK DONE "), 2, log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"), log)
        rc, _, log = self.run_guest(["START"], "switch-slow", cancel_switch=True)
        self.assertEqual(rc, 0, log)
        self.assertIn("PK SWITCH 1", log)
        self.assertNotIn("PK DONE", log)
        self.assertNotIn(" ACTIVE ", log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"), log)

    def test_switch_failures(self):
        for scenario, reason in (("switch-timeout","mode_switch_timeout"),
                                 ("switch-deviation","start_deviation"),
                                 ("switch-late","start_deviation"),
                                 ("switch-unstable","unstable_start_reference"),
                                 ("switch-tcp-only","start_deviation"),
                                 ("switch-speed","speed_limit"), ("switch-fault","fault"),
                                 ("switch-force","wrench_limit"), ("switch-throws","switch_failed")):
            with self.subTest(scenario=scenario):
                rc, _, log = self.run_guest(["START","POWER"], scenario)
                self.assertEqual(rc, 2, log)
                self.assertIn("PK SWITCH 1", log)
                self.assertIn("PK ERROR " + reason, log)
                self.assertNotIn("PK REFERENCE ", log)
                if scenario == "switch-late":
                    self.assertEqual(log.count(" STARTING "), 3, log)
                self.assertNotIn("PK DONE", log)
                self.assertNotIn(" ACTIVE ", log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"), log)

    def test_switch_confirmation_accepts_only_heartbeat_or_stop(self):
        for op in ("STOP", "START", "POWER", "invalid", "timeout", "EOF"):
            with self.subTest(op=op):
                rc, _, log = self.run_guest(["START"], starting=op)
                self.assertEqual(rc, 0 if op == "STOP" else 2, log)
                self.assertIn(" STARTING ", log)
                self.assertNotIn("PK DONE", log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"), log)

    def test_turn_uses_new_pivot_once_after_rigid_shift(self):
        rc, states, log = self.run_guest(
            ["START", "POWER", "OPEN", "TURN -2.1672123 2.0014195 -0.0032801",
             "TURN 0 0 .5"], "switch-offset")
        self.assertEqual(rc, 0, log)
        self.assertEqual(log.count(" TURN"), 2, log)
        self.assertEqual(log.count("PK REFERENCE "), 1, log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"), log)
        self.assertAlmostEqual(math.dist(states[0][:3], states[1][:3]), .00136160, delta=1.e-6)
        for state in states[1:]:
            self.assertLess(math.dist(state[:3], (.420632, -.130008, .558794)), 1.e-9)
        # Check the first turn's actual rotation before the second starts.
        first = log.index(" TURN\n")
        first_done = log[:first].count("PK STATE ")
        angle = math.degrees(2*math.acos(abs(states[first_done-1][3])))
        self.assertAlmostEqual(angle, 2.95, places=6)

    def test_locked_reference_and_first_command_trace(self):
        rc, states, log = self.run_guest(
            ["PONG", "START", "POWER", "OPEN", "TURN 0 .4 0"], "switch-transient")
        self.assertEqual(rc, 0, log)
        self.assertIn("PK DONE 8 TURN", log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"), log)
        lines = log.splitlines()
        refs = [line for line in lines if line.startswith("PK REFERENCE ")]
        self.assertEqual(len(refs), 1)
        ref = dict(field.split("=", 1) for field in refs[0].split()[2:])
        self.assertEqual((int(ref["start_seq"]), int(ref["sample_seq"])), (2, 5))
        self.assertLess(lines.index(refs[0]), lines.index("PK DONE 2 START"))
        tcp = list(map(float, ref["tcp_m_xyzw"].split(",")))
        flange = list(map(float, ref["flange_m_xyzw"].split(",")))
        self.assertLess(math.dist(tcp, (.420632, -.130008, .458794, 1, 0, 0, 0)), 1e-10)
        self.assertLess(math.dist(flange, states[4]), 1e-10)
        self.assertLess(math.dist(flange[:3], list(map(float, ref["flange_xyz_m"].split(",")))), 1e-10)
        # The same measured motion must cross the old 2.5 mm guard only when
        # measured against the wrong, pre-switch reference.
        self.assertGreater(max(math.dist(s[:3], states[0][:3]) for s in states), .0025)
        self.assertAlmostEqual(max(math.dist(s[:3], flange[:3]) for s in states[4:]), .00125)
        self.assertLess(math.dist(states[-1][:3], flange[:3]), 1e-10)

        traces = [json.loads(line[len("PK TRACE "):]) for line in lines if line.startswith("PK TRACE ")]
        events = [t["event"] for t in traces]
        self.assertEqual(events[0], "PRE_SWITCH")
        self.assertEqual(traces[0]["seq"], 2)
        for pose in ("tcp_m_xyzw", "flange_m_xyzw"):
            self.assertLess(math.dist(traces[0][pose], list(map(float, ref["pre_"+pose].split(",")))), 1e-10)
        self.assertEqual([t["seq"] for t in traces if t["event"] == "SWITCH_SAMPLE"],
                         [3, 3, 4, 4, 5, 5])
        self.assertEqual(events.count("LOCKED"), 1)
        self.assertLess(events.index("SWITCH_SAMPLE"), events.index("LOCKED"))
        self.assertLess(events.index("LOCKED"), events.index("TURN_BEGIN"))
        self.assertLess(events.index("TURN_BEGIN"), events.index("SENT"))
        locked = traces[events.index("LOCKED")]
        self.assertEqual(locked["seq"], 5)
        self.assertLess(math.dist(locked["tcp_m_xyzw"], tcp), 1e-10)
        self.assertLess(math.dist(locked["flange_m_xyzw"], flange), 1e-10)
        self.assertEqual(traces[events.index("TURN_BEGIN")]["seq"], 8)
        self.assertEqual(traces[events.index("SENT")]["seq"], 9)
        last_ns, previous, recovered, transient = 0, None, False, False
        for t in traces:
            self.assertIsInstance(t["guest_ns"], int)
            self.assertGreaterEqual(t["guest_ns"], last_ns)
            last_ns = t["guest_ns"]
            self.assertLess(math.dist(t["flange_m_xyzw"], states[t["seq"]-1]), 1e-9)
            if t["event"] == "SENT":
                previous = t
            for key in ("tcp_m_xyzw","flange_m_xyzw"):
                commanded = t["command_"+key]
                if previous is None:
                    self.assertIsNone(commanded)
                else:
                    self.assertEqual(len(commanded), 7)
                    self.assertEqual(commanded, previous["command_"+key])
            if t["event"] == "FEEDBACK" and previous is not None:
                self.assertGreater(t["seq"], previous["seq"])
                # The unperturbed fixture follows the last issued target exactly.
                dz = .00125 if 11 <= t["seq"] <= 14 else 0.
                for key in ("tcp_m_xyzw","flange_m_xyzw"):
                    actual = list(t[key])
                    actual[2] += dz
                    self.assertLess(math.dist(actual, previous["command_"+key]), 1e-9)
                if dz:
                    transient = True
                elif transient:
                    recovered = True
        self.assertTrue(transient and recovered)

    def test_home_start_and_finish_use_separate_lines_and_tcp_rotation(self):
        actions = ["START", "POWER", "OPEN", "HOME_BEGIN", "HOME_LIFT 0 0 1", "HOME_MOVE 1 0 0",
                   "HOME_TURN 0 .3 0", "HOME_DONE", "TURN 0 -.3 0",
                   "DESCEND 0 0 -1", "CLOSE", "OPEN", "HOME_BEGIN", "HOME_LIFT 0 0 1",
                   "HOME_MOVE -.5 0 0", "HOME_TURN .2 0 0", "HOME_DONE", "PONG"]
        rc, _, log = self.run_guest(actions)
        self.assertEqual(rc,0,log)
        self.assertIn("PK READY HOME_V2",log)
        self.assertEqual(log.count("PK DONE "),len(actions)-1)
        done = [line.split()[3] for line in log.splitlines() if line.startswith("PK DONE ")]
        self.assertEqual(done,[step.split()[0] for step in actions[:-1]])
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
        trace = [json.loads(line[9:]) for line in log.splitlines() if line.startswith("PK TRACE ")]
        self.assertEqual([x["event"] for x in trace if x["event"] in ("HOME_BEGIN","HOME_DONE")],
                         ["HOME_BEGIN","HOME_DONE"]*2)
        steps = [x for x in trace if x["event"]=="HOME_STEP_DONE"]
        self.assertEqual(len(steps),6)
        for i in (2,5):
            step = steps[i]
            self.assertLess(math.dist(step["tcp_m_xyzw"][:3],steps[i-1]["tcp_m_xyzw"][:3]),1e-10)
            self.assertLess(math.dist(step["flange_m_xyzw"],step["command_flange_m_xyzw"]),1e-10)
            self.assertGreater(math.dist(step["flange_m_xyzw"][:3],steps[i-1]["flange_m_xyzw"][:3]),.00025)
        turn = next(x for x in trace if x["event"]=="TURN_BEGIN")
        self.assertLess(math.dist(turn["command_flange_m_xyzw"],steps[2]["flange_m_xyzw"]),1e-10)
        self.assertLess(math.dist(steps[3]["tcp_m_xyzw"][:3],steps[2]["tcp_m_xyzw"][:3]),.001)

    def test_home_lift_bias_and_interrupt(self):
        rc, states, log = self.run_guest(["START","POWER","OPEN","HOME_BEGIN"]+["HOME_LIFT 0 0 1"]*4+
                                         ["HOME_DONE"],"down-residual")
        self.assertEqual(rc,0,log)
        self.assertAlmostEqual(states[-1][0],.42+.001064652,places=9)
        self.assertAlmostEqual(states[-1][2],.564,places=9)
        for scene, moving, reason in (("normal","STOP",None),("force","PONG","wrench_limit"),
                                      ("tcp-over","PONG","movement_timeout")):
            rc, _, log = self.run_guest(["START","POWER","OPEN","HOME_BEGIN","HOME_LIFT 0 0 1",
                                         "HOME_DONE","CLOSE"],scene,moving=moving)
            self.assertEqual(rc,2 if reason else 0,log)
            if reason:
                self.assertIn("PK ERROR "+reason,log)
            self.assertNotRegex(log,r"PK DONE \d+ (?:HOME_LIFT|HOME_DONE|CLOSE)")
            self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_home_rejects_illegal_entry_interleaving_and_motion(self):
        for prefix in ([],["POWER"],["POWER","OPEN","CLOSE"],["POWER","OPEN","CLOSE","OPEN"],
                       ["POWER","OPEN","MOVE 1 0 0"],["POWER","OPEN","TURN 0 .3 0"],
                       ["POWER","OPEN","DESCEND 0 0 -1"]):
            with self.subTest(prefix=prefix):
                rc, _, log = self.run_guest(["START"]+prefix+["HOME_BEGIN"])
                self.assertEqual(rc,2,log)
                self.assertIn("PK ERROR home_unavailable",log)
                self.assertNotIn("HOME_BEGIN",log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"))
        rc, _, log = self.run_guest(["START","POWER","OPEN","HOME_BEGIN"],"io-failure")
        self.assertEqual(rc,2,log)
        self.assertIn("PK ERROR write_failed",log)
        self.assertNotIn("HOME_BEGIN",log)
        for steps, reason in (
                (["HOME_MOVE 1 0 0"],"home_not_started"),
                (["HOME_DONE"],"home_not_started"),
                (["HOME_BEGIN","HOME_BEGIN"],"home_busy"),
                (["HOME_BEGIN","HOME_DONE","HOME_BEGIN"],"home_unavailable"),
                (["HOME_BEGIN","HOME_DONE","CLOSE","HOME_BEGIN"],"home_unavailable"),
                (["HOME_BEGIN","HOME_DONE","CLOSE","OPEN","HOME_BEGIN","HOME_DONE","CLOSE"],"home_complete"),
                (["HOME_BEGIN","POWER"],"home_exclusive"),
                (["HOME_BEGIN","OPEN"],"home_exclusive"),
                (["HOME_BEGIN","CLOSE"],"home_exclusive"),
                (["HOME_BEGIN","MOVE 0 0 1"],"home_exclusive"),
                (["HOME_BEGIN","TURN 0 .5 0"],"home_exclusive"),
                (["HOME_BEGIN","HOME_MOVE 1 0 0","HOME_LIFT 0 0 1"],"home_order"),
                (["HOME_BEGIN","HOME_TURN .1 0 0","HOME_MOVE 1 0 0"],"home_order"),
                (["HOME_BEGIN","HOME_LIFT 0 0 1","HOME_LIFT 0 0 -1"],"home_lift_axis_changed"),
                (["HOME_BEGIN","HOME_LIFT 0 0 10.01"],"step_limit"),
                (["HOME_BEGIN","HOME_MOVE 10.01 0 0"],"step_limit"),
                (["HOME_BEGIN","HOME_TURN 0 0 2.96"],"step_limit")):
            with self.subTest(steps=steps):
                rc, _, log = self.run_guest(["START","POWER","OPEN"]+steps)
                self.assertEqual(rc,2,log)
                self.assertIn("PK ERROR "+reason,log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_descend_keeps_alignment_demand_across_four_biased_steps(self):
        # The fixture reports a constant +0.692722 mm TCP error and an
        # independent +1.064652 mm flange error after the first MOVE.
        # PK STATE publishes the flange. Only TCP residuals feed old MOVE.
        for op, inherited in (("MOVE", 4), ("DESCEND", 0)):
            with self.subTest(op=op):
                rc, states, log = self.run_guest(
                    ["START", "POWER", "OPEN", "MOVE 1 0 0"] + [op+" 0 0 -1"]*4,
                    "down-residual")
                self.assertEqual(rc, 0, log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"), log)
                self.assertEqual(log.count("PK DONE "), 8, log)
                expected_x = .421 + .001064652 + inherited*.000692722
                self.assertAlmostEqual(states[-1][0], expected_x, places=9)
                self.assertAlmostEqual(states[-1][2], .556, places=9)
                if op == "DESCEND":
                    ends = [json.loads(line[len("PK TRACE "):]) for line in log.splitlines()
                            if line.startswith('PK TRACE {"event":"DESCEND_DONE"')]
                    self.assertEqual(len(ends), 4)
                    for end in ends:
                        self.assertAlmostEqual(end["command_tcp_m_xyzw"][0], .421, places=10)
                        self.assertAlmostEqual(end["tcp_m_xyzw"][0], .421692722, places=10)
                    # Cover every interpolated sample, not just the endpoint.
                    first = log[:log.index(" MOVE\n")].count("PK STATE ")
                    for state in states[first:]:
                        self.assertAlmostEqual(state[0], expected_x, places=9)
                        self.assertAlmostEqual(state[1], -.13, places=9)

    def test_descend_projects_feedback_on_tilted_axis_only(self):
        # A tilted table normal has a component along the injected X bias.
        # Projection keeps the axial part for each step, even for a shorter D.
        rc, states, log = self.run_guest(
            ["START", "POWER", "OPEN", "MOVE 1 0 0",
             "DESCEND .02 0 -2", "DESCEND .01 0 -1"], "down-residual")
        self.assertEqual(rc, 0, log)
        self.assertEqual(log.count(" DESCEND\n"), 2, log)
        scale = .003 + 2*.000692722*.01/(1+.01**2)
        self.assertAlmostEqual(states[-1][0], .421 + .001064652 + .01*scale, places=10)
        self.assertAlmostEqual(states[-1][2], .56 - scale, places=10)

    def test_descend_rejects_changed_axis_oversize_or_reverse_progress(self):
        for scene, steps, reason in (
                ("normal", ["DESCEND 0 0 -1", "DESCEND .02 0 -1"], "descent_axis_changed"),
                ("normal", ["DESCEND 0 0 -1", "DESCEND 0 0 1"], "descent_axis_changed"),
                ("normal", ["DESCEND 0 0 -10.01"], "step_limit"),
                ("normal", ["DESCEND 0 0 -1", "MOVE 1 0 0"], "descent_in_progress"),
                ("normal", ["CLOSE", "OPEN", "DESCEND 0 0 -1"], "descent_not_allowed"),
                ("tcp-within", ["MOVE 1 0 0", "DESCEND 0 0 -1"], "descent_no_progress"),
                ("tcp-over", ["DESCEND 0 0 -1"], "movement_timeout")):
            with self.subTest(scene=scene, steps=steps):
                rc, _, log = self.run_guest(["START", "POWER", "OPEN"]+steps, scene)
                self.assertEqual(rc, 2, log)
                self.assertIn("PK ERROR "+reason, log)
                self.assertEqual(log.count("PK DONE "), 3+len(steps)-1, log)
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"), log)

    def test_tcp_arrival_accepts_recorded_h_d_v_and_independent_flange_offset(self):
        for command, scenario in (("MOVE 0 0 -10", "stage-residual"),
                                  ("MOVE 0 0 -10", "down-residual"),
                                  ("TURN -.0041582 -.3677665 .0102529", "turn-residual"),
                                  ("TURN 0 .2 0", "turn-flange-angle"),
                                  ("MOVE 0 0 -5", "tcp-within"),
                                  ("TURN 0 .2 0", "turn-tcp-within"),
                                  ("TURN 0 .2 0", "turn-within")):
            with self.subTest(scenario=scenario):
                rc, _, log = self.run_guest(["START", "POWER", "OPEN", command], scenario)
                self.assertEqual(rc, 0, log)
                self.assertRegex(log, r"PK DONE \d+ " + command.split()[0])
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"), log)

    def test_unsettled_endpoint_blocks_next_action(self):
        rc,_,log=self.run_guest(["START","POWER","OPEN","MOVE 0 0 -5","CLOSE"],"tcp-over")
        self.assertEqual(rc,2,log[-1000:])
        self.assertIn("PK ERROR movement_timeout",log)
        residual, = [line for line in log.splitlines() if line.startswith("PK RESIDUAL ")]
        fields=dict(item.split("=") for item in residual.split()[2:])
        self.assertAlmostEqual(float(fields["tcp_mm"]),2.001,places=5)
        self.assertNotRegex(log,r"PK DONE \d+ (?:MOVE|CLOSE)")
        self.assertNotIn("TCP_FOLLOWING_LIMIT",log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_keyboard_and_inward_keep_independent_following_checks(self):
        for scene, mode, action, phase, mm in (
                ("inward-tcp-over","inward","INWARD","before_exchange",2.001),
                ("keyboard-tcp-over-second","keyboard","JOG X+ 5","after_exchange",2.1)):
            with self.subTest(scene=scene):
                rc, _, log = self.run_guest(["START",action],scene,**{mode:True})
                self.assertEqual(rc, 2, log)
                self.assertIn("PK ERROR following_limit", log)
                self.assertNotRegex(log, r"PK DONE \d+ (?:INWARD|JOG)")
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"), log)
                fault, = [json.loads(line[len("PK TRACE "):]) for line in log.splitlines()
                          if line.startswith("PK TRACE ") and "TCP_FOLLOWING_LIMIT" in line]
                self.assertEqual(fault["read_phase"], phase)
                self.assertEqual(fault["reference_kind"], "sent")
                self.assertEqual(fault["seq"], fault["reference_seq"]+1)
                self.assertLess(fault["motion_seq"],fault["reference_seq"])
                self.assertAlmostEqual(fault["tcp_mm"], mm)
                self.assertAlmostEqual(fault["tcp_deg"], 0.)
                self.assertAlmostEqual(math.dist(fault["tcp_m_xyzw"][:3],
                                                 fault["command_tcp_m_xyzw"][:3])*1000, mm)

    def test_align_uses_last_sent_tcp_and_keeps_independent_envelope(self):
        for scene in ("align-residual", "deviation", "rotate"):
            with self.subTest(scene=scene):
                rc, _, log = self.run_guest(["START","POWER","OPEN","MOVE -9.816552 1.906327 -.035092"], scene)
                self.assertEqual(rc, 0, log)
                self.assertRegex(log, r"PK DONE \d+ MOVE")
                self.assertTrue(log.endswith("PK STOP_CONFIRMED"), log)
        for scene,reason in (("flange-envelope","measured_envelope"),("tcp-rotate","movement_timeout")):
            rc, _, log = self.run_guest(["START","POWER","OPEN","MOVE 0 0 -5"],scene)
            self.assertEqual(rc,2,log)
            self.assertIn("PK ERROR "+reason,log)
            self.assertNotRegex(log,r"PK DONE \d+ MOVE")
            self.assertTrue(log.endswith("PK STOP_CONFIRMED"),log)
            if scene == "tcp-rotate":
                self.assertRegex(log,r"PK RESIDUAL .*aligned=0")
                self.assertNotIn("TCP_FOLLOWING_LIMIT",log)

    def test_turn_arrival_still_requires_tcp_angle(self):
        rc, _, log = self.run_guest(["START", "POWER", "OPEN", "TURN 0 .2 0"], "turn-tcp-angle")
        self.assertEqual(rc, 2, log)
        self.assertIn("PK ERROR movement_timeout", log)
        self.assertRegex(log, r"PK RESIDUAL .*tcp_mm=.* aligned=0 quiet=1 settled=0")
        self.assertNotIn("flange_mm=", log)
        self.assertNotRegex(log, r"PK DONE \d+ TURN")
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"), log)

    def test_turn_pivots_around_flange_then_translates(self):
        for tool in ("normal","long-tool"):
            rc, states, log = self.run_guest(
                ["START","POWER","OPEN","TURN 0 1 0","TURN 0 0 0.5","MOVE 1 0 0"],tool)
            self.assertEqual(rc,0,log)
            self.assertRegex(log,r"PK DONE \d+ TURN")
            self.assertEqual(log.count(" TURN"),2)
            self.assertIn(" MOVE",log)
            # Rz(0.5) Ry(1) Rx(180). Verify multiplication order and xyzw fields.
            v, u = math.radians(.25), math.radians(.5)
            expected = (math.cos(v)*math.cos(u), math.sin(v)*math.cos(u),
                        -math.cos(v)*math.sin(u), math.sin(v)*math.sin(u))
            for real, target in zip(states[-1][3:],expected):
                self.assertAlmostEqual(real,target,places=8)
            for state in states:
                self.assertAlmostEqual(state[1],-.13,places=8)
                self.assertAlmostEqual(state[2],.56,places=8)
                if abs(state[4]-expected[1]) > 1.e-8:
                    self.assertAlmostEqual(state[0],.42,places=8)
            self.assertAlmostEqual(states[-1][0],.421)

    def test_turn_phase_and_limits(self):
        for suffix in (["TURN 0 0 0"], ["TURN 2 2 2"], ["TURN nan 0 0"],
                       ["CLOSE", "TURN 0 1 0"], ["CLOSE","OPEN","TURN 0 1 0"],
                       ["MOVE .25 0 0","TURN 0 1 0"]):
            rc, _, log = self.run_guest(["START","POWER","OPEN"] + suffix)
            self.assertEqual(rc,2,log)
            self.assertNotIn(" TURN",log)
            self.assertIn("PK STOP_CONFIRMED",log)
        for mode in ("STOP", "timeout"):
            rc, _, log = self.run_guest(["START","POWER","OPEN","TURN 0 3 0"],moving=mode)
            self.assertEqual(rc,0 if mode=="STOP" else 2,log)
            self.assertNotRegex(log,r"PK DONE \d+ TURN")
            self.assertTrue(log.endswith("PK STOP_CONFIRMED"))

    def test_rejected(self):
        for commands in (["POWER"],["START","invalid"],["START","OPEN"],["START","START"],
                         ["START","POWER","CLOSE"],["START","POWER","POWER"],["START","stale"],
                         ["START","POWER","OPEN","OPEN"],["START","POWER","OPEN","MOVE 9 9 0"],
                         ["START","POWER","OPEN","MOVE nan 0 0"],["START","EOF"],["START","timeout"]):
            rc, _, log = self.run_guest(commands)
            self.assertEqual(rc, 2, log)
            self.assertIn("PK ERROR", log)
            self.assertIn("PK STOP_CONFIRMED" if commands[0]=="START" else "PK NOT_STARTED", log)
            self.assertNotRegex(log,r"PK DONE \d+ MOVE")

    def test_control_failure(self):
        actions = ["START","POWER","OPEN","MOVE 1 0 0"]
        for scene in ("io-failure","force","torque","fault","disconnect"):
            rc, _, log = self.run_guest(actions,scene)
            self.assertEqual(rc, 3 if scene=="disconnect" else 2, log)
            if scene in ("force","torque"):
                self.assertIn("PK ERROR wrench_limit",log)
            self.assertNotRegex(log,r"PK DONE \d+ MOVE")
            self.assertIn("PK STOP_UNCONFIRMED" if scene=="disconnect" else "PK STOP_CONFIRMED",log)
        for op, code in (("STOP",0),("CLOSE",2),("timeout",2)):
            rc, _, log = self.run_guest(actions,moving=op)
            self.assertEqual(rc, code, log)
            self.assertNotRegex(log,r"PK DONE \d+ MOVE")
            self.assertIn("PK STOP_CONFIRMED",log)

    def test_stop_failure_before_and_after_return(self):
        for scene in ("stop-fails","stop-poll-disconnect"):
            with self.subTest(scene=scene):
                rc,_,log=self.run_guest(["START"],scene)
                self.assertEqual(rc,3,log)
                self.assertTrue(log.endswith("PK STOP_UNCONFIRMED"))
                event=self.stop_diagnostic(log.splitlines())
                if scene=="stop-fails":
                    self.assertEqual((event["outcome"],event["phase"]),("exception","stop"))
                    self.assertIn("stop_failed",event["error"])
                    self.assertIs(event["stop_returned"],False)
                    self.assertEqual(event["polls"],0)
                else:
                    self.assertEqual((event["outcome"],event["phase"]),("disconnected","poll"))
                    self.assertIs(event["stop_returned"],True)
                    self.assertEqual(event["polls"],1)
                    self.assertIs(event["post_status"]["connected"],False)

    def test_stop_confirmation_still_requires_idle_mode(self):
        rc,_,log=self.run_guest(["START"],"stop-poll-mode")
        self.assertEqual(rc,3,log)
        self.assertTrue(log.endswith("PK STOP_UNCONFIRMED"))
        event=self.stop_diagnostic(log.splitlines())
        self.assertEqual((event["outcome"],event["phase"]),("timeout","poll"))
        self.assertIs(event["stop_returned"],True)
        self.assertGreaterEqual(event["elapsed_ms"],5000.)
        self.assertGreater(event["polls"],4)
        self.assertIs(event["post_status"]["stopped"],True)
        self.assertEqual(event["post_status"]["mode"],"NRT_CARTESIAN_MOTION_FORCE_BASE")


if __name__ == "__main__":
    unittest.main()
