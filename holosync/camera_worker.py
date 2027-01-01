"""One owning process per camera. Only anonymous detections and timestamps cross the pipe."""
import multiprocessing as mp
import signal
import time


def _parallel_detection(camera, parallel, spec, side, evidence, events=None):
    from .cube_multiview import extract_regions
    from .cube_depth_support import attach_depth

    start = time.perf_counter()
    frame, raw = camera.read_color_depth()
    read = time.perf_counter()
    try:
        parallel.submit(frame, raw)
        masks = []
        detections = extract_regions(frame, spec, side, component_masks=masks)
        detected = time.perf_counter()
        z = parallel.take(frame)
        if z is not None:
            try:
                attach_depth(frame, spec, side, detections, masks, z)
            except Exception as exc:
                # A partial annotation must never reach fusion as valid depth.
                for region in detections:
                    region.pop("depth", None)
                    region.pop("depth_parts", None)
                    region.pop("emitter_patch", None)
                    region.pop("surface_range", None)
                frame.metadata.update(parallel_depth_status="attachment_error",
                                      parallel_depth_error=str(exc)[:160])
        attached = time.perf_counter()
        if events is not None:
            events.remember(frame, raw)
    finally:
        submit = time.perf_counter()
        if evidence is not None:
            evidence.submit(frame, raw_depth=raw)
    frame.metadata["_camera_perf"] = dict(read=(read-start)*1000,
        detect=(detected-read)*1000, depth_attach=(attached-detected)*1000,
        event_cache=(submit-attached)*1000, archive_submit=(time.perf_counter()-submit)*1000)
    return frame, detections


def _worker(tx, stop, ready, slots, spec, opts, mapper, front, side):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # The parent drains workers on Ctrl+C.
    import cv2
    from .color_sort_hardware import RealSenseCamera, detect_frame, read_for_frontend
    cv2.setNumThreads(opts.get("opencv_threads",1))
    camera = evidence = parallel = events = None
    try:
        probe = None
        if "_qr_startup" in opts:
            from .stack_qr import CameraProbe
            codes, links = opts["_qr_startup"]
            probe = CameraProbe(links[spec["sensor_id"]], codes)
        camera = RealSenseCamera(spec,opts,mapper)
        if front["mode"] == "rgb_multiview" and front.get("parallel_depth") is True:
            from .parallel_depth import ParallelDepth
            parallel = ParallelDepth()
        color_only = front["mode"] in ("rgb_tabletop", "rgb_multiview") and parallel is None
        info = camera.start(color_only=color_only)
        if opts.get("d1_evidence_dir") and opts.get("d1_evidence_hz"):
            from .d1_images import EvidenceWriter
            evidence = EvidenceWriter(opts["d1_evidence_dir"],spec["sensor_id"],opts["d1_evidence_hz"])
        request = opts.get("_stack9_event_requests", {}).get(spec.get("sensor_id"))
        if request is not None and opts.get("d1_evidence_dir") and front["mode"] == "rgb_multiview":
            from .stack9_event_frames import EventFrames
            events = EventFrames(opts["d1_evidence_dir"], spec["sensor_id"], request)
        from .fast_projection import available
        tx.send(("start",dict(info, execution="camera_process", parallel_depth=parallel is not None,
                              opencv_threads=cv2.getNumThreads(),
                              native_projection_available=available(), fast_color=front.get("fast_color",False))))
        # Wait until the service has completed the common warmup. Do not
        # queue the earliest camera's frames while other devices start.
        while not ready.wait(timeout=.25):
            if stop.is_set():
                return
        dropped = 0
        previous_send = None
        while not stop.is_set():
            try:
                if parallel is not None:
                    frame, detections = _parallel_detection(camera, parallel, spec, side, evidence, events)
                else:
                    start = time.perf_counter()
                    frame = read_for_frontend(camera,front)
                    read = time.perf_counter()
                    if evidence is not None:
                        evidence.submit(frame)
                    submitted = time.perf_counter()
                    detections = detect_frame(frame,spec,side,front)
                    detected = time.perf_counter()
                    if events is not None:
                        events.remember(frame)
                    if front["mode"] == "rgb_multiview":
                        frame.metadata["_camera_perf"] = dict(read=(read-start)*1000,
                            archive_submit=(submitted-read)*1000, detect=(detected-submitted)*1000,
                            event_cache=(time.perf_counter()-detected)*1000)
            except ValueError as exc:
                packet = ("rejected",str(exc))
            else:
                if probe is not None and probe.sample(frame,spec):
                    probe = None
                frame.rgb = frame.depth = frame.points_optical = frame.native_color_rgb = None
                packet = ("frame",(frame,detections))
            if not slots.acquire(False):
                dropped += 1
                continue
            # The next packet reports the completed send, not an estimated
            # duration. Never substitute transport time for image exposure.
            sending = time.perf_counter()
            if packet[0] == "frame" and "_camera_perf" in frame.metadata:
                frame.metadata["_camera_perf"].update(before_send_perf_s=sending,
                                                      previous_send=previous_send)
            tx.send((packet,dropped))
            previous_send = (time.perf_counter()-sending)*1000
            dropped = 0
    except Exception as exc:
        # After the consumer has stopped there is nobody left to receive a
        # packet. Closing its pipe may interrupt the last send during teardown.
        try:
            tx.send(("fatal",f"{type(exc).__name__}: {exc}"))
        except OSError:
            if not stop.is_set():
                raise
    finally:
        try:
            if camera is not None:
                camera.close()
        finally:
            tx.close()
            if parallel is not None:
                parallel.close()
            if evidence is not None:
                evidence.close()
            if events is not None:
                events.close()


class IsolatedCamera:
    """Blocking start/read/close used from the parent's asyncio thread pool."""
    def __init__(self, spec, opts, mapper, front, side):
        if opts.get("save_rgbd"):
            raise ValueError("Isolated workers do not export images")
        ctx = mp.get_context("spawn")
        self.spec = spec
        self.stop = ctx.Event()
        self.ready = ctx.Event()
        self.slots = ctx.BoundedSemaphore(2)
        self.reader,self.writer = ctx.Pipe(duplex=False)
        self.process = ctx.Process(target=_worker, name="capture-"+spec["sensor_id"],daemon=True,
            args=(self.writer,self.stop,self.ready,self.slots,spec,opts,mapper,front,side))

    def start(self, *, color_only=False):
        self.process.start()
        self.writer.close()
        if not self.reader.poll(20):
            raise RuntimeError(f"{self.spec['sensor_id']} worker startup timeout")
        kind, info = self.reader.recv()
        if kind != "start":
            raise RuntimeError(f"{self.spec['sensor_id']} startup failed: {info}")
        return info

    def receive(self):
        if not self.ready.is_set():
            self.ready.set()
        if not self.reader.poll(.25):
            if not self.process.is_alive():
                raise RuntimeError(f"{self.spec['sensor_id']} worker exited")
            return None
        try:
            packet,drops = self.reader.recv()
        except EOFError as e:
            raise RuntimeError(f"{self.spec['sensor_id']} worker disconnected") from e
        if packet == "fatal":
            raise RuntimeError(f"{self.spec['sensor_id']} worker failed: {drops}")
        self.slots.release()
        if packet[0] == "frame":
            timing = packet[1][0].metadata.get("_camera_perf")
            if timing is not None:
                timing["read_pipe_perf_s"] = time.perf_counter()
        return packet,drops

    def close(self):
        self.stop.set()
        self.writer.close()
        # Called after FramePipeline.close() has drained all readers. Release
        # a pending worker send before joining so it can close the SDK, drain
        # the archive queue and write summary.json within the existing timeout.
        self.reader.close()
        if self.process.pid is not None:
            self.process.join(3)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()
            self.process.close()
