"""Verify the two fixed, equal-payload QR codes once, without moving a goal.

Each camera rectifies the expected code area in its own RGB frame. The three
finder rings provide an independent measurement of image displacement. Payload
bytes and images never leave the camera worker.
"""
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .cube_rgb_tabletop import camera_geometry
from .spatial import RigidTransform


_UNIT = np.float32([[0,0],[1,0],[1,1],[0,1]])
_FINDERS = np.float32([[0,0],[14,0],[14,14]])[:,None,:]+7*_UNIT
_GRID = np.stack(np.meshgrid(np.arange(21)+.5,np.arange(21)+.5),axis=-1).astype(np.float32)
_PIX = 10
_PAD = 4
SAMPLES = 3


def payload_digest(tag):
    """Validate one saved tag's identity without requesting camera frames."""
    values = {key for row in tag["qr_payload_sha256_first12"].values() for key in row}
    if len(values) != 1:
        raise ValueError("Ambiguous QR reference")
    return values.pop()


def reference(layout, world):
    record = layout["layout_evidence"]["qr_reference"]
    raw = (Path(__file__).resolve().parents[1]/record["path"]).read_bytes()
    if sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("QR reference checksum mismatch")
    tags = json.loads(raw)["tags"]
    inv = RigidTransform(**world["ots_from_workcell"]).inverse()
    codes = {}
    for tag in ("A","B"):
        t = tags[tag]
        codes[tag] = dict(digest=payload_digest(t),
                          corners_m=[inv.point(np.array(p)*.001) for p in t["corners_ots_mm"]])
    return codes


def _finder_fit(gray):
    """Fit observed finder vertices on a rectified version-1 code, canonical A/B axes."""
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    contours, tree = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    rings = {}
    for j, contour in enumerate(contours):
        child = tree[0,j,2]
        if child < 0 or tree[0,child,2] < 0 or not 35*_PIX**2 < cv2.contourArea(contour) < 65*_PIX**2:
            continue
        pts = cv2.approxPolyDP(contour, .035*cv2.arcLength(contour,True), True).reshape(-1,2)
        if len(pts) != 4:
            continue
        pts = cv2.cornerSubPix(gray,np.float32(pts),(4,4),(-1,-1),(3,30,.01))
        centers = (_FINDERS.mean(axis=1)+_PAD)*_PIX
        dist = np.linalg.norm(centers-pts.mean(axis=0),axis=1)
        i = int(dist.argmin())
        if dist[i] > 3*_PIX or i in rings:
            return None
        expected = (_FINDERS[i]+_PAD)*_PIX
        order = np.linalg.norm(expected[:,None]-pts,axis=2).argmin(axis=1)
        if len(set(order)) != 4:
            return None
        rings[i] = pts[order]
    if len(rings) != 3:
        return None
    fit,_ = cv2.findHomography(_FINDERS.reshape(-1,2),np.vstack([rings[i] for i in range(3)]))
    return fit


def locate(gray, expected_px, digest):
    anchor = (21*_UNIT+_PAD)*_PIX
    H = cv2.getPerspectiveTransform(np.float32(expected_px),anchor)
    patch = cv2.warpPerspective(gray,H,((21+2*_PAD)*_PIX,)*2)
    fit = _finder_fit(patch)
    if fit is None:
        return None
    uv = cv2.perspectiveTransform(_GRID,fit)
    values = cv2.remap(patch,uv,None,cv2.INTER_LINEAR)
    _, binary = cv2.threshold(values,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    qr = np.repeat(np.repeat(np.pad(binary,3,constant_values=255),10,axis=0),10,axis=1)
    payload,_,_ = cv2.QRCodeDetector().detectAndDecodeBytes(qr)
    if not payload or sha256(payload).hexdigest()[:12] != digest:
        return None
    return cv2.perspectiveTransform((21*_UNIT)[None],np.linalg.solve(H,fit))[0]


def observe_codes(frame, spec, codes):
    rgb, K, origin, rot = camera_geometry(frame,spec)
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    result = {}
    for tag, ref in codes.items():
        xyz = np.array(ref["corners_m"])
        q = (xyz-origin) @ rot @ K.T
        if np.any(q[:,2] <= 0):
            continue
        expected = q[:,:2]/q[:,2:3]
        measured = locate(gray,expected,ref["digest"])
        if measured is None or not np.isfinite(measured).all():
            continue
        rays = np.column_stack([measured,np.ones(4)]) @ np.linalg.inv(K).T @ rot.T
        result[tag] = dict(origin=origin.tolist(),rays=(rays/np.linalg.norm(rays,axis=1)[:,None]).tolist(),
                           rms_px=float(np.sqrt(np.mean(np.sum((measured-expected)**2,axis=1)))))
    return result


def evaluate(codes, captures):
    """Triangulate measured corners. Do not silently re-register a shifted code."""
    report = dict(valid=False, codes={}, corner_limit_mm=5., reprojection_limit_px=5.)
    for tag,ref in codes.items():
        directions = []
        origins = []
        errors = {}
        for sensor, frames in captures.items():
            seen = [r[tag] for r in frames if tag in r]
            if len(seen) < SAMPLES:
                continue
            directions.append(np.median([x["rays"] for x in seen],axis=0))
            origins.append(seen[0]["origin"])
            errors[sensor] = float(np.median([x["rms_px"] for x in seen]))
        if len(origins) < 2:
            report["reason"] = f"QR {tag} needs two independently decoded views. Uncover both QR codes."
            return report
        rays = np.array(directions)
        rays /= np.linalg.norm(rays,axis=-1,keepdims=True)
        proj = np.eye(3)-rays[:,:,:,None]*rays[:,:,None,:]
        A = proj.sum(axis=0)
        if np.linalg.eigvalsh(A).min() < .01:
            raise ValueError("Degenerate QR viewing angles")
        rhs = np.einsum("scij,sj->ci", proj, origins)
        measured = np.linalg.solve(A,rhs[...,None])[...,0]
        delta = np.linalg.norm(measured-ref["corners_m"],axis=1)*1000
        report["codes"][tag] = dict(median_rms_px=errors, corner_differences_mm=delta.tolist(),
                                     measured_workcell_m=measured.tolist())
        if (not np.isfinite(delta).all() or max(delta)>report["corner_limit_mm"]
                or max(errors.values())>report["reprojection_limit_px"]):
            report["reason"] = f"QR {tag} differs from the registered layout. Check codes and camera poses."
            return report
    report.update(valid=True,reason="QR A/B verified at fixed positions")
    return report


class CameraProbe:
    """Bounded sampling on request. The normal per-frame path resumes after one reply."""
    def __init__(self,pipe,codes):
        self.pipe,self.codes = pipe,codes
        self.start = None
        self.frames = []

    def sample(self,frame,spec):
        if self.start is None:
            if not self.pipe.poll():
                return False
            self.start = self.pipe.recv()
        if frame.observed_at_s <= self.start:
            return False
        self.frames.append(observe_codes(frame,spec,self.codes))
        if len(self.frames)<6 and any(sum(t in f for f in self.frames)<SAMPLES for t in self.codes):
            return False
        self.pipe.send(self.frames)
        return True


def request(pipes, codes, seconds, failure):
    cutoff = time.monotonic()
    for p in pipes.values():
        p.send(cutoff)
    captures = {}
    for sensor,p in pipes.items():
        while not p.poll(.05):
            if failure() or time.monotonic()>cutoff+seconds:
                raise RuntimeError(f"QR check did not receive {sensor}: {failure() or 'timeout'}")
        captures[sensor] = p.recv()
    return evaluate(codes,captures)
