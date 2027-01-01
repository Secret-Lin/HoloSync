"""Stopped-only evidence for an external observation. No motion decisions here."""
from copy import deepcopy
import math


def question(veto):
    hit = veto["hit"]
    xyz = hit["xyz_mm"]
    if (hit.get("blocked") is not True or not math.isfinite(veto["observed_at_s"])
            or len(xyz)!=3 or not all(map(math.isfinite,xyz))):
        raise ValueError("Invalid blocked observation")
    return dict(scope="external_obstacle", items=[], observed_at_s=veto["observed_at_s"],
                object_id=hit.get("object_id"), xyz_mm=list(xyz),
                image_capture_times_s=deepcopy(hit.get("image_capture_times_s",{})),
                motion_authorized=False, entry_authorized=False)


def diagnose(feed, veto, layout):
    """Read only the exact sensor samples. Missing files never imply free space."""
    from pathlib import Path
    import time
    unavailable = dict(classification="unverified", framing="unavailable",
                       depth_consistency="insufficient", motion_authorized=False)
    if not getattr(feed,"event_requests",None):
        return unavailable
    try:
        from .stack9_event_frames import load_event_frames
        from .stack9_hand_evidence import diagnose_candidate, HandModels
        root = Path(feed.cfg["acquisition"]["d1_evidence_dir"])
        hit = veto.get("first_hit",veto["hit"])
        deadline = time.monotonic()+.45
        while True:
            frames = load_event_frames(root, hit)
            if set(hit.get("sensors",())) <= frames.keys() or time.monotonic()>=deadline:
                break
            time.sleep(.025)
        if not frames:
            return unavailable
        if getattr(feed,"review_models",None) is None:
            feed.review_models = HandModels()
        evidence = diagnose_candidate(feed.cfg, hit, frames, models=feed.review_models,
                                      cube_side_mm=layout["cube_side_m"]*1000)
        return dict(evidence,diagnosed_xyz_mm=hit["xyz_mm"],same_observation=hit==veto["hit"])
    except Exception as exc:
        # Optional explanation only. Keep the independently latched obstacle.
        return dict(unavailable, diagnostic_error=str(exc)[:220])


def guidance(veto, report, last_blue=None):
    hit = veto["hit"]
    classification = (report or {}).get("classification") if (report or {}).get("same_observation",True) else "unverified"
    title = {"possible_hand":"疑似手部", "possible_person":"疑似人体"}.get(
        classification, "疑似手部或障碍物")
    site = last_blue["site"] if last_blue else None
    full = sorted(s for s in last_blue["before"] if s!=site) if site else []
    actions = ["在工作区外核对标记处。点位为触发时的估计，画面可能不同步。",
               "确认人、手、手柄和其他障碍已远离路径。保持方块原位。"]
    if site:
        actions.append(f"核对 {site} 底红中绿，{'、'.join(full)} 均红绿蓝，剩一块散蓝。")
    actions.append("无法确定时请取消。")
    return dict(category="external_obstacle", title=f"停止复核 · {title}", site=site, full=full,
                actions=actions, manual_move=False, observation=question(veto),
                diagnosis=classification, markers=[dict(kind="concern",label="异常点",
                site="TOP",layer=0,color=hit.get("color","red"),xyz_mm=list(hit["xyz_mm"]))],
                done="确认后 DONE 重新采集，风险仍在会继续拦截。READY 后检查新计划再授权 RESUME。")
