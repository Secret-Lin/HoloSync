"""Stack9 read-only visual prompts at a *stopped* takeover, with offline replay.

Points are projected from OTS into native RGB frames. A projection locates a
hypothesis only. No prompt, image, or annotation feeds back into the planner.
"""
from collections import Counter
from contextlib import suppress
import json
import math
import os
from pathlib import Path
import re
import threading
import time

import numpy as np

from holosync.spatial import RigidTransform
from tools import stack9_review_notice as notice


_COLORS = {"red": "红", "green": "绿", "blue": "蓝"}
_INK = {"source": "#ffdc41", "site": "#51fff2", "concern": "#ff739d", "stage": "#a4ff72",
        "green": "#b0ff55", "reference": "#d6e7ff"}
_WATCH = "在工位外核对。未确认停机并隔离前，禁止进入。系统不实时监护人员。"
_DONE = "检查后撤离，回终端输入 DONE 复扫。仍有疑问按 Esc 结束。"
_ATTEST = "仅在逐项核实无误且已撤离后输入 DONE。看不清或不符按 Esc。"
_MANUAL_RECHECK = "本步未启动。人员撤离后输入 DONE 复扫，不授权运动。若已代放，请勿重复搬块。"


def _read(path):
    if path.is_file():
        with suppress(OSError, ValueError):
            return json.loads(path.read_text(encoding="utf-8-sig"))
    return {}


def _point(xyz, scale=1.):
    if xyz is not None and len(xyz) == 3 and all(math.isfinite(x) for x in xyz):
        return [float(x)*scale for x in xyz]


def _reference(layout, site, level):
    for s in layout.get("sites", ()):
        if site == s["id"]:
            return _point([x + n*(level-.5)*layout["cube_side_m"] for x,n in
                           zip(s["surface_center_xyz"], layout["table_normal_xyz"])], 1000.)


def _placement_mm(move, key="place_center_ots_m"):
    """Manual placement is above the observed support, without robot placement bias."""
    if "nominal_stack" in move:
        from holosync.stack9_nominal import placement_reference
        target = _point(placement_reference(move),1000.)
        if not target:
            raise ValueError("Missing nominal trial support reference")
        return target
    return _point(move.get(key),1000.)


def _manual_placement(layout, selected):
    """Only label a complete, cancelled proposal. Never pick a substitute from the image."""
    if not selected:
        return
    site, level, color = (selected.get(k) for k in ("site", "layer", "color"))
    order = ("red", "green", "blue")
    if (tuple(layout.get("layers_bottom_to_top", order)) != order or
            type(level) is not int or not 1 <= level <= len(order) or order[level-1] != color):
        return
    source = _point(selected.get("source_center_ots_m"), 1000.)
    place = _point(selected.get("place_center_ots_m"), 1000.)
    target = _reference(layout, site, level)
    if not (source and place and target):
        return
    # Reject labels from another layout or a source already inside a goal stack.
    if (math.dist(place, target) > 1000*layout.get("max_stack_offset_m", layout["cube_side_m"]/2)
            or any(math.dist(source, _reference(layout, s["id"], n)) < 1000*layout["cube_side_m"]
                   for s in layout["sites"] for n in (1,2,3))):
        return
    if "nominal_stack" in selected:
        place = _placement_mm(selected)
        if math.dist(place,target)>1000*layout.get("max_stack_offset_m",layout["cube_side_m"]/2):
            return
    return site, level, color, source, place


def _history_focus(layout, holds):
    """Point to a neighbourhood only. No historical point identifies a current obstacle."""
    counts = Counter()
    levels = {"red": 1, "green": 2, "blue": 3}
    for record in holds:
        color, xyz = record.get("color"), _point(record.get("xyz_mm"))
        if color not in levels or not xyz or not layout.get("sites"):
            continue
        level = levels[color]
        distances = [(math.dist(xyz, _reference(layout, site["id"], level)), site["id"])
                     for site in layout["sites"]]
        # Display labels only. Reject ambiguous, elevated and distant projections.
        nearby = [name for distance, name in distances if distance <= 1000*layout["cube_side_m"]]
        if len(nearby)==1:
            counts[nearby[0], level, color] += 1
    best = counts.most_common(2)
    if best and (len(best)==1 or best[0][1]>best[1][1]):
        return best[0][0]


def _gap_description(prediction, hit):
    """Use the named phase and obstacle, not the minimum over unrelated bodies."""
    from holosync.twin_tool import Tool
    first = prediction.get("first") or {}
    if not (hit and hit.get("id") and hit["id"]==first.get("obstacle") and
            first.get("part","").startswith("finger_") and first.get("gap_mm") is not None):
        return []
    phase = {"down_to_source":"下探取块", "grip":"合爪", "lift_loaded":"抬升",
             "carry":"搬运", "lower_to_support":"下降放块", "release":"松爪",
             "withdraw":"撤回夹爪"}.get(first.get("phase"),"规划动作")
    name = (hit.get("site") or "散放") + " " + _COLORS.get(hit.get("color"),"") + "块"
    gap = first["gap_mm"]
    lines = [f"{phase}时，夹指与 {name}的预测净距 {gap:.2f} mm，低于 {1000*Tool().margin:g} mm 要求。"]
    release = [c["gap_mm"] for p in (prediction.get("tool") or {}).get("phases", ())
               if p.get("phase")=="release" for c in p.get("contacts", ())
               if c.get("obstacle")==hit["id"] and c.get("part","").startswith("finger_")]
    if first.get("phase")=="lower_to_support" and release and min(release)<gap:
        lines.append(f"松爪时预计仅剩 {min(release):.2f} mm。请让相邻的{name}保持原位。")
    return lines


def _details(layout, reason, *, inventory=None, scene_row=None, pending=None, holds=(), conflict=None,
             selected=None, hold=None, review_request=None, assistance=None,
             placement_feedback=None):
    markers, actions = [], []
    title = "核对工作台"
    category = "other"
    done = _DONE
    manual_move = False

    def mark(kind, label, xyz, *, color=None):
        if xyz is not None:
            marker = dict(kind=kind, label=label, xyz_mm=xyz)
            if color in _COLORS:
                marker["color"] = color
            markers.append(marker)

    def site_at(site, layer, xyz=None):
        mark("site", f"{site} 第{layer}层", xyz or _reference(layout,site,layer))

    def offer_manual(task):
        nonlocal manual_move
        manual_move = True
        name, level, color, source, place = task
        paint = _COLORS[color]
        mark("source",f"原选{paint}块",source)
        site_at(name,level,place)
        check = ("底层为空", "仅有底红", "底红中绿对齐、顶层为空")[level-1]
        actions.extend(["进入前须按现场规程确认停机并隔离。核实路径无障碍后再操作。",
                        f"若视觉反复失败，请核实黄圈原位仅有一块散放的{paint}块，{name} {check}。",
                        f"均确认后，可人工把该{paint}块放到青圈 {name} 第 {level} 层。存疑勿动，按 Esc 结束。"])

    def find(handle):
        for data in (scene_row or {},inventory or {}):
            matches = [x for x in data.get("tracks",()) if handle in
                       (x.get("object_id"),x.get("measured_handle"))]
            if len(matches)==1:
                return matches[0]
            if matches:
                break
        return {}

    hint, hold = assistance or {}, hold or {}
    conflict = conflict or {}
    feedback = placement_feedback or {}
    heights = re.findall(r"(\S+) (red|green|blue) at (-?[\d.]+) mm above the table", reason)
    layer = re.search(r"Expected one (red|green|blue) at (S\d+) layer (\d+)", reason)
    blocked = re.search(r"blocked by ((?:cube|inventory)-[\w-]+)",reason)
    outside = re.findall(r"PICK AREA \| (\S+) (red|green|blue) \| "
                         r"(outside measured perimeter|panel seam|QR footprint) \| OTS mm",reason)
    unexpected = re.search(r"Unexpected (red|green|blue) (\S+) near (\w+)",reason)
    shifted = "Pick source shifted since Home" in reason
    site = re.search(r"\bS\d+\b",reason)
    low = re.search(r"(?:Placement review at (S\d+)|Pick review at source) \| inconsistent table height"
                    r" \| \S+ \((red|green|blue)\) \| center (-?[\d.]+) mm above table",reason)
    prediction = hold.get("prediction") or {}
    status = hint.get("status") or prediction.get("status")
    role_change = any(word in reason.lower() for word in ("obstacle role changed","obstacle role unstable"))
    history = any(message in reason.lower() for message in ("previous camera window", "prior clearance conflict",
                  "held_conflicts", "unresolved positive observation in twin obstacle map",
                  "relocation or extra observation", "new or conflicting observation after resume",
                  "need fresh obstacle evidence at home"))
    issue = reason.removeprefix("Camera review timed out | ")
    pending_blue = (pending and pending.get("color") == "blue" and pending.get("layer") == 3
                    and pending.get("site") in {s["id"] for s in layout.get("sites", ())})
    if review_request and review_request.get("scope") == "covered_base":
        from holosync.stack9_shared import covered_base_item
        item = covered_base_item(review_request, {s["id"] for s in layout["sites"]})
        name = item["site"]
        category = "covered_base"
        title = f"只核查 {name} 底红和中绿，请勿搬块"
        mark("site", f"{name} 底红参考位置", list(item["xyz_mm"]), color="red")
        actions += [f"从工位外查看青圈所指的 {name}，确认底层为红块、中层为绿块且上下对齐。",
                    "保持全部方块原位，确认周围无多余物体、人员已撤离。看不清或不符按 Esc 结束。"]
        done = f"DONE 仅确认 {name} 红绿两层，不启动机械臂。READY 后需另行授权 RESUME。"
    elif review_request and review_request.get("scope") == "resume_inventory":
        # A checkpoint is a question. Show each named column once even if
        # several of its layers need attention. No old transfer is offered.
        category = "resume_inventory"
        lines = notice._resume_lines(review_request)
        listed = "、".join(line[0] for line in lines)
        title = f"断点恢复  ·  请核对 {listed}"
        names = {s["id"] for s in layout["sites"]}
        for item, (name, order, missing, counts) in zip(review_request["items"], lines):
            color = item["levels"][missing[0]-1 if missing else -1]
            center = _point(item["centers_mm"].get(color))
            if name not in names or not center:
                raise ValueError("Missing checkpoint site or projection reference")
            mark("site", f"{name} 核对位置", center)
            note = "、".join(f"{_COLORS[item['levels'][i-1]]}块 {counts[i-1]}/7" for i in missing)
            actions.append(f"{name}   {order}。" + (f"相机检出 {note} 帧。" if note else ""))
        actions += ["青圈只标示待核对的位置。亲眼确认各堆仍在原位、上下对齐且无多余物体。",
                    "请勿搬块。不确定或不符按 Esc 结束。READY 后另输 RESUME 继续或 RESUME ONE 单步。"]
        done = f"核实无误并撤离后，输入 DONE 仅更新 {listed} 的状态，不授权运动。"
    elif issue.startswith("Single transfer verified.") and not review_request:
        category = "vision"
        title = "上一步已完成，核对剩余任务"
        actions += ["已回到 Home，刚才的单步授权已用完。保持方块原位。",
                    "从工位外核对已放好的堆和剩余散块。画面不符或不确定按 Esc 结束。"]
        done = "核对后输入 DONE 重新观察。READY 后输入 RESUME 继续或 RESUME ONE 单步。"
    elif review_request and review_request.get("scope") == "measured_layer":
        item, = review_request["items"]
        name, level, color = (item[k] for k in ("site", "layer", "color"))
        source = _point(review_request.get("source_mm"))
        measured = _point(item.get("xyz_mm"))
        if (not pending or not measured or not source or not _point(review_request.get("target_mm"))
                or name not in {s["id"] for s in layout["sites"]}
                or type(level) is not int or not 1 <= level <= 3 or ("red","green","blue")[level-1] != color
                or any(item[k] != pending[k] for k in ("site","layer","color"))):
            raise ValueError("Expected one measured layer matching the pending placement")
        category = "measured_layer"
        label = f"{name} 第 {level} 层{_COLORS[color]}块"
        if "historical_support_mm" in item:
            if (level,color) != (2,"green") or not _point(item["historical_support_mm"]):
                raise ValueError("Expected a historical red anchor below the measured green")
            label = f"{name} 底红、中绿上下对齐"
        overlap = review_request.get("source_overlap") is True
        title = f"只核查，勿搬块  ·  {label}"
        mark("site", f"{name} 实测第 {level} 层{_COLORS[color]}块", measured)
        if overlap:
            if (level,color)!=(1,"red"):
                raise ValueError("Expected a bottom red for overlapping source review")
            actions += [f"原取块位与落点邻近。从工位外核实 {name} 底红只有一块，原取块位没有第二块。",
                        "青圈标出实测底红。保持全部方块原位，不要再放一块。"]
        else:
            mark("source", "原取块位，应为空", source)
            actions += [f"从工位外核实青圈的{label}摆放正确，黄圈原取块位为空。"]
        actions += ["保持原位，勿重复搬块。看不清或不符请勿确认，按 Esc 结束。",
                    "只想刷新本题时，在电脑输入 RESCAN，不提交确认。"]
        condition = "且原位无第二块" if overlap else "和原位已空"
        done = f"撤离后输入 DONE 确认{label}{condition}。相机复核，不启动机械臂。"
    elif review_request and review_request.get("scope") == "release_stack":
        # The request is the only source of an attestation. An earlier plan,
        # the last failed layer or a diagnostic hit cannot name the stack.
        item, = review_request["items"]
        name = item["site"]
        source = _point(review_request.get("source_mm"))
        top = _point(item.get("top_mm"))
        if (not source or not top or name not in {s["id"] for s in layout["sites"]}
                or (pending and (not pending_blue or pending["site"] != name))):
            raise ValueError("Expected one matching stack, measured top and original pick point")
        category = "release_stack"
        title = f"请确认 {name} 整堆和原取块位"
        mark("site", f"{name} 实测顶蓝", top)
        mark("source", "原取块位，应为空", source)
        actions += [f"从工位外亲眼核实青圈 {name} 正好三块，底红、中绿、顶蓝，上下对齐。",
                    "黄圈内的原取块位应为空。保持原位，不要补放蓝块。看不清或不符按 Esc。",
                    "相机会复核顶蓝和原取块位。READY 后另输 RESUME 继续或 RESUME ONE 单步。"]
        done = f"核实无误并撤离后，输入 DONE 确认 {name} 已完成、原取块位已空，不授权运动。"
    elif review_request and review_request.get("scope") == "completed_stack":
        # The stopped console names the whole stacks. A previous transfer,
        # reason string or marker cannot add another site to the question.
        items = review_request["items"]
        names = [item["site"] for item in items]
        if (not names or len(names) != len(set(names)) or
                not set(names) <= {s["id"] for s in layout["sites"]}):
            raise ValueError("Expected distinct named stacks from the current layout")
        category = "completed_stack"
        listed = "、".join(names)
        title = f"请确认 {listed} 整堆是否完成" if len(items)==1 else f"请确认 {listed} 是否均已完成"
        for item in items:
            # One marker per column so projections do not hide each other.
            # The middle reference may be historical, not a live detection.
            center = _point(item["centers_mm"]["green"])
            if not center:
                raise ValueError("Missing stack reference for completion review")
            mark("site", f"{item['site']} 整堆", center)
        actions += ["从工位外亲眼核实，每堆正好三块，底红、中绿、顶蓝，三层上下对齐。",
                    "青圈只标示要核对的堆位。请保持原位，不要再搬块或补放。",
                    "任一堆看不清、缺块、错色或错位，请按 Esc 结束，不要输入 DONE。"]
        done = f"核实无误并撤离后，输入 DONE 确认 {listed} 已完成。此次确认不授权运动。"
    elif review_request and review_request.get("scope") == "support":
        # Only the specific question from the stopped review gives DONE this
        # meaning. Neither a timeout nor a missing-red message can imply it.
        category = "support_check"
        item, = review_request["items"]
        name = item["site"]
        title = f"请人工确认 {name} 红绿两层"
        mark("site",f"{name} 底红历史位置",_point(item["historical_xyz_mm"]))
        mark("green",f"{name} 当前中绿",_point(item["green_xyz_mm"]))
        actions += [f"请从工位外核实 {name} 的底红仍在原位，中绿稳放在底红正上方。",
                    "青圈仅标示底红上次确认的位置，绿圈标示相机当前看到的中绿。",
                    "请勿挪块。若看不清、上下错位或核对期间方块被挪动，按 Esc 结束。"]
        done = f"核实无误并撤离后，输入 DONE 确认 {name} 红绿对齐。此次确认不授权运动。"
    elif review_request:
        category = "stack_check"
        title = "请逐堆核实遮挡的层"
        done = _ATTEST
        for item in review_request["items"]:
            name,level = item["site"],item["missing_layer"]
            color = _COLORS[item["missing_color"]]
            site_at(name,level,_point(item.get("historical_xyz_mm")))
            actions.append(f"{name} 的第 {level} 层是否为{color}块？核对由下至上的红、绿、蓝顺序。")
    elif issue.startswith("ELEVATED OBSERVATION | "):
        _, color, region, height, coords = issue.split(" | ",4)
        category = "vision"
        title = "只核查，勿搬块  ·  " + ("搬运通道高位疑点" if region == "carry" else "相机高位疑点")
        point = None
        for item in holds:
            if item.get("color")==color and item.get("region")=="unbound":
                xyz = _point(item.get("xyz_mm"))
                if xyz and str(np.round(xyz,1).tolist()) in coords:
                    point = xyz
                    break
        if point:
            actions.append(f"粉叉是距桌面 {height} 的{_COLORS.get(color,color)}色疑点投影。请从工位外核查，勿凭粉叉挪块。")
        else:
            actions.append(f"疑似{_COLORS.get(color,color)}块中心距桌面 {height}。尚未确认实物，请从工位外检查。")
        actions.append("保持全部方块原位。从工位外核对上方和路径是否有实物或遮挡，无法核实按 Esc。")
        done = "人员撤离后输入 DONE 复扫，不确认放置，不授权运动。"
        mark("concern",f"高位疑点（{_COLORS.get(color,color)}色）",point,color=color)
    elif issue.startswith("SUPPORT REVIEW | ") and site:
        name = site.group()
        category = "vision"
        title = f"{name} 红绿支撑复核未通过"
        task = _manual_placement(layout,selected) if not pending else None
        if task and task[:3] == (name,3,"blue") and issue.endswith((
                " | Persistent red discrepancy"," | Unexplained red outside base band")):
            if issue.endswith("outside base band"):
                actions.append(f"{name} 底红位置超出核验范围。请从工位外排查错位及额外红块，有异常按 Esc。")
            else:
                actions.append(f"相机反复测到 {name} 底红位置不一致。请先从工位外检查。")
            offer_manual(task)
            done = _MANUAL_RECHECK
        else:
            site_at(name,1)
            site_at(name,2)
            actions += [f"请从工位外核对 {name} 底红和中绿是否对齐，顶层是否仍为空。",
                        "当前授权无效。若位置正确，先保持原位，撤离后输入 DONE 重新观察。",
                        "人工确认底红和中绿时，请等 SUPPORT CHECK 点名该堆。"]
    elif role_change or history:
        category = "vision"
        title = "视觉信息不一致，先不要搬块"
        if role_change:
            actions.append("同一块的堆位或层数识别前后不一致，未确认有碰撞。")
            unresolved = re.findall(r"\b(S\d+) L([123]) (red|green|blue)\b",reason)
            task = next((t for t in (hold,selected,hint) if t and t.get("site")),None)
            if unresolved:
                for name,level,color in unresolved[:4]:
                    mark("site",f"{name} 第{level}层{_COLORS[color]}块",_reference(layout,name,int(level)))
                actions.append("检查青圈内的层是否被遮挡。相机还未连续看清这些层。")
            elif task:
                name, level = task["site"], task["layer"]
                site_at(name,level)
                actions.append(f"原计划放{_COLORS[task['color']]}块到 {name} 第 {level} 层。青圈仅标示计划目标。")
        else:
            actions.append("前一轮相机记录仍有位置冲突，无法据此认定有实物挡路。")
            focus = _history_focus(layout, holds)
            if focus:
                name, level, color = focus
                mark("site", f"{name} 核对区域", _reference(layout,name,level))
                check = {1:"若上方已有绿块，检查红绿是否对齐",2:"检查绿块是否对齐下方红块",
                         3:"检查蓝块是否对齐下方绿块"}[level]
                actions.append(f"重点核对 {name} 附近的{_COLORS[color]}块。{check}。")
        actions.append("从工位外检查遮挡。若方块摆放正确，保留原位，输入 DONE 复扫。")
    elif (low and not pending and not holds and low[2]=="red"
          and (task := _manual_placement(layout, selected)) and task[:3]==(low[1],3,"blue")):
        category = "manual"
        title = f"{low[1]} 底红高度复核失败，本步未启动"
        actions.append(f"相机估计底红中心距桌面 {low[3]} mm。请先从工位外检查支撑层和遮挡。")
        offer_manual(task)
        done = _MANUAL_RECHECK
    elif "RESUME discarded" in reason and not layer:
        category = "vision"
        title = "刚才的恢复请求已取消"
        actions += ["原计划未通过最新画面复核。先不要搬块，检查原选块与目标堆是否被遮挡。",
                    "请在工位外重新检查，输入 DONE 获取新计划。"]
    elif low:
        category = "vision"
        name, color, height = low.groups()
        title = f"{name or '取块处'} 高度读数异常，先不要搬块"
        if name:
            mark("site",f"{name} 核对区域",_reference(layout,name,1))
        elif selected:
            mark("source","原取块处",_point(selected.get("source_center_ots_m"),1000.))
        actions.append(f"相机估计{_COLORS[color]}块中心距桌面 {height} mm。该读数与桌面位置不一致。")
        actions.append("可能有遮挡或定位抖动。请从工位外核对实物，若摆放正确则保留原位。")
    elif hint.get("scope")=="remote_corners":
        category = "manual"
        title = "核对远侧堆位，保留已完成的层"
        for item in hint["items"]:
            site_at(item["site"],4-len(item["remaining"]))
            actions.append(f"{item['site']} 从下到上待补 " + " → ".join(_COLORS[c] for c in item["remaining"]))
    elif hint or hold:
        name,level,color = (hint.get(k,hold.get(k)) for k in ("site","layer","color"))
        source = _point(hint.get("source_mm")) or _point(hold.get("source_ots_m"),1000.)
        mark("source",f"原选{_COLORS[color]}块", source)
        if "nominal_stack" in hold and (name,level,color)!=(hold["site"],hold["layer"],hold["color"]):
            raise ValueError("Inconsistent nominal placement hold")
        site_at(name,level,_placement_mm(hold,"target_ots_m"))
        stage, hit = hint.get("relocation"), hold.get("obstacle")
        unknown = status=="unknown_ik"
        if (stage and not pending and not holds and stage.get("motion_authorized") is False and stage.get("entry_authorized") is False
                and stage.get("hypothetical") is True and source and _point(stage.get("center_mm"))):
            category = "manual"
            title = f"核对{_COLORS[color]}块的暂放点"
            manual_move = True
            mark("stage","暂放点",_point(stage["center_mm"]))
            dx,dz = stage["offset_xz_mm"]
            actions += [f"确认隔离与桌面净空后，只把散放的{_COLORS[color]}块移到暂放点。保留各堆。",
                        f"暂放点相对 {stage['anchor']} 中心 X {dx:+g} mm、Z {dz:+g} mm。复扫后重新规划。"]
        elif unknown:
            title = "无法验证机械臂路径"
            actions += ["未确认有障碍物。核对原选块和目标堆，勿按此提示搬动其他块。"]
        elif status=="unknown":
            category = "vision"
            title = "未能验证预测，先不要搬块"
            actions.append("未确认干涉。请核对原选块和堆位有无遮挡，保留原位。")
        elif status=="review_margin":
            category = "twin_clearance"
            title = f"{name} 第 {level} 层，夹爪预测净距不足"
            if hit:
                label = (hit.get("site") or "相邻")+" "+_COLORS.get(hit.get("color"),"")+"块"
                mark("concern",label+"勿动",_point(hit.get("center_ots_m"),1000.),color=hit.get("color"))
            actions += _gap_description(prediction,hit) or ["预测夹爪净距不足。保留已完成的堆，勿移动邻块。"]
        else:
            category = "twin_clearance" if status=="predicted_overlap" else "other"
            title = "检查预测的路径干涉"
            if hit:
                when = "疑似" if hit.get("visible") else "历史"
                mark("concern",when+_COLORS.get(hit.get("color"),"")+"块",_point(hit.get("center_ots_m"),1000.),
                     color=hit.get("color"))
            actions += ["核对取放范围是否被占用。保留已完成的堆，勿凭预测移动遮挡物。"]
        if not any(m["kind"]=="stage" for m in markers):
            manual = hint.get("status") in ("unknown_ik","predicted_overlap") or (
                hint.get("status")=="review_margin" and hit and hit.get("visible") and hit.get("site")!=name)
            if source and not pending and not holds and manual:
                manual_move = True
                if category=="other":
                    category = "manual"
                support = {2:"，对准下方红块",3:"，对准下方绿块"}.get(level,"")
                actions += ["先确认停机、隔离并防止意外启动。仅在核实可安全操作后，",
                            f"可人工将原选{_COLORS[color]}块放到 {name} 第 {level} 层{support}。其他块不动。"]
            else:
                actions.append(f"原计划将{_COLORS[color]}块放到 {name} 第 {level} 层。")
    elif (unexpected or shifted or (conflict and conflict.get("xyz_mm") is not None) or "two-view" in reason.lower()
          or "New obstacle in the committed path" in reason):
        category = "vision"
        title = "取块位置与 Home 观测不一致" if shifted else "核对新增的视觉疑点"
        if selected:
            mark("source","原选"+_COLORS[selected["color"]]+"块",_point(selected.get("source_center_ots_m"),1000.))
            site_at(selected["site"],selected["layer"],_placement_mm(selected))
        item = conflict
        if unexpected:
            color,handle,region = unexpected.groups()
            area = {"pick":"取块处","place":"落点","above_source":"取块上方","carry":"搬运路径",
                    "return_overhead":"返回路径"}.get(region,"工作台")
            actions.append(f"{area}附近新增{_COLORS[color]}色观测。请从多角度核对是否有实物。")
            if item.get("xyz_mm") is None:
                item = find(handle)
        elif shifted:
            actions.append("对照原选块，核对是否被碰动或被机械臂遮挡。")
        elif conflict.get("unverified") or "two-view" in reason.lower():
            color = _COLORS.get(conflict.get("color"),"同色")
            title = "核对两台相机指向的方块"
            actions.append(f"双视角深度证据不足。对照各视角，检查粉叉是否落在两块不同的{color}块上。")
            if selected:
                actions.append(f"原计划取黄圈中的{_COLORS[selected['color']]}块，放到 {selected['site']} 第 {selected['layer']} 层。")
        else:
            actions.append("核对原选块和目标堆周围，检查遮挡、重复识别和路径内的异物。")
        mark("concern","疑似交会点" if conflict.get("unverified") else "新观测",_point(item.get("xyz_mm")),
             color=item.get("color"))
        actions.append("先不要挪块。仅凭投影无法确认实物移动。")
    elif heights or "overhead observation" in reason or "inconsistent table height" in reason:
        category = "vision"
        title = "高度异常，先不要挪块"
        if heights:
            descriptions = []
            for obj,color,height in heights[:3]:
                item = find(obj)
                if item.get("color")==color:
                    mark("concern",f"疑似{_COLORS[color]}块",_point(item["xyz_mm"]),color=color)
                descriptions.append(f"{_COLORS[color]}块 {height} mm")
            actions.append("估计块中心距桌面的高度为 " + "、".join(descriptions) + (" 等" if len(heights)>3 else "") + "。")
        else:
            match = re.search(r"(cube-\d+) \(",reason)
            if match:
                item = find(match[1])
                mark("concern","高度疑点",_point(item.get("xyz_mm")),color=item.get("color"))
        if selected:
            mark("source","原选块",_point(selected.get("source_center_ots_m"),1000.))
        actions.append("从不同视角核对是否真的垫高或叠错。若都平放，保留原位，检查遮挡。")
    elif outside and layout.get("layout_kind")=="surveyed_panels":
        category = "vision"
        title = "核对散块是否在可抓取区域内"
        regions = {"outside measured perimeter":"测量边界","panel seam":"白板拼缝","QR footprint":"二维码"}
        for handle,color,location in outside:
            item = find(handle)
            if item.get("color")==color:
                mark("concern", f"{_COLORS[color]}块 · {regions[location]}", _point(item.get("xyz_mm")),color=color)
        if markers:
            actions += ["粉叉标出可能离边界、白板拼缝或二维码太近的散块。先从不同视角确认实物。",
                        "确认停机并隔离后，将确实越界或压线的散块移到测量范围内的空白处，避开拼缝、二维码和堆位。"]
        actions.append("保留已堆好的方块。无法确认对应散块时请勿搬动。")
    elif blocked or "clearance" in reason.lower():
        category = "vision"
        area = "取块处" if "Pick clearance" in reason else (site[0]+" 落点" if site else "取放区域")
        title = f"核对{area}周围的占用情况"
        if site:
            task = selected or pending or {}
            if task.get("site") == site[0]:
                site_at(site[0],task["layer"],_placement_mm(task) if "nominal_stack" in task else None)
            else:
                mark("site",site[0]+" 核对区域",_reference(layout,site[0],1))
        if blocked:
            item = find(blocked[1])
            color = _COLORS.get(item.get("color"),"")
            point = _point(item.get("xyz_mm"))
            mark("concern","疑似阻挡"+color+"块",point,color=item.get("color"))
            if point:
                actions.append(f"粉叉标出{color}块的估计位置。请核对它是堆内的支撑块还是旁边的散块。")
        if selected:
            mark("source","原选块",_point(selected.get("source_center_ots_m"),1000.))
        actions += ["夹指张开时需要留出空间。保留已完成的堆，勿凭投影搬块。",
                    "若现场没有额外的散块，先保留原位并复扫。"]
    elif pending_blue:
        name = pending["site"]
        category = "release_rescan"
        title = f"{name} 已执行松爪，放置结果待复扫"
        site_at(name, 3, _placement_mm(pending))
        mark("source", "原取块位，应为空", _point(pending.get("source_center_ots_m"),1000.))
        actions += [f"从工位外检查 {name} 底红、中绿、顶蓝是否对齐，原取块位是否已空。",
                    "请勿搬块或补放。检查顶蓝和原取块位有无遮挡。看不清或不符按 Esc。",
                    "只有另行弹出点名确认的提示时，才可用 DONE 提交人工观测。"]
    elif layer or feedback or pending:
        category = "stack_check"
        task = pending or feedback
        color,name,level = (layer.groups() if layer else (task["color"],task["site"],task["layer"]))
        level = int(level)
        title = f"核对 {name} 第 {level} 层的{_COLORS[color]}块"
        matches = task.get("site")==name and task.get("layer")==level
        site_at(name,level,_placement_mm(task) if matches else None)
        if "Old pick location" in reason:
            mark("source","原取块处",_point(task.get("source_center_ots_m"),1000.))
            actions.append("原取块处仍有观测，核对是否落回原处。")
        if "site_planar_mm" in feedback and level==feedback.get("layer") and feedback.get("site")==name:
            actions.append(f"相机估计水平偏差 {feedback['site_planar_mm']:.1f} mm。")
        actions.append("检查该层有无缺块、颜色错误或错位。若仅被遮挡，保留原位。")
        if layer and level == 1 and color == "red" and not pending:
            actions += ["若已放好中绿，检查相机能否看清底红侧面及红绿对齐情况。",
                        "相机需核实支撑层。DONE 只复扫，不能代替测量。"]
    elif ("fresh safety observations" in reason or "No usable camera" in reason
          or "coordinate frame changed" in reason):
        category = "vision"
        title = "相机信息异常"
        actions += ["先不要移动方块。检查相机连接、遮挡和固定位置。若坐标系有变，按 Esc 结束。"]
    elif holds or any(word in reason.lower() for word in ("occlu","hidden","not visible","camera review timed out")):
        category = "vision"
        title = "相机未看清，先不要搬块"
        if site:
            site_at(site[0],1)
        actions.append("从工位外检查相机视野和遮挡。暂时看不见的方块可能仍在原位。")
    elif selected:
        category = "vision"
        title = "核对原选取块位置"
        color = _COLORS[selected["color"]]
        mark("source",f"原选{color}块",_point(selected["source_center_ots_m"],1000.))
        site_at(selected["site"],selected["layer"],_placement_mm(selected))
        actions.append(f"核对原位是否有一块{color}块。若仅被机械臂遮挡，先不要挪块。")
    else:
        if site:
            site_at(site[0],1)
        actions.append("检查相机视野、散块和各堆的红绿蓝层序。无法定位具体冲突时先不要挪块。")
    if pending_blue and not review_request:
        done = "撤离后输入 DONE 只复扫，不提交人工确认。若反复出现此提示，按 Esc 结束。"
    return dict(category=category, title=title, actions=actions, markers=markers, done=done,
                manual_move=manual_move)


def _frame(folder, spec, stamp):
    """Read only full, already published index entries up to the prompt time."""
    sensor = spec["sensor_id"]
    if Path(sensor).name!=sensor or sensor in (".",".."):
        return
    index = folder/sensor/"frames.jsonl"
    with index.open(encoding="utf-8-sig") as stream:
        last = None
        for line in stream:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row["observed_at_s"] > stamp:
                break
            last = row
    if not last or not 0 <= stamp-last["observed_at_s"] <= 2.:
        return
    name = last["native_rgb"]
    if (Path(name).name != name or last["sensor_id"] != sensor or
            last["source"]["serial"] != spec["serial"]):
        return
    return index.parent/name, last


def _project(config, spec, frame, size, markers):
    k = frame["sdk_color_intrinsics"]
    if (list(size)!=[k["width"],k["height"]] or list(size)!=spec["color_profile"][:2]
            or any(k["coeffs"]) or min(k["fx"],k["fy"])<=0
            or not all(math.isfinite(k[name]) for name in ("fx","fy","ppx","ppy"))):
        raise ValueError("Native pinhole calibration mismatch")
    work = RigidTransform(**config["world_reference"]["ots_from_workcell"])
    camera = work.compose(RigidTransform(**spec["T_workcell_camera"])).inverse()
    R = np.asarray(frame["depth_to_color_rotation"])
    if R.shape!=(3,3) or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or np.linalg.det(R)<0:
        raise ValueError("Unexpected depth-to-color rotation")
    points = []
    for i,m in enumerate(markers):
        xyz = camera.point(np.array(m["xyz_mm"])*.001)
        x,y,z = R@xyz + frame["depth_to_color_translation_m"]
        if z>0:
            u,v = k["fx"]*x/z+k["ppx"],k["fy"]*y/z+k["ppy"]
            if 0<=u<size[0] and 0<=v<size[1]:
                points.append(dict(marker=i, u=float(u), v=float(v)))
    return points


def _font(px, bold=False):
    from PIL import ImageFont
    folder = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    return ImageFont.truetype(str(folder/("msyhbd.ttc" if bold else "msyh.ttc")),px)


def _panel(canvas, draw, box, picture, view, markers, *, label_columns=False, zoom_stack=False):
    """Keep enough image context to tell same-colour neighbours apart."""
    import PIL.Image
    x,y,w,h = box
    points = view["points"]
    if zoom_stack:
        # The overview already shows the source. Keep the two smaller views
        # close enough to inspect the stack without covering its lower layers.
        site_points = [p for p in points if markers[p["marker"]]["kind"] == "site"]
        if site_points:
            points = site_points
    us,vs = ([p[k] for p in points] for k in ("u","v"))
    width,height = picture.size
    if points:
        span = max((0.20 if zoom_stack else 0.33)*width, max(us)-min(us)+200,(max(vs)-min(vs)+200)*w/h)
        crop = min(width, height*w/h, span)
        a = min(width-crop,max(0,(max(us)+min(us)-crop)/2))
        b = min(height-crop*h/w,max(0,(max(vs)+min(vs)-crop*h/w)/2))
    else:
        crop = min(width,height*w/h)
        a,b = (width-crop)/2,(height-crop*h/w)/2
    scale = w/crop
    canvas.paste(picture.resize((w,h),PIL.Image.Resampling.LANCZOS,
                                (a,b,min(a+crop,width),min(b+crop*h/w,height))), (x,y))
    circles = []
    for p in points:
        m = markers[p["marker"]]
        cx = x+round((p["u"]-a)*scale)
        cy = y+round((p["v"]-b)*scale)
        color = _INK[m["kind"]]
        # From above the two centres nearly coincide. Keep both rings visible.
        r = (12 if w>400 else 8) if m["kind"] in ("green","reference") else (22 if w>400 else 15)
        circles.append((cx,cy,r))
        for line,thick in (("#102238",6),(color,3)):
            if m["kind"]=="concern":
                for sign in [-1,1]:
                    draw.line((cx-11,cy+sign*11,cx+11,cy-sign*11),fill=line,width=thick)
            else:
                draw.ellipse((cx-r,cy-r,cx+r,cy+r),outline=line,width=thick)
        if m["kind"] in ("site","reference") and (w>400 or zoom_stack):
            # A neighbouring stack can sit directly above this one on screen.
            side = 1 if cx < x+w/2 else -1
            draw.text((cx+side*(r+18),cy),m["label"].split()[0],font=_font(15,True),fill=color,
                      anchor="mm",stroke_width=2,stroke_fill="#102238")
        elif label_columns and m["kind"] in ("site","reference"):
            # The two side cameras see these columns in opposite orders.
            offset = r+19
            dy = offset if cy+offset+10 < y+h else -offset
            draw.text((cx,cy+dy),m["label"].split()[0],font=_font(14,True),fill=color,
                      anchor="mm",stroke_width=2,stroke_fill="#102238")
    caption = f"{view['sensor_id']}   ·   −{view['age_s']:.1f} s"
    if view.get("incident_frame"):
        label = "触发帧" if view["incident_frame"]=="exact" else "附近画面"
        caption = f"{view['sensor_id']} · {label}"
    font = _font(14)
    # Side views often put the high-point cross or the source under the timestamp.
    for top in (y+6, y+h-26):
        for left in (x+8, x+w-8-round(draw.textlength(caption,font=font))):
            bounds = draw.textbbox((left,top), caption, font=font, stroke_width=2)
            if any(bounds[0]-r <= cx <= bounds[2]+r and bounds[1]-r <= cy <= bounds[3]+r
                   for cx,cy,r in circles):
                continue
            draw.text((left,top),caption,fill="white",font=font,stroke_width=2,stroke_fill="#102238")
            return


def _card(path, info, pictures):
    from PIL import Image,ImageDraw
    height = 656+len(info["actions"])*31
    canvas=Image.new("RGB",(868,height),"#0e2034")
    draw=ImageDraw.Draw(canvas)
    draw.text((22,13),info["title"],font=_font(26,True),fill="white")
    heading = "历史回放" if info["replay"] else "已暂停"
    draw.text((845,32),f"Stack9   /   {heading}   /   {info['attempt']:02d}",
              anchor="rm",font=_font(16),fill="#adceeb")
    for i,line in enumerate(info["actions"]):
        draw.text((22,61+i*31),line,font=_font(19),fill="#ecf7ff")
    y=71+len(info["actions"])*31
    if pictures:
        boxes = [(22,y,501,375),(532,y,313,183),(532,y+192,313,183)]
        if len(pictures)==1:
            boxes = [(22,y,823,375)]
        zoom = (info["category"] in ("release_stack","release_rescan","measured_layer","covered_base")
                and len(info["views"][0]["points"]) == len(info["markers"]))
        for picture,view,box in zip(pictures,info["views"],boxes):
            _panel(canvas,draw,box,picture,view,info["markers"],
                   zoom_stack=zoom and view is not info["views"][0],
                   label_columns=info.get("whole_task") or info["category"] in (
                       "resume_inventory","release_stack","release_rescan","measured_layer","covered_base"))
    else:
        draw.rectangle((22,y,845,y+375),fill="#193145")
        draw.text((46,y+29),"缺少近期标定画面。请勿依据历史坐标操作。",font=_font(20),fill="white")
        for i,m in enumerate(info["markers"]):
            xyz = "   /   ".join(f"{v:.1f}" for v in m["xyz_mm"])
            draw.text((46,y+110+i*52),f"{m['label']}    OTS XYZ (mm)    {xyz}",font=_font(18),fill=_INK[m["kind"]])
    y+=389
    x=22
    for m in info["markers"]:
        text = ("× " if m["kind"]=="concern" else "○ ")+m["label"]
        draw.text((x,y),text,font=_font(18,True),fill=_INK[m["kind"]])
        x+=draw.textlength(text,font=_font(18,True))+28
    projected = {p["marker"] for view in info["views"] for p in view["points"]}
    note = ("部分标记在相机视野外。请核实实物，图像不会随现场刷新。"
            if pictures and len(projected)<len(info["markers"]) else
            "标记为停止时的投影参考，可能被遮挡。图像不会随现场刷新。")
    draw.text((22,y+33),note,
              font=_font(16),fill="#adceeb")
    draw.line((22,y+71,846,y+71),fill="#426078")
    draw.text((22,y+82),_WATCH,font=_font(18,True),fill="#ffbc86")
    draw.text((22,y+114),info["done"],font=_font(18,True),fill="white")
    if info.get("whole_task"):
        footer = ("回放不能交互。" if info["replay"] else "") + "DONE 不启动机械臂，不授权进入工位。视觉冲突保留在记录中。"
    elif info.get("allow_all"):
        footer = ("回放不能交互。" if info["replay"] else "") + "四堆都已完成可输入 ALL 打开整场验收。DONE 不启动机械臂。"
    else:
        footer = ("回放不能交互。实机 DONE 不启动机械臂，须按终端提示另行授权。" if info["replay"] else
                  "DONE 不启动机械臂。确认现场安全且 READY 后，RESUME 继续剩余任务，RESUME ONE 只执行一步。")
    draw.text((22,y+148),footer,font=_font(16),fill="#adceeb")
    with path.open("xb") as out:
        canvas.save(out,format="PNG")
    return canvas


def _whole_task_guidance(layout, state, task):
    """Present only an explicit terminal question. No claim that vision has passed."""
    sites = [spec["id"] for spec in layout["sites"]]
    if (sorted(sites) != ["S1","S2","S3","S4"]
            or tuple(layout.get("layers_bottom_to_top", ())) != ("red","green","blue")):
        raise ValueError("Whole-task confirmation requires four RGB stacks")
    if task is not None:
        source, target = _point(task.get("source_mm")), _point(task.get("target_mm"))
        if (not source or not target or task.get("color") != "blue" or task.get("layer") != 3
                or task.get("motion_authorized") or task.get("entry_authorized")
                or not _manual_placement(layout, dict(task,source_center_ots_m=[x/1000 for x in source],
                                                          place_center_ots_m=[x/1000 for x in target]))):
            raise ValueError("Expected a named loose blue and a matching top-layer destination")
        site = task["site"]
        category = "manual_fallback"
        title = f"人工接管  ·  核对 {site} 顶蓝并验收四堆"
        markers = [dict(kind="source",label="散蓝原位",xyz_mm=source),
                   dict(kind="site",label=f"{site} 第3层",xyz_mm=target)]
        markers.extend(dict(kind="reference",label=f"{s} 参考",xyz_mm=_reference(layout,s,3))
                       for s in sorted(sites) if s != site)
        actions = [f"先从工位外核实黄圈散蓝和青圈 {site}。若顶蓝已放好，请勿重复放置。",
                   f"仅缺该块时，按规程确认停机、隔离和净空后，才可将散蓝放到 {site} 中绿上。"]
    else:
        category = "task_confirmation"
        title = "整场人工验收  ·  S1–S4"
        markers = [dict(kind="site",label=f"{site} 参考",xyz_mm=_reference(layout,site,3))
                   for site in sorted(sites)]
        if any(not m["xyz_mm"] for m in markers):
            raise ValueError("Missing registered stack location")
        actions = ["请从工位外逐堆核对实物。青圈为堆位参考，保持原位，请勿搬块或补放。"]
    focus = _history_focus(layout, getattr(state, "holds", ()))
    actions.append("核实 S1–S4 共 12 块，每堆底红、中绿、顶蓝且对齐。原取块位已空，无多余块。")
    caution = (f"{focus[0]} 附近的{_COLORS[focus[2]]}色观测有冲突，请重点核对。" if focus else "")
    actions.append(caution+"看不清或实物不符，按 Esc 结束，不提交验收。")
    done = "四堆均正确并已撤离后，输入 DONE 直接完成整场任务（COMPLETE），不再复扫。"
    return dict(category=category, title=title, markers=markers, actions=actions, done=done,
                whole_task=True, manual_task=task)


def final_guidance(layout, state):
    """All four stacks are presented for inspection only. No placement request."""
    return _whole_task_guidance(layout,state,None)


def manual_guidance(layout, state, task, *, whole_task=False):
    """A failed rescan needs a concrete manual action, never a second rescan prompt."""
    if task and "nominal_stack" in task:
        task = dict(task,target_mm=_placement_mm(task))
    if whole_task:
        if not task:
            raise ValueError("Missing final manual placement")
        return _whole_task_guidance(layout,state,task)
    markers = []
    focus = _history_focus(layout, state.holds)
    if task:
        site = task["site"]
        title = f"人工接管  ·  将最后一块蓝放到 {site} 顶层"
        markers = [dict(kind="source",label="散放蓝块",xyz_mm=task["source_mm"]),
                   dict(kind="site",label=f"{site} 第3层",xyz_mm=task["target_mm"])]
        actions = ["复扫仍未通过。请先在工位外核实黄圈仅有一块散蓝，青圈底红、中绿对齐且无顶蓝。",
                   "按现场规程确认停机并隔离，核实操作空间无障碍后，才可人工将黄圈蓝块放到青圈。",
                   "其他堆保持原位。已放好不要重复放。画面不符或不能确认请按 Esc 结束。"]
        if focus and focus[0] != site:
            actions.append(f"{focus[0]} 附近的{_COLORS[focus[2]]}色观测仍有冲突，请核对，勿据此搬动该堆。")
        done = f"人工完成并撤离后输入 DONE。只验收 {site} 一次并结束本轮，不再循环复扫。"
    else:
        title = "人工接管  ·  复扫未通过，请核查现场"
        actions = ["无法唯一确定可代放的物块。不要根据疑点移动方块，不确定请按 Esc 结束。"]
        pending = state.pending
        if pending and pending.get("site") and pending.get("layer") in (1,2,3):
            name,level = pending["site"],pending["layer"]
            point = _placement_mm(pending) if "nominal_stack" in pending else _reference(layout,name,level)
            if point:
                markers.append(dict(kind="site",label=f"{name} 第{level}层",xyz_mm=point))
            actions.insert(0,f"从工位外核对 {name} 第 {level} 层与原取块位。已放好的块不要再放一次。")
        elif focus:
            name,level,color = focus
            markers.append(dict(kind="concern",label=f"{name} 观测疑点",xyz_mm=_reference(layout,name,level)))
            actions.insert(0,f"从工位外排查 {name} 附近的{_COLORS[color]}块是否移位、重影或被遮挡。")
        else:
            actions.insert(0,"从工位外逐堆检查层序、移位、遮挡和散块。确认相机与工作台未移动。")
        done = "核查完并撤离后输入 DONE 验收一次。仍无法核实将结束本轮，请勿反复输入。"
    return dict(category="manual_fallback", title=title, markers=markers, actions=actions,
                done=done, manual_task=task)


def _collaboration_guidance(layout, demo, reason=""):
    """Project only the current stopped task. No inference from prior robot plans."""
    step, name = demo["stage"], demo["site"]
    if demo.get("collaboration")=="last_blue":
        sites=sorted(s["id"] for s in layout["sites"])
        if (sites!=["S1","S2","S3","S4"] or name not in sites or step!=3
                or demo.get("layer")!=3 or demo.get("color")!="blue"
                or demo.get("entry_authorized") is not False or demo.get("motion_authorized") is not False
                or demo.get("review_sites")!=sites or not demo.get("retry_after_done")
                or demo.get("before")!={s:2 if s==name else 3 for s in sites}):
            raise ValueError("Invalid final blue review")
        expected={s:"RG" if s==name else "RGB" for s in sites}
        order="   ".join(f"{s} {'红绿蓝'[:len(levels)]}" for s,levels in expected.items())
        # A restored source is historical. Never draw a stale location as a
        # target or ask the operator to repeat an already completed move.
        relocate=bool(demo.get("pick_issue") and "PICK AREA | " in reason)
        markers=[]
        actions=["由下至上    "+order,"只剩一块散蓝。保持各堆原位，不要取下顶蓝。"]
        if relocate:
            markers.append(dict(kind="concern",label="散蓝原位",site="TOP",layer=0,
                                color="blue",xyz_mm=demo["source_mm"]))
            actions.append("现场确认停机并隔离后，只将压线的散蓝移到白板空位，避开拼缝、边界、二维码和各堆。")
        else:
            actions.append("在工位外核对散蓝已放在空白处，远离板缝、边缘、二维码和各堆。已移动勿重做。")
        return dict(category="collaboration_recheck",last_blue=True,stage=step,site=name,
                    title=f"最后一块散蓝  ·  核对四堆和 {name} 红绿支撑",
                    markers=markers,manual_move=False,relocate=relocate,
                    review_sites=sites,expected=expected,actions=actions,
                    done="撤离后输入 DONE 确认所列层序和散蓝。READY 后单独 RESUME。存疑按 Esc。")
    expected = {1:("place_green","green",2), 2:("move_blues","blue",3), 3:("remove_blue","blue",3)}
    if (type(step) is not int or expected.get(step)!=(demo["collaboration"],demo["color"],demo["layer"])
            or demo.get("entry_authorized") is not False or demo.get("motion_authorized") is not False
            or (step==2 and name is not None) or (step==3 and name!="S4")
            or (step!=2 and name not in {s["id"] for s in layout["sites"]})):
        raise ValueError("Invalid collaboration prompt")
    markers = []
    def mark(kind, label, site, layer, xyz):
        coord = _point(xyz)
        if not coord:
            raise ValueError("Missing collaboration location")
        markers.append(dict(kind=kind,label=label,site=site,layer=layer,color=demo["color"],xyz_mm=coord))
    actions = ["先在现场确认停机、隔离并防止重启。头显提示不能证明已停机。"]
    if step==1:
        title = f"人工操作 1/3  ·  将散绿放在 {name} 底红上"
        mark("source","散绿","SRC",0,demo["source_mm"])
        mark("site",f"{name} 第2层",name,2,demo["target_mm"])
        actions += [f"核对黄圈为散绿，青圈 {name} 只有底红。将该绿块对准底红中心轻放。", "只移动这一块。已放好勿重复操作。"]
    elif step==2:
        title = "人工操作 2/3  ·  移动三块散蓝"
        if len(demo["loose_mm"])!=3:
            raise ValueError("Expected three separate loose blue locations")
        for number,xyz in enumerate(demo["loose_mm"],1):
            mark("source",f"散蓝 {number}",f"B{number}",0,xyz)
        actions += ["把三块散蓝分别移到三个新的桌面空位。保留所有堆，尤其是 S4 的顶蓝。"]
        if demo.get("collision_demo"):
            actions += ["其中一块可平放在某堆近旁。勿接触堆，三块要彼此分开且清晰可见。",
                        "其余两块远离各堆。避开板边和原位置。B1–B3 只指当前三个位置。"]
        else:
            actions += ["避开原位置、各堆及板边。B1–B3 只指当前三个位置，不追踪个体。"]
    else:
        title = "人工操作 3/3  ·  取下 S4 顶蓝"
        mark("site","S4 顶蓝",name,3,demo["source_mm"])
        actions += ["只取下 S4 最高的蓝块，平放在桌面空处，避开原位置和所有目标堆。",
                    "保留 S4 底红、中绿及其他块，后端将重新评估待补层。"]
    if demo.get("retry_after_done"):
        sites = demo.get("review_sites",[])
        if sites and (len(sites)!=4 or set(sites)!={"S1","S2","S3","S4"}):
            raise ValueError("Expected four named base checks")
        label, check = {
            1:(f"{name} 中绿",f"核实 {name} 绿块对准底红，原取绿位置已空。"),
            2:("三块散蓝及 S4","三块散蓝都在新空位，S4 顶蓝仍在堆上，其他堆未动。"),
            3:("S4 顶蓝移除","S4 只剩底红、中绿，取下的蓝块已平放在桌面空处。"),
        }[step]
        actions=["请在工位外核实，保持所有方块原位，不要重复搬动。",check]
        expected={}
        if sites:
            actions.append("逐堆核实 S1 至 S4 的底层各有一块红块，其他层按下方顺序摆放。")
            depths=demo.get("before")
            if (not isinstance(depths,dict) or set(depths)!=set(sites)
                    or any(type(level) is not int for level in depths.values())
                    or (step==1 and depths[name]!=1) or (step!=1 and depths["S4"]!=3)):
                raise ValueError("Missing collaboration stack history")
            depths=depths.copy()
            if step in (1,3):
                depths[name]=2
            if sorted(depths.values())!=([2,2,2,2] if step==1 else [2,2,2,3]):
                raise ValueError("Inconsistent collaboration stacks")
            expected={s:"RGB"[:depths[s]] for s in sorted(sites)}
            order="   ".join(f"{s} {'红绿蓝'[:len(seq)]}" for s,seq in expected.items())
            actions.append("由下至上    "+order)
        if "Ambiguous or duplicate red" in reason:
            actions.append("相机无法区分部分底红的观测，请核对有无多余红块。")
        elif "Unresolved red relocation" in reason:
            actions.append("相机发现疑似移位或多出的红块，请确认底红没有移动。")
        # A rejected observation cannot tell where a moved object is now.
        return dict(category="collaboration_recheck",stage=step,site=name,
                    title=f"人工确认 {step}/3  ·  {label}",markers=[],manual_move=False,
                    review_sites=list(sites),expected=expected,actions=actions,
                    done="撤离后输入 DONE 提交本人的逐项确认。仍需相机复核，不符或存疑按 Esc。")
    return dict(category="collaboration_demo",stage=step,site=name,title=title,actions=actions,
                markers=markers,manual_move=True,done="撤离后输入 DONE 申报动作已完成。READY 后另行授权 RESUME，存疑按 Esc。",
                **({"collision_demo":True} if step==2 and demo.get("collision_demo") else {}))


def _collision_guidance(layout, demo, hold, *, restored=False, remote=False):
    """Only the loose cube is actionable. The simulated hit may be on a protected stack."""
    site, status = demo.get("site"), demo.get("status")
    if (site not in {s["id"] for s in layout["sites"]} or demo.get("color")!="blue"
            or demo.get("layer")!=3 or status not in ("predicted_overlap","review_margin","spacing_only")
            or demo.get("entry_authorized") is not False or demo.get("motion_authorized") is not False):
        raise ValueError("Invalid collision demo prompt")
    if demo.get("retry_after_done"):
        previous = restored and "cleared_mm" in demo
        remote = remote and "cleared_mm" in demo
        return dict(category="collision_recheck",site=site,status=status,markers=[],manual_move=False,
                    check_bases=bool(demo.get("check_bases")),
                    after_veto="cleared_mm" in demo, restored_clearance=previous,
                    remote_check=remote,
                    title=("核对 S4 底红中绿顶蓝和清障结果，保持原位" if remote else
                           "断点恢复  ·  核对清障后的现场，无需重新移动" if previous else
                           "新高位红点，恢复授权已取消" if "cleared_mm" in demo else f"人工复核  ·  {site} 旁的散蓝已移开？"),
                    actions=["留在工位外核对。不要重复搬动，也不要碰任何堆。",
                             f"确认 {site} 旁原位已空，该散蓝在桌面新空位，所有堆保持原样。",
                             "核对 S1–S4 底红中绿，只有 S4 有顶蓝。桌面三块散蓝，工作区没有多余红块。"],
                    done="核实后输入 DONE 再次检查。不能确认请按 Esc。")
    xyz = _point(demo.get("xyz_mm",demo.get("source_mm")))
    if not xyz:
        raise ValueError("Missing loose blue location")
    markers = [dict(kind="source",label="只移这块散蓝",site="SRC",color="blue",layer=0,xyz_mm=xyz)]
    prediction = (hold or {}).get("prediction") or {}
    clip = prediction.get("twin_preview") or {}
    # Never promote a spacing veto, an obstacle centre or a previous hold to a contact.
    show_preview = (status!="spacing_only" and prediction.get("blocked") is True
                    and prediction.get("status")==status and clip.get("status")==status
                    and clip.get("frame")=="ots_world" and clip.get("hit_kind") in ("contact_estimate","obstacle_center")
                    and 2<=len(clip.get("frames",()))<=32 and type(clip.get("hit_frame")) is int
                    and 0<=clip["hit_frame"]<len(clip["frames"]) and _point(clip.get("hit_m")) is not None)
    if show_preview:
        label = ("障碍物中心" if clip["hit_kind"]=="obstacle_center" else
                 "预测接触点" if status=="predicted_overlap" else "间隙不足处")
        markers.append(dict(kind="concern",label=label+"（仅供查看）",xyz_mm=_point(clip["hit_m"],1000.)))
    risk = "预计会接触" if status=="predicted_overlap" and prediction.get("status")==status else "间隙不足"
    return dict(category="collision_demo",site=site,status=status,show_preview=show_preview,
                title=f"{site} {risk}  ·  只移开一块散蓝",markers=markers,manual_move=True,
                actions=["先在现场确认停机、隔离并防止重启。头显提示不能证明已停机。",
                         f"只把黄圈内的散蓝移到远离各堆及板边的新空位。不要碰 {site} 或其他堆。",
                         "只移动一次。"+("叉号仅提示风险，不要搬动该处的堆。" if show_preview else "")+
                         "若无法确定散蓝请按 Esc。"],
                done="撤离后输入 DONE 申请复核和重新规划。READY 后另行授权 RESUME。")


def takeover_guidance(layout, reason, *, state=None, stop_location=None, selected=None, move=None,
                      conflict=None, hold=None, scene_row=None, review_request=None, placement_feedback=None,
                      assistance=None, report=None, **_):
    """Shared read-only text for the terminal, the card and archived prompts."""
    if review_request and review_request.get("scope") == "whole_task":
        # A question alone supplies no reliable source for a manual transfer.
        notice._content(review_request)
        return final_guidance(layout, state)
    demo = getattr(state,"demo_pause",None)
    if (demo and not review_request and not getattr(state,"pending",None)
            and stop_location in ("station Home","Home")):
        if demo.get("kind")=="collaboration_demo":
            return _collaboration_guidance(layout,demo,reason or "")
        if demo.get("kind")=="collision_demo":
            return _collision_guidance(layout,demo,hold,restored=(reason or "").startswith("Restored operator step."),
                                       remote=(demo.get("remote_site")=="S4" or
                                               any(h.get("remote_site")=="S4" for h in getattr(state,"holds",()))))
        name = f"{demo['site']} 第 {demo['layer']} 层{_COLORS[demo['color']]}块"
        markers = [dict(kind="concern",label=name,color=demo["color"],xyz_mm=demo["xyz_mm"])]
        actions = [_WATCH, f"确认已停稳并按现场规程防止重启后，将{name}移到工作面空处。"]
        if demo.get("loose"):
            loose = demo["loose"]
            label = f"散放的{_COLORS[loose['color']]}块"
            markers.append(dict(kind="concern",label=label,color=loose["color"],xyz_mm=loose["xyz_mm"]))
            actions.append(f"再将标出的{label}挪到另一空处。两块都平放，避开堆位、板边和其他方块。")
        return dict(category="demo_pause",title="演示暂停 · 改变物块位置",markers=markers,
                    actions=actions,done="撤离后输入 DONE 检查变化。确认新任务及现场条件后再单独授权 RESUME。")
    report = report or {}
    inventory = getattr(state,"inventory",None)
    if not inventory or any(r in reason for r in (report.get("plan") or {}).get("reasons",[])):
        inventory = report.get("inventory_evidence") or inventory
    details = _details(layout, reason, inventory=inventory, scene_row=scene_row,conflict=conflict,
                       pending=getattr(state,"pending",report.get("pending_placement")),
                       holds=getattr(state,"holds",report.get("held_conflicts", ())),
                       selected=selected or move, hold=hold, review_request=review_request,
                       placement_feedback=placement_feedback,assistance=assistance)
    if stop_location == "work transition" and details["done"] == _DONE:
        details["done"] = "检查后撤离，回终端输入 DONE 原地复扫。机械臂不会让开视野，仍无法核实请按 Esc 结束。"
    if not review_request and not getattr(state,"pending",None) and details["category"]=="vision":
        releases = [site for site,r in (inventory or {}).get("completed_stacks",{}).items()
                    if r.get("scope")=="release_stack" and r.get("status")=="HUMAN_CONFIRMED"]
        if releases:
            details["actions"].insert(0,"、".join(releases)+" 已记录整堆确认。当前复扫用于排查新观测，请勿重复放蓝块。")
    if not details["markers"] and layout.get("sites") and "coordinate frame changed" not in reason:
        for site in layout["sites"]:
            details["markers"].append(dict(kind="site",label=site["id"]+" 参考",
                                           xyz_mm=_point(site["surface_center_xyz"],1000.)))
        details["actions"].append("未定位到具体物块，青色圈仅标示堆位。")
    return details


def _render(root,output,stamp,*,attempt,reason,state=None,layout=None,stop_location=None,
            selected=None,move=None,hold=None,assistance=None,replay=False,guidance=None,**kwargs):
    from PIL import Image
    manifest = _read(root/"images/manifest.json")
    layout = layout or manifest.get("layout",{})
    previous = root/f"review_{attempt-1:02d}" if attempt>1 else root
    report = _read(previous/"preflight.json") if replay or state is None else {}
    if replay and not hold and assistance and assistance.get("scope")=="assistance":
        recorded = _read(previous/"twin-hold.json")
        if recorded.get("reason") and recorded["reason"] in reason:
            hold = recorded
    selected = selected or move
    if replay and not selected and ("locked pick location" in reason or "mm above the table" in reason):
        # Only the explicitly recorded, never-started first transfer can be
        # referred to after a later inventory changes its temporary handles.
        result = _read(root/"command_result.json")
        if result.get("work_status")=="NOT_STARTED" and not result.get("verified_placements"):
            if not any(root.glob("resume_*")):
                selected = _read(root/"selection_01.json").get("selected")
    details = guidance or takeover_guidance(layout,reason,state=state,stop_location=stop_location,selected=selected,
                                           hold=hold,assistance=assistance,report=report,**kwargs)
    info = dict(reason=reason,stop_location=stop_location,attempt=attempt,monotonic_s=stamp,
                entry_authorized=False,motion_authorized=False,replay=replay,views=[],**details)
    config = manifest.get("config",{})
    pictures = []
    incident = details.get("observation") if details.get("category")=="external_obstacle" else None
    if incident:
        from holosync.stack9_event_frames import load_event_frames, event_path
        exact = load_event_frames(root/"images",incident)
    for spec in config.get("cameras",())[:3]:
        try:
            sid = spec["sensor_id"]
            if incident and sid in exact:
                rgb, _, metadata = exact[sid]
                if metadata.get("serial")!=spec["serial"]:
                    continue
                captured = incident["image_capture_times_s"][sid]
                path = event_path(root/"images",sid,captured)
                picture = Image.fromarray(rgb)
                points = _project(config,spec,metadata,picture.size,info["markers"])
                pictures.append(picture)
                info["views"].append(dict(sensor_id=sid,image=path.relative_to(root).as_posix(),
                                           age_s=stamp-captured,points=points,incident_frame="exact"))
                continue
            entry = _frame(root/"images",spec,incident["observed_at_s"] if incident else stamp)
            if entry is None:
                continue
            path,row = entry
            with Image.open(path) as image:
                points = _project(config,spec,row["source"],image.size,info["markers"])
                pictures.append(image.convert("RGB"))
            info["views"].append(dict(sensor_id=spec["sensor_id"],image=path.relative_to(root).as_posix(),
                                       age_s=stamp-row["observed_at_s"],points=points,
                                       **({"incident_frame":"adjacent"} if incident else {})))
        except (OSError,ValueError,KeyError,TypeError):
            continue
    output.mkdir(parents=True,exist_ok=True)
    path=output/f"takeover_{attempt:02d}.png"
    with path.with_suffix(".json").open("x",encoding="utf8") as log:
        json.dump(info,log,ensure_ascii=False,allow_nan=False,indent=2)
    return path,_card(path,info,pictures)


def replay_takeover(session, output_dir, attempt=1):
    """Render a logged prompt from saved views only. Never displays a window."""
    root = Path(session)
    with (root/"takeover.jsonl").open(encoding="utf8") as events:
        event, = [e for e in map(json.loads,events)
                  if e["state"]=="HUMAN_TAKEOVER" and e["attempt"]==attempt]
    event.pop("state")
    return _render(root,Path(output_dir),event.pop("monotonic_s"),replay=True,**event)[0]


class _Display:
    def __init__(self,folder,kwargs):
        self.closed = threading.Event()
        self.worker = threading.Thread(target=self._worker,args=(Path(folder),time.monotonic(),kwargs),
                                       name="stack9-takeover-display",daemon=True)
        self.worker.start()

    def _worker(self,folder,stamp,kwargs):
        def record(status, **extra):
            # Presentation diagnostics are separate from the operator's decision.
            with suppress(OSError, ValueError):
                with (folder/f"takeover_{kwargs['attempt']:02d}.display.jsonl").open("a",encoding="utf8") as f:
                    f.write(json.dumps(dict(status=status,monotonic_s=time.monotonic(),**extra))+"\n")

        path = None
        try:
            path,image = _render(folder,folder,stamp,**kwargs)
            record("saved",image=path.name)
            if self.closed.is_set():
                record("prompt_closed")
                return
            print(f"Stack9 | {path}",flush=True)
            if not notice._interactive():
                record("skipped",reason="not_local_interactive_console")
                print("Stack9 | No local interactive console. Open the PNG above.",flush=True)
                return
            notice._show(image,self.closed,on_shown=lambda:record("shown"))
            record("closed")
        except Exception as exc:
            # A failed illustration must never acknowledge or abort the prompt.
            record("error",error=repr(exc))
            if not self.closed.is_set():
                with suppress(Exception):
                    fallback = "Open the PNG above." if path else "Use terminal instructions."
                    print(f"Stack9 popup unavailable ({exc}). {fallback}",flush=True)

    def close(self):
        self.closed.set()
        self.worker.join(timeout=1.)

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()


def show_takeover(folder, *, reason, attempt, state=None, review_request=None, assistance=None,
                  placement_feedback=None, stop_location=None, layout=None, **kwargs):
    """Keep terminal input and control authority independent of the optional UI."""
    try:
        return _Display(folder,dict(reason=reason,attempt=attempt,state=state,
                    review_request=review_request,assistance=assistance,placement_feedback=placement_feedback,
                    stop_location=stop_location,layout=layout,**kwargs))
    except (RuntimeError,OSError):
        if review_request and review_request.get("scope") == "whole_task":
            task = (kwargs.get("guidance") or {}).get("manual_task")
            if task:
                review_request = dict(review_request,manual_site=task["site"])
        return notice.review_notice(review_request or assistance)
