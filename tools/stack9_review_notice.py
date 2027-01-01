"""Read-only, non-activating companion to a stopped Stack9 terminal prompt.

No keyboard hooks, buttons, focus changes, robot transport, or review decisions.
The terminal remains the only input and always works without a GUI.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import threading


_LABELS = ("红", "绿", "蓝")
_COLORS = ("red", "green", "blue")
_INK = ("#AE2A3F", "#137447", "#1D63AE")
_RESUME_TITLE = "断点恢复核验"
_RELEASE_TITLE = "放蓝后整堆确认"
_LAYER_TITLE = "单层实测确认"
_BASE_TITLE = "底红和中绿复核"
_WHOLE_TITLE = "整场人工验收"


def _interactive():
    # scipy imports unittest in production. Check the actual CLI entry point
    # instead of inferring a test process from an imported module.
    return (sys.platform == "win32" and sys.argv
            and Path(sys.argv[0]).name.lower() == "rizon_stack9.py"
            and not any(os.environ.get(k) for k in ("CI", "PYTEST_CURRENT_TEST", "SSH_CONNECTION"))
            and os.environ.get("SESSIONNAME", "console").lower() == "console"
            and sys.stdin is not None and sys.stdout is not None
            and sys.stdin.isatty() and sys.stdout.isatty())


def _resume_lines(request):
    """Use the stopped prompt's named columns only, never infer an unseen layer."""
    lines = []
    for item in request["items"]:
        name, levels, missing = item["site"], tuple(item["levels"]), tuple(item["missing"])
        if (name not in ("S1", "S2", "S3", "S4") or not levels or levels != _COLORS[:len(levels)]
                or not set(missing) <= set(levels) or len(set(missing)) != len(missing)):
            raise ValueError("Invalid checkpoint column")
        counts = tuple(item["observed_counts"][c] for c in levels)
        if any(type(n) is not int or not 0 <= n <= 7 for n in counts):
            raise ValueError("Invalid checkpoint observations")
        order = ("仅底红，上方为空", "底红、中绿，顶层为空", "底红、中绿、顶蓝")[len(levels)-1]
        lines.append((name, order, tuple(i+1 for i,c in enumerate(levels) if c in missing), counts))
    if not lines or len(lines) != len({line[0] for line in lines}):
        raise ValueError("Expected distinct named checkpoint columns")
    return tuple(lines)


def _content(request):
    if request["scope"] == "whole_task":
        sites = request.get("sites", ())
        manual = request.get("manual_site")
        if (sorted(sites) != ["S1","S2","S3","S4"] or (manual is not None and manual not in sites)
                or tuple(request.get("order", ("red","green","blue"))) != ("red","green","blue")
                or request.get("motion_authorized") or request.get("entry_authorized")):
            raise ValueError("Expected an explicit four-stack confirmation")
        if manual:
            lines = (f"核实 {manual} 顶蓝。已放好请勿重复放置。",
                     "仅缺一块时，确认停机、隔离和净空后才可代放。")
        else:
            lines = ("保持原位，请勿搬块或补放。",)
        return _WHOLE_TITLE, lines + ("从工位外核实 S1–S4 共 12 块，每堆三块。",
                                      "底红、中绿、顶蓝且对齐，原取块位已空，无多余块。",
                                      "视觉冲突将保留。看不清或不符请按 Esc 结束。")
    if request["scope"] == "resume_inventory":
        return _RESUME_TITLE, _resume_lines(request)
    if request["scope"] == "covered_base":
        from holosync.stack9_shared import covered_base_item
        item = covered_base_item(request, ("S1","S2","S3","S4"))
        return _BASE_TITLE, ((item["site"],"底红、中绿对齐，周围无多余物体？",(1,2),()),)
    if request["scope"] == "measured_layer":
        item, = request["items"]
        site, level = item["site"], item["layer"]
        overlap = request.get("source_overlap") is True
        if (site not in ("S1","S2","S3","S4") or level not in (1,2,3)
                or _COLORS[level-1] != item["color"]
                or request["source_clear_frames"] != (0 if overlap else 7)
                or overlap and (level!=1 or request.get("exclusive_target_frames")!=7)):
            raise ValueError("Invalid measured layer")
        label = ("取放区重叠。仅一块底红，无第二块？" if overlap else
                 f"第 {level} 层{_LABELS[level-1]}色，偏移 {item['site_planar_mm']:.1f} mm，原位空？")
        return _LAYER_TITLE, ((site,label,(level,),tuple([7]*level)),)
    if request["scope"] == "release_stack":
        item, = request["items"]
        site = item["site"]
        counts = tuple(item["observed_counts"][c] for c in _COLORS)
        if (site not in ("S1","S2","S3","S4") or not request.get("source_mm") or not item.get("top_mm")
                or any(type(n) is not int or not 0 <= n <= 7 for n in counts)):
            raise ValueError("Invalid released stack review")
        return _RELEASE_TITLE, ((site,"底红、中绿、顶蓝对齐，原取块位已空？",(),counts),)
    if request["scope"]=="remote_corners":
        names=dict(zip(_COLORS,_LABELS))
        return "远角需要人工完成",tuple((f"{x['site']}  ·  Tag {x['tag']}",
              "请核对已有层，按从下到上的顺序补齐。",0,
              " → ".join(names[c] for c in x["remaining"])) for x in request["items"])
    if request["scope"] == "assistance":
        site,level = request["site"],request["layer"]
        if site not in ("S1","S2","S3","S4") or level not in (1,2,3) or _COLORS[level-1] != request["color"]:
            raise ValueError("Invalid assistance request")
        if request.get("relocation"):
            point = request["relocation"]
            if (len(point["offset_xz_mm"]) != 2 or point["anchor"] not in ("S1","S2","S3","S4")
                    or point["motion_authorized"] is not False or point["entry_authorized"] is not False
                    or not point["hypothetical"]):
                raise ValueError("Invalid staging point")
            return f"只挪散放的{_LABELS[level-1]}块", ((site,request["source_mm"],-1,point),)
        xyz = " / ".join(f"{x:.1f}" for x in request["source_mm"])
        action = f"{_LABELS[level-1]}块  →  {site} 第 {level} 层"
        reason = ("无法验证机械臂路径，尚未证实有方块阻挡。" if request["status"]=="unknown_ik"
                  else "预测未通过，请核对本步与避障提示。")
        return "本步需要协助", ((action,reason,0,xyz),)
    title = {"placement": "放置后复核", "final": "最终堆叠复核"}[request["scope"]]
    lines = []
    for item in request["items"]:
        site, level = item["site"], item["missing_layer"]
        counts = tuple(item["observed_counts"][c] for c in _COLORS)
        if (site not in ("S1", "S2", "S3","S4") or level not in (1,2)
                or _COLORS[level-1] != item["missing_color"]
                or any(type(n) is not int or not 0 <= n <= 7 for n in counts)):
            raise ValueError("Invalid layer review request")
        lines.append((site, f"第 {level} 层是{_LABELS[level-1]}色方块吗？", level, counts))
    if not 1 <= len(lines) <= 4 or len({r[0] for r in lines}) != len(lines):
        raise ValueError("Expected one request per site")
    return title, tuple(lines)


def _stage_card(title, line, font):
    from PIL import Image, ImageDraw
    site, source, _, point = line
    ink, muted, accent = "#113350", "#4A6179", "#006E60"
    body, bold, small = font(17),font(18,True),font(15)
    image = Image.new("RGB",(456,546),"#F1F5F9")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0,0,456,57),fill=ink)
    draw.text((18,12),title,fill="white",font=font(22,True))
    draw.text((438,28),"Stack9  ·  临时摆位",fill="#BFDBFE",font=small,anchor="rm")
    dx,dz = point["offset_xz_mm"]
    draw.text((20,71),f"相对 {point['anchor']} 中心    X {dx:+} mm    Z {dz:+} mm",font=bold,fill=ink)
    draw.text((20,102),f"放到桌面空心圈处，保留各堆。{site} 由机械臂续放。",font=body,fill=ink)
    draw.rounded_rectangle((16,140,440,364),radius=12,fill="white",outline="#CBD5E1")
    start, end = source[::2],point["center_mm"][::2]
    positions = point["sites_xz_mm"]
    xs, zs = zip(start,end,*positions.values())
    scale = min(292/max(1,max(xs)-min(xs)),154/max(1,max(zs)-min(zs)))
    def pixel(p):
        return (round(228+(p[0]-(max(xs)+min(xs))/2)*scale),
                round(252-(p[1]-(max(zs)+min(zs))/2)*scale))
    draw.text((29,151),"俯视图",font=small,fill=muted)
    draw.text((29,176),"↑ +Z",font=small,fill=muted)
    draw.text((29,198),"→ +X",font=small,fill=muted)
    draw.line([pixel(positions[point["anchor"]]),pixel(end)],fill="#82B8AF",width=3)
    for name,pos in positions.items():
        x,y = pixel(pos)
        draw.rounded_rectangle((x-21,y-15,x+21,y+15),radius=6,fill="#DFE9F1")
        draw.text((x,y-1),name,font=small,fill=ink,anchor="mm")
    for pos,color,text,solid in ((start,"#254F9D","原位",True),(end,accent,"暂放",False)):
        x,y = pixel(pos)
        draw.ellipse((x-13,y-13,x+13,y+13),fill=color if solid else "white",outline=color,width=4)
        draw.text((x+20,y-1),text,font=small,fill=color,anchor="lm")
    fmt = lambda xyz: " / ".join(f"{v:.1f}" for v in xyz)
    draw.text((20,378),"原位    "+fmt(source),font=body,fill=muted)
    draw.text((20,409),"暂放    "+fmt(point["center_mm"]),font=bold,fill=accent)
    draw.text((436,405),"OTS XYZ  ·  mm",font=small,fill=muted,anchor="rm")
    draw.text((20,451),"仅为预测。未确认停机并隔离前，禁止进入。",font=bold,fill="#932C24")
    draw.text((20,484),"撤离后在终端输入 DONE 复扫，不会启动运动。",font=body,fill=ink)
    draw.text((20,513),"核对新计划后按终端提示另行授权。按 Esc 结束。",font=small,fill=muted)
    return image


def _render(title, lines):
    from PIL import Image, ImageDraw, ImageFont

    folder = Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts"
    def font(px, bold=False):
        return ImageFont.truetype(str(folder/("msyhbd.ttc" if bold else "msyh.ttc")), px)
    if title == _WHOLE_TITLE:
        image = Image.new("RGB",(500,194+len(lines)*32),"#0e2034")
        draw = ImageDraw.Draw(image)
        draw.text((20,14),title,fill="white",font=font(22,True))
        for i,line in enumerate(lines):
            draw.text((20,62+32*i),line,fill="#ecf7ff",font=font(17))
        y = 74+32*len(lines)
        draw.text((20,y),"未确认停机并隔离前，禁止进入。现场无人体检测。",fill="#ffbc86",font=font(17,True))
        draw.text((20,y+36),"四堆无误并撤离后，输入 DONE 直接完成整场任务。",fill="white",font=font(17,True))
        draw.text((20,y+72),"COMPLETE 后不再复扫，不授权运动。",fill="#adceeb",font=font(16))
        return image
    if lines[0][2] == -1:
        return _stage_card(title,lines[0],font)
    small, body, emphasis, heading = font(15), font(17), font(18,True), font(22,True)
    width, height = 456, 253 + len(lines)*94
    image = Image.new("RGB",(width,height),"#F1F5F9")
    draw = ImageDraw.Draw(image)
    navy = "#123451"
    draw.rectangle((0,0,width,59),fill=navy)
    draw.text((20,14),title,fill="white",font=heading)
    draw.text((width-20,30),"Stack9  ·  人工核对",fill="#BFDBFE",font=small,anchor="rm")
    assist = lines[0][2] == 0
    corners = title=="远角需要人工完成"
    resume = title in (_RESUME_TITLE,_RELEASE_TITLE,_LAYER_TITLE,_BASE_TITLE)
    intro = lines[0][1] if assist else "从下到上应为红、绿、蓝。数字为相机检出帧数。"
    if resume:
        intro = "核对各堆原位、对齐且无多余物体。请勿搬块。"
    if title == _RELEASE_TITLE:
        intro = "请勿补放。相机会复核顶蓝和原取块位。"
    if title == _LAYER_TITLE:
        intro = "DONE 确认该层，不启动。RESCAN 仅刷新。"
    if title == _BASE_TITLE:
        intro = "请勿搬块。DONE 仅确认所示堆的红绿两层。"
    draw.text((20,72),intro,fill=navy,font=body)
    y = 108
    for site, question, layer, counts in lines:
        draw.rounded_rectangle((16,y,width-16,y+84),radius=9,fill="white",outline="#C9D6E2")
        draw.text((30,y+8),site,font=heading,fill=navy)
        if assist:
            draw.text((30,y+49),f"建议补齐    {counts}" if corners else f"待抓中心 OTS (mm)   {counts}",font=body,fill=navy)
            y += 94
            continue
        draw.text((82,y+10),question,font=emphasis,fill=navy)
        if title == _BASE_TITLE:
            draw.text((30,y+49),"第一层  红",font=body,fill=_INK[0])
            draw.text((173,y+49),"第二层  绿",font=body,fill=_INK[1])
        for i, n in enumerate(counts):
            x = 30 + i*134
            active = i+1 in layer if resume else layer == i+1
            draw.rounded_rectangle((x,y+42,x+126,y+74),radius=5,
                                   fill="#FFF5DC" if active else "#EDF3F8",
                                   outline="#DC910A" if active else None,width=2)
            draw.text((x+63,y+57),f"{i+1} 层 {_LABELS[i]}  {n}/7",fill=_INK[i],font=small,anchor="mm")
        y += 94
    draw.text((20,y+4),"请在工位外观察，严禁进入未隔离的工位。",fill="#932C24",font=emphasis)
    draw.text((20,y+39),"回终端核实状态，READY 后另输 RESUME 继续或 RESUME ONE 单步。" if resume else
              "请回原终端操作",font=small,fill="#4C6375")
    draw.text((20,y+66),"核实后已撤离" if resume else ("处理后已撤离" if assist else "全部核实无误"),font=body,fill=navy)
    draw.text((159,y+66),"DONE + Enter",font=emphasis,fill=navy)
    draw.text((292,y+68),"仅更新状态" if resume else "复扫，不授权运动",font=small,fill=navy)
    draw.text((20,y+102),"看不清或不符",font=body,fill=navy)
    draw.text((159,y+102),"Esc",font=emphasis,fill=navy)
    draw.text((292,y+104),"结束本轮",font=small,fill=navy)
    return image


def _show(content, closed, *, on_shown=None):
    """Own the native window on this thread for its entire lifetime."""
    import ctypes as ct
    from ctypes import wintypes as w
    from PIL import ImageWin

    ui = ct.WinDLL("user32", use_last_error=True)
    ui.CreateWindowExW.argtypes = (w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD,
                                  ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                                  w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID)
    ui.CreateWindowExW.restype = w.HWND
    ui.SetLayeredWindowAttributes.argtypes = (w.HWND, w.COLORREF, w.BYTE, w.DWORD)
    ui.ShowWindow.argtypes = (w.HWND, ct.c_int)
    ui.IsWindowVisible.argtypes = (w.HWND,)
    ui.DestroyWindow.argtypes = (w.HWND,)
    ui.PeekMessageW.argtypes = (ct.POINTER(w.MSG), w.HWND, w.UINT, w.UINT, w.UINT)
    ui.DispatchMessageW.argtypes = (ct.POINTER(w.MSG),)
    area = w.RECT()
    if ui.GetSystemMetrics(0x1000):
        raise OSError("Remote desktop session")
    if not ui.SystemParametersInfoW(48,0,ct.byref(area),0):
        raise ct.WinError(ct.get_last_error())
    image = content if hasattr(content,"size") else _render(*content)
    width, height = image.size
    space = area.right-area.left-32, area.bottom-area.top-32
    if min(space) < 1:
        raise OSError("No usable desktop work area")
    if width > space[0] or height > space[1]:
        image.thumbnail(space)
        width, height = image.size
    dib = ImageWin.Dib(image)
    # WS_EX_NOACTIVATE | TOOLWINDOW | TOPMOST | LAYERED | TRANSPARENT.
    # With WS_DISABLED the card can neither focus nor accept user input.
    hwnd = ui.CreateWindowExW(0x080800A8, "STATIC", "HoloSync Stack9", 0x88000000,
                              area.right-width-16, area.top+16, width,height,None,None,None,None)
    if not hwnd:
        raise ct.WinError(ct.get_last_error())
    try:
        if closed.is_set():
            return
        if not ui.SetLayeredWindowAttributes(hwnd,0,255,2):
            raise ct.WinError(ct.get_last_error())
        ui.ShowWindow(hwnd,4)  # SW_SHOWNOACTIVATE
        if not ui.IsWindowVisible(hwnd):
            raise OSError("Windows did not show the review window")
        msg = w.MSG()
        paint = True
        while not closed.is_set():
            while not closed.is_set() and ui.PeekMessageW(ct.byref(msg),hwnd,0,0,1):
                ui.DispatchMessageW(ct.byref(msg))
                paint |= msg.message == 15  # WM_PAINT
            if paint and not closed.is_set():
                dib.draw(ImageWin.HWND(hwnd),(0,0,width,height))
                if on_shown is not None:
                    on_shown()
                    on_shown = None
                paint = False
            closed.wait(.05)
    finally:
        ui.DestroyWindow(hwnd)


def _worker(content, closed):
    try:
        _show(content,closed)
    except Exception:
        # Optional presentation only. The CLI already contains the full prompt.
        return


@contextmanager
def review_notice(request):
    """Show only while the original stopped terminal is waiting for DONE."""
    worker = None
    closed = threading.Event()
    try:
        try:
            if request and _interactive():
                content = _content(request)
                candidate = threading.Thread(target=_worker,args=(content,closed),
                                             name="stack9-review-notice",daemon=True)
                candidate.start()
                worker = candidate
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError):
            pass
        yield
    finally:
        closed.set()
        if worker is not None:
            worker.join(timeout=1.)
