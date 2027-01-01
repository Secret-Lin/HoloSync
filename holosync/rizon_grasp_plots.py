"""Headless single-marker diagnostics. No hardware, web service or remote assets."""
from html import escape
from itertools import groupby
import json
import math
import os
from pathlib import Path

import numpy as np

INK, MUTED, LINE = "#112d43", "#4b6476", "#dfe8ee"
TEAL, ORANGE, BLUE = "#007c78", "#c0501a", "#355ca8"
PHASES = {"fit": "#cae9e4", "validation": "#d6e1fb", "invalid": "#e2e5e9"}


def _number(value):
    return float(value) if isinstance(value, (float, int, np.number)) and math.isfinite(value) else None


def _mm(position):
    if position is None or len(position) != 3 or any(_number(v) is None for v in position):
        return None
    return [float(v)*1000 for v in position]


def _rows(series, max_gap=.18):
    """Insert explicit breaks for missing packets rather than interpolating a trajectory."""
    rows = []
    epoch = None
    for s in series:
        t = _number(s.get("t_s"))
        if t is None:
            continue
        if rows and (t - rows[-1][0] > max_gap or s.get("epoch") != epoch):
            rows.append(((t + rows[-1][0])/2, "invalid", None, None, None, None))
        epoch = s.get("epoch")
        if s.get("phase") == "invalid":
            rows.append((t, "invalid", None, None, None, None))
        else:
            rows.append((t, s.get("split") or s.get("phase"), _mm(s.get("ball_ots_m")),
                         _mm(s.get("predicted_ots_m")), _number(s.get("marker_error_mm")),
                         _number(s.get("robot_error_mm"))))
    return rows


def _value(v):
    return f"{v:.2f} mm" if _number(v) is not None else "—"


def _summary(report, tr):
    native = report.get("native_ots") or {}
    lag = _number((report.get("motion_lag") or {}).get("lag_ms"))
    marker = _value((report.get("marker_validation") or {}).get("rms_mm"))
    motion = _value((report.get("motion") or {}).get("rms_mm"))
    offset = tr("未估计", "n/a") if lag is None else f"{lag:+g} ms"
    return "      ".join((tr("有效 OTS 帧", "Tracked") + f"  {native.get('tracked', 0)}/{native.get('total', 0)}",
                         tr("原频率离散 RMS", "Native RMS") + "  " + _value(native.get("rms_mm")),
                         tr("末端系留出 RMS", "EE holdout RMS") + "  " + marker,
                         tr("运动 RMS", "Motion RMS") + "  " + motion,
                         tr("时延估计", "Lag") + "  " + offset))


def _overview(path, report, rows):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1]/"artifacts"/".matplotlib"))
    from matplotlib import font_manager, rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((font for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei",
                                   "PingFang SC", "WenQuanYi Zen Hei") if font in available), None)

    def tr(zh, en):
        return zh if font else en

    with rc_context({"font.family": font or "DejaVu Sans", "axes.unicode_minus": False,
                     "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "axes.edgecolor": LINE, "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "grid.color": LINE}):
        fig = Figure(figsize=(14, 9.6), dpi=128, facecolor="white")
        FigureCanvasAgg(fig)
        text = fig.text
        validation = report.get("validation") or {}
        label = {"simulation": tr("模拟数据", "SIMULATION"), "live": tr("实机记录", "RECORDED")}.get(
            report.get("source"), tr("数据来源未确认", "UNKNOWN SOURCE"))
        count = report.get("validation_count", 0)
        rms = _value(validation.get("rms_mm")) if count else tr("未验证", "Not evaluated")
        text(.05, .943, tr("单球轨迹与抓取一致性", "Single-marker consistency"), size=21, weight="bold")
        text(.05, .869, _summary(report, tr), size=10.2, color=MUTED)
        text(.95, .948, label + "    /    " + tr("仅供诊断", "DIAGNOSTIC ONLY"), size=12,
             ha="right", color=TEAL, weight="bold")
        text(.05, .902, tr("拟合姿态", "Fit holds") + f"  {report.get('fit_count', 0)}      " +
             tr("独立留出姿态", "Held-out poses") + f"  {count}      " +
             tr("留出 RMS", "Holdout RMS") + f"  {rms}      " +
             tr("留出最大误差", "Holdout max") + "  " + _value(validation.get("max_mm") if count else None),
             size=12, color=BLUE)
        status = str(report.get("handeye_status") or "unknown")
        handeye = {"rejected": "未通过", "accepted": "通过", "simulation": "模拟", "unknown": "未确认"}.get(status, status)
        text(.95, .902, tr("手眼标定", "Hand-eye") + "  " + tr(handeye, status),
             ha="right", color=ORANGE, size=11)

        text(.05, .818, tr("OTS 三维轨迹", "OTS trajectories") + "   /   mm", size=13, weight="bold")
        text(.54, .818, tr("空间分布 · OTS 俯视", "Workspace · OTS top view") + "   /   mm", size=13, weight="bold")
        time = np.array([r[0] for r in rows])
        ax = fig.add_axes([.043, .481, .425, .315], projection="3d")
        ax.view_init(elev=24, azim=-53, vertical_axis="y")
        xy = fig.add_axes([.575, .478, .365, .305])
        xy.set_aspect("equal", adjustable="datalim")
        xy.set_xlabel("X"); xy.set_ylabel("Z")
        xy.grid(True); xy.set_axisbelow(True)
        ax.set_xlabel("X", labelpad=10); ax.set_ylabel("Y", labelpad=10); ax.set_zlabel("Z", labelpad=10)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis, xy.xaxis, xy.yaxis):
            axis.set_major_locator(MaxNLocator(5))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor("#f1f6fa")
            axis.pane.set_edgecolor(LINE)
        paths = []
        for col, label, color, style in ((2, tr("实测球心", "Measured"), TEAL, "-"),
                                         (3, tr("机器人预测", "Predicted"), ORANGE, "--")):
            xyz = np.array([r[col] or [np.nan]*3 for r in rows], float).reshape(-1, 3)
            if np.isfinite(xyz).any():
                paths.append(xyz)
                ax.plot(*xyz.T, linestyle=style, marker=".", ms=2, lw=1.8, color=color, label=label)
                if col == 2:
                    xy.plot(xyz[:, 0], xyz[:, 2], lw=1, color="#9eb4c3", marker=".", ms=1, zorder=1)
        if paths:
            xyz = np.vstack(paths)
            spans = np.ptp(xyz[np.isfinite(xyz[:, 0])], axis=0)
            ax.set_box_aspect(np.maximum(spans, max(1., spans.max()*.16)), zoom=.96)
            ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.075), frameon=False, ncol=2)
        else:
            ax.set_axis_off()
            ax.text2D(.5, .5, tr("暂无有效轨迹", "No tracked marker"), transform=ax.transAxes, ha="center")

        holds = [h for h in report.get("holds", []) if _mm(h.get("ball_ots_m")) is not None]
        for split in ("fit", "validation"):
            group = [h for h in holds if h.get("split") == split]
            if not group:
                continue
            x, _, z = np.array([_mm(h["ball_ots_m"]) for h in group]).T
            if split == "fit":
                xy.scatter(x, z, s=48, edgecolors=TEAL, facecolors="white", linewidths=1.7, zorder=3)
            else:
                errors = [_number(h.get("robot_error_mm")) for h in group]
                colors = dict(c=errors, cmap="magma_r", vmin=0) if None not in errors else dict(color=BLUE)
                scatter = xy.scatter(x, z, **colors, edgecolors=INK, s=74, zorder=4)
                if None not in errors:
                    cb = fig.colorbar(scatter, ax=xy, pad=.03, fraction=.045)
                    cb.set_label(tr("留出误差", "Holdout error") + " (mm)")
        xy.margins(.15)
        if not holds:
            xy.text(.5, .9, tr("暂无独立静止姿态", "No independent holds"), ha="center", transform=xy.transAxes)
        text(.54, .789, tr("空心为拟合姿态，实心为留出姿态", "Open: fit   /   Filled: holdout"), color=MUTED)

        text(.05, .38, tr("逐帧误差", "Per-frame residuals") + "   /   mm", size=13, weight="bold")
        trend = fig.add_axes([.077, .135, .87, .209])
        trend.grid(axis="y"); trend.set_axisbelow(True)
        keys = {k: tr(zh, en) for k, zh, en in [("fit", "拟合窗", "Fit"),
                ("validation", "留出窗", "Holdout"), ("invalid", "无效或缺帧", "Unavailable")]}
        if len(time):
            edges = np.r_[time[0]-.03, (time[:-1]+time[1:])/2, time[-1]+.03]
            for phase, group in groupby(range(len(rows)), key=lambda j: rows[j][1]):
                ids = list(group)
                if phase in PHASES:
                    trend.axvspan(edges[ids[0]], edges[ids[-1]+1], color=PHASES[phase], lw=0, zorder=0)
            trend.set_xlim(edges[0], edges[-1])
        for col, label, color in ((4, tr("球相对末端刚体", "Ball in EE"), TEAL),
                                  (5, tr("机器人预测残差", "Robot residual"), ORANGE)):
            values = np.array([r[col] for r in rows], float)
            if np.isfinite(values).any():
                trend.plot(time, values, color=color, label=label, lw=1.55, marker=".", ms=2)
        if not trend.lines:
            trend.text(.5, .5, tr("暂无可比较的误差数据", "No comparable residuals"),
                       ha="center", transform=trend.transAxes)
        trend.set_ylim(bottom=0)
        trend.set_xlabel(tr("采集时间 (s)", "Elapsed time (s)"))
        legend = trend.lines + [Patch(color=PHASES[k], label=v) for k, v in keys.items()]
        trend.legend(handles=legend, loc="lower right", bbox_to_anchor=(1, 1.065), ncol=5,
                     frameon=False, borderaxespad=0, columnspacing=1.4)
        text(.05, .038, tr("仅比较反光球球心。运动残差包含配时影响，不代表绝对 TCP 定位精度。单点不能观测绕该点的转动。",
                             "Marker only. Motion residuals include timing effects. Rotation about the marker remains unobserved."),
             color=MUTED)
        fig.savefig(path, facecolor="white")
        fig.clear()


_HTML = """<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>HoloSync · 单球验证</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f6;color:#112d43;font:16px/1.6 'Microsoft YaHei',sans-serif}
main{max-width:1240px;margin:auto;padding:20px}img,section{width:100%;background:white;border-radius:12px}
header,nav{display:flex;align-items:center;gap:14px;flex-wrap:wrap}header{padding:0 0 16px}
b{color:#007c78}a{margin-left:auto;color:#355ca8}section{padding:22px;margin-top:14px}
h2{margin:0;font-size:20px}button{padding:6px 14px;border:1px solid #b1c3ce;border-radius:6px;background:white;
color:#112d43;cursor:pointer}canvas{display:block;width:100%;height:460px;touch-action:none;cursor:grab}
p{color:#4b6476;margin:.6em 0 0}ul{margin:0;padding-left:22px;color:#904324}ul:empty{display:none}
section{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:6px 10px;text-align:right;border-bottom:1px solid #dfe8ee}th{color:#4b6476}
tr.holdout{background:#eef4ff}
@media(max-width:640px){main{padding:6px}section{padding:12px}canvas{height:330px}}
</style><body><main>
<header><b>HoloSync · 单球验证</b><span>__STATUS__</span><a href="overview.png">查看原图</a></header>
<img src="overview.png" alt="单球三维轨迹、静止姿态空间分布和时序误差">
<section><h2>验证对象为反光球球心</h2>
<p>__SUMMARY__</p>
<p>原频率离散度衡量同一帧内球心相对末端刚体的位置变化。留出 RMS 使用未参加拟合的静止姿态。运动 RMS 保留原始配时，时延为正表示 OTS 轨迹在时间上滞后，未用于修正误差。</p></section>
<section><nav><h2>旋转查看 OTS 轨迹</h2>
<label style="color:#007c78"><input id="measured" type="checkbox" checked> 实测球心</label>
<label style="color:#c0501a"><input id="predicted" type="checkbox" checked> 机器人预测</label>
<button id="reset">重置视角</button></nav>
<p>拖动旋转，滚轮缩放。轨迹中断处不插值，坐标轴采用 OTS 方向。</p>
<canvas id="view" aria-label="三维轨迹交互图"></canvas></section>
<section><h2>独立静止姿态</h2>__HOLDS__</section>
<section><h2>解读限制</h2><ul>__WARNINGS__</ul>
<p>留出统计按独立静止姿态计算。时间曲线显示逐帧残差，灰色区间可能来自遮挡、关联不唯一或数据过期。</p>
<p>只测量反光球球心，无法单独区分方块滑移、转动、支架变形和配准误差。结果不得用于自动控制。</p></section>
</main><script>
const data=__DATA__, el=id=>document.getElementById(id), c=el("view"), ctx=c.getContext("2d");
const points=data.flat().filter(Boolean);
let yaw,pitch,zoom,last;
const center=[0,1,2].map(i=>points.length?(Math.min(...points.map(p=>p[i]))+Math.max(...points.map(p=>p[i])))/2:0);
const radius=points.reduce((r,p)=>Math.max(r,Math.hypot(...p.map((v,i)=>v-center[i]))),1);
function draw(){
 const w=c.clientWidth,h=c.clientHeight,dpr=window.devicePixelRatio||1;
 c.width=w*dpr; c.height=h*dpr; ctx.scale(dpr,dpr);ctx.font="14px sans-serif";
 if(!points.length){ctx.fillText("暂无有效轨迹",24,42);return}
 const scale=.42*Math.min(w,h)*zoom/radius;
 function project([x,y,z],s,u,v){
  let a=Math.cos(yaw)*x+Math.sin(yaw)*z,b=-Math.sin(yaw)*x+Math.cos(yaw)*z;
  return [u+s*a,v-s*(Math.cos(pitch)*y-Math.sin(pitch)*b)];
 }
 for(let j=0;j<2;j++){
  if(!el(["measured","predicted"][j]).checked) continue;
  ctx.strokeStyle=j?"#c0501a":"#007c78";ctx.lineWidth=2;ctx.setLineDash(j?[6,4]:[]);
  ctx.beginPath();let prev=null;
  for(const row of data){
   if(!row[j]){prev=null;continue}
   const xy=project(row[j].map((v,i)=>v-center[i]),scale,w/2,h/2);
   if(prev) ctx.lineTo(...xy);else{ctx.moveTo(...xy);ctx.lineTo(xy[0]+.6,xy[1]+.6)}
   prev=xy;
  }ctx.stroke();
 }
 ctx.setLineDash([]);ctx.lineWidth=1.5;
 ["X","Y","Z"].forEach((name,i)=>{
   ctx.fillStyle=ctx.strokeStyle=["#af4425","#007c78","#355ca8"][i];
   const p=project([0,1,2].map(k=>+(k===i)),32,54,h-53);
   ctx.beginPath();ctx.moveTo(54,h-53);ctx.lineTo(...p);ctx.stroke();ctx.fillText(name,p[0]+3,p[1]);
 });
}
function reset(){yaw=.65;pitch=.48;zoom=1;draw()}
c.onpointerdown=e=>{c.setPointerCapture(e.pointerId);last=[e.clientX,e.clientY]};
c.onpointermove=e=>{if(!last)return;yaw+=(e.clientX-last[0])*.01;pitch+=(e.clientY-last[1])*.01;
 last=[e.clientX,e.clientY];draw()};
c.onlostpointercapture=()=>last=null;
c.onwheel=e=>{e.preventDefault();zoom=Math.min(8,Math.max(.3,zoom*Math.exp(-e.deltaY*.001)));draw()};
el("reset").onclick=reset;el("measured").onchange=el("predicted").onchange=draw;
window.onresize=draw;reset();
</script></body></html>"""


def _hold_table(holds):
    if not holds:
        return "<p>尚未采到满足要求的独立静止姿态。</p>"
    table = ["<table><thead><tr><th>编号</th><th>分组</th><th>起止时间 (s)</th>"
             "<th>球在末端系内的偏差</th><th>机器人预测误差</th></tr></thead><tbody>"]
    for idx, hold in enumerate(holds, 1):
        start, end = (_number(hold.get(k)) for k in ("start_s", "end_s"))
        span = f"{start:.2f} – {end:.2f}" if None not in (start, end) else "—"
        val = hold.get("split") == "validation"
        label = {"fit": "拟合", "validation": "留出"}.get(hold.get("split"), "未分组")
        table.append(f"""<tr class="{'holdout' if val else 'other'}"><td>{idx}</td><td>{label}</td>
<td>{span}</td><td>{_value(hold.get('marker_error_mm'))}</td><td>{_value(hold.get('robot_error_mm'))}</td></tr>""")
    return "".join(table) + "</tbody></table>"


def render(folder, report, series):
    """Write a portable static overview and an offline interactive trajectory."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows = _rows(series, (report.get("protocol") or {}).get("max_gap_s", .18))
    _overview(folder/"overview.png", report, rows)
    data = json.dumps([[r[2], r[3]] for r in rows], separators=(",", ":"), allow_nan=False)
    warnings = "".join(f"<li>{escape(str(item))}</li>" for item in report.get("warnings") or [])
    source = {"simulation": "模拟数据", "live": "实机记录"}.get(report.get("source"), "数据来源未确认")
    status = f"{source} · 仅供诊断 · {escape(str(report.get('status') or '未验证'))}"
    page = _HTML.replace("__DATA__", data).replace("__HOLDS__", _hold_table(report.get("holds")))
    page = page.replace("__SUMMARY__", escape(_summary(report, lambda zh, en: zh)))
    page = page.replace("__WARNINGS__", warnings).replace("__STATUS__", status)
    (folder/"index.html").write_text(page, encoding="utf-8")
