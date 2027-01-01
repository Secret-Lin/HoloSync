"""Local, read-only intervention notice, written after refusal (never in a heartbeat)."""
from html import escape
from pathlib import Path


def write_notice(path, hold, *, archive=False):
    def mm(point):
        return " · ".join(f"{v*1000:.1f}" for v in point)
    label = {"red":"红","green":"绿","blue":"蓝"}
    colors = {"red":"#cb4945","green":"#17885d","blue":"#2863af"}
    result=hold["prediction"]
    hit=hold.get("obstacle")
    scene=result.get("scene",[])
    title="历史回放" if archive else "现场记录"
    site=escape(hold["site"])
    advice=hold.get("relocation")
    stage=None
    message=""
    if advice and advice.get("hypothetical") and advice.get("motion_authorized") is False:
        stage=[x/1000 for x in advice["center_mm"]]
        anchor=escape(advice["anchor"])
        dx,dz=advice["offset_xz_mm"]
        message=(f'<p><b>仅挪散放的{label[hold["color"]]}块，保留已堆层。</b><br>'
                 f'桌面暂放点相对 {anchor} 中心 X {dx:+} mm，Z {dz:+} mm。'
                 f'<br>暂放中心 · X / Y / Z<br>{mm(stage)}<br>'
                 f'这是几何预测，需复扫后再由机械臂放到 {site}。</p>')
    def marker(o):
        if result.get("status") == "unknown_ik":
            bound=result.get("arm",{}).get("reach_bound")
            if bound:
                return f'所需腕部距离超出标称模型上界 {bound["excess_mm"]:.2f} mm（已计入容差）。'
            return "无法验证机械臂路径。请核对本步的取放位置，尚未确认有方块阻挡。"
        if not o:
            return "详情见预测记录"
        loc=f'{escape(o["site"])} 第 {o["layer"]} 层' if o["site"] else "散放区"
        when="当前观测" if o["visible"] else "历史位置"
        return f'{loc} · {label[o["color"]]}块 · {when}'
    points=[x["center_ots_m"] for x in scene]+[hold["target_ots_m"],hold["source_ots_m"]]
    if stage:
        points.append(stage)
    xmin,xmax=min(p[0] for p in points),max(p[0] for p in points)
    zmin,zmax=min(p[2] for p in points),max(p[2] for p in points)
    scale=min(610/max(xmax-xmin,.25),400/max(zmax-zmin,.25))
    def xy(p):
        return 350+scale*(p[0]-(xmin+xmax)/2),250-scale*(p[2]-(zmin+zmax)/2)
    blocks=[]
    for obj in sorted(scene,key=lambda o:o["center_ots_m"][1]):
        x,y=xy(obj["center_ots_m"])
        size=.0295*scale
        fill=colors[obj["color"]]
        opacity=1 if obj["visible"] else .5
        blocks.append(f'<rect x="{x-size/2}" y="{y-size/2}" width="{size}" height="{size}" '
                      f'rx="3" fill="{fill}" opacity="{opacity}" stroke="white"><title>'
                      f'{label[obj["color"]]}块 · {mm(obj["center_ots_m"])}</title></rect>')
    def ring(p,tag,color):
        x,y=xy(p)
        blocks.append(f'<circle cx="{x}" cy="{y}" r="{scale*.024}" fill="none" stroke="{color}" stroke-width="3"/>'
                      f'<text x="{x}" y="{y-scale*.024-6}" fill="{color}" text-anchor="middle">{tag}</text>')
    ring(hold["source_ots_m"],"取","#134565")
    ring(hold["target_ots_m"],site+" 机放" if stage else "放","#007367")
    if stage:
        ring(stage,"暂放","#A35607")
    if hit:
        ring(hit["center_ots_m"],"干涉","#ad360c")
    text=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Stack9 · 暂停派工</title>
<style>body{{font:16px/1.6 system-ui,"Microsoft YaHei";background:#eef3f5;color:#143247;max-width:1080px;margin:4vh auto;padding:14px}}
main{{display:flex;flex-wrap:wrap;gap:16px}}aside,section{{background:white;border-radius:12px;padding:20px}}
aside{{flex:1 1 270px}}section{{flex:2 1 410px}}svg{{width:100%;background:#f3f7f9;font-weight:bold}}
p{{overflow-wrap:anywhere}}strong{{color:#a22e0b}}h1{{font-size:26px}}small{{color:#466176}}</style>
<small>HOLOSYNC　/　STACK9　·　{title}　/　{escape(hold["checkpoint"])}</small>
<h1>暂停派工　|　第 {hold["part"]} 步　{label[hold["color"]]}块 → {site} 第 {hold["layer"]} 层</h1>
<main><section><svg viewBox="0 0 700 500">{''.join(blocks)}</svg>
<small>OTS 俯视图　X 向右，Z 向上。堆叠时显示最上层。圈标指向相应位置。坐标单位为 mm。</small></section>
<aside><strong>{marker(hit)}</strong>{message}<p>{escape(hold["reason"])}</p>
<p>干涉物中心 · X / Y / Z<br>{mm(hit["center_ots_m"]) if hit else "未定位"}</p>
<p>待抓块中心 · X / Y / Z<br>{mm(hold["source_ots_m"])}</p>
<p>目标中心 · X / Y / Z<br>{mm(hold["target_ots_m"])}</p>
<small>记录状态　{escape(hold.get("controller_status","UNKNOWN"))}</small></aside></main>
<p><strong>此页不提供进入许可。未监测人体。</strong> 按现场规程确认停机并隔离后才可人工处理。调整后需撤离、重新预检和授权。此页不会随现场变化自动更新。</p>
</html>"""
    Path(path).write_text(text,encoding="utf8")
