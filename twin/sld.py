"""用 Plotly 画单线图，元件颜色随负载率 / 带电状态变化。"""
from __future__ import annotations

import plotly.graph_objects as go

from .electrical import CHILLER_BUS

GREEN, AMBER, RED, GREY, DARK = "#2a9d8f", "#e9a23b", "#d1495b", "#b8bec4", "#264653"
W = 20.0  # 画布宽度，B 侧 = 镜像


def load_color(loading: float, energized: bool = True) -> str:
    if not energized:
        return GREY
    return GREEN if loading < 60 else AMBER if loading < 85 else RED


def _mx(x: float, side: str) -> float:
    return x if side == "A" else W - x


def draw_sld(res: dict, height: int = 560, chiller_status: dict | None = None) -> go.Figure:
    fig = go.Figure()
    bus, br, sw, ld = res["bus"], res["branch"], res["switch"], res["load"]
    chiller_status = chiller_status or {}

    def seg(xs, ys, color, width=3, dash=None, hover=None):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=width, dash=dash),
                                 hoverinfo="text" if hover else "skip", text=hover, showlegend=False))

    def label(x, y, text, size=11, color="#222", anchor="middle center"):
        xa = {"left": "left", "right": "right"}.get(anchor.split()[-1], "center")
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, font=dict(size=size, color=color),
                           xanchor=xa, align="center")

    def marker(x, y, symbol, color, size=18, hover="", open_=False):
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", hoverinfo="text", text=[hover],
                                 marker=dict(symbol=symbol + ("-open" if open_ else ""), size=size,
                                             color=color, line=dict(color=color, width=2)),
                                 showlegend=False))

    def busbar(name, x0, x1, y, text=None, below=False):
        b = bus[name]
        c = DARK if b["energized"] else GREY
        vm = f"{b['vm_pu']:.3f} pu" if b["energized"] else "失电"
        seg([x0, x1], [y, y], c, width=7, hover=f"{name}: {vm}")
        if below:   # 标在母线下方靠外侧，避开上方的变压器
            label((x0 + x1) / 2 + (0.1 if x0 < W / 2 else -0.1), y - 0.55,
                  f"<b>{text or name}</b><br>{vm}", size=10, color=c)
        else:
            label((x0 + x1) / 2, y + 0.33, f"<b>{text or name}</b>  {vm}", size=10, color=c)

    def switch(name, x, y, title):
        closed = sw[name]
        marker(x, y, "square", DARK if closed else GREY, size=11, open_=not closed,
               hover=f"{title}: {'合闸' if closed else '分闸'}")

    for s in "AB":
        m = lambda x: _mx(x, s)  # noqa: E731
        util_en = bus[f"UTIL-{s}"]["energized"]
        # 市电
        busbar(f"UTIL-{s}", m(2.5), m(5.5), 11.3, f"市电 {s} 11kV")
        # 变压器 + 进线开关
        tx = br[f"TX-{s}"]
        c = load_color(tx["loading"], tx["energized"] and util_en)
        seg([m(4), m(4)], [11.3, 9.5], c, hover=f"TX-{s}: {tx['loading']:.0f}%")
        marker(m(4), 10.5, "circle", c, size=22, open_=True, hover=f"TX-{s} 2.5MVA 负载率 {tx['loading']:.0f}%")
        label(m(4) + (-0.25 if s == "A" else 0.25), 10.5, f"TX-{s}<br>{tx['loading']:.0f}%",
              anchor="middle right" if s == "A" else "middle left", size=10)
        switch(f"INC-{s}", m(4), 9.85, f"进线开关 INC-{s}")
        # 柴发
        gen_on = res["source"][f"Gen-{s}"] > 0
        cg = GREEN if gen_on else GREY
        seg([m(7.3), m(7.3)], [10.6, 9.5], cg)
        marker(m(7.3), 10.9, "circle", cg, size=24, open_=not gen_on,
               hover=f"柴发 {s}: {'带载 %.0f kW' % res['source'][f'Gen-{s}'] if gen_on else '备用'}")
        label(m(7.3), 10.9, "G", size=11, color="white" if gen_on else GREY)
        label(m(7.3) + (0.55 if s == "A" else -0.55), 10.9, f"柴发 {s}", size=9,
              anchor="middle left" if s == "A" else "middle right")
        switch(f"GCB-{s}", m(7.3), 10.1, f"柴发开关 GCB-{s}")
        # MSB
        busbar(f"MSB-{s}", m(1.0), m(8.3), 9.5, f"MSB-{s} 0.4kV", below=True)
        # 辅助负载
        seg([m(1.5), m(1.5)], [9.5, 8.6], DARK if bus[f"MSB-{s}"]["energized"] else GREY)
        marker(m(1.5), 8.5, "triangle-down", DARK if ld[f"AUX-{s}"] > 0 else GREY, size=11,
               hover=f"照明/辅助 {ld[f'AUX-{s}']:.0f} kW")
        # UPS
        ups = br[f"UPS-{s}"]
        cu = load_color(ups["loading"], ups["energized"])
        seg([m(3), m(3)], [9.5, 6.5], cu)
        marker(m(3), 7.9, "square", cu, size=26, open_=True,
               hover=f"UPS-{s} 1500kVA 负载率 {ups['loading']:.0f}%，损耗 {ups['loss_kw']:.0f} kW")
        batt = res["on_battery"][s]
        label(m(3) + (-0.45 if s == "A" else 0.45), 7.9,
              f"UPS-{s}<br>{ups['loading']:.0f}%" + ("<br><b>🔋电池</b>" if batt else ""),
              anchor="middle right" if s == "A" else "middle left", size=10, color=RED if batt else "#222")
        busbar(f"UPS-{s}-OUT", m(2.2), m(3.8), 6.5, f"UPS-{s} 输出")
        # 母线槽 + PDU
        bw = br[f"BW-{s}"]
        cb = load_color(bw["loading"], bw["energized"])
        seg([m(3), m(3)], [6.5, 4.6], cb, width=5, hover=f"母线槽 BW-{s}: {bw['loading']:.0f}%")
        label(m(3) + (-0.3 if s == "A" else 0.3), 5.55, f"BW-{s}<br>{bw['loading']:.0f}%",
              anchor="middle right" if s == "A" else "middle left", size=9)
        busbar(f"PDU-{s}", m(2.2), m(3.8), 4.6, f"PDU-{s}")
        it_kw = ld[f"IT-{s}"]
        ci = GREEN if it_kw > 0 else GREY
        seg([m(3), m(3), m(9.2)], [4.6, 2.2, 2.2], ci, width=3, hover=f"IT-{s} 供电 {it_kw:.0f} kW")
        label((m(3) + m(9.2)) / 2, 2.5, f"{s} 路供 {it_kw:.0f} kW", size=10, color=ci)
        # 机械盘 + ATS
        busbar(f"MECH-{s}", m(5.3), m(8.7), 6.2, f"MECH-{s}")
        own, cross = f"ATS-{s}{s}", f"ATS-{s}{'B' if s == 'A' else 'A'}"
        seg([m(6.0), m(6.0)], [9.5, 6.2], DARK if sw[own] else GREY, dash=None if sw[own] else "dot")
        switch(own, m(6.0), 7.85, f"ATS MECH-{s} ← 本路")
        x_other = W - 7.8 if s == "A" else 7.8   # 另一路 MSB 上的点
        seg([x_other, m(8.4)], [9.5, 6.2], DARK if sw[cross] else GREY, width=2,
            dash=None if sw[cross] else "dot")
        switch(cross, (x_other + m(8.4)) / 2, 7.85, f"ATS MECH-{s} ← 另一路")
        # 机械负载
        mech_loads = [c for c, b in CHILLER_BUS.items() if b == f"MECH-{s}"] + [f"CRAH-{s}", f"PUMP-{s}"]
        xs = [5.7 + i * (2.6 / max(1, len(mech_loads) - 1)) for i in range(len(mech_loads))]
        for name, x in zip(mech_loads, xs):
            p = ld[name]
            st = chiller_status.get(name)
            on = p > 0.5
            cl = GREEN if on else (RED if st in ("故障/检修", "失电", "重启中") else GREY)
            seg([m(x), m(x)], [6.2, 5.3], cl)
            marker(m(x), 5.15, "triangle-down", cl, size=12, hover=f"{name}: {p:.0f} kW {st or ''}")
            short = name.replace("CRAH-", "CRAH").replace("PUMP-", "泵")
            label(m(x), 4.6, f"{short}<br>{p:.0f}kW" + (f"<br>{st}" if st and st != "运行" else ""),
                  size=9, color=cl if cl != GREEN else "#222")

    # IT 机柜
    it = res["it_served_kw"]
    ok = it >= res["it_demand_kw"] - 1
    fig.add_shape(type="rect", x0=W / 2 - 0.8, x1=W / 2 + 0.8, y0=1.4, y1=3.0,
                  line=dict(color=GREEN if ok else RED, width=2), fillcolor="rgba(42,157,143,0.08)")
    label(W / 2, 2.2, f"<b>IT 机柜</b><br>双电源<br>{it:.0f} kW", size=10)

    pue = res["pue"]
    label(W / 2, 0.6, f"设施总功率 {res['facility_kw']:.0f} kW · 损耗 {res['loss_kw']:.0f} kW · "
                     f"PUE {pue:.2f}" if pue else f"设施总功率 {res['facility_kw']:.0f} kW · UPS 电池放电中",
          size=11, color=DARK)
    fig.update_layout(height=height, margin=dict(l=5, r=5, t=10, b=5), plot_bgcolor="white",
                      xaxis=dict(visible=False, range=[0, W]), yaxis=dict(visible=False, range=[0, 12]),
                      hoverlabel=dict(font_size=12))
    return fig
