"""用 Plotly 画单线图，元件颜色随负载率 / 带电状态变化。文字由 i18n.Translator 提供（中 / 英）。"""
from __future__ import annotations

import plotly.graph_objects as go

from .electrical import CHILLER_BUS
from .i18n import Translator

GREEN, AMBER, RED, GREY, DARK = "#2a9d8f", "#e9a23b", "#d1495b", "#b8bec4", "#264653"
W = 20.0  # 画布宽度，B 侧 = 镜像
DOWN_STATES = ("maint", "no_power", "restarting")   # 显示为红色的冷机状态


def load_color(loading: float, energized: bool = True) -> str:
    if not energized:
        return GREY
    return GREEN if loading < 60 else AMBER if loading < 85 else RED


def _mx(x: float, side: str) -> float:
    return x if side == "A" else W - x


def draw_sld(res: dict, tr: Translator | None = None, height: int = 560,
             chiller_status: dict | None = None) -> go.Figure:
    tr = tr or Translator("en")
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

    def busbar(name, x0, x1, y, text=None, below=False, outside=False):
        b = bus[name]
        c = DARK if b["energized"] else GREY
        vm = f"{b['vm_pu']:.3f} pu" if b["energized"] else tr("sld_dead")
        seg([x0, x1], [y, y], c, width=7, hover=f"{name}: {vm}")
        if outside:  # 标在母线外侧（A 侧在左、B 侧在右），避开中间的竖线
            left_side = (x0 + x1) / 2 < W / 2
            label(min(x0, x1) - 0.12 if left_side else max(x0, x1) + 0.12, y, f"<b>{text or name}</b>  {vm}",
                  size=10, color=c, anchor="middle right" if left_side else "middle left")
        elif below:   # 标在母线下方，避开上方的变压器
            label((x0 + x1) / 2 + (0.1 if x0 < W / 2 else -0.1), y - 0.55,
                  f"<b>{text or name}</b><br>{vm}", size=10, color=c)
        else:
            label((x0 + x1) / 2, y + 0.33, f"<b>{text or name}</b>  {vm}", size=10, color=c)

    def switch(name, x, y, title):
        closed = sw[name]
        marker(x, y, "square", DARK if closed else GREY, size=11, open_=not closed,
               hover=f"{title}: {tr('sld_closed') if closed else tr('sld_open')}")

    for s in "AB":
        m = lambda x: _mx(x, s)  # noqa: E731
        util_en = bus[f"UTIL-{s}"]["energized"]
        # 市电
        busbar(f"UTIL-{s}", m(2.5), m(5.5), 11.3, tr("sld_util", s=s))
        # 变压器 + 进线开关
        tx = br[f"TX-{s}"]
        c = load_color(tx["loading"], tx["energized"] and util_en)
        seg([m(4), m(4)], [11.3, 9.5], c, hover=f"TX-{s}: {tx['loading']:.0f}%")
        marker(m(4), 10.5, "circle", c, size=22, open_=True, hover=tr("sld_tx_hover", s=s, v=f"{tx['loading']:.0f}"))
        label(m(4) + (-0.25 if s == "A" else 0.25), 10.5, f"TX-{s}<br>{tx['loading']:.0f}%",
              anchor="middle right" if s == "A" else "middle left", size=10)
        switch(f"INC-{s}", m(4), 9.85, tr("sld_inc", s=s))
        # 柴发
        gen_kw = res["source"][f"Gen-{s}"]
        gen_on = gen_kw > 0
        cg = GREEN if gen_on else GREY
        seg([m(7.3), m(7.3)], [10.6, 9.5], cg)
        marker(m(7.3), 10.9, "circle", cg, size=24, open_=not gen_on,
               hover=tr("sld_gen_on", s=s, v=f"{gen_kw:.0f}") if gen_on else tr("sld_gen_off", s=s))
        label(m(7.3), 10.9, "G", size=11, color="white" if gen_on else GREY)
        label(m(7.3) + (0.55 if s == "A" else -0.55), 10.9, tr("sld_gen", s=s), size=9,
              anchor="middle left" if s == "A" else "middle right")
        switch(f"GCB-{s}", m(7.3), 10.1, tr("sld_gcb", s=s))
        # MSB
        busbar(f"MSB-{s}", m(1.0), m(8.3), 9.5, f"MSB-{s} 0.4kV", below=True)
        # 辅助负载
        seg([m(1.5), m(1.5)], [9.5, 8.6], DARK if bus[f"MSB-{s}"]["energized"] else GREY)
        marker(m(1.5), 8.5, "triangle-down", DARK if ld[f"AUX-{s}"] > 0 else GREY, size=11,
               hover=tr("sld_aux", v=f"{ld[f'AUX-{s}']:.0f}"))
        # UPS
        ups = br[f"UPS-{s}"]
        cu = load_color(ups["loading"], ups["energized"])
        seg([m(3), m(3)], [9.5, 6.5], cu)
        marker(m(3), 7.9, "square", cu, size=26, open_=True,
               hover=tr("sld_ups_hover", s=s, l=f"{ups['loading']:.0f}", v=f"{ups['loss_kw']:.0f}"))
        batt = res["on_battery"][s]
        label(m(3) + (-0.45 if s == "A" else 0.45), 7.9,
              f"UPS-{s}<br>{ups['loading']:.0f}%" + (f"<br><b>{tr('sld_battery')}</b>" if batt else ""),
              anchor="middle right" if s == "A" else "middle left", size=10, color=RED if batt else "#222")
        busbar(f"UPS-{s}-OUT", m(2.2), m(3.8), 6.5, tr("sld_ups_out", s=s), outside=True)
        # 母线槽 + PDU
        bw = br[f"BW-{s}"]
        cb = load_color(bw["loading"], bw["energized"])
        seg([m(3), m(3)], [6.5, 4.6], cb, width=5, hover=tr("sld_busway", s=s, v=f"{bw['loading']:.0f}"))
        label(m(3) + (-0.3 if s == "A" else 0.3), 5.55, f"BW-{s}<br>{bw['loading']:.0f}%",
              anchor="middle right" if s == "A" else "middle left", size=9)
        busbar(f"PDU-{s}", m(2.2), m(3.8), 4.6, f"PDU-{s}", outside=True)
        it_kw = ld[f"IT-{s}"]
        ci = GREEN if it_kw > 0 else GREY
        seg([m(3), m(3), m(9.2)], [4.6, 2.2, 2.2], ci, width=3, hover=tr("sld_it_hover", s=s, v=f"{it_kw:.0f}"))
        label((m(3) + m(9.2)) / 2, 2.5, tr("sld_it_feed", s=s, v=f"{it_kw:.0f}"), size=10, color=ci)
        # 机械盘 + ATS
        busbar(f"MECH-{s}", m(5.3), m(8.7), 6.2, f"MECH-{s}")
        own, cross = f"ATS-{s}{s}", f"ATS-{s}{'B' if s == 'A' else 'A'}"
        seg([m(6.0), m(6.0)], [9.5, 6.2], DARK if sw[own] else GREY, dash=None if sw[own] else "dot")
        switch(own, m(6.0), 7.85, tr("sld_ats_own", s=s))
        x_other = W - 7.8 if s == "A" else 7.8   # 另一路 MSB 上的点
        seg([x_other, m(8.4)], [9.5, 6.2], DARK if sw[cross] else GREY, width=2,
            dash=None if sw[cross] else "dot")
        switch(cross, (x_other + m(8.4)) / 2, 7.85, tr("sld_ats_cross", s=s))
        # 机械负载
        mech_loads = [c for c, b in CHILLER_BUS.items() if b == f"MECH-{s}"] + [f"CRAH-{s}", f"PUMP-{s}"]
        xs = [5.7 + i * (2.6 / max(1, len(mech_loads) - 1)) for i in range(len(mech_loads))]
        for name, x in zip(mech_loads, xs):
            p = ld[name]
            state = chiller_status.get(name)            # 状态代码，见 scenarios.chiller_state
            state_txt = tr(f"cs_{state}") if state else ""
            on = p > 0.5
            cl = GREEN if on else (RED if state in DOWN_STATES else GREY)
            seg([m(x), m(x)], [6.2, 5.3], cl)
            marker(m(x), 5.15, "triangle-down", cl, size=12, hover=f"{name}: {p:.0f} kW {state_txt}")
            if name.startswith("PUMP-"):
                short = tr("sld_pump", s=s)
            elif name.startswith("CRAH-"):
                short = tr("sld_crah", s=s)
            else:
                short = name
            label(m(x), 4.6, f"{short}<br>{p:.0f}kW" + (f"<br>{state_txt}" if state and state != "running" else ""),
                  size=9, color=cl if cl != GREEN else "#222")

    # IT 机柜
    it = res["it_served_kw"]
    ok = it >= res["it_demand_kw"] - 1
    fig.add_shape(type="rect", x0=W / 2 - 0.8, x1=W / 2 + 0.8, y0=1.4, y1=3.0,
                  line=dict(color=GREEN if ok else RED, width=2), fillcolor="rgba(42,157,143,0.08)")
    label(W / 2, 2.2, tr("sld_it_box", v=f"{it:.0f}"), size=10)

    pue = res["pue"]
    footer = (tr("sld_footer", f=f"{res['facility_kw']:.0f}", l=f"{res['loss_kw']:.0f}", p=f"{pue:.2f}") if pue
              else tr("sld_footer_batt", f=f"{res['facility_kw']:.0f}"))
    label(W / 2, 0.6, footer, size=11, color=DARK)
    fig.update_layout(height=height, margin=dict(l=5, r=5, t=10, b=5), plot_bgcolor="white",
                      xaxis=dict(visible=False, range=[0, W]), yaxis=dict(visible=False, range=[0, 12]),
                      hoverlabel=dict(font_size=12))
    return fig
