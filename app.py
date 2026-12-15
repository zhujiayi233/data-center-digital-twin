"""迷你数据中心数字孪生 —— Streamlit 看板。

    streamlit run app.py
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from twin.electrical import CHILLERS, DCElectricalModel, OperatingPoint
from twin.loads import ai_power_seconds, smooth_with_storage
from twin.scenarios import PRESETS, WhatIfParams, run_whatif
from twin.sld import AMBER, DARK, GREEN, RED, draw_sld
from twin.thermal import (ASHRAE_A1_ALLOWABLE_MAX, ASHRAE_RECOMMENDED_MAX, AUX_KW, PUMPS_KW)

DATA = Path(__file__).parent / "data"
BLUE, PURPLE, GREY = "#3a6ea5", "#7b5ea7", "#8a9199"

st.set_page_config(page_title="迷你数据中心数字孪生", page_icon="⚡", layout="wide")
st.markdown("""<style>
 div[data-testid="stMetricValue"] {font-size: 1.55rem;}
 .block-container {padding-top: 2.2rem;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- 数据与模型
@st.cache_resource
def get_model() -> DCElectricalModel:
    return DCElectricalModel()


@st.cache_data
def load_data():
    if not (DATA / "timeseries.csv").exists():
        return None
    ts = pd.read_csv(DATA / "timeseries.csv", index_col=0, parse_dates=True)
    fc = pd.read_csv(DATA / "forecast.csv", index_col=0, parse_dates=True)
    bt = pd.read_csv(DATA / "backtest.csv", index_col=0, parse_dates=True)
    imp = pd.read_csv(DATA / "importance.csv", index_col=0)["importance"]
    metrics = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    return ts, fc, bt, imp, metrics


@st.cache_data(show_spinner="正在联合仿真电气 + 热模型…")
def cached_whatif(params: dict) -> dict:
    r = run_whatif(WhatIfParams(**params), get_model())
    r["params"] = params
    return r


def snapshot(row: pd.Series) -> dict:
    op = OperatingPoint(it_kw=row.it_kw, chiller_kw={c: row.p_chillers_kw / len(CHILLERS) for c in CHILLERS},
                        fans_kw=row.fans_kw, pumps_kw=PUMPS_KW, aux_kw=AUX_KW)
    return get_model().run(op)


def style(fig: go.Figure, height=300, **kw) -> go.Figure:
    subplot_titles = bool(fig.layout.annotations)          # make_subplots 的子图标题
    top = 80 if ("title" in kw or subplot_titles) else 36
    legend_y = 1.06 if subplot_titles else 1.02
    layout = dict(height=height, margin=dict(l=10, r=10, t=top, b=10), plot_bgcolor="white",
                  legend=dict(orientation="h", yanchor="bottom", y=legend_y, x=0), hovermode="x unified")
    fig.update_layout(**{**layout, **kw})
    fig.update_xaxes(showgrid=True, gridcolor="#eee")
    fig.update_yaxes(showgrid=True, gridcolor="#eee")
    return fig


data = load_data()
st.title("⚡ 迷你数据中心数字孪生")
st.caption("2N 供电（pandapower 潮流） · 机房 RC 热模型 · AI 训练负载 · 日前预测（ML） · What-if 故障仿真 —— "
           "IT 设计负载 1.2 MW，UAE 夏季气候")
if data is None:
    st.error("还没有数据。请先在项目目录运行：`python build_data.py`")
    st.stop()
ts, fc, bt, imp, metrics = data
hist_end = fc.index[0]
hist = ts[ts.index < hist_end]

TAB_NAMES = ["① 实时状态", "② 负载与 AI 波动", "③ 24 小时预测", "④ What-if 故障仿真", "ℹ️ 模型说明"]
TAB_KEYS = ["live", "load", "forecast", "whatif", "about"]   # 网址参数 ?tab=whatif 可直接打开某一页
_q_tab = st.query_params.get("tab")
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    TAB_NAMES, default=TAB_NAMES[TAB_KEYS.index(_q_tab)] if _q_tab in TAB_KEYS else None)

# ================================================================ ① 实时状态
with tab1:
    recent = hist.iloc[-7 * 24:]
    sel = st.select_slider("回放时刻（最近 7 天，拖动查看任一小时的孪生体状态）", options=list(recent.index),
                           value=recent.index[-1], format_func=lambda t: t.strftime("%m-%d %H:00 (%a)"))
    row = hist.loc[sel]
    res = snapshot(row)
    prev = hist.loc[sel - pd.Timedelta(hours=1)] if sel - pd.Timedelta(hours=1) in hist.index else row
    c = st.columns(6)
    c[0].metric("IT 负载", f"{row.it_kw:,.0f} kW", f"{row.it_kw - prev.it_kw:+.0f} kW")
    c[1].metric("设施总功率", f"{res['facility_kw']:,.0f} kW")
    c[2].metric("PUE", f"{res['pue']:.3f}", f"{res['pue'] - prev.pue:+.3f}", delta_color="inverse")
    c[3].metric("机房温度", f"{row.t_air:.1f} °C", f"{row.t_air - prev.t_air:+.1f}", delta_color="inverse")
    c[4].metric("室外温度", f"{row.t_out:.1f} °C")
    c[5].metric("冷机负荷率", f"{row.q_cool_kw / row.cap_kw * 100:.0f} %",
                help="当前制冷量 / 3 台冷机可用冷量（高温降额后）")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**2N 单线图**（颜色 = 负载率：<span style='color:%s'>■</span> <60%%  "
                    "<span style='color:%s'>■</span> 60–85%%  <span style='color:%s'>■</span> >85%%；"
                    "鼠标悬停看详情）" % (GREEN, AMBER, RED), unsafe_allow_html=True)
        st.plotly_chart(draw_sld(res, height=540), width="stretch", config={"displayModeBar": False})
    with right:
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                            subplot_titles=("功率 (kW)", "温度 (°C)", "PUE"))
        fig.add_trace(go.Scatter(x=recent.index, y=recent.facility_kw, name="设施总功率", line=dict(color=DARK)), 1, 1)
        fig.add_trace(go.Scatter(x=recent.index, y=recent.it_kw, name="IT 负载", line=dict(color=BLUE)), 1, 1)
        fig.add_trace(go.Scatter(x=recent.index, y=recent.p_chillers_kw, name="冷机", line=dict(color=PURPLE)), 1, 1)
        fig.add_trace(go.Scatter(x=recent.index, y=recent.t_out, name="室外", line=dict(color=AMBER)), 2, 1)
        fig.add_trace(go.Scatter(x=recent.index, y=recent.t_air, name="机房", line=dict(color=RED)), 2, 1)
        fig.add_trace(go.Scatter(x=recent.index, y=recent.pue, name="PUE", line=dict(color=GREEN),
                                 showlegend=False), 3, 1)
        for r in (1, 2, 3):
            fig.add_vline(x=sel, line=dict(color="#555", dash="dot"), row=r, col=1)
        st.plotly_chart(style(fig, height=560), width="stretch")

    with st.expander("这一小时的潮流计算明细"):
        rows = [{"元件": k, "负载率 %": round(v["loading"], 1), "功率 kW": round(v["p_kw"], 1),
                 "损耗 kW": round(v["loss_kw"], 2)} for k, v in res["branch"].items()]
        a, b = st.columns(2)
        a.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        b.dataframe(pd.DataFrame([{"母线": k, "电压 pu": round(v["vm_pu"], 4) if v["vm_pu"] else None}
                                  for k, v in res["bus"].items()]), hide_index=True, width="stretch")

# ================================================================ ② 负载与 AI 波动
with tab2:
    st.subheader("60 天 IT 负载构成")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.base_kw, stackgroup="it", name="常规业务（云/企业）",
                             line=dict(width=0.5, color=BLUE)))
    fig.add_trace(go.Scatter(x=hist.index, y=hist.ai_kw, stackgroup="it", name="AI 训练集群",
                             line=dict(width=0.5, color=PURPLE)))
    fig.add_trace(go.Scatter(x=hist.index, y=hist.base_kw + hist.ai_sched_kw, name="调度器计划（常规+AI 计划）",
                             line=dict(color="#333", width=1, dash="dot")))
    fig.add_hline(y=1200, line=dict(color=RED, dash="dash"), annotation_text="IT 设计容量 1200 kW")
    st.plotly_chart(style(fig, 320, yaxis_title="kW"), width="stretch")
    st.caption("常规业务有明显的日周期和周末效应；AI 训练负载由作业排队决定：作业开始、结束时出现台阶式跳变，"
               "空闲时 GPU 也有约 15% 的功耗。虚线是作业调度器按“计划时长”估计的功率，会作为预测模型的一个特征。")

    st.subheader("秒级：同步训练造成的功率振荡")
    col1, col2 = st.columns([1, 3])
    with col1:
        period = st.slider("训练迭代周期 (s)", 1.0, 6.0, 2.4, 0.2)
        comm = st.slider("通信阶段功率（相对满载）", 0.3, 0.9, 0.55, 0.05)
        tau = st.slider("储能平滑时间常数 τ (s)", 0.0, 30.0, 5.0, 0.5,
                        help="UPS 电池 / 超级电容吸收快速波动，电网侧只看到低通后的功率")
    sec = ai_power_seconds(period_s=period, comm_level=comm)
    grid, bess = smooth_with_storage(sec.p_kw.values, 0.1, tau)
    dpdt = np.abs(np.diff(sec.p_kw.values)) / 0.1
    dgrid = np.abs(np.diff(grid)) / 0.1
    e_kwh = (np.cumsum(bess) * 0.1 / 3600)
    with col1:
        st.metric("负载峰峰值", f"{sec.p_kw.iloc[300:].max() - sec.p_kw.iloc[300:].min():.0f} kW")
        st.metric("最大功率变化率（负载 → 电网侧）", f"{dpdt.max():,.0f} → {dgrid.max():,.0f} kW/s")
        st.metric("储能所需功率 / 能量", f"±{np.abs(bess).max():.0f} kW / {np.ptp(e_kwh):.2f} kWh")
    with col2:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                            subplot_titles=("AI 集群功率 vs 电网侧功率 (kW)", "储能功率 (kW，正=放电)"))
        fig.add_trace(go.Scatter(x=sec.t_s, y=sec.p_kw, name="AI 集群功率", line=dict(color=PURPLE, width=1)), 1, 1)
        fig.add_trace(go.Scatter(x=sec.t_s, y=grid, name="电网侧（平滑后）", line=dict(color=DARK, width=2)), 1, 1)
        fig.add_trace(go.Scatter(x=sec.t_s, y=bess, name="储能", line=dict(color=AMBER, width=1),
                                 showlegend=False), 2, 1)
        fig.update_xaxes(title_text="时间 (s)", row=2, col=1)
        st.plotly_chart(style(fig, 430), width="stretch")
    st.caption("大规模同步训练时，成千上万张 GPU 同时“计算 → 通信 → 计算”，整个集群的功率以秒级周期大幅振荡；"
               "检查点保存时还会突然掉到约 30%。这类快速功率波动可能激发电网振荡，也会给 UPS 和柴发带来压力。"
               "常见对策是用储能做平滑，或者在 GPU 侧做功率平滑（power smoothing）。")

# ================================================================ ③ 预测
with tab3:
    st.subheader(f"日前预测：{hist_end:%Y-%m-%d} 全天（预测发布于前一天 24:00）")
    m = metrics
    c = st.columns(5)
    c[0].metric("IT 负载 MAPE（模型）", f"{m['IT 负载 · 模型']['MAPE_%']:.1f} %",
                f"{m['IT 负载 · 模型']['MAPE_%'] - m['IT 负载 · 朴素基准']['MAPE_%']:+.1f} pp vs 朴素", delta_color="inverse")
    c[1].metric("IT 负载 MAE", f"{m['IT 负载 · 模型']['MAE']:.0f} kW", f"朴素基准 {m['IT 负载 · 朴素基准']['MAE']:.0f} kW",
                delta_color="off")
    c[2].metric("PUE MAPE（模型）", f"{m['PUE · 模型']['MAPE_%']:.2f} %",
                f"{m['PUE · 模型']['MAPE_%'] - m['PUE · 朴素基准']['MAPE_%']:+.2f} pp vs 朴素", delta_color="inverse")
    c[3].metric("PUE MAE", f"{m['PUE · 模型']['MAE']:.4f}", f"朴素基准 {m['PUE · 朴素基准']['MAE']:.4f}", delta_color="off")
    c[4].metric("P10–P90 区间覆盖率", f"{m['P10–P90 覆盖率_%']:.0f} %", "理想值 80%", delta_color="off")
    st.caption("指标来自最后 7 天的滚动回测：每天只用当天之前的数据训练，再预测当天 24 小时。"
               "朴素基准 = 明天同一时刻等于今天同一时刻。")

    ctx = hist.iloc[-72:]
    for col, title, unit in (("it", "IT 负载", "kW"), ("pue", "PUE", "")):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ctx.index, y=ctx[f"{col}_kw" if col == "it" else "pue"], name="历史实际",
                                 line=dict(color=DARK)))
        if col == "it":
            fig.add_trace(go.Scatter(x=list(fc.index) + list(fc.index[::-1]),
                                     y=list(fc.it_p90) + list(fc.it_p10[::-1]), fill="toself",
                                     fillcolor="rgba(58,110,165,0.15)", line=dict(width=0),
                                     name="P10–P90 区间", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fc.index, y=fc[f"{col}_pred"], name="模型预测", line=dict(color=BLUE, width=3)))
        fig.add_trace(go.Scatter(x=fc.index, y=fc[f"{col}_naive"], name="朴素基准", line=dict(color=GREY, dash="dot")))
        fig.add_trace(go.Scatter(x=fc.index, y=fc[f"{col}_actual"], name="事后实际",
                                 line=dict(color=RED, dash="dash")))
        fig.add_vline(x=hist_end, line=dict(color="#555", dash="dot"))
        st.plotly_chart(style(fig, 300, title=f"{title}：过去 3 天 + 未来 24 小时", yaxis_title=unit),
                        width="stretch")

    a, b = st.columns([2, 1])
    with a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=bt.index, y=bt.it_actual, name="实际", line=dict(color=DARK)))
        fig.add_trace(go.Scatter(x=bt.index, y=bt.it_pred, name="模型", line=dict(color=BLUE)))
        fig.add_trace(go.Scatter(x=bt.index, y=bt.it_naive, name="朴素", line=dict(color=GREY, dash="dot")))
        st.plotly_chart(style(fig, 300, title="7 天滚动回测（IT 负载）", yaxis_title="kW"), width="stretch")
    with b:
        names = {"hour": "小时", "dow": "星期", "is_weekend": "周末", "lag24": "24h 前负载", "lag48": "48h 前负载",
                 "lag168": "一周前负载", "prev_day_mean": "前一天均值", "ai_sched_kw": "AI 调度计划",
                 "t_out_fcst": "天气预报"}
        fig = go.Figure(go.Bar(x=imp.values, y=[names.get(i, i) for i in imp.index], orientation="h",
                               marker_color=BLUE))
        st.plotly_chart(style(fig, 300, title="负载模型特征重要性", hovermode="closest"), width="stretch")
    st.info("要点：AI 训练负载靠时间规律很难预测，**AI 作业调度器的计划信息**是最重要的特征。"
            "这说明 IT 侧（作业调度）和设施侧（电力、冷却）的数据打通后，数字孪生的价值会更大。")

# ================================================================ ④ What-if
with tab4:
    st.subheader("What-if：故障时，电和热会怎样？")
    preset_names = list(PRESETS)
    if "wi_preset" not in st.session_state:
        st.session_state.wi_preset = preset_names[3]

    def apply_preset():
        d = {**asdict(WhatIfParams()), **PRESETS[st.session_state.wi_preset]}
        st.session_state.wi_path_a = d["path_a_fail"]
        st.session_state.wi_util_a = d["utility_a_outage"]
        st.session_state.wi_failed = d["failed_chiller"] or "无"
        st.session_state.wi_mode = "事件前已在检修" if d["chiller_fail_mode"] == "before" else "事件发生时跳闸"

    if "wi_path_a" not in st.session_state:
        apply_preset()

    ctl, out = st.columns([1, 3])
    with ctl:
        st.selectbox("预设场景", preset_names, key="wi_preset", on_change=apply_preset)
        with st.container(border=True):
            st.markdown("**事件**（t = 10 min 发生）")
            path_a = st.checkbox("A 路故障（MSB-A / UPS-A 失效）", key="wi_path_a")
            util_a = st.checkbox("市电 A 停电（柴发 A 启动）", key="wi_util_a", disabled=path_a)
            failed = st.selectbox("停机的冷机", ["无", *CHILLERS], key="wi_failed",
                                  help="CH-1、CH-3 接在 MECH-A，CH-2 接在 MECH-B")
            mode = st.radio("冷机停机方式", ["事件前已在检修", "事件发生时跳闸"], key="wi_mode",
                            disabled=failed == "无")
        with st.container(border=True):
            st.markdown("**工况与设计参数**")
            it_kw = st.slider("IT 负载 (kW)", 600, 1500, 1100, 50)
            t_out = st.slider("室外温度 (°C)", 28, 50, 44)
            restart = st.slider("冷机重启时间 (s)", 60, 900, 300, 30,
                                help="普通冷机断电后重启约 10–15 分钟；“快速重启”型冷机约 3–5 分钟")
            storage = st.slider("蓄冷罐容积 (m³)", 0, 100, 0, 5, help="冷冻水系统本身约 15 m³")
            ats = st.slider("ATS 切换时间 (s)", 1, 60, 10)
            dur = st.slider("仿真时长 (min)", 40, 240, 120, 10)
    params = dict(it_kw=float(it_kw), t_out=float(t_out), path_a_fail=path_a,
                  utility_a_outage=util_a and not path_a, failed_chiller=None if failed == "无" else failed,
                  chiller_fail_mode="before" if mode == "事件前已在检修" else "event",
                  ats_s=float(ats), restart_s=float(restart), storage_m3=float(storage),
                  duration_s=float(dur * 60))
    r = cached_whatif(params)
    s, th, el, snaps = r["summary"], r["thermal"], r["elec"], r["snapshots"]

    with out:
        color = {"安全": GREEN, "告警": AMBER, "危险": RED}[s["结论"]]
        reasons = []
        if s["最高机房温度"] >= ASHRAE_RECOMMENDED_MAX:
            reasons.append(f"机房温度超过 {ASHRAE_RECOMMENDED_MAX:.0f}°C 共 {s['超过 27°C 时长 (min)']:.0f} 分钟")
        worst = max(("TX-A", "TX-B", "UPS-A", "UPS-B"), key=lambda k: s[f"{k} 最大负载率 %"])
        if s[f"{worst} 最大负载率 %"] > 90:
            reasons.append(f"{worst} 负载率达到 {s[f'{worst} 最大负载率 %']:.0f}%")
        if s["IT 掉电 kW"] > 1:
            reasons.append(f"IT 掉电 {s['IT 掉电 kW']:.0f} kW")
        st.markdown(f"<div style='padding:10px 16px;border-radius:8px;background:{color}22;border-left:6px solid {color}'>"
                    f"<b style='color:{color};font-size:1.2rem'>结论：{s['结论']}</b>"
                    f"&nbsp;&nbsp;{'；'.join(reasons) or '电气和温度都在安全范围内'}</div>", unsafe_allow_html=True)
        c = st.columns(5)
        c[0].metric("最高机房温度", f"{s['最高机房温度']:.1f} °C", f"{s['最高机房温度'] - s['初始机房温度']:+.1f}",
                    delta_color="inverse")
        c[1].metric("超过 27°C", f"{s['超过 27°C 时长 (min)']:.0f} min")
        c[2].metric("事件后最少可用冷机", f"{s['事件后最少可用冷机']:.1f} 台")
        c[3].metric(f"{worst} 最大负载率", f"{s[f'{worst} 最大负载率 %']:.0f} %")
        c[4].metric("IT 掉电", f"{s['IT 掉电 kW']:.0f} kW")

        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                            subplot_titles=("温度 (°C)", "热负荷 vs 冷机可用冷量 / 实际制冷量 (kW)",
                                            "变压器 / UPS 负载率 (%)"))
        fig.add_trace(go.Scatter(x=th.t_min, y=th.t_air, name="机房空气", line=dict(color=RED, width=3)), 1, 1)
        fig.add_trace(go.Scatter(x=th.t_min, y=th.t_chw, name="冷冻水", line=dict(color=BLUE)), 1, 1)
        fig.add_trace(go.Scatter(x=th.t_min, y=th.t_mass, name="机柜/结构", line=dict(color=GREY, dash="dot")), 1, 1)
        for y, txt in ((ASHRAE_RECOMMENDED_MAX, "27°C 推荐上限"), (ASHRAE_A1_ALLOWABLE_MAX, "32°C 允许上限")):
            fig.add_hline(y=y, line=dict(color=AMBER if y < 30 else RED, dash="dash"), row=1, col=1,
                          annotation_text=txt, annotation_position="top left")
        fig.add_trace(go.Scatter(x=th.t_min, y=th.q_heat_kw, name="热负荷", line=dict(color=DARK)), 2, 1)
        fig.add_trace(go.Scatter(x=th.t_min, y=th.cap_kw, name="可用冷量", line=dict(color=PURPLE, shape="hv")), 2, 1)
        fig.add_trace(go.Scatter(x=th.t_min, y=th.q_cool_kw, name="实际制冷量", line=dict(color=GREEN)), 2, 1)
        for k, colr in (("TX-A", "#9ab"), ("TX-B", DARK), ("UPS-A", "#c9a"), ("UPS-B", RED)):
            fig.add_trace(go.Scatter(x=el.t_min, y=el[f"ld_{k}"], name=k, line=dict(color=colr, shape="hv")), 3, 1)
        fig.add_hline(y=100, line=dict(color=RED, dash="dash"), row=3, col=1)
        for rr in (1, 2, 3):
            fig.add_vline(x=10, line=dict(color="#555", dash="dot"), row=rr, col=1)
        fig.update_xaxes(title_text="时间 (min)，虚线 = 事件发生", row=3, col=1)
        st.plotly_chart(style(fig, 640), width="stretch")

    st.markdown("#### 关键时刻的单线图")
    _q_snap = st.query_params.get("snap")   # 网址参数 ?snap=1 选第 2 个时刻
    snap_idx = int(_q_snap) if _q_snap and _q_snap.isdigit() and int(_q_snap) < len(snaps) else 0
    snap_key = st.radio("选择时刻", list(snaps), horizontal=True, index=snap_idx,
                        format_func=lambda k: f"{k}（t = {snaps[k]['t_min']:.1f} min）")
    sn = snaps[snap_key]
    st.plotly_chart(draw_sld(sn, height=540, chiller_status=sn["chillers"]), width="stretch",
                    config={"displayModeBar": False})
    st.caption("冷机颜色：绿色 = 运行，红色 = 失电 / 重启中 / 检修。ATS 和开关：实心 = 合闸，空心 = 分闸。")

# ================================================================ ⑤ 说明
with tab5:
    st.markdown((Path(__file__).parent / "README.zh-CN.md").read_text(encoding="utf-8").split("<!-- app -->")[-1])
