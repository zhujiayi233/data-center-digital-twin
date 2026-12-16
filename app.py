"""Data Center Digital Twin — Streamlit dashboard (English / 中文).

    streamlit run app.py

URL parameters: ?lang=en|zh  ?tab=live|load|forecast|whatif|about  ?snap=N (what-if snapshot index)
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
from twin.i18n import LANGS, Translator
from twin.loads import ai_power_seconds, smooth_with_storage
from twin.scenarios import PRESETS, WhatIfParams, run_whatif
from twin.sld import AMBER, DARK, GREEN, RED, draw_sld
from twin.thermal import (ASHRAE_A1_ALLOWABLE_MAX, ASHRAE_RECOMMENDED_MAX, AUX_KW, PUMPS_KW)

ROOT = Path(__file__).parent
DATA = ROOT / "data"
BLUE, PURPLE, GREY = "#3a6ea5", "#7b5ea7", "#8a9199"

st.set_page_config(page_title="Data Center Digital Twin", page_icon="⚡", layout="wide")
st.markdown("""<style>
 div[data-testid="stMetricValue"] {font-size: 1.55rem;}
 .block-container {padding-top: 2.2rem;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data & models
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


@st.cache_data(show_spinner=False)
def cached_whatif(params: dict) -> dict:
    r = run_whatif(WhatIfParams(**params), get_model())
    r["params"] = params
    return r


def snapshot(row: pd.Series) -> dict:
    op = OperatingPoint(it_kw=row.it_kw, chiller_kw={c: row.p_chillers_kw / len(CHILLERS) for c in CHILLERS},
                        fans_kw=row.fans_kw, pumps_kw=PUMPS_KW, aux_kw=AUX_KW)
    return get_model().run(op)


def style(fig: go.Figure, height=300, **kw) -> go.Figure:
    subplot_titles = bool(fig.layout.annotations)          # make_subplots titles
    top = 80 if ("title" in kw or subplot_titles) else 36
    legend_y = 1.06 if subplot_titles else 1.02
    layout = dict(height=height, margin=dict(l=10, r=10, t=top, b=10), plot_bgcolor="white",
                  legend=dict(orientation="h", yanchor="bottom", y=legend_y, x=0), hovermode="x unified")
    fig.update_layout(**{**layout, **kw})
    fig.update_xaxes(showgrid=True, gridcolor="#eee")
    fig.update_yaxes(showgrid=True, gridcolor="#eee")
    return fig


# ---------------------------------------------------------------- language
if "lang" not in st.session_state:
    q = st.query_params.get("lang")
    st.session_state.lang = q if q in LANGS else "en"
head, lang_col = st.columns([6, 1])
with lang_col:
    st.radio("Language / 语言", list(LANGS), key="lang", format_func=LANGS.get, horizontal=True,
             label_visibility="collapsed")
tr = Translator(st.session_state.lang)
with head:
    st.title(tr("title"))
st.caption(tr("caption"))

data = load_data()
if data is None:
    st.error(tr("no_data"))
    st.stop()
ts, fc, bt, imp, metrics = data
hist_end = fc.index[0]
hist = ts[ts.index < hist_end]

TAB_KEYS = ["live", "load", "forecast", "whatif", "about"]
TAB_NAMES = [tr(f"tab_{k}") for k in TAB_KEYS]
_q_tab = st.query_params.get("tab")
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    TAB_NAMES, default=TAB_NAMES[TAB_KEYS.index(_q_tab)] if _q_tab in TAB_KEYS else None)

# ================================================================ ① live state
with tab1:
    recent = hist.iloc[-7 * 24:]
    sel = st.select_slider(tr("replay"), options=list(recent.index),
                           value=recent.index[-1], format_func=lambda t: t.strftime("%m-%d %H:00 (%a)"))
    row = hist.loc[sel]
    res = snapshot(row)
    prev = hist.loc[sel - pd.Timedelta(hours=1)] if sel - pd.Timedelta(hours=1) in hist.index else row
    c = st.columns(6)
    c[0].metric(tr("m_it"), f"{row.it_kw:,.0f} kW", f"{row.it_kw - prev.it_kw:+.0f} kW")
    c[1].metric(tr("m_facility"), f"{res['facility_kw']:,.0f} kW")
    c[2].metric("PUE", f"{res['pue']:.3f}", f"{res['pue'] - prev.pue:+.3f}", delta_color="inverse")
    c[3].metric(tr("m_room"), f"{row.t_air:.1f} °C", f"{row.t_air - prev.t_air:+.1f}", delta_color="inverse")
    c[4].metric(tr("m_out"), f"{row.t_out:.1f} °C")
    c[5].metric(tr("m_chiller_load"), f"{row.q_cool_kw / row.cap_kw * 100:.0f} %", help=tr("m_chiller_help"))

    sq = "<span style='color:{}'>■</span>"
    left, right = st.columns([3, 2])
    with left:
        st.markdown(tr("sld_legend", g=sq.format(GREEN), a=sq.format(AMBER), r=sq.format(RED)),
                    unsafe_allow_html=True)
        st.plotly_chart(draw_sld(res, tr, height=540), width="stretch", config={"displayModeBar": False})
    with right:
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                            subplot_titles=(tr("sub_power"), tr("sub_temp"), "PUE"))
        fig.add_trace(go.Scatter(x=recent.index, y=recent.facility_kw, name=tr("tr_facility"),
                                 line=dict(color=DARK)), 1, 1)
        fig.add_trace(go.Scatter(x=recent.index, y=recent.it_kw, name=tr("m_it"), line=dict(color=BLUE)), 1, 1)
        fig.add_trace(go.Scatter(x=recent.index, y=recent.p_chillers_kw, name=tr("tr_chillers"),
                                 line=dict(color=PURPLE)), 1, 1)
        fig.add_trace(go.Scatter(x=recent.index, y=recent.t_out, name=tr("tr_outdoor"), line=dict(color=AMBER)), 2, 1)
        fig.add_trace(go.Scatter(x=recent.index, y=recent.t_air, name=tr("tr_room"), line=dict(color=RED)), 2, 1)
        fig.add_trace(go.Scatter(x=recent.index, y=recent.pue, name="PUE", line=dict(color=GREEN),
                                 showlegend=False), 3, 1)
        for r in (1, 2, 3):
            fig.add_vline(x=sel, line=dict(color="#555", dash="dot"), row=r, col=1)
        st.plotly_chart(style(fig, height=560), width="stretch")

    with st.expander(tr("lf_details")):
        rows = [{tr("col_element"): k, tr("col_loading"): round(v["loading"], 1), tr("col_power"): round(v["p_kw"], 1),
                 tr("col_loss"): round(v["loss_kw"], 2)} for k, v in res["branch"].items()]
        a, b = st.columns(2)
        a.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        b.dataframe(pd.DataFrame([{tr("col_bus"): k, tr("col_vm"): round(v["vm_pu"], 4) if v["vm_pu"] else None}
                                  for k, v in res["bus"].items()]), hide_index=True, width="stretch")

# ================================================================ ② load & AI swings
with tab2:
    st.subheader(tr("load_mix_title"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.base_kw, stackgroup="it", name=tr("tr_base"),
                             line=dict(width=0.5, color=BLUE)))
    fig.add_trace(go.Scatter(x=hist.index, y=hist.ai_kw, stackgroup="it", name=tr("tr_ai"),
                             line=dict(width=0.5, color=PURPLE)))
    fig.add_trace(go.Scatter(x=hist.index, y=hist.base_kw + hist.ai_sched_kw, name=tr("tr_sched"),
                             line=dict(color="#333", width=1, dash="dot")))
    fig.add_hline(y=1200, line=dict(color=RED, dash="dash"), annotation_text=tr("it_design"))
    st.plotly_chart(style(fig, 320, yaxis_title="kW"), width="stretch")
    st.caption(tr("load_caption"))

    st.subheader(tr("sec_title"))
    col1, col2 = st.columns([1, 3])
    with col1:
        period = st.slider(tr("sl_period"), 1.0, 6.0, 2.4, 0.2)
        comm = st.slider(tr("sl_comm"), 0.3, 0.9, 0.55, 0.05)
        tau = st.slider(tr("sl_tau"), 0.0, 30.0, 5.0, 0.5, help=tr("sl_tau_help"))
    sec = ai_power_seconds(period_s=period, comm_level=comm)
    grid, bess = smooth_with_storage(sec.p_kw.values, 0.1, tau)
    dpdt = np.abs(np.diff(sec.p_kw.values)) / 0.1
    dgrid = np.abs(np.diff(grid)) / 0.1
    e_kwh = (np.cumsum(bess) * 0.1 / 3600)
    with col1:
        st.metric(tr("m_p2p"), f"{sec.p_kw.iloc[300:].max() - sec.p_kw.iloc[300:].min():.0f} kW")
        st.metric(tr("m_ramp"), f"{dpdt.max():,.0f} → {dgrid.max():,.0f} kW/s")
        st.metric(tr("m_bess"), f"±{np.abs(bess).max():.0f} kW / {np.ptp(e_kwh):.2f} kWh")
    with col2:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                            subplot_titles=(tr("sub_ai_grid"), tr("sub_bess")))
        fig.add_trace(go.Scatter(x=sec.t_s, y=sec.p_kw, name=tr("tr_ai_power"), line=dict(color=PURPLE, width=1)), 1, 1)
        fig.add_trace(go.Scatter(x=sec.t_s, y=grid, name=tr("tr_grid"), line=dict(color=DARK, width=2)), 1, 1)
        fig.add_trace(go.Scatter(x=sec.t_s, y=bess, name=tr("tr_bess"), line=dict(color=AMBER, width=1),
                                 showlegend=False), 2, 1)
        fig.update_xaxes(title_text=tr("x_time_s"), row=2, col=1)
        st.plotly_chart(style(fig, 430), width="stretch")
    st.caption(tr("sec_caption"))

# ================================================================ ③ forecast
with tab3:
    st.subheader(tr("fc_title", d=f"{hist_end:%Y-%m-%d}"))
    m = metrics
    lm, ln, pm, pn = m["load_model"], m["load_naive"], m["pue_model"], m["pue_naive"]
    c = st.columns(5)
    c[0].metric(tr("m_load_mape"), f"{lm['MAPE_%']:.1f} %",
                tr("vs_naive", v=f"{lm['MAPE_%'] - ln['MAPE_%']:+.1f}"), delta_color="inverse")
    c[1].metric(tr("m_load_mae"), f"{lm['MAE']:.0f} kW", tr("naive_val", v=f"{ln['MAE']:.0f} kW"), delta_color="off")
    c[2].metric(tr("m_pue_mape"), f"{pm['MAPE_%']:.2f} %",
                tr("vs_naive", v=f"{pm['MAPE_%'] - pn['MAPE_%']:+.2f}"), delta_color="inverse")
    c[3].metric(tr("m_pue_mae"), f"{pm['MAE']:.4f}", tr("naive_val", v=f"{pn['MAE']:.4f}"), delta_color="off")
    c[4].metric(tr("m_cov"), f"{m['p10_p90_coverage_pct']:.0f} %", tr("ideal80"), delta_color="off")
    st.caption(tr("fc_caption"))

    ctx = hist.iloc[-72:]
    for col, title, unit in (("it", tr("m_it"), "kW"), ("pue", "PUE", "")):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ctx.index, y=ctx[f"{col}_kw" if col == "it" else "pue"], name=tr("tr_hist"),
                                 line=dict(color=DARK)))
        if col == "it":
            fig.add_trace(go.Scatter(x=list(fc.index) + list(fc.index[::-1]),
                                     y=list(fc.it_p90) + list(fc.it_p10[::-1]), fill="toself",
                                     fillcolor="rgba(58,110,165,0.15)", line=dict(width=0),
                                     name=tr("tr_band"), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fc.index, y=fc[f"{col}_pred"], name=tr("tr_pred"), line=dict(color=BLUE, width=3)))
        fig.add_trace(go.Scatter(x=fc.index, y=fc[f"{col}_naive"], name=tr("tr_naive"),
                                 line=dict(color=GREY, dash="dot")))
        fig.add_trace(go.Scatter(x=fc.index, y=fc[f"{col}_actual"], name=tr("tr_after"),
                                 line=dict(color=RED, dash="dash")))
        fig.add_vline(x=hist_end, line=dict(color="#555", dash="dot"))
        st.plotly_chart(style(fig, 300, title=tr("fc_chart_title", x=title), yaxis_title=unit), width="stretch")

    a, b = st.columns([2, 1])
    with a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=bt.index, y=bt.it_actual, name=tr("tr_actual"), line=dict(color=DARK)))
        fig.add_trace(go.Scatter(x=bt.index, y=bt.it_pred, name=tr("tr_model"), line=dict(color=BLUE)))
        fig.add_trace(go.Scatter(x=bt.index, y=bt.it_naive, name=tr("tr_naive_short"), line=dict(color=GREY, dash="dot")))
        st.plotly_chart(style(fig, 300, title=tr("bt_title"), yaxis_title="kW"), width="stretch")
    with b:
        fig = go.Figure(go.Bar(x=imp.values, y=[tr(f"f_{i}") for i in imp.index], orientation="h",
                               marker_color=BLUE))
        st.plotly_chart(style(fig, 300, title=tr("imp_title"), hovermode="closest"), width="stretch")
    st.info(tr("fc_info"))

# ================================================================ ④ what-if
with tab4:
    st.subheader(tr("wi_title"))
    preset_keys = list(PRESETS)
    if "wi_preset" not in st.session_state:
        st.session_state.wi_preset = "a_fail_maint"

    def apply_preset():
        d = {**asdict(WhatIfParams()), **PRESETS[st.session_state.wi_preset]}
        st.session_state.wi_path_a = d["path_a_fail"]
        st.session_state.wi_util_a = d["utility_a_outage"]
        st.session_state.wi_failed = d["failed_chiller"] or "none"
        st.session_state.wi_mode = d["chiller_fail_mode"]

    if "wi_path_a" not in st.session_state:
        apply_preset()

    ctl, out = st.columns([1, 3])
    with ctl:
        st.selectbox(tr("sel_preset"), preset_keys, key="wi_preset", on_change=apply_preset,
                     format_func=lambda k: tr(f"preset_{k}"))
        with st.container(border=True):
            st.markdown(tr("ev_header"))
            path_a = st.checkbox(tr("cb_path_a"), key="wi_path_a")
            util_a = st.checkbox(tr("cb_util_a"), key="wi_util_a", disabled=path_a)
            failed = st.selectbox(tr("sel_failed"), ["none", *CHILLERS], key="wi_failed", help=tr("failed_help"),
                                  format_func=lambda k: tr("none") if k == "none" else k)
            mode = st.radio(tr("rd_mode"), ["before", "event"], key="wi_mode", disabled=failed == "none",
                            format_func=lambda k: tr(f"mode_{k}"))
        with st.container(border=True):
            st.markdown(tr("params_header"))
            it_kw = st.slider(tr("sl_it"), 600, 1500, 1100, 50)
            t_out = st.slider(tr("sl_tout"), 28, 50, 44)
            restart = st.slider(tr("sl_restart"), 60, 900, 300, 30, help=tr("restart_help"))
            storage = st.slider(tr("sl_storage"), 0, 100, 0, 5, help=tr("storage_help"))
            ats = st.slider(tr("sl_ats"), 1, 60, 10)
            dur = st.slider(tr("sl_dur"), 40, 240, 120, 10)
    params = dict(it_kw=float(it_kw), t_out=float(t_out), path_a_fail=path_a,
                  utility_a_outage=util_a and not path_a, failed_chiller=None if failed == "none" else failed,
                  chiller_fail_mode=mode, ats_s=float(ats), restart_s=float(restart),
                  storage_m3=float(storage), duration_s=float(dur * 60))
    with st.spinner(tr("spinner")):
        r = cached_whatif(params)
    s, th, el, snaps = r["summary"], r["thermal"], r["elec"], r["snapshots"]
    ld_max = s["max_loading"]

    with out:
        color = {"safe": GREEN, "warning": AMBER, "danger": RED}[s["verdict"]]
        reasons = []
        if s["t_air_max"] >= ASHRAE_RECOMMENDED_MAX:
            reasons.append(tr("reason_temp", t=f"{ASHRAE_RECOMMENDED_MAX:.0f}", m=f"{s['min_above_27']:.0f}"))
        worst = max(ld_max, key=ld_max.get)
        if ld_max[worst] > 90:
            reasons.append(tr("reason_load", k=worst, v=f"{ld_max[worst]:.0f}"))
        if s["it_lost_kw"] > 1:
            reasons.append(tr("reason_it", v=f"{s['it_lost_kw']:.0f}"))
        st.markdown(f"<div style='padding:10px 16px;border-radius:8px;background:{color}22;border-left:6px solid {color}'>"
                    f"<b style='color:{color};font-size:1.2rem'>{tr('verdict', v=tr('verdict_' + s['verdict']))}</b>"
                    f"&nbsp;&nbsp;{tr('reason_sep').join(reasons) or tr('reason_none')}</div>",
                    unsafe_allow_html=True)
        c = st.columns(5)
        c[0].metric(tr("m_tmax"), f"{s['t_air_max']:.1f} °C", f"{s['t_air_max'] - s['t_air_initial']:+.1f}",
                    delta_color="inverse")
        c[1].metric(tr("m_over27"), f"{s['min_above_27']:.0f} min")
        c[2].metric(tr("m_minch"), tr("unit_chillers", v=f"{s['min_chillers_after_event']:.1f}"))
        c[3].metric(tr("m_worst", k=worst), f"{ld_max[worst]:.0f} %")
        c[4].metric(tr("m_itlost"), f"{s['it_lost_kw']:.0f} kW")

        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                            subplot_titles=(tr("sub_temp"), tr("sub_wi_cool"), tr("sub_wi_load")))
        fig.add_trace(go.Scatter(x=th.t_min, y=th.t_air, name=tr("tr_room_air"), line=dict(color=RED, width=3)), 1, 1)
        fig.add_trace(go.Scatter(x=th.t_min, y=th.t_chw, name=tr("tr_chw"), line=dict(color=BLUE)), 1, 1)
        fig.add_trace(go.Scatter(x=th.t_min, y=th.t_mass, name=tr("tr_mass"), line=dict(color=GREY, dash="dot")), 1, 1)
        for y, key in ((ASHRAE_RECOMMENDED_MAX, "th_27"), (ASHRAE_A1_ALLOWABLE_MAX, "th_32")):
            fig.add_hline(y=y, line=dict(color=AMBER if y < 30 else RED, dash="dash"), row=1, col=1,
                          annotation_text=tr(key), annotation_position="top left")
        fig.add_trace(go.Scatter(x=th.t_min, y=th.q_heat_kw, name=tr("tr_heat"), line=dict(color=DARK)), 2, 1)
        fig.add_trace(go.Scatter(x=th.t_min, y=th.cap_kw, name=tr("tr_cap"), line=dict(color=PURPLE, shape="hv")), 2, 1)
        fig.add_trace(go.Scatter(x=th.t_min, y=th.q_cool_kw, name=tr("tr_cool"), line=dict(color=GREEN)), 2, 1)
        for k, colr in (("TX-A", "#9ab"), ("TX-B", DARK), ("UPS-A", "#c9a"), ("UPS-B", RED)):
            fig.add_trace(go.Scatter(x=el.t_min, y=el[f"ld_{k}"], name=k, line=dict(color=colr, shape="hv")), 3, 1)
        fig.add_hline(y=100, line=dict(color=RED, dash="dash"), row=3, col=1)
        for rr in (1, 2, 3):
            fig.add_vline(x=10, line=dict(color="#555", dash="dot"), row=rr, col=1)
        fig.update_xaxes(title_text=tr("x_time_min"), row=3, col=1)
        st.plotly_chart(style(fig, 640), width="stretch")

    st.markdown(tr("sld_key_title"))
    _q_snap = st.query_params.get("snap")   # ?snap=1 selects the 2nd moment
    snap_idx = int(_q_snap) if _q_snap and _q_snap.isdigit() and int(_q_snap) < len(snaps) else 0
    snap_key = st.radio(tr("rd_snap"), list(snaps), horizontal=True, index=snap_idx,
                        format_func=lambda k: tr("snap_fmt", k=tr(f"snap_{k}"), t=f"{snaps[k]['t_min']:.1f}"))
    sn = snaps[snap_key]
    st.plotly_chart(draw_sld(sn, tr, height=540, chiller_status=sn["chillers"]), width="stretch",
                    config={"displayModeBar": False})
    st.caption(tr("sld_caption"))

# ================================================================ ⑤ about
with tab5:
    readme = ROOT / ("README.md" if tr.lang == "en" else "README.zh-CN.md")
    st.markdown(readme.read_text(encoding="utf-8").split("<!-- app -->")[-1])
