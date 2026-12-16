"""What-if 仿真：故障事件下，电（pandapower）和热（RC 模型）如何联动变化。

时间线（默认）：
  t = 0 ~ 10 min  正常运行
  t = 10 min      事件发生（A 路故障 / 市电 A 停电 / 冷机跳闸）
  之后            ATS 切换或柴发启动 → 失电冷机重启（默认 5 min）→ 逐步加载 → 温度恢复（或继续上升）
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .electrical import CHILLER_BUS, CHILLERS, DCElectricalModel, OperatingPoint
from .thermal import (AUX_KW, ASHRAE_A1_ALLOWABLE_MAX, ASHRAE_RECOMMENDED_MAX, PUMPS_KW,
                      ThermalParams, ThermalState, chiller_capacity, chiller_cop, fans_kw,
                      steady_state, step)

# 预设场景（键是与语言无关的代码，显示名称见 i18n.py 的 preset_<键>）
PRESETS = {
    "normal": dict(path_a_fail=False, utility_a_outage=False, failed_chiller=None),
    "a_fail": dict(path_a_fail=True, utility_a_outage=False, failed_chiller=None),
    "chiller_trip": dict(path_a_fail=False, utility_a_outage=False, failed_chiller="CH-1",
                         chiller_fail_mode="event"),
    "a_fail_maint": dict(path_a_fail=True, utility_a_outage=False,
                         failed_chiller="CH-2", chiller_fail_mode="before"),
    "utility_a": dict(path_a_fail=False, utility_a_outage=True, failed_chiller=None),
}
# 冷机状态代码：maint 故障/检修，no_power 失电，restarting 重启中，loading 加载中，running 运行
CHILLER_DOWN_STATES = ("maint", "no_power", "restarting")


@dataclass(frozen=True)
class WhatIfParams:
    it_kw: float = 1100.0
    t_out: float = 44.0
    path_a_fail: bool = False
    utility_a_outage: bool = False
    failed_chiller: str | None = None
    chiller_fail_mode: str = "before"   # "before"：事件前已在检修；"event"：事件时跳闸
    ats_s: float = 10.0                 # 机械盘 ATS 切换时间
    genset_start_s: float = 15.0        # 柴发启动到合闸
    restart_s: float = 300.0            # 冷机失电后重启时间
    storage_m3: float = 0.0             # 额外蓄冷罐
    t_event_s: float = 600.0
    duration_s: float = 7200.0
    dt: float = 5.0
    elec_every_s: float = 60.0


def _power_back_time(p: WhatIfParams) -> float | None:
    """MECH-A 恢复供电的时刻（只有 A 侧冷机受影响）。"""
    if p.path_a_fail:
        return p.t_event_s + p.ats_s
    if p.utility_a_outage:
        return p.t_event_s + p.genset_start_s
    return None


def chiller_state(p: WhatIfParams, th: ThermalParams, ch: str, t: float) -> tuple[float, str]:
    """返回 (可用冷量比例 0..1, 状态代码)。"""
    if ch == p.failed_chiller and (p.chiller_fail_mode == "before" or t >= p.t_event_s):
        return 0.0, "maint"
    back = _power_back_time(p)
    if back is not None and CHILLER_BUS[ch] == "MECH-A" and t >= p.t_event_s:
        if t < back:
            return 0.0, "no_power"
        done = back + p.restart_s
        if t < done:
            return 0.0, "restarting"
        frac = min(1.0, (t - done) / th.restart_ramp_s)
        return frac, ("loading" if frac < 1 else "running")
    return 1.0, "running"


def operating_point(p: WhatIfParams, t: float, chiller_kw: dict) -> OperatingPoint:
    ev = t >= p.t_event_s
    path_a = not (p.path_a_fail and ev)
    utility_a = not (p.utility_a_outage and ev)
    genset_a = p.utility_a_outage and ev and t >= p.t_event_s + p.genset_start_s
    mech_a = "A"
    if p.path_a_fail and ev:
        mech_a = "B" if t >= p.t_event_s + p.ats_s else None
    return OperatingPoint(it_kw=p.it_kw, chiller_kw=chiller_kw, fans_kw=fans_kw(p.it_kw),
                          pumps_kw=PUMPS_KW, aux_kw=AUX_KW, utility_a=utility_a, path_a=path_a,
                          genset_a=genset_a, mech_a_src=mech_a)


def run_whatif(p: WhatIfParams, model: DCElectricalModel | None = None,
               th: ThermalParams | None = None) -> dict:
    th = replace(th or ThermalParams(), storage_m3=p.storage_m3)
    model = model or DCElectricalModel()
    q_f = fans_kw(p.it_kw)
    cap1 = chiller_capacity(th, p.t_out)
    cop = chiller_cop(th, p.t_out)
    s: ThermalState = steady_state(th, p.it_kw, q_f, p.t_out)

    rows, elec_rows, snaps = [], [], {}
    snap_times = {"before": p.t_event_s - 60}       # 关键时刻：事件前 / 冷机重启中 / 结束时
    back = _power_back_time(p)
    if back is not None:
        snap_times["restart"] = back + p.restart_s / 2
    snap_times["end"] = p.duration_s
    next_elec = 0.0

    for t in np.arange(0.0, p.duration_s + p.dt / 2, p.dt):
        states = {ch: chiller_state(p, th, ch, t) for ch in CHILLERS}
        frac_sum = sum(f for f, _ in states.values())
        cap = frac_sum * cap1
        s, q_coil, q_ch = step(th, s, p.dt, p.it_kw, q_f, PUMPS_KW, p.t_out, cap)
        p_ch_total = q_ch / cop
        ch_kw = {ch: (p_ch_total * f / frac_sum if frac_sum > 0 else 0.0) for ch, (f, _) in states.items()}
        rows.append({"t_min": t / 60, "t_air": s.t_air, "t_chw": s.t_chw, "t_mass": s.t_mass,
                     "q_heat_kw": p.it_kw + q_f + th.ua_env * (p.t_out - s.t_air) + PUMPS_KW,
                     "q_cool_kw": q_ch, "cap_kw": cap, "n_running": frac_sum,
                     **{f"state_{ch}": st for ch, (_, st) in states.items()}})

        due_snaps = [k for k, ts in snap_times.items() if k not in snaps and t >= ts - p.dt / 2]
        if t >= next_elec - 1e-9 or due_snaps:
            res = model.run(operating_point(p, t, ch_kw))
            if t >= next_elec - 1e-9:
                b = res["branch"]
                elec_rows.append({"t_min": t / 60, **{f"ld_{k}": v["loading"] for k, v in b.items()},
                                  "facility_kw": res["facility_kw"], "it_served_kw": res["it_served_kw"],
                                  "battery_kw": res["battery_kw"], "pue": res["pue"],
                                  "vm_min": res["vm_min"]})
                next_elec += p.elec_every_s
            for k in due_snaps:
                snaps[k] = {**res, "t_min": t / 60, "chillers": {ch: st for ch, (_, st) in states.items()}}

    thermal = pd.DataFrame(rows)
    elec = pd.DataFrame(elec_rows)
    return {"thermal": thermal, "elec": elec, "snapshots": snaps,
            "summary": summarize(p, thermal, elec), "params": p}


def summarize(p: WhatIfParams, th: pd.DataFrame, el: pd.DataFrame) -> dict:
    dt_min = p.dt / 60
    after = th[th.t_min >= p.t_event_s / 60]
    t0 = th.t_air.iloc[0]
    over27 = th[th.t_air >= ASHRAE_RECOMMENDED_MAX]
    lmax = {k: float(el[f"ld_{k}"].max()) for k in ("TX-A", "TX-B", "UPS-A", "UPS-B")}
    it_lost = float(p.it_kw - el.it_served_kw.min())
    summ = {
        "t_air_initial": float(t0),                                   # 初始机房温度
        "t_air_max": float(th.t_air.max()),                           # 最高机房温度
        "t_air_max_at_min": float(th.t_min.iloc[th.t_air.idxmax()]),  # 最高温度出现时刻
        "min_above_27": float(len(over27) * dt_min),                  # 超过 27°C 的时长
        "min_above_32": float((th.t_air >= ASHRAE_A1_ALLOWABLE_MAX).sum() * dt_min),
        "first_27_after_event_min": (float(over27.t_min.iloc[0] - p.t_event_s / 60)
                                     if len(over27) and over27.t_min.iloc[0] >= p.t_event_s / 60 else None),
        "t_air_end": float(th.t_air.iloc[-1]),
        "min_chillers_after_event": float(after.n_running.min()) if len(after) else None,
        "max_loading": lmax,                                          # 各变压器 / UPS 最大负载率 %
        "vm_min": float(el.vm_min.min()),                             # 最低母线电压 pu
        "it_lost_kw": max(0.0, it_lost),                              # IT 掉电 kW
    }
    worst_ld = max(lmax.values())
    if summ["t_air_max"] >= ASHRAE_A1_ALLOWABLE_MAX or worst_ld > 100 or summ["it_lost_kw"] > 1:
        verdict = "danger"
    elif summ["t_air_max"] >= ASHRAE_RECOMMENDED_MAX or worst_ld > 90 or summ["vm_min"] < 0.95:
        verdict = "warning"
    else:
        verdict = "safe"
    summ["verdict"] = verdict                                         # safe 安全 / warning 告警 / danger 危险
    return summ
