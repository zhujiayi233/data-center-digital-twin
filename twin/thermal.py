"""机房热模型：3 节点热阻-热容（RC）网络 + 冷机。

          Q_IT + Q_风机                       Q_水泵
              │                                 │
              ▼          UA_coil (CRAH 盘管)     ▼            Q_冷机
   T_out ──R_env──▶ [ T_air ] ─────────────▶ [ T_chw ] ──────────▶ 排到室外
                        │                    冷冻水回路
                  UA_air_mass                C_chw = 水量 × 4186 kJ/(m³·K)
                        │
                    [ T_mass ]  机柜 / IT 设备 / 建筑结构的热容

- 每个节点：C · dT/dt = 流入热量 − 流出热量（单位：kW、kJ/K、秒）
- CRAH 通过水阀/风机调节，把机房温度控制在不低于设定值（22°C）；盘管最大换热 = UA_coil × (T_air − T_chw)
  冷冻水一旦变热，盘管换热能力下降，机房温度就会上升 —— 这就是冷机停机时温度上升的机理
- 冷机用比例控制把冷冻水温度 T_chw 稳在设定值；可用冷量 = 运行台数 × 单台冷量（高温降额）
- 冷机耗电 = 制冷量 / COP，COP 随室外温度升高而下降（风冷冷机，适合 UAE 气候）
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ASHRAE_RECOMMENDED_MAX = 27.0   # °C，ASHRAE 推荐的服务器进风温度上限
ASHRAE_A1_ALLOWABLE_MAX = 32.0  # °C，A1 级设备允许上限
PUMPS_KW = 30.0
AUX_KW = 20.0


def fans_kw(it_kw: float) -> float:
    """CRAH 风机功率，随 IT 负载变化（变频风机）。"""
    return 12.0 + 0.025 * it_kw


@dataclass
class ThermalParams:
    c_air: float = 8_000.0          # kJ/K   机房空气 + 轻质物体
    c_mass: float = 100_000.0       # kJ/K   机柜、IT 设备、建筑结构
    chw_loop_m3: float = 15.0       # m³     冷冻水系统水容量（经验值约 5–10 L/kW）
    storage_m3: float = 0.0         # m³     额外蓄冷罐
    ua_air_mass: float = 40.0       # kW/K
    ua_coil: float = 100.0          # kW/K   CRAH 盘管换热
    ua_env: float = 3.0             # kW/K   围护结构
    t_chw_set: float = 12.0         # °C     冷冻水供水设定
    t_air_set: float = 22.0         # °C     机房温度设定（CRAH 控制）
    kp_air: float = 150.0           # kW/K   CRAH 控制比例增益
    kp: float = 400.0               # kW/K   冷机控制比例增益
    chiller_kw: float = 800.0       # kW     单台额定冷量（35°C 室外）
    n_chillers: int = 3             # N+1：N=2
    derate_per_k: float = 0.01      # 室外 >35°C 时每升 1K 冷量降 1%
    cop_35: float = 3.4             # 35°C 室外时的 COP
    cop_slope: float = 0.025        # 每升 1K，COP 下降 2.5%
    restart_ramp_s: float = 180.0   # 冷机重启后从 0 加载到满冷量的时间

    @property
    def c_chw(self) -> float:
        return (self.chw_loop_m3 + self.storage_m3) * 4186.0


def chiller_capacity(p: ThermalParams, t_out: float) -> float:
    return p.chiller_kw * max(0.5, 1.0 - p.derate_per_k * max(0.0, t_out - 35.0))


def chiller_cop(p: ThermalParams, t_out: float) -> float:
    return max(1.5, p.cop_35 * (1.0 - p.cop_slope * (t_out - 35.0)))


@dataclass
class ThermalState:
    t_air: float
    t_mass: float
    t_chw: float


def steady_state(p: ThermalParams, q_it: float, q_fans: float, t_out: float) -> ThermalState:
    """冷量充足时的稳态（T_chw = 设定值）。"""
    t_chw = p.t_chw_set
    t_air = (q_it + q_fans + p.ua_env * t_out + p.ua_coil * t_chw) / (p.ua_env + p.ua_coil)
    t_air = max(t_air, p.t_air_set)
    return ThermalState(t_air, t_air, t_chw)


def step(p: ThermalParams, s: ThermalState, dt: float, q_it: float, q_fans: float,
         q_pumps: float, t_out: float, cap_kw: float) -> tuple[ThermalState, float, float]:
    """前向欧拉推进 dt 秒。返回 (新状态, 盘管换热 kW, 冷机制冷量 kW)。"""
    q_env = p.ua_env * (t_out - s.t_air)
    q_am = p.ua_air_mass * (s.t_air - s.t_mass)
    q_in = q_it + q_fans + q_env - q_am
    q_coil_max = p.ua_coil * max(0.0, s.t_air - s.t_chw)
    q_coil = min(q_coil_max, max(0.0, q_in + p.kp_air * (s.t_air - p.t_air_set)))
    q_ch = q_coil + q_pumps + p.kp * (s.t_chw - p.t_chw_set)
    q_ch = min(max(q_ch, 0.0), cap_kw)
    new = ThermalState(
        t_air=s.t_air + dt * (q_it + q_fans + q_env - q_am - q_coil) / p.c_air,
        t_mass=s.t_mass + dt * q_am / p.c_mass,
        t_chw=s.t_chw + dt * (q_coil + q_pumps - q_ch) / p.c_chw,
    )
    return new, q_coil, q_ch


def simulate_hourly(p: ThermalParams, it_kw: np.ndarray, t_out: np.ndarray,
                    dt: float = 20.0) -> pd.DataFrame:
    """按小时输入（IT 负载、室外温度）连续仿真，返回每小时平均值。所有冷机可用。"""
    n = len(it_kw)
    sub = int(3600 / dt)
    out = {k: np.zeros(n) for k in ("t_air", "t_mass", "t_chw", "q_cool_kw", "p_chillers_kw",
                                    "cap_kw", "fans_kw")}
    s = steady_state(p, it_kw[0], fans_kw(it_kw[0]), t_out[0])
    for h in range(n):
        q_f = fans_kw(it_kw[h])
        cap = p.n_chillers * chiller_capacity(p, t_out[h])
        acc = np.zeros(4)
        for _ in range(sub):
            s, _, q_ch = step(p, s, dt, it_kw[h], q_f, PUMPS_KW, t_out[h], cap)
            acc += (s.t_air, s.t_mass, s.t_chw, q_ch)
        acc /= sub
        out["t_air"][h], out["t_mass"][h], out["t_chw"][h], out["q_cool_kw"][h] = acc
        out["p_chillers_kw"][h] = acc[3] / chiller_cop(p, t_out[h])
        out["cap_kw"][h] = cap
        out["fans_kw"][h] = q_f
    return pd.DataFrame(out)
