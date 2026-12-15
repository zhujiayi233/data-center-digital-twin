"""2N 供电系统的 pandapower 模型。

单线图（A、B 两路完全独立，B 路与 A 路镜像）：

    市电A 11kV                                   市电B 11kV
        │ TX-A 11/0.4kV 2.5MVA                       │ TX-B
        │ INC-A (进线开关)        柴发A               │ INC-B
    ════╪═══════ MSB-A 0.4kV ══════╪═(GCB-A)      ════╪═══════ MSB-B ═══
        │                    │  ╲ (ATS 交叉)  ╱   │              │
      UPS-A 1500kVA          │    ╲         ╱     │            UPS-B
        │                 MECH-A ═══     ═══ MECH-B             │
    ════ UPS-A-OUT          CH-1 CH-3 CRAH PUMP  CH-2 CRAH PUMP  ════ UPS-B-OUT
        │ BW-A 母线槽                                             │ BW-B
    ════ PDU-A ─────────── IT 机柜（双电源，A/B 各带一半）──────── PDU-B ════

建模简化（README 有更详细说明）：
- UPS 等效成一台 0.4/0.4kV 的 1:1 低阻抗 "变压器"（逆变器稳压，压降很小），损耗分三部分：
  固定损耗 1.5%（变压器空载损耗）+ 线性损耗 2%×输出（MSB 上一个等效负载）+ 铜损 0.5%（满载时），
  满载效率约 96%、40% 负载约 94%。这样潮流可以直接给出 UPS 负载率和损耗。
- 变压器 11/0.415kV（UAE/英国常用），二次侧空载电压比 400V 母线高约 3.75%，用来补偿压降。
- UPS 输入失电时，UPS 退出、由输出母线上的 "电池" 电源（ext_grid）带载，表示电池放电。
- 冷机的机械配电盘 MECH-A / MECH-B 各有一个 ATS：正常由本路供电，本路失电后切到另一路。
"""
from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandapower as pp

logging.getLogger("pandapower").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SIDES = ("A", "B")
# 冷机挂在哪个机械配电盘上。CH-1、CH-3 在 A 侧，CH-2 在 B 侧（故意不对称，what-if 里能看出影响）
CHILLER_BUS = {"CH-1": "MECH-A", "CH-2": "MECH-B", "CH-3": "MECH-A"}
CHILLERS = tuple(CHILLER_BUS)
UPS_LINEAR_LOSS = 0.02   # UPS 随输出功率线性变化的损耗比例


@dataclass
class ElectricalDesign:
    grid_kv: float = 11.0
    lv_kv: float = 0.4
    tx_mva: float = 2.5          # 每路变压器
    ups_kva: float = 1500.0      # 每路 UPS（单路可带 100% IT 设计负载）
    genset_kva: float = 2000.0   # 每路柴发
    busway_m: float = 50.0       # UPS 输出到 PDU 的母线槽长度
    it_pf: float = 0.98
    mech_pf: float = 0.88


@dataclass
class OperatingPoint:
    """某一时刻的运行工况。"""
    it_kw: float                                   # IT 负载需求（双电源，A/B 平分）
    chiller_kw: dict = field(default_factory=lambda: {c: 0.0 for c in CHILLERS})
    fans_kw: float = 40.0                          # CRAH 风机（A/B 各一半）
    pumps_kw: float = 30.0                         # 冷冻水泵（A/B 各一半）
    aux_kw: float = 20.0                           # 照明/辅助（A/B 各一半）
    utility_a: bool = True                         # 市电 A 是否有电
    utility_b: bool = True
    path_a: bool = True                            # A 路配电（MSB-A/UPS-A）是否完好
    path_b: bool = True
    genset_a: bool = False                         # 柴发 A 是否已启动并合闸（只在市电失电时带载）
    genset_b: bool = False
    mech_a_src: str | None = "A"                   # MECH-A 的 ATS 接在哪一路（None = 切换中/断开）
    mech_b_src: str | None = "B"


def _q(p_kw: float, pf: float) -> float:
    return p_kw * math.tan(math.acos(pf))


class DCElectricalModel:
    def __init__(self, design: ElectricalDesign | None = None):
        d = self.design = design or ElectricalDesign()
        net = self.net = pp.create_empty_network(name="Mini DC 2N")
        b = self.b = {}

        def bus(name, kv):
            b[name] = pp.create_bus(net, vn_kv=kv, name=name)

        for s in SIDES:
            bus(f"UTIL-{s}", d.grid_kv)
            bus(f"MSB-{s}", d.lv_kv)
            bus(f"GEN-{s}", d.lv_kv)
            bus(f"UPS-{s}-OUT", d.lv_kv)
            bus(f"PDU-{s}", d.lv_kv)
            bus(f"MECH-{s}", d.lv_kv)

        self.eg, self.bat, self.tx, self.ups, self.bw, self.gen = {}, {}, {}, {}, {}, {}
        sw = self.sw = {}
        for s in SIDES:
            self.eg[s] = pp.create_ext_grid(net, b[f"UTIL-{s}"], vm_pu=1.0, name=f"Grid-{s}")
            self.bat[s] = pp.create_ext_grid(net, b[f"UPS-{s}-OUT"], vm_pu=1.0, name=f"Battery-{s}",
                                             in_service=False)
            self.tx[s] = pp.create_transformer_from_parameters(
                net, hv_bus=b[f"UTIL-{s}"], lv_bus=b[f"MSB-{s}"], sn_mva=d.tx_mva,
                vn_hv_kv=d.grid_kv, vn_lv_kv=0.415, vk_percent=6.0, vkr_percent=1.0,
                pfe_kw=2.5, i0_percent=0.3, name=f"TX-{s}")
            # UPS 等效：固定损耗 1.5% + 铜损 0.5%（满载）；线性损耗 2% 见 UPSLOSS 负载
            self.ups[s] = pp.create_transformer_from_parameters(
                net, hv_bus=b[f"MSB-{s}"], lv_bus=b[f"UPS-{s}-OUT"], sn_mva=d.ups_kva / 1000,
                vn_hv_kv=d.lv_kv, vn_lv_kv=d.lv_kv, vk_percent=1.0, vkr_percent=0.5,
                pfe_kw=0.015 * d.ups_kva, i0_percent=1.6, name=f"UPS-{s}")
            self.bw[s] = pp.create_line_from_parameters(
                net, b[f"UPS-{s}-OUT"], b[f"PDU-{s}"], length_km=d.busway_m / 1000,
                r_ohm_per_km=0.015, x_ohm_per_km=0.010, c_nf_per_km=0.0, max_i_ka=2.5,
                name=f"BW-{s}")
            self.gen[s] = pp.create_gen(net, b[f"GEN-{s}"], p_mw=0.0, vm_pu=1.0,
                                        sn_mva=d.genset_kva / 1000, slack=True,
                                        in_service=False, name=f"Gen-{s}")
            sw[f"INC-{s}"] = pp.create_switch(net, b[f"MSB-{s}"], self.tx[s], et="t",
                                              closed=True, name=f"INC-{s}")
            sw[f"GCB-{s}"] = pp.create_switch(net, b[f"GEN-{s}"], b[f"MSB-{s}"], et="b",
                                              closed=False, name=f"GCB-{s}")
        for m in SIDES:            # 机械盘
            for src in SIDES:      # 电源侧
                sw[f"ATS-{m}{src}"] = pp.create_switch(net, b[f"MSB-{src}"], b[f"MECH-{m}"],
                                                       et="b", closed=(m == src),
                                                       name=f"ATS MECH-{m} <- MSB-{src}")

        ld = self.ld = {}
        for s in SIDES:
            ld[f"IT-{s}"] = pp.create_load(net, b[f"PDU-{s}"], p_mw=0, name=f"IT-{s}")
            ld[f"CRAH-{s}"] = pp.create_load(net, b[f"MECH-{s}"], p_mw=0, name=f"CRAH-{s}")
            ld[f"PUMP-{s}"] = pp.create_load(net, b[f"MECH-{s}"], p_mw=0, name=f"PUMP-{s}")
            ld[f"AUX-{s}"] = pp.create_load(net, b[f"MSB-{s}"], p_mw=0, name=f"AUX-{s}")
            ld[f"UPSLOSS-{s}"] = pp.create_load(net, b[f"MSB-{s}"], p_mw=0, name=f"UPSLOSS-{s}")
        for ch, mb in CHILLER_BUS.items():
            ld[ch] = pp.create_load(net, b[mb], p_mw=0, name=ch)

    # ------------------------------------------------------------------
    def _set_load(self, name: str, p_kw: float, pf: float):
        i = self.ld[name]
        self.net.load.at[i, "p_mw"] = p_kw / 1000
        self.net.load.at[i, "q_mvar"] = _q(p_kw, pf) / 1000

    def run(self, op: OperatingPoint) -> dict:
        net, d, sw = self.net, self.design, self.sw
        alive, on_batt, ups_ok = {}, {}, {}
        for s in SIDES:
            util = getattr(op, f"utility_{s.lower()}")
            path = getattr(op, f"path_{s.lower()}")
            gen_on = getattr(op, f"genset_{s.lower()}") and path and not util
            net.ext_grid.at[self.eg[s], "in_service"] = util
            net.switch.at[sw[f"INC-{s}"], "closed"] = util and path
            net.gen.at[self.gen[s], "in_service"] = gen_on
            net.switch.at[sw[f"GCB-{s}"], "closed"] = gen_on
            alive[s] = path and (util or gen_on)         # MSB 是否带电
            ups_ok[s] = path                             # UPS 输出是否可用（输入失电则转电池）
            on_batt[s] = path and not alive[s]
            net.trafo.at[self.ups[s], "in_service"] = not on_batt[s]
            net.ext_grid.at[self.bat[s], "in_service"] = on_batt[s]

        mech_src = {"A": op.mech_a_src, "B": op.mech_b_src}
        mech_alive = {}
        for m in SIDES:
            for src in SIDES:
                net.switch.at[sw[f"ATS-{m}{src}"], "closed"] = (mech_src[m] == src)
            mech_alive[m] = mech_src[m] is not None and alive[mech_src[m]]

        # IT 双电源：由仍有输出的 UPS 平分
        n_ok = sum(ups_ok.values())
        it_share = op.it_kw / n_ok if n_ok else 0.0
        for s in SIDES:
            self._set_load(f"IT-{s}", it_share if ups_ok[s] else 0.0, d.it_pf)
            lin = UPS_LINEAR_LOSS * it_share if (ups_ok[s] and not on_batt[s]) else 0.0
            self._set_load(f"UPSLOSS-{s}", lin, 1.0)
            self._set_load(f"CRAH-{s}", op.fans_kw / 2, d.mech_pf)
            self._set_load(f"PUMP-{s}", op.pumps_kw / 2, d.mech_pf)
            self._set_load(f"AUX-{s}", op.aux_kw / 2, 0.95)
        for ch in CHILLERS:
            self._set_load(ch, op.chiller_kw.get(ch, 0.0), d.mech_pf)

        try:
            pp.runpp(net, numba=False)
            converged = True
        except Exception:  # noqa: BLE001  (潮流不收敛时返回空结果)
            converged = False
        return self._collect(op, alive, on_batt, ups_ok, mech_alive, converged)

    # ------------------------------------------------------------------
    def _collect(self, op, alive, on_batt, ups_ok, mech_alive, converged) -> dict:
        net, d = self.net, self.design
        res = {"converged": converged, "bus": {}, "branch": {}, "source": {}, "load": {},
               "switch": {k: bool(net.switch.at[i, "closed"]) for k, i in self.sw.items()},
               "msb_alive": alive, "on_battery": on_batt, "mech_alive": mech_alive}
        for name, i in self.b.items():
            vm = float(net.res_bus.at[i, "vm_pu"]) if converged else float("nan")
            en = not math.isnan(vm)
            res["bus"][name] = {"vm_pu": vm if en else None, "energized": en}

        def branch(tbl, idx, p_col):
            if not converged or not net[tbl].at[idx, "in_service"]:
                return None
            r = net[f"res_{tbl}"].loc[idx]
            if math.isnan(r.loading_percent) or math.isnan(r[p_col]):
                return None
            return {"loading": float(r.loading_percent), "p_kw": float(r[p_col]) * 1000,
                    "loss_kw": float(r.pl_mw) * 1000, "energized": True}

        dead = {"loading": 0.0, "p_kw": 0.0, "loss_kw": 0.0, "energized": False}
        for s in SIDES:
            res["branch"][f"TX-{s}"] = branch("trafo", self.tx[s], "p_hv_mw") or dict(dead)
            res["branch"][f"BW-{s}"] = branch("line", self.bw[s], "p_from_mw") or dict(dead)
            if on_batt[s]:   # UPS 由电池带载：负载率按输出功率估算
                it_kw = float(net.load.at[self.ld[f"IT-{s}"], "p_mw"]) * 1000
                res["branch"][f"UPS-{s}"] = {"loading": it_kw / d.it_pf / d.ups_kva * 100,
                                             "p_kw": 0.0, "loss_kw": 0.0, "energized": True,
                                             "on_battery": True}
            else:
                res["branch"][f"UPS-{s}"] = branch("trafo", self.ups[s], "p_hv_mw") or dict(dead)
        # 实际被供电的负载（所在母线带电才算）
        for name, i in self.ld.items():
            bus_name = net.bus.at[net.load.at[i, "bus"], "name"]
            served = res["bus"][bus_name]["energized"]
            res["load"][name] = float(net.load.at[i, "p_mw"]) * 1000 if served else 0.0
        for s in SIDES:   # UPS 线性损耗计入 UPS 支路
            ups = res["branch"][f"UPS-{s}"]
            ups["loss_kw"] += res["load"][f"UPSLOSS-{s}"]
            ups["p_kw"] += res["load"][f"UPSLOSS-{s}"]

        def src(tbl, idx):
            if not converged or not net[tbl].at[idx, "in_service"]:
                return 0.0
            v = float(net[f"res_{tbl}"].at[idx, "p_mw"])
            return 0.0 if math.isnan(v) else v * 1000

        for s in SIDES:
            res["source"][f"Grid-{s}"] = src("ext_grid", self.eg[s])
            res["source"][f"Gen-{s}"] = src("gen", self.gen[s])
            res["source"][f"Battery-{s}"] = src("ext_grid", self.bat[s])

        it_served = res["load"]["IT-A"] + res["load"]["IT-B"]
        facility = sum(v for k, v in res["source"].items() if not k.startswith("Battery"))
        battery = sum(v for k, v in res["source"].items() if k.startswith("Battery"))
        res["it_demand_kw"] = op.it_kw
        res["it_served_kw"] = it_served
        res["facility_kw"] = facility
        res["battery_kw"] = battery
        res["loss_kw"] = sum(v["loss_kw"] for v in res["branch"].values())
        res["pue"] = facility / it_served if (it_served > 0 and battery < 1e-6) else None
        en_vm = [v["vm_pu"] for v in res["bus"].values() if v["energized"]]
        res["vm_min"] = min(en_vm) if en_vm else None
        return res


def flatten(res: dict) -> dict:
    """把一次潮流结果压平成一行（用于时间序列存盘）。"""
    row = {"facility_kw": res["facility_kw"], "loss_kw": res["loss_kw"], "pue": res["pue"],
           "vm_min": res["vm_min"], "it_served_kw": res["it_served_kw"]}
    for k, v in res["bus"].items():
        row[f"vm_{k}"] = v["vm_pu"] if v["vm_pu"] is not None else np.nan
    for k, v in res["branch"].items():
        row[f"ld_{k}"] = v["loading"]
        row[f"loss_{k}"] = v["loss_kw"]
    for k, v in res["source"].items():
        row[f"p_{k}"] = v
    return row
