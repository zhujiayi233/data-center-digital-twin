"""Bilingual UI text (English / Chinese).

Model code only uses language-neutral codes (chiller states, scenario keys, verdicts);
the dashboard and the single-line diagram translate them here.

    tr = Translator("en")
    tr("m_it")                     -> "IT load"
    tr("reason_temp", t=27, m=11)  -> "room above 27 °C for 11 min"
"""
from __future__ import annotations

LANGS = {"en": "English", "zh": "中文"}

# key: (中文, English)
TEXT: dict[str, tuple[str, str]] = {
    # ---------------------------------------------------------------- general
    "page_title": ("迷你数据中心数字孪生", "Data Center Digital Twin"),
    "title": ("⚡ 迷你数据中心数字孪生", "⚡ Data Center Digital Twin"),
    "caption": ("2N 供电（pandapower 潮流） · 机房 RC 热模型 · AI 训练负载 · 日前预测（ML） · What-if 故障仿真 —— "
                "IT 设计负载 1.2 MW，UAE 夏季气候",
                "2N power (pandapower load flow) · RC thermal model of the data hall · AI-training workload · "
                "day-ahead ML forecast · what-if fault simulation — 1.2 MW IT design load, UAE summer climate"),
    "no_data": ("还没有数据。请先在项目目录运行：`python build_data.py`",
                "No data yet. Run `python build_data.py` in the project folder first."),
    "spinner": ("正在联合仿真电气 + 热模型…", "Co-simulating the electrical and thermal models…"),
    "tab_live": ("① 实时状态", "① Live state"),
    "tab_load": ("② 负载与 AI 波动", "② Load & AI swings"),
    "tab_forecast": ("③ 24 小时预测", "③ 24 h forecast"),
    "tab_whatif": ("④ What-if 故障仿真", "④ What-if faults"),
    "tab_about": ("ℹ️ 模型说明", "ℹ️ About the model"),

    # ---------------------------------------------------------------- ① live
    "replay": ("回放时刻（最近 7 天，拖动查看任一小时的孪生体状态）",
               "Replay time (last 7 days — drag to see the twin at any hour)"),
    "m_it": ("IT 负载", "IT load"),
    "m_facility": ("设施总功率", "Facility power"),
    "m_room": ("机房温度", "Room temperature"),
    "m_out": ("室外温度", "Outdoor temperature"),
    "m_chiller_load": ("冷机负荷率", "Chiller loading"),
    "m_chiller_help": ("当前制冷量 / 3 台冷机可用冷量（高温降额后）",
                       "Current cooling duty / available capacity of the 3 chillers (after heat derating)"),
    "sld_legend": ("**2N 单线图**（颜色 = 负载率：{g} <60%  {a} 60–85%  {r} >85%；鼠标悬停看详情）",
                   "**2N single-line diagram** (colour = loading: {g} <60%  {a} 60–85%  {r} >85%; hover for details)"),
    "sub_power": ("功率 (kW)", "Power (kW)"),
    "sub_temp": ("温度 (°C)", "Temperature (°C)"),
    "tr_facility": ("设施总功率", "Facility"),
    "tr_chillers": ("冷机", "Chillers"),
    "tr_outdoor": ("室外", "Outdoor"),
    "tr_room": ("机房", "Room"),
    "lf_details": ("这一小时的潮流计算明细", "Load-flow results for this hour"),
    "col_element": ("元件", "Element"),
    "col_loading": ("负载率 %", "Loading %"),
    "col_power": ("功率 kW", "Power kW"),
    "col_loss": ("损耗 kW", "Losses kW"),
    "col_bus": ("母线", "Bus"),
    "col_vm": ("电压 pu", "Voltage pu"),

    # ---------------------------------------------------------------- ② load
    "load_mix_title": ("60 天 IT 负载构成", "60-day IT load mix"),
    "tr_base": ("常规业务（云/企业）", "Enterprise / cloud"),
    "tr_ai": ("AI 训练集群", "AI training cluster"),
    "tr_sched": ("调度器计划（常规 + AI 计划）", "Scheduler plan (base + planned AI)"),
    "it_design": ("IT 设计容量 1200 kW", "IT design capacity 1200 kW"),
    "load_caption": ("常规业务有明显的日周期和周末效应；AI 训练负载由作业排队决定：作业开始、结束时出现台阶式跳变，"
                     "空闲时 GPU 也有约 15% 的功耗。虚线是作业调度器按“计划时长”估计的功率，会作为预测模型的一个特征。",
                     "Enterprise load has a clear daily cycle and a weekend dip. AI-training load is set by the job "
                     "queue: it steps up and down as jobs start and finish, and idle GPUs still draw about 15% of full "
                     "power. The dotted line is the power the scheduler expects from planned job durations; it is one "
                     "of the forecast model's features."),
    "sec_title": ("秒级：同步训练造成的功率振荡", "Second-level power oscillation from synchronous training"),
    "sl_period": ("训练迭代周期 (s)", "Training step period (s)"),
    "sl_comm": ("通信阶段功率（相对满载）", "Communication-phase power (fraction of full)"),
    "sl_tau": ("储能平滑时间常数 τ (s)", "Storage smoothing time constant τ (s)"),
    "sl_tau_help": ("UPS 电池 / 超级电容吸收快速波动，电网侧只看到低通后的功率",
                    "A UPS battery or supercapacitor absorbs the fast swings, so the grid only sees "
                    "low-pass-filtered power"),
    "m_p2p": ("负载峰峰值", "Load peak-to-peak"),
    "m_ramp": ("最大功率变化率（负载 → 电网侧）", "Max ramp rate (load → grid side)"),
    "m_bess": ("储能所需功率 / 能量", "Storage power / energy needed"),
    "sub_ai_grid": ("AI 集群功率 vs 电网侧功率 (kW)", "AI cluster power vs grid-side power (kW)"),
    "sub_bess": ("储能功率 (kW，正 = 放电)", "Storage power (kW, + = discharging)"),
    "tr_ai_power": ("AI 集群功率", "AI cluster"),
    "tr_grid": ("电网侧（平滑后）", "Grid side (smoothed)"),
    "tr_bess": ("储能", "Storage"),
    "x_time_s": ("时间 (s)", "Time (s)"),
    "sec_caption": ("大规模同步训练时，成千上万张 GPU 同时“计算 → 通信 → 计算”，整个集群的功率以秒级周期大幅振荡；"
                    "检查点保存时还会突然掉到约 30%。这类快速功率波动可能激发电网振荡，也会给 UPS 和柴发带来压力。"
                    "常见对策是用储能做平滑，或者在 GPU 侧做功率平滑（power smoothing）。",
                    "In large synchronous training jobs, thousands of GPUs compute, communicate and compute again in "
                    "lockstep, so the whole cluster's power swings with a period of a few seconds, and it drops to "
                    "about 30% during checkpoints. Fast swings like these can excite grid oscillations and stress "
                    "UPS units and gensets. Common mitigations are storage-based smoothing and GPU-side power "
                    "smoothing."),

    # ---------------------------------------------------------------- ③ forecast
    "fc_title": ("日前预测：{d} 全天（预测发布于前一天 24:00）",
                 "Day-ahead forecast for {d} (issued at midnight the day before)"),
    "m_load_mape": ("IT 负载 MAPE（模型）", "IT load MAPE (model)"),
    "m_load_mae": ("IT 负载 MAE", "IT load MAE"),
    "m_pue_mape": ("PUE MAPE（模型）", "PUE MAPE (model)"),
    "m_pue_mae": ("PUE MAE", "PUE MAE"),
    "m_cov": ("P10–P90 区间覆盖率", "P10–P90 interval coverage"),
    "vs_naive": ("{v} pp vs 朴素", "{v} pp vs naive"),
    "naive_val": ("朴素基准 {v}", "naive {v}"),
    "ideal80": ("理想值 80%", "target 80%"),
    "fc_caption": ("指标来自最后 7 天的滚动回测：每天只用当天之前的数据训练，再预测当天 24 小时。"
                   "朴素基准 = 明天同一时刻等于今天同一时刻。",
                   "Metrics come from a 7-day rolling backtest: each day is forecast using only the data before "
                   "it. Seasonal naive = tomorrow at the same hour equals today."),
    "tr_hist": ("历史实际", "History"),
    "tr_band": ("P10–P90 区间", "P10–P90 band"),
    "tr_pred": ("模型预测", "Model forecast"),
    "tr_naive": ("朴素基准", "Seasonal naive"),
    "tr_after": ("事后实际", "Actual (revealed later)"),
    "fc_chart_title": ("{x}：过去 3 天 + 未来 24 小时", "{x}: last 3 days + next 24 h"),
    "bt_title": ("7 天滚动回测（IT 负载）", "7-day rolling backtest (IT load)"),
    "tr_actual": ("实际", "Actual"),
    "tr_model": ("模型", "Model"),
    "tr_naive_short": ("朴素", "Naive"),
    "imp_title": ("负载模型特征重要性", "Load-model feature importance"),
    "f_hour": ("小时", "Hour"),
    "f_dow": ("星期", "Day of week"),
    "f_is_weekend": ("周末", "Weekend"),
    "f_lag24": ("24h 前负载", "Load 24 h ago"),
    "f_lag48": ("48h 前负载", "Load 48 h ago"),
    "f_lag168": ("一周前负载", "Load 1 week ago"),
    "f_prev_day_mean": ("前一天均值", "Previous-day mean"),
    "f_ai_sched_kw": ("AI 调度计划", "AI scheduler plan"),
    "f_t_out_fcst": ("天气预报", "Weather forecast"),
    "fc_info": ("要点：AI 训练负载靠时间规律很难预测，**AI 作业调度器的计划信息**是最重要的特征。"
                "这说明 IT 侧（作业调度）和设施侧（电力、冷却）的数据打通后，数字孪生的价值会更大。",
                "Key point: AI-training load is hard to predict from time patterns alone, and the **AI job "
                "scheduler's plan** is the most important feature. Connecting IT-side data (job scheduling) with "
                "facility-side data (power and cooling) makes the digital twin much more useful."),

    # ---------------------------------------------------------------- ④ what-if
    "wi_title": ("What-if：故障时，电和热会怎样？", "What-if: how do power and cooling respond to a fault?"),
    "sel_preset": ("预设场景", "Preset scenario"),
    "preset_normal": ("正常运行", "Normal operation"),
    "preset_a_fail": ("A 路故障", "A-side failure"),
    "preset_chiller_trip": ("冷机故障（CH-1 跳闸）", "Chiller trip (CH-1)"),
    "preset_a_fail_maint": ("A 路故障 + 冷机停机（CH-2 检修中）", "A-side failure while CH-2 is under maintenance"),
    "preset_utility_a": ("市电 A 停电 → 柴发 A 带载", "Utility A outage → genset A picks up"),
    "ev_header": ("**事件**（t = 10 min 发生）", "**Event** (occurs at t = 10 min)"),
    "cb_path_a": ("A 路故障（MSB-A / UPS-A 失效）", "A-side failure (MSB-A / UPS-A lost)"),
    "cb_util_a": ("市电 A 停电（柴发 A 启动）", "Utility A outage (genset A starts)"),
    "sel_failed": ("停机的冷机", "Chiller out of service"),
    "failed_help": ("CH-1、CH-3 接在 MECH-A，CH-2 接在 MECH-B", "CH-1 and CH-3 are fed from MECH-A, CH-2 from MECH-B"),
    "none": ("无", "None"),
    "rd_mode": ("冷机停机方式", "How the chiller is out"),
    "mode_before": ("事件前已在检修", "Under maintenance before the event"),
    "mode_event": ("事件发生时跳闸", "Trips at the event"),
    "params_header": ("**工况与设计参数**", "**Operating and design parameters**"),
    "sl_it": ("IT 负载 (kW)", "IT load (kW)"),
    "sl_tout": ("室外温度 (°C)", "Outdoor temperature (°C)"),
    "sl_restart": ("冷机重启时间 (s)", "Chiller restart time (s)"),
    "restart_help": ("普通冷机断电后重启约 10–15 分钟；“快速重启”型冷机约 3–5 分钟",
                     "A standard chiller takes about 10–15 min to restart after a power loss; "
                     "a fast-restart chiller about 3–5 min"),
    "sl_storage": ("蓄冷罐容积 (m³)", "Chilled-water buffer tank (m³)"),
    "storage_help": ("冷冻水系统本身约 15 m³", "The chilled-water loop itself holds about 15 m³"),
    "sl_ats": ("ATS 切换时间 (s)", "ATS transfer time (s)"),
    "sl_dur": ("仿真时长 (min)", "Simulation length (min)"),
    "verdict_safe": ("安全", "Safe"),
    "verdict_warning": ("告警", "Warning"),
    "verdict_danger": ("危险", "Danger"),
    "verdict": ("结论：{v}", "Verdict: {v}"),
    "reason_temp": ("机房温度超过 {t}°C 共 {m} 分钟", "room above {t} °C for {m} min"),
    "reason_load": ("{k} 负载率达到 {v}%", "{k} loading reached {v}%"),
    "reason_it": ("IT 掉电 {v} kW", "{v} kW of IT load lost"),
    "reason_none": ("电气和温度都在安全范围内", "power and temperature stay within safe limits"),
    "reason_sep": ("；", "; "),
    "m_tmax": ("最高机房温度", "Peak room temperature"),
    "m_over27": ("超过 27°C", "Above 27 °C"),
    "m_minch": ("事件后最少可用冷机", "Min. chillers after event"),
    "unit_chillers": ("{v} 台", "{v}"),
    "m_worst": ("{k} 最大负载率", "{k} max. loading"),
    "m_itlost": ("IT 掉电", "IT load lost"),
    "sub_wi_cool": ("热负荷 vs 冷机可用冷量 / 实际制冷量 (kW)", "Heat load vs available / delivered cooling (kW)"),
    "sub_wi_load": ("变压器 / UPS 负载率 (%)", "Transformer / UPS loading (%)"),
    "tr_room_air": ("机房空气", "Room air"),
    "tr_chw": ("冷冻水", "Chilled water"),
    "tr_mass": ("机柜/结构", "Racks / structure"),
    "th_27": ("27°C 推荐上限", "27 °C recommended limit"),
    "th_32": ("32°C 允许上限", "32 °C allowable limit"),
    "tr_heat": ("热负荷", "Heat load"),
    "tr_cap": ("可用冷量", "Available cooling"),
    "tr_cool": ("实际制冷量", "Delivered cooling"),
    "x_time_min": ("时间 (min)，虚线 = 事件发生", "Time (min); dotted line = event"),
    "sld_key_title": ("#### 关键时刻的单线图", "#### Single-line diagram at key moments"),
    "rd_snap": ("选择时刻", "Moment"),
    "snap_before": ("事件前", "Before the event"),
    "snap_restart": ("冷机重启中", "Chillers restarting"),
    "snap_end": ("结束时", "End of run"),
    "snap_fmt": ("{k}（t = {t} min）", "{k} (t = {t} min)"),
    "sld_caption": ("冷机颜色：绿色 = 运行，红色 = 失电 / 重启中 / 检修。ATS 和开关：实心 = 合闸，空心 = 分闸。",
                    "Chillers: green = running, red = no power / restarting / maintenance. "
                    "ATS and breakers: filled = closed, hollow = open."),

    # ---------------------------------------------------------------- chiller states
    "cs_maint": ("故障/检修", "maintenance"),
    "cs_no_power": ("失电", "no power"),
    "cs_restarting": ("重启中", "restarting"),
    "cs_loading": ("加载中", "loading"),
    "cs_running": ("运行", "running"),

    # ---------------------------------------------------------------- single-line diagram
    "sld_util": ("市电 {s} 11kV", "Utility {s} 11 kV"),
    "sld_dead": ("失电", "de-energised"),
    "sld_closed": ("合闸", "closed"),
    "sld_open": ("分闸", "open"),
    "sld_tx_hover": ("TX-{s} 2.5MVA 负载率 {v}%", "TX-{s} 2.5 MVA, loading {v}%"),
    "sld_inc": ("进线开关 INC-{s}", "Incomer INC-{s}"),
    "sld_gen_on": ("柴发 {s}：带载 {v} kW", "Genset {s}: running, {v} kW"),
    "sld_gen_off": ("柴发 {s}：备用", "Genset {s}: standby"),
    "sld_gen": ("柴发 {s}", "Genset {s}"),
    "sld_gcb": ("柴发开关 GCB-{s}", "Genset breaker GCB-{s}"),
    "sld_aux": ("照明/辅助 {v} kW", "Lighting / aux {v} kW"),
    "sld_ups_hover": ("UPS-{s} 1500kVA 负载率 {l}%，损耗 {v} kW", "UPS-{s} 1500 kVA, loading {l}%, losses {v} kW"),
    "sld_battery": ("🔋电池", "🔋 battery"),
    "sld_ups_out": ("UPS-{s} 输出", "UPS-{s} output"),
    "sld_busway": ("母线槽 BW-{s}：{v}%", "Busway BW-{s}: {v}%"),
    "sld_it_hover": ("IT-{s} 供电 {v} kW", "IT-{s} feed {v} kW"),
    "sld_it_feed": ("{s} 路供 {v} kW", "{s} side {v} kW"),
    "sld_ats_own": ("ATS MECH-{s} ← 本路", "ATS MECH-{s} ← own side"),
    "sld_ats_cross": ("ATS MECH-{s} ← 另一路", "ATS MECH-{s} ← other side"),
    "sld_pump": ("泵{s}", "PUMP-{s}"),
    "sld_crah": ("CRAH{s}", "CRAH-{s}"),
    "sld_it_box": ("<b>IT 机柜</b><br>双电源<br>{v} kW", "<b>IT racks</b><br>dual-corded<br>{v} kW"),
    "sld_footer": ("设施总功率 {f} kW · 损耗 {l} kW · PUE {p}", "Facility {f} kW · losses {l} kW · PUE {p}"),
    "sld_footer_batt": ("设施总功率 {f} kW · UPS 电池放电中", "Facility {f} kW · UPS on battery"),
}


class Translator:
    def __init__(self, lang: str = "en"):
        self.lang = lang if lang in LANGS else "en"

    def __call__(self, key: str, **kw) -> str:
        zh, en = TEXT[key]
        s = en if self.lang == "en" else zh
        return s.format(**kw) if kw else s
