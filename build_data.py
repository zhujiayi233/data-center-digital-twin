"""生成孪生体的历史数据并训练预测模型。运行一次即可（约 30–60 秒）：

    python build_data.py

输出到 data/：
  timeseries.csv  61 天逐小时：室外温度、IT 负载、机房温度、冷机功率、每台变压器/UPS 负载率、PUE……
  backtest.csv    最后 7 天的滚动回测（预测 vs 实际）
  forecast.csv    第 61 天的日前预测（并附上“事后”的实际值，用来对比）
  metrics.json    预测误差指标
  importance.csv  负载预测模型的特征重要性
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from twin.electrical import CHILLERS, DCElectricalModel, OperatingPoint, flatten
from twin.forecast import DayAheadForecaster, backtest
from twin.loads import make_profiles
from twin.thermal import AUX_KW, PUMPS_KW, ThermalParams, simulate_hourly

DATA = Path(__file__).parent / "data"


def build(days: int = 61, seed: int = 7) -> None:
    DATA.mkdir(exist_ok=True)
    t0 = time.time()
    df = make_profiles(days=days, seed=seed)
    print(f"[1/4] 负载与气象数据：{len(df)} 小时")

    th = simulate_hourly(ThermalParams(), df.it_kw.values, df.t_out.values)
    th.index = df.index
    df = df.join(th)
    print(f"[2/4] 热模型仿真完成，机房温度 {df.t_air.min():.1f}–{df.t_air.max():.1f} °C")

    model = DCElectricalModel()
    rows = []
    for ts, r in df.iterrows():
        op = OperatingPoint(it_kw=r.it_kw, chiller_kw={c: r.p_chillers_kw / len(CHILLERS) for c in CHILLERS},
                            fans_kw=r.fans_kw, pumps_kw=PUMPS_KW, aux_kw=AUX_KW)
        rows.append(flatten(model.run(op)))
    df = df.join(pd.DataFrame(rows, index=df.index))
    print(f"[3/4] 潮流计算 {len(df)} 次完成，PUE {df.pue.min():.2f}–{df.pue.max():.2f}")

    df.to_csv(DATA / "timeseries.csv")

    hist_end = df.index[0].normalize() + pd.Timedelta(days=days - 1)
    hist = df[df.index < hist_end]
    bt, metrics = backtest(hist, test_days=7)
    bt.to_csv(DATA / "backtest.csv")
    f = DayAheadForecaster().fit(hist)
    nxt = df.index[df.index >= hist_end]
    fc = f.predict(df, nxt)
    fc["it_actual"], fc["pue_actual"] = df.loc[nxt, "it_kw"], df.loc[nxt, "pue"]
    fc.to_csv(DATA / "forecast.csv")
    f.importance().to_csv(DATA / "importance.csv", header=["importance"])
    (DATA / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[4/4] 预测模型回测（最后 7 天）：")
    for k, v in metrics.items():
        print(f"      {k}: {v}")
    print(f"完成，用时 {time.time() - t0:.0f} 秒，数据在 {DATA}")


if __name__ == "__main__":
    build()
