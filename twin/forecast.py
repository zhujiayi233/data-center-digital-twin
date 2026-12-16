"""日前预测：每天结束时，预测下一天 24 小时的 IT 负载和 PUE。

只使用发布预测时（前一天 24:00）已知的信息：
- 日历特征：小时、星期、是否周末
- 滞后特征：24h / 48h / 168h 前同一时刻的负载、前一天平均负载
- 外部信息：天气预报温度、AI 作业调度器的计划功率（来自作业队列，时长估计有误差）
PUE 模型：输入为负载预测、天气预报和小时。
基准（baseline）：季节性朴素预测，即“明天同一时刻 = 今天同一时刻”。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

LOAD_FEATURES = ["hour", "dow", "is_weekend", "lag24", "lag48", "lag168", "prev_day_mean",
                 "ai_sched_kw", "t_out_fcst"]
PUE_FEATURES = ["hour", "it_kw", "t_out_fcst", "pue_lag24"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["hour"] = df.index.hour
    X["dow"] = df.index.dayofweek
    X["is_weekend"] = (X["dow"] >= 5).astype(int)
    for lag in (24, 48, 168):
        X[f"lag{lag}"] = df["it_kw"].shift(lag)
    day = df.index.normalize()
    daily = df["it_kw"].groupby(day).mean()
    X["prev_day_mean"] = daily.shift(1).reindex(day).values
    X["ai_sched_kw"] = df["ai_sched_kw"]
    X["t_out_fcst"] = df["t_out_fcst"]
    X["it_kw"] = df["it_kw"]
    X["pue_lag24"] = df["pue"].shift(24)
    return X


def _gbr(**kw) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, random_state=0, **kw)


def _metrics(y, yhat) -> dict:
    y, yhat = np.asarray(y), np.asarray(yhat)
    return {"MAE": float(np.mean(np.abs(y - yhat))),
            "MAPE_%": float(np.mean(np.abs((y - yhat) / y)) * 100)}


class DayAheadForecaster:
    def fit(self, df: pd.DataFrame) -> "DayAheadForecaster":
        X = make_features(df).dropna(subset=LOAD_FEATURES + ["pue_lag24"])
        y_load, y_pue = df.loc[X.index, "it_kw"], df.loc[X.index, "pue"]
        self.load = _gbr().fit(X[LOAD_FEATURES], y_load)
        self.p10 = _gbr(loss="quantile", alpha=0.1).fit(X[LOAD_FEATURES], y_load)
        self.p90 = _gbr(loss="quantile", alpha=0.9).fit(X[LOAD_FEATURES], y_load)
        self.pue = _gbr().fit(X[PUE_FEATURES], y_pue)
        return self

    def predict(self, df: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
        """df 必须包含 index 之前的历史；index 内的 it_kw / pue 不会被用到（只用滞后值）。"""
        X = make_features(df).loc[index]
        out = pd.DataFrame(index=index)
        out["it_pred"] = self.load.predict(X[LOAD_FEATURES])
        out["it_p10"] = np.minimum(self.p10.predict(X[LOAD_FEATURES]), out["it_pred"])
        out["it_p90"] = np.maximum(self.p90.predict(X[LOAD_FEATURES]), out["it_pred"])
        Xp = X[PUE_FEATURES].copy()
        Xp["it_kw"] = out["it_pred"]                      # 用预测负载，而不是真实值
        out["pue_pred"] = self.pue.predict(Xp)
        out["it_naive"] = X["lag24"].values
        out["pue_naive"] = X["pue_lag24"].values
        return out

    def importance(self) -> pd.Series:
        return pd.Series(self.load.feature_importances_, index=LOAD_FEATURES).sort_values()


def backtest(df: pd.DataFrame, test_days: int = 7) -> tuple[pd.DataFrame, dict]:
    """滚动回测：对最后 test_days 天，每天只用前一天及以前的数据训练，然后预测这一天。"""
    days = sorted(set(df.index.normalize()))
    parts = []
    for d in days[-test_days:]:
        train = df[df.index < d]
        idx = df.index[(df.index >= d) & (df.index < d + pd.Timedelta(days=1))]
        pred = DayAheadForecaster().fit(train).predict(df, idx)
        pred["it_actual"], pred["pue_actual"] = df.loc[idx, "it_kw"], df.loc[idx, "pue"]
        parts.append(pred)
    bt = pd.concat(parts)
    metrics = {
        "load_model": _metrics(bt.it_actual, bt.it_pred),     # IT 负载 · 模型
        "load_naive": _metrics(bt.it_actual, bt.it_naive),    # IT 负载 · 朴素基准
        "pue_model": _metrics(bt.pue_actual, bt.pue_pred),    # PUE · 模型
        "pue_naive": _metrics(bt.pue_actual, bt.pue_naive),   # PUE · 朴素基准
        "p10_p90_coverage_pct": float(((bt.it_actual >= bt.it_p10) & (bt.it_actual <= bt.it_p90)).mean() * 100),
    }
    return bt, metrics
