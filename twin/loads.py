"""模拟数据：UAE 夏季室外温度、IT 负载（常规业务 + AI 训练集群）、秒级 AI 功率波动。"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE_KW = 420.0          # 常规业务（云/企业）平均负载
AI_CLUSTER_KW = 700.0    # AI 训练集群满载功率
AI_IDLE_FRAC = 0.15      # GPU 空闲时也有约 15% 功耗


def ambient_uae(idx: pd.DatetimeIndex, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """UAE 7–8 月室外干球温度（约 32–46°C），以及带误差的天气预报。"""
    days = (idx.normalize() - idx[0].normalize()).days.values
    n_days = days.max() + 1
    mean = np.empty(n_days)
    mean[0] = 38.5
    for d in range(1, n_days):  # AR(1)：天与天之间有相关性
        mean[d] = 38.5 + 0.75 * (mean[d - 1] - 38.5) + rng.normal(0, 1.0)
    amp = 6.0 + rng.normal(0, 0.5, n_days)
    h = idx.hour.values
    t = mean[days] + amp[days] * np.cos(2 * np.pi * (h - 15) / 24) + rng.normal(0, 0.4, len(idx))
    err = np.convolve(rng.normal(0, 0.8, len(idx) + 5), np.ones(6) / 6 ** 0.5, mode="valid")[:len(idx)]
    return t, t + err * 0.6


def ai_jobs(n_hours: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """AI 训练作业排队调度（FIFO）。返回 (实际功率, 调度器按计划时长估计的功率)。"""
    queue, running, jobs = [], [], []
    for t in range(n_hours):
        for _ in range(rng.poisson(1 / 9)):            # 平均每 9 小时来一个作业
            dur = int(np.clip(rng.lognormal(np.log(18), 0.6), 3, 96))
            planned = max(2, int(round(dur * (1 + rng.normal(0, 0.2)))))
            queue.append({"alloc": rng.choice([0.25, 0.5, 1.0], p=[0.4, 0.4, 0.2]),
                          "dur": dur, "planned": planned, "util": rng.uniform(0.85, 0.97)})
        running = [j for j in running if j["end"] > t]
        used = sum(j["alloc"] for j in running)
        while queue and used + queue[0]["alloc"] <= 1.0 + 1e-9:
            j = queue.pop(0)
            j["start"], j["end"] = t, t + j["dur"]
            running.append(j)
            jobs.append(j)
            used += j["alloc"]

    actual = np.zeros(n_hours)
    planned = np.zeros(n_hours)
    for j in jobs:
        actual[j["start"]:min(j["end"], n_hours)] += j["alloc"] * j["util"]
        planned[j["start"]:min(j["start"] + j["planned"], n_hours)] += j["alloc"] * 0.9
    to_kw = lambda u: AI_CLUSTER_KW * (AI_IDLE_FRAC + (1 - AI_IDLE_FRAC) * np.clip(u, 0, 1))  # noqa: E731
    noise = rng.normal(0, 8, n_hours) * (actual > 0)   # 检查点保存等造成的小时级波动
    return to_kw(actual) + noise, to_kw(planned)


def make_profiles(start: str = "2026-07-01", days: int = 61, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 24, freq="h")
    n = len(idx)
    t_out, t_fcst = ambient_uae(idx, rng)
    h, dow = idx.hour.values, idx.dayofweek.values
    growth = 1 + 0.03 * np.arange(n) / n                   # 业务缓慢增长
    weekend = np.where(dow >= 5, 0.94, 1.0)                # UAE 周末为周六、周日
    base = BASE_KW * growth * weekend * (1 + 0.08 * np.cos(2 * np.pi * (h - 14) / 24))
    base += rng.normal(0, 6, n)
    ai, ai_sched = ai_jobs(n, rng)
    return pd.DataFrame({"t_out": t_out, "t_out_fcst": t_fcst, "base_kw": base, "ai_kw": ai,
                         "ai_sched_kw": ai_sched, "it_kw": base + ai}, index=idx.rename("ts"))


# ----------------------------------------------------------------------------
# 秒级：AI 训练的同步功率波动
# ----------------------------------------------------------------------------
def ai_power_seconds(duration_s: float = 600, dt: float = 0.1, cluster_kw: float = AI_CLUSTER_KW,
                     period_s: float = 2.4, comm_level: float = 0.55, seed: int = 1) -> pd.DataFrame:
    """大规模同步训练：所有 GPU 同时“计算 → 通信”，整个集群功率呈方波式起伏。
    另外模拟作业启动爬坡和每 240 s 一次的检查点保存（功率骤降）。"""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration_s, dt)
    phase = (t % period_s) / period_s
    level = np.where(phase < 0.72, 1.0, comm_level)            # 72% 时间计算，28% 时间通信
    level = np.where(t < 20, AI_IDLE_FRAC, level)               # 作业启动前空闲
    ramp = (t >= 20) & (t < 30)
    level[ramp] = AI_IDLE_FRAC + (level[ramp] - AI_IDLE_FRAC) * (t[ramp] - 20) / 10
    ckpt = (t > 30) & ((t % 240) < 20)                          # 检查点保存
    level[ckpt] = 0.30
    level = level + rng.normal(0, 0.015, len(t))
    return pd.DataFrame({"t_s": t, "p_kw": cluster_kw * level})


def smooth_with_storage(p_kw: np.ndarray, dt: float, tau_s: float) -> tuple[np.ndarray, np.ndarray]:
    """用储能做一阶低通平滑：电网侧只看到平滑后的功率，差值由电池/超级电容补偿。
    返回 (电网侧功率, 储能功率；正=放电)。"""
    if tau_s <= 0:
        return p_kw.copy(), np.zeros_like(p_kw)
    y = np.empty_like(p_kw)
    y[0] = p_kw[0]
    a = dt / (tau_s + dt)
    for i in range(1, len(p_kw)):
        y[i] = y[i - 1] + a * (p_kw[i] - y[i - 1])
    return y, p_kw - y
