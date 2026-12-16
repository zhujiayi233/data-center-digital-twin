# Data Center Digital Twin

**A mini digital twin of a 1.2 MW data center: the electrical, thermal and IT layers are simulated together in one model.**
It runs a 2N power system in pandapower, a lumped RC thermal model of the data hall with N+1 chillers, synthetic
enterprise and AI-training workloads, an ML day-ahead forecast of IT load and PUE, and coupled what-if fault simulations.
Results are shown in an interactive Streamlit dashboard.

**Live demo: https://dc-digital-twin.streamlit.app** (no install needed; add `?lang=zh` for Chinese)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://dc-digital-twin.streamlit.app)
&nbsp;[中文说明 / Chinese README](README.zh-CN.md)

![Single-line diagram during an A-side failure: the B side carries the full IT load while the chillers on MECH-A restart](docs/images/sld_failover.png)

*Live single-line diagram during an **A-side failure**: MSB-A is de-energised (grey), and the dual-corded IT load
(1,100 kW) transfers to UPS-B, which reaches 75% load. The ATS moves MECH-A onto the B side, but chillers CH-1 and CH-3 are
still restarting (red), and CH-2 is out for maintenance.*

---

## Why this project

The power and cooling of a data center are tightly coupled. More IT load means more heat, more heat means more chiller
power, and an electrical fault can switch chillers off and let the room heat up. Most tools look at only one side:
electrical studies (ETAP, PowerFactory) or thermal studies (CFD). This project links both sides in one loop, so a
question such as *"what happens if the A side fails while a chiller is under maintenance?"* gets a single answer
that includes both the electrical and the thermal result.

## Key results

All what-if scenarios below use an IT load of 1,100 kW at 44 °C ambient (UAE summer). The event happens at t = 10 min.

| Scenario | Peak room temp | Time above 27 °C | Worst equipment loading | IT load lost | Verdict |
|---|---|---|---|---|---|
| Normal operation | 24.0 °C | 0 min | TX-A 40% | 0 kW | Safe |
| A-side failure (MSB-A / UPS-A) | 25.6 °C | 0 min | TX-B 84%, UPS-B 76% | 0 kW | Safe |
| Chiller CH-1 trips | 24.0 °C | 0 min | TX-A 40% | 0 kW | Safe |
| **A-side failure while CH-2 is under maintenance** | **28.5 °C** | **11 min** | TX-B 77%, UPS-B 76% | 0 kW | **Warning** |
| Utility A outage → genset A picks up | 25.6 °C | 0 min | TX-A 40% | 0 kW | Safe |

**Insight:** the electrical design is fully 2N, and the IT load never loses power. But both remaining chillers are fed
from the A-side mechanical board. They need about 5 minutes to restart after the ATS transfer, and the room has **no
chiller cooling for about 5 minutes**, so it exceeds the ASHRAE recommended inlet limit of 27 °C.

**Testing fixes on the twin** (same scenario: A-side failure, CH-2 under maintenance, 1,100 kW, 44 °C):

| Change | Peak room temp | Time above 27 °C | Verdict |
|---|---|---|---|
| None (baseline) | 28.5 °C | 11 min | Warning |
| Add a 10 m³ chilled-water buffer tank | 26.9 °C | 0 min | Safe |
| Fast-restart chillers, 180 s | 27.1 °C | 2 min | Warning |
| Fast-restart chillers, 120 s | 26.4 °C | 0 min | Safe |
| 10 m³ tank + 180 s restart | 26.0 °C | 0 min | Safe |
| Lower chilled-water setpoint 12 → 10 °C during maintenance | 26.6 °C | 0 min | Safe |
| Defer AI training during maintenance (IT 900 kW) | 25.6 °C | 0 min | Safe |
| Pre-cool room air to 20 °C | 28.5 °C | 11 min | No effect |
| Do the maintenance at night (35 °C outdoor) | 28.0 °C | 7 min | Little effect |

The fixes that work all **store cold water or shorten the time without chillers**. Pre-cooling the room air does not
help: at 44 °C the CRAH coils are already at their limit, and air stores very little heat. Night-time maintenance
barely helps either, because the problem is having no running chillers, not their reduced capacity. A sensible design
answer is a buffer tank plus fast-restart chillers (with chiller controls and chilled-water pumps on UPS), backed by an
operating procedure that lowers the chilled-water setpoint and defers flexible AI load during maintenance.
In the dashboard you can reproduce the tank and restart rows with the *Chilled-water buffer tank* and *Chiller restart time* sliders (and the IT-load rows with the IT load slider); the
setpoint row was run with the same model in code.

**Day-ahead forecast** (7-day rolling backtest; each day is forecast using only the data available before it):

| Target | Model MAPE | Seasonal-naive MAPE | Model MAE |
|---|---|---|---|
| IT load | **4.0%** | 10.1% | 37 kW (naive 97 kW) |
| PUE | **0.52%** | 1.32% | 0.008 |

The P10–P90 prediction interval covers 78% of actual values (the target is 80%). The most important feature is the
**AI job scheduler's planned power**. This shows that a digital twin becomes more useful when IT-side data (workload
scheduling) is connected to facility-side data (power and cooling).

## Dashboard

| What-if: coupled electrical and thermal response | Live state and 7-day history |
|---|---|
| ![What-if charts](docs/images/whatif.png) | ![Live state](docs/images/live.png) |

| Day-ahead forecast with uncertainty band | IT load mix and AI-training power oscillation |
|---|---|
| ![Forecast](docs/images/forecast.png) | ![Load](docs/images/load.png) |

The dashboard is bilingual: English by default, with a toggle to switch to Chinese (中文). URL parameters open a
specific view directly: `?tab=whatif` (`live`, `load`, `forecast`, `whatif`, `about`) and `?lang=zh`.

## Architecture

```mermaid
flowchart LR
    subgraph Data["Physical layer (simulated)"]
        W[UAE summer weather<br/>+ forecast error]
        L[IT load<br/>enterprise + AI training jobs]
    end
    subgraph Models["Model layer"]
        T[RC thermal model<br/>air / racks / chilled water<br/>N+1 chillers]
        E[pandapower 2N load flow<br/>TX, UPS, busway, genset, ATS]
        F[ML day-ahead forecast<br/>IT load → PUE]
    end
    subgraph App["Application layer (Streamlit)"]
        D1[Live state replay]
        D2[24 h forecast]
        D3[What-if fault simulation]
    end
    W --> T
    L --> T
    T -- chiller power --> E
    E -- feeder outage → chillers off --> T
    E --> F
    L --> F
    E --> D1
    T --> D1
    F --> D2
    T --> D3
    E --> D3
```

<!-- app -->

## Models

### Electrical: 2N power system (pandapower)

| Element | Rating |
|---|---|
| Utility A / B | 11 kV, independent feeds |
| Transformers TX-A / TX-B | 11/0.415 kV, 2.5 MVA, Uk 6% |
| UPS-A / UPS-B | 1,500 kVA each (each side can carry 100% of the IT design load), ~96% efficiency at full load |
| Busway | 50 m, 2,500 A |
| Gensets A / B | 2,000 kVA, close onto the bus ~15 s after a utility loss |
| Mechanical boards MECH-A / B | each with an ATS that transfers to the other side on loss of supply |
| Chillers | 3 × 800 kW (N+1); CH-1 and CH-3 on MECH-A, CH-2 on MECH-B |

- IT equipment is dual-corded: each side normally carries 50% of the load, and the surviving side carries 100% after
  a failure.
- pandapower has no UPS element, so each UPS is modelled as a low-impedance 1:1 transformer (its no-load and copper
  losses stand for the UPS fixed and quadratic losses) plus a linear-loss load. When the UPS input is lost, the UPS
  is taken out of service and a battery source feeds its output bus.
- **PUE is computed from the load flow**: (utility + genset power) / IT power actually supplied. Transformer, UPS and
  busway losses are therefore calculated, not assumed.

### Thermal: 3-node RC network

```
 IT heat + fan heat                          pump heat
        │                                        │
        ▼        UA_coil (CRAH)                  ▼          chiller
T_out ─R_env─▶ [ T_air ] ──────────────────▶ [ T_chw ] ──────────▶ ambient
                  │                          chilled water, 15 m³
             UA_air_mass
                  │
              [ T_mass ]  racks / IT equipment / structure
```

- Each node obeys C·dT/dt = Σ heat in − Σ heat out, integrated with forward Euler (5–20 s steps).
- CRAH units keep the room at or above 22 °C. Chillers hold the chilled water at 12 °C with proportional control.
- Air-cooled chillers are derated in UAE heat: capacity falls 1%/K and COP falls 2.5%/K above 35 °C ambient.
- When the chillers stop, the chilled-water loop warms up, the CRAH coils lose capacity, and the room temperature
  rises. The size of the loop sets how long the room can ride through the outage.

### Workload

- **Enterprise / cloud:** about 420 kW, with a daily cycle and a weekend effect (Saturday and Sunday in the UAE).
- **AI training cluster (700 kW):** a FIFO job-queue simulation with Poisson arrivals and log-normal durations.
  Idle GPUs still draw about 15% of full power.
- **Second-level oscillation:** synchronous training alternates between compute and communication phases every few
  seconds, and checkpoints cause sudden drops. The dashboard shows how much a battery or supercapacitor buffer
  (first-order low-pass filter) smooths what the grid sees.

### Forecast

Gradient-boosted trees (scikit-learn), issued at midnight for the next 24 hours, using only the information available
at that time: lag features of 24 h or more, the previous day's mean, the weather forecast, and the AI scheduler's plan.
A second model predicts PUE from the *forecast* load, so the load error carries through to the PUE forecast as it would
in operation. Quantile models give the P10–P90 band.

## Quick start

```bash
git clone https://github.com/zhujiayi233/data-center-digital-twin.git
cd data-center-digital-twin
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py            # opens http://localhost:8501
```

Pre-generated data is included in `data/`. To regenerate it after changing parameters (about 40 s):

```bash
python build_data.py
```

## Project structure

```
twin/
  electrical.py   pandapower 2N model (TX, UPS, busway, genset, ATS, chiller feeds)
  thermal.py      3-node RC thermal model + N+1 chillers with ambient derating
  loads.py        weather, enterprise + AI-training load, second-level GPU power swings
  forecast.py     day-ahead IT load / PUE forecast, quantile bands, rolling backtest
  scenarios.py    what-if: event timeline → chiller states → thermal ↔ load-flow co-simulation
  sld.py          Plotly single-line diagram coloured by loading / energisation
build_data.py     generates 61 days of hourly history and trains the forecaster
app.py            Streamlit dashboard
```

## Assumptions and limitations

- All data is synthetic. Parameters follow typical engineering values, not a specific real facility.
- The thermal model is lumped. It has no hot-aisle / cold-aisle spatial detail, which would need CFD.
- Chillers share load equally. Part-load efficiency curves are not modelled. CRAH fans and pumps are assumed to be on
  mechanical UPS (no interruption).
- UPS battery autonomy is assumed to be sufficient. Protection coordination and short-circuit studies are not included yet.

## Roadmap

- [ ] Short-circuit (IEC 60909) and protection-coordination checks with pandapower
- [ ] Direct liquid cooling for AI racks (part of the heat goes straight into the facility water loop through a CDU)
- [ ] Calibrate model parameters online from measured data (Modbus / BACnet / Redfish)
- [ ] Optimise the chilled-water setpoint with MPC or reinforcement learning to reduce PUE
- [x] Bilingual dashboard (English / Chinese)
- [x] Public deployment on Streamlit Community Cloud

## Tech stack

Python · pandapower · NumPy / pandas · scikit-learn · Plotly · Streamlit
