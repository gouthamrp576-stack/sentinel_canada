"""Canadian Forest Fire Weather Index (FWI) System, computed from daily noon weather.

Equations from Van Wagner (1987), "Development and structure of the Canadian Forest
Fire Weather Index System", Forestry Technical Report 35 (same as the R package cffdrs).
We compute FWI ourselves so training (historical) and serving (live) use the exact
same code - no train/serve mismatch.

Inputs per day: temp (°C, noon), rh (%, noon), wind (km/h, noon), rain (mm, 24 h to noon).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

DMC_DAY_LENGTH = [6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0]
DC_DAY_FACTOR = [-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6]

# Standard start-up values after snowmelt
FFMC0, DMC0, DC0 = 85.0, 6.0, 15.0


def ffmc_next(ffmc0: float, t: float, rh: float, w: float, rain: float) -> float:
    rh = min(max(rh, 0.0), 100.0)
    mo = 147.2 * (101.0 - ffmc0) / (59.5 + ffmc0)
    if rain > 0.5:
        rf = rain - 0.5
        delta = 42.5 * rf * math.exp(-100.0 / (251.0 - mo)) * (1.0 - math.exp(-6.93 / rf))
        if mo > 150.0:
            delta += 0.0015 * (mo - 150.0) ** 2 * math.sqrt(rf)
        mo = min(mo + delta, 250.0)
    ed = 0.942 * rh**0.679 + 11.0 * math.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - t) * (1.0 - math.exp(-0.115 * rh))
    if mo > ed:
        ko = 0.424 * (1.0 - (rh / 100.0) ** 1.7) + 0.0694 * math.sqrt(w) * (1.0 - (rh / 100.0) ** 8)
        kd = ko * 0.581 * math.exp(0.0365 * t)
        m = ed + (mo - ed) * 10.0 ** (-kd)
    else:
        ew = 0.618 * rh**0.753 + 10.0 * math.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - t) * (1.0 - math.exp(-0.115 * rh))
        if mo < ew:
            k1 = 0.424 * (1.0 - ((100.0 - rh) / 100.0) ** 1.7) + 0.0694 * math.sqrt(w) * (1.0 - ((100.0 - rh) / 100.0) ** 8)
            kw = k1 * 0.581 * math.exp(0.0365 * t)
            m = ew - (ew - mo) * 10.0 ** (-kw)
        else:
            m = mo
    return min(max(59.5 * (250.0 - m) / (147.2 + m), 0.0), 101.0)


def dmc_next(dmc0: float, t: float, rh: float, rain: float, month: int) -> float:
    t = max(t, -1.1)
    rk = 1.894 * (t + 1.1) * (100.0 - rh) * DMC_DAY_LENGTH[month - 1] * 1e-4
    if rain > 1.5:
        rw = 0.92 * rain - 1.27
        wmi = 20.0 + 280.0 / math.exp(0.023 * dmc0)
        if dmc0 <= 33.0:
            b = 100.0 / (0.5 + 0.3 * dmc0)
        elif dmc0 <= 65.0:
            b = 14.0 - 1.3 * math.log(dmc0)
        else:
            b = 6.2 * math.log(dmc0) - 17.2
        wmr = wmi + 1000.0 * rw / (48.77 + b * rw)
        pr = max(43.43 * (5.6348 - math.log(wmr - 20.0)), 0.0)
    else:
        pr = dmc0
    return max(pr + rk, 0.0)


def dc_next(dc0: float, t: float, rain: float, month: int) -> float:
    t = max(t, -2.8)
    pe = max((0.36 * (t + 2.8) + DC_DAY_FACTOR[month - 1]) / 2.0, 0.0)
    if rain > 2.8:
        rw = 0.83 * rain - 1.27
        smi = 800.0 * math.exp(-dc0 / 400.0)
        dr = max(dc0 - 400.0 * math.log(1.0 + 3.937 * rw / smi), 0.0)
    else:
        dr = dc0
    return dr + pe


def isi_calc(ffmc: float, w: float) -> float:
    fm = 147.2 * (101.0 - ffmc) / (59.5 + ffmc)
    sf = 19.115 * math.exp(-0.1386 * fm) * (1.0 + fm**5.31 / 4.93e7)
    return sf * math.exp(0.05039 * w)


def bui_calc(dmc: float, dc: float) -> float:
    if dmc == 0 and dc == 0:
        return 0.0
    if dmc <= 0.4 * dc:
        bui = 0.8 * dmc * dc / (dmc + 0.4 * dc)
    else:
        bui = dmc - (1.0 - 0.8 * dc / (dmc + 0.4 * dc)) * (0.92 + (0.0114 * dmc) ** 1.7)
    return max(bui, 0.0)


def fwi_calc(isi: float, bui: float) -> float:
    if bui <= 80.0:
        bb = 0.1 * isi * (0.626 * bui**0.809 + 2.0)
    else:
        bb = 0.1 * isi * (1000.0 / (25.0 + 108.64 * math.exp(-0.023 * bui)))
    if bb <= 1.0:
        return bb
    return math.exp(2.72 * (0.434 * math.log(bb)) ** 0.647)


@dataclass
class FWIState:
    ffmc: float = FFMC0
    dmc: float = DMC0
    dc: float = DC0


def step(state: FWIState, t: float, rh: float, w: float, rain: float, month: int) -> dict:
    """Advance the moisture codes by one day and return all six FWI components."""
    state.ffmc = ffmc_next(state.ffmc, t, rh, w, rain)
    state.dmc = dmc_next(state.dmc, t, rh, rain, month)
    state.dc = dc_next(state.dc, t, rain, month)
    isi = isi_calc(state.ffmc, w)
    bui = bui_calc(state.dmc, state.dc)
    return {
        "ffmc": state.ffmc, "dmc": state.dmc, "dc": state.dc,
        "isi": isi, "bui": bui, "fwi": fwi_calc(isi, bui),
    }


def run_series(days: list[dict]) -> list[dict]:
    """days: [{date, temp, rh, wind, rain}, ...] in date order. Returns the same list with FWI codes."""
    s = FWIState()
    out = []
    for d in days:
        codes = step(s, d["temp"], d["rh"], d["wind"], d["rain"], d["date"].month)
        out.append({**d, **codes})
    return out
