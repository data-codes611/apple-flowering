from functools import lru_cache
import numpy as np
import pandas as pd
from .observations import dists, load, stations


@lru_cache(None)
def meteo():
    z = load("weather", "temperature")
    z.date = pd.to_datetime(z.date, format="%Y%m%d")
    return z.pivot(index="date", columns="sid", values="temp"), stations("weather")


@lru_cache(None)
def meter(year):
    t, m = meteo()
    idx = pd.date_range(f"{year-1}-11-01", f"{year}-04-30")
    idx = idx[~((idx.month == 2) & (idx.day == 29))]
    v = t.reindex(idx)
    return v, m.loc[v.columns]


def wx(t, year, day):
    v, m = meter(year)
    # strictly through day - 2. Do not use future values for filling.
    v = v.iloc[: 61 + day - 2]
    keep = v.notna().mean().values >= 0.95
    v = v.iloc[:, keep].to_numpy()
    m = m.iloc[keep]
    assert len(m) >= 15
    dist = dists(t, m)
    dz = t.h.values[:, None] - m.h.values
    cost = np.sqrt(dist**2 + (dz * 0.12) ** 2)
    j = np.argsort(cost, axis=1)[:, :4]
    weights = 1 / (np.take_along_axis(cost, j, axis=1) + 8) ** 2
    vals = v.T[j] - 0.006 * np.take_along_axis(dz, j, axis=1)[:, :, None]
    weights = weights[:, :, None] * np.isfinite(vals)
    a = (np.nan_to_num(vals) * weights).sum(1) / np.maximum(weights.sum(1), 1.0e-8)
    assert (weights.sum(1) > 0).all()
    jan = a[:, 61:]
    return np.column_stack(
        [np.maximum(jan - k, 0).sum(1) for k in (0, 5, 10)]
        + [
            np.maximum(jan[:, 59:] - 5, 0).sum(1),
            (a[:, :92] < 7).sum(1),
            a[:, :61].mean(1),
            a[:, 61:120].mean(1),
            jan[:, -7:].mean(1),
            jan[:, -21:].mean(1),
            dist.min(1),
        ]
    )


def daily(t, y, stop):
    # Use only weather through stop. For archived reference seasons stop is 160.
    days = pd.date_range(f"{y}-01-01", f"{y}-06-30")
    days = days[~((days.month == 2) & (days.day == 29))][:stop]
    all_t, m = meteo()
    v = all_t.reindex(days)
    keep = v.notna().mean() >= 0.95
    v = v.loc[:, keep]
    m = m.loc[v.columns]
    dis = dists(t, m)
    dz = t.h.values[:, None] - m.h.values
    cost = np.hypot(dis, dz * 0.12)
    j = np.argsort(cost, axis=1)[:, :4]
    w = 1 / (np.take_along_axis(cost, j, axis=1) + 8) ** 2
    a = v.to_numpy().T[j] - 0.006 * np.take_along_axis(dz, j, axis=1)[:, :, None]
    weights = w[:, :, None] * np.isfinite(a)
    assert (weights.sum(1) > 0).all()
    val = (weights * np.nan_to_num(a)).sum(1) / weights.sum(1)
    return np.maximum(val - 5, 0)
