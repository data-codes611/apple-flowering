import numpy as np
from scipy.special import ndtri
from .metrics import NEURAL, RATES, select, probability, save, by_period


def risk(p, y, cut):
    order = np.argsort(p)
    h = np.searchsorted(p[order], cut, side="right")
    miss = np.r_[0, y[order].cumsum()][h]
    fp = len(p) - h - y.sum() + miss
    return ((1 - cut) * miss + cut * fp) / len(p)


def decisions(path, annual):
    rows = []
    cut = np.linspace(0, 1, 2001)
    for code, group in annual.groupby("kind"):
        for label, d in list(by_period(group))[:2]:
            changes = []
            scores = []
            for _, x in d.groupby("year"):
                y = (x.doy - x.day).between(7, 13).to_numpy(int)
                p = probability(x, "stamp").to_numpy()
                q = probability(x, "css").to_numpy()
                changes.append(risk(p, y, cut) - risk(q, y, cut))
                scores.append(((p - y) ** 2 - (q - y) ** 2).mean())
            delta = np.mean(changes, 0)
            assert abs(2 * np.trapz(delta, cut) - np.mean(scores)) < 0.00012
            rows.extend([code, label, u, 1000 * z] for u, z in zip(cut, delta))
    save(path, "decisions", "Group Period Threshold Gain", rows)


def intervals(path, recent):
    rows = []
    rates = np.arange(1, 100)
    quantiles = ndtri(0.5 + rates / 200)
    for kept in RATES:
        d = select(recent[recent.day == 100], kept)
        for key, g in d.groupby("scenario"):
            for m in NEURAL:
                err = (g.doy - g[m]).abs().values
                width = g[m + "_sd"].values[:, None] * quantiles
                coverage = (err[:, None] <= width).mean(0)
                rows.extend(
                    [kept, key, m, r, c * 100, 2 * w]
                    for r, c, w in zip(rates, coverage, width.mean(0))
                )
    save(path, "coverage", "Retention Scenario Model Nominal Observed Width", rows)


def diagnostics(path, daily, recent, annual):
    intervals(path, recent)
    decisions(path, annual)
    rows = []
    for lead in range(1, 22):
        y = (daily.doy - daily.day).between(lead, lead + 6)
        p = probability(daily, "stamp", lead)
        q = probability(daily, "css", lead)
        z = daily[["year", "day"]].assign(
            observed=y, predicted=q, gain=1000 * ((p - y) ** 2 - (q - y) ** 2)
        )
        for (year, day), record in z.groupby(["year", "day"]).mean().iterrows():
            rows.append([year, day, lead, record.observed, record.predicted, record.gain])
    save(path, "windows", "Year Issue Lead Observed Forecast Gain", rows)
