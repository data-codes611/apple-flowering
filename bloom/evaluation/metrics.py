import numpy as np
import pandas as pd
from scipy.special import ndtr

NAMES = dict(
    anchor="Direct shift",
    augRidge="Ridge",
    augTree="Boosted trees",
    full="Full training",
    sub="Subset training",
    css="CSSDNP",
    prior="Historical onset",
    weather="Weather ridge",
    calendar="Event frequency",
    wxLogit="Weather logit",
    logit="Event logit",
    directTree="Event trees",
    ccss="Censored CSSDNP",
    cfull="Censored full",
    csub="Censored subset",
    oldkl="Censored labels",
    bayes="Shift posterior",
    gdd="Heat threshold",
    pf_seen="Reports only",
    pf6="Reports and nonreports",
    stamp="Observed dates",
    sight="Report presence",
    climate="Climate normals",
)
REGRESSIONS = ["anchor", "augRidge", "augTree"]
NEURAL = ["full", "sub", "css"]
METHODS = REGRESSIONS + NEURAL
RATES = (100, 50, 25, 10)
PERIODS = {"2014–22": (2014, 2022), "2023–26": (2023, 2026), "2014–26": (2014, 2026)}


def by_period(d):
    for label, (first, last) in PERIODS.items():
        yield label, d[d.year.between(first, last)]


def select(d, rate):
    return d[d.scenario.eq("main") if rate == 100 else d.scenario.str.startswith(f"keep{rate}_")]


def save(path, name, columns, rows):
    frame = pd.DataFrame(rows, columns=columns.split())
    assert not frame.isna().any().any() and np.isfinite(frame.select_dtypes("number")).all().all()
    frame.to_csv(path / (name + ".csv"), index=False, float_format="%.12g")
    print(name, len(frame), flush=True)


def probability(d, model, lead=7):
    if model + "_sd" not in d:
        return d[model]
    v = d.day - d[model] + lead
    s = d[model + "_sd"]
    assert s.gt(0).all()
    return ndtr((v + 6.5) / s) - ndtr((v - 0.5) / s)


def events(d, m):
    p = probability(d, m)
    assert p.between(0, 1).all()
    y = (d.doy - d.day).between(7, 13).astype(int)
    logloss = -np.log(np.maximum(1.0e-12, np.where(y, p, 1 - p)))
    return pd.DataFrame(dict(year=d.year, day=d.day, brier=(p - y) ** 2, logloss=logloss, p=p, y=y))


def metrics(d, m):
    frame = events(d, m)
    e = d[m] - d.doy
    s = d[m + "_sd"]
    z = e.abs() / s
    frame["mae"] = e.abs()
    frame["crps"] = s * (
        z * (2 * ndtr(z) - 1) + 2 * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi)
    )
    frame["inside"] = frame.brier * frame.y
    frame["outside"] = frame.brier * (1 - frame.y)
    return frame.groupby("year").mean()


def scores(d, m):
    v = metrics(d, m).mean()
    return [v.brier * 1000, v.logloss * 1000, v.mae, v.crps]


def leave_one_out(a):
    reduced = (a.sum() - a) / (len(a) - 1)
    return reduced.min(), reduced.max()
