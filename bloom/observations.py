from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

# DWD Climate Data Center, CC BY 4.0. Quality byte 1, first flowering (phase 5).
DATA = Path(__file__).resolve().parents[1] / "data"
DATES = (86, 93, 100, 107, 114)
ENDS = range(2013, 2023)


def load(group, table):
    return pd.read_csv(
        DATA / group / (table + ".csv.gz"), comment="#", float_precision="round_trip"
    )


def stations(group):
    frame = load(group, "stations").set_index("sid" if group == "phenology" else "id")
    assert frame.index.is_unique
    frame["x"] = (frame.lon - 10) * 71
    frame["y"] = (frame.lat - 51) * 111
    return frame


meta = stations("phenology")
meta["fold"] = (
    np.floor((meta.lon - 5) / 1.3).astype(int) + 2 * np.floor((meta.lat - 47) / 0.85).astype(int)
) % 4


def onsets(table):
    d = load("phenology", table)
    dt = pd.to_datetime(d.date, format="%Y%m%d")
    assert (dt.dt.year == d.year).all()
    assert (dt.dt.dayofyear - (dt.dt.is_leap_year & (dt.dt.month > 2)).astype(int) == d.doy).all()
    assert not d.duplicated(["sid", "year", "kind"]).any()
    return d


immediate = onsets("onset")
pair = immediate.pivot(index=["sid", "year"], columns="kind", values="doy").dropna()
assert len(pair) == 6270 and (pair[310] <= pair[330]).sum() == 323
located = immediate.join(meta, on="sid", how="inner", validate="m:1")
A = located[located.kind == 310]
C = located[located.kind == 330]
annual = onsets("annual").join(meta, on="sid", how="inner", validate="m:1")
assert annual.sid.nunique() == 957 and not annual.sid.isin(immediate.sid).any()
assert annual.groupby("kind").size().to_dict() == {311: 5888, 313: 6839}
assert all(d.h.between(-100, 3000).all() for d in (A, C, annual))


def seasons(end):
    return range(end + 1, 2027 if end == 2022 else end + 2)


def dists(t, g):
    return cdist(t[["x", "y"]], g[["x", "y"]])


def histbase(t, h):
    # Station medians shrunk towards elevation-sensitive historical neighbours.
    g = h.groupby("sid").agg(
        mu=("doy", "median"),
        n=("year", "size"),
        x=("x", "first"),
        y=("y", "first"),
        h=("h", "first"),
    )
    dist = dists(t, g)
    w = np.exp(-dist / 60 - np.abs(t.h.to_numpy()[:, None] - g.h.to_numpy()) / 180)
    local = (w @ g.mu.to_numpy()) / w.sum(1)
    n = t.sid.map(g.n).fillna(0).to_numpy()
    obs = t.sid.map(g.mu).fillna(0).to_numpy()
    return (n * obs + 3 * local) / (n + 3), n, np.where(n > 0, obs, local)


def cohort(year, fold=-1, external=False):
    cut = min(year, 2023)
    history = A[(A.year < cut) & (A.fold != fold)]
    previous = C[C.year < cut]
    source = annual if external else A
    target = source[source.year == year].sort_values(["kind", "sid"]).copy()
    if fold >= 0:
        target = target[target.fold == fold] if year >= 2023 else target[target.fold != fold]
    assert (
        history.year.max() < year
        and previous.year.max() < year
        and not target.duplicated(["kind", "sid"]).any()
    )
    target["prior"], target["n_prior"], target["station"] = histbase(target, history)
    reports = C[C.year == year].sort_values("sid")
    return target.reset_index(drop=True), reports, previous


def query(t):
    return np.column_stack([t.x, t.y, t.h, t.prior, t.n_prior, t.station - t.prior]).astype("f")
