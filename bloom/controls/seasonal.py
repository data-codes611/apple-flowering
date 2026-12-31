from functools import lru_cache
import numpy as np
from scipy.special import ndtr, softmax
from ..weather import daily
from ..observations import C, histbase, dists, cohort, DATES
import pandas as pd


@lru_cache(None)
def scales(y):
    ch = C[C.year < y].copy()
    dy = ch.doy - ch.groupby("sid").doy.transform("mean")
    yr = dy.groupby(ch.year).mean()
    eps = dy - ch.year.map(yr)
    return np.sqrt(np.mean(eps**2)), yr.std()


def posterior(t, ch, event, y, yr, cut, scale, prior_sd=7):
    # Fixed roster based strictly on prior seasons. No current-season exposure denominator.
    ref = (
        ch[ch.year >= yr - 3]
        .groupby("sid", as_index=False)
        .agg(n=("doy", "size"), x=("x", "first"), y=("y", "first"), h=("h", "first"))
    )
    baseline = histbase(ref, ch)[0]
    p = (1 + ref.n.values) / 5
    obs = ref.sid.map(event.set_index("sid").doy).to_numpy()
    seen = np.isfinite(obs)
    assert np.all(obs[seen] <= cut)
    dist = dists(t, ref)
    w = np.exp(-0.5 * ((dist / 95) ** 2 + ((t.h.values[:, None] - ref.h.values) / 330) ** 2))
    grid = np.arange(-28, 29, dtype=float)
    prior = -0.5 * (grid / prior_sd) ** 2
    ll = -0.5 * ((obs[seen, None] - baseline[seen, None] - grid) / scale) ** 2
    missing = np.log1p(-p[~seen, None] * ndtr((cut + 0.5 - baseline[~seen, None] - grid) / scale))
    lp = prior + w[:, seen] @ ll
    q0 = softmax(lp, axis=1)
    q = softmax(lp + w[:, ~seen] @ missing, axis=1)
    assert np.max(abs(q.sum(1) - 1)) < 1e-10
    return q0 @ grid, q @ grid, np.sqrt(np.maximum(0, q @ (grid * grid) - (q @ grid) ** 2))


def physical_controls():
    frames = []
    for y in range(2012, 2027):
        t, c, ch = cohort(y)
        yr = min(y, 2023)
        ref = np.mean([daily(t, prev, 160) for prev in range(2007, yr)], axis=0)
        threshold = ref.cumsum(1)[np.arange(len(t)), np.rint(t.prior.values).astype(int) - 1]
        for d in DATES:
            w = ref.copy()
            w[:, : d - 2] = daily(t, y, d - 2)
            gdd = (w.cumsum(1) < threshold[:, None]).sum(1) + 1
            row = t[["year", "sid", "doy", "prior"]].copy()
            row["day"] = d
            row["gdd"] = np.minimum(gdd, 160)
            ev = c[c.doy <= d - 2]
            no, mu, _ = posterior(t, ch, ev, y, yr, d - 2, 6)
            row["pf6"] = t.prior + mu
            row["pf_seen"] = t.prior + no
            frames.append(row)
    return pd.concat(frames, ignore_index=True).round(6)
