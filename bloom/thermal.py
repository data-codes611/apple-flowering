import numpy as np
from .observations import pair, meta
from .weather import daily


def corrections(d, fold=-1, climate=False):
    # Table indexed by query row and hypothetical cherry day. Does not read target outcomes.
    tab = np.zeros((len(d), 115), np.float32)
    d = d[["year", "sid", "prior", "day"]].reset_index(drop=True)
    for y, p in d.groupby("year"):
        yr = min(y, 2023)
        h = pair.loc[pair.index.get_level_values(1) < yr]
        if fold >= 0:
            sid = h.index.get_level_values(0)
            h = h[~sid.isin(meta.index[meta.fold == fold])]
        g = int(round((h[310] - h[330]).median()))
        v = p.drop_duplicates("sid").set_index("sid").join(meta[["x", "y", "h"]])
        aligned = v.loc[p.sid, "prior"].values
        assert np.array_equal(np.rint(aligned), np.rint(p.prior.values))
        assert np.max(abs(aligned - p.prior.values)) < 1.0e-9
        mu = np.rint(v.prior.values).astype(int)
        assert g >= 1 and min(mu) > g and max(mu) <= 160
        avg = np.mean([daily(v, j, 160) for j in range(2007, yr)], axis=0)
        budget = np.take_along_axis(avg, mu[:, None] - g + np.arange(g), axis=1).sum(1)
        assert min(budget) > 0
        for day, q in p.groupby("day"):
            cut = int(day) - 2
            cum = (avg[:, :cut] if climate else daily(v, y, cut)).cumsum(1)
            days = np.arange(1, cut + 1)
            idx = np.array([np.searchsorted(a, a + b) + 1 for a, b in zip(cum, budget)])
            extra = np.maximum(0, 1 - (cum[:, -1:] - cum) / budget[:, None]) * g
            gap = np.where(idx <= cut, idx - days, cut - days + extra)
            adj = gap - g
            assert np.max(abs(adj[:, -1])) < 1e-6
            tab[q.index, 1 : cut + 1] = adj[v.index.get_indexer(q.sid)]
    return tab


def thermal(d, b, fold=-1, climate=False):
    tab = corrections(d, fold=fold, climate=climate)
    z = b.copy()
    day = d.day.to_numpy()[:, None]
    first = np.rint(day - 15 * z[..., 3]).astype(int)
    assert first.min() > 0 and first.max() <= 114
    add = tab[np.arange(len(day))[:, None], first] * z[..., 7]
    z[..., 4] += add / 10
    z[..., 3] -= add / 15
    return z


def sight(d, b):
    z = b.copy()
    cut = ((d.day - 2 - d.prior).values[:, None] / 10).astype("f")
    z[..., 3] = z[..., 7] * (2 / 15)
    z[..., 4] = z[..., 7] * (cut - z[..., 5])
    return z
