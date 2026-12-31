import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from ..observations import cohort, query, histbase, DATES
from ..context import context, center
from ..thermal import thermal, sight

SEEDS = (17, 47, 97)


def views():
    patterns = [(100, 0)] + [(p, i) for p in (10, 25, 50, 75) for i in range(4)]
    masks = [
        np.random.default_rng(46000 + 100 * p + i).random(30000) < p / 100 for p, i in patterns
    ]
    frames = []
    bags = []
    for year in range(2012, 2023):
        # The training features were constructed with two BLAS threads.
        # The near-zero historical residual affects histogram binning.
        with threadpool_limits(limits=2, user_api="blas"):
            t, c, ch = cohort(year)
        for day in DATES:
            vis = c[c.doy <= day - 2]
            mu = histbase(vis, ch)[0] if len(vis) else np.zeros(0)
            frames.append(t.assign(day=day))
            subsets = []
            for mask in masks:
                active = mask[vis.sid]
                subsets.append(context(t, vis[active], mu[active], t.prior.values, day))
            bags.append(np.stack(subsets))
    rows = pd.concat(frames, ignore_index=True)
    assert len(rows) == 18565 and rows.year.max() == 2022
    return rows, np.concatenate(bags, axis=1)


def pool(rows, bags, branch="heat", fold=-1):
    t = rows
    if fold >= 0:
        # Keep the full row index so paired random draws refer to the same queries.
        t = rows.copy()
        train = t.fold != fold
        subset = pd.concat(
            [part for y in range(2012, 2023) for part in [cohort(y, fold)[0]] * len(DATES)],
            ignore_index=True,
        )
        assert np.array_equal(t.loc[train, ["year", "sid"]], subset[["year", "sid"]])
        features = ["prior", "n_prior", "station"]
        t.loc[train, features] = subset[features].values
    if branch == "sight":
        raw = sight(t, bags)
    elif branch == "raw":
        raw = bags
    else:
        assert branch in ("heat", "climate")
        raw = thermal(t, bags, fold, climate=branch == "climate")
    ok, delta, z = center(raw)
    if fold >= 0:
        change = ((rows.prior - t.prior).values / 10).astype("f")
        z[..., 5] += change[None, :, None] * z[..., 7]
    return t, query(t), ok, torch.from_numpy(delta), torch.from_numpy(z)


def plan(active, ids, seed):
    # Shared queries and raw-subset masks in all ablations. Condition on nonempty student context.
    rng = np.random.default_rng(seed + 98010)
    idx = rng.choice(ids, (300, 160))
    # View zero has four entries; views 1 to 16 have one each.
    raw = rng.integers(0, 20, idx.shape)
    alt = np.maximum(0, raw - 3)
    for k in range(150):
        bad = ~active[alt, idx]
        if not bad.any():
            break
        alt[bad] = np.maximum(0, rng.integers(0, 20, bad.sum()) - 3)
    assert active[alt, idx].all()
    return torch.from_numpy(idx), torch.from_numpy(alt)
