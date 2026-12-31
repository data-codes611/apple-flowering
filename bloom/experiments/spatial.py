import numpy as np
import pandas as pd

from ..observations import cohort, histbase, query
from ..context import center, context
from ..thermal import thermal
from ..neural.training import CORE
from ..neural.inference import forecast
from ..controls.seasonal import posterior, scales
from ..controls.regression import regression_forecast
from .common import cases, mask, result, write


def outage(t, c, ref, radius):
    z = np.zeros((len(t), 12, 8), dtype="f")
    for cell, idx in t.groupby([np.floor(t.x / 70), np.floor(t.y / 90)]).indices.items():
        origin = np.array([(cell[0] + 0.5) * 70, (cell[1] + 0.5) * 90])
        keep = np.linalg.norm(c[["x", "y"]].values - origin, axis=1) >= radius
        z[idx] = context(t.iloc[idx], c[keep], ref[keep], t.prior.values[idx], 100)
    return z


def stress(weights, fits, fallback, path):
    for task in ["exclusions", "draws"]:
        frames = []
        bags = []
        for y in range(2023, 2027):
            t, c, h = cohort(y)
            c = c[c.doy <= 98]
            if task == "exclusions":
                ref = histbase(c, h)[0]
                for radius in (50, 100, 150):
                    frames.append(t.assign(day=100, scenario=radius))
                    bags.append(outage(t, c, ref, radius))
            else:
                for draw in range(101, 131):
                    keep = mask(10, draw)
                    visible = c[keep[c.sid]]
                    shift = posterior(t, h[keep[h.sid]], visible, y, 2023, 98, *scales(2023))[1]
                    frames.append(t.assign(day=100, scenario=draw, bayes=t.prior + shift))
                    ref = histbase(visible, h)[0] if len(visible) else None
                    bags.append(context(t, visible, ref, t.prior.values, 100))
        d = pd.concat(frames, ignore_index=True)
        encoded = center(thermal(d, np.vstack(bags)))
        x = query(d)
        out = result(d)
        if task == "draws":
            out["bayes"] = d.bayes
        out["prior_sd"] = fallback
        regression_forecast(out, x, encoded, fits)
        for mode in CORE:
            forecast(out, x, encoded, weights, "heat", 2022, mode)
        write(out, path / (task + ".csv.gz"))


def holdout(weights, path):
    frames = []
    seen = set()
    for fold in range(4):
        d, x, b = cases(range(2023, 2027), days=(100,), fold=fold)
        assert (d.n_prior == 0).all() and not seen.intersection(d.sid)
        seen.update(d.sid)
        encoded = center(thermal(d, b, fold))
        out = result(d)
        out["fold"] = fold
        for mode in CORE:
            forecast(out, x, encoded, weights, fold, 2022, mode)
        frames.append(out)
    assert sum(map(len, frames)) == 1064
    write(pd.concat(frames, ignore_index=True), path / "holdout.csv.gz")
