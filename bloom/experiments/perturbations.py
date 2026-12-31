import numpy as np
import pandas as pd
from scipy.special import ndtr

from ..context import center, context, retrieve
from ..neural.inference import forecast
from ..observations import cohort, DATES, histbase, query
from ..thermal import sight, thermal
from ..controls.seasonal import physical_controls
from .common import result, write


def reports(year):
    t, c, h = cohort(year)
    frames = []
    views = []
    for day in DATES:
        d = t.assign(day=day, scenario="main")
        visible = c[c.doy <= day - 2]
        ref = histbase(visible, h)[0] if len(visible) else None
        unaltered = retrieve(t, c, h, day)
        bags = [unaltered, retrieve(t, c, h, day, exclude=True)]
        for delay in (5, 7):
            delayed = retrieve(t, c, h, day, delay=delay)
            assert (delayed[..., 3][delayed[..., 7] > 0] * 15 >= delay - 1.0e-5).all()
            bags.append(delayed)
        for draw in range(20):
            shuffled = visible.copy()
            shuffled["doy"] = np.random.default_rng(
                12340 + 10000 * year + day * 30 + draw
            ).permutation(visible.doy.values)
            perm = context(t, shuffled, ref, t.prior.values, day)
            assert np.array_equal(sight(d, unaltered), sight(d, perm))
            bags.append(perm)
        frames.append(d)
        views.append(np.stack(bags))
    return pd.concat(frames, ignore_index=True), np.concatenate(views, axis=1)


def perturbations(weights, path):
    physical = physical_controls()
    frames = []
    for year in range(2014, 2027):
        end = min(year - 1, 2022)
        d, b = reports(year)
        out = result(d)
        x = query(d)
        normal = center(thermal(d, b[0], climate=True))
        for label, branch, enc in [
            ("sight", "sight", center(sight(d, b[0]))),
            ("climate", "climate", normal),
            ("replace", "heat", normal),
            ("stamp", "raw", center(b[0])),
        ]:
            forecast(out, x, enc, weights, branch, end, "css", label)
        adjusted = thermal(d, b)
        all_rows = pd.concat([result(d)] * len(b), ignore_index=True)
        forecast(
            all_rows,
            np.tile(x, (len(b), 1)),
            center(np.vstack(adjusted)),
            weights,
            "heat",
            end,
            "css",
        )
        means = all_rows.css.to_numpy().reshape(len(b), -1)
        scales = all_rows.css_sd.to_numpy().reshape(len(b), -1)
        for j, name in enumerate(["css", "noself", "lag5", "lag7"]):
            out[name] = means[j]
            out[name + "_sd"] = scales[j]
        # The permutation control averages losses, not predicted probabilities.
        delta = d.day.to_numpy() - means[4:].round(7)
        sigma = scales[4:].round(7)
        p = ndtr((delta + 13.5) / sigma) - ndtr((delta + 6.5) / sigma)
        out["permuted"] = np.mean((p - (d.doy - d.day).between(7, 13).to_numpy()) ** 2, axis=0)
        tr = physical[physical.year <= end]
        current = physical[physical.year == year]
        columns = ["sid", "year", "day", "doy"]
        assert np.array_equal(d[columns], current[columns])
        for name in ("gdd", "pf6", "pf_seen"):
            out[name] = current[name].values
            out[name + "_sd"] = np.sqrt(((tr[name] - tr.doy) ** 2).mean())
        frames.append(out)
    write(pd.concat(frames, ignore_index=True), path / "inputs.csv.gz")
