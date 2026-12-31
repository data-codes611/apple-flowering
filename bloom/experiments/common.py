import numpy as np
import pandas as pd

from ..observations import DATES, cohort, query
from ..context import retrieve
from ..weather import wx

KEY = ["year", "sid", "day", "kind", "scenario"]


def mask(rate, draw):
    return np.random.default_rng(312 + draw).random(30000) < rate / 100


def cases(years, days=DATES, thin=False, external=False, fold=-1):
    frames = []
    queries = []
    bags = []
    designs = [("main", None)]
    if thin:
        designs.extend((f"keep{p}_{i}", mask(p, i)) for p in (10, 25, 50) for i in range(1, 6))
    for year in years:
        t, c, h = cohort(year, fold, external)
        for day in days:
            x = query(t)
            met = wx(t, year, day) if days == DATES else np.empty((len(t), 0))
            features = np.column_stack([x, np.full(len(t), day), met]).astype("f")
            for scenario, keep in designs:
                frames.append(t.assign(day=day, scenario=scenario))
                queries.append(features)
                bags.append(retrieve(t, c, h, day, mask=keep))
    d = pd.concat(frames, ignore_index=True)
    b = np.vstack(bags)
    assert not d.duplicated(KEY).any() and (b[..., 3][b[..., 7] > 0] * 15 >= 1.9999).all()
    return d, np.vstack(queries), b


def result(d):
    return d[KEY + ["doy", "prior"]].copy()


def write(out, path):
    assert not out.isna().any().any()
    assert np.isfinite(out.select_dtypes("number").values).all()
    out.to_csv(
        path,
        index=False,
        float_format="%.7f",
        compression={"method": "gzip", "mtime": 0, "compresslevel": 1},
    )
