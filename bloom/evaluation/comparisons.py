import numpy as np
from .metrics import (
    NAMES,
    METHODS,
    REGRESSIONS,
    NEURAL,
    RATES,
    by_period,
    select,
    save,
    events,
    metrics,
    leave_one_out,
)


def temperature(path, complete, raw):
    rows = []
    for model in METHODS:
        a = metrics(raw, model)
        b = metrics(complete, model)
        x, y = a.mean(), b.mean()
        rows.append(
            [
                NAMES[model],
                1000 * x.brier,
                1000 * y.brier,
                100 * (1 - y.brier / x.brier),
                x.mae,
                y.mae,
                (a.brier > b.brier).sum(),
            ]
        )
    save(
        path, "temperature", "Method BS_raw BS_heat Reduction_pct MAE_raw MAE_heat Years_won", rows
    )


def local(path, data):
    rows = []
    for k, d in by_period(data):
        for m in ("sight", "stamp", "climate", "css"):
            z = events(d, m)
            z["error"] = d[m] - d.doy
            means = z.groupby(["year", "day"])[["p", "y", "error"]].transform("mean")
            u = z.p - means.p
            v = z.y - means.y
            a = z.error - means.error
            est = z.assign(
                common=(means.p - means.y) ** 2,
                spatial=(u - v) ** 2,
                variance=u * u,
                covariance=u * v,
                truth=v * v,
                mae=a.abs(),
            )
            values = est.groupby("year").mean().mean()
            gain = values.truth - values.spatial
            assert np.isclose(values.common + values.spatial, values.brier)
            corr = values.covariance / np.sqrt(values.variance * values.truth)
            rows.append(
                [
                    k,
                    NAMES[m] if m != "css" else "Current heat",
                    corr,
                    1000 * values.common,
                    1000 * values.spatial,
                    1000 * gain,
                    values.mae,
                ]
            )
    save(path, "local", "Period Inputs Corr Common Within Local_gain Centered_MAE", rows)


def changes(path, d):
    changes = [
        ("sight", "Presence only"),
        ("stamp", "No heat adjustment"),
        ("climate", "Normals throughout"),
        ("replace", "Normals at inference"),
        ("permuted", "Permuted dates"),
        ("noself", "Remove local report"),
        ("lag5", "Five-day delay"),
        ("lag7", "Seven-day delay"),
    ]
    annual = {}
    rows = []
    for m, label in changes + [("css", "CSSDNP")]:
        loss = d.permuted if m == "permuted" else events(d, m).brier
        annual[m] = loss.groupby(d.year).mean() * 1000
    for m, label in changes:
        z = annual[m] - annual["css"]
        rows.append([label, z.loc[:2022].mean(), z.loc[2023:].mean(), z.mean(), *leave_one_out(z)])
    save(path, "perturbations", "Change Loss_dev Loss_fixed Loss_all Min_LOO Max_LOO", rows)
    rows = [
        [year, g.sid.nunique(), *[v.loc[year] for v in annual.values()]]
        for year, g in d.groupby("year")
    ]
    save(
        path,
        "seasons",
        "Year Sites Presence Dates Normals Replaced Shuffled No_local Lag5 Lag7 CSSDNP",
        rows,
    )


def retention(path, recent):
    for name, models in [("retention", NEURAL), ("regression", REGRESSIONS)]:
        rows = []
        for rate in RATES:
            d = select(recent, rate)
            for m in models:
                z = metrics(d, m).mean()
                assert np.isclose(z.inside + z.outside, z.brier)
                rows.append(
                    [
                        rate,
                        NAMES[m],
                        1000 * z.inside,
                        1000 * z.outside,
                        1000 * z.brier,
                        z.mae,
                        z.crps,
                    ]
                )
        save(path, name, "Retention Method BS_event BS_other Brier MAE CRPS", rows)
    rows = []
    for rate in RATES:
        d = select(recent[recent.day == 100], rate)
        row = [rate]
        for seed in (17, 47, 97):
            for m in ("sub", "css"):
                row.append(abs(d[m + str(seed)] - d.doy).groupby(d.year).mean().mean())
        rows.append(row)
    save(path, "seeds", "Retention Sub17 CSS17 Sub47 CSS47 Sub97 CSS97", rows)


def exclusions(path, d):
    rows = []
    for m in METHODS:
        row = [NAMES[m]]
        for radius, g in d.groupby("scenario"):
            assert len(g) == 1064
            a = abs(g[m] - g.doy).groupby(g.year)
            row.extend([a.mean().mean(), a.quantile(0.9).mean()])
        rows.append(row)
    save(path, "exclusions", "Method MAE50 P90_50 MAE100 P90_100 MAE150 P90_150", rows)
