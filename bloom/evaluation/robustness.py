from itertools import product
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from .metrics import (
    NAMES,
    METHODS,
    NEURAL,
    RATES,
    by_period,
    select,
    save,
    events,
    scores,
    leave_one_out,
)


def calibration(path, complete):
    models = "calendar prior weather wxLogit anchor augRidge augTree logit directTree full sub css cfull csub oldkl ccss".split()
    raw = []
    calibrated = []
    for m in models:
        z = events(complete, m)
        row = [NAMES[m]]
        for _, g in by_period(z):
            average = g.groupby("year").mean().mean()
            row.extend([average.brier * 1000, average.logloss * 1000])
        raw.append(row)
        dev = z.year <= 2022
        x = logit(np.clip(z.p.to_numpy(), 1.0e-6, 1 - 1.0e-6))[:, None]
        wt = 1 / z[dev].groupby("year").year.transform("size")
        model = LogisticRegression(C=1.0, tol=1.0e-9).fit(
            x[dev], z.y[dev], sample_weight=wt / wt.mean()
        )
        u = z[~dev].copy()
        u["adjusted"] = (u.y - model.predict_proba(x[~dev])[:, 1]) ** 2
        v = u.groupby("year").mean().mean()
        calibrated.append(
            [
                NAMES[m],
                model.intercept_[0],
                model.coef_[0, 0],
                1000 * v.brier,
                1000 * v.adjusted,
                1000 * (v.adjusted - v.brier),
            ]
        )
    save(path, "probability", "Model dev_Brier dev_Log test_Brier test_Log all_Brier all_Log", raw)
    save(path, "calibration", "Method Intercept Slope BS_fixed BS_adjusted Difference", calibrated)


def paired(path, weekly):
    rows = []
    for label, g in by_period(weekly):
        for rate in RATES:
            d = select(g, rate)
            a = events(d, "css").groupby("year").brier.mean()
            b = events(d, "sub").groupby("year").brier.mean()
            z = (a - b).to_numpy()
            signs = np.array(list(product((-1, 1), repeat=len(z))))
            p = (abs(signs @ z) >= abs(z.sum()) - 1.0e-12).mean()
            rows.append(
                [label, rate, 1000 * z.mean(), (z < 0).sum(), *leave_one_out(z * 1000), 100 * p]
            )
    save(path, "paired", "Period Retention BS_diff Wins Min_LOO Max_LOO Flip_pct", rows)


def alternatives(path, inputs, recent):
    rows = []
    for label, d in by_period(inputs):
        for m in ["gdd", "pf_seen", "pf6", "css"]:
            rows.append([label, NAMES[m], *scores(d, m)])
    save(path, "alternatives", "Period Method Brier Log_loss MAE CRPS", rows)
    rows = []
    for day, label in [
        (86, "27 Mar"),
        (93, "3 Apr"),
        (100, "10 Apr"),
        (107, "17 Apr"),
        (114, "24 Apr"),
    ]:
        d = recent[(recent.day == day) & (recent.scenario == "main")]
        assert len(d) == 1064
        for m in NEURAL:
            rows.append([label, NAMES[m], *scores(d, m)])
    save(path, "issues", "Issue Method Brier Log_loss MAE CRPS", rows)


def transfer(path, draws, holdout, annual):
    rows = []
    assert draws.scenario.nunique() == 30 and len(draws) == 31920
    for m in METHODS + ["bayes"]:
        g = abs(draws[m] - draws.doy).groupby([draws.scenario, draws.year])
        a = g.mean().groupby(level=0).mean()
        tail = g.quantile(0.9).groupby(level=0).mean().mean()
        rows.append([NAMES[m], a.mean(), a.std(), *np.quantile(a, [0.1, 0.5, 0.9]), tail])
    save(path, "sampling", "Method Mean_MAE SD_MAE Q10_MAE Median_MAE Q90_MAE Mean_P90AE", rows)
    rows = []
    for fold, d in holdout.groupby("fold"):
        for m in NEURAL:
            rows.append([fold, len(d), NAMES[m], *scores(d, m)])
    save(path, "spatial", "Fold Station_years Method Brier Log_loss MAE CRPS", rows)
    rows = []
    for code, label in [(311, "Early"), (313, "Late")]:
        d = annual[annual.kind == code]
        for m in ["prior", "weather", *METHODS, "ccss"]:
            rows.append([label, len(d) // 5, NAMES[m], *scores(d, m)])
    save(path, "ripening", "Group Records Method Brier Log_loss MAE CRPS", rows)


def selection(path, complete):
    rows = []
    q = complete[complete.day == 100]
    for m in ["prior", "weather", *METHODS]:
        row = [NAMES[m]]
        for d in (q[q.year <= 2022], q[q.year > 2022]):
            for subset in [d, d[d.doy > 100], d[d.doy >= 107]]:
                row.append(abs(subset[m] - subset.doy).groupby(subset.year).mean().mean())
        rows.append(row)
    save(path, "selection", "Method dev_all dev_later dev_week test_all test_later test_week", rows)
