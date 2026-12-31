import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from scipy.special import ndtr
from ..neural.sampling import SEEDS, plan
from ..weather import wx


def summary_inputs(x, z):
    mask = z[:, :, 7]
    n = mask.sum(1)
    means = (z[:, :, :7] * mask[:, :, None]).sum(1) / np.maximum(n[:, None], 1)
    return np.c_[x[:, :6], means, n, ((z[:, :, 6] < 0.0001) * mask).sum(1)]


def glm():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=400))


def binary(f, lead):
    return np.c_[f, lead, (lead - 10) ** 2]


def weather_inputs(t, x):
    v = np.empty((len(t), 10), dtype="f")
    for (y, d), g in t.groupby(["year", "day"]):
        v[g.index] = wx(g, y, d)
    return np.column_stack([x, t.day, v]).astype("f")


def fit_weather(t, x, end):
    train = t.year <= end
    y = (t.doy - t.prior).values[train]
    event = (t.doy - t.day).between(7, 13)[train]
    day = t.day[train]
    r = make_pipeline(StandardScaler(), Ridge(alpha=250)).fit(x[train], y)
    classifier = glm().fit(binary(x[train], (t.prior - t.day).values[train]), event)
    return (
        np.sqrt(np.mean(y**2)),
        event.groupby(day).mean(),
        r,
        np.sqrt(np.mean((r.predict(x[train]) - y) ** 2)),
        classifier,
    )


def weather_forecast(out, x, fit):
    prior_sd, rates, r, sd, model = fit
    out["prior_sd"] = prior_sd
    out["calendar"] = out.day.map(rates)
    out["weather"] = out.prior + r.predict(x)
    out["weather_sd"] = sd
    out["wxLogit"] = model.predict_proba(binary(x, out.prior - out.day))[:, 1]


def fit_regressions(data, end, classification=True):
    t, x, ok, origin, z = data
    ids = np.flatnonzero((t.year <= end) & ok[0])
    dates = (t.doy - t.prior).to_numpy()
    event = (t.doy - t.day).between(7, 13).to_numpy()
    lead = (t.prior - t.day).to_numpy()
    params = dict(
        max_iter=95,
        max_leaf_nodes=12,
        learning_rate=0.065,
        min_samples_leaf=45,
        l2_regularization=6.0,
        early_stopping=False,
        random_state=31,
    )
    fits = []
    for seed in SEEDS:
        ii, kk = plan(ok, ids, seed)
        i = ii.numpy().ravel()
        k = kk.numpy().ravel()
        f = summary_inputs(x[i], z[k, i].numpy())
        shift = origin[k, i].numpy()
        y = dates[i] - shift
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=250 * len(i) / len(ids))).fit(f, y)
        tree = HistGradientBoostingRegressor(**params).fit(f, y)
        fit = {"anchor": (None, np.mean(y**2))}
        for name, model in [("augRidge", ridge), ("augTree", tree)]:
            fit[name] = (model, np.mean((y - model.predict(f)) ** 2))
        if classification:
            feature = binary(f, lead[i] + shift)
            fit["logit"] = glm().fit(feature, event[i])
            fit["directTree"] = HistGradientBoostingClassifier(**params).fit(feature, event[i])
        fits.append(fit)
    return fits


def regression_forecast(out, x, encoded, fits, classification=False, raw=False):
    ok, origin, z = encoded
    f = summary_inputs(x, z)
    for name in ("anchor", "augRidge", "augTree"):
        models, errors = zip(*(fit[name] for fit in fits))
        predictions = [model.predict(f) if model is not None else 0 for model in models]
        if raw:
            shift = np.mean([np.where(ok, origin + a, 0) for a in predictions], axis=0)
        else:
            shift = np.where(ok, origin + np.mean(predictions, axis=0), 0)
        out[name] = out.prior + shift
        out[name + "_sd"] = np.where(ok, np.sqrt(np.mean(errors)), out.prior_sd)
    if classification:
        v = out.day - out.prior
        fallback = ndtr((v + 13.5) / out.prior_sd) - ndtr((v + 6.5) / out.prior_sd)
        feature = binary(f, out.anchor - out.day)
        for name in ("logit", "directTree"):
            probabilities = [fit[name].predict_proba(feature)[:, 1] for fit in fits]
            out[name] = np.where(ok, np.mean(probabilities, 0), fallback)
