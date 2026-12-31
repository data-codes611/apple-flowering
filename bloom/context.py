import numpy as np
from .observations import dists, histbase


def context(t, visible, mu, ref, day, exclude=False):
    # Only positive reports. Do not construct the list of sites that will report later.
    n = len(t)
    bag = np.zeros((n, 12, 8), np.float32)
    if len(visible) == 0:
        return bag
    d = dists(t, visible)
    same = t.sid.values[:, None] == visible.sid.values
    if exclude:
        d[same] = 1e6
    val = visible.doy.values
    diff = val - mu
    age = day - val
    valid = d < 1e5
    k = min(12, len(visible))
    j = np.argsort(d, axis=1, kind="stable")[:, :k]
    pick = lambda name: (visible[name].to_numpy()[j] - t[name].to_numpy()[:, None])
    feat = [
        pick("x") / 120,
        pick("y") / 120,
        pick("h") / 300,
        age[j] / 15,
        diff[j] / 10,
        (mu[j] - ref[:, None]) / 10,
        np.log1p(np.take_along_axis(d, j, axis=1)) / 5,
        np.ones((n, k)),
    ]
    bag[:, :k] = np.stack(feat, axis=-1) * np.take_along_axis(valid, j, axis=1)[:, :, None]
    return bag


def retrieve(t, c, history, day, delay=2, mask=None, exclude=False):
    v = c[c.doy <= day - delay]
    if mask is not None:
        v = v[mask[v.sid]]
    assert v.empty or v.doy.max() <= day - delay
    ref = histbase(v, history)[0] if len(v) else None
    return context(t, v, ref, t.prior.values, day, exclude)


def center(bags):
    mask = bags[..., 7]
    weights = mask * np.exp(-np.expm1(bags[..., 6] * 5) / 40)
    shift = (weights * bags[..., 4]).sum(-1) / np.maximum(weights.sum(-1), 1.0e-25)
    z = bags.copy()
    z[..., 4] -= shift[..., None] * mask
    return mask.sum(-1) > 0, (shift * 10).astype("f"), z
