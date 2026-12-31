import copy
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from .losses import censored_loss, ckl, kl
from .process import LocalNP
from .sampling import plan, pool, SEEDS
from ..observations import ENDS

CORE = ("full", "sub", "css")
CENSORED = ("cfull", "csub", "oldkl", "ccss")


def fit(data, end, seed, mode, fold=-1):
    t, x, ok, anchor, z = data
    tr = (t.year <= end) & (t.fold != fold)
    ids = np.flatnonzero(tr & ok[0])
    sc = StandardScaler().fit(x[ids])
    q = torch.tensor(sc.transform(x), dtype=torch.float32)
    y = torch.tensor((t.doy - t.prior).values / 9, dtype=torch.float32)
    left = torch.tensor((t.day + 6.5 - t.prior).values / 9, dtype=torch.float32)
    fallback = float(np.sqrt(np.mean((t.doy[tr] - t.prior[tr]) ** 2)))
    torch.manual_seed(seed)
    net = LocalNP()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.01, foreach=True)
    ii, kk = plan(ok, ids, seed)
    for j, (i, k) in enumerate(zip(ii, kk)):
        if mode in ("full", "cfull"):
            k = 0
        origin = anchor[k, i] / 9
        m, s = net(q[i], z[k, i])
        limit = left[i] - origin
        target = y[i] - origin
        if mode in CENSORED:
            obj = censored_loss(target, limit, m, s).mean()
        else:
            obj = (s.log() + 0.5 * ((m - target) / s).square()).mean()
        if mode in ("css", "ccss", "oldkl") and j >= 75:
            with torch.no_grad():
                m0, s0 = ema(q[i], z[0, i])
                # Both distributions must refer to the same local origin.
                m0 = m0 + (anchor[0, i] / 9 - origin)
            dist = ckl(m0, s0, m, s, limit) if mode == "ccss" else kl(m0, s0, m, s)
            obj = obj + 0.35 * dist.mean()
        opt.zero_grad(set_to_none=True)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 0.025)
    return dict(
        student=net.state_dict(),
        center=torch.tensor(sc.mean_),
        scale=torch.tensor(sc.scale_),
        fallback=fallback,
    )


def train(rows, bags):
    weights = {}
    for branch, modes in [
        ("heat", CORE + CENSORED),
        ("raw", CORE),
        ("sight", ("css",)),
        ("climate", ("css",)),
    ]:
        data = pool(rows, bags, branch)
        for end in ENDS:
            for mode in modes:
                for seed in SEEDS:
                    weights[branch, end, mode, seed] = fit(data, end, seed, mode)
            print(branch, end, len(weights), flush=True)
        del data
    for fold in range(4):
        data = pool(rows, bags, fold=fold)
        for mode in CORE:
            for seed in SEEDS:
                weights[fold, 2022, mode, seed] = fit(data, 2022, seed, mode, fold)
        print("Spatial fold", fold, len(weights), flush=True)
        del data
    assert len(weights) == 396
    return weights
