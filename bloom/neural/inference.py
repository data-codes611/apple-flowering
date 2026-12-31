import torch
import numpy as np
from .sampling import SEEDS
from .process import LocalNP


def forecast(out, x, encoded, weights, branch, end, mode, label=None, individual=False):
    ok, offset, z = encoded
    means = []
    variances = []
    net = LocalNP().eval()
    for seed in SEEDS:
        state = weights[branch, end, mode, seed]
        net.load_state_dict(state["student"])
        q = x[:, :6].astype("f")
        q -= state["center"].numpy()
        q /= state["scale"].numpy()
        with torch.no_grad():
            batches = [
                net(torch.from_numpy(q[i : i + 1000]), torch.from_numpy(z[i : i + 1000]))
                for i in range(0, len(q), 1000)
            ]
            m, s = [9 * torch.cat(a).numpy() for a in zip(*batches)]
        means.append(np.where(ok, m + offset, 0))
        variances.append(np.where(ok, s, state["fallback"]) ** 2)
        if individual:
            out[mode + str(seed)] = out.prior + means[-1]
    name = label or mode
    out[name] = out.prior + np.mean(means, 0)
    out[name + "_sd"] = np.sqrt(np.mean(variances, 0) + np.var(means, axis=0))
    assert out[name + "_sd"].gt(0).all()
