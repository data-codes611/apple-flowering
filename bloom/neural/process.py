import torch
from torch import nn


class LocalNP(nn.Module):
    """Deterministic attentive conditional neural process with a Gaussian observation model."""

    def __init__(self):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(7, 20), nn.SiLU(), nn.Linear(20, 13))
        self.dec = nn.Sequential(
            nn.Linear(20, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 2)
        )

    def forward(self, q, z):
        mask = z[:, :, 7]
        enc = self.phi(z[:, :, :7])
        w = torch.softmax(enc[:, :, 12].masked_fill(mask == 0, -1e4), 1) * mask
        g = (w[:, :, None] * enc[:, :, :12]).sum(1)
        q = torch.cat(
            (q, g, mask.mean(1, keepdim=True), ((z[:, :, 6] < 0.0001) * mask).sum(1, keepdim=True)),
            1,
        )
        o = self.dec(q)
        return o[:, 0], 0.15 + nn.functional.softplus(o[:, 1])
