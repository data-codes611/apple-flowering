import math
import torch

C = 0.5 * math.log(2 * math.pi)


def kl(m0, s0, m, s):
    return (s / s0).log() + 0.5 * (s0.square() + (m0 - m).square()) / s.square() - 0.5


def censored_loss(y, l, m, s):
    logleft = torch.special.log_ndtr((l - m) / s)
    return torch.where(y <= l, -logleft, C + s.log() + 0.5 * ((y - m) / s).square())


def ckl(m0, s0, m, s, l):
    a = (l - m0) / s0
    d = m0 - m
    logleft = torch.special.log_ndtr(a)
    atom = logleft.exp() * (logleft - torch.special.log_ndtr((l - m) / s))
    right = torch.special.log_ndtr(-a).exp()
    h = torch.exp(-0.5 * a.square() - C)
    second = right + a * h
    return (
        atom
        + right * (s / s0).log()
        + 0.5 * ((d.square() * right + 2 * d * s0 * h + s0.square() * second) / s.square() - second)
    )
