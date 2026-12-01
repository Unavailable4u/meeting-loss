"""Check C (docs/notes/deep-mlp-sgd.md, D-033, DR-026): a deep PLAIN MLP (no residuals, no normalization) trained with SGD and momentum.

`DeepMLP(arm, depth, width)` has `depth` Linear layers: 784 -> width -> ... -> width -> 10, PyTorch default initialization. It exposes the same
attributes as `src.model.MeetNet` (`low`, `up`, `G`, `aux`, `arm`, `n_cls`), so `compute_losses` serves the arms base (A), deepsup (B) and meet
(D) unchanged, and `src.selective.selective_step` serves the selective arm through `linears` and `act_kind`:
  low   layers 0 .. m-1 with the activation between them, NO activation after the last one: the middle state h (width) is pre-activation,
        as in MeetNet; m = depth // 2
  up    activation, then layers m .. depth-1 (activation between)
  G     (arm meet) mirrors F_up: depth - m Linear layers, n_cls -> width -> ... -> width, activation between
  aux   (arm deepsup) Linear(width, n_cls) on h
A config with the key `depth` selects this network (`make_model`); the key `width` defaults to 128. Without `depth` every code path is the
old one.
"""
import torch.nn as nn

from src.datasets import DATASETS, input_dim
from src.meetnet import MN_ARMS, build_model
from src.model import MEET_ARMS, MeetNet, _act

DEEP_ARMS = ("base", "deepsup", "selective") + ("meet",)
DEFAULT_WIDTH = 128


class DeepMLP(nn.Module):
    def __init__(self, arm="base", depth=16, width=DEFAULT_WIDTH, act="relu", d_in=784, n_cls=10):
        super().__init__()
        if arm not in DEEP_ARMS:
            raise ValueError(f"the deep MLP serves the arms {DEEP_ARMS}, not {arm!r}")
        if depth < 2:
            raise ValueError("depth is the number of Linear layers and must be at least 2")
        if act not in ("relu", "tanh"):
            raise ValueError(f"unknown activation: {act}")
        self.arm, self.n_cls, self.depth, self.width, self.act_kind = arm, n_cls, depth, width, act
        self.m = m = max(1, depth // 2)
        dims = [d_in] + [width] * (depth - 1) + [n_cls]
        lins = [nn.Linear(dims[i], dims[i + 1]) for i in range(depth)]
        low = []
        for i in range(m):
            low += [lins[i]] + ([_act(act)] if i < m - 1 else [])
        up = [_act(act)]
        for i in range(m, depth):
            up += [lins[i]] + ([_act(act)] if i < depth - 1 else [])
        self.low, self.up = nn.Sequential(*low), nn.Sequential(*up)
        self._lins = lins                                   # a plain list: the layers are registered once, through low and up
        if arm in MEET_ARMS:
            gd = [n_cls] + [width] * (depth - m)
            g = []
            for i in range(len(gd) - 1):
                g += [nn.Linear(gd[i], gd[i + 1])] + ([_act(act)] if i < len(gd) - 2 else [])
            self.G = nn.Sequential(*g)
        elif arm == "deepsup":
            self.aux = nn.Linear(width, n_cls)

    @property
    def linears(self):
        return self._lins

    def forward(self, x):
        return self.up(self.low(x))


def mn_dims(cfg):
    """Layer dimensions of the meeting network of a config: the 4-layer MNIST MLP, or (784, width, ..., width, 10) with `depth` layers."""
    from src.meetnet import DIMS
    if "depth" not in cfg:
        return (input_dim(cfg),) + DIMS[1:]
    return (input_dim(cfg),) + (cfg.get("width", DEFAULT_WIDTH),) * (cfg["depth"] - 1) + (10,)


def make_model(cfg):
    """The network of a config: the meeting network for the `mn_*` and `shallow` arms, the deep MLP when `depth` is set, else MeetNet."""
    if cfg["arm"] in MN_ARMS:
        return build_model(cfg)
    if DATASETS.get(cfg.get("dataset", "mnist"), {}).get("arch") == "conv":          # setting study h1 (D-037): the small CNN
        from src.convnet import ConvNet
        return ConvNet(arm=cfg["arm"], channels=cfg.get("conv_channels", 8), act=cfg.get("act", "relu"))
    if "depth" in cfg:
        return DeepMLP(arm=cfg["arm"], depth=cfg["depth"], width=cfg.get("width", DEFAULT_WIDTH), act=cfg.get("act", "relu"), d_in=input_dim(cfg))
    return MeetNet(arm=cfg["arm"], act=cfg.get("act", "relu"), d_in=input_dim(cfg))
