"""Setting study 4 (docs/notes/setting-cifar-cnn.md, D-037, DR-033): a small plain CNN for CIFAR-10 images.

`ConvNet(arm, channels)`: three 3x3 convolutions (3 -> c -> 2c -> 4c channels, strides 1, 2, 2, padding 1, activation after each), then
Flatten, Linear(4c * 8 * 8, 128) = the middle state h (pre-activation, as in MeetNet), activation, Linear(128, 256), activation, Linear(256, 10).
No pooling, no normalization layers, PyTorch default initialization. The input is the flattened image of the loader (3 * 32 * 32 values, channel
first); the first operation of `low` reshapes it. It exposes the attributes of `src.model.MeetNet` (`low`, `up`, `G`, `aux`, `arm`, `n_cls`), so
`compute_losses` serves the arms base (A), deepsup (B) and meet (D) unchanged, and `src.selective.selective_step` serves the selective arm through
`ops` and `act_kind` (a hand-written backward for the selected rows, convolutions through aten.convolution_backward, visible to the FLOP counter).
  low   reshape, conv-act-conv-act-conv-act, Flatten, Linear (the middle state h, dimension 128)
  up    activation, Linear(128, 256), activation, Linear(256, 10)
  G     (arm meet) Linear(10, 256), activation, Linear(256, 128) as in MeetNet
  aux   (arm deepsup) Linear(128, 10) on h
A config selects it through the dataset name `cifar10cnn` (src/datasets.py); `conv_channels` (default 8) is c.
"""
import torch.nn as nn

from src.model import MEET_ARMS, _act

CONV_ARMS = ("base", "deepsup", "selective", "meet")
DEFAULT_CHANNELS = 8


class ConvNet(nn.Module):
    def __init__(self, arm="base", channels=DEFAULT_CHANNELS, act="relu", d_mid=128, d_hid=256, n_cls=10):
        super().__init__()
        if arm not in CONV_ARMS:
            raise ValueError(f"the small CNN serves the arms {CONV_ARMS}, not {arm!r}")
        if act not in ("relu", "tanh"):
            raise ValueError(f"unknown activation: {act}")
        self.arm, self.n_cls, self.channels, self.act_kind = arm, n_cls, channels, act
        c = channels
        c1, c2, c3 = nn.Conv2d(3, c, 3, 1, 1), nn.Conv2d(c, 2 * c, 3, 2, 1), nn.Conv2d(2 * c, 4 * c, 3, 2, 1)
        fc1, fc2, fc3 = nn.Linear(4 * c * 8 * 8, d_mid), nn.Linear(d_mid, d_hid), nn.Linear(d_hid, n_cls)
        self.low = nn.Sequential(nn.Unflatten(1, (3, 32, 32)), c1, _act(act), c2, _act(act), c3, _act(act), nn.Flatten(), fc1)
        self.up = nn.Sequential(_act(act), fc2, _act(act), fc3)
        # the same layers as a plain list of operations for the selective backward pass (registered once, through low and up)
        self._ops = [("unflat", None), ("conv", c1), ("act", None), ("conv", c2), ("act", None), ("conv", c3), ("act", None), ("flat", None),
                     ("lin", fc1), ("act", None), ("lin", fc2), ("act", None), ("lin", fc3)]
        if arm in MEET_ARMS:
            self.G = nn.Sequential(nn.Linear(n_cls, d_hid), _act(act), nn.Linear(d_hid, d_mid))
        elif arm == "deepsup":
            self.aux = nn.Linear(d_mid, n_cls)

    @property
    def ops(self):
        return self._ops

    def forward(self, x):
        return self.up(self.low(x))
