import torch
import torch.nn as nn


class GeoCyclicPadding(nn.Module):
    """Spherical padding for a global lat-lon grid: cyclic in longitude (last dim),
    reflect-across-pole with a half-grid longitude shift in latitude (second-to-last dim).
    """

    def __init__(self, pad_width):
        super().__init__()
        if isinstance(pad_width, int):
            self.padx = self.pady = pad_width
        elif isinstance(pad_width, tuple):
            self.pady, self.padx = pad_width
        else:
            raise ValueError("pad_width must be an int or a tuple of two ints.")

    def forward(self, x):
        m = x.shape[-1] // 2
        if self.pady > 0:
            top = torch.cat([x[..., :self.pady, m:], x[..., :self.pady, :m]], dim=-1)
            bot = torch.cat([x[..., -self.pady:, m:], x[..., -self.pady:, :m]], dim=-1)
            tb = torch.cat([torch.flip(top, [-2]), x, torch.flip(bot, [-2])], dim=-2)
        else:
            tb = x
        out = torch.cat([tb[..., -self.padx:], tb, tb[..., :self.padx]], dim=-1) if self.padx > 0 else tb
        return out
