"""LATTE heads. Both map one feature vector per decision to (proximity, stop-now), each in [0, 1]."""
import torch
import torch.nn as nn


class LatteHead(nn.Module):
    """The released head: in_dim -> 256 -> 64 -> 2 (1,851,842 parameters for layers 22 + 28)."""

    def __init__(self, in_dim):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(in_dim, 256), nn.GELU(), nn.Dropout(0.2),
                               nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, x):                               # (..., in_dim) -> (..., 2)
        return torch.sigmoid(self.f(x))


class SeqHead(nn.Module):
    """Comparison head: a two-layer causal transformer over the decisions of one episode."""

    def __init__(self, in_dim, max_len=256):
        super().__init__()
        self.inp = nn.Linear(in_dim, 256)
        self.pos = nn.Parameter(torch.zeros(1, max_len, 256))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(256, 4, 512, 0.2, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.norm = nn.LayerNorm(256)
        self.out = nn.Linear(256, 2)

    def forward(self, x):                               # (B, T, in_dim) -> (B, T, 2)
        t = x.shape[1]
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
        return torch.sigmoid(self.out(self.norm(self.enc(self.inp(x) + self.pos[:, :t], mask=mask))))


HEADS = {"mlp": LatteHead, "seq": SeqHead}


def load_head(path, map_location="cpu"):
    """Returns (model, checkpoint dict). The checkpoint also holds mean, std, layers and threshold."""
    ck = torch.load(path, map_location=map_location)
    ck.setdefault("arch", "mlp")
    ck.setdefault("layers", [22, 28])
    model = HEADS[ck["arch"]](ck["mean"].numel())
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck
