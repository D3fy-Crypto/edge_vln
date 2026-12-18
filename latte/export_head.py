"""Convert a trained LATTE head to the flat binary file the llama.cpp driver reads.

    python latte/export_head.py outputs/latte/heads/mlp_L22-28_s8.pt latte_L22-28_s8.bin

Layout, little-endian: 'GRK2', type (5), n_meta (6), meta = [in_dim, n_layers, layer_a, layer_b or -1,
n_outputs, threshold x 100], then mean, std and the six weight tensors. Each tensor is stored as
n_dims, shape, float32 data. Also writes <out>.selftest.f32, a raw input vector, and prints the two outputs
the driver's self-test should give for it.
"""
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latte.heads import load_head                                # noqa: E402

ORDER = ["f.0.weight", "f.0.bias", "f.3.weight", "f.3.bias", "f.5.weight", "f.5.bias"]


def put(f, t):
    a = np.ascontiguousarray(t.detach().float().numpy())
    f.write(struct.pack(f"<{1 + a.ndim}i", a.ndim, *a.shape))
    a.tofile(f)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = sys.argv[1:]
    model, ck = load_head(src)
    assert ck["arch"] == "mlp" and len(ck["layers"]) in (1, 2), "the driver reads MLP heads on 1 or 2 layers"
    L = ck["layers"]
    meta = [ck["mean"].numel(), len(L), L[0], L[1] if len(L) > 1 else -1, 2, int(round(ck["th"] * 100))]
    with open(out, "wb") as f:
        f.write(b"GRK2" + struct.pack(f"<{2 + len(meta)}i", 5, len(meta), *meta))
        put(f, ck["mean"])
        put(f, ck["std"])
        for k in ORDER:
            put(f, ck["state_dict"][k])
    g = torch.Generator().manual_seed(0)
    x = (ck["mean"].float() + ck["std"].float() * torch.randn(meta[0], generator=g)).float()
    x.numpy().tofile(out + ".selftest.f32")
    with torch.no_grad():
        y = model((x - ck["mean"]) / ck["std"])
    print(f"wrote {out} ({os.path.getsize(out):,} bytes), meta {meta}")
    print("expected self-test output:", *(f"{v:.7f}" for v in y.tolist()))


if __name__ == "__main__":
    main()
