"""IQ4_NL quantize -> dequantize in PyTorch.

A port of `quantize_row_iq4_nl_impl` from llama.cpp (ggml/src/ggml-quants.c; super-block 32, block 32,
ntry 7, no importance matrix). It returns the values a GGUF IQ4_NL tensor holds after decoding, so the
PyTorch evaluation can use the same weights as the robot.

    python quantization/iq4nl.py      # self-test
"""
import torch

LEVELS = [-127., -104., -83., -65., -49., -35., -22., -10.,
          1., 13., 25., 38., 53., 69., 89., 113.]
EPS = 1e-15


@torch.no_grad()
def iq4nl_quant_dequant(w: torch.Tensor) -> torch.Tensor:
    """2-D weight in, fp32 tensor of the same shape out."""
    assert w.dim() == 2 and w.shape[1] % 32 == 0, f"unsupported shape {tuple(w.shape)}"
    levels = torch.tensor(LEVELS, dtype=torch.float32, device=w.device)
    mids = (levels[:-1] + levels[1:]) * 0.5
    x = w.detach().to(torch.float32).reshape(-1, 32)
    weight = x * x                                      # no imatrix: weight[j] = x[j]^2
    amax, idx = x.abs().max(dim=1)
    peak = x.gather(1, idx.unsqueeze(1)).squeeze(1)     # signed value with the largest magnitude
    nonzero = amax >= EPS

    def fit(inv_scale):
        q = levels[torch.searchsorted(mids, (inv_scale.unsqueeze(1) * x).contiguous(), right=True)]
        return (weight * q * x).sum(1), (weight * q * q).sum(1)

    d0 = -peak / levels[0]
    sqx, sq2 = fit(torch.where(d0 != 0, 1.0 / d0, torch.zeros_like(d0)))
    scale = torch.where(sq2 > 0, sqx / sq2, torch.zeros_like(sqx))
    best = scale * sqx
    safe_peak = torch.where(nonzero, peak, torch.ones_like(peak))
    for step in range(-7, 8):                           # same order and update rule as the C code
        sqx, sq2 = fit(torch.where(nonzero, (step + levels[0]) / safe_peak, torch.zeros_like(peak)))
        better = (sq2 > 0) & (sqx * sqx > best * sq2)
        scale = torch.where(better, sqx / sq2, scale)
        best = torch.where(better, scale * sqx, best)
    scale = torch.where(nonzero, scale, torch.zeros_like(scale))
    inv = torch.where(scale != 0, 1.0 / scale, torch.zeros_like(scale))
    code = torch.searchsorted(mids, (inv.unsqueeze(1) * x).contiguous(), right=True)
    stored = scale.to(torch.float16).to(torch.float32)  # the GGUF block stores the scale in fp16
    return (stored.unsqueeze(1) * levels[code]).reshape(w.shape)


if __name__ == "__main__":
    torch.manual_seed(0)
    w = torch.randn(128, 3584) * 0.02
    y = iq4nl_quant_dequant(w)
    err = ((y - w).pow(2).mean().sqrt() / w.pow(2).mean().sqrt()).item()
    n = torch.unique(y.reshape(-1, 32)[0]).numel()
    assert 0.005 < err < 0.10 and n <= 16, (err, n)
    print(f"ok: relative error {err:.4f}, {n} levels in the first block")
