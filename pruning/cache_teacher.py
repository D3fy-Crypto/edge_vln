"""Step 3: run the BF16 teacher once over the frozen heal + healval splits and cache its top-64
log-probs at every supervised position. All four students reuse this cache.

  python pruning/cache_teacher.py [--max_samples N] [--verify 5]
"""
import argparse
import time

import torch

from common import BF16_MODEL, TRAJ, FrozenSplit, collate, load_model, load_tokenizer, to_device
from kd import supervised_logits, topk_pack


def cache_path(split):
    return f"{TRAJ}/R2R_{split}_teacher_top64.pt"


@torch.no_grad()
def run(model, tok, split, max_samples=None):
    ds = FrozenSplit(split, tok)
    dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=4, collate_fn=collate(tok))
    entries, t0 = [], time.time()
    for k, batch in enumerate(dl):
        if max_samples and k >= max_samples:
            break
        b = to_device(batch, "cuda:0")
        logits, tgt = supervised_logits(model, b)
        e = topk_pack(logits)
        e["n_pos"] = int(tgt.numel())
        e["targets"] = tgt.to(torch.int32).cpu()
        entries.append(e)
        if (k + 1) % 100 == 0:
            print(f"  {split} {k+1}/{len(ds)}  {time.time()-t0:.0f}s", flush=True)
    torch.save({"split": split, "entries": entries, "teacher": BF16_MODEL}, cache_path(split))
    print(f"{split}: {len(entries)} samples, {sum(e['n_pos'] for e in entries)} positions, "
          f"{time.time()-t0:.0f}s -> {cache_path(split)}")
    return entries


@torch.no_grad()
def verify(model, tok, split, n):
    """Recompute n random samples live and compare to the cache."""
    cache = torch.load(cache_path(split))["entries"]
    ds = FrozenSplit(split, tok)
    g = torch.Generator().manual_seed(1)
    worst = 0.0
    for k in torch.randperm(len(cache), generator=g)[:n].tolist():
        b = to_device(collate(tok)([ds[k]]), "cuda:0")
        logits, tgt = supervised_logits(model, b)
        e = topk_pack(logits)
        assert tgt.numel() == cache[k]["n_pos"], "position count drifted"
        assert torch.equal(tgt.to(torch.int32).cpu(), cache[k]["targets"]), "targets drifted"
        worst = max(worst, (e["logp"].float() - cache[k]["logp"].float()).abs().max().item())
    print(f"verify {split}: {n} samples, max |logp diff| = {worst:.4f} (tolerance 1e-2)")
    assert worst < 1e-2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--verify", type=int, default=5)
    args = ap.parse_args()
    tok = load_tokenizer(BF16_MODEL)
    model = load_model(BF16_MODEL)
    model.eval()
    for split in ("healval", "heal"):
        run(model, tok, split, args.max_samples)
        if args.verify:
            verify(model, tok, split, args.verify)


if __name__ == "__main__":
    main()
