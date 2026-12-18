"""Step 2: rank MLP channels on the calibration split, then write the four width-pruned BF16 models.

Importance of channel j in layer l:  S_j = E_tokens[|a_j|] * ||W_down[:, j]||_2,
where a = act(gate_proj x) * up_proj x is down_proj's input (one calibration pass).
Each layer keeps its own top-W channels; W is uniform across the 28 layers (Qwen2MLP / GGUF need one
intermediate_size).

  python pruning/prune_mlp_width.py                  # calibrate (if needed) + write all 4 models
  python pruning/prune_mlp_width.py --only int8      # just one bucket
"""
import argparse
import json
import os
import shutil
import time

import torch

from common import (BF16_MODEL, PRUNED_DIR, RESULTS_DIR, TARGETS, ORIG_WIDTH, FrozenSplit, collate,
                    dir_size_bytes, load_model, load_tokenizer, to_device)

SCORES = f"{RESULTS_DIR}/pruning_mlp_channel_importance.pt"


@torch.no_grad()
def calibrate(model, tok, max_samples=None):
    layers = model.model.layers
    sums = [torch.zeros(ORIG_WIDTH, dtype=torch.float64, device="cuda") for _ in layers]
    counts = [0] * len(layers)

    def hook(i):
        def f(mod, inp):
            a = inp[0].reshape(-1, inp[0].shape[-1])
            sums[i] += a.abs().sum(0, dtype=torch.float64)
            counts[i] += a.shape[0]
        return f

    hs = [l.mlp.down_proj.register_forward_pre_hook(hook(i)) for i, l in enumerate(layers)]
    ds = FrozenSplit("calib", tok)
    dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=4, collate_fn=collate(tok))
    t0, n = time.time(), 0
    for batch in dl:
        b = to_device(batch, "cuda:0")
        model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], images=b["images"],
              time_ids=b["time_ids"], task_type=b["task_type"])
        n += 1
        if n % 25 == 0:
            print(f"  calib {n}/{len(ds)}  {time.time()-t0:.0f}s  tokens/layer={counts[0]}", flush=True)
        if max_samples and n >= max_samples:
            break
    for h in hs:
        h.remove()
    act = torch.stack([s / c for s, c in zip(sums, counts)]).float().cpu()           # [L, I]
    wnorm = torch.stack([l.mlp.down_proj.weight.float().norm(dim=0).cpu() for l in layers])  # [L, I]
    blob = {"mean_abs_act": act, "down_col_norm": wnorm, "score": act * wnorm,
            "calib_samples": n, "tokens_per_layer": counts[0]}
    torch.save(blob, SCORES)
    print(f"calibration: {n} samples, {counts[0]} tokens/layer, {time.time()-t0:.0f}s -> {SCORES}")
    return blob


@torch.no_grad()
def prune_to(model, score, width):
    for l, layer in enumerate(model.model.layers):
        keep = torch.topk(score[l], width).indices.sort().values.to(layer.mlp.gate_proj.weight.device)
        mlp = layer.mlp
        for name in ("gate_proj", "up_proj"):
            old = getattr(mlp, name)
            new = torch.nn.Linear(old.in_features, width, bias=False, dtype=old.weight.dtype,
                                  device=old.weight.device)
            new.weight.copy_(old.weight[keep])
            setattr(mlp, name, new)
        old = mlp.down_proj
        new = torch.nn.Linear(width, old.out_features, bias=False, dtype=old.weight.dtype,
                              device=old.weight.device)
        new.weight.copy_(old.weight[:, keep])
        mlp.down_proj = new
        mlp.intermediate_size = width
    model.config.intermediate_size = width


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(TARGETS), default=None)
    ap.add_argument("--recalibrate", action="store_true")
    args = ap.parse_args()
    tok = load_tokenizer(BF16_MODEL)

    if args.recalibrate or not os.path.exists(SCORES):
        model = load_model(BF16_MODEL)
        model.eval()
        calibrate(model, tok)
        del model
        torch.cuda.empty_cache()
    score = torch.load(SCORES)["score"]

    report = {}
    for name, t in TARGETS.items():
        if args.only and name != args.only:
            continue
        W = t["width"]
        out = f"{PRUNED_DIR}/mlp_w{W}_{name}"
        model = load_model(BF16_MODEL, device="cpu")   # prune on CPU, no GPU memory needed
        prune_to(model, score, W)
        os.makedirs(out, exist_ok=True)
        model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
        for f in os.listdir(BF16_MODEL):
            if f.startswith(("tokenizer", "special_tokens", "added_tokens", "vocab", "merges", "generation_config")):
                shutil.copy(os.path.join(BF16_MODEL, f), out)
        size = dir_size_bytes(out)
        n_params = sum(p.numel() for p in model.parameters())
        kept_frac = W / ORIG_WIDTH
        report[name] = {"width": W, "path": out, "safetensors_bytes": size, "size_gb": size / 1e9,
                        "target_gb": t["size_gb"], "fits": size / 1e9 <= t["size_gb"],
                        "params": n_params, "mlp_channels_removed": 1 - kept_frac}
        print(name, json.dumps(report[name]))
        assert size / 1e9 <= t["size_gb"], f"{name}: {size/1e9:.3f} GB > target {t['size_gb']}"
        del model
    path = f"{RESULTS_DIR}/pruning_models.json"
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(report)
    json.dump(old, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
