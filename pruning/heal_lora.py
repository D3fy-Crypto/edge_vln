"""Step 5: LoRA distillation healing of one pruned model against the cached BF16 teacher.

loss = CE(expert tokens) + KL(teacher || student)   at the training-CE positions only.
LoRA r=16 on the 28 decoder layers' attention + MLP projections (SigLIP, projector, embeddings
frozen). After training the adapters are merged, so the healed model is the same size as the
pruned one.

  python pruning/heal_lora.py --bucket int8 --max_steps 50 --no_save     # smoke test
  python pruning/heal_lora.py --bucket int8                              # 1 epoch, merge, save
  python pruning/heal_lora.py --model_path <ckpt> --eval_only            # heal-val metrics only
"""
import argparse
import json
import math
import os
import shutil
import time

import torch
import torch.nn.functional as F

from common import (BF16_MODEL, LOG_DIR, PRUNED_DIR, RESULTS_DIR, TARGETS, FrozenSplit, collate,
                    load_model, load_tokenizer, seed_all, to_device)
from cache_teacher import cache_path
from kd import action_token_ids, kd_loss, supervised_logits

LORA_TARGETS = r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


@torch.no_grad()
def evaluate(model, tok, max_samples=None):
    """Heal-val metrics: CE, KL to teacher, token accuracy, and accuracy on action tokens."""
    model.eval()
    ds = FrozenSplit("healval", tok)
    teacher = torch.load(cache_path("healval"))["entries"]
    act = set(action_token_ids(tok).values())
    dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=4, collate_fn=collate(tok))
    tot = {"ce": 0.0, "kl": 0.0, "n": 0, "tok_ok": 0, "tok_n": 0, "act_ok": 0, "act_n": 0}
    for k, batch in enumerate(dl):
        if max_samples and k >= max_samples:
            break
        logits, tgt = supervised_logits(model, to_device(batch, "cuda:0"))
        tot["ce"] += F.cross_entropy(logits, tgt).item()
        tot["kl"] += kd_loss(logits, teacher[k]).item()
        tot["n"] += 1
        pred = logits.argmax(-1)
        tot["tok_ok"] += (pred == tgt).sum().item(); tot["tok_n"] += tgt.numel()
        is_act = torch.tensor([t in act for t in tgt.tolist()], device=tgt.device)
        tot["act_ok"] += ((pred == tgt) & is_act).sum().item(); tot["act_n"] += is_act.sum().item()
    return {"ce": tot["ce"] / tot["n"], "kl_to_teacher": tot["kl"] / tot["n"],
            "token_acc": tot["tok_ok"] / tot["tok_n"], "action_acc": tot["act_ok"] / max(tot["act_n"], 1),
            "samples": tot["n"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", choices=list(TARGETS))
    ap.add_argument("--model_path", default=None, help="override; default checkpoints/pruned/mlp_w{W}_{bucket}")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=None, help="optimizer steps (smoke test)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--kd_weight", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--no_save", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    path = args.model_path or f"{PRUNED_DIR}/mlp_w{TARGETS[args.bucket]['width']}_{args.bucket}"
    name = os.path.basename(path.rstrip("/"))
    seed_all(args.seed)
    tok = load_tokenizer(BF16_MODEL)
    model = load_model(path)

    if args.eval_only:
        r = evaluate(model, tok)
        print(name, json.dumps(r))
        out = f"{RESULTS_DIR}/pruning_healval_metrics.json"
        all_r = json.load(open(out)) if os.path.exists(out) else {}
        all_r[name] = r
        json.dump(all_r, open(out, "w"), indent=1)
        return

    from peft import LoraConfig, get_peft_model
    model.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                             target_modules=LORA_TARGETS, bias="none"))
    model.print_trainable_parameters()

    ds = FrozenSplit("heal", tok)
    teacher = torch.load(cache_path("heal"))["entries"]
    assert len(teacher) == len(ds), "teacher cache does not match the heal split"
    total_steps = args.max_steps or math.ceil(len(ds) * args.epochs / args.grad_accum)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warm = max(1, int(0.03 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))

    log_path = f"{LOG_DIR}/heal_{name}{'_smoke' if args.max_steps else ''}.jsonl"
    log = open(log_path, "w")
    g = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(ds), generator=g).tolist()
    order = (order * math.ceil(args.epochs + 1))[: total_steps * args.grad_accum]
    torch.cuda.reset_peak_memory_stats()
    model.train()
    t0, step, run = time.time(), 0, {"ce": 0.0, "kl": 0.0}
    hist = [{"step": 0, **evaluate(model, tok, max_samples=60)}]
    print("heal-val before:", hist[0], flush=True)
    model.train()
    for i, k in enumerate(order):
        b = to_device(collate(tok)([ds[k]]), "cuda:0")
        logits, tgt = supervised_logits(model, b)
        assert tgt.numel() == teacher[k]["n_pos"], "student/teacher positions differ"
        ce = F.cross_entropy(logits, tgt)
        kl = kd_loss(logits, teacher[k])
        ((ce + args.kd_weight * kl) / args.grad_accum).backward()
        run["ce"] += ce.item() / args.grad_accum; run["kl"] += kl.item() / args.grad_accum
        if (i + 1) % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "ce": run["ce"], "kl": run["kl"], "lr": sched.get_last_lr()[0],
                   "s_per_step": (time.time() - t0) / step,
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
            log.write(json.dumps(rec) + "\n"); log.flush()
            if step % 10 == 0 or step == 1:
                print(json.dumps(rec), flush=True)
            run = {"ce": 0.0, "kl": 0.0}
            if step % args.eval_every == 0 and step < total_steps:
                hist.append({"step": step, **evaluate(model, tok, max_samples=60)})
                print("heal-val:", hist[-1], flush=True)
                model.train()
    final = evaluate(model, tok)
    hist.append({"step": step, "final_full_healval": True, **final})
    print("heal-val after:", final, flush=True)
    summary = {"model": name, "source": path, "steps": step, "samples_seen": len(order),
               "wall_s": time.time() - t0, "s_per_step": (time.time() - t0) / max(step, 1),
               "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "args": vars(args), "healval": hist}

    if not args.no_save:
        merged = model.merge_and_unload()
        merged.config.use_cache = True   # inference (streamvln_eval generate) relies on the KV cache
        out = f"{PRUNED_DIR}/{name}_healed"
        merged.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
        for f in os.listdir(BF16_MODEL):
            if f.startswith(("tokenizer", "special_tokens", "added_tokens", "vocab", "merges", "generation_config")):
                shutil.copy(os.path.join(BF16_MODEL, f), out)
        summary["saved_to"] = out
    res = f"{RESULTS_DIR}/pruning_heal_{name}{'_smoke' if args.max_steps else ''}.json"
    json.dump(summary, open(res, "w"), indent=1)
    print("wrote", res, "and", log_path)


if __name__ == "__main__":
    main()
