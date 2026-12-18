"""Closed-loop Habitat evaluation on VLN-CE R2R, at full precision or quantized.

    torchrun --nproc_per_node=1 evaluation/run_habitat.py --model_path checkpoints/streamvln \
        --quant nf4 --output_path outputs/eval/nf4

Writes one line per episode to <output_path>/result.json and the averages to aggregate.json. Run the same
command again to resume. Add --max_episodes 3 for a quick check.
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (REPO, os.path.join(REPO, "streamvln")):
    sys.path.insert(0, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--quant", choices=["none", "int8", "nf4", "int4", "int2", "iq4nl"], default="none")
    ap.add_argument("--attn", choices=["sdpa", "flash_attention_2"], default="sdpa",
                    help="paper: sdpa for BF16 and quantized models, flash_attention_2 for pruned models")
    ap.add_argument("--window_policy", choices=["keep", "clear"], default="keep",
                    help="actions still queued when the context is cleared: run them first (keep) or drop "
                         "them (clear). Paper: clear for pruned models, keep for the rest")
    ap.add_argument("--eval_split", default="val_unseen")
    ap.add_argument("--max_episodes", type=int, default=None, help="taken round-robin over the scenes")
    ap.add_argument("--episode_ids", default=None, help='JSON file with {"episode_ids": [...]}')
    ap.add_argument("--data_root", default=os.environ.get("EDGEVLN_DATA", f"{REPO}/data"))
    ap.add_argument("--habitat_config_path", default=f"{REPO}/config/vln_r2r.yaml")
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--save_video", action="store_true")
    args = ap.parse_args()

    from quantization.loader import load_streamvln
    import streamvln_eval as SE
    from utils.dist import init_distributed_mode
    args.__dict__.update(num_frames=32, num_history=8, num_future_steps=4, dist_url="env://",
                         gpu=0, rank=0, world_size=1, local_rank=0)
    if args.episode_ids:
        args.episode_ids = json.load(open(args.episode_ids))["episode_ids"]
    init_distributed_mode(args)
    os.makedirs(args.output_path, exist_ok=True)
    model, tok = load_streamvln(args.model_path, args.quant, device=args.local_rank, attn=args.attn)
    SE.evaluate(model, tok, args)


if __name__ == "__main__":
    main()
