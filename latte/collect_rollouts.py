"""Run StreamVLN in Habitat and save what LATTE needs: hidden states at every decision and the distance
to the goal at every step. Run the same command again to resume.

    torchrun --nproc_per_node=1 latte/collect_rollouts.py --model_path checkpoints/streamvln \
        --eval_split train --max_episodes 3184 --output_path outputs/latte/train

Saved feature: the mean of the 196 tokens of the current frame, read from `hidden_states[k]` (k = 28 is the
final, normalized layer output). No extra forward pass is needed.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (REPO, os.path.join(REPO, "streamvln")):
    sys.path.insert(0, p)
from quantization.loader import FORMATS, load_streamvln          # noqa: E402
import streamvln_eval as SE                                      # noqa: E402
from utils.dist import init_distributed_mode                     # noqa: E402
from utils.utils import IMAGE_TOKEN_INDEX, MEMORY_TOKEN_INDEX    # noqa: E402


class RolloutCollector(SE.VLNEvaluator):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.layers = self.args.layers
        self.extra_generate_kwargs = dict(output_hidden_states=True)
        probe = torch.zeros(1, 729, self.model.config.hidden_size, dtype=torch.bfloat16, device=self.model.device)
        self.n_image_tokens = int(self.model.get_2dPool(probe, 2).shape[1])      # 196

    def on_episode_start(self, episode, scene_id):
        self.dir = os.path.join(self.output_path, "episodes", f"episode_{episode.episode_id}")
        self.scene_id, self.steps, self.actions = scene_id, [], []
        self.decision_frames, self.hidden = [], {k: [] for k in self.layers}
        self.prev, self.path = None, 0.0

    def on_step(self, env, step_id, info):
        pos = np.asarray(env.sim.get_agent_state().position, dtype=float)
        if self.prev is not None:
            self.path += float(np.linalg.norm(pos - self.prev))
        self.prev = pos
        self.steps.append(dict(step=step_id, distance_to_goal=float(info["distance_to_goal"]),
                               path_length=self.path, position=pos.tolist()))

    def on_decision(self, step_id, input_ids, outputs):
        prefill = outputs.hidden_states[0]
        ids = input_ids[0]
        p = int((ids == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0][-1])
        assert not (ids[p + 1:] == MEMORY_TOKEN_INDEX).any(), "memory token after the image token"
        n_after = len(ids) - p - 1                       # text tokens after the current image
        end = prefill[0].shape[1] - n_after
        start = end - self.n_image_tokens
        # The row right after the image block must be the embedding of the next text token.
        nxt = ids[-n_after].to(prefill[0].device)
        assert start >= 0 and torch.equal(prefill[0][0, end], self.model.get_input_embeddings()(nxt)), \
            f"image block not found at step {step_id}"
        for k in self.layers:
            self.hidden[k].append(prefill[k][0, start:end].float().mean(0).to(torch.float16).cpu().numpy())
        self.decision_frames.append(step_id)

    def on_action(self, action):
        self.actions.append(int(action))

    def on_episode_end(self, episode, metrics):
        hid = os.path.join(self.dir, "features", "hidden")
        os.makedirs(hid, exist_ok=True)
        np.save(os.path.join(hid, "decision_frames.npy"), np.asarray(self.decision_frames))
        for k, v in self.hidden.items():
            np.save(os.path.join(hid, f"L{k}.npy"), np.asarray(v))
        shortest = (getattr(episode, "info", None) or {}).get("geodesic_distance")
        stops = [i for i, a in enumerate(self.actions) if a == 0]
        meta = dict(scene_id=self.scene_id, episode_id=episode.episode_id,
                    geodesic_distance_start=float(shortest if shortest is not None
                                                  else self.steps[0]["distance_to_goal"]),
                    official_stop_step=stops[0] if stops else len(self.steps) - 1,
                    actions=self.actions, per_step=self.steps,
                    final_metrics={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
        # written last, so its presence marks a finished episode
        with open(os.path.join(self.dir, "metadata.json"), "w") as f:
            json.dump(meta, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--quant", choices=FORMATS, default="none")
    ap.add_argument("--eval_split", default="train")
    ap.add_argument("--max_episodes", type=int, default=None, help="taken round-robin over the scenes")
    ap.add_argument("--layers", type=lambda s: [int(x) for x in s.split(",")], default=[22, 28])
    ap.add_argument("--data_root", default=os.environ.get("EDGEVLN_DATA", f"{REPO}/data"))
    ap.add_argument("--habitat_config_path", default=f"{REPO}/config/vln_r2r.yaml")
    ap.add_argument("--output_path", required=True)
    args = ap.parse_args()
    args.__dict__.update(num_frames=32, num_history=8, num_future_steps=4, save_video=False,
                         dist_url="env://", gpu=0, rank=0, world_size=1, local_rank=0)
    init_distributed_mode(args)
    os.makedirs(args.output_path, exist_ok=True)
    model, tok = load_streamvln(args.model_path, args.quant, device=args.local_rank)
    SE.evaluate(model, tok, args, evaluator_cls=RolloutCollector)


if __name__ == "__main__":
    main()
