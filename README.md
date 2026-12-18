# EdgeVLN · `basevln`

Prepare the model on a GPU workstation: load and quantize StreamVLN, prune it, and train the LATTE stop head.

[Overview](../../tree/main) · **basevln** · [evaluation](../../tree/evaluation) · [deployment](../../tree/deployment)

| Folder | What it does |
|---|---|
| `quantization/` | loads StreamVLN as BF16, INT8, NF4, INT4, INT2 or IQ4_NL |
| `latte/` | collects rollouts, then trains, checks and exports the LATTE stop head |
| `pruning/` | removes MLP channels and repairs the model with LoRA (tested in the paper, not used on the robot) |
| `streamvln/`, `llava/`, `trl/`, `config/`, `scripts/`, `realworld/` | StreamVLN base code |

## 1. Install

You need Linux, conda and an NVIDIA GPU. BF16 takes about 16 GB of GPU memory; NF4 takes less.

```bash
git clone -b basevln https://github.com/D3fy-Crypto/edge_vln.git && cd edge_vln

conda create -n edgevln python=3.9 -y && conda activate edgevln
conda install habitat-sim==0.2.4 withbullet headless -c conda-forge -c aihabitat -y
git clone --branch v0.2.4 https://github.com/facebookresearch/habitat-lab.git ../habitat-lab
pip install -e ../habitat-lab/habitat-lab -e ../habitat-lab/habitat-baselines

pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install flash-attn==2.5.9.post1 --no-build-isolation   # pruning only
pip install hqq                                            # INT4 and INT2 only
```

We used transformers 4.45.1, bitsandbytes 0.41.0 and peft 0.5.0. The HQQ version used for the paper was not
recorded.

## 2. Get the model and data

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3 \
    --local-dir checkpoints/streamvln
```

| Data | Where to get it | Put it in | Needed for |
|---|---|---|---|
| Matterport3D scenes | [project page](https://niessner.github.io/Matterport/) (access request) | `data/scene_datasets/mp3d/` | LATTE rollouts, simulator |
| VLN-CE R2R episodes | [StreamVLN instructions](https://github.com/InternRobotics/StreamVLN#-data-preparation) | `data/datasets/r2r/{train,val_seen,val_unseen}/` | LATTE rollouts, simulator |
| R2R trajectory data (v1-3) | [Hugging Face](https://huggingface.co/datasets/cywan/StreamVLN-Trajectory-Data) | `data/trajectory_data/R2R/` with `annotations_v1-3.json` and `images/` | pruning |

To keep data elsewhere, set `EDGEVLN_DATA=/path/to/data`.

## 3. Quantize

Only the feed-forward weights of the language model are quantized. Everything else stays in BF16.

```python
from quantization.loader import load_streamvln
model, tokenizer = load_streamvln("checkpoints/streamvln", quant="nf4")   # none int8 nf4 int4 int2 iq4nl
```

To save a smaller checkpoint: `python quantization/export.py --model_path checkpoints/streamvln --quant int4 --out checkpoints/streamvln-int4`

`iq4nl` converts the weights to exactly the values IQ4_NL stores, but keeps them in BF16, so it measures accuracy
and saves no memory. The 7.94 GB version is a GGUF file that runs in llama.cpp.

## 4. Train LATTE

```bash
# a. run the BF16 model in the simulator and save hidden states (this is the slow part; it can be resumed)
torchrun --nproc_per_node=1 latte/collect_rollouts.py --model_path checkpoints/streamvln \
    --eval_split train --max_episodes 3184 --output_path outputs/latte/train
torchrun --nproc_per_node=1 latte/collect_rollouts.py --model_path checkpoints/streamvln \
    --eval_split val_seen --max_episodes 174 --output_path outputs/latte/val_seen

# b. train ten seeds (runs on the CPU)
python latte/train.py --train outputs/latte/train --calib outputs/latte/val_seen --seeds 0-9 \
    --out outputs/latte/heads

# c. convert one head for the llama.cpp driver
python latte/export_head.py outputs/latte/heads/mlp_L22-28_s8.pt latte_L22-28_s8.bin
```

LATTE gives two scores at each decision: how close the goal is, and whether to stop now. It stops the robot when
the closeness has passed a threshold and then fallen by 0.05, the stop score is at least 0.05, and at least 10
steps have been taken. The rule is in [`latte/policy.py`](latte/policy.py).

`latte/select_layers.py` compares input layers with cross-validation on the training rollouts.

A retrained head will not match the released one exactly. Expect seeds to differ by several episodes out of 1,839,
and report the mean over seeds.

## 5. Prune and heal (optional)

```bash
bash pruning/run.sh
```

This ranks MLP channels, writes four pruned models the size of the INT8, IQ4_NL, INT4 and INT2 models, and repairs
each with LoRA distillation from the BF16 model. It needs a GPU with bfloat16 support and `flash-attn`. Healing
took 47 to 72 minutes per model on an RTX A6000. At every size, quantization gave a higher success rate.

## 6. Next

- Measure success rate: [`evaluation`](../../tree/evaluation)
- Run on the robot: [`deployment`](../../tree/deployment)

## Changes to StreamVLN

- `streamvln/streamvln_eval.py`: the first prompt after a context clear always includes its history frames (the
  original crashed when the model returned fewer than four actions); optional hooks and episode subsets were added.
- `streamvln/streamvln_dagger.py`: the scene folder is an argument.
- `streamvln/dataset/vln_action_dataset.py`: added a missing import.
- `streamvln_agent.py`, `http_realworld_server.py`: `--model_path` is required instead of pointing to a private path.
- Unused EVA-CLIP encoders and demo images were removed from `llava/`.

Licence: [CC BY-NC-SA 4.0](LICENSE). Credits: [NOTICE.md](NOTICE.md).
