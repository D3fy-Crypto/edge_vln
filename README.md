# EdgeVLN · `evaluation`

Check the paper's numbers, evaluate a model in the simulator, or measure speed and power on a Jetson.

[Overview](../../tree/main) · [basevln](../../tree/basevln) · **evaluation** · [deployment](../../tree/deployment)

| I want to… | Section | Needs |
|---|---|---|
| Recompute the paper's accuracy results | [1](#1-recompute-the-papers-results) | Python with numpy and scipy |
| Compare two runs | [2](#2-compare-two-runs) | the same |
| Evaluate a model in Habitat | [3](#3-evaluate-in-the-simulator) | GPU, Matterport3D |
| Score a LATTE head | [4](#4-score-latte) | nothing extra for released data |
| Measure latency and power | [5](#5-measure-on-the-jetson) | Jetson, llama.cpp driver |

## 1. Recompute the paper's results

```bash
git clone -b evaluation https://github.com/D3fy-Crypto/edge_vln.git && cd edge_vln
pip install numpy scipy
python evaluation/check_paper_numbers.py
```

It reads the result of every episode, prints each success rate and paired test, and fails if any value differs from
the paper.

Released data, all for the 1,839 episodes of VLN-CE R2R val-unseen:

| Path | Content |
|---|---|
| `results/per_episode/*.csv` | success, oracle success, SPL, distance to goal and steps for each episode of each model |
| `results/latte_traces/*.npz` | distance to goal, path length and LATTE scores (seed 8) at every step |
| `results/latte_seeds/` | results of all ten seeds for four choices of input layers |
| `results/pruning/` | healing logs, held-out accuracy, data checks, the 200-episode val-seen subset |
| `results/jetson/summary.csv` | average latency, stall, power, energy and memory of each Jetson configuration |

Three pairs of files are easy to mix up:

- `BF16` is the run in the paper (57.69%). `BF16_run2` is an earlier run of the same model (56.77%). Prompt wording
  is drawn at random during evaluation, so two runs of one model differ on some episodes.
- `IQ4_NL` ran in llama.cpp (57.31%). `IQ4_NL_pytorch` has the same weights in PyTorch (57.26%).
- `IQ4_NL_voxel` and `IQ4_NL_random` use voxel pruning and the random control.

## 2. Compare two runs

```bash
python evaluation/compare.py IQ4_NL BF16                    # two released runs
python evaluation/compare.py outputs/eval/nf4 NF4           # your run against a released one
```

Runs are compared episode by episode: McNemar's test for success, a permutation test for SPL, and bootstrap
confidence intervals.

## 3. Evaluate in the simulator

Follow steps 1 and 2 of the [`basevln`](../../tree/basevln) README to install Habitat and download the model and
data. This branch contains all the `basevln` code, so no second clone is needed.

```bash
# quick check with two episodes
torchrun --nproc_per_node=1 evaluation/run_habitat.py --model_path checkpoints/streamvln \
    --quant nf4 --max_episodes 2 --output_path outputs/eval/check

# all 1,839 episodes; run the same command again to resume
torchrun --nproc_per_node=1 evaluation/run_habitat.py --model_path checkpoints/streamvln \
    --quant nf4 --output_path outputs/eval/nf4
```

| Model | Options |
|---|---|
| BF16 | `--quant none` |
| INT8, NF4, INT4, INT2, IQ4_NL (PyTorch) | `--quant int8`, `nf4`, `int4`, `int2`, `iq4nl` |
| Pruned and healed | `--model_path checkpoints/pruned/<name>_healed --window_policy clear --attn flash_attention_2` |

A full run of a pruned model took about 11 hours on an RTX A6000. The IQ4_NL runs in llama.cpp need the driver from
[`deployment`](../../tree/deployment), which is not released yet.

## 4. Score LATTE

```bash
python evaluation/score_latte.py results/latte_traces/IQ4_NL.npz
```

For your own head, collect val-unseen rollouts first and then score them:

```bash
torchrun --nproc_per_node=1 latte/collect_rollouts.py --model_path checkpoints/streamvln \
    --eval_split val_unseen --output_path outputs/latte/val_unseen
python evaluation/score_latte.py outputs/latte/val_unseen --head outputs/latte/heads/mlp_L22-28_s8.pt
```

LATTE can only stop the robot earlier, so replaying a recorded episode gives the same outcome as running it again.

## 5. Measure on the Jetson

> **Not usable yet.** This needs the llama.cpp driver, the model files and the replay episodes, which are coming
> soon. These scripts were simplified from the ones used for the paper and have not been re-run on the robot.

```bash
export DRIVER=/path/to/streamvln-driver MODEL=iq4nl.gguf MMPROJ=mmproj.gguf HEAD=latte.bin DATASET=replay_episodes
bash jetson/measure.sh idle        # power at rest, run first
bash jetson/measure.sh baseline    # then: pruning, reuse, pruning_reuse, random_reuse, edgevln
```

Each run replays the same recorded frames, logs input power at 10 Hz, and writes a summary with time per step,
stall time, energy per step and peak memory. Energy per step is the mean power while active (above 8 W) times the
time per step. Memory is the peak for the whole board.

Licence: [CC BY-NC-SA 4.0](LICENSE). Credits: [NOTICE.md](NOTICE.md).
