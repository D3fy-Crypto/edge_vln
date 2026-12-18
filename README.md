# EdgeVLN

**A vision-language navigation model that runs entirely on a robot's own computer.**

You tell the robot where to go in plain English. EdgeVLN watches the camera and picks the next move, with no
server and no network connection. It runs [StreamVLN](https://github.com/InternRobotics/StreamVLN), an
8-billion-parameter model, on an NVIDIA Jetson Orin NX with 16 GB of memory.

![Camera and instruction go into EdgeVLN on the Jetson, which outputs the next action](assets/edgevln-overview.png)

## Which branch do I need?

This page is the front door. The code is in three branches.

| I want to… | Branch | Needs |
|---|---|---|
| Quantize, prune or fine-tune the model, or train the LATTE stop head | [`basevln`](../../tree/basevln) | GPU workstation |
| Check the paper's numbers, or evaluate a model in the simulator | [`evaluation`](../../tree/evaluation) | any computer for the numbers; a GPU for the simulator |
| Run EdgeVLN on a robot | [`deployment`](../../tree/deployment) | Jetson Orin NX 16 GB |

## Try it now

This recomputes the paper's accuracy results from the released per-episode data. It takes seconds and needs no
GPU, no model weights and no simulator.

```bash
git clone -b evaluation https://github.com/D3fy-Crypto/edge_vln.git
cd edge_vln
pip install numpy scipy
python evaluation/check_paper_numbers.py
```

## What EdgeVLN changes

1. **A smaller model.** The feed-forward weights, 71% of the checkpoint, are stored in 4 bits (IQ4_NL) and run
   with llama.cpp instead of PyTorch.
2. **A shorter pause.** Every 32 steps the model clears its context and re-reads 8 past frames, and the robot
   has to wait. EdgeVLN saves the embeddings of those frames and drops repeated views of the same place.
3. **A better stop.** Many failures are *overshoots*: the robot reaches the goal and walks past it. **LATTE**, a
   7.5 MB add-on, reads the model's hidden states and can stop the robot earlier.

## Results

**On the robot** (Jetson Orin NX 16 GB, average of 5 replayed episodes)

| Setup | Time per step | Pause every 32 steps | Energy per step | Peak memory |
|---|--:|--:|--:|--:|
| PyTorch + NF4 | 1.09 s | 10.56 s | 20.79 J | 13.51 GiB |
| llama.cpp + IQ4_NL | 0.71 s | 9.20 s | 12.57 J | 10.49 GiB |
| **EdgeVLN** | **0.62 s** | **5.00 s** | **11.15 J** | **10.69 GiB** |

EdgeVLN is 1.76× faster per step and uses 1.87× less energy than PyTorch + NF4.

**In simulation** (VLN-CE R2R val-unseen, 1,839 episodes)

| Model | Weights | Success rate |
|---|--:|--:|
| StreamVLN, full precision | 16.06 GB | 57.69% |
| StreamVLN, IQ4_NL | 7.94 GB | 57.31% |
| IQ4_NL + LATTE, mean of 10 training seeds | 7.94 GB + 7.5 MB | **58.19%** |
| IQ4_NL + LATTE, best seed (the one on the robot) | 7.94 GB + 7.5 MB | 58.62% |

The two LATTE rows do not include memory-token pruning. With pruning, the best seed reaches 58.56%. LATTE is
scored by replaying recorded episodes: it can only stop the robot earlier, so the steps before the stop are
unchanged.

How we got here, including what we tried and rejected: [docs/experiments.md](docs/experiments.md).

## Release status

| Item | Status |
|---|---|
| Quantization, pruning and LATTE training code | available in [`basevln`](../../tree/basevln) |
| Evaluation code and per-episode results | available in [`evaluation`](../../tree/evaluation) |
| llama.cpp driver for the Jetson | coming soon in [`deployment`](../../tree/deployment) |
| Model weights (GGUF files, LATTE head) | coming soon on Hugging Face |

Weights are never stored in this repository.

## Citation

The paper is under review. Citation details will be added here.

## Licence and credits

[CC BY-NC-SA 4.0](LICENSE), for non-commercial use. EdgeVLN builds on StreamVLN, LLaVA-NeXT, TRL and
llama.cpp; see [NOTICE.md](NOTICE.md).
