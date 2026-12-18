# EdgeVLN · `deployment`

Run EdgeVLN on an NVIDIA Jetson Orin NX with 16 GB of memory.

[Overview](../../tree/main) · [basevln](../../tree/basevln) · [evaluation](../../tree/evaluation) · **deployment**

> **Coming soon.** The llama.cpp driver has not been uploaded yet, so there is nothing to build on this branch
> today. This page describes what will be here. Model files will be on Hugging Face, not in git.

## What will be released

| Item | Where | Status |
|---|---|---|
| llama.cpp driver: source, build files and instructions | [`llama.cpp/`](llama.cpp) | coming soon |
| Language model, IQ4_NL GGUF (7.04 GB) | Hugging Face | coming soon |
| Vision encoder and projector GGUF (0.90 GB) | Hugging Face | coming soon |
| LATTE head (7.5 MB) | Hugging Face | coming soon |
| Replay episodes for speed and power tests | to be decided | coming soon |

## How it will work

The driver is one program that loads the two GGUF files and the LATTE head, then waits for requests over HTTP. The
robot sends a camera frame, depth, pose and the instruction, and gets back the next action.

| Feature | What it does | Default in EdgeVLN |
|---|---|---|
| IQ4_NL weights | 4-bit feed-forward layers; the rest stays at 16 bits | on |
| Embedding reuse | saves the embeddings of up to 64 frames, so past frames are not encoded again | on |
| Voxel pruning | drops repeated views of the same 25 cm cube from the memory | on |
| LATTE | can stop the robot before the model does | on, threshold 0.31 |

## Expected performance

Jetson Orin NX 16 GB, average of 5 replayed episodes:

| Configuration | Time per step | Pause every 32 steps | Energy per step | Peak memory |
|---|--:|--:|--:|--:|
| IQ4_NL | 0.711 s | 9.20 s | 12.57 J | 10.49 GiB |
| + voxel pruning | 0.680 s | 7.64 s | 12.12 J | 10.39 GiB |
| + embedding reuse | 0.618 s | 4.96 s | 11.08 J | 10.55 GiB |
| + LATTE (EdgeVLN) | 0.619 s | 5.00 s | 11.15 J | 10.69 GiB |

The full-precision model does not fit on the GPU: with 20 layers on the GPU and the rest on the CPU, it needs
12.8 s per step.

## Until then

- Evaluate or quantize the model on a workstation: [`evaluation`](../../tree/evaluation) and
  [`basevln`](../../tree/basevln).
- Train a LATTE head and convert it to the driver's format: `latte/export_head.py` in `basevln`.

Licence: [CC BY-NC-SA 4.0](LICENSE). Credits: [NOTICE.md](NOTICE.md).
