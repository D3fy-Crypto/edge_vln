# How EdgeVLN was designed

We started with StreamVLN at full precision: 57.69% success, but 16.06 GB of weights and 12.8 s per step on a
16 GB Jetson. Each experiment answered one question, and its answer decided the next one.

![Five experiments, with the options compared and the decision made in each](images/experiment-story.png)

Terms used below:

- **SR** (success rate): the share of episodes where the robot stops within 3 m of the goal, over the 1,839
  episodes of VLN-CE R2R val-unseen.
- **Stall**: the pause every 32 steps, when the context is cleared and 8 past frames are read again.
- **Overshoot failure**: the robot came within 3 m of the goal but ended the episode farther away.

## The five decisions

### 1. Quantize, do not prune the network

At the same file size, 4-bit models beat pruned and healed models by 9 to 10 SR points.

| Size of | Quantized SR | Pruned + healed SR | Difference | p (Holm) |
|---|--:|--:|--:|--:|
| INT8, 10.36 GB | 57.04% | 54.21% | −2.83 | 0.027 |
| IQ4_NL, 7.94 GB | 57.26% ¹ | 47.15% | −10.11 | < 0.001 |
| INT4, 7.68 GB | 57.48% | 47.91% | −9.57 | < 0.001 |
| INT2, 6.44 GB | 46.00% | 43.67% | −2.34 | 0.081 |

¹ PyTorch run with the same weights, as for the other rows. The llama.cpp run gives 57.31%.

### 2. Use llama.cpp instead of PyTorch

On the Jetson, llama.cpp + IQ4_NL needs 0.71 s and 12.6 J per step; PyTorch + NF4 needs 1.09 s and 20.8 J. This
compares two complete setups, so it does not show how much comes from the runtime and how much from the format.

### 3. Remove repeated memory tokens

Voxel pruning maps each image token to a 25 cm cube in the room and keeps the newest token per cube. It cuts
memory tokens by 41% on average and the stall from 9.20 s to 7.64 s. Dropping the same number of tokens at random
gives the same SR within noise (57.80% vs 57.59%, p = 0.81). The gain comes from having fewer tokens, not from
which ones are kept.

### 4. Save frame embeddings

The 8 past frames were already encoded once, so EdgeVLN keeps the result. With pruning, the stall falls to
4.96 s, 46% less than in step 2.

### 5. Add LATTE

LATTE reads hidden layers 22 and 28 and predicts how close the goal is and whether to stop now. It fixes 32 of the
125 overshoot failures (25.6%) and breaks 8 episodes that had succeeded. Those counts are for the best of ten
seeds, the one on the robot. Over all ten seeds the mean SR is 58.19%, against 57.31% without LATTE.

## Where each change acts

![The EdgeVLN pipeline, with the five changes marked](images/where-each-change-acts.png)

Both diagrams can be edited in [draw.io](https://app.diagrams.net): open
[images/experiments.drawio](images/experiments.drawio).

## Limits

- Robot measurements come from 5 episodes (455 steps, 11 stalls) replayed on one Jetson.
- The best seed was picked on val-unseen. Use the ten-seed mean when comparing with other methods.
- On val-seen, the 174-episode set used to set the threshold, LATTE broke 3 episodes and fixed none.
- Retraining LATTE gives slightly different heads. In one check, nine retrained seeds gained 13.7 episodes on
  average, against 15.3 for the published runs.

Every SR and p-value on this page can be recomputed with the [`evaluation`](../../../tree/evaluation) branch.
