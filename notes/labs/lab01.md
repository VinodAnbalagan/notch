# Lab 01: The Baseline

Does LeWorldModel work for us, and can its planner tell us when its plan changes?

## Setup

- Code: `stable-worldmodel==0.1.1`; `third_party/le-wm` pinned at `8edfeb3`.
- Checkpoint: `quentinll/lewm-tworooms` (released). Dataset: `quentinll/lewm-tworooms` (920,809 frames, 10,000 episodes).
- GPU: NVIDIA RTX PRO 4500 Blackwell.
- Planner: CEM, 300 samples, top 30, 30 iterations, horizon 5 blocks of 5 steps, `var_scale` 1.0.
- 50 episodes, start points sampled with seed 42 (same sampling rule as le-wm's `eval.py`).
- Script: `scripts/lab01_eval.py`. Raw results: `results/lab01/`.

## Results

Success rate over 50 episodes. Offset: the goal is the dataset state this many steps after the start. Budget: environment steps allowed.

| Policy | Replanning | Offset | Budget | Success | Seconds per decision |
|---|---|---|---|---|---|
| LeWM + CEM | every 5 blocks (default) | 25 | 50 | 86% | 0.578 |
| LeWM + CEM | every block, warm start | 25 | 50 | 78% | 0.561 |
| Random actions | | 25 | 50 | 32% | |
| LeWM + CEM | every 5 blocks (default) | 100 | 150 | 10% | 0.556 |
| Random actions | | 100 | 150 | 0% | |

Plan change, every-block replanning (normalised action units):

| Measure | Median | Mean | p90 | Two unrelated plans (approx.) |
|---|---|---|---|---|
| RMS over shared steps | 0.70 | 0.77 | 1.01 | 1.4 |
| First block, Euclidean | 2.11 | 2.31 | 3.20 | 4.5 |

## Findings

1. **Short-range planning reproduces.** 86% at offset 25 / budget 50 matches the paper (about 87%) and an independent reproduction (84%, Singh, arXiv 2608.10145). Random actions reach 32% under the same protocol, so the planner adds about 54 points.
2. **Long-range planning fails.** 10% at offset 100 / budget 150 (reproduction: 14%). Caveat from the reproduction: at offset 100 the eligible episodes are mostly the data policy's timeouts, so goals there are not meaningful places.
3. **Replanning every block does not help** (78% vs 86%; a difference of 4 episodes out of 50, not significant).
4. **Plan change is noisy as configured.** In an environment with no outside events, consecutive plans differ by about half as much as two unrelated plans. Likely cause: CEM resets its spread to `var_scale = 1.0` on every solve, so the warm start only sets the centre of a full-width search.
5. **Where the plan lives.** `WorldModelPolicy` keeps the unexecuted tail of the last plan (`_next_init`) and passes it to the solver as `init_action`. With `receding_horizon = horizon` (the default) the tail is empty, so every plan starts from scratch. With `receding_horizon = 1` each plan starts from the previous tail. Both plans are read out in `RecordingCEMSolver` (tested in `tests/test_lab01.py`).
6. **Reproducibility.** The released checkpoints need `transformers < 5`: transformers 5 renamed the ViT's weights (`encoder.layer.N.attention.attention.query` to `encoder.layers.N.attention.q_proj`), and loading fails.
7. **Paper vs code.** The released Two-Room checkpoint uses 3 frames of history (`num_frames: 3`); the paper's appendix says 1.

## Consequences

- Lab 02: keep each plan short-range, where LeWM works, and put the memory gap in what is observable (information shown early, needed later).
- Lab 03: the plan-change noise floor is the make-or-break test. Candidates: a narrower search when warm-started (`var_scale` around 0.3), and a cost-based plan change (cost of the old plan under the new observation minus cost of the new plan).

## Still open

- Push-T sanity run (paper: 96%).
- Retraining from scratch: folded into Lab 02, which trains on our own diagnostic data.
- MIKASA-Robo fit (part 6).
