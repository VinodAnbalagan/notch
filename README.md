# Notch

**What does a change of plan measure?**

A case study on a latent world-model planner. I tested whether a planner's changes of plan could mark the moments worth remembering. Plan change does detect a real outside event, but when nothing happens it is still large: partly solver randomness, partly the planner revising its own view. As a memory signal, it would fire on the planner's own uncertainty as readily as on the world.

**Read the write-up:** [vinodanbalagan.github.io/notch](https://vinodanbalagan.github.io/notch/)

| | |
|---|---|
| Status | Complete (case study) |
| Author | Vinod Anbalagan |
| Model | [LeWorldModel](https://arxiv.org/abs/2603.19312) (released Two-Room checkpoint) |
| Environment | Two-Room (2D navigation), via [stable-worldmodel](https://pypi.org/project/stable-worldmodel/) 0.1.1 |

---

## The question

A robot with a small memory has to choose what to store. The common rule is surprise: store a moment when the world model predicted it badly. But surprise fires on anything unexpected, relevant or not. Notch tested an alternative: store a moment when it changes the plan. Before building any memory, I tested whether plan change actually responds to events in the world.

## What I found

**1. The base model reproduces, at short range.** On the official Two-Room protocol (goal 25 steps ahead, 50-step budget, 50 episodes), LeWM succeeds in 86% of episodes, against about 87% in the paper and 84% in an [independent reproduction](https://arxiv.org/abs/2608.10145). Random actions reach 32%. With the goal 100 steps ahead, success falls to 10%.

**2. Plans move even when nothing happens.** Replanning every block, each new plan moves about 30% of the way to an unrelated plan (median 0.70 against 2.38), and more in episodes that go on to fail (p = 0.000004).

**3. Why: the flat valley.** LeWM's planning cost judges only where a plan ends. Many different plans end in the same place, so the sampling planner (CEM) picks a different, equally good plan each time. Comparing plans by their actions measures mostly that randomness.

**4. The test.** In 100 episodes, half chosen at random had the agent teleported mid-episode; the rest had no event. At the first replan after the teleport, five measures of plan change were compared, and each episode was also re-planned from the identical state with other random seeds to measure pure solver noise.

| Measure | AUROC, teleport vs no event [95% CI] | No-event replans above solver noise | Teleports above solver noise |
|---|---|---|---|
| Regret | 0.93 [0.86, 0.98] | 81% | 100% |
| Endpoint | 0.93 [0.86, 0.98] | 58% | 100% |
| Action RMS | 0.90 [0.82, 0.97] | 0% | 26% |
| Net move | 0.89 [0.80, 0.96] | 8% | 60% |
| First block | 0.72 [0.59, 0.83] | 0% | 3% |

*Regret* is the cost of the old plan minus the cost of the new plan, both judged from the current observation: how much worse it is to keep the old plan.

**5. Two sources of change when nothing happens.** In action space, no-event plan change is entirely solver randomness, and an honest threshold misses three teleports in four. In cost space, the randomness is gone and every teleport is caught, but most no-event replans still show real regret, increasingly so later in the episode (2% to 6% exceed a typical teleport early on, 13% to 33% later). Plan change measures the planner's uncertainty as much as the world.

<p align="center">
  <img src="results/lab03a/figures/06_noise_sources.png" alt="Seed noise, no-event and teleport plan change in action space and cost space" width="90%">
</p>

## Scope

One environment, one released checkpoint, one evaluation seed, and one kind of event (a large teleport). Two-Room has no distractors, so the original comparison, plan change against surprise on irrelevant events, was not possible here, and no surprise baseline was run. This is a careful case study, not a general result. Testing generality would need a second environment (Push-T), more seeds, a surprise baseline, and events of different sizes and relevance.

## Reproduce

Requirements: Python 3.10 and [uv](https://docs.astral.sh/uv/). Evaluation needs a CUDA GPU; analysis runs on a laptop.

```bash
git clone --recurse-submodules https://github.com/VinodAnbalagan/notch.git
cd notch
uv sync
uv run pytest -q
```

On a fresh cloud GPU (tested on RunPod), `scripts/runpod_setup.sh` installs everything and downloads the Two-Room dataset (3.4 GB).

| Step | Command | Output |
|---|---|---|
| Baseline runs | `uv run python scripts/lab01_eval.py --env tworoom --receding-horizon 5` (see the script's help for the other runs) | `results/lab01/*.json` |
| Baseline figures | `uv run python scripts/lab01_analyze.py` | `results/lab01/figures/` |
| Plan-change test | `uv run python scripts/lab03a_signal_check.py --warm-var-scales 1.0` | `results/lab03a/*_rows.json` |
| Plan-change analysis | `uv run python scripts/lab03a_analyze.py` | `results/lab03a/analysis.json`, `figures/` |

All logged results are in `results/`, so both analysis scripts run without a GPU. Planning with a fixed seed is deterministic. Two details matter for reproducing:

- The released LeWM checkpoints need `transformers < 5`, which renamed the vision model's layers (pinned in `pyproject.toml`).
- On machines with many CPU cores, the scripts cap PyTorch's CPU threads; without the cap, the simulation can run 40 times slower.

## Repository

```
notch/
├── src/notch/
│   ├── planning/   recording and probing CEM solvers, teleport policy
│   ├── signals/    plan-change measures
│   └── utils/      evaluation setup, matching LeWM's eval.py
├── scripts/        evaluation, experiment and analysis scripts
├── tests/          known-answer tests (CPU only)
├── results/        logged runs and figures
├── notes/labs/     lab notes
├── site/           the write-up page
└── third_party/le-wm   LeWorldModel's code, pinned at 8edfeb3
```

## Use of AI tools

I set the research question, made the design and go/no-go decisions, ran every experiment and reviewed every result. Claude (Anthropic) wrote most of the code and analysis under my direction and helped draft the write-up.

## References

- Maes, Le Lidec, Scieur, LeCun, Balestriero (2026). *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels.* [arXiv 2603.19312](https://arxiv.org/abs/2603.19312).
- Singh (2026). *The Evaluation Protocol Determines the Result: An Independent Reproduction of LeWorldModel on TwoRoom.* [arXiv 2608.10145](https://arxiv.org/abs/2608.10145).
