"""Lab 03a: can plan change tell an outside event from the planner's own noise?

Run on the GPU machine, from the repo root (about 30 to 40 minutes):

    uv run python scripts/lab03a_signal_check.py

For each warm-start search width (default 1.0, 0.3, 0.1):
  - 100 Two-Room episodes, replanning every block with a warm start.
  - Half the episodes (chosen at random) get an event: at step 7 the agent is
    teleported far from where it was. The rest are controls.
  - At every warm-started replan, five plan-change measures are logged.
  - At the replan right after the event (step 10), each episode is re-solved
    with 3 other seeds from the identical state: pure solver noise.

Headline number: AUROC of each measure for "event" vs "control" at step 10
(0.5 = coin flip, 1.0 = perfect separation).

Writes results/lab03a/<run>.json (summary) and <run>_rows.json (every replan).
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

# Cap CPU threads. Environments and image transforms run many tiny CPU ops;
# on large shared machines PyTorch's default (one thread per core) makes them crawl.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch
from sklearn.metrics import roc_auc_score

from notch.planning.probing import MEASURES, ProbingCEMSolver, TeleportPolicy
from notch.utils.eval_setup import (
    ACTION_BLOCK,
    ENV_SPECS,
    EVAL_BUDGET,
    GOAL_OFFSET,
    HORIZON,
    fit_normalizers,
    image_transform,
    sample_eval_starts,
)

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))

REPO_ROOT = Path(__file__).resolve().parents[1]
LEWM_CODE = REPO_ROOT / "third_party" / "le-wm"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", choices=["tworoom"], default="tworoom")
    p.add_argument("--warm-var-scales", type=float, nargs="+", default=[1.0, 0.3, 0.1])
    p.add_argument("--num-eval", type=int, default=100)
    p.add_argument("--teleport-step", type=int, default=7)
    p.add_argument("--probe-step", type=int, default=10)
    p.add_argument("--n-probe-seeds", type=int, default=3)
    p.add_argument("--min-jump", type=float, default=40.0,
                   help="Minimum teleport distance from the agent and from the target.")
    p.add_argument("--cem-iters", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "lab03a")
    return p.parse_args()


def auroc(labels: np.ndarray, values: np.ndarray) -> float | None:
    ok = ~np.isnan(values)
    if len(np.unique(labels[ok])) < 2:
        return None
    return float(roc_auc_score(labels[ok], values[ok]))


def summarise(rows, probe_rows, event_envs, teleported, successes, probe_step):
    """AUROC per measure at the probe step, group medians, solver-noise share, success."""
    at = [r for r in rows if r["step"] == probe_step]
    label = np.array([r["env"] in teleported for r in at])
    control = np.array([r["env"] not in event_envs for r in at])
    keep = label | control  # drop event envs that finished before the teleport
    out = {"n_event": int(label[keep].sum()), "n_control": int(control[keep].sum()),
           "measures": {}}
    for m in MEASURES:
        v = np.array([r.get(m, np.nan) for r in at], dtype=float)[keep]
        lab = label[keep]
        noise = np.array([p.get(m, np.nan) for p in probe_rows
                          if p["env"] not in event_envs], dtype=float)
        ctrl_median = float(np.nanmedian(v[~lab])) if (~lab).any() else None
        out["measures"][m] = {
            "auroc": auroc(lab, v),
            "median_event": float(np.nanmedian(v[lab])) if lab.any() else None,
            "median_control": ctrl_median,
            # Same state, same warm start, other seeds: how big is pure solver noise?
            "median_seed_noise": float(np.nanmedian(noise)) if len(noise) else None,
        }
    s = np.asarray(successes, dtype=bool)
    ev = np.array([i in event_envs for i in range(len(s))])
    out["success_control"] = float(s[~ev].mean() * 100)
    out["success_event"] = float(s[ev].mean() * 100)
    out["jump_median"] = float(np.median([t["jump"] for t in teleported.values()])) \
        if teleported else None
    return out


def main() -> None:
    args = parse_args()
    spec = ENV_SPECS[args.env]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    dataset = swm.data.HDF5Dataset(spec["dataset"], keys_to_cache=spec["keys_to_cache"])
    process = fit_normalizers(dataset, spec["keys_to_cache"])
    episodes, start_steps = sample_eval_starts(dataset, args.num_eval, GOAL_OFFSET, args.seed)

    rng = np.random.default_rng(args.seed)
    event_envs = set(rng.choice(args.num_eval, size=args.num_eval // 2, replace=False).tolist())
    proprio = dataset.get_col_data("proprio")
    pool = proprio[rng.choice(len(proprio), size=5000, replace=False)]

    sys.path.insert(0, str(LEWM_CODE))
    model = swm.wm.utils.load_pretrained(spec["checkpoint"])
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True

    table = []
    for wvs in args.warm_var_scales:
        run = f"{args.env}_wvs{wvs}_tp{args.teleport_step}_n{args.num_eval}_seed{args.seed}"
        print(f"\n=== {run}")
        solver = ProbingCEMSolver(
            model=model, batch_size=1, num_samples=300, var_scale=1.0,
            n_steps=args.cem_iters, topk=30, device=device, seed=args.seed,
            warm_var_scale=wvs, n_probe_seeds=args.n_probe_seeds,
        )
        config = swm.PlanConfig(horizon=HORIZON, receding_horizon=1,
                                action_block=ACTION_BLOCK, warm_start=True)
        transform = {"pixels": image_transform(), "goal": image_transform()}
        policy = TeleportPolicy(
            solver=solver, config=config, process=process, transform=transform,
            teleport_step=args.teleport_step, event_envs=event_envs, pool=pool,
            min_jump=args.min_jump, probe_step=args.probe_step, seed=args.seed,
        )
        world = swm.World(env_name=spec["env_name"], num_envs=args.num_eval,
                          max_episode_steps=2 * EVAL_BUDGET, image_shape=(224, 224))
        world.set_policy(policy)

        start = time.perf_counter()
        metrics = world.evaluate(dataset=dataset, episodes_idx=episodes,
                                 start_steps=start_steps, goal_offset=GOAL_OFFSET,
                                 eval_budget=EVAL_BUDGET, callables=spec["callables"])
        wall = time.perf_counter() - start
        world.close()

        summary = summarise(solver.rows, solver.probe_rows, event_envs, policy.teleported,
                            metrics["episode_successes"], args.probe_step)
        summary.update({"run": run, "warm_var_scale": wvs, "wall_seconds": wall,
                        "settings": {**vars(args), "out": str(args.out)},
                        "gpu": torch.cuda.get_device_name() if device == "cuda" else None})
        (args.out / f"{run}.json").write_text(json.dumps(summary, indent=2))
        (args.out / f"{run}_rows.json").write_text(json.dumps({
            "rows": solver.rows, "probe_rows": solver.probe_rows,
            "event_envs": sorted(event_envs),
            "teleported": {str(k): v for k, v in policy.teleported.items()},
            "episode_successes": np.asarray(metrics["episode_successes"]).astype(bool).tolist(),
        }))
        table.append(summary)

        print(f"  events {summary['n_event']}, controls {summary['n_control']}, "
              f"median jump {summary['jump_median']}")
        print(f"  success: control {summary['success_control']:.0f}%, "
              f"event {summary['success_event']:.0f}%   ({wall:.0f} s)")
        print(f"  {'measure':12s} {'AUROC':>6s} {'event':>9s} {'control':>9s} {'seed noise':>11s}")
        for m, v in summary["measures"].items():
            a = "  n/a" if v["auroc"] is None else f"{v['auroc']:.2f}"
            fmt = lambda x: "n/a" if x is None else f"{x:.3g}"  # noqa: E731
            print(f"  {m:12s} {a:>6s} {fmt(v['median_event']):>9s} "
                  f"{fmt(v['median_control']):>9s} {fmt(v['median_seed_noise']):>11s}")

    print("\nAUROC, event vs control, by warm-start width")
    print("  " + "measure".ljust(12) + "".join(f"{s['warm_var_scale']:>8}" for s in table))
    for m in MEASURES:
        cells = []
        for s in table:
            a = s["measures"][m]["auroc"]
            cells.append("     n/a" if a is None else f"{a:8.2f}")
        print("  " + m.ljust(12) + "".join(cells))


if __name__ == "__main__":
    main()
