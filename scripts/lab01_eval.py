"""Lab 01: evaluate a LeWorldModel checkpoint and record every plan it makes.

Run on the GPU machine, from the repo root:

    # LeWM's default loop: plan 5 steps ahead, execute all 5, plan again from scratch
    uv run python scripts/lab01_eval.py --env tworoom --receding-horizon 5

    # Notch's loop: execute 1 step, replan, warm-started from the leftover plan
    uv run python scripts/lab01_eval.py --env tworoom --receding-horizon 1

    # A harder protocol: goal 100 steps ahead, 150-step budget
    uv run python scripts/lab01_eval.py --env tworoom --goal-offset 100 --eval-budget 150

    # Random-action baseline (no model, no planner)
    uv run python scripts/lab01_eval.py --env tworoom --policy random

    # Our own retrained checkpoint (path under $STABLEWM_HOME/checkpoints)
    uv run python scripts/lab01_eval.py --env tworoom \
        --checkpoint tworoom_retrain/weights_epoch_10.pt

Writes to results/lab01/:
    <run>.json       settings, success rate, planning time, plan-change statistics
    <run>_plans.pt   every plan the solver made (for Lab 03; planner runs only)
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering on a server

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

from notch.planning.recording import RecordingCEMSolver
from notch.signals.plan_change import first_step_change, plan_change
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
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--env", choices=sorted(ENV_SPECS), default="tworoom")
    parser.add_argument(
        "--policy",
        choices=["cem", "random"],
        default="cem",
        help="cem: LeWM with the CEM planner. random: uniform random actions, a floor to beat.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Hugging Face repo id, or a path under $STABLEWM_HOME/checkpoints. "
        "Default: the released checkpoint for --env.",
    )
    parser.add_argument(
        "--receding-horizon",
        type=int,
        default=HORIZON,
        help="Model steps executed before replanning: 5 is LeWM's default, 1 replans every step.",
    )
    parser.add_argument(
        "--goal-offset",
        type=int,
        default=GOAL_OFFSET,
        help="The goal is the dataset state this many steps after the start (repo config: 25).",
    )
    parser.add_argument(
        "--eval-budget",
        type=int,
        default=EVAL_BUDGET,
        help="Environment steps allowed to reach the goal (repo config: 50).",
    )
    parser.add_argument("--num-eval", type=int, default=50, help="Number of episodes.")
    parser.add_argument("--cem-iters", type=int, default=30, help="CEM iterations per plan.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video", action="store_true", help="Save one video per episode.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "lab01")
    return parser.parse_args()


def run_name_for(args: argparse.Namespace) -> str:
    """A file name that records every setting that changes the result."""
    name = f"{args.env}_{args.policy}"
    if args.policy == "cem":
        name += f"_rh{args.receding_horizon}"
    name += f"_off{args.goal_offset}_b{args.eval_budget}_seed{args.seed}"
    if args.checkpoint:
        name += "_" + Path(args.checkpoint).parent.name
    return name


def summarise(records: list[dict]) -> dict:
    """Planning time per decision and plan-change statistics from the solver's records."""
    total_seconds = sum(r["seconds"] for r in records)
    decisions = sum(r["n_envs"] for r in records)
    summary = {
        "solver_calls": len(records),
        "decisions": decisions,
        # The solver plans for one environment at a time (batch_size=1),
        # so this is the time one robot waits for one plan.
        "seconds_per_decision": total_seconds / decisions,
    }

    warm = [r for r in records if r["prev_plan"] is not None]
    summary["warm_started_calls"] = len(warm)
    if warm:
        change = torch.cat([plan_change(r["prev_plan"], r["new_plan"]) for r in warm])
        first = torch.cat([first_step_change(r["prev_plan"], r["new_plan"]) for r in warm])
        for name, values in [("plan_change", change), ("first_step_change", first)]:
            v = values.numpy()
            summary[name] = {
                "mean": float(v.mean()),
                "median": float(np.median(v)),
                "p90": float(np.percentile(v, 90)),
                "max": float(v.max()),
            }
    return summary


def build_planner(args: argparse.Namespace, spec: dict, process: dict, device: str):
    """LeWM plus the recording CEM solver, wrapped in stable-worldmodel's policy."""
    # Checkpoints we train ourselves name le-wm's own classes (jepa.JEPA),
    # so le-wm's folder must be importable.
    sys.path.insert(0, str(LEWM_CODE))
    model = swm.wm.utils.load_pretrained(args.checkpoint or spec["checkpoint"])
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True

    solver = RecordingCEMSolver(
        model=model,
        batch_size=1,
        num_samples=300,
        var_scale=1.0,
        n_steps=args.cem_iters,
        topk=30,
        device=device,
        seed=args.seed,
    )
    config = swm.PlanConfig(
        horizon=HORIZON,
        receding_horizon=args.receding_horizon,
        action_block=ACTION_BLOCK,
        warm_start=True,
    )
    transform = {"pixels": image_transform(), "goal": image_transform()}
    policy = swm.policy.WorldModelPolicy(
        solver=solver, config=config, process=process, transform=transform
    )
    return policy, solver


def main() -> None:
    args = parse_args()
    spec = ENV_SPECS[args.env]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_name = run_name_for(args)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Data: start states, goals and normalisation statistics all come from the dataset.
    dataset = swm.data.HDF5Dataset(spec["dataset"], keys_to_cache=spec["keys_to_cache"])
    episodes, start_steps = sample_eval_starts(
        dataset, args.num_eval, args.goal_offset, args.seed
    )

    # 2. Policy: the LeWM planner, or random actions as a baseline.
    solver = None
    if args.policy == "cem":
        process = fit_normalizers(dataset, spec["keys_to_cache"])
        policy, solver = build_planner(args, spec, process, device)
    else:
        policy = swm.policy.RandomPolicy(seed=args.seed)

    # 3. Environments: one per evaluation episode, all stepped together.
    world = swm.World(
        env_name=spec["env_name"],
        num_envs=args.num_eval,
        max_episode_steps=2 * args.eval_budget,
        image_shape=(224, 224),
    )
    world.set_policy(policy)
    if args.policy == "random":
        policy.set_seed(args.seed)  # seeds the action space, which needs the env attached

    # 4. Run.
    start = time.perf_counter()
    metrics = world.evaluate(
        dataset=dataset,
        episodes_idx=episodes,
        start_steps=start_steps,
        goal_offset=args.goal_offset,
        eval_budget=args.eval_budget,
        callables=spec["callables"],
        video=args.out / f"{run_name}_videos" if args.video else None,
    )
    wall_seconds = time.perf_counter() - start

    # 5. Save and report.
    summary = summarise(solver.records) if solver is not None else {}
    result = {
        "run": run_name,
        "settings": {
            **vars(args),
            "out": str(args.out),
            "checkpoint": (args.checkpoint or spec["checkpoint"]) if solver else None,
            "device": device,
        },
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "success_rate": float(metrics["success_rate"]),
        "episode_successes": np.asarray(metrics["episode_successes"]).astype(bool).tolist(),
        "wall_seconds": wall_seconds,
        **summary,
    }
    (args.out / f"{run_name}.json").write_text(json.dumps(result, indent=2))
    if solver is not None:
        torch.save(solver.records, args.out / f"{run_name}_plans.pt")

    print(f"\n{run_name}")
    print(f"  success rate:          {result['success_rate']:.1f}%")
    print(f"  wall time:             {wall_seconds:.0f} s")
    if summary:
        print(f"  seconds per decision:  {summary['seconds_per_decision']:.3f}")
        warm, calls = summary["warm_started_calls"], summary["solver_calls"]
        print(f"  warm-started plans:    {warm} of {calls}")
        if "plan_change" in summary:
            print(f"  plan change, median:   {summary['plan_change']['median']:.3f}")
    print(f"  saved to {args.out}")


if __name__ == "__main__":
    main()
