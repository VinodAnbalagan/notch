"""Lab 01: evaluate a LeWorldModel checkpoint and record every plan it makes.

Run on the GPU machine, from the repo root:

    uv run python scripts/lab01_eval.py --env tworoom --receding-horizon 5
    uv run python scripts/lab01_eval.py --env tworoom --receding-horizon 1

Writes to results/lab01/:
    <run>.json       settings, success rate, planning time, plan-change statistics
    <run>_plans.pt   every plan the solver made (for Lab 03)
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering on a server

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

REPO_ROOT = Path(__file__).resolve().parents[1]
LEWM_CODE = REPO_ROOT / "third_party" / "le-wm"


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--env", choices=sorted(ENV_SPECS), default="tworoom")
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
    parser.add_argument("--num-eval", type=int, default=50, help="Number of episodes.")
    parser.add_argument("--cem-iters", type=int, default=30, help="CEM iterations per plan.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video", action="store_true", help="Save one video per episode.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "lab01")
    return parser.parse_args()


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


def main() -> None:
    args = parse_args()
    spec = ENV_SPECS[args.env]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = args.checkpoint or spec["checkpoint"]
    run_name = f"{args.env}_rh{args.receding_horizon}_seed{args.seed}"
    if args.checkpoint:
        run_name += "_" + Path(args.checkpoint).parent.name
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Data: start states, goals and normalisation statistics all come from the dataset.
    dataset = swm.data.HDF5Dataset(spec["dataset"], keys_to_cache=spec["keys_to_cache"])
    process = fit_normalizers(dataset, spec["keys_to_cache"])
    episodes, start_steps = sample_eval_starts(dataset, args.num_eval, GOAL_OFFSET, args.seed)

    # 2. Model. Checkpoints we train ourselves name le-wm's own classes
    #    (jepa.JEPA), so le-wm's folder must be importable.
    sys.path.insert(0, str(LEWM_CODE))
    model = swm.wm.utils.load_pretrained(checkpoint)
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True

    # 3. Planner: CEM with the paper's settings, wrapped so it records every plan.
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

    # 4. Environments: one per evaluation episode, all stepped together.
    world = swm.World(
        env_name=spec["env_name"],
        num_envs=args.num_eval,
        max_episode_steps=2 * EVAL_BUDGET,
        image_shape=(224, 224),
    )
    world.set_policy(policy)

    # 5. Run.
    start = time.perf_counter()
    metrics = world.evaluate(
        dataset=dataset,
        episodes_idx=episodes,
        start_steps=start_steps,
        goal_offset=GOAL_OFFSET,
        eval_budget=EVAL_BUDGET,
        callables=spec["callables"],
        video=args.out / f"{run_name}_videos" if args.video else None,
    )
    wall_seconds = time.perf_counter() - start

    # 6. Save and report.
    summary = summarise(solver.records)
    result = {
        "run": run_name,
        "settings": {
            **vars(args),
            "out": str(args.out),
            "checkpoint": checkpoint,
            "device": device,
        },
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "success_rate": float(metrics["success_rate"]),
        "episode_successes": np.asarray(metrics["episode_successes"]).astype(bool).tolist(),
        "wall_seconds": wall_seconds,
        **summary,
    }
    (args.out / f"{run_name}.json").write_text(json.dumps(result, indent=2))
    torch.save(solver.records, args.out / f"{run_name}_plans.pt")

    print(f"\n{run_name}")
    print(f"  success rate:          {result['success_rate']:.1f}%")
    print(f"  seconds per decision:  {summary['seconds_per_decision']:.3f}")
    print(f"  warm-started plans:    {summary['warm_started_calls']} of {summary['solver_calls']}")
    if "plan_change" in summary:
        print(f"  plan change, median:   {summary['plan_change']['median']:.3f}")
    print(f"  saved to {args.out}")


if __name__ == "__main__":
    main()

