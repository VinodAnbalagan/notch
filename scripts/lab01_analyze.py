"""Lab 01 analysis: figures and tables from the logged runs, in one command.

    uv run python scripts/lab01_analyze.py            # reads and writes results/lab01/

Writes results/lab01/figures/*.png and prints the tables used in notes/labs/lab01.md.

The solver logs one record per solve call, with a row per environment still
running, but not which environment each row belongs to. We recover that from
the warm start: a row's warm start is an exact copy of the tail of its own
previous plan, so rows can be matched call to call.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from notch.signals.plan_change import first_step_change, plan_change  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# Validated categorical pair (colour-blind safe); orange always gets a direct label.
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
INK, INK_2 = "#191919", "#666666"
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
    }
)


# --- loading ------------------------------------------------------------------


def load_run(results: Path, name: str) -> dict:
    run = json.loads((results / f"{name}.json").read_text())
    plans = results / f"{name}_plans.pt"
    run["records"] = torch.load(plans, weights_only=False) if plans.exists() else None
    return run


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (better than +-2 SE for small n)."""
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def track_envs(records: list[dict]) -> list[np.ndarray]:
    """Environment id of every row in every solve call.

    Call 0 has every environment in order. In each later call, a row belongs to
    the environment whose previous plan, minus its first block, equals the row's
    warm start.
    """
    ids = [np.arange(records[0]["n_envs"])]
    for prev, cur in zip(records[:-1], records[1:]):
        tails = prev["new_plan"][:, 1:]  # (n_prev, H-1, D)
        warm = cur["prev_plan"]  # (n_cur, H-1, D)
        dist = (warm[:, None] - tails[None]).abs().amax(dim=(2, 3))  # (n_cur, n_prev)
        match = dist.argmin(dim=1)
        if not torch.all(dist.min(dim=1).values < 1e-5):
            raise ValueError("a warm start matched no previous plan exactly")
        ids.append(ids[-1][match.numpy()])
    return ids


# --- per-step table for an every-step replanning run ----------------------------


def step_table(run: dict) -> dict[str, np.ndarray]:
    """One row per (environment, solve call): plan change, first-step change, cost."""
    records = run["records"]
    ids = track_envs(records)
    success = np.array(run["episode_successes"])
    rows = {"env": [], "call": [], "change": [], "first": [], "cost": []}
    for k, (rec, env) in enumerate(zip(records, ids)):
        cost = np.array([float(c) for c in rec["cost"]])
        if rec["prev_plan"] is not None:
            change = plan_change(rec["prev_plan"], rec["new_plan"]).numpy()
            first = first_step_change(rec["prev_plan"], rec["new_plan"]).numpy()
        else:
            change = first = np.full(len(env), np.nan)
        rows["env"] += env.tolist()
        rows["call"] += [k] * len(env)
        rows["change"] += change.tolist()
        rows["first"] += first.tolist()
        rows["cost"] += cost.tolist()
    table = {k: np.array(v) for k, v in rows.items()}
    table["success"] = success[table["env"]]
    return table


def unrelated_plan_change(records: list[dict], seed: int = 0) -> np.ndarray:
    """Plan change between two different environments' plans in the same call.

    The reference for "two unrelated plans": same planner, same moment, nothing in common.
    """
    rng = np.random.default_rng(seed)
    out = []
    for rec in records[1:]:
        plans = rec["new_plan"]
        n = plans.shape[0]
        if n < 2:
            continue
        a = rng.integers(0, n, size=200)
        b = (a + rng.integers(1, n, size=200)) % n  # always a different environment
        out.append(plan_change(plans[a, 1:], plans[b]).numpy())
    return np.concatenate(out)


# --- figures --------------------------------------------------------------------


def fig_success(runs: dict, out: Path) -> None:
    groups = [
        ("Goal 25 steps ahead, 50-step budget", [
            ("LeWM, replan every 5 blocks", "cem_rh5_25"),
            ("LeWM, replan every block", "cem_rh1_25"),
            ("Random actions", "random_25"),
        ]),
        ("Goal 100 steps ahead, 150-step budget", [
            ("LeWM, replan every 5 blocks", "cem_rh5_100"),
            ("Random actions", "random_100"),
        ]),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2]})
    for ax, (title, bars) in zip(axes, groups):
        labels = [b[0] for b in bars][::-1]
        for y, (_, key) in enumerate(bars[::-1]):
            r = runs[key]
            n = len(r["episode_successes"])
            s = int(sum(r["episode_successes"]))
            lo, hi = wilson(s, n)
            colour = GREY if key.startswith("random") else BLUE
            ax.barh(y, s / n * 100, height=0.55, color=colour)
            ax.errorbar(s / n * 100, y, xerr=[[s / n * 100 - lo * 100], [hi * 100 - s / n * 100]],
                        fmt="none", ecolor=INK, elinewidth=1, capsize=3)
            ax.text(hi * 100 + 2, y, f"{s / n:.0%}  ({s}/{n})", va="center", color=INK, fontsize=9)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlim(0, 115)
        ax.set_xticks([0, 25, 50, 75, 100])
        if ax is axes[-1]:
            ax.set_xlabel("Success rate (%), 95% interval")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
    fig.suptitle("LeWM on Two-Room: strong at short range, weak at long range",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "01_success.png", bbox_inches="tight")
    plt.close(fig)


def fig_running(runs: dict, out: Path) -> None:
    """Episodes still running (goal not yet reached) against environment steps."""
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for key, label, colour, every in [
        ("cem_rh1_25", "Replan every block", ORANGE, 5),
        ("cem_rh5_25", "Replan every 5 blocks", BLUE, 25),
    ]:
        counts = [r["n_envs"] for r in runs[key]["records"]]
        steps = [k * every for k in range(len(counts))]
        failures = len(runs[key]["episode_successes"]) - sum(runs[key]["episode_successes"])
        steps, counts = steps + [50], counts + [failures]
        ax.step(steps, counts, where="post", color=colour, linewidth=2)
        ax.text(51, failures, f"{label}: {failures} never arrive", va="center",
                color=INK, fontsize=9)
    ax.set_xlim(0, 80)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_ylim(0, 52)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Episodes still running")
    ax.set_title("When episodes reach the goal (goal 25 steps ahead)", loc="left")
    fig.tight_layout()
    fig.savefig(out / "02_episodes_running.png", bbox_inches="tight")
    plt.close(fig)


def fig_plan_change(table: dict, unrelated: np.ndarray, out: Path) -> None:
    """Plan change per replan, by outcome, against the unrelated-plans reference."""
    ok = ~np.isnan(table["change"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [2, 3]})

    ax = axes[0]
    data = [table["change"][ok & table["success"]], table["change"][ok & ~table["success"]],
            unrelated]
    labels = [
        "Episodes that\nreach the goal",
        "Episodes that\nfail",
        "Two different\nepisodes' plans",
    ]
    colours = [BLUE, ORANGE, GREY]
    parts = ax.violinplot(data, showextrema=False, widths=0.8)
    for body, c in zip(parts["bodies"], colours):
        body.set_facecolor(c)
        body.set_alpha(0.55)
        body.set_edgecolor("none")
    for i, (d, c) in enumerate(zip(data, colours), start=1):
        ax.hlines(np.median(d), i - 0.25, i + 0.25, color=INK, linewidth=2)
        ax.text(i + 0.3, np.median(d), f"{np.median(d):.2f}", va="center", fontsize=9, color=INK)
    ax.set_xticks([1, 2, 3], labels)
    ax.set_ylabel("Plan change (RMS, normalised actions)")
    ax.set_title("Plan change per replan", loc="left")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    for success, colour, name in [(True, BLUE, "reach the goal"), (False, ORANGE, "fail")]:
        m = ok & (table["success"] == success)
        calls = np.unique(table["call"][m])
        med = [np.median(table["change"][m & (table["call"] == c)]) for c in calls]
        jitter = np.random.default_rng(1).uniform(-0.15, 0.15, m.sum())
        ax.scatter(table["call"][m] * 5 + jitter * 5, table["change"][m], s=10, color=colour,
                   alpha=0.45, linewidths=0)
        ax.plot(calls * 5, med, color=colour, linewidth=2, marker="o", markersize=5)
        ax.text(calls[-1] * 5 + 1.5, med[-1], name, va="center", fontsize=9, color=INK)
    ax.axhline(np.median(unrelated), color=GREY, linestyle="--", linewidth=1.2)
    ax.text(5, np.median(unrelated) + 0.04, "two different episodes' plans (median)",
            fontsize=9, color=INK_2)
    ax.set_xlim(2, 55)
    ax.set_xlabel("Environment step of the replan")
    ax.set_ylabel("Plan change")
    ax.set_title("Over the episode (dots: replans, lines: medians)", loc="left")
    fig.suptitle("With nothing happening in the world, plans still move a lot at every replan",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "03_plan_change.png", bbox_inches="tight")
    plt.close(fig)


def fig_cost(table: dict, runs: dict, out: Path) -> None:
    """Planner cost (latent distance to the goal) over the episode, and vs plan change."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    for env in np.unique(table["env"]):
        m = table["env"] == env
        colour = BLUE if table["success"][m][0] else ORANGE
        ax.plot(table["call"][m] * 5, table["cost"][m], color=colour, linewidth=1, alpha=0.6)
    far = [float(np.mean([float(c) for c in r["cost"]])) for r in runs["cem_rh5_100"]["records"]]
    ax.axhline(np.mean(far), color=GREY, linestyle="--", linewidth=1.2)
    ax.text(1, np.mean(far) + 3, "goal 100 steps ahead (mean)", fontsize=9, color=INK_2)
    ax.plot([], [], color=BLUE, label="reach the goal")
    ax.plot([], [], color=ORANGE, label="fail")
    ax.legend(loc="upper right")
    ax.set_xlabel("Environment step of the replan")
    ax.set_ylabel("Cost of the chosen plan")
    ax.set_title("Cost per episode (replan every block)", loc="left")

    ax = axes[1]
    ok = ~np.isnan(table["change"])
    for success, colour in [(True, BLUE), (False, ORANGE)]:
        m = ok & (table["success"] == success)
        ax.scatter(table["cost"][m], table["change"][m], s=12, color=colour, alpha=0.55,
                   linewidths=0, label="reach the goal" if success else "fail")
    rho, p = stats.spearmanr(table["cost"][ok], table["change"][ok])
    ax.legend(loc="upper center")
    ax.set_xlabel("Cost of the chosen plan")
    ax.set_ylabel("Plan change")
    ax.set_title(f"Plan change against cost (Spearman rho = {rho:.2f}, p = {p:.1g})",
                 loc="left")
    fig.suptitle("Failing episodes have erratic costs: the planner keeps losing the goal",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "04_cost.png", bbox_inches="tight")
    plt.close(fig)


# --- main -----------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results" / "lab01")
    args = parser.parse_args()
    figures = args.results / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    names = {
        "cem_rh5_25": "tworoom_cem_rh5_off25_b50_seed42",
        "cem_rh1_25": "tworoom_cem_rh1_off25_b50_seed42",
        "random_25": "tworoom_random_off25_b50_seed42",
        "cem_rh5_100": "tworoom_cem_rh5_off100_b150_seed42",
        "random_100": "tworoom_random_off100_b150_seed42",
    }
    runs = {k: load_run(args.results, v) for k, v in names.items()}

    print("Success rates (95% Wilson interval)")
    for key, r in runs.items():
        s, n = int(sum(r["episode_successes"])), len(r["episode_successes"])
        lo, hi = wilson(s, n)
        print(f"  {names[key]:40s} {s:2d}/{n}  {s / n:5.0%}  [{lo:.0%}, {hi:.0%}]")

    a = np.array(runs["cem_rh5_25"]["episode_successes"])
    b = np.array(runs["cem_rh1_25"]["episode_successes"])
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    print("\nSame 50 episodes, every 5 blocks vs every block (exact McNemar test)")
    print(f"  both succeed {int((a & b).sum())}, only every-5 {only_a}, "
          f"only every-1 {only_b}, both fail {int((~a & ~b).sum())};  p = {p:.3f}")

    first_a = runs["cem_rh5_25"]["records"][0]["new_plan"]
    first_b = runs["cem_rh1_25"]["records"][0]["new_plan"]
    print(f"\nFirst plans identical across the two runs (same seed): "
          f"{torch.allclose(first_a, first_b)}")

    table = step_table(runs["cem_rh1_25"])
    unrelated = unrelated_plan_change(runs["cem_rh1_25"]["records"])
    ok = ~np.isnan(table["change"])
    print("\nPlan change, every-block replanning")
    for label, m in [("all replans", ok), ("episodes that succeed", ok & table["success"]),
                     ("episodes that fail", ok & ~table["success"])]:
        v = table["change"][m]
        print(f"  {label:24s} n={m.sum():3d}  median {np.median(v):.2f}  "
              f"p10 {np.percentile(v, 10):.2f}  p90 {np.percentile(v, 90):.2f}")
    print(f"  {'two different episodes':24s} n={len(unrelated):3d}  "
          f"median {np.median(unrelated):.2f}")
    u = stats.mannwhitneyu(table["change"][ok & table["success"]],
                           table["change"][ok & ~table["success"]])
    print(f"  succeed vs fail: Mann-Whitney p = {u.pvalue:.3g}")
    rho, p = stats.spearmanr(table["cost"][ok], table["change"][ok])
    print(f"  plan change vs cost: Spearman rho = {rho:.2f} (p = {p:.2g})")

    final = {s: [] for s in (True, False)}
    for env in np.unique(table["env"]):
        m = table["env"] == env
        final[bool(table["success"][m][0])].append(table["cost"][m][-1])
    print("\nCost of the last plan per episode (latent distance to goal)")
    print(f"  succeed: median {np.median(final[True]):.1f}   "
          f"fail: median {np.median(final[False]):.1f}")
    far = [float(c) for c in runs["cem_rh5_100"]["records"][0]["cost"]]
    near = [float(c) for c in runs["cem_rh5_25"]["records"][0]["cost"]]
    print(f"  first plan, goal 25 ahead: median {np.median(near):.1f}   "
          f"goal 100 ahead: median {np.median(far):.1f}")

    fig_success(runs, figures)
    fig_running(runs, figures)
    fig_plan_change(table, unrelated, figures)
    fig_cost(table, runs, figures)
    print(f"\nFigures written to {figures}")


if __name__ == "__main__":
    main()
