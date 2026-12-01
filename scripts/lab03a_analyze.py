"""Lab 03a analysis: what does plan change measure? Tables and figures, in one command.

    uv run python scripts/lab03a_analyze.py          # reads and writes results/lab03a/

Uses the 100-episode run (results/lab03a/*_n100_*_rows.json). Writes
results/lab03a/figures/*.png and results/lab03a/analysis.json, and prints the
numbers quoted in the write-up.

Definitions (all at the first replan after the teleport, environment step 10):
  event    an episode whose agent was teleported at step 7
  control  an episode that was never chosen for a teleport
  seed noise  plan change between two plans made from the identical state and
              warm start, differing only in the solver's random seed
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
MEASURES = ["action_rms", "first_block", "net_move", "endpoint", "regret"]
NAMES = {
    "action_rms": "Action RMS",
    "first_block": "First block",
    "net_move": "Net move",
    "endpoint": "Endpoint",
    "regret": "Regret",
}
SPACE = {"action_rms": "action", "first_block": "action", "net_move": "action",
         "endpoint": "cost", "regret": "cost"}

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
INK, INK_2 = "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "xtick.color": INK_2, "ytick.color": INK_2, "legend.frameon": False,
})


def load(results: Path) -> dict:
    files = sorted(results.glob("*_n100_*_rows.json"))
    if not files:
        raise SystemExit(f"no 100-episode rows file in {results}")
    return json.loads(files[0].read_text())


def bootstrap_auroc(y, scores: dict, n_boot=5000, seed=0):
    """AUROC per measure with a stratified bootstrap (resample events and controls separately)."""
    rng = np.random.default_rng(seed)
    ev, ct = np.nonzero(y)[0], np.nonzero(~y)[0]
    draws = {m: [] for m in scores}
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(ev, len(ev)), rng.choice(ct, len(ct))])
        for m, v in scores.items():
            draws[m].append(roc_auc_score(y[i], v[i]))
    return {m: np.array(d) for m, d in draws.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=REPO_ROOT / "results" / "lab03a")
    p.add_argument("--probe-step", type=int, default=10)
    args = p.parse_args()
    figs = args.results / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    d = load(args.results)
    rows, probe = d["rows"], d["probe_rows"]
    event_envs = set(d["event_envs"])
    teleported = {int(k): v for k, v in d["teleported"].items()}
    success = np.array(d["episode_successes"], dtype=bool)

    at = [r for r in rows if r["step"] == args.probe_step
          and (r["env"] in teleported or r["env"] not in event_envs)]
    y = np.array([r["env"] in teleported for r in at])
    env = np.array([r["env"] for r in at])
    x = {m: np.array([r[m] for r in at], dtype=float) for m in MEASURES}
    noise = {m: np.array([q[m] for q in probe if q["env"] not in event_envs], dtype=float)
             for m in MEASURES}
    out = {"n_event": int(y.sum()), "n_control": int((~y).sum()),
           "jump_median": float(np.median([t["jump"] for t in teleported.values()])),
           "success_control": float(success[[i for i in range(len(success))
                                             if i not in event_envs]].mean() * 100),
           "success_event": float(success[sorted(event_envs)].mean() * 100)}

    # 1. Detection: AUROC with bootstrap intervals.
    boot = bootstrap_auroc(y, x)
    out["auroc"] = {}
    for m in MEASURES:
        out["auroc"][m] = {"value": float(roc_auc_score(y, x[m])),
                           "ci": [float(np.percentile(boot[m], 2.5)),
                                  float(np.percentile(boot[m], 97.5))]}
    diff = boot["regret"] - boot["action_rms"]
    out["regret_minus_action_rms"] = {"mean": float(diff.mean()),
                                      "ci": [float(np.percentile(diff, 2.5)),
                                             float(np.percentile(diff, 97.5))]}

    # 2. Where the control signal comes from: compare with pure solver noise.
    out["noise"] = {}
    for m in MEASURES:
        thr = float(np.percentile(noise[m], 95))
        out["noise"][m] = {
            "seed_noise_median": float(np.median(noise[m])),
            "seed_noise_p95": thr,
            "control_median": float(np.median(x[m][~y])),
            "event_median": float(np.median(x[m][y])),
            "controls_above_p95": float(np.mean(x[m][~y] > thr)),
            "events_above_p95": float(np.mean(x[m][y] > thr)),
        }

    # 3. Control regret over the episode (no outside events at all).
    steps = sorted({r["step"] for r in rows})
    out["control_regret_by_step"] = []
    event_median = out["noise"]["regret"]["event_median"]
    for s in steps:
        v = np.array([r["regret"] for r in rows if r["step"] == s and r["env"] not in event_envs])
        if len(v):
            out["control_regret_by_step"].append({
                "step": s, "n": len(v), "median": float(np.median(v)),
                "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)),
                "above_event_median": float(np.mean(v > event_median)),
            })

    # 4. Control regret vs episode outcome (planner confusion).
    c = ~y
    s_ok = success[env[c]]
    u = stats.mannwhitneyu(x["regret"][c][~s_ok], x["regret"][c][s_ok])
    out["control_regret_by_outcome"] = {
        "succeed_median": float(np.median(x["regret"][c][s_ok])), "n_succeed": int(s_ok.sum()),
        "fail_median": float(np.median(x["regret"][c][~s_ok])), "n_fail": int((~s_ok).sum()),
        "mannwhitney_p": float(u.pvalue),
    }

    (args.results / "analysis.json").write_text(json.dumps(out, indent=2))
    print_report(out)
    fig_auroc(out, figs)
    fig_noise(x, y, noise, out, figs)
    fig_over_episode(out, figs)
    print(f"\nFigures written to {figs}")


def print_report(o: dict) -> None:
    print(f"Events {o['n_event']}, controls {o['n_control']}, median jump {o['jump_median']:.1f}")
    print(f"Success: controls {o['success_control']:.0f}%, events {o['success_event']:.0f}%")
    print("\nAUROC at the first replan after the teleport (95% bootstrap interval)")
    for m, a in o["auroc"].items():
        print(f"  {NAMES[m]:12s} {a['value']:.3f}  [{a['ci'][0]:.2f}, {a['ci'][1]:.2f}]")
    r = o["regret_minus_action_rms"]
    print(f"  regret minus action RMS: {r['mean']:+.3f}  [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]")
    print("\nAgainst pure solver noise (threshold: 95th percentile of seed noise)")
    print(f"  {'measure':12s} {'seed med':>9s} {'control':>9s} {'event':>9s} "
          f"{'ctrl>thr':>9s} {'event>thr':>9s}")
    for m, n in o["noise"].items():
        print(f"  {NAMES[m]:12s} {n['seed_noise_median']:9.3g} {n['control_median']:9.3g} "
              f"{n['event_median']:9.3g} {n['controls_above_p95']:9.0%} "
              f"{n['events_above_p95']:9.0%}")
    print("\nControl regret over the episode (no outside events)")
    for s in o["control_regret_by_step"]:
        print(f"  step {s['step']:2d}  n {s['n']:2d}  median {s['median']:7.1f}  "
              f"above event median {s['above_event_median']:4.0%}")
    b = o["control_regret_by_outcome"]
    print(f"\nControl regret at step 10: succeed {b['succeed_median']:.1f} (n={b['n_succeed']}), "
          f"fail {b['fail_median']:.1f} (n={b['n_fail']}), p = {b['mannwhitney_p']:.2g}")


def fig_auroc(o: dict, out: Path) -> None:
    order = sorted(MEASURES, key=lambda m: o["auroc"][m]["value"])
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for yy, m in enumerate(order):
        a = o["auroc"][m]
        colour = BLUE if SPACE[m] == "cost" else GREY
        ax.plot(a["ci"], [yy, yy], color=colour, linewidth=2.5, solid_capstyle="round")
        ax.plot(a["value"], yy, "o", color=colour, markersize=8,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.text(a["ci"][1] + 0.012, yy, f"{a['value']:.2f}", va="center", fontsize=9, color=INK)
    ax.axvline(0.5, color=INK_2, linestyle=":", linewidth=1)
    ax.text(0.507, -0.35, "chance", fontsize=8, color=INK_2)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    ax.set_xlim(0.45, 1.05)
    ax.set_xlabel("AUROC, teleport vs no event (dot: estimate, bar: 95% interval)")
    ax.grid(axis="y", visible=False)
    ax.plot([], [], color=BLUE, linewidth=2.5, label="measured in cost space")
    ax.plot([], [], color=GREY, linewidth=2.5, label="measured in action space")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Most measures detect a teleport", loc="left")
    fig.tight_layout()
    fig.savefig(out / "05_auroc.png", bbox_inches="tight")
    plt.close(fig)


def fig_noise(x, y, noise, o, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    rng = np.random.default_rng(3)
    for ax, m, log in [(axes[0], "action_rms", False), (axes[1], "regret", True)]:
        groups = [("Seed noise\n(same state,\nother seed)", noise[m], GREY),
                  ("No event", x[m][~y], BLUE), ("Teleport", x[m][y], ORANGE)]
        for i, (_, v, colour) in enumerate(groups):
            jitter = rng.uniform(-0.18, 0.18, len(v))
            ax.scatter(i + jitter, v, s=12, color=colour, alpha=0.6, linewidths=0)
            ax.hlines(np.median(v), i - 0.28, i + 0.28, color=INK, linewidth=2)
        thr = o["noise"][m]["seed_noise_p95"]
        ax.axhline(thr, color=INK_2, linestyle="--", linewidth=1)
        n = o["noise"][m]
        ax.set_xlabel(f"Dashed: 95th percentile of seed noise. Above it: no event "
                      f"{n['controls_above_p95']:.0%}, teleport {n['events_above_p95']:.0%}",
                      fontsize=9)
        ax.set_xticks(range(3), [g[0] for g in groups])
        ax.set_xlim(-0.5, 2.5)
        ax.grid(axis="x", visible=False)
        if log:
            ax.set_yscale("symlog", linthresh=1.0)
        ax.set_ylabel(NAMES[m])
    axes[0].set_title("Action space: no-event change is solver noise", loc="left")
    axes[1].set_title("Cost space: little solver noise, but no-event change remains",
                      loc="left")
    fig.suptitle("Two sources of plan change when nothing happens in the world",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "06_noise_sources.png", bbox_inches="tight")
    plt.close(fig)


def fig_over_episode(o: dict, out: Path) -> None:
    rows = o["control_regret_by_step"]
    s = np.array([r["step"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.fill_between(s, [r["q25"] for r in rows], [r["q75"] for r in rows],
                    color=BLUE, alpha=0.18, linewidth=0)
    ax.plot(s, [r["median"] for r in rows], color=BLUE, linewidth=2, marker="o", markersize=5)
    for r in rows:
        ax.text(r["step"], -38, f"n={r['n']}", fontsize=7, color=INK_2, ha="center")
    ax.set_ylim(-55, None)
    ev = o["noise"]["regret"]["event_median"]
    ax.axhline(ev, color=ORANGE, linewidth=2, linestyle="--")
    ax.text(s[0], ev * 1.04, "teleport, step 10 (median)", fontsize=9, color=INK, va="bottom")
    ax.text(s[-1] + 1, rows[-1]["median"], "no event:\nmedian and\nmiddle half",
            fontsize=9, color=INK, va="center")
    ax.set_xlim(s[0] - 2, s[-1] + 10)
    ax.set_xlabel("Environment step of the replan (n: episodes still running)")
    ax.set_ylabel("Regret")
    ax.set_title("With no outside event, regret rises later in the episode", loc="left")
    fig.tight_layout()
    fig.savefig(out / "07_regret_over_episode.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
