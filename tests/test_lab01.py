"""Lab 01 tests. They run on a laptop CPU: no GPU, dataset or checkpoint needed.

Run from the repo root:  uv run pytest -q
"""

import numpy as np
import stable_worldmodel as swm
import torch
from gymnasium.spaces import Box

from notch.planning.recording import RecordingCEMSolver
from notch.signals.plan_change import first_step_change, plan_change

N_ENVS = 3
ACTION_DIM = 2  # Two-Room actions are 2D
HORIZON = 5
ACTION_BLOCK = 5


class ToyModel(torch.nn.Module):
    """Stands in for LeWM. The cost of a plan is its squared distance to a fixed target plan."""

    def __init__(self, target: torch.Tensor):
        super().__init__()
        self.target = target  # (horizon, action_dim * action_block)

    def get_cost(self, info_dict, action_candidates):
        # action_candidates: (n_envs, n_samples, horizon, action_dim * action_block)
        return (action_candidates - self.target).pow(2).sum(dim=(2, 3))


class FakeEnv:
    """Just the attributes WorldModelPolicy reads from a vectorised environment."""

    num_envs = N_ENVS
    action_space = Box(-1.0, 1.0, shape=(N_ENVS, ACTION_DIM))
    single_action_space = Box(-1.0, 1.0, shape=(ACTION_DIM,))


def make_policy(receding_horizon: int) -> tuple[swm.policy.WorldModelPolicy, RecordingCEMSolver]:
    torch.manual_seed(0)
    target = 0.5 * torch.randn(HORIZON, ACTION_DIM * ACTION_BLOCK)
    solver = RecordingCEMSolver(
        model=ToyModel(target), num_samples=64, topk=8, n_steps=10, device="cpu", seed=0
    )
    config = swm.PlanConfig(
        horizon=HORIZON, receding_horizon=receding_horizon, action_block=ACTION_BLOCK
    )
    policy = swm.policy.WorldModelPolicy(solver=solver, config=config)
    policy.set_env(FakeEnv())
    return policy, solver


def run_steps(policy: swm.policy.WorldModelPolicy, n_steps: int) -> None:
    info = {"pixels": np.zeros((N_ENVS, 1, 4), dtype=np.float32)}  # ignored by ToyModel
    for _ in range(n_steps):
        action = policy.get_action(dict(info))
        assert action.shape == (N_ENVS, ACTION_DIM)


# --- plan_change -----------------------------------------------------------


def test_plan_change_is_zero_when_plans_agree():
    new = torch.randn(N_ENVS, HORIZON, 10)
    prev = new[:, : HORIZON - 1].clone()  # the leftover lines up with the new plan
    assert torch.allclose(plan_change(prev, new), torch.zeros(N_ENVS))
    assert torch.allclose(first_step_change(prev, new), torch.zeros(N_ENVS))


def test_plan_change_on_a_known_example():
    prev = torch.zeros(1, 2, 2)
    new = torch.zeros(1, 3, 2)
    new[0, 0] = torch.tensor([3.0, 4.0])  # only the first shared step differs
    # RMS over 2 steps x 2 dims = sqrt((9 + 16) / 4) = 2.5
    assert torch.allclose(plan_change(prev, new), torch.tensor([2.5]))
    # Euclidean distance between first steps = 5
    assert torch.allclose(first_step_change(prev, new), torch.tensor([5.0]))


# --- the planner loop --------------------------------------------------------


def test_default_loop_never_warm_starts():
    """LeWM's default (receding horizon = horizon) executes the whole plan.

    Nothing is left over, so every plan starts from scratch.
    """
    policy, solver = make_policy(receding_horizon=HORIZON)
    run_steps(policy, n_steps=3 * HORIZON * ACTION_BLOCK)  # 3 plans' worth of env steps
    assert len(solver.records) == 3
    assert all(r["prev_plan"] is None for r in solver.records)


def test_every_step_loop_warm_starts_from_the_leftover():
    """With receding horizon 1, each plan after the first starts from the last one's leftover."""
    policy, solver = make_policy(receding_horizon=1)
    run_steps(policy, n_steps=4 * ACTION_BLOCK)  # one replan per model step
    assert len(solver.records) == 4
    assert solver.records[0]["prev_plan"] is None
    for before, after in zip(solver.records[:-1], solver.records[1:]):
        # The warm start is exactly the unexecuted tail of the plan before it.
        assert after["prev_plan"].shape == (N_ENVS, HORIZON - 1, ACTION_DIM * ACTION_BLOCK)
        assert torch.allclose(after["prev_plan"], before["new_plan"][:, 1:])


def test_records_have_timing_and_costs():
    policy, solver = make_policy(receding_horizon=1)
    run_steps(policy, n_steps=2 * ACTION_BLOCK)
    for r in solver.records:
        assert r["seconds"] > 0
        assert r["n_envs"] == N_ENVS
        assert len(r["cost"]) == N_ENVS
