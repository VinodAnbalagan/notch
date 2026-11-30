"""Lab 03a tests: probing solver, plan-change measures, teleport policy. CPU only.

Run from the repo root:  uv run pytest -q
"""

import numpy as np
import stable_worldmodel as swm
import torch
from gymnasium.spaces import Box

from notch.planning.probing import (
    MEASURES,
    ProbingCEMSolver,
    TeleportPolicy,
    net_move,
    plan_measures,
)

N_ENVS = 4
ACTION_DIM = 2
HORIZON = 5
BLOCK = 5


class ToyModel(torch.nn.Module):
    """Stands in for LeWM: the 'embedding' is where the summed actions lead; cost = distance
    of the final embedding to a target. Like LeWM, only the endpoint matters."""

    def __init__(self):
        super().__init__()
        self.target = torch.tensor([3.0, -2.0])

    def get_cost(self, info_dict, action_candidates):
        b, s, h, d = action_candidates.shape
        # LeWM's cost only works with one environment per call; enforce the same here.
        assert b == 1, f"get_cost called with {b} environments at once"
        assert all(v.shape[0] == 1 for v in info_dict.values() if hasattr(v, "shape"))
        moves = action_candidates.reshape(b, s, h, BLOCK, ACTION_DIM).sum(dim=3)
        emb = torch.cumsum(moves, dim=2)  # (B, S, H, 2)
        info_dict["predicted_emb"] = emb
        return (emb[:, :, -1] - self.target).pow(2).sum(dim=-1)


class FakeTwoRoom:
    def __init__(self, i):
        self.agent_position = torch.tensor([10.0 * i, 0.0])
        self.target_position = torch.tensor([200.0, 200.0])
        self.unwrapped = self

    def _set_state(self, state):
        self.agent_position = torch.tensor(state, dtype=torch.float32)


class FakePool:
    num_envs = N_ENVS
    action_space = Box(-1.0, 1.0, shape=(N_ENVS, ACTION_DIM))
    single_action_space = Box(-1.0, 1.0, shape=(ACTION_DIM,))

    def __init__(self):
        self.envs = [FakeTwoRoom(i) for i in range(N_ENVS)]


def make(warm_var_scale=None, n_probe_seeds=0, event_envs=(1, 3)):
    solver = ProbingCEMSolver(model=ToyModel(), num_samples=64, topk=8, n_steps=8,
                              device="cpu", seed=0, warm_var_scale=warm_var_scale,
                              n_probe_seeds=n_probe_seeds)
    config = swm.PlanConfig(horizon=HORIZON, receding_horizon=1, action_block=BLOCK)
    pool = np.array([[100.0, 100.0], [150.0, 20.0], [5.0, 5.0]], dtype=np.float32)
    policy = TeleportPolicy(solver=solver, config=config, teleport_step=7,
                            event_envs=set(event_envs), pool=pool, min_jump=40.0,
                            probe_step=10, seed=0)
    env = FakePool()
    policy.set_env(env)
    return policy, solver, env


def run(policy, steps=15):
    for _ in range(steps):
        info = {"pixels": np.zeros((N_ENVS, 1, 4), dtype=np.float32),
                "goal": np.zeros((N_ENVS, 1, 4), dtype=np.float32),
                "terminated": np.zeros(N_ENVS, dtype=bool)}
        policy.get_action(info)


def test_measures_are_zero_for_identical_plans():
    plan = torch.randn(N_ENVS, HORIZON, ACTION_DIM * BLOCK)
    m = plan_measures(ToyModel(), {}, plan, plan.clone(), HORIZON - 1, BLOCK, "cpu",
                      torch.float32)
    for name in MEASURES:
        assert torch.allclose(m[name], torch.zeros(N_ENVS), atol=1e-5), name


def test_net_move_ignores_order_of_moves():
    a = torch.zeros(1, 2, ACTION_DIM * BLOCK)
    b = torch.zeros(1, 2, ACTION_DIM * BLOCK)
    a[0, 0, 0], a[0, 1, 1] = 1.0, 1.0  # right first, then up
    b[0, 0, 1], b[0, 1, 0] = 1.0, 1.0  # up first, then right
    assert torch.allclose(net_move(a, b, BLOCK), torch.zeros(1))


def test_warm_var_scale_only_applies_to_warm_starts():
    _, solver, _ = make(warm_var_scale=0.1)
    solver.configure(action_space=FakePool.action_space, n_envs=N_ENVS,
                     config=swm.PlanConfig(horizon=HORIZON, receding_horizon=1,
                                           action_block=BLOCK))
    solver._warm = False
    _, var = solver.init_action_distrib(N_ENVS)
    assert torch.allclose(var, torch.ones_like(var))
    solver._warm = True
    _, var = solver.init_action_distrib(N_ENVS)
    assert torch.allclose(var, torch.full_like(var, 0.1))


def test_teleport_rows_and_probes():
    policy, solver, env = make(n_probe_seeds=2)
    run(policy)
    # Teleports happened for the event envs only, far from where the agent was.
    assert set(policy.teleported) == {1, 3}
    assert all(t["jump"] > 40 for t in policy.teleported.values())
    # Warm-started replans at steps 5 and 10, one row per env, all measures present.
    assert sorted({r["step"] for r in solver.rows}) == [5, 10]
    assert len(solver.rows) == 2 * N_ENVS
    assert all(set(MEASURES) <= set(r) for r in solver.rows)
    assert sorted({r["env"] for r in solver.rows}) == list(range(N_ENVS))
    # Seed probes only at the probe step: 2 per env.
    assert len(solver.probe_rows) == 2 * N_ENVS
    assert {p["step"] for p in solver.probe_rows} == {10}


def test_probes_do_not_change_the_main_run():
    with_probes, s1, _ = make(n_probe_seeds=2)
    without, s2, _ = make(n_probe_seeds=0)
    run(with_probes)
    run(without)
    for a, b in zip(s1.records, s2.records):
        assert torch.allclose(a["new_plan"], b["new_plan"])
