"""Tools for testing plan change as a signal: outside events, plan-change measures, seed probes.

Three pieces:

- `TeleportPolicy`: LeWM's planning policy, plus outside events. At a chosen
  environment step it teleports the agent in selected environments, so the
  next replan sees a world that changed for a reason the planner did not cause.
- `ProbingCEMSolver`: the recording solver, plus (a) a separate, narrower
  search width for warm-started plans, (b) five plan-change measures computed
  at every warm-started replan, and (c) optional re-solves with other seeds
  from the identical state, which measure pure solver noise.
- `plan_measures`: the five measures, comparing two plans by actions and by
  what the world model predicts they lead to.

Why five measures. LeWM's cost looks only at the last imagined embedding,
so many different action sequences are equally good. Measures in action space
see those arbitrary differences; measures in latent or cost space do not.
"""

import numpy as np
import torch
from stable_worldmodel.policy import WorldModelPolicy
from stable_worldmodel.solver.utils import prepare_init_action

from notch.planning.recording import RecordingCEMSolver
from notch.signals.plan_change import first_step_change, plan_change

MEASURES = ["action_rms", "first_block", "net_move", "endpoint", "regret"]


def expand_info(info: dict, n_samples: int, device, dtype) -> dict:
    """Repeat each environment's info n_samples times, as CEMSolver does before scoring."""
    out = {}
    for k, v in info.items():
        if torch.is_tensor(v):
            v = v.to(device=device, dtype=dtype if v.is_floating_point() else None)
            out[k] = v.unsqueeze(1).expand(v.shape[0], n_samples, *v.shape[1:])
        elif isinstance(v, np.ndarray):
            out[k] = np.repeat(v[:, None, ...], n_samples, axis=1)
        else:
            out[k] = v
    return out


def slice_info(info: dict, i: int) -> dict:
    """Environment i's entries of an info dict, keeping a batch dimension of 1."""
    out = {}
    for k, v in info.items():
        if torch.is_tensor(v) or isinstance(v, (np.ndarray, list)):
            out[k] = v[i : i + 1]
        else:
            out[k] = v
    return out


@torch.inference_mode()
def score_plans(model, info: dict, plans: list[torch.Tensor], device, dtype):
    """Cost and imagined final embedding of each plan, from the current observation.

    LeWM's cost assumes one environment per call (it broadcasts the goal
    embedding against the samples), so environments are scored one at a time,
    exactly as the CEM solver calls it.

    Args:
        plans: list of S tensors, each (n_envs, horizon, action_dim).

    Returns:
        costs (n_envs, S) and endpoints (n_envs, S, emb_dim), or None if the
        model does not expose its rollout.
    """
    candidates = torch.stack(plans, dim=1).to(device=device, dtype=dtype)
    costs, endpoints = [], []
    for i in range(candidates.shape[0]):
        expanded = expand_info(slice_info(info, i), len(plans), device, dtype)
        costs.append(model.get_cost(expanded, candidates[i : i + 1]).float().cpu())
        emb = expanded.get("predicted_emb")
        endpoints.append(emb[:, :, -1].float().cpu() if emb is not None else None)
    costs = torch.cat(costs)
    endpoints = None if endpoints[0] is None else torch.cat(endpoints)
    return costs, endpoints


def net_move(prev_plan: torch.Tensor, new_plan: torch.Tensor, action_block: int) -> torch.Tensor:
    """Difference in total movement over the shared steps (order of moves ignored)."""
    k = prev_plan.shape[1]
    n, _, d = new_plan.shape
    per_step = d // action_block
    total_prev = prev_plan.reshape(n, k * action_block, per_step).sum(dim=1)
    total_new = new_plan[:, :k].reshape(n, k * action_block, per_step).sum(dim=1)
    return (total_new - total_prev).norm(dim=-1)


def plan_measures(model, info, prev_full, new_plan, n_shared, action_block, device, dtype):
    """The five plan-change measures between an old and a new plan.

    Args:
        prev_full: old plan padded to the full horizon, (n_envs, horizon, action_dim).
        new_plan: new plan, (n_envs, horizon, action_dim).
        n_shared: number of leading steps the two plans share in time.

    Returns:
        dict of measure name -> tensor (n_envs,), plus the two costs.
    """
    prev_shared = prev_full[:, :n_shared]
    out = {
        "action_rms": plan_change(prev_shared, new_plan),
        "first_block": first_step_change(prev_shared, new_plan),
        "net_move": net_move(prev_shared, new_plan, action_block),
    }
    costs, endpoints = score_plans(model, info, [prev_full, new_plan], device, dtype)
    out["cost_old"], out["cost_new"] = costs[:, 0], costs[:, 1]
    # Regret: how much worse it is to keep the old plan, judged from the new observation.
    out["regret"] = costs[:, 0] - costs[:, 1]
    if endpoints is not None:
        # Do the two plans lead to the same imagined place?
        out["endpoint"] = (endpoints[:, 0] - endpoints[:, 1]).pow(2).sum(dim=-1)
    return out


class ProbingCEMSolver(RecordingCEMSolver):
    """Recording solver with a warm-start width, plan-change measures and seed probes.

    Args:
        warm_var_scale: starting search width for warm-started plans
            (LeWM's default is to reuse var_scale, i.e. 1.0).
        n_probe_seeds: re-solves with other seeds at probed replans.
        *args, **kwargs: passed to CEMSolver.

    Before each solve, the policy sets `self.env_ids` (which environment each
    row is) and `self.probe` (whether to run seed probes this call).
    """

    def __init__(self, *args, warm_var_scale: float | None = None, n_probe_seeds: int = 0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.warm_var_scale = warm_var_scale
        self.n_probe_seeds = n_probe_seeds
        self.env_ids: list[int] | None = None
        self.call_step: int | None = None
        self.probe = False
        self.rows: list[dict] = []
        self.probe_rows: list[dict] = []
        self._warm = False

    def init_action_distrib(self, n_envs, actions=None):
        mean, var = super().init_action_distrib(n_envs, actions)
        if self._warm and self.warm_var_scale is not None:
            var = torch.full_like(var, self.warm_var_scale)
        return mean, var

    def _solve_with_seed(self, info, init_action, seed):
        """One extra CEM solve with its own random generator; the main generator is untouched."""
        main_gen = self.torch_gen
        self.torch_gen = torch.Generator(device=self.device).manual_seed(seed)
        try:
            out = super(RecordingCEMSolver, self).solve(info, init_action=init_action)
        finally:
            self.torch_gen = main_gen
        return out["actions"].detach().cpu()

    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        self._warm = init_action is not None
        outputs = super().solve(info_dict, init_action=init_action)
        if not self._warm:
            return outputs

        n = outputs["actions"].shape[0]
        ids = self.env_ids if self.env_ids is not None else list(range(n))
        assert len(ids) == n, f"policy reported {len(ids)} env ids for {n} rows"
        prev_full = prepare_init_action(
            self.model, info_dict, init_action.to(self.device), self.horizon,
            n_envs=n, action_dim=self.action_dim,
        ).cpu()
        new_plan = outputs["actions"].detach().cpu()
        block = self._config.action_block
        m = plan_measures(self.model, info_dict, prev_full, new_plan, init_action.shape[1],
                          block, self.device, self.dtype)
        for r, env in enumerate(ids):
            self.rows.append({"env": int(env), "step": self.call_step,
                              **{k: float(v[r]) for k, v in m.items()}})

        if self.probe and self.n_probe_seeds > 0:
            # Same state, same warm start, different random draws: pure solver noise.
            for k in range(self.n_probe_seeds):
                alt = self._solve_with_seed(info_dict, init_action, seed=10_000 + 97 * k)
                noise = plan_measures(self.model, info_dict, new_plan, alt, alt.shape[1],
                                      block, self.device, self.dtype)
                for r, env in enumerate(ids):
                    self.probe_rows.append({"env": int(env), "step": self.call_step, "probe": k,
                                            **{k2: float(v[r]) for k2, v in noise.items()}})
        return outputs


class TeleportPolicy(WorldModelPolicy):
    """WorldModelPolicy that teleports the agent in chosen environments at one step.

    At `teleport_step`, each still-running environment in `event_envs` has its
    agent moved to a position drawn from `pool` that is at least `min_jump`
    from both the agent and the target, so the old route is no longer right.

    Args:
        teleport_step: environment step at which to teleport (before that step's action).
        event_envs: environment indices that get an event.
        pool: candidate positions, (n, 2), e.g. agent positions from the dataset.
        min_jump: minimum distance from the agent and from the target.
        probe_step: environment step whose replan gets seed probes.
        seed: for drawing teleport targets.
    """

    def __init__(self, *args, teleport_step: int, event_envs: set[int], pool: np.ndarray,
                 min_jump: float, probe_step: int, seed: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.teleport_step = teleport_step
        self.event_envs = set(event_envs)
        self.pool = np.asarray(pool, dtype=np.float32)
        self.min_jump = min_jump
        self.probe_step = probe_step
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.teleported: dict[int, dict] = {}

    def _teleport(self, i: int) -> None:
        env = self.env.envs[i].unwrapped
        agent = env.agent_position.detach().cpu().numpy().astype(np.float32)
        target = env.target_position.detach().cpu().numpy().astype(np.float32)
        far = (np.linalg.norm(self.pool - agent, axis=1) > self.min_jump) & (
            np.linalg.norm(self.pool - target, axis=1) > self.min_jump
        )
        options = np.nonzero(far)[0]
        if len(options) == 0:
            return
        pos = self.pool[self.rng.choice(options)]
        env._set_state(pos)
        self.teleported[i] = {
            "from": agent.tolist(),
            "to": pos.tolist(),
            "jump": float(np.linalg.norm(pos - agent)),
        }

    def get_action(self, info_dict: dict, **kwargs):
        terminated = info_dict.get("terminated")
        dead = (np.asarray(terminated, dtype=bool).reshape(-1) if terminated is not None
                else np.zeros(self.env.num_envs, dtype=bool))

        if self.t == self.teleport_step:
            for i in sorted(self.event_envs):
                if not dead[i]:
                    self._teleport(i)

        # Tell the solver which environment each row of this call belongs to.
        self.solver.env_ids = [i for i in range(self.env.num_envs)
                               if len(self._action_buffer[i]) == 0 and not dead[i]]
        self.solver.call_step = self.t
        self.solver.probe = self.t == self.probe_step

        actions = super().get_action(info_dict, **kwargs)
        self.t += 1
        return actions
