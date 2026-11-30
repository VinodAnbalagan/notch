"""A CEM solver that remembers every plan it makes.

WorldModelPolicy calls:  outputs = solver(info, init_action=leftover_of_last_plan)
`init_action` is the warm start (or None); `outputs["actions"]` is the new plan.
This call is the one place where the plan before and after a new observation
are both visible, so we subclass the solver and keep both.
"""

import time

import torch
from stable_worldmodel.solver import CEMSolver


class RecordingCEMSolver(CEMSolver):
    """CEMSolver that appends one record per solve call to `self.records`.

    Each record is a dict:
        seconds:   wall-clock time of the call
        n_envs:    how many environments were planned for in this call
        prev_plan: warm start given to the solver, (n_envs, k, action_dim), or None
        new_plan:  plan returned, (n_envs, horizon, action_dim)
        cost:      mean cost of the elite samples at the last CEM iteration, one per env
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records: list[dict] = []
    

    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()

        outputs = super().solve(info_dict, init_action=init_action)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start

        new_plan = outputs["actions"].detach().cpu().clone()
        prev_plan = None if init_action is None else init_action.detach().cpu().clone()

        self.records.append(
            {
                "seconds": seconds,
                "n_envs": new_plan.shape[0],
                "prev_plan": prev_plan,
                "new_plan": new_plan,
                "cost": list(outputs["costs"]),
            }
        )
        return outputs
