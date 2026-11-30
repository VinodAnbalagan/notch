"""Plan change: how much a new observation moved the planner's plan.

The planner keeps the part of its last plan it has not executed yet and uses
it as the starting point for the next plan (a warm start). Plan change
compares those two plans over the steps they share:

    previous plan:   [a2 a3 a4 a5]        (left over, shifted by one step)
    new plan:        [b1 b2 b3 b4 b5]     (made after the new observation)
    compared:         a2-b1 a3-b2 a4-b3 a5-b4

All actions are in the planner's normalised units.
"""

import torch


def plan_change(prev_plan: torch.Tensor, new_plan: torch.Tensor) -> torch.Tensor:
    """Root-mean-square difference between two plans over their shared steps.

    Args:
        prev_plan: leftover of the previous plan, shape (n_envs, k, action_dim).
        new_plan: the new plan, shape (n_envs, horizon, action_dim), k <= horizon.

    Returns:
        One number per environment, shape (n_envs,).
    """
    k = prev_plan.shape[1]
    
    diff = new_plan[:, :k] - prev_plan
    
    return diff.pow(2).mean(dim=(1,2)).sqrt() 


def first_step_change(prev_plan: torch.Tensor, new_plan: torch.Tensor) -> torch.Tensor:
    """Distance between the first action block of each plan (the part about to be executed).

    Returns:
        One number per environment, shape (n_envs,).
    """
    
    return (new_plan[:,0] - prev_plan[:,0]).norm(dim=-1) 
