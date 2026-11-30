"""Evaluation setup shared by our scripts, following LeWorldModel's eval.py.

Mirrors `third_party/le-wm/eval.py` and `third_party/le-wm/config/eval/`,
so our numbers are comparable with theirs.
"""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torchvision.transforms import v2 as transforms

# Planning settings from config/eval/*.yaml (identical for Two-Room and Push-T).
HORIZON = 5  # model steps the planner looks ahead
ACTION_BLOCK = 5  # environment steps per model step (frame skip)
GOAL_OFFSET = 25  # the goal is the dataset state this many steps after the start
EVAL_BUDGET = 50  # environment steps allowed to reach the goal

# One entry per environment. `callables` tell the evaluator how to put each
# environment into the dataset's start state and goal state.
ENV_SPECS = {
    "tworoom": {
        "env_name": "swm/TwoRoom-v1",
        "dataset": "tworoom",
        "checkpoint": "quentinll/lewm-tworooms",
        "keys_to_cache": ["action", "proprio"],
        "callables": [
            {"method": "_set_state", "args": {"state": {"value": "proprio"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_proprio"}}},
        ],
    },
    "pusht": {
        "env_name": "swm/PushT-v1",
        "dataset": "pusht_expert_train",
        "checkpoint": "quentinll/lewm-pusht",
        "keys_to_cache": ["action", "proprio", "state"],
        "callables": [
            {"method": "_set_state", "args": {"state": {"value": "state"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
        ],
    },
}


def image_transform(img_size: int = 224):
    """Image to tensor, scaled to [0, 1], normalised with ImageNet statistics, resized."""
    import stable_pretraining as spt  # imported here: only needed on the GPU machine

    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def fit_normalizers(dataset, keys: list[str]) -> dict:
    """One StandardScaler per non-image column, fitted on the whole dataset.

    The planner works in normalised units, so actions and states are scaled
    to mean 0 and standard deviation 1 per dimension. Goal columns reuse the
    scaler of the matching column (goal_proprio uses proprio's).
    """
    process = {}
    for key in keys:
        if key == "pixels":
            continue
        values = dataset.get_col_data(key)
        values = values[~np.isnan(values).any(axis=1)]  # drop rows with missing values
        scaler = StandardScaler().fit(values)
        process[key] = scaler
        if key != "action":
            process[f"goal_{key}"] = scaler
    return process


def sample_eval_starts(dataset, num_eval: int, goal_offset: int, seed: int):
    """Pick `num_eval` random start points that leave room for the goal.

    A start step is valid only if the goal, `goal_offset` steps later, is
    still inside the same episode.

    Returns:
        (episode indices, start steps), both lists of ints, sorted by dataset row.
    """
    ep_col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    episode_of_row = dataset.get_col_data(ep_col)
    step_of_row = dataset.get_col_data("step_idx")

    # Episode length for every row. `inverse[i]` is the position of row i's
    # episode in `episodes`; np.maximum.at takes the largest step per episode.
    episodes, inverse = np.unique(episode_of_row, return_inverse=True)
    last_step = np.zeros(len(episodes), dtype=step_of_row.dtype)
    np.maximum.at(last_step, inverse, step_of_row)
    length_of_row = last_step[inverse] + 1

    # Same rule and same random draw as le-wm's eval.py, so a given seed
    # picks the same start points there and here.
    max_start = length_of_row - goal_offset - 1
    valid_rows = np.nonzero(step_of_row <= max_start)[0]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(valid_rows) - 1, size=num_eval, replace=False)
    rows = np.sort(valid_rows[chosen])  # HDF5 reads need increasing indices

    data = dataset.get_row_data(rows)
    return data[ep_col].tolist(), data["step_idx"].tolist()
