"""Reward for NavEnv. See docs/PROJECT.md section 3.3."""

PROGRESS_WEIGHT = 1.0
GOAL_BONUS = 10.0
COLLISION_PENALTY = -10.0
STEP_PENALTY = -0.01


def compute_reward(
    prev_dist: float, dist: float, reached_goal: bool, collided: bool
) -> tuple[float, dict[str, float]]:
    """Return the total reward and each term. Distances are in metres."""
    terms = {
        "progress": PROGRESS_WEIGHT * (prev_dist - dist),
        "goal": GOAL_BONUS if reached_goal and not collided else 0.0,
        "collision": COLLISION_PENALTY if collided else 0.0,
        "step": STEP_PENALTY,
    }
    return sum(terms.values()), terms
