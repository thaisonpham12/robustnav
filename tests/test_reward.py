"""Reward terms (PROJECT.md section 3.3). Values are written out from the spec
table, so a wrong constant in reward.py also fails these tests."""

import pytest

from robustnav.envs.reward import compute_reward


def test_progress():
    total, terms = compute_reward(prev_dist=5.0, dist=4.9, reached_goal=False, collided=False)
    assert terms["progress"] == pytest.approx(0.1)
    assert terms["goal"] == 0.0
    assert terms["collision"] == 0.0
    assert terms["step"] == -0.01
    assert total == pytest.approx(0.1 - 0.01)


def test_moving_away():
    total, terms = compute_reward(prev_dist=4.9, dist=5.0, reached_goal=False, collided=False)
    assert terms["progress"] == pytest.approx(-0.1)
    assert total == pytest.approx(-0.1 - 0.01)


def test_standing_still():
    total, terms = compute_reward(prev_dist=3.0, dist=3.0, reached_goal=False, collided=False)
    assert terms == {"progress": 0.0, "goal": 0.0, "collision": 0.0, "step": -0.01}
    assert total == pytest.approx(-0.01)


def test_goal():
    total, terms = compute_reward(prev_dist=0.35, dist=0.29, reached_goal=True, collided=False)
    assert terms["goal"] == 10.0
    assert terms["collision"] == 0.0
    assert total == pytest.approx(0.06 + 10.0 - 0.01)


def test_collision():
    total, terms = compute_reward(prev_dist=2.0, dist=1.95, reached_goal=False, collided=True)
    assert terms["collision"] == -10.0
    assert terms["goal"] == 0.0
    assert total == pytest.approx(0.05 - 10.0 - 0.01)


def test_collision_wins_when_both_happen():
    total, terms = compute_reward(prev_dist=0.35, dist=0.29, reached_goal=True, collided=True)
    assert terms["goal"] == 0.0
    assert terms["collision"] == -10.0
    assert total == pytest.approx(0.06 - 10.0 - 0.01)


@pytest.mark.parametrize("reached_goal", [False, True])
@pytest.mark.parametrize("collided", [False, True])
def test_total_is_the_sum_of_the_terms(reached_goal, collided):
    total, terms = compute_reward(1.2, 1.15, reached_goal, collided)
    assert set(terms) == {"progress", "goal", "collision", "step"}
    assert total == pytest.approx(sum(terms.values()))
