import random

import pytest

from gallop import Game
from gallop.crowd import Crowd
from gallop.fast import simulate

from conftest import flat_level


def random_actions(seed, n=300):
    rng = random.Random(seed)
    return [rng.randrange(6) for _ in range(n)]


@pytest.mark.parametrize("seed", range(5))
def test_run_tick_plays_the_same_game_as_run_full(seed):
    actions = random_actions(seed)
    whole = Game(actions.__getitem__, max_time=40)
    whole.run_full()
    ticked = Game(actions.__getitem__, max_time=40)
    while ticked.run_tick() is None:
        pass
    assert ticked.result() == whole.result()


def test_run_tick_matches_run_full_on_the_solution(solution):
    whole = Game(solution.__getitem__, max_time=80)
    whole.run_full()
    ticked = Game(solution.__getitem__, max_time=80)
    while ticked.run_tick() is None:
        pass
    assert ticked.result() == whole.result()
    assert ticked.result().cleared


def test_crowd_games_play_as_they_would_alone(solution):
    lists = [solution] + [random_actions(s) for s in range(20)]
    crowd = Crowd(lists, ticks_per_action=24, max_time=60)
    while not crowd.finished:
        crowd.tick()
    for actions, r in zip(lists, crowd.results(), strict=True):
        assert r == simulate(actions, ticks_per_action=24, max_time=60)
    assert crowd.results()[0].cleared


def test_crowd_leader_is_furthest_running_player():
    crowd = Crowd([[0] * 50, [2] * 50], flat_level(), max_time=5)  # stand still / run right
    for _ in range(60):
        crowd.tick()
    assert crowd.leader() == 1


def test_crowd_needs_players():
    with pytest.raises(ValueError, match="at least one"):
        Crowd([])


def test_crowd_renderer_draws_headless(monkeypatch, solution):
    pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from gallop.render import CrowdRenderer

    crowd = Crowd([solution] + [random_actions(s) for s in range(30)], max_time=60)
    CrowdRenderer(crowd, speed=100, title="test", highlight=0).run(hold=False)
    assert crowd.finished
