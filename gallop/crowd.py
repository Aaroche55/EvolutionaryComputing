"""Many games of the same level played side by side, one physics tick at a time.

    crowd = Crowd([actions_1, actions_2, ...], level=1, ticks_per_action=24, max_time=200)
    while not crowd.finished:
        crowd.tick()
    crowd.results()

Each game is an ordinary gallop.Game with its own World (its own geese, horseshoes and death), so every
game plays out exactly as it would alone. Used by the population viewer (render.CrowdRenderer).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .actions import Action
from .game import DEFAULT_TICKS_PER_ACTION, Game, Result
from .level import load_level
from .schema import LevelSpec


def _player(actions: Sequence[int]):
    return lambda t: actions[t] if t < len(actions) else Action.NOOP


class Crowd:
    def __init__(
        self,
        action_lists: Sequence[Sequence[int]],
        level: int | str | Path | dict[str, Any] | LevelSpec = 1,
        *,
        ticks_per_action: int = DEFAULT_TICKS_PER_ACTION,
        max_time: float = 60.0,
    ):
        if not action_lists:
            raise ValueError("a crowd needs at least one action list")
        spec = load_level(level).spec  # parse the level file once
        assert spec is not None
        self.games = [
            Game(_player(a), spec, ticks_per_action=ticks_per_action, max_time=max_time) for a in action_lists
        ]
        self.running = list(range(len(self.games)))  # indices of games still in play

    @property
    def level(self):
        return self.games[0].world.level

    @property
    def finished(self) -> bool:
        return not self.running

    @property
    def ticks(self) -> int:
        """Physics ticks played by the games still running (they all move in step)."""
        return max(g.world.ticks for g in self.games)

    def tick(self) -> None:
        """Advance every game that is still running by one physics tick."""
        still = []
        for i in self.running:
            if self.games[i].run_tick() is None:
                still.append(i)
        self.running = still

    def leader(self) -> int:
        """Index of the running game whose player is furthest right (the furthest game if none is running)."""
        pool = self.running or range(len(self.games))
        return max(pool, key=lambda i: (self.games[i].world.player.x, -i))

    def results(self) -> list[Result]:
        return [g.result() for g in self.games]
