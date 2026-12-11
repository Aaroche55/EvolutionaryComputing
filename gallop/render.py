"""Optional pygame viewer. The simulation never imports this; it is only for watching runs and playing by hand.

Drawing is deliberately plain (flat rectangles in the reference palette) — it shows exactly what the
physics sees: tiles, hitboxes, horseshoes, geese and the goal line.
"""

from __future__ import annotations

import pygame

from .actions import Action
from .constants import GROUND, HAY, PH, PLANK, PW, STEP, STONE, WATER, T
from .crowd import Crowd
from .engine import World
from .level import Level

VW, VH, SCALE = 480, 272, 2
COLORS = {
    "sky": (127, 180, 214),
    "ground": (107, 74, 47),
    "grass": (104, 179, 70),
    "stone": (163, 159, 149),
    "plank": (164, 114, 63),
    "water": (58, 127, 174),
    "hay": (224, 182, 76),
    "pony": (154, 98, 53),
    "rider": (122, 31, 61),
    "goose": (244, 241, 234),
    "beak": (240, 138, 36),
    "shoe": (217, 221, 227),
    "goal": (214, 38, 49),
    "ink": (251, 241, 220),
    "shadow": (35, 26, 43),
}
TILE_COLORS = {GROUND: "ground", STONE: "stone", PLANK: "plank", WATER: "water", HAY: "hay"}


class Renderer:
    def __init__(self, world: World, speed: float = 1.0):
        pygame.init()
        pygame.display.set_caption(f"Ballinasloe Gallop — {world.level.name}")
        self.screen = pygame.display.set_mode((VW * SCALE, VH * SCALE))
        self.low = pygame.Surface((VW, VH))
        self.font = pygame.font.Font(None, 18)
        self.clock = pygame.time.Clock()
        self.world = world
        self.fps = 60 * speed
        self.cam_x = 0.0

    def tick(self, action: Action) -> None:
        """Called after every physics tick; draws every other one (60 fps) and keeps real-time pace."""
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                raise SystemExit
        if self.world.ticks % 2:
            return
        self.draw(action)
        self.clock.tick(self.fps)

    def finish(self, result) -> None:
        msg = "Cleared!" if result.cleared else ("Died: " + result.death_cause if result.died else "Out of time")
        self.draw(
            None,
            f"{msg}   progress {result.progress:.3f}   time {result.time:.2f}s   "
            f"shoes {result.horseshoes}/{result.horseshoes_total}",
        )
        end = pygame.time.get_ticks() + 2500
        while pygame.time.get_ticks() < end:
            for e in pygame.event.get():
                if e.type in (pygame.QUIT, pygame.KEYDOWN):
                    end = 0
            self.clock.tick(30)
        pygame.quit()

    def draw(self, action: Action | None, banner: str | None = None) -> None:
        w, lv, p, g = self.world, self.world.level, self.world.player, self.low
        target = min(max(p.x + p.w / 2 - VW / 2 + p.face * 36, 0), lv.width * T - VW)
        self.cam_x += (target - self.cam_x) * 0.2
        cx = round(self.cam_x)

        draw_level(g, lv, cx)
        draw_things(g, w, cx)
        if p.dead <= 0 or not w.over:
            g.fill(COLORS["pony"], (p.x - cx, p.y + 8, p.w, p.h - 8))
            g.fill(COLORS["rider"], (p.x - cx + 6, p.y, 6, 9))

        hud = f"{lv.name}   t={w.time:5.2f}s   progress {w.progress:.3f}   shoes {w.shoes}/{len(w.coins)}"
        if action is not None:
            hud += f"   {action.name}"
        g.blit(self.font.render(hud, True, COLORS["shadow"]), (6, 6))
        if banner:
            g.fill(COLORS["shadow"], (0, VH // 2 - 14, VW, 28))
            g.blit(self.font.render(banner, True, COLORS["ink"]), (10, VH // 2 - 6))
        pygame.transform.scale(g, self.screen.get_size(), self.screen)
        pygame.display.flip()


class CrowdRenderer:
    """Plays every game of a Crowd at once in one window: each player is drawn as a faint ghost, so the
    density shows where the population goes and where it dies (a dark mark stays where each one died).

    The camera follows the furthest player still running, or with Tab the highlighted one. The horseshoes
    and geese shown are those of the game the camera follows (each game has its own). Space pauses,
    Esc quits.
    """

    GHOST_ALPHA = 70

    def __init__(self, crowd: Crowd, *, speed: float = 1.0, title: str = "", highlight: int | None = None):
        pygame.init()
        lv = crowd.level
        pygame.display.set_caption(f"Ballinasloe Gallop — {lv.name} — {len(crowd.games)} players")
        self.screen = pygame.display.set_mode((VW * SCALE, VH * SCALE))
        self.low = pygame.Surface((VW, VH))
        self.font = pygame.font.Font(None, 18)
        self.clock = pygame.time.Clock()
        self.crowd = crowd
        self.title = title
        self.highlight = highlight
        self.follow_highlight = False
        self.paused = False
        # Draw every ticks_per_frame physics ticks; at speed 1 that is every other tick at 60 fps.
        self.ticks_per_frame = max(1, round(2 * speed))
        self.fps = 120 * speed / self.ticks_per_frame
        self.cam_x = 0.0
        self.ghost = self._sprite(self.GHOST_ALPHA)
        self.solid = self._sprite(255)
        self.mark = pygame.Surface((3, 3), pygame.SRCALPHA)
        self.mark.fill((*COLORS["shadow"], 90))

    @staticmethod
    def _sprite(alpha: int) -> pygame.Surface:
        s = pygame.Surface((PW, PH), pygame.SRCALPHA)
        s.fill((*COLORS["pony"], alpha), (0, 8, PW, PH - 8))
        s.fill((*COLORS["rider"], alpha), (6, 0, 6, 9))
        return s

    def run(self, hold: bool = True) -> None:
        """Play the crowd to the end, drawing as it goes, then (if hold) show a summary until a key is pressed."""
        crowd = self.crowd
        while not crowd.finished:
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    raise SystemExit
                if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                    self.paused = not self.paused
                if e.type == pygame.KEYDOWN and e.key == pygame.K_TAB and self.highlight is not None:
                    self.follow_highlight = not self.follow_highlight
            if not self.paused:
                for _ in range(self.ticks_per_frame):
                    crowd.tick()
                    if crowd.finished:
                        break
            self.draw()
            self.clock.tick(self.fps)
        results = crowd.results()
        cleared = sum(r.cleared for r in results)
        died = sum(r.died for r in results)
        self.draw(f"cleared {cleared}   died {died}   out of time {len(results) - cleared - died}   (any key)")
        while hold:
            e = pygame.event.wait()
            if e.type in (pygame.QUIT, pygame.KEYDOWN):
                break
        pygame.quit()

    def draw(self, banner: str | None = None) -> None:
        crowd, g = self.crowd, self.low
        lv = crowd.level
        follow = self.highlight if self.follow_highlight and self.highlight is not None else crowd.leader()
        fw = crowd.games[follow].world
        target = min(max(fw.player.x + fw.player.w / 2 - VW / 2, 0), lv.width * T - VW)
        self.cam_x += (target - self.cam_x) * 0.2
        cx = round(self.cam_x)

        draw_level(g, lv, cx)
        draw_things(g, fw, cx)
        running = 0
        for i, game in enumerate(crowd.games):
            w, p = game.world, game.world.player
            if not game.finished:
                running += 1
            if w.death_cause is not None and (w.over or p.dead > 0):
                g.blit(self.mark, (p.x + p.w / 2 - cx - 1, p.y + p.h - 3))
                continue
            if w.cleared or i == self.highlight:
                continue
            if -PW < p.x - cx < VW:
                g.blit(self.ghost, (p.x - cx, p.y))
        if self.highlight is not None:
            p = crowd.games[self.highlight].world.player
            if p.dead <= 0:
                g.blit(self.solid, (p.x - cx, p.y))
                pygame.draw.rect(g, COLORS["goal"], (p.x - cx - 1, p.y - 1, PW + 2, PH + 2), 1)

        worlds = [game.world for game in crowd.games]
        cleared = sum(w.cleared for w in worlds)
        dead = sum(w.death_cause is not None for w in worlds)
        hud = (
            f"{self.title}   t={crowd.ticks * STEP:6.2f}s   running {running}/{len(crowd.games)}   "
            f"cleared {cleared}   dead {dead}   furthest {max(w.progress for w in worlds):.3f}"
        )
        g.blit(self.font.render(hud.strip(), True, COLORS["shadow"]), (6, 6))
        keys = "Space pause   Esc quit" + ("   Tab follow best/furthest" if self.highlight is not None else "")
        if self.paused:
            keys = "PAUSED   " + keys
        g.blit(self.font.render(keys, True, COLORS["shadow"]), (6, VH - 16))
        if banner:
            g.fill(COLORS["shadow"], (0, VH // 2 - 14, VW, 28))
            g.blit(self.font.render(banner, True, COLORS["ink"]), (10, VH // 2 - 6))
        pygame.transform.scale(g, self.screen.get_size(), self.screen)
        pygame.display.flip()


def draw_level(g: pygame.Surface, lv: Level, cx: int) -> None:
    """Sky, tiles and the goal, with the camera's left edge at x = cx."""
    g.fill(COLORS["sky"])
    x0, x1 = max(0, cx // T), min(lv.width - 1, (cx + VW) // T)
    for x in range(x0, x1 + 1):
        for y in range(lv.rows):
            t = lv.grid[y][x]
            if not t:
                continue
            sx, sy = x * T - cx, y * T
            if t == PLANK:
                g.fill(COLORS["plank"], (sx, sy, T, 5))
                continue
            g.fill(COLORS[TILE_COLORS[t]], (sx, sy, T, T))
            if t == GROUND and (y == 0 or lv.grid[y - 1][x] != GROUND):
                g.fill(COLORS["grass"], (sx, sy, T, 5))
    gx = lv.goal_x - cx
    g.fill(COLORS["goal"], (gx - 46, lv.top_at(min(lv.width - 1, int(lv.goal_x // T))) * T - 70, 96, 70))
    pygame.draw.line(g, COLORS["ink"], (gx, 0), (gx, VH))


def draw_things(g: pygame.Surface, w: World, cx: int) -> None:
    """The horseshoes not yet collected and the geese still alive in world w."""
    for c in w.coins:
        if not c.got:
            pygame.draw.rect(g, COLORS["shoe"], (c.x - cx - 4, c.y - 5, 9, 9), 2)
    for q in w.geese:
        if not q.dead:
            g.fill(COLORS["goose"], (q.x - cx, q.y, q.w, q.h))
            bx = q.x - cx + (q.w if q.vx > 0 else -3)
            g.fill(COLORS["beak"], (bx, q.y + 1, 3, 2))


def keyboard_controller(_t: int) -> Action:
    """A controller for a human player: arrows / A D to move, Space / Up / W to jump."""
    k = pygame.key.get_pressed()
    left = k[pygame.K_LEFT] or k[pygame.K_a]
    right = k[pygame.K_RIGHT] or k[pygame.K_d]
    jump = k[pygame.K_SPACE] or k[pygame.K_UP] or k[pygame.K_w]
    d = (1 if right else 0) - (1 if left else 0)
    if jump:
        return {-1: Action.LEFT_JUMP, 0: Action.JUMP, 1: Action.RIGHT_JUMP}[d]
    return {-1: Action.LEFT, 0: Action.NOOP, 1: Action.RIGHT}[d]
