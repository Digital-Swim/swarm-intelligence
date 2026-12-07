import numpy as np
import pygame
from visual.default import Configuration


class Renderer:
    def __init__(self, config: Configuration):
        self.cfg = config
        self.trails = pygame.Surface((config.width, config.height), flags=pygame.SRCALPHA)
        self.grid_surface = pygame.Surface((config.width, config.height), flags=pygame.SRCALPHA)
        self._fade_surface = pygame.Surface((config.width, config.height), flags=pygame.SRCALPHA)
        self._fade_surface.fill((0, 0, 0, self.cfg.trail_fade_alpha))

    def clear(self) -> None:
        self.trails.fill((0, 0, 0, 0))

    def draw(self, screen, positions, velocities, obstacles, targets=None, grid=None, home=None, goal=None):
        screen.fill(self.cfg.background)

        positions = np.asarray(positions)
        velocities = np.asarray(velocities)
        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError("positions must have shape (N, 2), with columns (x, y).")
        if velocities.shape != positions.shape:
            raise ValueError("velocities must have the same shape as positions.")
        if goal is not None and np.asarray(goal).shape != (len(positions),):
            raise ValueError("goal must contain exactly one state per particle.")

        # Grid is stored as grid[y, x], while pygame surfarray uses [x, y].
        if grid is not None:
            grid = np.asarray(grid)
            if grid.shape != (self.cfg.height, self.cfg.width):
                raise ValueError("grid must have shape (height, width).")
            self.grid_surface.fill((255, 255, 255, 0))
            alpha = pygame.surfarray.pixels_alpha(self.grid_surface)
            alpha[:, :] = np.clip(np.maximum(grid, 0).T * 255.0 / 50.0, 0, 255).astype(np.uint8)
            del alpha

        self.trails.blit(self._fade_surface, (0, 0))

        if len(positions):
            speeds = np.linalg.norm(velocities, axis=1)
            denom = max(float(speeds.max()), 1.0)
            intensity = np.clip(speeds / denom, 0.0, 1.0)

            for n, ((x, y), t) in enumerate(zip(positions, intensity)):
                brightness = int(
                    self.cfg.min_particle_brightness
                    + t * (self.cfg.max_particle_brightness - self.cfg.min_particle_brightness)
                )
                if goal is not None and goal[n] == 1:
                    color = (0, 255, 0, 220)
                elif goal is not None and goal[n] == 2:
                    color = (255, 0, 0, 220)
                else:
                    color = (int(brightness * 0.55), int(brightness * 0.82), brightness, 220)

                pygame.draw.circle(
                    self.trails,
                    color,
                    (int(x), int(y)),
                    self.cfg.particle_radius,
                )

        screen.blit(self.trails, (0, 0))

        if grid is not None:
            screen.blit(self.grid_surface, (0, 0))

        if obstacles is not None:
            for obstacle in np.asarray(obstacles):
                ox, oy = obstacle[:2]
                pygame.draw.circle(screen, (255, 255, 255), (int(ox), int(oy)), 5)

        if targets is not None:
            for target in np.asarray(targets):
                pygame.draw.circle(
                    screen,
                    (0, 255, 0),
                    (int(target[0]), int(target[1])),
                    self.cfg.target_radius,
                )

        if home is not None:
            pygame.draw.circle(
                screen,
                (255, 255, 0),
                (int(home[0]), int(home[1])),
                self.cfg.target_radius,
            )
