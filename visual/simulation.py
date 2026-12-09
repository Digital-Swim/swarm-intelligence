
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
from visual.default import Configuration


class Simulation:
    """Owns particle state and integrates behavior velocities."""

    def __init__(self, config: Configuration):
        self.cfg = config
        self.reset()

    @property
    def count(self) -> int:
        return len(self.positions)

    def _create_initial_positions(
        self,
        count: int,
        spawn_bounds: Optional[
            Tuple[Tuple[float, float], Tuple[float, float]]
        ],
        fixed_positions: Optional[Sequence[Sequence[float]]],
    ) -> np.ndarray:

        if count < 0:
            raise ValueError(
                "Particle/obstacle/target counts cannot be negative."
            )

        if spawn_bounds is None:
            x_bounds = (0.0, float(self.cfg.width))
            y_bounds = (0.0, float(self.cfg.height))
        else:
            x_bounds, y_bounds = spawn_bounds

        if x_bounds[0] > x_bounds[1] or y_bounds[0] > y_bounds[1]:
            raise ValueError(
                "Spawn bounds must be ordered from minimum to maximum."
            )

        if x_bounds[0] < 0 or x_bounds[1] > self.cfg.width:
            raise ValueError(
                "X spawn bounds must lie within the simulation width."
            )

        if y_bounds[0] < 0 or y_bounds[1] > self.cfg.height:
            raise ValueError(
                "Y spawn bounds must lie within the simulation height."
            )

        if fixed_positions is None:
            fixed = np.empty((0, 2), dtype=np.float32)
        else:
            fixed = np.asarray(fixed_positions, dtype=np.float32)

            if fixed.size == 0:
                fixed = np.empty((0, 2), dtype=np.float32)

            elif fixed.ndim != 2 or fixed.shape[1] != 2:
                raise ValueError(
                    "Initial positions must have shape (N, 2), "
                    "containing (x, y) pairs."
                )

            elif not np.all(np.isfinite(fixed)):
                raise ValueError(
                    "Initial positions must contain only finite coordinates."
                )

        if len(fixed) > count:
            raise ValueError(
                "Initial positions cannot exceed the configured count."
            )

        if len(fixed):
            if (
                np.any(fixed[:, 0] < 0)
                or np.any(fixed[:, 0] >= self.cfg.width)
            ):
                raise ValueError(
                    "Fixed X positions must satisfy 0 <= x < width."
                )

            if (
                np.any(fixed[:, 1] < 0)
                or np.any(fixed[:, 1] >= self.cfg.height)
            ):
                raise ValueError(
                    "Fixed Y positions must satisfy 0 <= y < height."
                )

        random_count = count - len(fixed)

        random_positions = np.column_stack((
            np.random.uniform(
                x_bounds[0], x_bounds[1], random_count
            ),
            np.random.uniform(
                y_bounds[0], y_bounds[1], random_count
            ),
        )).astype(np.float32)

        return np.concatenate(
            (fixed, random_positions), axis=0
        )

    def reset(self) -> None:
        if self.cfg.width <= 0 or self.cfg.height <= 0:
            raise ValueError(
                "Simulation width and height must be positive."
            )

        self.positions = self._create_initial_positions(
            self.cfg.initial_particles,
            self.cfg.particle_spawn_bounds,
            self.cfg.initial_particle_positions,
        )

        self.obstacles = self._create_initial_positions(
            self.cfg.initial_obstacles,
            self.cfg.obstacle_spawn_bounds,
            self.cfg.initial_obstacle_positions,
        )

        self.targets = self._create_initial_positions(
            self.cfg.initial_targets,
            self.cfg.target_spawn_bounds,
            self.cfg.initial_target_positions,
        )

        self.home_position = None

        if self.cfg.home_position is not None:
            home = np.asarray(
                self.cfg.home_position, dtype=np.float32
            )

            if home.shape != (2,) or not np.all(np.isfinite(home)):
                raise ValueError(
                    "home_position must be a finite (x, y) pair."
                )

            if not (
                0 <= home[0] < self.cfg.width
                and 0 <= home[1] < self.cfg.height
            ):
                raise ValueError(
                    "home_position must lie inside the simulation bounds."
                )

            self.home_position = home

        angles = np.random.uniform(
            0.0, 2.0 * np.pi, self.count
        )

        speeds = np.random.uniform(
            self.cfg.initial_speed_min,
            self.cfg.initial_speed_max,
            self.count,
        )

        self.velocities = np.column_stack((
            np.cos(angles) * speeds,
            np.sin(angles) * speeds,
        )).astype(np.float32)

        # Grid convention: grid[y, x].
        self.grid = (
            np.zeros(
                (self.cfg.height, self.cfg.width),
                dtype=np.float32,
            )
            if self.cfg.init_grid
            else None
        )

        # 0 = searching
        # 1 = returning home
        # 2 = following scent
        self.goal = np.zeros(
            self.count, dtype=np.int32
        )

        self.validate_state()

    def validate_positions(self) -> None:
        if self.positions.ndim != 2 or self.positions.shape[1] != 2:
            raise ValueError(
                "positions must have shape (N, 2), with columns (x, y)."
            )

        if not np.all(np.isfinite(self.positions)):
            raise ValueError(
                "Particle positions contain NaN or infinity."
            )

        # Solid boundaries: never wrap.
        self.positions[:, 0] = np.clip(
            self.positions[:, 0],
            0.0,
            float(self.cfg.width - 1),
        )

        self.positions[:, 1] = np.clip(
            self.positions[:, 1],
            0.0,
            float(self.cfg.height - 1),
        )

    def validate_state(self) -> None:
        self.validate_positions()

        if self.velocities.shape != self.positions.shape:
            raise ValueError(
                "velocities must have the same shape as positions."
            )

        if not np.all(np.isfinite(self.velocities)):
            raise ValueError(
                "Particle velocities contain NaN or infinity."
            )

        if self.goal.shape != (self.count,):
            raise ValueError(
                "goal must contain exactly one state per particle."
            )

        if (
            self.grid is not None
            and self.grid.shape != (
                self.cfg.height,
                self.cfg.width,
            )
        ):
            raise ValueError(
                "grid must have shape (height, width)."
            )

    def add_particles(self, amount: int) -> None:
        amount = max(0, int(amount))

        if amount == 0:
            return

        p = np.column_stack((
            np.random.uniform(0, self.cfg.width, amount),
            np.random.uniform(0, self.cfg.height, amount),
        )).astype(np.float32)

        angles = np.random.uniform(
            0.0, 2.0 * np.pi, amount
        )

        speeds = np.random.uniform(
            self.cfg.initial_speed_min,
            self.cfg.initial_speed_max,
            amount,
        )

        v = np.column_stack((
            np.cos(angles) * speeds,
            np.sin(angles) * speeds,
        )).astype(np.float32)

        self.positions = np.concatenate(
            (self.positions, p), axis=0
        )

        self.velocities = np.concatenate(
            (self.velocities, v), axis=0
        )

        self.goal = np.concatenate((
            self.goal,
            np.zeros(amount, dtype=np.int32),
        ))

        self.validate_state()

    def remove_particles(self, amount: int) -> None:
        keep = max(
            0, self.count - max(0, int(amount))
        )

        self.positions = self.positions[:keep]
        self.velocities = self.velocities[:keep]
        self.goal = self.goal[:keep]

        self.validate_state()

    def step(
        self,
        dt: float,
        update_velocities: Callable,
        mouse_position=(0.0, 0.0),
        mouse_mode: int = 0,
    ) -> None:

        if dt < 0 or not np.isfinite(dt):
            raise ValueError(
                "dt must be a finite, non-negative number."
            )

        if self.count == 0:
            return

        updated = update_velocities(
            positions=self.positions,
            velocities=self.velocities,
            obstacles=self.obstacles,
            targets=self.targets,
            dt=dt,
            mouse_position=np.asarray(
                mouse_position, dtype=np.float32
            ),
            mouse_mode=mouse_mode,
            bounds=(self.cfg.width, self.cfg.height),
            grid=self.grid,
            home=self.home_position,
            goal=self.goal,
        )

        updated = np.asarray(
            updated, dtype=np.float32
        )

        if updated.shape != self.velocities.shape:
            raise ValueError(
                "update_velocities must return an array "
                "with shape (N, 2)."
            )

        if not np.all(np.isfinite(updated)):
            raise ValueError(
                "update_velocities returned NaN or infinite velocities."
            )

        self.velocities = updated

        proposed = self.positions + self.velocities * dt

        hit_left = proposed[:, 0] < 0
        hit_right = proposed[:, 0] > self.cfg.width - 1
        hit_top = proposed[:, 1] < 0
        hit_bottom = proposed[:, 1] > self.cfg.height - 1

        self.positions = np.clip(
            proposed,
            [0, 0],
            [self.cfg.width - 1, self.cfg.height - 1],
        )

        self.velocities[hit_left & (self.velocities[:, 0] < 0), 0] = 0
        self.velocities[hit_right & (self.velocities[:, 0] > 0), 0] = 0
        self.velocities[hit_top & (self.velocities[:, 1] < 0), 1] = 0
        self.velocities[hit_bottom & (self.velocities[:, 1] > 0), 1] = 0

        self.validate_state()
