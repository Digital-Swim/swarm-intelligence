
import math
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray


MAX_FORCE = 50.0
MAX_SPEED = 100.0


def rotate_velocity(
    vx: float,
    vy: float,
    delta_rad: float,
) -> Tuple[float, float]:
    """Rotate a 2D velocity vector, preserving its magnitude."""
    c = math.cos(delta_rad)
    s = math.sin(delta_rad)

    return vx * c - vy * s, vx * s + vy * c


def vel_dir_iterator(velocity):
    for degrees in (45, 0, -45):
        yield rotate_velocity(
            float(velocity[0]),
            float(velocity[1]),
            math.radians(degrees),
        )


class AntBehavior:
    """Ant-like steering using a pheromone grid indexed as grid[y, x]."""

    def __init__(self) -> None:
        self.evaporation_rate = 0.05
        self.pheromone_deposition = 10.0
        self.max_pheromone = 50.0
        self.diffusion_sigma = 0.1
        self.target_reach_distance = 50.0
        self.home_reach_distance = 10.0
        self.random_turn_probability = 0.01

        # Boundary steering.
        self.boundary_margin = 35.0
        self.boundary_strength = 2.5
        
        self.test_n = 0

    @staticmethod
    def _as_points(points, name: str) -> NDArray[np.float32]:
        if points is None:
            return np.empty((0, 2), dtype=np.float32)

        arr = np.asarray(points, dtype=np.float32)

        if arr.size == 0:
            return np.empty((0, 2), dtype=np.float32)

        if arr.ndim == 1:
            if arr.shape[0] < 2:
                raise ValueError(
                    f"{name} must have shape (2,), (N, 2), or (N, 3)."
                )

            arr = arr.reshape(1, -1)

        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(
                f"{name} must have shape (2,), (N, 2), or (N, 3)."
            )

        if not np.all(np.isfinite(arr[:, :2])):
            raise ValueError(
                f"{name} contains NaN or infinity."
            )

        return arr[:, :2]

    def candidate_points_xy(
        self,
        sx: float,
        sy: float,
        vx: float,
        vy: float,
        half_angle_rad: float,
        width: int,
        height: int,
        max_dist: Optional[float] = None,
        include_origin: bool = False,
    ) -> NDArray[np.int32]:

        speed = math.hypot(vx, vy)

        if speed == 0.0:
            return np.empty((0, 2), dtype=np.int32)

        ux, uy = vx / speed, vy / speed
        cos_thresh = math.cos(half_angle_rad) - 1e-9

        if max_dist is not None:
            x_min = max(0, math.ceil(sx - max_dist))
            x_max = min(width - 1, math.floor(sx + max_dist))

            y_min = max(0, math.ceil(sy - max_dist))
            y_max = min(height - 1, math.floor(sy + max_dist))
        else:
            x_min, x_max = 0, width - 1
            y_min, y_max = 0, height - 1

        if x_min > x_max or y_min > y_max:
            return np.empty((0, 2), dtype=np.int32)

        xx, yy = np.meshgrid(
            np.arange(x_min, x_max + 1),
            np.arange(y_min, y_max + 1),
            indexing="xy",
        )

        dx = xx - sx
        dy = yy - sy

        distance = np.hypot(dx, dy)
        dot = dx * ux + dy * uy

        valid = dot >= distance * cos_thresh

        if max_dist is not None:
            valid &= distance <= max_dist

        if include_origin:
            valid |= distance == 0
        else:
            valid &= distance > 0

        return np.column_stack(
            (xx[valid], yy[valid])
        ).astype(np.int32)


    def _apply_boundary_steering(
        self,
        position,
        velocity,
        width: int,
        height: int,
    ) -> NDArray[np.float32]:
        """Prevent ants from pushing into walls while steering them inward."""

        velocity = np.asarray(velocity, dtype=np.float32).copy()

        speed = float(np.linalg.norm(velocity))

        if speed < 1e-6:
            return velocity

        x = float(position[0])
        y = float(position[1])

        margin = self.boundary_margin

        # Inward steering force.
        force = np.zeros(2, dtype=np.float32)

        # Left wall.
        if x < margin:
            force[0] += (margin - x) / margin

        # Right wall.
        if x > width - 1 - margin:
            force[0] -= (x - (width - 1 - margin)) / margin

        # Top wall.
        if y < margin:
            force[1] += (margin - y) / margin

        # Bottom wall.
        if y > height - 1 - margin:
            force[1] -= (y - (height - 1 - margin)) / margin

        direction = velocity / speed

        # Remove movement pointing out of the simulation.
        if x <= 1 and direction[0] < 0:
            direction[0] = 0

        if x >= width - 2 and direction[0] > 0:
            direction[0] = 0

        if y <= 1 and direction[1] < 0:
            direction[1] = 0

        if y >= height - 2 and direction[1] > 0:
            direction[1] = 0

        # Add inward steering.
        direction += 3.0 * force

        norm = float(np.linalg.norm(direction))

        if norm < 1e-6:
            direction = force
            norm = float(np.linalg.norm(direction))

        if norm > 1e-6:
            direction /= norm

        return (direction * speed).astype(np.float32)


    def find_best_dir(
        self,
        grid,
        sx,
        sy,
        velocity,
        max_dist=20,
        avoid=None,
    ):

        # If ant is close to a boundary, ignore all other logic.
        boundary_margin = self.boundary_margin + 50

        if (
            sx <= boundary_margin
            or sx >= grid.shape[1] - 1 - boundary_margin
            or sy <= boundary_margin
            or sy >= grid.shape[0] - 1 - boundary_margin
        ):
            return velocity, 0.0

        velocity = np.asarray(
            velocity, dtype=np.float32
        )

        speed = float(np.linalg.norm(velocity))

        if speed < 1e-6:
            return velocity, 0.0

        if avoid is not None:
            avoid = np.asarray(
                avoid, dtype=np.float32
            )

            if avoid.size == 0:
                direction_new = velocity / speed

            else:
                avoid = avoid.reshape(-1, 2)

                differences = avoid - np.array(
                    [sx, sy], dtype=np.float32
                )

                distances = np.linalg.norm(
                    differences, axis=1
                )

                closest_index = np.argmin(distances)

                avoid_dist = float(
                    distances[closest_index]
                )

                if avoid_dist > 1e-6:
                    direction_new = (
                        -differences[closest_index] / avoid_dist
                    )
                else:
                    direction_new = velocity / speed

        else:
            direction_new = velocity / speed

        if grid is None or grid.size == 0:
            return direction_new * speed, 0.0

        height, width = grid.shape

        best_value = float("-inf")
        best_velocity = None

        for candidate_velocity in vel_dir_iterator(direction_new):

            candidate_velocity = np.asarray(
                candidate_velocity,
                dtype=np.float32,
            )

            candidate_speed = float(
                np.linalg.norm(candidate_velocity)
            )

            if candidate_speed < 1e-6:
                continue

            candidate_direction = (
                candidate_velocity / candidate_speed
            )

            direction_dot = np.dot(
                candidate_direction,
                direction_new,
            )

            if direction_dot < 0:
                continue

            points = self.candidate_points_xy(
                sx=sx,
                sy=sy,
                vx=candidate_velocity[0],
                vy=candidate_velocity[1],
                half_angle_rad=math.radians(30),
                width=width,
                height=height,
                max_dist=max_dist,
                include_origin=False,
            )

            score = (
                float(np.sum(grid[points[:, 1], points[:, 0]]))
                if len(points)
                else 0.0
            )

            if score > best_value:
                best_value = score
                best_velocity = candidate_direction * speed

        if best_velocity is None:
            best_velocity = direction_new * speed
            best_value = 0.0

        return best_velocity, best_value
    
    def _random_velocity(self) -> NDArray[np.float32]:
        direction = np.random.uniform(
            -1.0, 1.0, size=2
        )

        norm = np.linalg.norm(direction)

        if norm < 1e-8:
            direction = np.array(
                [1.0, 0.0], dtype=np.float32
            )
        else:
            direction /= norm

        speed = np.random.uniform(20.0, 30.0)

        return (direction * speed).astype(np.float32)

    def walk(
        self,
        targets,
        position,
        velocity,
        grid,
        avoid=None,
    ):

        target_points = self._as_points(
            targets, "targets"
        )

        reached = False

        if len(target_points):
            distances = np.linalg.norm(
                target_points - position[:2],
                axis=1,
            )

            reached = bool(
                np.any(
                    distances < self.target_reach_distance
                )
            )

        best_velocity, best_value = self.find_best_dir(
            grid,
            float(position[0]),
            float(position[1]),
            velocity,
            max_dist=20,
            avoid=avoid,
        )

        if best_value > 1e-6:
            return best_velocity, reached, True

        if np.random.random() < self.random_turn_probability:
            return self._random_velocity(), reached, False

        return np.asarray(
            velocity, dtype=np.float32
        ), reached, False

    def update_velocities(
        self,
        positions: NDArray[np.float32],
        velocities: NDArray[np.float32],
        obstacles: NDArray[np.float32],
        dt: float,
        mouse_position: NDArray[np.float32],
        mouse_mode: int,
        bounds: Tuple[int, int],
        grid: Optional[NDArray[np.float32]] = None,
        targets: Optional[NDArray[np.float32]] = None,
        home: Optional[Tuple[float, float]] = None,
        goal: Optional[NDArray[np.int32]] = None,
    ) -> NDArray[np.float32]:

        positions = np.asarray(
            positions, dtype=np.float32
        )

        velocities = np.asarray(
            velocities, dtype=np.float32
        )

        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError(
                "positions must have shape (N, 2)."
            )

        if velocities.shape != positions.shape:
            raise ValueError(
                "velocities must have the same shape as positions."
            )

        width, height = bounds

        if width <= 0 or height <= 0:
            raise ValueError(
                "bounds must contain positive (width, height)."
            )

        if grid is not None:
            if grid.shape != (height, width):
                raise ValueError(
                    "grid must have shape (height, width)."
                )

            if dt > 0:
                grid *= math.exp(
                    -self.evaporation_rate * dt
                )

        if goal is None:
            goal = np.zeros(
                len(positions), dtype=np.int32
            )

        elif goal.shape != (len(positions),):
            raise ValueError(
                "goal must contain exactly one state per particle."
            )

        new_velocity = velocities.copy()

        for n, position in enumerate(positions):

            # Safe grid coordinates.
            x = int(np.clip(
                math.floor(float(position[0])),
                0,
                width - 1,
            ))

            y = int(np.clip(
                math.floor(float(position[1])),
                0,
                height - 1,
            ))

            velocity = velocities[n]

            if goal[n] != 1:

                # Searching for food.
                new_velocity[n], reached, found_scent = (
                    self.walk(
                        targets=targets,
                        position=position,
                        velocity=velocity,
                        grid=grid,
                        avoid=home,
                    )
                )

                if reached:
                    goal[n] = 1

                elif found_scent:
                    goal[n] = 2

                else:
                    goal[n] = 0

            else:

                # Returning home.
                new_velocity[n], reached, found_scent = (
                    self.walk(
                        targets=home,
                        position=position,
                        velocity=velocity,
                        grid=grid,
                        avoid=targets,
                    )
                )

                if self.test_n == 0:
                    self.test_n = n

                #if n == self.test_n:
                #    print(
                #        f"Ant {n}: pos={position}, vel={velocity}, "
                #        f"new_vel={new_velocity[n]}, reached={reached}, "
                #        f"found_scent={found_scent}, goal={goal[n]}"
                #    )
                                                        
                # Deposit pheromones.
                if grid is not None:
                    grid[y, x] = min(
                        float(grid[y, x])
                        + self.pheromone_deposition,
                        self.max_pheromone,
                    )

                if reached:
                    goal[n] = 0

            # Optional mouse interaction.
            if mouse_mode in (-1, 1):

                mouse_delta = (
                    np.asarray(
                        mouse_position,
                        dtype=np.float32,
                    )[:2]
                    - position[:2]
                )

                distance = float(
                    np.linalg.norm(mouse_delta)
                )

                if distance > 1e-6:

                    mouse_direction = (
                        mouse_delta / distance
                    )

                    if mouse_mode == -1:
                        mouse_direction = -mouse_direction

                    speed = float(
                        np.linalg.norm(new_velocity[n])
                    )

                    new_velocity[n] = (
                        0.8 * new_velocity[n]
                        + 0.2 * speed * mouse_direction
                    ).astype(np.float32)

            # Apply boundary steering AFTER all other forces.
            new_velocity[n] = self._apply_boundary_steering(
                position,
                new_velocity[n],
                width,
                height,
            )

            # Enforce maximum speed.
            speed = float(
                np.linalg.norm(new_velocity[n])
            )

            if speed > MAX_SPEED:
                new_velocity[n] *= MAX_SPEED / speed

        return new_velocity


    def update_velocities1(
        self,
        positions: NDArray[np.float32],
        velocities: NDArray[np.float32],
        obstacles: NDArray[np.float32],
        dt: float,
        mouse_position: NDArray[np.float32],
        mouse_mode: int,
        bounds: Tuple[int, int],
        grid: Optional[NDArray[np.float32]] = None,
        targets: Optional[NDArray[np.float32]] = None,
        home: Optional[Tuple[float, float]] = None,
        goal: Optional[NDArray[np.int32]] = None,
    ) -> NDArray[np.float32]:

        new_velocity = velocities.copy()
        width, height = bounds
        
        for n, position in enumerate(positions):
            
            new_velocity[n] = self._apply_boundary_steering(
                position,
                new_velocity[n],
                width,
                height,
            )

        return new_velocity