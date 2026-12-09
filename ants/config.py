from dataclasses import dataclass
from visual.default import Configuration

@dataclass
class Config(Configuration):

    width: int = 1100
    height: int = 750

    initial_particles: int = 200
    initial_obstacles: int = 0
    initial_targets: int = 2
    init_grid:bool = True
    home_position:tuple[int, int] = (1000,150)
    
    # Initial state only; implement your own dynamics in behavior.py
    initial_speed_min: float = 35.0
    initial_speed_max: float = 85.0

    particle_spawn_bounds: tuple[tuple[float, float], tuple[float, float]] | None = ((1000, 1050), (100, 150))
    target_spawn_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None # ((100, 150), (600, 650))
    
    # Initial state only; implement your own dynamics in behavior.py
    initial_speed_min: float = 20.0
    initial_speed_max: float = 30.0
    
    min_particle_brightness: int = 255
    max_particle_brightness: int = 255
