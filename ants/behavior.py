import math

from scipy.ndimage import gaussian_filter
import numpy as np
from numpy.typing import NDArray

# Target Home, Goal 
# Initial postion random , velocity random 
# Make a grid of markers , set them to 0 and when ever a particle on it raise the value 
# PArticles attract towards stronger value on the grid and also have randomness 
# Make the grid loose value with time 

MAX_FORCE = 50
MAX_SPEED = 100
ALIGNMENT_WEIGHT  = 0.0
RANDOM_WEIGHT = 0.5
import math
import numpy as np


def vel_dir_iterator(velocity):
    for theta in [45,0,-45]:
        radien = math.radians(theta)
        yield rotate_velocity(vx=velocity[0], vy=velocity[1],delta_rad=radien)

def rotate_velocity(vx: float, vy: float, delta_rad: float) -> tuple[float, float]:
  """Rotate (vx, vy) by delta_rad, preserving speed."""
  c = math.cos(delta_rad)
  s = math.sin(delta_rad)
  return (vx * c - vy * s, vx * s + vy * c)


def print_colored_grid(
    grid: np.ndarray,
    points: np.ndarray,
    origin: tuple[int, int] | None = None,
    selected_color: str = "\033[1;32m",  # bold green
    origin_color: str = "\033[1;33m",  # bold yellow
) -> None:
  reset = "\033[0m"
  selected_set = {(int(x), int(y)) for x, y in points}

  # Column width based on largest value so columns stay aligned
  max_val = int(np.max(grid)) if grid.size else 0
  min_val = int(np.min(grid)) if grid.size else 0
  width = max(len(str(max_val)), len(str(min_val))) + 1

  rows, cols = grid.shape
  for r in range(rows):
    row_cells = []
    for c in range(cols):
      cell_str = f"{int(grid[r, c]):>{width}}"
      coord = (c, r)  # (x, y) -> (col, row)

      if origin is not None and coord == (int(origin[0]), int(origin[1])):
        row_cells.append(f"{origin_color}{cell_str}{reset}")
      elif coord in selected_set:
        row_cells.append(f"{selected_color}{cell_str}{reset}")
      else:
        row_cells.append(cell_str)

    print(" ".join(row_cells))
    
class AntBehavior:
  
    def __init__(self) -> None:
        self.evaporation_rate = 0.05
        self.pheromone_deposition = 1
        self.max_pheromone = 50
        self.diffusion_sigma = 0.1


    def candidate_points_xy(self,
        sx: float,
        sy: float,
        vx: float,
        vy: float,
        half_angle_rad: float,
        width: int,
        height: int,
        max_dist: float | None = None,
        include_origin: bool = False,
    ) -> np.ndarray:
        speed = math.hypot(vx, vy)
        if speed == 0.0:
            raise ValueError("Velocity vector (vx, vy) cannot be zero.")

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
            return np.empty((0, 2), dtype=float)

        xx, yy = np.meshgrid(
            np.arange(x_min, x_max + 1),
            np.arange(y_min, y_max + 1),
            indexing="xy",
        )

        dx = xx - sx
        dy = yy - sy
        dist = np.hypot(dx, dy)
        dot = dx * ux + dy * uy

        valid = dot >= dist * cos_thresh
        if max_dist is not None:
            valid &= dist <= max_dist

        if include_origin:
            valid |= dist == 0
        else:
            valid &= dist > 0

        # Returns array of shape (K, 2) with columns [x, y]
        return np.column_stack((xx[valid], yy[valid]))
    
    def test(self):
        g = np.array([
            [10, 11, 12, 13, 14, 15],
            [20, 21, 22, 23, 24, 25],
            [30, 31, 32, 33, 34, 35],
            [40, 41, 42, 43, 44, 45],
            [50, 51, 52, 53, 54, 55],
        ])

        velocity = rotate_velocity(0,2, math.radians(0))
        half_angle = math.radians(22.5)  # 90 deg half-angle (180 deg forward cone)
        position = (2, 2)  # (sx, sy) -> x=2 (col 2), y=3 (row 3)
        sx, sy = position
        max_dist = 3
        
        for v in vel_dir_iterator(velocity=velocity):
            vx, vy = v
            height, width = g.shape  # height = 4 (rows), width = 6 (cols)

            points = self.candidate_points_xy(
                sx=sx,
                sy=sy,
                vx=vx,
                vy=vy,
                half_angle_rad=half_angle,
                width=width,
                height=height,
                max_dist=max_dist,
                include_origin=False,
            )
            print("\nOriginal array with selected cone cells highlighted:")
            print_colored_grid(g, points, origin=position)
            
            
    def find_best_dir(self, grid, sx, sy, velocity, max_dist=2):
        
        half_angle = math.radians(30)  # 90 deg half-angle (180 deg forward cone)
        best_val = float('-inf')
        best_vel = velocity
        for v in vel_dir_iterator(velocity=velocity):
            vx, vy = v
            height, width = grid.shape  # height = 4 (rows), width = 6 (cols)

            points = self.candidate_points_xy(
                sx=sx,
                sy=sy,
                vx=vx,
                vy=vy,
                half_angle_rad=half_angle,
                width=width,
                height=height,
                max_dist=max_dist,
                include_origin=False,
            )
            s = 0.0
            for c, r in points:
                s = s + grid[r, c]

            if s > best_val:
                best_val = s
                best_vel = v
        
        #print(best_vel)
        return best_vel, best_val
                    
    def find_best_8way_step(self,grid, x, y, filter_radius=1):
        """
        Finds the best 8-way neighboring cell to move to based on local neighborhood values.
        
        Parameters:
        - grid: 2D NumPy array
        - x, y: Current column and row coordinates of the particle
        - filter_radius: Size of the local window around each potential step (1 = 3x3 window)
        
        Returns:
        - best_dx, best_dy: The optimal step direction (-1, 0, or 1)
        - best_score: The aggregated window value at the destination
        """
        H, W = grid.shape
        patch_r = filter_radius + 1
        
        # Pad the grid to handle edge boundaries gracefully
        padded = np.pad(grid, pad_width=patch_r, mode='edge')
        px, py = x + patch_r, y + patch_r
        
        # Define all 8 possible movement directions plus staying still (0, 0)
        directions = [
            (-1,  0), # Up
            ( 1,  0), # Down
            ( 0, -1), # Left
            ( 0,  1), # Right
            (-1, -1), # Up-Left
            (-1,  1), # Up-Right
            ( 1, -1), # Down-Left
            ( 1,  1), # Down-Right
            ( 0,  0)  # Stay put if surrounded by lower values
        ]
        
        best_score = -np.inf
        best_dx, best_dy = 0, 0
        
        # Evaluate each neighboring target position
        for dx, dy in directions:
            # Center of the local neighborhood patch if the particle moves to (x + dx, y + dy)
            target_cx = px + dx
            target_cy = py + dy
            
            # Extract the local window around that target position
            window = padded[target_cy - filter_radius : target_cy + filter_radius + 1,
                            target_cx - filter_radius : target_cx + filter_radius + 1]
            
            # Aggregate the window (you can use np.sum or np.mean depending on your preference)
            score = np.sum(window)
            
            if score > best_score:
                best_score = score
                best_dx, best_dy = dx, dy
                
        return best_dx, best_dy
     
    def update_velocities(
           self,
           positions: NDArray[np.float32],
           velocities: NDArray[np.float32],
           obstacles: NDArray[np.float32],
           dt: float,
           mouse_position: NDArray[np.float32],
           mouse_mode: int,
           bounds: tuple[int, int],
           grid:NDArray[np.float32] | None = None,
           targets: NDArray[np.float32] | None = None,
           home:tuple[int, int] | None = None,
           goal: NDArray[np.int32] | None = None
       ) -> NDArray[np.float32]:
                    
        new_velocity = velocities.copy()
        N = len(positions)
        
        grid *= np.exp(-self.evaporation_rate * dt)
        
        for n in range(N):
            position = positions[n]
            velocity = velocities[n]
            x, y =  position.astype(int)
            
            searching_food = goal[n] == 0 or goal[n] == 2  #type:ignore
                        
            if searching_food:
                
                new_velocity[n], reached, found_scent  = self.search_food(targets=targets, position=position, velocity=velocity, grid = grid)
                
                if not reached:
                    if found_scent:
                        goal[n] = 2 #type:ignore
                    else:
                        goal[n] = 0 #type:ignore
                else:
                    print("Reached food")
                    goal[n] = 1 #type:ignore
                    

            else:
                new_velocity[n], reached = self.go_to_nest(targets=home, position=position, velocity=velocity, grid = grid, home=home)

                if reached:
                    print("Reached home")
                    goal[n] = 0 #type:ignore

                grid[x, y] = 25 #type:ignore
                #grid[x, y] = min( #type:ignore
                #                grid[x, y] + self.pheromone_deposition, #type:ignore
                #                self.max_pheromone
                #            )
            
            
        return new_velocity
    
    
    # Leave no pheromones trails
    # Point and go to stroner pheromones + some random valriable also  
    def search_food(self, targets, position, velocity, grid):
        diff = targets - position
        dist = np.linalg.norm(diff)

        close_to_target = (dist < 50)
        reached = False
        
        if np.any(close_to_target):
            reached = True

        best_vel, best_val  = self.find_best_dir(grid, position[0], position[1], velocity, 7)
        
        if best_val > 1e-6:
                return best_vel, reached , True

        if np.random.random() < 0.01:        
            return np.random.uniform(-1, 1,size=2) * np.random.randint(20, 30), reached, False
        else:
            return velocity, reached, False
        
        
    # Leave  pheromones while every few steps or continues 
    # Can follow the pheromones if not then random 
    
    def go_to_nest(self, targets, position, velocity, grid, home):
        
        diff = targets - position
        dist = np.linalg.norm(diff)

        close_to_target = (dist < 50)
        reached = False
        
        if np.any(close_to_target):
            reached = True
        
        if np.random.random() < 0.01:        
            return np.random.uniform(-1, 1,size=2) * np.random.randint(20, 30), reached
        else:
            home_diff = home - position
            home_dist = np.linalg.norm(home_diff)
            home_direction = home_diff / (home_dist + 1e-5)
                
            speed = np.linalg.norm(velocity)
            velocity = speed * home_direction
            return velocity, reached
                