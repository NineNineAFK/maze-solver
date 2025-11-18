import numpy as np
import random
import matplotlib.pyplot as plt

class MazeEnv:
    def __init__(self, size=10, wall_probability=0.2):
        self.size = size
        self.wall_probability = wall_probability
        
        # Action and observation spaces
        self.action_space = ActionSpace(4)  # 0: UP, 1: RIGHT, 2: DOWN, 3: LEFT
        self.observation_space = ObservationSpace(size * size)
        
        # Generate maze
        self.maze = self._generate_maze()
        
        # Positions
        self.start_pos = (0, 0)
        self.goal_pos = (size-1, size-1)
        self.current_pos = self.start_pos
        
        # Ensure start and goal are not walls
        self.maze[self.start_pos] = 0
        self.maze[self.goal_pos] = 0
        
    def _generate_maze(self):
        """Generate a random maze with walls"""
        maze = np.zeros((self.size, self.size))
        
        # Add random walls
        for i in range(self.size):
            for j in range(self.size):
                if random.random() < self.wall_probability:
                    maze[i, j] = 1
        
        return maze
    
    def _pos_to_state(self, pos):
        """Convert (row, col) position to single state number"""
        return pos[0] * self.size + pos[1]
    
    def _state_to_pos(self, state):
        """Convert single state number to (row, col) position"""
        return (state // self.size, state % self.size)
    
    def reset(self):
        """Reset environment to start position"""
        self.current_pos = self.start_pos
        return self._pos_to_state(self.current_pos)
    
    def step(self, action):
        """Execute one step in the environment"""
        row, col = self.current_pos
        
        # Calculate new position based on action
        if action == 0:  # UP
            new_row, new_col = max(0, row - 1), col
        elif action == 1:  # RIGHT
            new_row, new_col = row, min(self.size - 1, col + 1)
        elif action == 2:  # DOWN
            new_row, new_col = min(self.size - 1, row + 1), col
        elif action == 3:  # LEFT
            new_row, new_col = row, max(0, col - 1)
        else:
            new_row, new_col = row, col  # Invalid action
        
        # Check if new position is valid (not a wall)
        if self.maze[new_row, new_col] == 0:
            self.current_pos = (new_row, new_col)
        # If wall, agent stays in current position
        
        # Calculate reward
        if self.current_pos == self.goal_pos:
            reward = 100.0  # Large reward for reaching goal
            done = True
        else:
            reward = -1.0  # Small penalty for each step
            done = False
        
        next_state = self._pos_to_state(self.current_pos)
        return next_state, reward, done, {}
    
    def render(self):
        """Render the current state of the maze"""
        display_maze = self.maze.copy()
        
        # Mark current position and goal
        curr_row, curr_col = self.current_pos
        goal_row, goal_col = self.goal_pos
        
        # Create visualization
        symbols = np.full((self.size, self.size), '.', dtype='<U1')
        symbols[self.maze == 1] = '#'  # Walls
        symbols[goal_row, goal_col] = 'G'  # Goal
        symbols[curr_row, curr_col] = 'A'  # Agent
        
        print("\nMaze:")
        print("Legend: A=Agent, G=Goal, #=Wall, .=Empty")
        for row in symbols:
            print(' '.join(row))
        print(f"Agent at: {self.current_pos}, Goal at: {self.goal_pos}")
        print()
    
    def render_matplotlib(self):
        """Render maze using matplotlib"""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Create color map
        display_maze = self.maze.copy().astype(float)
        curr_row, curr_col = self.current_pos
        goal_row, goal_col = self.goal_pos
        
        display_maze[goal_row, goal_col] = 0.5  # Goal in gray
        display_maze[curr_row, curr_col] = 0.8  # Agent in light color
        
        ax.imshow(display_maze, cmap='RdYlBu', vmin=0, vmax=1)
        ax.set_title('Maze Environment')
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Add text annotations
        ax.text(curr_col, curr_row, 'A', ha='center', va='center', fontsize=14, fontweight='bold')
        ax.text(goal_col, goal_row, 'G', ha='center', va='center', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.show()

class ActionSpace:
    def __init__(self, n):
        self.n = n
    
    def sample(self):
        return random.randint(0, self.n - 1)

class ObservationSpace:
    def __init__(self, n):
        self.n = n