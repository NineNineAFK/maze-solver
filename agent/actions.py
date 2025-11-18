from enum import Enum

class Actions(Enum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

# Action mapping for easy reference
ACTION_MAPPING = {
    Actions.UP: (-1, 0),
    Actions.RIGHT: (0, 1),
    Actions.DOWN: (1, 0),
    Actions.LEFT: (0, -1)
}

def get_action_name(action_id):
    """Get action name from action ID"""
    action_names = {0: "UP", 1: "RIGHT", 2: "DOWN", 3: "LEFT"}
    return action_names.get(action_id, "UNKNOWN")