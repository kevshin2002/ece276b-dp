import os
import numpy as np
import gymnasium as gym
import pickle
import matplotlib.pyplot as plt
import imageio
import random
from minigrid.core.world_object import Goal, Key, Door

MF = 0  # Move Forward
TL = 1  # Turn Left
TR = 2  # Turn Right
PK = 3  # Pickup Key
UD = 4  # Unlock Door

toStr = {
    0:'MF',
    1:'TL',
    2:'TR',
    3:'PK',
    4:'UD'
}

def get_walls(env):
    walls = []
    for x in range(1, env.width-1):
        for y in range(1, env.height-1):
            tile = env.grid.get(x, y)
            if tile is not None and tile.type == 'wall':
                walls.append((x, y)) 
    return walls

def motion_model_A(x, u, info, walls):
    x0, x1, facing, door_open, has_key = x
    if invalid_action_A(x, u, info, walls) or [x0, x1] == list(info['goal_pos']):
        return (x0, x1, facing, door_open, has_key)

    if u == 0:
        dx = [-1, 0, 1, 0][facing]
        dy = [0, -1, 0, 1][facing]
        return (x0 + dx, x1 + dy, facing, door_open, has_key)
    if u == 1:
        return (x0, x1, (facing - 1) % 4, door_open, has_key)
    if u == 2:
        return (x0, x1, (facing + 1) % 4, door_open, has_key)
    if u == 3:
        return (x0, x1, facing, door_open, 1)
    if u == 4:
        return (x0, x1, facing, 1, has_key)

def motion_model_B(x, u, info, walls, key_loc, goal_loc):
    x0, x1, facing, door1_open, door2_open, goal_id, key_id, has_key = x
    new_state = [x0, x1, facing, door1_open, door2_open, goal_id, key_id, has_key]

    if invalid_action_B(x, u, info, walls, key_loc, goal_loc):
        return tuple(new_state)

    if (x0, x1) in [(6, 1), (7, 3), (6, 6)]:
        return tuple(new_state)

    if u == MF:
        dx = [-1, 0, 1, 0][facing]
        dy = [0, -1, 0, 1][facing]
        nx, ny = new_state[0] + dx, new_state[1] + dy

        # Check if the next square is inside bounds
        if 0 <= nx < info['height'] and 0 <= ny < info['width']:
            # Now check if moving into a wall or a closed door
            blocked = False
            if (nx, ny) in walls:
                blocked = True
            if (nx, ny) == (5, 3) and not door1_open:
                blocked = True
            if (nx, ny) == (5, 7) and not door2_open:
                blocked = True

            if not blocked:
                new_state[0] = nx
                new_state[1] = ny

    elif u == TL:
        new_state[2] = (facing - 1) % 4

    elif u == TR:
        new_state[2] = (facing + 1) % 4

    elif u == PK:
        # Pick up key (assuming invalid_action_B already ensures adjacent + facing)
        new_state[7] = 1

    elif u == UD:
        # Unlock door (assuming invalid_action_B already ensures adjacent + facing)
        if (x0, x1) == (4, 3):
            new_state[3] = 1 
        elif (x0, x1) == (4, 7):
            new_state[4] = 1
    return tuple(map(int, new_state))


def stage_cost_A(x, u, info, U, walls):
    return np.inf if invalid_action_A(x, u, info, walls) else U[u]

def stage_cost_B(x, u, info, U, walls, key_loc, goal_loc):
     return np.inf if invalid_action_B(x, u, info, walls, key_loc, goal_loc) else U[u]

def terminal_cost(X, goal):
    q = np.full(X.shape, np.inf)

    if isinstance(goal, np.ndarray) and goal.ndim == 1:
        goal = [goal.tolist()]
    elif isinstance(goal, list) and isinstance(goal[0], np.ndarray):
        goal = [g.tolist() for g in goal]

    for g in goal:
        if q.ndim == 5:  # Part A: (h, h, 4, 2, 2)
            q[g[0], g[1], :, :, :] = 0
        elif q.ndim == 8:  # Part B: (h, h, 4, 2, 2, 3, 3, 2)
            q[g[0], g[1], :, :, :, :, :, :] = 0

    return q


def invalid_action_A(x, u, info, walls):
    x0, x1, facing, door_open, has_key = x

    if x0 == 0 or x1 == 0 or x0 == info['height']-1 or x1 == info['height']-1:
        return True
    if (x0, x1) in walls:
        return True
    if not door_open and np.all([x0, x1] == info['door_pos']):
        return True
    if u == 3 and pickup_invalid_A(x, info):
        return True
    if u == 4 and unlock_invalid_A(x, info):
        return True
    return False

def pickup_invalid_A(x, info):
    x0, x1, facing, _, has_key = x
    key_x, key_y = info['key_pos']

    if has_key:
        return True
    if [x0, x1] == [key_x, key_y+1] and facing == 1:
        return False
    if [x0, x1] == [key_x, key_y-1] and facing == 3:
        return False
    if [x0, x1] == [key_x+1, key_y] and facing == 0:
        return False
    if [x0, x1] == [key_x-1, key_y] and facing == 2:
        return False
    return True

def unlock_invalid_A(x, info):
    x0, x1, facing, door_open, has_key = x
    door_x, door_y = info['door_pos']

    if not has_key or door_open:
        return True
    if [x0, x1] == [door_x-1, door_y] and facing == 2:
        return False
    return True

def invalid_action_B(x, u, info, walls, key_loc, goal_loc):
    x0, x1, facing, door1_open, door2_open, goal_id, key_id, has_key = x
    if x0 == 0 or x1 == 0 or x0 == info['height']-1 or x1 == info['width']-1:
        return True
    if (x0, x1) in walls:
        return True
    if door_closed(x, info):
        return True
    if u == PK and pickup_invalid_B(x, key_loc):
        return True
    if u == UD and unlock_invalid_B(x):
        return True

    if u == MF:
        dx = [-1, 0, 1, 0][facing]
        dy = [0, -1, 0, 1][facing]
        nx, ny = x0 + dx, x1 + dy
        if (nx < 0 or nx >= info['height'] or ny < 0 or ny >= info['width'] or (nx, ny) in walls):
            return True

    return False


def door_closed(x, info):
    x0, x1, door1_open, door2_open = x[0], x[1], x[3], x[4]
    if (x0, x1) == (5,3) and not door1_open:
        return True
    if (x0, x1) == (5,7) and not door2_open:
        return True
    return False

def pickup_invalid_B(x, key_loc):
    x0, x1, facing, _, _, _, key_id, has_key = x
    key_x, key_y = key_loc[key_id]
    if has_key:
        return True
    if [x0, x1] == [key_x, key_y+1] and facing == 1:
        return False
    if [x0, x1] == [key_x, key_y-1] and facing == 3:
        return False
    if [x0, x1] == [key_x+1, key_y] and facing == 0:
        return False
    if [x0, x1] == [key_x-1, key_y] and facing == 2:
        return False
    return True

def unlock_invalid_B(x):
    x0, x1, facing, door1_open, door2_open, _, _, has_key = x
    if not has_key:
        return True
    if [x0, x1] == [4,3] and facing == 2 and not door1_open:
        return False
    if [x0, x1] == [4,7] and facing == 2 and not door2_open:
        return False
    return True

def step_cost(action):
    # You should implement the stage cost by yourself
    # Feel free to use it or not
    # ************************************************
    return 1 # All actions are equal

def step(env, action):
    """
    Take Action
    ----------------------------------
    actions:
        0 # Move forward (MF)
        1 # Turn left (TL)
        2 # Turn right (TR)
        3 # Pickup the key (PK)
        4 # Unlock the door (UD)
    """
    actions = {
        0: env.unwrapped.actions.forward,
        1: env.unwrapped.actions.left,
        2: env.unwrapped.actions.right,
        3: env.unwrapped.actions.pickup,
        4: env.unwrapped.actions.toggle,
    }

    (obs, reward, terminated, truncated, info) = env.step(actions[action])
    return step_cost(action), terminated


def generate_random_env(seed, task):
    """
    Generate a random environment for testing
    -----------------------------------------
    seed:
        A Positive Integer,
        the same seed always produces the same environment
    task:
        'MiniGrid-DoorKey-5x5-v0'
        'MiniGrid-DoorKey-6x6-v0'
        'MiniGrid-DoorKey-8x8-v0'
    """
    if seed < 0:
        seed = np.random.randint(50)
    env = gym.make(task, render_mode="rgb_array")
    env.reset(seed=seed)
    return env


def load_env(path):
    """
    Load Environments
    ---------------------------------------------
    Returns:
        gym-environment, info
    """
    with open(path, "rb") as f:
        env = pickle.load(f)

    info = {
        "height": env.unwrapped.height, 
        "width": env.unwrapped.width, 
        "init_agent_pos": env.unwrapped.agent_pos, 
        "init_agent_dir": env.unwrapped.dir_vec,
    }

    for i in range(env.unwrapped.height):
        for j in range(env.unwrapped.width):
            if isinstance(env.unwrapped.grid.get(j, i), Key):
                info["key_pos"] = np.array([j, i])
            elif isinstance(env.unwrapped.grid.get(j, i), Door):
                info["door_pos"] = np.array([j, i])
            elif isinstance(env.unwrapped.grid.get(j, i), Goal):
                info["goal_pos"] = np.array([j, i])

    return env, info

def load_all_random_envs(env_folder):
    env_list = sorted([os.path.join(env_folder, env_file) for env_file in os.listdir(env_folder) if env_file.endswith(".env")])
    all_envs = []

    for env_path in env_list:
        with open(env_path, "rb") as f:
            env = pickle.load(f)

        info = {
            "height": env.unwrapped.height,
            "width": env.unwrapped.width,
            "init_agent_pos": env.unwrapped.agent_pos,
            "init_agent_dir": env.unwrapped.dir_vec,
        }

        for i in range(env.unwrapped.height):
            for j in range(env.unwrapped.width):
                tile = env.grid.get(j, i)
                if isinstance(tile, Key):
                    info["key_pos"] = np.array([j, i])
                elif isinstance(tile, Door):
                    if "door_pos" not in info:
                        info["door_pos"] = []
                        info["door_open"] = []
                    info["door_pos"].append(np.array([j, i]))
                    info["door_open"].append(tile.is_open)
                elif isinstance(tile, Goal):
                    info["goal_pos"] = np.array([j, i])

        all_envs.append((env, info, env_path))

    return all_envs

def load_random_env(env_folder):
    """
    Load a random DoorKey environment
    ---------------------------------------------
    Returns:
        gym-environment, info
    """
    env_list = [os.path.join(env_folder, env_file) for env_file in os.listdir(env_folder) if env_file.endswith(".env")]
    env_path = random.choice(env_list)
    with open(env_path, "rb") as f:
        env = pickle.load(f)

    info = {
        "height": env.unwrapped.height,
        "width": env.unwrapped.width,
        "init_agent_pos": env.unwrapped.agent_pos,
        "init_agent_dir": env.unwrapped.dir_vec,
        "door_pos": [],
        "door_open": [],
    }

    for i in range(env.unwrapped.height):
        for j in range(env.unwrapped.width):
            if isinstance(env.grid.get(j, i), Key):
                info["key_pos"] = np.array([j, i])
            elif isinstance(env.grid.get(j, i), Door):
                info["door_pos"].append(np.array([j, i]))
                if env.grid.get(j, i).is_open:
                    info["door_open"].append(True)
                else:
                    info["door_open"].append(False)
            elif isinstance(env.grid.get(j, i), Goal):
                info["goal_pos"] = np.array([j, i])

    return env, info, env_path


def save_env(env, path):
    with open(path, "wb") as f:
        pickle.dump(env, f)


def plot_env(env):
    """
    Plot current environment
    ----------------------------------
    """
    img = env.render()
    plt.figure()
    plt.imshow(img)
    plt.show()


def draw_gif_from_seq(seq, env, path="./gif/doorkey.gif"):
    """
    Save gif with a given action sequence
    ----------------------------------------
    seq:
        Action sequence, e.g [0,0,0,0] or [MF, MF, MF, MF]

    env:
        The doorkey environment
    """
    with imageio.get_writer(path, mode="I", duration=0.8) as writer:
        img = env.render()
        writer.append_data(img)
        for act in seq:
            step(env, act)
            img = env.render()
            writer.append_data(img)
    print(f"GIF is written to {path}")
    return
    
