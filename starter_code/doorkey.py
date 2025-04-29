from utils import *
from example import example_use_of_gym_env
from gymnasium.envs.registration import register
from minigrid.envs.doorkey import DoorKeyEnv
from collections import defaultdict
import matplotlib.pyplot as plt
import os
import heapq

MF = 0  # Move Forward
TL = 1  # Turn Left
TR = 2  # Turn Right
PK = 3  # Pickup Key
UD = 4  # Unlock Door

env_list = [
    "doorkey-5x5-normal",
    "doorkey-6x6-normal",
    "doorkey-8x8-normal",
    "doorkey-6x6-direct",
    "doorkey-8x8-direct",
    "doorkey-6x6-shortcut",
    "doorkey-8x8-shortcut",
    "random_envs" 
]

class DoorKey10x10Env(DoorKeyEnv):
    def __init__(self, **kwargs):
        super().__init__(size=10, **kwargs)

register(
    id='MiniGrid-DoorKey-10x10-v0',
    entry_point='__main__:DoorKey10x10Env'
)

def doorkey_problem_a(env, info):
    MF, TL, TR, PK, UD = range(5)
    policy_table = {0: MF, 1: TL, 2: TR, 3: PK, 4: UD}

    h = info['height']
    x, y = info['init_agent_pos']
    dir_vec = tuple(info['init_agent_dir'])
    dir_map = {(-1, 0): 0, (0, -1): 1, (1, 0): 2, (0, 1): 3}
    direction = dir_map.get(dir_vec, 0)

    state = (x, y, direction, 0, 0)
    print('Initial State:', state)

    T = 100
    V = np.full((h, h, 4, 2, 2, T), np.inf)
    V[..., T-1] = terminal_cost(np.zeros((h, h, 4, 2, 2)), info['goal_pos'])

    U = {MF: 1, TL: 1, TR: 1, PK: 1, UD: 1}
    walls = get_walls(env)

    Q = np.zeros(5)

    for t in reversed(range(1, T)):
        for s in np.ndindex(h, h, 4, 2, 2):
            for u in range(5):
                next_state = motion_model_A(s, u, info, walls)
                Q[u] = stage_cost_A(s, u, info, U, walls) + V[next_state][t]
            V[s][t-1] = min(Q) if V[s][t] > min(Q) else V[s][t]

        if np.allclose(V[..., t-1], V[..., t]):
             break

    policy_seq = []
    value_seq = []
    cur_state = state

    # went from T to 1, now we're going 1 to T
    while V[cur_state][t-1] > 0:
        value_seq.append(V[cur_state][t-1])
        for u in range(5):
            next_state = motion_model_A(cur_state, u, info, walls)
            Q[u] = V[tuple(next_state)][t-1] 
        opt_u = np.argmin(Q)
        policy_seq.append(policy_table[opt_u])
        cur_state = motion_model_A(cur_state, opt_u, info, walls)

    value_seq.append(V[cur_state][t-1])
    return policy_seq, value_seq

def doorkey_problem_b(env, info):
    MF, TL, TR, PK, UD = range(5)
    policyTable = {0: MF, 1: TL, 2: TR, 3: PK, 4: UD}
    U = {MF: 1, TL: 1, TR: 1, PK: 1, UD: 1}
    h = info['height']
    x, y = [4, 8]
    dir_vec = 1
    T = 100

    dir_map = {(-1, 0): 0, (0, -1): 1, (1, 0): 2, (0, 1): 3}
    goals = {0: [6, 1], 1: [7, 3], 2: [6, 6]}
    keys = {0: [2, 2], 1: [2, 3], 2: [1, 6]}

    goal_key = next(k for k, v in goals.items() if np.array_equal(np.array(v), info['goal_pos']))
    key_key = next(k for k, v in keys.items() if np.array_equal(np.array(v), info['key_pos']))

    door1_state = int(env.grid.get(5, 3).is_open) if env.grid.get(5, 3) else 0
    door2_state = int(env.grid.get(5, 7).is_open) if env.grid.get(5, 7) else 0

    x0 = (x, y, dir_vec, door1_state, door2_state, goal_key, key_key, 0)
    print('Goal Location:', goals[goal_key])
    print('Key Location:', keys[key_key])
    print('Initial State:', x0)

    V = np.full((h,h,4,2,2,3,3,2,T), np.inf)
    V[..., T-1] = terminal_cost(np.zeros((h,h,4,2,2,3,3,2)), [goals[goal_key]])
    Q = np.zeros(5)
    walls = {(5, y) for y in range(h)} - {(5, 3), (5, 7)}

    for t in reversed(range(1, T)):
        for s in np.ndindex(h, h, 4, 2, 2, 3, 3, 2):
            for u in range(5):
                next_state = motion_model_B(s, u, info, walls, keys, goals)
                Q[u] = stage_cost_B(s, u, info, U, walls, keys, goals) + V[tuple(next_state)][t]
            V[s][t-1] = min(Q) if V[s][t] > min(Q) else V[s][t]
        if np.allclose(V[..., t-1], V[..., t]):
            break

    policy_seq = []
    value_seq = []
    cur_state = x0

    while V[tuple(cur_state)][t-1] > 0:
        value_seq.append(V[tuple(cur_state)][t-1])
        for u in range(5):
            next_state = motion_model_B(cur_state, u, info, walls, keys, goals)
            Q[u] = V[tuple(next_state)][t-1] 
        opt_u = np.argmin(Q)
        policy_seq.append(policyTable[opt_u])
        cur_state = motion_model_B(cur_state, opt_u, info, walls, keys, goals) 
    value_seq.append(V[cur_state][t-1])
    return policy_seq, value_seq

def doorkey_problem(env_name, env, env_info):
    """
    You are required to find the optimal path in
        doorkey-5x5-normal.env
        doorkey-6x6-normal.env
        doorkey-8x8-normal.env

        doorkey-6x6-direct.env
        doorkey-8x8-direct.env

        doorkey-6x6-shortcut.env
        doorkey-8x8-shortcut.env

    Feel Free to modify this fuction
    """
    strategies = {
        "doorkey-5x5-normal": doorkey_problem_a,
        "doorkey-6x6-normal": doorkey_problem_a,
        "doorkey-8x8-normal": doorkey_problem_a,
        "doorkey-6x6-direct": doorkey_problem_a,
        "doorkey-8x8-direct": doorkey_problem_a,
        "doorkey-6x6-shortcut": doorkey_problem_a,
        "doorkey-8x8-shortcut": doorkey_problem_a,
        "random_envs":   doorkey_problem_b,
    }
    return strategies[env_name](env, env_info)

def partA():
    base_env_path = "./envs/known_envs/"

    for env_name in env_list:
        if env_name == "random_envs":
            continue

        env_path = os.path.join(base_env_path, env_name + ".env")
        env, info = load_env(env_path)

        seq, values = doorkey_problem(env_name, env, info)
        seqStr = [toStr[action] for action in seq]

        gif_save_path = f"./gif/{env_name}.gif"
        draw_gif_from_seq(seq, env, gif_save_path)
        print(f"Finished {env_name}")

def partB():
    env_folder = "./envs/random_envs"
    all_envs = load_all_random_envs(env_folder)

    for env, info, env_path in all_envs:
        env_name = "random_envs"
        seq, values = doorkey_problem(env_name, env, info)
        seqStr = [toStr[action] for action in seq]

        gif_name = os.path.splitext(os.path.basename(env_path))[0]
        gif_save_path = f"./gif/{gif_name}.gif"
        draw_gif_from_seq(seq, env, gif_save_path)
        print(f"Finished {gif_name}")



if __name__ == "__main__":
    #example_use_of_gym_env()
    #partA()
    #partB()
