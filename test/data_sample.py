import gymnasium as gym
import numpy as np
import torch
import pickle

env = gym.make('CartPole-v1')
env.reset()
data_list = []
for i in range(4000) :
    r_list = []
    env.reset()
    for _ in range(200) :
        action = env.action_space.sample()
        observation, reward, done, info, _ = env.step(action)
        r_list.append(np.append(observation, action))
    r_list = np.stack(r_list)
    r_list = torch.tensor(r_list)
    data_list.append(r_list)
data_list = torch.stack(data_list)
with open('data.pkl', 'wb') as f:
    pickle.dump(data_list, f)