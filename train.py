import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv
from env.agent import QAgent, VAgent, FAgent
from model.qmodel import QiT, QMLP, QVAE, QFlow
from trainer.grpo import GRPOTrainer, MiniGRPO
from env.act import car_act_func, cont_car_act_func, dis_car_act_func, pend_act_func
from env.reward import car_rwd_func, default_rwd_func

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

model = QVAE(3, 1)
#model.load_state_dict(torch.load('./test/checkpoints-test/checkpoint_500.pt', weights_only=True))
model.to(device)

envs = AsyncVectorEnv([lambda : gym.make('Pendulum-v1', max_episode_steps=500) for _ in range(16)])
agent = VAgent(model, envs, pend_act_func, default_rwd_func, 3, 1, device)

trainer = GRPOTrainer(
    agent=agent, 
    learning_rate=1e-3, 
    batch_size = 4,
    steps=1000,
    save_steps=250,
    save_path='./test/checkpoints-test/',
    max_len=200,
)

trainer.train()
