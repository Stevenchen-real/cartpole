import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv
from cartpole.env.agent import QAgent
from cartpole.model.qmodel import QiT
from cartpole.trainer.grpo import GRPOTrainer

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

model = QiT(max_len=500)
#model.load_state_dict(torch.load('./checkpoints/checkpoint_1000.pt', weights_only=True))
model.to(device)

envs = AsyncVectorEnv([lambda : gym.make('CartPole-v1') for _ in range(128)])
agent = QAgent(model, envs, device)

trainer = GRPOTrainer(
    agent=agent, 
    learning_rate=5e-6, 
    batch_size=8,
    steps=1000,
    save_steps=200,
    save_path='./checkpoints-random-500/',
    max_len=500,
)

trainer.train()