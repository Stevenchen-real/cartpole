import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv
from cartpole.env.agent import QAgent
from cartpole.model.qmodel import QiT, QMLP
from cartpole.trainer.grpo import GRPOTrainer

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

model = QMLP() #QiT(max_len=500)
#model.load_state_dict(torch.load('./checkpoints/checkpoint_1000.pt', weights_only=True))
model.to(device)

envs = AsyncVectorEnv([lambda : gym.make('CartPole-v1', max_episode_steps=1000) for _ in range(16)])
agent = QAgent(model, envs, device)

trainer = GRPOTrainer(
    agent=agent, 
    learning_rate=1e-3, 
    batch_size = 4,
    steps=500,
    save_steps=250,
    save_path='./checkpoints-mlp/',
    max_len=1000,
)

trainer.train()