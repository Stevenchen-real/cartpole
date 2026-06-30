import gymnasium as gym
import torch
from gymnasium.vector import AsyncVectorEnv
from cartpole.model.qmodel import QiT
from cartpole.env.agent import QAgent

env = AsyncVectorEnv([lambda : gym.make('CartPole-v1', render_mode='human', max_episode_steps=1000) for _ in range(1)])

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

model = QiT(max_len=1000)
model.load_state_dict(torch.load('./test/checkpoints/checkpoint_1000.pt', weights_only=True))
model.to(device)

agent = QAgent(model, env, device)
while True :
    emb_seq, _, _ = agent.rollout(1000)
    print(emb_seq.shape[1])