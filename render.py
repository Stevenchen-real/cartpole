import gymnasium as gym
import torch
import imageio
from gymnasium.vector import AsyncVectorEnv
from cartpole.model.qmodel import QiT
from cartpole.env.agent import QAgent

env = AsyncVectorEnv([lambda : gym.make('CartPole-v1', render_mode='rgb_array_list') for _ in range(1)])

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

model = QiT(max_len=500)
model.load_state_dict(torch.load('./test/checkpoints/checkpoint_1000.pt', weights_only=True))
model.to(device)

agent = QAgent(model, env, device)

frames = []
for epochs in range(2) :
    obs, info = env.reset()
    emb_seq = torch.zeros((1, 500, 5), device=device)
    emb_seq[:, 0, :4] = torch.tensor(obs, device=device)

    for _ in range(1, 500) :
        frames.extend(env.render()[0])
        action = agent.act(emb_seq[:, :_])
        obs, reward, terminated, truncated, info = env.step(action.long().cpu().numpy())
        emb_seq[:, _, :4] = torch.tensor(obs, device=device)
        emb_seq[:, _, 4] = action
        if terminated[0] : break

imageio.mimsave('render.mp4', frames, fps=30)
env.close()