import gymnasium as gym
import torch
import imageio
from gymnasium.vector import AsyncVectorEnv
from model.qmodel import QiT, QVAE, QMLP, QFlow
from env.agent import QAgent, VAgent, FAgent
from env.act import car_act_func, cont_car_act_func, pend_act_func
from env.reward import car_rwd_func, default_rwd_func

env = AsyncVectorEnv([lambda : gym.make('Pendulum-v1', render_mode='rgb_array_list', max_episode_steps=1000) for _ in range(1)])

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

env_feat = 3
act_feat = 1
model = QVAE(env_feat, act_feat)
model.load_state_dict(torch.load('./test/checkpoints-test/checkpoint_1000.pt', weights_only=True))
model.to(device)

agent = VAgent(model, env, pend_act_func, default_rwd_func, env_feat, act_feat, device)

frames = []
for epochs in range(2) :
    obs, info = env.reset()
    emb_seq = torch.zeros((1, 1000, env_feat + 1), device=device)
    emb_seq[:, 0, :env_feat] = torch.tensor(obs, device=device)

    for _ in range(1, 1000) :
        frames.extend(env.render()[0])
        action, action_emb = agent.act(emb_seq[:, :_])
        obs, reward, terminated, truncated, info = env.step(action)
        emb_seq[:, _, :env_feat] = torch.tensor(obs, device=device)
        emb_seq[:, _, env_feat] = action_emb
        if terminated[0] : break

imageio.mimsave('render-video/render.mp4', frames, fps=30)
env.close()