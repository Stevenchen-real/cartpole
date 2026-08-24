import gymnasium as gym
import torch
import torch.nn.functional as F
import numpy as np
import math
from gymnasium.vector import AsyncVectorEnv
from .reward import default_rwd_func
from time import time

class QAgent :
    def __init__(self, 
        model, 
        envs : AsyncVectorEnv, 
        act_func = lambda x : x,
        rwd_func = default_rwd_func,
        env_feat = 4,
        act_feat = 2,
        device = 'cpu',
    ) :
        self.model = model
        self.envs = envs
        self.device = device
        self.num = envs.num_envs
        self.env_feat = env_feat
        self.act_feat = act_feat
        self.act_func = act_func
        self.rwd_func = rwd_func
    
    def act(self, emb_seq) :
        logits = self.model.generate(emb_seq)
        action = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1).flatten()
        return self.act_func(action), action
    
    def rollout(self, max_len : int = 200) :
        seed = np.random.randint(0, 2**31 - 1)
        obs, info = self.envs.reset(seed=[seed]*self.num)
        
        emb_seq = torch.zeros((self.num, max_len, self.env_feat + 1), device=self.device)
        emb_seq[:, 0, :self.env_feat] = torch.from_numpy(obs).to(self.device)
        total_reward = torch.zeros((self.num, ), device=self.device)
        mask = [True] * self.num
        mask_mat = []

        for _ in range(1, max_len) : 

            mask_mat.append([bool(x) for x in mask])
            action, action_emb = self.act(emb_seq[:, :_])

            obs, reward, terminated, truncated, info = self.envs.step(action)
            
            mask &= (terminated == False)
            total_reward = self.rwd_func(reward, obs, mask, total_reward)
            emb_seq[:, _] = torch.cat([torch.from_numpy(obs).to(self.device), action_emb.unsqueeze(1)], dim=1)

            if mask.sum() == 0 : 
                emb_seq = emb_seq[:, :_+1]
                break
        
        return emb_seq, total_reward, torch.tensor(mask_mat, dtype=torch.bool, device=self.device).transpose(0, 1)

    def estimate(self, emb_seq) :
        """
        input : (B, N, 5)
        output : (B, N - 1, 4), (B, N - 1)
        """
        logit = self.model(emb_seq)
        weight = F.softmax(logit, dim=-1)
        index = emb_seq[:, 1:, -1].long().unsqueeze(2)
        log_prob = torch.gather(input=torch.log(weight[:, :-1]), dim=-1, index=index)[..., -1]
        return log_prob

class VAgent(QAgent):
    def __init__(self, *args, **kwargs) :
        super().__init__(*args, **kwargs)
    
    def act(self, emb_seq) :
        output, _, __ = self.model.generate(emb_seq[:, -1, :self.env_feat])
        return self.act_func(output.flatten()), output.flatten()
    
    def estimate(self, emb_seq):
        """
        input : (B, N, 5)
        output : (B, N, 1), (B, N - 1)
        """
        _, mu, sigma = self.model(emb_seq[:, :, :self.env_feat])
        log_prob = -0.5 * (mu[:, :-1, 0] - emb_seq[:, 1:, -1]) ** 2 * torch.exp(-2 * sigma[:, :-1, 0]) - sigma[:, :-1, 0]
        return log_prob

class FAgent(VAgent):
    def __init__(self, *args, **kwargs) :
        super().__init__(*args, **kwargs)

    def act(self, emb_seq) :
        output = self.model.generate(emb_seq[:, -1, :self.env_feat])
        return self.act_func(output.flatten()), output.flatten()
    
    def estimate(self, emb_seq):
        """
        input : (B, N, 5)
        output : (B, N, 1), (B, N - 1)
        """
        t = torch.rand((emb_seq.shape[0], emb_seq.shape[1]-1, 1), device=emb_seq.device)
        target = emb_seq[:, 1:, self.env_feat:]
        noise = torch.randn_like(target)
        inputs = target * t + noise * (1 - t)
        x_pred = self.model(emb_seq[:, :-1, :self.env_feat], inputs, t)
        return (x_pred - target + noise) ** 2
'''
if __name__ == '__main__' :

    envs = AsyncVectorEnv([lambda : gym.make('MountainCar-v0', max_episode_steps=500) for _ in range(256)])
    model = QMLP(2, 3).to('cuda:0')
    model.load_state_dict(torch.load('./checkpoints-qvae/checkpoint_100.pt', weights_only=True))
    agent = QAgent(model, envs, 2, 3, device='cuda:0')

    t1 = time()
    r_seq, reward, mask = agent.rollout(500)
    t2 = time()

    log_prob = agent.estimate(r_seq)
    print(log_prob.shape, log_prob.min(), log_prob.max())

    print(r_seq.shape, reward.shape, mask.shape)
    print(reward.max())
    print(t2 - t1)
    #pred, logprob = agent.estimate(r_seq)
    #print(pred.shape)
    #print(logprob.shape, logprob.min(), logprob.max())
'''
