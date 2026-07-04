import gymnasium as gym
import torch
import torch.nn.functional as F
import numpy as np
from gymnasium.vector import AsyncVectorEnv
from cartpole.model.qmodel import QiT
from time import time

class QAgent :
    def __init__(self, 
        model : QiT, 
        envs : AsyncVectorEnv, 
        device = 'cpu'
    ) :
        self.model = model
        self.envs = envs
        self.device = device
        self.num = envs.num_envs
    
    def act(self, emb_seq) :
        logits = self.model.generate(emb_seq)[:, 4]
        action = torch.bernoulli(F.sigmoid(logits))
        return action
    
    def rollout(self, max_len : int = 200) :
        seed = np.random.randint(0, 2**31 - 1)
        obs, info = self.envs.reset(seed=[seed]*self.num)
        
        emb_seq = torch.zeros((self.num, max_len, 5), device=self.device)
        emb_seq[:, 0, :4] = torch.from_numpy(obs).to(self.device)
        total_reward = torch.zeros((self.num, ), device=self.device)
        mask = [True] * self.num
        mask_mat = []

        for _ in range(1, max_len) : 

            mask_mat.append([bool(x) for x in mask])
            action = self.act(emb_seq[:, :_])
            obs, reward, terminated, truncated, info = self.envs.step(action.long().cpu().numpy())

            mask &= (terminated == False)
            total_reward += torch.from_numpy(mask * reward).to(self.device)
            emb_seq[:, _] = torch.cat([torch.from_numpy(obs).to(self.device), action.unsqueeze(1)], dim=1)

            if mask.sum() == 0 : 
                emb_seq = emb_seq[:, :_+1]
                break
        
        return emb_seq, total_reward, torch.tensor(mask_mat, dtype=torch.bool, device=self.device).transpose(0, 1)

    def estimate(self, emb_seq) :
        """
        input : (B, N, 5)
        output : (B, N - 1, 4), (B, N - 1)
        """
        hidden = self.model(emb_seq)
        logit = hidden[:, :-1, 4] * (2 * emb_seq[:, 1:, 4] - 1)
        log_prob = logit - F.softplus(logit)
        return hidden[:, :-1, :4], log_prob


if __name__ == '__main__' :

    envs = AsyncVectorEnv([lambda : gym.make('CartPole-v1') for _ in range(256)])
    model = QiT(max_len=500).to('cuda:0')
    model.load_state_dict(torch.load('./test/checkpoints/checkpoint_1000.pt', weights_only=True))
    agent = QAgent(model, envs, device='cuda:0')

    t1 = time()
    r_seq, reward, mask = agent.rollout(500)
    t2 = time()

    print(r_seq.shape, reward.shape, mask.shape)
    print(reward)
    print(t2 - t1)
    #pred, logprob = agent.estimate(r_seq)
    #print(pred.shape)
    #print(logprob.shape, logprob.min(), logprob.max())