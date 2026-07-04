import torch
import torch.nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from cartpole.env.agent import QAgent
from cartpole.model.qmodel import QiT

def warm_cosine_scheduler(optimizer, steps, warm_ratio) :
    warmup_steps = int(steps * warm_ratio)
    warmup = LinearLR(
        optimizer,
        start_factor=1e-3,
        end_factor=1,
        total_iters=warmup_steps,
    )
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=steps - warmup_steps,
        eta_min=5e-7,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_steps],
    )
    return scheduler

class GRPOTrainer :
    def __init__(self, 
        agent : QAgent, 
        learning_rate : float = 5e-6,
        batch_size : int = 4,
        steps : int = 300,
        warm_ratio : float = 0.1,
        save_steps : int = 50,
        save_path : str = './',
        max_len : int = 200,
    ):
        self.agent = agent
        self.optimizer = optim.AdamW(self.agent.model.parameters(), lr=learning_rate)
        self.scheduler = warm_cosine_scheduler(self.optimizer, steps, warm_ratio)
        self.batch_size = batch_size
        self.steps = steps
        self.save_steps = save_steps
        self.save_path = save_path
        self.max_len = max_len
    
    def step(self) :
        
        #rollout
        emb_seq, reward, mask = self.agent.rollout(self.max_len)
        with torch.no_grad() :
            _, old_logprob = self.agent.estimate(emb_seq)

        #advantage
        advantage = (reward - reward.mean(dim=-1, keepdim=True)) / (reward.std(dim=-1, keepdim=True) + 1e-8)

        #policy update
        N = emb_seq.shape[0]
        B = self.batch_size
        sum_loss = 0
        for i in range(0, N, self.batch_size) :
            pred, logprob = self.agent.estimate(emb_seq[i:i+B])
            ratio = torch.exp(logprob - old_logprob[i:i+B])

            policy_loss = -torch.min(ratio * advantage[i:i+B, None], 
                                     ratio.clamp(1 - 0.2, 1 + 0.2) * advantage[i:i+B, None])
            pred_loss = ((pred - emb_seq[i:i+B, 1:, :4]) * (pred - emb_seq[i:i+B, 1:, :4])).mean(dim=-1)

            loss = policy_loss #+ pred_loss
            #print(policy_loss.min(), policy_loss.max())
            loss = (loss * mask[i:i+B]).sum(dim=-1) / mask[i:i+B].sum(dim=-1)
            sum_loss += loss.sum().item()
            loss = loss.mean()
            self.optimizer.zero_grad()
            loss.backward()
            total_norm = torch.nn.utils.clip_grad_norm_(self.agent.model.parameters(), max_norm=1.0)
            self.optimizer.step()
        #print(sum_loss)
        self.scheduler.step()
        return sum_loss / N, reward.sum().item() / N
    
    def train(self) :
        pbar = tqdm(range(self.steps))
        reward_list = []
        for step in pbar:
            loss, reward = self.step()
            pbar.set_postfix(loss=f'{loss:.4f}', reward=f'{reward:.4f}')
            reward_list.append(reward)
            if (step + 1) % self.save_steps == 0 :
                torch.save(self.agent.model.state_dict(), self.save_path+f'checkpoint_{step+1}.pt')
                plt.plot(reward_list)
                plt.savefig(self.save_path+'metrics.jpg', dpi=300, bbox_inches='tight')
                plt.close()