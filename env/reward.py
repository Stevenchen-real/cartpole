import torch

def default_rwd_func(rwd, obs, mask, accu_rwd) :
    return accu_rwd + torch.from_numpy(mask * rwd).to(accu_rwd.device)

def car_rwd_func(rwd, obs, mask, accu_rwd) :
    return torch.max(accu_rwd, 1.2 + torch.from_numpy(mask * obs[:, 0]).to(accu_rwd.device))