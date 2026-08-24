import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from .rope import RoPE
from .attention import AttentionLayer

class QiT(nn.Module) :
    def __init__(self,
        embed_dim : int = 16,
        depth : int = 4,
        num_heads : int = 4,
        max_len : int = 200,
        theta : float = 10000.0,
        in_features : int = 5,
        out_features : int = 5,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_features, embed_dim)
        self.out_proj = nn.Linear(embed_dim, out_features)

        self.head_dim = embed_dim // num_heads
        self.pos_embd = RoPE(self.head_dim, max_len, theta)

        self.Layer = nn.ModuleList([
            AttentionLayer(embed_dim, num_heads, self.pos_embd)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x) :
        x = self.in_proj(x)

        B, N, D = x.shape
        for layer in self.Layer :
            x = layer(x)
        
        x = self.norm(x)
        x = self.out_proj(x)

        return x

    @torch.no_grad()
    def generate(self, emb_seq) :
        return self.forward(emb_seq)[:, -1]

class QMLP(nn.Module) :
    def __init__(self, env_feat, act_feat) :
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(env_feat + 1, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, act_feat)
        )
    def forward(self, x):
        return self.mlp(x)
    
    @torch.no_grad()
    def generate(self, emb_seq) :
        return self.forward(emb_seq[:, -1])

class ResBlock(nn.Module) :
    def __init__(self, in_feat, out_feat) :
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_feat, 4 * in_feat),
            nn.ReLU(),
            nn.Linear(4 * in_feat, out_feat)
        )
    def forward(self, x):
        return x + self.mlp(x)

class QVAE(nn.Module) :
    def __init__(self, env_feat, act_dim) :
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(env_feat, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2 * act_dim)
        )
    
    def forward(self, x) :
        x = self.mlp(x)
        mu, sigma = x.chunk(2, dim=-1)
        sigma = sigma.clamp(min=-2, max=2)
        noise = torch.randn_like(mu)
        return mu + torch.exp(sigma) * noise, mu, sigma
    
    @torch.no_grad()
    def generate(self, emb) :
        return self.forward(emb)

class QFlow(nn.Module) :
    def __init__(self, env_feat, act_feat) :
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(env_feat + act_feat + 1, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, act_feat)
        )
        self.act_feat = act_feat
    
    def forward(self, env, act, t) :
        return self.mlp(torch.cat([env, act, t], dim=-1))
    
    @torch.no_grad()
    def generate(self, emb, step=10) :
        act = torch.randn((emb.shape[0], self.act_feat), device=emb.device)
        t = torch.ones((emb.shape[0], 1), device=emb.device)
        for i in range(step) :
            act += self.forward(emb, act, t * i / step) / step
        return act


if __name__ == '__main__' :
    device = 'cuda:0'
    net = QiT().to(device)
    L2 = nn.MSELoss()
    optimizer = optim.AdamW(net.parameters(), lr = 0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = 20)
    for epoch in range(20):
        sum_loss = 0
        for step in range(100):
            data = torch.randn((16, 8, 5), device=device)
            inputs = torch.cat([data, data], dim=1)
            output = net(inputs)
            loss = L2(data, output[:, 7:15])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sum_loss += loss.item()
        scheduler.step()
        print(sum_loss / 100)



