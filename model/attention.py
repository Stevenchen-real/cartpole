import torch
import torch.nn as nn
import torch.nn.functional as F
from cartpole.model.rope import RoPE

class MultiHeadAttentionROPE(nn.Module):
    def __init__(self,
        embed_dim : int = 16,
        num_heads : int = 4,
        pos_embd = None,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim mismatch num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.pos_embd = pos_embd
        self.scale = self.head_dim ** -0.5
    
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.o_proj = nn.Linear(embed_dim, embed_dim)
    
    def forward(self, x_q, x_k, x_v, attn_mask = None):
        B, N, D = x_q.shape

        q = self.q_proj(x_q).view(B, N, self.num_heads, self.head_dim)
        k = self.k_proj(x_k).view(B, N, self.num_heads, self.head_dim)
        v = self.v_proj(x_v).view(B, N, self.num_heads, self.head_dim)

        q = self.pos_embd(q).transpose(1, 2)
        k = self.pos_embd(k).transpose(1, 2)
        v = v.transpose(1, 2)

        attn_matrix = (q @ k.transpose(-2, -1)) * self.scale
        if attn_mask is not None :
            attn_matrix = attn_matrix + attn_mask        

        attn_weights = F.softmax(attn_matrix, dim=-1)
        out_v = attn_weights @ v

        out_v = out_v.transpose(1, 2).contiguous().view(B, N, D)
        return self.o_proj(out_v)

class AttentionLayer(nn.Module):
    def __init__(self, 
        embed_dim : int = 16,
        num_heads : int = 4,
        pos_embd = None,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttentionROPE(embed_dim, num_heads, pos_embd)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )
    
    def forward(self, x, attn_mask = None) :
        shortcut = x
        x = self.norm1(x)
        x = self.attn(x, x, x, attn_mask)
        x = shortcut + x
        return x + self.mlp(self.norm2(x))
    
if __name__ == '__main__' :
    x = torch.randn((4, 4, 16))
    pos_embd = RoPE(4)
    layer = AttentionLayer(16, 4, pos_embd)
    x = layer(x)
    print(x.shape)