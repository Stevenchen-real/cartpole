import torch
import torch.nn as nn
import torch.nn.functional as F

class RoPE(nn.Module):
    def __init__(self, 
        dim: int = 16, 
        max_len: int = 256, 
        theta : float = 10000.0,
    ):
        super().__init__()

        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        index = torch.arange(0, max_len).float()
        freqs = torch.outer(index, freqs)
        self.register_buffer(
            'freqs_cis',
            torch.polar(torch.ones_like(freqs), freqs),
            persistent=False,
        )
        self.dim = dim

    def forward(self, x):
        B, N, H, D = x.shape
        assert D == self.dim, "dimension should match"

        x_ = x.float().reshape(B, N, H, D // 2, 2)
        x_complex = torch.view_as_complex(x_)

        freqs = self.freqs_cis[:N].unsqueeze(0).unsqueeze(2)
        x_rotated = x_complex * freqs
        x_out = torch.view_as_real(x_rotated).flatten(3)
        return x_out.type_as(x)

        
