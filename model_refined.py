"""Problem 3: independently selectable GPT architecture refinements."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model import (
    CausalSelfAttention as BaselineAttention, MLP as BaselineMLP,
    get_batch, causal_lm_loss, train_step, select_next_token, generate,
)
from model_refined_config import GPTConfig

class CausalSelfAttention(BaselineAttention):
    def __init__(self, config):
        super().__init__(config)
        self.use_rope = config.rope
        if self.use_rope:
            inv_freq = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
            angles = torch.outer(torch.arange(config.block_size, dtype=torch.float32), inv_freq)
            self.register_buffer("rope_cos", angles.cos(), persistent=False)
            self.register_buffer("rope_sin", angles.sin(), persistent=False)

    def rotate(self, x, length):
        cos = self.rope_cos[:length].to(dtype=x.dtype)[None, None, :, :]
        sin = self.rope_sin[:length].to(dtype=x.dtype)[None, None, :, :]
        first, second = x.chunk(2, dim=-1)
        return torch.cat((first*cos - second*sin, second*cos + first*sin), dim=-1)

    def forward(self, x):
        if not self.use_rope:
            return super().forward(x)
        b, t, d = x.shape
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        q, k, v = [a.reshape(b, t, self.n_head, self.head_dim).transpose(1, 2)
                   for a in (q, k, v)]
        q, k = self.rotate(q, t), self.rotate(k, t)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:, :, :t, :t], float("-inf"))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        out = (weights @ v).transpose(1, 2).reshape(b, t, d)
        return self.resid_dropout(self.c_proj(out))

class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 2*config.hidden_size)
        self.c_proj = nn.Linear(config.hidden_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        gate, value = self.c_fc(x).chunk(2, dim=-1)
        return self.dropout(self.c_proj(F.silu(gate) * value))

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pre_norm = config.pre_norm
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.mlp = SwiGLU(config) if config.swiglu else BaselineMLP(config)

    def forward(self, x):
        if self.pre_norm:
            x = x + self.attn(self.ln_1(x))
            return x + self.mlp(self.ln_2(x))
        x = self.ln_1(x + self.attn(x))
        return self.ln_2(x + self.mlp(x))

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = None if config.rope else nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, eps=1e-5) if config.pre_norm else nn.Identity()
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.wte.weight
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(parameter, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx):
        x = self.wte(idx)
        if self.wpe is not None:
            positions = torch.arange(idx.shape[1], device=idx.device)
            x = x + self.wpe(positions)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def generate(self, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
        return generate(self, idx, max_new_tokens, temperature, top_k, generator)
