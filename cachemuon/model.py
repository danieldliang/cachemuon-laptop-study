import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

@dataclass # copy gpt-2 small parameters
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True   # for linear layers and LayerNorms

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        n = config.n_embd

        n = config.n_embd

        # token and position embeddings
        wte = nn.Embedding(config.vocab_size, n)
        wpe = nn.Embedding(config.block_size, n)
        drop = nn.Dropout(config.dropout)

        # stack of transformer blocks
        blocks = []
        for _ in range(config.n_layer):
            block = nn.TransformerEncoderLayer(
                d_model=n,
                nhead=config.n_head,
                dim_feedforward=4 * n,
                dropout=config.dropout,
                activation='gelu',
                batch_first=True,   # inputs are (batch, seq, n)
                norm_first=True,    # pre-LayerNorm, gpt-2
                bias=config.bias,
            )
            blocks.append(block)
        h = nn.ModuleList(blocks)

        # final layer norm
        ln_f = nn.LayerNorm(n, bias=config.bias)

        # group everything under self.transformer
        self.transformer = nn.ModuleDict({
            'wte': wte,
            'wpe': wpe,
            'drop': drop,
            'h': h,
            'ln_f': ln_f,
        })
        self.lm_head = nn.Linear(n, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight   # tied weights
        mask = torch.ones(config.block_size, config.block_size, dtype=torch.bool).triu(1)
        self.register_buffer('causal_mask', mask, persistent=False)
        self._init_weights(config.n_layer)

    @torch.no_grad()
    def _init_weights(self, n_layer):
        """GPT-2 initialization, with smaller weights for the residual outputs."""
        for name, p in self.named_parameters():
            if name.endswith('bias'):
                nn.init.zeros_(p)
            elif p.ndim == 2:
                residual = name.endswith(('self_attn.out_proj.weight', 'linear2.weight'))
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer) if residual else 0.02)

    def forward(self, idx, targets):
        t = idx.shape[1]
        pos = torch.arange(t, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        mask = self.causal_mask[:t, :t]
        for block in self.transformer.h:
            x = block(x, src_mask=mask, is_causal=True)

        logits = self.lm_head(self.transformer.ln_f(x))
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss
