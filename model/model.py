from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from core.config import ModelConfig
from model.layers import DiTBlock, RMSNorm, RotaryEmbedding, TimestepEmbedder, modulate


class DiffusionTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab_size: int, max_len: int, embed_dim: int | None = None):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.embed_dim = embed_dim

        if embed_dim is None:
            self.tok_emb = nn.Embedding(vocab_size, d)
        else:
            self.diff_emb = nn.Embedding(vocab_size, embed_dim)
            self.input_proj = nn.Linear(2 * embed_dim, d)

        self.pos_emb = nn.Embedding(max_len, d)
        self.t_emb = TimestepEmbedder(d)
        self.rope = RotaryEmbedding(d // cfg.n_heads, max_len)
        self.blocks = nn.ModuleList(DiTBlock(d, cfg.n_heads, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.n_layers))
        self.final_norm = RMSNorm(d, affine=False)
        self.final_ada = nn.Linear(d, 2 * d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        if cfg.tie_embeddings and embed_dim is None:
            self.head.weight = self.tok_emb.weight

        self._init_weights()

    @property
    def is_flow(self) -> bool:
        return self.embed_dim is not None

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
        out_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, std=out_std)
            nn.init.normal_(block.mlp.w3.weight, std=out_std)
            nn.init.zeros_(block.ada.weight)
            nn.init.zeros_(block.ada.bias)
        nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)
        if self.is_flow:
            nn.init.normal_(self.diff_emb.weight, std=1.0)

    def diffusion_embeddings(self) -> torch.Tensor:
        if not self.is_flow:
            raise RuntimeError("Model was built without a continuous embedding space")
        return F.normalize(self.diff_emb.weight.float(), dim=-1) * math.sqrt(self.embed_dim)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.head(hidden)

    def forward(self, t: torch.Tensor, tokens: torch.Tensor | None = None, inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        if (tokens is None) == (inputs_embeds is None):
            raise ValueError("Pass exactly one of tokens / inputs_embeds")
        if tokens is not None:
            if self.is_flow:
                raise ValueError("Flow model expects inputs_embeds")
            x = self.tok_emb(tokens)
        else:
            if not self.is_flow:
                raise ValueError("Masked model expects tokens")
            x = self.input_proj(inputs_embeds)
        x = x + self.pos_emb(torch.arange(x.shape[1], device=x.device))

        c = F.silu(self.t_emb(t))
        use_ckpt = self.cfg.gradient_checkpointing and self.training
        for block in self.blocks:
            x = checkpoint(block, x, c, self.rope, use_reentrant=False) if use_ckpt else block(x, c, self.rope)

        shift, scale = self.final_ada(c).chunk(2, dim=-1)
        return modulate(self.final_norm(x), shift, scale)
