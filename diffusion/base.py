from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch

from core.vocab import Vocab


@dataclass
class SampleOutput:
    tokens: torch.Tensor
    trajectory: list[torch.Tensor] = field(default_factory=list)


class DiffusionProcess(ABC):
    def __init__(self, vocab: Vocab, t_eps: float):
        self.vocab = vocab
        self.t_eps = t_eps
        self._bias: torch.Tensor | None = None

    def logit_bias(self, device: torch.device) -> torch.Tensor:
        if self._bias is None or self._bias.device != device:
            self._bias = self.vocab.logit_bias(device)
        return self._bias

    @staticmethod
    def stratified_uniform(batch_size: int, device: torch.device, generator=None) -> torch.Tensor:
        u0 = torch.rand(1, device=device, generator=generator)
        return (u0 + torch.arange(batch_size, device=device) / batch_size) % 1.0

    @abstractmethod
    def loss(self, model, x: torch.Tensor, generator=None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ...

    @abstractmethod
    def sample(
        self,
        model,
        batch_size: int,
        length: int,
        steps: int,
        prefix: torch.Tensor | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        sampler: str | None = None,
        record: bool = False,
        generator=None,
        **kwargs,
    ) -> SampleOutput:
        ...


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits, dim=-1)
    remove = probs.cumsum(dim=-1) - probs > top_p
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    return torch.empty_like(logits).scatter_(-1, sorted_idx, sorted_logits)


def sample_categorical(logits: torch.Tensor, temperature: float, top_p: float, generator=None):
    probs = torch.softmax(top_p_filter(logits / temperature, top_p), dim=-1)
    ids = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
    return ids, probs


def broadcast_prefix(prefix: torch.Tensor | None, batch_size: int, device) -> torch.Tensor | None:
    if prefix is None:
        return None
    prefix = prefix.to(device)
    if prefix.ndim == 1:
        prefix = prefix.unsqueeze(0).expand(batch_size, -1)
    return prefix
