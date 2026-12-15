from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Vocab:
    size: int
    mask_id: int
    eos_id: int
    padded_size: int

    @classmethod
    def from_tokenizer(cls, tokenizer, multiple: int = 64) -> "Vocab":
        size = len(tokenizer)
        eos = tokenizer.eos_token_id
        if eos is None:
            raise ValueError("Tokenizer must define an EOS token")
        padded = ((size + 1 + multiple - 1) // multiple) * multiple
        return cls(size=size, mask_id=size, eos_id=eos, padded_size=padded)

    def logit_bias(self, device: torch.device | str = "cpu") -> torch.Tensor:
        bias = torch.zeros(self.padded_size, device=device)
        bias[self.size :] = float("-inf")
        return bias

    def to_dict(self) -> dict:
        return dict(size=self.size, mask_id=self.mask_id, eos_id=self.eos_id, padded_size=self.padded_size)
