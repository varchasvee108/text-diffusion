from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn


class EMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.num_updates = 0
        self.names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.shadow = [p.detach().clone().float() for _, p in self._params(model)]

    def _params(self, model: nn.Module):
        params = dict(model.named_parameters())
        return [(n, params[n]) for n in self.names]

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        current = [p.detach().float() for _, p in self._params(model)]
        torch._foreach_lerp_(self.shadow, current, 1.0 - decay)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for (_, p), s in zip(self._params(model), self.shadow):
            p.copy_(s.to(p.dtype))

    @contextmanager
    def swapped_in(self, model: nn.Module):
        backup = [p.detach().clone() for _, p in self._params(model)]
        self.copy_to(model)
        try:
            yield model
        finally:
            with torch.no_grad():
                for (_, p), b in zip(self._params(model), backup):
                    p.copy_(b)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": dict(zip(self.names, self.shadow))}

    def load_state_dict(self, state: dict) -> None:
        self.num_updates = state["num_updates"]
        for i, name in enumerate(self.names):
            self.shadow[i].copy_(state["shadow"][name])
