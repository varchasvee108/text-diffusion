from __future__ import annotations

import torch
import torch.nn.functional as F

from core.vocab import Vocab
from diffusion.base import DiffusionProcess, SampleOutput, broadcast_prefix, top_p_filter


class FlowMatching(DiffusionProcess):
    def __init__(self, vocab: Vocab, t_eps: float, time_shift: float = 3.0, self_condition: bool = True):
        super().__init__(vocab, t_eps)
        self.time_shift = time_shift
        self.self_condition = self_condition

    def shift(self, u: torch.Tensor) -> torch.Tensor:
        return u / (u + self.time_shift * (1.0 - u))

    def sample_t(self, batch_size: int, device: torch.device, generator=None) -> torch.Tensor:
        u = self.stratified_uniform(batch_size, device, generator)
        return self.shift(u).clamp(0.0, 1.0 - self.t_eps)

    def interpolate(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t = t.view(-1, *([1] * (x1.ndim - 1)))
        return t * x1 + (1.0 - t) * x0

    def _logits(self, model, xt: torch.Tensor, x1_sc: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        hidden = model(t=t, inputs_embeds=torch.cat((xt, x1_sc), dim=-1))
        return model.logits(hidden).float() + self.logit_bias(xt.device)

    @staticmethod
    def _expected_embedding(logits: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        return torch.softmax(logits, dim=-1) @ emb

    def loss(self, model, x: torch.Tensor, generator=None):
        B, _ = x.shape
        device = x.device
        emb = model.diffusion_embeddings()
        x1 = emb[x]
        x0 = torch.randn(x1.shape, device=device, generator=generator)
        t = self.sample_t(B, device, generator)
        xt = self.interpolate(x0, x1, t)

        x1_sc = torch.zeros_like(xt)
        if self.self_condition and torch.rand((), device=device, generator=generator) < 0.5:
            with torch.no_grad():
                x1_sc = self._expected_embedding(self._logits(model, xt, x1_sc, t), emb.detach()).float()

        logits = self._logits(model, xt, x1_sc, t)
        loss = F.cross_entropy(logits.flatten(0, 1), x.flatten())
        with torch.no_grad():
            metrics = {"ce": loss.detach(), "acc": (logits.argmax(-1) == x).float().mean()}
        return loss, metrics

    @torch.no_grad()
    def sample(
        self,
        model,
        batch_size: int,
        length: int,
        steps: int,
        prefix: torch.Tensor | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        sampler: str | None = "euler",
        record: bool = False,
        generator=None,
        **_: object,
    ) -> SampleOutput:
        if sampler not in (None, "euler"):
            raise ValueError(f"Unknown flow sampler {sampler!r}")
        device = next(model.parameters()).device
        emb = model.diffusion_embeddings()
        x0 = torch.randn(batch_size, length, emb.shape[-1], device=device, generator=generator)
        xt = x0.clone()
        x1_sc = torch.zeros_like(xt)
        prefix = broadcast_prefix(prefix, batch_size, device)
        P = 0 if prefix is None else prefix.shape[1]
        x1_prefix = emb[prefix] if P else None
        ts = self.shift(torch.linspace(0.0, 1.0, steps + 1, device=device))

        trajectory: list[torch.Tensor] = []
        tokens = torch.zeros(batch_size, length, dtype=torch.long, device=device)
        for i in range(steps):
            t, s = ts[i], ts[i + 1]
            if P:
                xt[:, :P] = t * x1_prefix + (1.0 - t) * x0[:, :P]
            logits = top_p_filter(self._logits(model, xt, x1_sc, t.expand(batch_size)) / temperature, top_p)
            x1_hat = self._expected_embedding(logits, emb).float()
            if self.self_condition:
                x1_sc = x1_hat
            xt = xt + (s - t) / (1.0 - t) * (x1_hat - xt)
            tokens = logits.argmax(-1)
            if P:
                tokens[:, :P] = prefix
            if record:
                trajectory.append(tokens.cpu())
        return SampleOutput(tokens=tokens.cpu(), trajectory=trajectory)
