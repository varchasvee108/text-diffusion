from __future__ import annotations

import torch
import torch.nn.functional as F

from diffusion.base import DiffusionProcess, SampleOutput, broadcast_prefix, sample_categorical


class MaskedDiffusion(DiffusionProcess):
    def sample_t(self, batch_size: int, device: torch.device, generator=None) -> torch.Tensor:
        return self.t_eps + (1.0 - self.t_eps) * self.stratified_uniform(batch_size, device, generator)

    def loss(self, model, x: torch.Tensor, generator=None):
        B, L = x.shape
        device = x.device
        t = self.sample_t(B, device, generator)
        mask = torch.rand(B, L, device=device, generator=generator) < t[:, None]
        xt = torch.where(mask, torch.full_like(x, self.vocab.mask_id), x)

        hidden = model(t=t, tokens=xt)
        logits = model.logits(hidden[mask]).float() + self.logit_bias(device)
        targets = x[mask]
        nll = F.cross_entropy(logits, targets, reduction="none")
        weights = (1.0 / t)[:, None].expand(B, L)[mask]
        loss = (nll * weights).sum() / (B * L)

        with torch.no_grad():
            n = max(int(targets.numel()), 1)
            metrics = {
                "elbo": loss.detach(),
                "masked_ce": nll.sum().detach() / n,
                "masked_acc": (logits.argmax(-1) == targets).float().sum() / n,
            }
        return loss, metrics

    def _predict(self, model, x: torch.Tensor, t: torch.Tensor, positions) -> torch.Tensor:
        hidden = model(t=t, tokens=x)
        return model.logits(hidden[positions]).float() + self.logit_bias(x.device)

    def _fill_after_eos(self, x: torch.Tensor, start: int) -> torch.Tensor:
        L = x.shape[1]
        pos = torch.arange(L, device=x.device)
        is_eos = (x == self.vocab.eos_id) & (pos >= start)
        first = torch.where(is_eos.any(-1), is_eos.float().argmax(-1).long(), torch.full_like(x[:, 0], L))
        return torch.where(pos[None] > first[:, None], torch.full_like(x, self.vocab.eos_id), x)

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
        sampler: str | None = "confidence",
        record: bool = False,
        generator=None,
        block_length: int | None = 32,
        fill_after_eos: bool = True,
        **_: object,
    ) -> SampleOutput:
        device = next(model.parameters()).device
        x = torch.full((batch_size, length), self.vocab.mask_id, dtype=torch.long, device=device)
        prefix = broadcast_prefix(prefix, batch_size, device)
        start = 0 if prefix is None else prefix.shape[1]
        if start:
            x[:, :start] = prefix

        def post(z: torch.Tensor) -> torch.Tensor:
            return self._fill_after_eos(z, start) if fill_after_eos else z

        sampler = sampler or "confidence"
        if sampler == "confidence":
            steps_iter = self._confidence_steps(model, x, steps, temperature, top_p, generator, start, block_length or length, post)
        elif sampler == "ancestral":
            steps_iter = self._ancestral_steps(model, x, steps, temperature, top_p, generator, post)
        else:
            raise ValueError(f"Unknown masked sampler {sampler!r}")

        trajectory = [x.cpu()] if record else []
        for x in steps_iter:
            if record:
                trajectory.append(x.cpu())
        return SampleOutput(tokens=x.cpu(), trajectory=trajectory)

    def _confidence_steps(self, model, x, steps, temperature, top_p, generator, start, block_length, post):
        B, L = x.shape
        mask_id = self.vocab.mask_id
        pos = torch.arange(L, device=x.device)
        ranks_base = pos.expand(B, L)
        blocks = list(range(start, L, block_length))
        steps_per_block = max(1, steps // max(1, len(blocks)))
        for b0 in blocks:
            in_block = (pos >= b0) & (pos < b0 + block_length)
            n_start = ((x == mask_id) & in_block).sum(-1)
            for i in range(steps_per_block):
                masked = x == mask_id
                active = masked & in_block
                n_active = active.sum(-1)
                if not n_active.any():
                    break
                t = (masked.sum(-1).float() / L).clamp_min(self.t_eps)
                ids, probs = sample_categorical(self._predict(model, x, t, active), temperature, top_p, generator)

                cand = x.clone()
                cand[active] = ids
                confidence = torch.full((B, L), float("-inf"), device=x.device)
                confidence[active] = probs.gather(-1, ids[:, None]).squeeze(-1)

                keep = torch.floor(n_start.float() * (1.0 - (i + 1) / steps_per_block)).long()
                n_reveal = (n_active - keep).clamp_min(1)
                order = confidence.argsort(dim=-1, descending=True)
                ranks = torch.empty_like(order).scatter_(-1, order, ranks_base)
                x = post(torch.where((ranks < n_reveal[:, None]) & active, cand, x))
                yield x

    def _ancestral_steps(self, model, x, steps, temperature, top_p, generator, post):
        B, L = x.shape
        ts = torch.linspace(1.0, 0.0, steps + 1, device=x.device)
        for i in range(steps):
            t, s = ts[i].item(), ts[i + 1].item()
            masked = x == self.vocab.mask_id
            if not masked.any():
                break
            p_reveal = 1.0 if i == steps - 1 else (t - s) / t
            u = torch.rand(B, L, device=x.device, generator=generator)
            reveal = masked & (u < p_reveal)
            if reveal.any():
                t_vec = torch.full((B,), max(t, self.t_eps), device=x.device)
                ids, _ = sample_categorical(self._predict(model, x, t_vec, reveal), temperature, top_p, generator)
                x = x.clone()
                x[reveal] = ids
                x = post(x)
            yield x
