from core.config import DiffusionConfig
from core.vocab import Vocab
from diffusion.base import DiffusionProcess, SampleOutput
from diffusion.flow import FlowMatching
from diffusion.masked import MaskedDiffusion


def build_diffusion(cfg: DiffusionConfig, vocab: Vocab) -> DiffusionProcess:
    if cfg.kind == "flow":
        return FlowMatching(vocab, cfg.t_eps, cfg.time_shift, cfg.self_condition)
    return MaskedDiffusion(vocab, cfg.t_eps)


__all__ = ["build_diffusion", "DiffusionProcess", "SampleOutput", "FlowMatching", "MaskedDiffusion"]
