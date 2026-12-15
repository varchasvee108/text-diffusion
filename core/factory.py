from __future__ import annotations

from pathlib import Path

import torch

from core.config import Config
from core.utils import configure_backends, count_parameters, get_device, seed_everything
from core.vocab import Vocab
from diffusion import DiffusionProcess, build_diffusion
from model.model import DiffusionTransformer


def build_tokenizer(config: Config):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config.data.tokenizer)


def build_model(config: Config, vocab: Vocab) -> DiffusionTransformer:
    embed_dim = config.diffusion.embed_dim if config.diffusion.kind == "flow" else None
    return DiffusionTransformer(
        config.model,
        vocab_size=vocab.padded_size,
        max_len=config.data.block_size,
        embed_dim=embed_dim,
    )


def build_trainer(config: Config):
    from data.dataloader import build_dataloaders
    from trainer.trainer import Trainer

    configure_backends()
    seed_everything(config.project.seed)
    device = get_device()

    tokenizer = build_tokenizer(config)
    vocab = Vocab.from_tokenizer(tokenizer)
    train_loader, val_loader = build_dataloaders(config, tokenizer)

    model = build_model(config, vocab).to(device)
    print(f"[model] {count_parameters(model) / 1e6:.1f}M parameters | diffusion={config.diffusion.kind} | device={device}")

    return Trainer(
        config=config,
        model=model,
        diffusion=build_diffusion(config.diffusion, vocab),
        tokenizer=tokenizer,
        vocab=vocab,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )


def load_for_inference(
    checkpoint: str | Path, device: torch.device | None = None, use_ema: bool = True
) -> tuple[Config, DiffusionTransformer, DiffusionProcess, object, Vocab]:
    configure_backends()
    device = device or get_device()
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = Config.model_validate(ckpt["config"])
    tokenizer = build_tokenizer(config)
    vocab = Vocab.from_tokenizer(tokenizer)
    if vocab.to_dict() != ckpt["vocab"]:
        raise ValueError(f"Tokenizer mismatch: checkpoint {ckpt['vocab']} vs current {vocab.to_dict()}")

    model = build_model(config, vocab)
    model.load_state_dict(ckpt["model"])
    if use_ema and "ema" in ckpt:
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in ckpt["ema"]["shadow"].items():
                params[name].copy_(value)
    model.to(device).eval()
    print(f"[load] {checkpoint} @ step {ckpt['step']} ({'EMA' if use_ema else 'raw'} weights)")
    return config, model, build_diffusion(config.diffusion, vocab), tokenizer, vocab
