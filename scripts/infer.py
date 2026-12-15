from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from core.config import Config
from core.factory import load_for_inference
from core.textio import decode, render_denoising_gif, wrap
from core.utils import autocast_ctx, resolve_precision, seed_everything


def main() -> None:
    p = argparse.ArgumentParser(description="Generate text from a trained checkpoint")
    p.add_argument("--config", default="config/config.toml", help="used only to locate the checkpoint directory")
    p.add_argument("--checkpoint", default=None, help="default: <checkpoint_dir>/ckpt_best.pt from --config")
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--length", type=int, default=None, help="tokens to generate (<= block_size)")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--sampler", choices=["euler", "confidence", "ancestral"], default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--block-length", type=int, default=None, help="masked confidence sampler block size (0 = global)")
    p.add_argument("--prompt", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--raw", action="store_true", help="use raw weights instead of EMA")
    p.add_argument("--out", default="outputs")
    p.add_argument("--no-gif", action="store_true")
    args = p.parse_args()

    ckpt = Path(args.checkpoint) if args.checkpoint else Path(Config.load(args.config).project.checkpoint_dir) / "ckpt_best.pt"
    if not ckpt.exists():
        fallback = ckpt.with_name("ckpt_last.pt")
        if not fallback.exists():
            raise FileNotFoundError(f"No checkpoint at {ckpt} (or {fallback})")
        ckpt = fallback

    config, model, diffusion, tokenizer, vocab = load_for_inference(ckpt, use_ema=not args.raw)
    device = next(model.parameters()).device
    dcfg = config.diffusion
    length = min(args.length or config.data.block_size, config.data.block_size)
    steps = args.steps or dcfg.sampling_steps
    sampler = args.sampler or dcfg.sampler
    temperature = args.temperature or dcfg.temperature
    top_p = args.top_p or dcfg.top_p
    block_length = dcfg.block_length if args.block_length is None else (args.block_length or None)
    amp_dtype, _ = resolve_precision("auto", device)
    seed_everything(args.seed)

    prefix = None
    if args.prompt:
        prefix = torch.tensor(tokenizer(args.prompt, add_special_tokens=False)["input_ids"], dtype=torch.long)
        if len(prefix) >= length:
            raise ValueError("Prompt is longer than the generation length")
    prompt_len = 0 if prefix is None else len(prefix)

    texts, first = [], None
    t0 = time.time()
    remaining = args.num_samples
    while remaining > 0:
        bs = min(args.batch_size, remaining)
        with autocast_ctx(device, amp_dtype):
            out = diffusion.sample(
                model, batch_size=bs, length=length, steps=steps, prefix=prefix,
                temperature=temperature, top_p=top_p, sampler=sampler, record=first is None,
                block_length=block_length, fill_after_eos=not config.data.packing,
            )
        if first is None:
            first = out
        texts += [decode(seq, tokenizer, vocab, prompt_len) for seq in out.tokens]
        remaining -= bs
    elapsed = time.time() - t0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Samples\n\ncheckpoint `{ckpt}` | {dcfg.kind} | sampler `{sampler}` | "
        f"{steps} steps | T={temperature} | top-p={top_p}\n\n"
    )
    if args.prompt:
        header += f"prompt: **{args.prompt}**\n\n"
    md = out_dir / "samples.md"
    md.write_text(header + "\n\n---\n\n".join(wrap(t) for t in texts) + "\n", encoding="utf-8")

    for i, text in enumerate(texts):
        print(f"\n=== sample {i + 1} ===\n{wrap(text)}")
    print(f"\n[infer] {len(texts)} samples in {elapsed:.1f}s -> {md}")

    if not args.no_gif and first is not None and first.trajectory:
        gif = render_denoising_gif(
            [frame[0] for frame in first.trajectory], tokenizer, vocab, out_dir / "denoising.gif",
            prompt_len=prompt_len, title=f"{dcfg.kind} · {sampler} · {steps} steps",
        )
        print(f"[infer] denoising animation -> {gif}")


if __name__ == "__main__":
    main()
