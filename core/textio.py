from __future__ import annotations

import textwrap
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from core.vocab import Vocab

_BG = (13, 17, 23)
_TEXT = (230, 237, 243)
_MASK = (72, 79, 88)
_FRESH = (255, 166, 87)
_PROMPT = (121, 192, 255)
_TITLE = (139, 148, 158)


def content_length(tokens: torch.Tensor, vocab: Vocab, start: int = 0) -> int:
    eos = (tokens[start:] == vocab.eos_id).nonzero()
    return start + int(eos[0]) if len(eos) else len(tokens)


def decode(tokens: torch.Tensor, tokenizer, vocab: Vocab, prompt_len: int = 0) -> str:
    tokens = tokens[: content_length(tokens, vocab, prompt_len)]
    tokens = tokens[tokens < vocab.size]
    return tokenizer.decode(tokens.tolist(), skip_special_tokens=True).strip()


def wrap(text: str, width: int = 100) -> str:
    return "\n".join(textwrap.fill(p, width) if p else "" for p in text.split("\n"))


def _font(size: int):
    try:
        from matplotlib import font_manager

        path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans Mono"))
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _pieces(frame: torch.Tensor, prev: torch.Tensor | None, tokenizer, vocab: Vocab, n: int, prompt_len: int):
    out = []
    for i in range(n):
        tid = int(frame[i])
        if tid == vocab.mask_id:
            out.append(("░░", _MASK, " "))
            continue
        text = tokenizer.decode([tid]) if tid < vocab.size and tid != vocab.eos_id else ""
        if not text:
            continue
        if i < prompt_len:
            color = _PROMPT
        elif prev is not None and int(prev[i]) != tid:
            color = _FRESH
        else:
            color = _TEXT
        out.append((text, color, ""))
    return out


def _layout(pieces, max_chars: int):
    lines, line, col = [], [], 0
    for text, color, sep in pieces:
        for k, part in enumerate(text.split("\n")):
            if k > 0:
                lines.append(line)
                line, col = [], 0
            chunk = part + sep
            if col + len(chunk.rstrip()) > max_chars and col > 0:
                lines.append(line)
                line, col = [], 0
                chunk = chunk.lstrip()
            line.append((col, chunk, color))
            col += len(chunk)
    lines.append(line)
    return lines


def render_denoising_gif(
    trajectory: list[torch.Tensor],
    tokenizer,
    vocab: Vocab,
    path: str | Path,
    prompt_len: int = 0,
    title: str = "text diffusion",
    width: int = 960,
    font_size: int = 18,
    max_frames: int = 90,
    frame_ms: int = 80,
    hold_ms: int = 3500,
) -> Path:
    final = trajectory[-1]
    n = content_length(final, vocab, prompt_len)
    stride = max(1, len(trajectory) // max_frames)
    idx = list(range(0, len(trajectory), stride))
    if idx[-1] != len(trajectory) - 1:
        idx.append(len(trajectory) - 1)

    font, small = _font(font_size), _font(int(font_size * 0.8))
    char_w = max(1, int(font.getlength("M")))
    line_h = int(font_size * 1.45)
    pad = 28
    max_chars = (width - 2 * pad) // char_w

    layouts = []
    for j, k in enumerate(idx):
        prev = trajectory[idx[j - 1]] if j > 0 else None
        layouts.append(_layout(_pieces(trajectory[k], prev, tokenizer, vocab, n, prompt_len), max_chars))
    height = pad * 2 + line_h * (max(len(lay) for lay in layouts) + 2)

    frames = []
    for k, lines in zip(idx, layouts):
        img = Image.new("RGB", (width, height), _BG)
        draw = ImageDraw.Draw(img)
        settled = float((trajectory[k][:n] == final[:n]).float().mean()) if n else 1.0
        draw.text((pad, pad), f"{title}  |  step {k}/{len(trajectory) - 1}  |  settled {settled:5.1%}", font=small, fill=_TITLE)
        y = pad + line_h * 2
        for line in lines:
            for col, chunk, color in line:
                draw.text((pad + col * char_w, y), chunk, font=font, fill=color)
            y += line_h
        frames.append(img)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    durations = [frame_ms] * (len(frames) - 1) + [hold_ms]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return path
