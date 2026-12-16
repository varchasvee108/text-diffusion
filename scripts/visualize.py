from __future__ import annotations

import argparse
import json
import math
import re
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from core.config import Config
from core.textio import content_length, decode, wrap
from core.utils import autocast_ctx, resolve_precision, seed_everything

SURFACE = "#191919"
INK = "#efefef"
INK_2 = "#9c9c9c"
GRID = "#2e2e2e"
BLUE = "#338ced"
ORANGE = "#e76624"
AQUA = "#00a888"
ORDER_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SIZES = {"portrait": (5.4, 6.75), "square": (5.4, 5.4), "wide": (8.0, 4.5)}
DPI = 200
KIND_CHOICES = ["all", "curves", "progress", "noise", "order", "samplers"]

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "text.color": INK,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.axisbelow": True,
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "legend.frameon": False,
    "legend.labelcolor": INK,
    "lines.linewidth": 2,
})

thousands = FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if abs(v) >= 1000 else f"{v:.0f}")
percent = FuncFormatter(lambda v, _: f"{v:.3g}%")


class Visuals:
    def __init__(self, args, cfg: Config):
        self.args = args
        self.cfg = cfg
        self.out = Path(args.out or Path(cfg.project.output_dir) / "visuals")
        self.out.mkdir(parents=True, exist_ok=True)
        name = "custom text" if cfg.data.is_local else (cfg.data.dataset or "").split("/")[-1]
        self.caption = f"{cfg.diffusion.kind} diffusion LM · {cfg.model.n_layers} layers × {cfg.model.d_model} · {name}"
        self._loaded = None

    def figure(self, title: str, subtitle: str):
        fig = plt.figure(figsize=SIZES[self.args.size])
        fig.text(0.06, 0.965, title, fontsize=13, weight="bold", va="top")
        fig.text(0.06, 0.915, subtitle, fontsize=8.5, color=INK_2, va="top")
        fig.text(0.06, 0.02, self.caption, fontsize=6.5, color=INK_2, va="bottom")
        return fig

    def save(self, fig, name: str) -> Path:
        path = self.out / name
        fig.savefig(path, dpi=DPI)
        plt.close(fig)
        print(f"[viz] {path}")
        return path

    def checkpoint(self) -> Path:
        if self.args.checkpoint:
            return Path(self.args.checkpoint)
        ckpt_dir = Path(self.cfg.project.checkpoint_dir)
        for name in ("ckpt_best.pt", "ckpt_last.pt"):
            if (ckpt_dir / name).exists():
                return ckpt_dir / name
        raise FileNotFoundError(f"No checkpoint in {ckpt_dir}; pass --checkpoint")

    def model(self):
        if self._loaded is None:
            from core.factory import load_for_inference

            ckpt_cfg, model, diffusion, tokenizer, vocab = load_for_inference(self.checkpoint())
            if ckpt_cfg.diffusion.kind != "masked":
                raise ValueError("noise, order and samplers visuals need a masked diffusion checkpoint")
            device = next(model.parameters()).device
            amp, _ = resolve_precision("auto", device)
            self._loaded = (ckpt_cfg, model, diffusion, tokenizer, vocab, device, amp)
        return self._loaded

    def curves(self) -> None:
        path = Path(self.cfg.project.checkpoint_dir) / "metrics.jsonl"
        if not path.exists():
            print(f"[viz] skip curves: {path} not found")
            return
        rows = load_metrics(path)
        ts, tl = series(rows, "train/loss")
        vs, vl = series(rows, "val/loss")
        ls, lr = series(rows, "train/lr")
        if not len(ts):
            print("[viz] skip curves: no train/loss in metrics")
            return

        title = f"Validation loss {vl[0]:.2f} → {vl[-1]:.2f}" if len(vl) > 1 else "Training curves"
        fig = self.figure(title, f"{int(ts.max()):,} steps · loss in nats per token, lower is better")
        grid = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.12, left=0.13, right=0.95, top=0.85, bottom=0.11)
        ax = fig.add_subplot(grid[0])
        ax_lr = fig.add_subplot(grid[1], sharex=ax)

        ax.plot(ts, tl, color=BLUE, alpha=0.18, linewidth=0.7)
        ax.plot(ts, smooth(tl), color=BLUE, label="train (smoothed)")
        if len(vl):
            ax.plot(vs, vl, color=ORANGE, marker="o", markersize=3.5, label="validation")
        reference = vl if len(vl) else smooth(tl)
        ax.set_ylim(min(reference.min(), smooth(tl).min()) * 0.96, reference.max() * 1.12)
        ax.set_ylabel("loss")
        ax.legend(loc="upper right")
        ax.tick_params(labelbottom=False)

        if len(lr):
            ax_lr.plot(ls, lr, color=AQUA, linewidth=1.5)
        ax_lr.set_ylabel("learning rate")
        ax_lr.set_xlabel("training step")
        ax_lr.xaxis.set_major_formatter(thousands)
        ax_lr.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.0e}".replace("e-0", "e-")))
        ax_lr.set_ylim(0, None)
        self.save(fig, "training_curves.png")

    def progress(self) -> None:
        dirs = self.args.samples_dir or [Path(self.cfg.project.output_dir) / "samples"]
        found = read_sample_files(dirs)
        if not found:
            print(f"[viz] skip progress: no step_*.md files in {', '.join(map(str, dirs))}")
            return
        steps = sorted(found)
        n = min(self.args.progress_steps, len(steps))
        picked = [steps[i] for i in sorted(set(np.linspace(0, len(steps) - 1, n).round().astype(int)))]

        fig = self.figure("From masks to stories", "one generated sample at each checkpoint")
        top, bottom, left = 0.87, 0.06, 0.06
        panel = (top - bottom) / len(picked)
        fig_w, fig_h = SIZES[self.args.size]
        size = 7.2 if len(picked) > 3 else 8
        width = int((1 - 2 * left) * fig_w * 72 / (size * 0.56))
        max_lines = max(2, int((panel * fig_h * 72 - size * 2.8) / (size * 1.45)))

        for k, step in enumerate(picked):
            y = top - k * panel
            if k:
                fig.add_artist(Line2D([left, 1 - left], [y + 0.008, y + 0.008], color=GRID, linewidth=0.6, transform=fig.transFigure))
            fig.text(left, y - 0.005, f"step {step:,}", fontsize=size + 0.5, weight="bold", color=INK_2, va="top")
            lines = [line for para in found[step] for line in textwrap.wrap(para, width)]
            if len(lines) > max_lines:
                lines = lines[:max_lines]
                lines[-1] = lines[-1].rstrip() + " …"
            fig.text(left, y - 0.005 - size * 2.0 / 72 / fig_h, "\n".join(lines), fontsize=size, va="top", linespacing=1.45)
        self.save(fig, "progress.png")

    @torch.no_grad()
    def noise(self) -> None:
        from data.dataloader import TokenWindowDataset
        from data.prepare import prepare_data

        ckpt_cfg, model, diffusion, tokenizer, vocab, device, amp = self.model()
        paths = prepare_data(self.cfg.data, tokenizer)
        dataset = TokenWindowDataset(paths["val"], ckpt_cfg.data.block_size, ckpt_cfg.data.packing, vocab.eos_id)
        n = min(self.args.windows, len(dataset))
        data = torch.stack([dataset[int(i)] for i in np.linspace(0, len(dataset) - 1, n).round().astype(int)])
        L = data.shape[1]
        is_eos = data == vocab.eos_id
        first = torch.where(is_eos.any(-1), is_eos.float().argmax(-1).long(), torch.full((n,), L - 1))
        content = torch.arange(L)[None] <= first[:, None]

        bias = diffusion.logit_bias(device)
        gen = torch.Generator(device=device).manual_seed(self.args.seed)
        results = []
        for rate in np.round(np.arange(0.05, 1.0, 0.1), 2):
            hit = top5 = nll = count = hit_all = count_all = 0.0
            for b in range(0, n, self.args.batch_size):
                x = data[b : b + self.args.batch_size].to(device)
                keep_rows = content[b : b + self.args.batch_size].to(device)
                mask = torch.rand(x.shape, device=device, generator=gen) < rate
                xt = torch.where(mask, torch.full_like(x, vocab.mask_id), x)
                t = torch.full((x.shape[0],), float(rate), device=device)
                with autocast_ctx(device, amp):
                    hidden = model(t=t, tokens=xt)
                    logits = model.logits(hidden[mask])
                logits = logits.float() + bias
                targets, keep = x[mask], keep_rows[mask]
                correct = logits.argmax(-1) == targets
                hit_all += correct.sum().item()
                count_all += targets.numel()
                hit += correct[keep].sum().item()
                count += keep.sum().item()
                top5 += (logits[keep].topk(5, dim=-1).indices == targets[keep, None]).any(-1).sum().item()
                nll += F.cross_entropy(logits[keep], targets[keep], reduction="sum").item()
            row = dict(mask_rate=float(rate), acc=hit / max(count, 1), top5=top5 / max(count, 1),
                       ce=nll / max(count, 1), acc_all_positions=hit_all / max(count_all, 1), tokens=int(count))
            results.append(row)
            print(f"[viz] {rate:4.0%} hidden: exact {row['acc']:6.1%} | top-5 {row['top5']:6.1%} | ce {row['ce']:.3f}")
        (self.out / "noise.json").write_text(json.dumps(results, indent=2))

        x = np.array([r["mask_rate"] for r in results]) * 100
        acc = np.array([r["acc"] for r in results]) * 100
        top = np.array([r["top5"] for r in results]) * 100
        fig = self.figure(
            "How much of a story can it recover?",
            f"{x[0]:.0f}% hidden → {acc[0]:.0f}% exact · {x[-1]:.0f}% hidden → {acc[-1]:.0f}% exact · {n} held-out stories",
        )
        ax = fig.add_axes([0.13, 0.12, 0.82, 0.72])
        ax.plot(x, top, color=ORANGE, marker="o", markersize=4, label="right word in its top 5")
        ax.plot(x, acc, color=BLUE, marker="o", markersize=4, label="exact word")
        for xs, ys in ((x[0], acc[0]), (x[-1], acc[-1])):
            ax.annotate(f"{ys:.0f}%", (xs, ys), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color=INK)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.xaxis.set_major_formatter(percent)
        ax.yaxis.set_major_formatter(percent)
        ax.set_xlabel("share of the story hidden behind [MASK]")
        ax.set_ylabel("hidden words recovered")
        ax.legend(loc="lower left")
        self.save(fig, "noise_recovery.png")

    @torch.no_grad()
    def order(self) -> None:
        ckpt_cfg, model, diffusion, tokenizer, vocab, device, amp = self.model()
        d = ckpt_cfg.diffusion
        runs = [("order_blocks.png", d.block_length, f"blocks of {d.block_length} tokens, left to right")] if d.block_length else []
        runs.append(("order_global.png", None, "whole sequence at once"))

        stats = defaultdict(list)
        stats_block = None
        for name, block, how in runs:
            seed_everything(self.args.seed)
            all_tokens, all_steps = [], []
            remaining = self.args.order_samples
            while remaining > 0:
                bs = min(self.args.batch_size, remaining)
                with autocast_ctx(device, amp):
                    out = diffusion.sample(
                        model, batch_size=bs, length=ckpt_cfg.data.block_size,
                        steps=d.sampling_steps, temperature=d.temperature, top_p=d.top_p, sampler="confidence",
                        record=True, block_length=block, fill_after_eos=not ckpt_cfg.data.packing,
                    )
                all_tokens.append(out.tokens)
                all_steps.append(reveal_steps(out.trajectory, vocab.mask_id))
                remaining -= bs
                del out
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            tokens, steps = torch.cat(all_tokens), torch.cat(all_steps)
            lengths = [content_length(seq, vocab) for seq in tokens]
            empty = sum(n < 2 for n in lengths)
            if empty:
                print(f"[viz] {name}: {empty}/{len(lengths)} samples collapsed to end-of-text ({how})")
            if max(lengths) < 2:
                print(f"[viz] skip {name}: every sample is empty")
                continue
            target = min(170, max(lengths))
            pick = next(i for i, n in enumerate(lengths) if n >= target)
            self.render_order(tokens[pick], steps[pick], lengths[pick], tokenizer, name,
                              f"confidence sampler · {d.sampling_steps} steps · {how}")
            if stats_block is None or stats_block == block:
                stats_block = block
                for b, n in enumerate(lengths):
                    if n < 2:
                        continue
                    rel = relative_order(steps[b], n, block)
                    for i in range(n):
                        stats[tokenizer.decode([int(tokens[b, i])])].append(rel[i])
        self.order_tokens(stats, "within each block" if stats_block else "across the whole story")

    def render_order(self, tokens, steps, n, tokenizer, name: str, subtitle: str, width: int = 1080) -> None:
        from PIL import Image, ImageDraw

        cmap = LinearSegmentedColormap.from_list("order", ORDER_RAMP)
        rel = relative_order(steps, n, None)
        mono, title_font = pil_font(24), pil_font(36, "DejaVu Sans", bold=True)
        sub_font, small = pil_font(21, "DejaVu Sans"), pil_font(18, "DejaVu Sans")
        char_w, line_h, pad = mono.getlength("M"), 40, 56
        max_chars = int((width - 2 * pad) // char_w)

        lines, line, col = [], [], 0
        for i in range(n):
            for k, part in enumerate(tokenizer.decode([int(tokens[i])]).split("\n")):
                if k > 0:
                    if line or (lines and lines[-1]):
                        lines.append(line)
                    line, col = [], 0
                if not part:
                    continue
                if col + len(part.rstrip()) > max_chars and col > 0:
                    lines.append(line)
                    line, col = [], 0
                if col == 0:
                    part = part.lstrip()
                lead = len(part) - len(part.lstrip())
                if part.strip():
                    line.append((col + lead, part.strip(), rel[i]))
                col += len(part)
        lines.append(line)
        while lines and not lines[-1]:
            lines.pop()

        text_top = pad + 120
        height = text_top + len(lines) * line_h + 150
        img = Image.new("RGB", (width, height), hex_rgb(SURFACE))
        draw = ImageDraw.Draw(img)
        draw.text((pad, pad), "In what order did it write this?", font=title_font, fill=hex_rgb(INK))
        draw.text((pad, pad + 54), subtitle, font=sub_font, fill=hex_rgb(INK_2))

        for li, items in enumerate(lines):
            y = text_top + li * line_h
            for c, text, r in items:
                x = pad + c * char_w
                rgb = tuple(int(v * 255) for v in cmap(r)[:3])
                draw.rounded_rectangle([x + 1, y - 3, x + len(text) * char_w - 1, y + 31], radius=5, fill=rgb)
                light = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] > 115
                draw.text((x, y), text, font=mono, fill=hex_rgb(SURFACE if light else INK))

        y = height - 110
        bar_x, bar_w = pad + 170, width - 2 * pad - 340
        draw.text((pad, y + 2), "written first", font=small, fill=hex_rgb(INK_2))
        for k in range(bar_w):
            rgb = tuple(int(v * 255) for v in cmap(k / max(bar_w - 1, 1))[:3])
            draw.line([(bar_x + k, y), (bar_x + k, y + 22)], fill=rgb)
        draw.text((bar_x + bar_w + 18, y + 2), "written last", font=small, fill=hex_rgb(INK_2))
        draw.text((pad, height - 50), self.caption, font=small, fill=hex_rgb(INK_2))

        path = self.out / name
        img.save(path)
        print(f"[viz] {path}")

    def order_tokens(self, stats: dict, scope: str) -> None:
        means = {tok: float(np.mean(v)) for tok, v in stats.items() if len(v) >= self.args.min_count}
        if len(means) < 4:
            print(f"[viz] skip order_tokens: too few tokens seen {self.args.min_count}+ times; raise --order-samples")
            return
        ranked = sorted(means.items(), key=lambda kv: kv[1])
        k = min(10, len(ranked) // 2)
        groups = (("Written first", ranked[:k]), ("Written last", ranked[-k:][::-1]))

        fig = self.figure("Which words get written first?",
                          f"when each word is committed {scope}, averaged over {self.args.order_samples} stories")
        for j, (label, items) in enumerate(groups):
            ax = fig.add_axes([0.21 + j * 0.46, 0.11, 0.27, 0.71])
            names = [token_label(tok) for tok, _ in items][::-1]
            values = [v * 100 for _, v in items][::-1]
            ax.barh(names, values, color=BLUE, height=0.6)
            ax.set_xlim(0, 100)
            ax.xaxis.set_major_formatter(percent)
            ax.set_title(label, fontsize=10, color=INK, loc="left", weight="bold")
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0, labelsize=8.5, labelcolor=INK)
            ax.set_xlabel("through generation")
        self.save(fig, "order_tokens.png")

    @torch.no_grad()
    def samplers(self) -> None:
        ckpt_cfg, model, diffusion, tokenizer, vocab, device, amp = self.model()
        d = ckpt_cfg.diffusion
        block = d.block_length or 0
        grid = self.args.grid or [
            f"confidence:{d.temperature}:{d.top_p}:{block}",
            f"confidence:0.7:0.9:{block}",
            f"confidence:1.0:1.0:{block}",
            "ancestral:1.0:1.0",
            f"ancestral:{d.temperature}:{d.top_p}",
        ]
        settings = list({s["label"]: s for s in map(parse_setting, grid)}.values())
        judge = None if self.args.judge == "none" else load_judge(self.args.judge, device)

        results = []
        for k, setting in enumerate(settings):
            texts = []
            seed_everything(self.args.seed)
            remaining = self.args.samples
            while remaining > 0:
                bs = min(self.args.batch_size, remaining)
                with autocast_ctx(device, amp):
                    out = diffusion.sample(
                        model, batch_size=bs, length=ckpt_cfg.data.block_size, steps=d.sampling_steps,
                        temperature=setting["temperature"], top_p=setting["top_p"], sampler=setting["sampler"],
                        block_length=setting["block_length"] or None, fill_after_eos=not ckpt_cfg.data.packing,
                    )
                texts += [decode(seq, tokenizer, vocab) for seq in out.tokens]
                remaining -= bs
            row = dict(setting, label=setting["label"] + (" · config" if k == 0 and not self.args.grid else ""),
                       repeated_4grams=float(np.mean([repeated_ngram_rate(t) for t in texts])),
                       words=float(np.mean([len(t.split()) for t in texts])), texts=texts)
            if judge is not None:
                row["judge_ppl"] = judge_perplexity(texts, *judge, device)
            results.append(row)
            ppl = f" | {self.args.judge} ppl {row['judge_ppl']:.1f}" if judge is not None else ""
            print(f"[viz] {row['label'].replace(chr(10), ' '):<44} repeated 4-grams {row['repeated_4grams']:6.1%} | {row['words']:.0f} words{ppl}")

        (self.out / "samplers.json").write_text(json.dumps(results, indent=2))
        md = [f"# Sampler comparison\n\n{self.args.samples} samples per setting, seed {self.args.seed}, {d.sampling_steps} steps\n"]
        for row in results:
            ppl = f" · {self.args.judge} perplexity {row['judge_ppl']:.1f}" if "judge_ppl" in row else ""
            md.append(f"## {row['label'].replace(chr(10), ' ')}\n\nrepeated 4-grams {row['repeated_4grams']:.1%}{ppl}\n")
            md += [wrap(t) + "\n" for t in row["texts"][:2]]
        (self.out / "samplers.md").write_text("\n".join(md), encoding="utf-8")
        print(f"[viz] {self.out / 'samplers.md'}")
        self.plot_samplers(results)

    def plot_samplers(self, results: list[dict]) -> None:
        labels = [r["label"] for r in results]
        rep = np.array([r["repeated_4grams"] for r in results]) * 100
        colors = [ORANGE if "config" in label else BLUE for label in labels]
        if "judge_ppl" in results[0]:
            ppl = np.array([r["judge_ppl"] for r in results])
            fig = self.figure("Picking a sampler", f"each dot: {self.args.samples} stories, same seeds · bottom-left is best")
            ax = fig.add_axes([0.13, 0.12, 0.82, 0.72])
            ax.scatter(rep, ppl, s=70, c=colors, edgecolors=SURFACE, linewidths=2, zorder=3)
            for x, y, label in zip(rep, ppl, labels):
                ax.annotate(label, (x, y), textcoords="offset points", xytext=(8, 0), fontsize=6.5, color=INK, va="center")
            ax.set_xlabel("repeated 4-word phrases (less repetitive ←)")
            ax.set_ylabel(f"{self.args.judge} perplexity (more fluent ↓)")
            ax.xaxis.set_major_formatter(percent)
            ax.set_xlim(0, max(rep.max() * 1.6, 1))
            ax.set_ylim(0, np.nanmax(ppl) * 1.2)
        else:
            fig = self.figure("Picking a sampler", f"{self.args.samples} stories per setting, same seeds · lower is better")
            ax = fig.add_axes([0.36, 0.12, 0.58, 0.72])
            order = np.argsort(rep)[::-1]
            ax.barh([labels[i] for i in order], rep[order], color=[colors[i] for i in order], height=0.6)
            ax.xaxis.set_major_formatter(percent)
            ax.set_xlabel("repeated 4-word phrases")
            ax.set_xlim(0, max(rep.max() * 1.15, 1))
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=7.5)
        self.save(fig, "samplers.png")


def load_metrics(path: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            rows.setdefault(int(record.pop("step")), {}).update(record)
    return dict(sorted(rows.items()))


def series(rows: dict[int, dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    points = [(step, row[key]) for step, row in rows.items() if key in row]
    if not points:
        return np.array([]), np.array([])
    steps, values = zip(*points)
    return np.asarray(steps, dtype=float), np.asarray(values, dtype=float)


def smooth(values: np.ndarray, alpha: float = 0.03) -> np.ndarray:
    out = np.empty_like(values)
    acc = values[0]
    for i, v in enumerate(values):
        acc = alpha * v + (1 - alpha) * acc
        out[i] = acc
    return out


def read_sample_files(dirs) -> dict[int, list[str]]:
    found = {}
    for d in dirs:
        for f in Path(d).glob("step_*.md"):
            match = re.fullmatch(r"step_(\d+)\.md", f.name)
            parts = f.read_text(encoding="utf-8").split("\n\n", 1)
            if not match or len(parts) < 2:
                continue
            first = parts[1].split("\n\n---\n\n")[0]
            paragraphs = [" ".join(p.split()) for p in first.split("\n\n")]
            found[int(match.group(1))] = [p for p in paragraphs if p]
    return found


def reveal_steps(trajectory: list[torch.Tensor], mask_id: int) -> torch.Tensor:
    revealed = torch.stack(trajectory) != mask_id
    last = torch.full(revealed.shape[1:], revealed.shape[0] - 1, dtype=torch.long)
    return torch.where(revealed.any(0), revealed.long().argmax(0), last)


def relative_order(steps: torch.Tensor, n: int, block: int | None) -> list[float]:
    s = steps[:n].float()
    rel = torch.zeros(n)
    size = block or n
    for b0 in range(0, n, size):
        seg = s[b0 : b0 + size]
        rel[b0 : b0 + size] = (seg - seg.min()) / (seg.max() - seg.min()).clamp_min(1)
    return rel.tolist()


def repeated_ngram_rate(text: str, n: int = 4) -> float:
    words = re.findall(r"\w+|[^\w\s]", text.lower())
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams) if grams else 0.0


def parse_setting(spec: str) -> dict:
    parts = spec.split(":")
    sampler = parts[0]
    if sampler not in ("confidence", "ancestral"):
        raise ValueError(f"Unknown sampler in {spec!r}; use confidence:T:top_p:block or ancestral:T:top_p")
    temperature = float(parts[1]) if len(parts) > 1 else 1.0
    top_p = float(parts[2]) if len(parts) > 2 else 1.0
    block = int(parts[3]) if len(parts) > 3 else 32
    where = (f"block {block}" if block else "global") if sampler == "confidence" else ""
    label = f"{sampler} {where}".strip() + f"\nT={temperature:g} top-p={top_p:g}"
    return dict(sampler=sampler, temperature=temperature, top_p=top_p,
                block_length=block if sampler == "confidence" else 0, label=label)


def load_judge(name: str, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
    return model, tokenizer


@torch.no_grad()
def judge_perplexity(texts: list[str], model, tokenizer, device) -> float:
    nll, count = 0.0, 0
    limit = getattr(model.config, "n_positions", 1024) - 1
    for text in texts:
        ids = tokenizer(text, return_tensors="pt").input_ids[:, :limit]
        if ids.numel() < 2:
            continue
        ids = torch.cat([torch.tensor([[tokenizer.eos_token_id]]), ids], dim=1).to(device)
        loss = model(ids, labels=ids).loss.item()
        nll += loss * (ids.shape[1] - 1)
        count += ids.shape[1] - 1
    return math.exp(nll / count) if count else float("nan")


def token_label(token: str) -> str:
    if token == "<|endoftext|>":
        return "end of story"
    if "\n" in token:
        return "line break"
    return f"'{token.strip()}'" if token.strip() else "space"


def hex_rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(v * 255) for v in to_rgb(color))


def pil_font(size: int, family: str = "DejaVu Sans Mono", bold: bool = False):
    from matplotlib import font_manager
    from PIL import ImageFont

    path = font_manager.findfont(font_manager.FontProperties(family=family, weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def main() -> None:
    p = argparse.ArgumentParser(description="Charts and images from a trained run")
    p.add_argument("what", choices=KIND_CHOICES)
    p.add_argument("overrides", nargs="*", help="section.key=value, same as scripts.train")
    p.add_argument("--config", default="config/masked.toml")
    p.add_argument("--checkpoint", default=None, help="default: ckpt_best.pt in project.checkpoint_dir")
    p.add_argument("--out", default=None, help="default: <project.output_dir>/visuals")
    p.add_argument("--size", choices=list(SIZES), default="portrait")
    p.add_argument("--samples-dir", nargs="+", default=None, help="folders with step_*.md sample files")
    p.add_argument("--progress-steps", type=int, default=4)
    p.add_argument("--windows", type=int, default=512, help="held-out windows for the noise chart")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--order-samples", type=int, default=64)
    p.add_argument("--min-count", type=int, default=20)
    p.add_argument("--samples", type=int, default=64, help="stories per sampler setting")
    p.add_argument("--grid", nargs="+", default=None, help="e.g. confidence:0.8:0.9:32 ancestral:1.0:1.0")
    p.add_argument("--judge", default="gpt2", help="HF causal LM for perplexity, or none")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_intermixed_args()

    viz = Visuals(args, Config.load(args.config, args.overrides))
    jobs = KIND_CHOICES[1:] if args.what == "all" else [args.what]
    for job in jobs:
        getattr(viz, job)()
    print(f"[viz] done -> {viz.out}")


if __name__ == "__main__":
    main()
