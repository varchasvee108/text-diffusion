from __future__ import annotations

import importlib.util
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from core.config import Config
from core.textio import decode, render_denoising_gif, wrap
from core.utils import atomic_save, autocast_ctx, resolve_precision
from core.vocab import Vocab
from diffusion.base import DiffusionProcess
from model.model import DiffusionTransformer
from trainer.ema import EMA


def build_optimizer(model: torch.nn.Module, config: Config) -> torch.optim.AdamW:
    decay, no_decay = [], []
    embedding_params = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Embedding)}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 and id(p) not in embedding_params else no_decay).append(p)
    tcfg = config.training
    kwargs = {"fused": True} if torch.cuda.is_available() else {}
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": tcfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=tcfg.lr,
        betas=tcfg.betas,
        **kwargs,
    )


def build_scheduler(optimizer, config: Config):
    tcfg = config.training

    def lr_lambda(step: int) -> float:
        if step < tcfg.warmup_steps:
            return (step + 1) / max(1, tcfg.warmup_steps)
        progress = min(1.0, (step - tcfg.warmup_steps) / max(1, tcfg.max_steps - tcfg.warmup_steps))
        return tcfg.min_lr_ratio + (1 - tcfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class MetricLogger:
    def __init__(self, config: Config, run_dir: Path, run_id: str | None):
        self.path = run_dir / "metrics.jsonl"
        self.wandb = None
        self.run_id = run_id
        if config.logging.wandb:
            try:
                import wandb

                run = wandb.init(
                    project=config.logging.wandb_project,
                    name=config.logging.run_name,
                    config=config.model_dump(),
                    id=run_id,
                    resume="allow",
                )
                self.wandb, self.run_id = wandb, run.id
            except Exception as exc:
                print(f"[logger] wandb disabled: {exc}")

    def log(self, metrics: dict, step: int) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": step, **metrics}) + "\n")
        if self.wandb is not None:
            self.wandb.log(metrics, step=step)

    def log_samples(self, texts: list[str], step: int) -> None:
        if self.wandb is not None:
            table = self.wandb.Table(columns=["step", "sample"], data=[[step, t] for t in texts])
            self.wandb.log({"samples": table}, step=step)

    def finish(self) -> None:
        if self.wandb is not None:
            self.wandb.finish()


class Trainer:
    def __init__(
        self,
        config: Config,
        model: DiffusionTransformer,
        diffusion: DiffusionProcess,
        tokenizer,
        vocab: Vocab,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
    ):
        self.config = config
        self.tcfg = config.training
        self.raw_model = model
        self.diffusion = diffusion
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        self.optimizer = build_optimizer(model, config)
        self.scheduler = build_scheduler(self.optimizer, config)
        self.ema = EMA(model, self.tcfg.ema_decay)
        self.amp_dtype, use_scaler = resolve_precision(self.tcfg.precision, device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        self.model = model
        if self.tcfg.compile and device.type == "cuda":
            if importlib.util.find_spec("triton") is None:
                print("[trainer] triton not installed: torch.compile disabled")
            else:
                self.model = torch.compile(model)

        self.step = 0
        self.best_val = float("inf")
        self.run_id: str | None = None
        self.ckpt_dir = Path(config.project.checkpoint_dir)
        self.sample_dir = Path(config.project.output_dir) / "samples"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.sample_dir.mkdir(parents=True, exist_ok=True)
        self._stop_requested = False

    def checkpoint_state(self) -> dict:
        return {
            "step": self.step,
            "model": self.raw_model.state_dict(),
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best_val": self.best_val,
            "config": self.config.model_dump(),
            "vocab": self.vocab.to_dict(),
            "wandb_run_id": self.run_id,
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy": np.random.get_state(),
            },
        }

    def save(self, name: str) -> Path:
        path = self.ckpt_dir / name
        atomic_save(self.checkpoint_state(), path)
        return path

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        saved_kind = ckpt.get("config", {}).get("diffusion", {}).get("kind")
        if saved_kind != self.config.diffusion.kind:
            raise ValueError(f"Checkpoint {path} is kind={saved_kind!r} but config is kind={self.config.diffusion.kind!r}; use --fresh")
        self.raw_model.load_state_dict(ckpt["model"])
        self.ema.load_state_dict(ckpt["ema"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.step = ckpt["step"]
        self.best_val = ckpt["best_val"]
        self.run_id = ckpt.get("wandb_run_id")
        rng = ckpt.get("rng") or {}
        if rng.get("torch") is not None:
            torch.set_rng_state(rng["torch"].cpu())
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
        if rng.get("numpy") is not None:
            np.random.set_state(rng["numpy"])
        print(f"[trainer] resumed from {path} @ step {self.step} (best val {self.best_val:.4f})")

    def _install_signal_handlers(self) -> None:
        def handler(signum, _frame):
            if self._stop_requested:
                raise KeyboardInterrupt
            print(f"\n[trainer] signal {signum}: finishing step, saving checkpoint, exiting...")
            self._stop_requested = True

        for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
            if sig is not None:
                try:
                    signal.signal(sig, handler)
                except ValueError:
                    pass

    def _batches(self):
        epoch = 0
        while True:
            if hasattr(self.train_loader.generator, "manual_seed"):
                self.train_loader.generator.manual_seed(self.config.project.seed + epoch + self.step)
            for batch in self.train_loader:
                yield batch
            epoch += 1

    def _train_step(self, batches) -> dict[str, float]:
        self.model.train()
        accum = self.tcfg.grad_accum_steps
        totals: dict[str, torch.Tensor] = {}
        for _ in range(accum):
            x = next(batches).to(self.device, non_blocking=True)
            with autocast_ctx(self.device, self.amp_dtype):
                loss, metrics = self.diffusion.loss(self.model, x)
            self.scaler.scale(loss / accum).backward()
            for k, v in metrics.items():
                totals[k] = totals.get(k, 0.0) + v / accum
            totals["loss"] = totals.get("loss", 0.0) + loss.detach() / accum

        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.tcfg.grad_clip)
        finite = bool(torch.isfinite(grad_norm))
        if self.scaler.is_enabled():
            self.scaler.step(self.optimizer)
            self.scaler.update()
        elif finite:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if finite:
            self.scheduler.step()
            self.ema.update(self.raw_model)
        out = {k: float(v) for k, v in totals.items()}
        out["grad_norm"] = float(grad_norm)
        out["skipped"] = float(not finite)
        return out

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        model = self.raw_model
        model.eval()
        gen = torch.Generator(device=self.device).manual_seed(1234)
        totals: dict[str, float] = {}
        n = 0
        with self.ema.swapped_in(model):
            for i, x in enumerate(self.val_loader):
                if i >= self.tcfg.eval_batches:
                    break
                x = x.to(self.device, non_blocking=True)
                with autocast_ctx(self.device, self.amp_dtype):
                    loss, metrics = self.diffusion.loss(model, x, generator=gen)
                totals["loss"] = totals.get("loss", 0.0) + float(loss)
                for k, v in metrics.items():
                    totals[k] = totals.get(k, 0.0) + float(v)
                n += 1
        out = {f"val/{k}": v / max(n, 1) for k, v in totals.items()}
        if self.config.diffusion.kind == "masked":
            out["val/ppl_bound"] = math.exp(min(out["val/loss"], 20))
        return out

    @torch.no_grad()
    def sample(self, n: int | None = None, record: bool = False):
        dcfg = self.config.diffusion
        model = self.raw_model
        model.eval()
        with self.ema.swapped_in(model), autocast_ctx(self.device, self.amp_dtype):
            out = self.diffusion.sample(
                model,
                batch_size=n or self.tcfg.num_samples,
                length=self.config.data.block_size,
                steps=dcfg.sampling_steps,
                temperature=dcfg.temperature,
                top_p=dcfg.top_p,
                sampler=dcfg.sampler,
                record=record,
                block_length=dcfg.block_length,
                fill_after_eos=not self.config.data.packing,
            )
        texts = [decode(seq, self.tokenizer, self.vocab) for seq in out.tokens]
        return texts, out

    def _write_samples(self, logger: MetricLogger) -> None:
        texts, out = self.sample(record=True)
        path = self.sample_dir / f"step_{self.step:07d}.md"
        body = "\n\n---\n\n".join(wrap(t) for t in texts)
        path.write_text(f"# Samples @ step {self.step}\n\n{body}\n", encoding="utf-8")
        try:
            render_denoising_gif(
                [frame[0] for frame in out.trajectory], self.tokenizer, self.vocab,
                self.sample_dir / "latest_denoising.gif", title=f"{self.config.diffusion.kind} @ step {self.step}",
            )
        except Exception as exc:
            print(f"[trainer] gif rendering failed: {exc}")
        logger.log_samples(texts, self.step)
        tqdm.write(f"\n[samples @ {self.step}]\n{wrap(texts[0])[:800]}\n")

    def fit(self, resume_from: str | Path | None = None) -> None:
        if resume_from is not None:
            self.load(resume_from)
        logger = MetricLogger(self.config, self.ckpt_dir, self.run_id)
        self.run_id = logger.run_id
        self._install_signal_handlers()

        tokens_per_step = self.tcfg.micro_batch_size * self.tcfg.grad_accum_steps * self.config.data.block_size
        batches = self._batches()
        pbar = tqdm(total=self.tcfg.max_steps, initial=self.step, desc="train", dynamic_ncols=True)
        t0, window, bad_steps = time.time(), [], 0
        try:
            while self.step < self.tcfg.max_steps and not self._stop_requested:
                metrics = self._train_step(batches)
                self.step += 1
                pbar.update(1)
                window.append(metrics)

                bad_steps = bad_steps + 1 if metrics["skipped"] else 0
                if bad_steps >= 100:
                    raise RuntimeError("100 consecutive non-finite steps; lower lr or use precision='fp32'")

                if self.step % self.tcfg.log_interval == 0:
                    dt = time.time() - t0
                    avg = {f"train/{k}": float(np.mean([m[k] for m in window])) for k in window[0]}
                    avg["train/lr"] = self.scheduler.get_last_lr()[0]
                    avg["train/tokens_per_s"] = tokens_per_step * len(window) / max(dt, 1e-9)
                    logger.log(avg, self.step)
                    pbar.set_postfix(loss=f"{avg['train/loss']:.3f}", lr=f"{avg['train/lr']:.2e}",
                                     tok_s=f"{avg['train/tokens_per_s']:.0f}")
                    t0, window = time.time(), []

                if self.step % self.tcfg.eval_interval == 0:
                    val = self.evaluate()
                    logger.log(val, self.step)
                    if val["val/loss"] < self.best_val:
                        self.best_val = val["val/loss"]
                        self.save("ckpt_best.pt")
                    tqdm.write(f"[eval @ {self.step}] val loss {val['val/loss']:.4f} (best {self.best_val:.4f})")

                if self.step % self.tcfg.sample_interval == 0:
                    self._write_samples(logger)

                if self.step % self.tcfg.save_interval == 0:
                    self.save("ckpt_last.pt")
        finally:
            pbar.close()
            try:
                self.save("ckpt_last.pt")
                print(f"[trainer] saved {self.ckpt_dir / 'ckpt_last.pt'} @ step {self.step}")
            except Exception as exc:
                print(f"[trainer] WARNING: final checkpoint save failed: {exc}")
            logger.finish()
