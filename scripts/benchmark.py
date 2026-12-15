from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.util
import io
import itertools
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from core.config import Config
from core.factory import build_model, build_tokenizer
from core.utils import autocast_ctx, configure_backends, get_device, resolve_precision, seed_everything
from core.vocab import Vocab
from data.dataloader import build_dataloaders
from data.prepare import prepare_data
from diffusion import build_diffusion
from trainer.trainer import build_optimizer

MEM_LIMIT = 0.90
DATA_BOUND_BELOW = 95.0
PHASES = ("ceiling", "cold", "warm")


def drop_page_cache(path: Path) -> bool:
    if not hasattr(os, "posix_fadvise"):
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        with contextlib.suppress(OSError):
            os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def warm_page_cache(path: Path) -> None:
    with open(path, "rb", buffering=0) as f:
        while f.read(64 << 20):
            pass


class GpuSampler:
    def __init__(self, device: torch.device, interval: float = 0.1):
        self.device = device
        self.interval = interval
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None
        try:
            torch.cuda.utilization(device)
            self.available = True
        except Exception:
            self.available = False

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append((time.perf_counter(), float(torch.cuda.utilization(self.device))))
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                return
            self._stop.wait(self.interval)

    def start(self) -> None:
        if self.available:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()

    def mean(self, t0: float, t1: float) -> float:
        values = [u for t, u in self.samples if t0 <= t <= t1]
        return float(np.mean(values)) if values else math.nan


@dataclass
class Case:
    cfg: Config
    device: torch.device
    model: torch.nn.Module
    run: torch.nn.Module
    diffusion: object
    optimizer: torch.optim.Optimizer
    scaler: torch.amp.GradScaler
    amp_dtype: torch.dtype | None
    accum: int


def cycle(loader):
    while True:
        for batch in loader:
            yield batch


def make_loader(cfg: Config, tokenizer):
    with contextlib.redirect_stdout(io.StringIO()):
        train_loader, _ = build_dataloaders(cfg, tokenizer)
    return train_loader


def with_batch(config: Config, micro: int, accum: int) -> Config:
    cfg = config.model_copy(deep=True)
    cfg.training.micro_batch_size = micro
    cfg.training.grad_accum_steps = accum
    return cfg


def bench_loader(config: Config, tokenizer, batches: int) -> tuple[float, float]:
    loader = make_loader(config, tokenizer)
    it = cycle(loader)
    t0 = time.perf_counter()
    next(it)
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    samples = sum(next(it).shape[0] for _ in range(batches))
    rate = samples / (time.perf_counter() - t0)
    del it, loader
    gc.collect()
    return rate, first


def train_step(case: Case, batches) -> float:
    wait = 0.0
    for _ in range(case.accum):
        t0 = time.perf_counter()
        x = next(batches)
        wait += time.perf_counter() - t0
        x = x.to(case.device, non_blocking=True)
        with autocast_ctx(case.device, case.amp_dtype):
            loss, _ = case.diffusion.loss(case.run, x)
        case.scaler.scale(loss / case.accum).backward()
    case.scaler.unscale_(case.optimizer)
    torch.nn.utils.clip_grad_norm_(case.model.parameters(), case.cfg.training.grad_clip)
    case.scaler.step(case.optimizer)
    case.scaler.update()
    case.optimizer.zero_grad(set_to_none=True)
    return wait


def measure(case: Case, batches, steps: int, sampler: GpuSampler, on_step) -> dict:
    tokens = case.cfg.training.micro_batch_size * case.accum * case.cfg.data.block_size
    records = []
    window_start = time.perf_counter()
    for i in range(steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        wait = train_step(case, batches)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        rec = {
            "step": i,
            "step_s": t1 - t0,
            "tokens_per_s": tokens / (t1 - t0),
            "wait_ms": 1000 * wait,
            "gpu_util": sampler.mean(t0, t1),
        }
        records.append(rec)
        on_step(rec)
    window_end = time.perf_counter()
    total = sum(r["step_s"] for r in records)
    return {
        "tokens_per_s": tokens * steps / total,
        "step_s": total / steps,
        "wait_pct": 100 * sum(r["wait_ms"] for r in records) / 1000 / total,
        "gpu_util": sampler.mean(window_start, window_end),
        "records": records,
    }


def prepare_cache(phase: str, train_bin: Path, can_drop: bool) -> None:
    if phase == "cold" and can_drop:
        drop_page_cache(train_bin)
    elif phase == "warm":
        warm_page_cache(train_bin)


def bench_case(config, tokenizer, vocab, device, micro, accum, args, use_compile, train_bin, can_drop, phases, sampler, reporter) -> dict:
    cfg = with_batch(config, micro, accum)
    if use_compile:
        torch._dynamo.reset()
    model = build_model(cfg, vocab).to(device)
    amp_dtype, use_scaler = resolve_precision(cfg.training.precision, device)
    case = Case(
        cfg=cfg,
        device=device,
        model=model,
        run=torch.compile(model) if use_compile else model,
        diffusion=build_diffusion(cfg.diffusion, vocab),
        optimizer=build_optimizer(model, cfg),
        scaler=torch.amp.GradScaler("cuda", enabled=use_scaler),
        amp_dtype=amp_dtype,
        accum=accum,
    )
    synthetic = torch.randint(0, vocab.size, (micro, cfg.data.block_size), device=device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(max(2, args.warmup)):
        train_step(case, itertools.repeat(synthetic))
    torch.cuda.synchronize()

    out: dict = {"micro": micro, "accum": accum, "effective": micro * accum}
    for phase in phases:
        reporter.set_phase(phase, micro)
        if phase == "ceiling":
            out[phase] = measure(case, itertools.repeat(synthetic), args.steps, sampler, reporter.live)
            continue
        prepare_cache(phase, train_bin, can_drop)
        loader = make_loader(cfg, tokenizer)
        it = cycle(loader)
        t0 = time.perf_counter()
        first = next(it)
        startup = time.perf_counter() - t0
        out[phase] = measure(case, itertools.chain([first], it), args.steps, sampler, reporter.live)
        out[phase]["startup_s"] = startup
        del it, loader
        gc.collect()
    out["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    return out


class Reporter:
    def __init__(self, enabled: bool, config: Config, gpu: str, run_name: str | None):
        self.run = None
        self.step = 0
        self.phase = "ceiling"
        self.micro = 0
        if not enabled:
            return
        try:
            import wandb

            self.wandb = wandb
            safe = config.model_dump()
            safe["project"] = {"name": config.project.name, "seed": config.project.seed}
            for key in ("train_files", "val_files", "cache_dir"):
                safe["data"].pop(key, None)
            self.run = wandb.init(
                project=config.logging.wandb_project,
                name=run_name or f"bench-{config.diffusion.kind}-{gpu}",
                job_type="benchmark",
                config={**safe, "gpu": gpu, "torch": torch.__version__},
            )
        except Exception as exc:
            print(f"[bench] wandb disabled: {exc}")

    def set_phase(self, phase: str, micro: int) -> None:
        self.phase, self.micro = phase, micro

    def live(self, rec: dict) -> None:
        if self.run is None:
            return
        payload = {
            "live/micro_batch": self.micro,
            "live/phase": PHASES.index(self.phase),
            "live/tokens_per_s": rec["tokens_per_s"],
            "live/step_s": rec["step_s"],
            "live/data_wait_ms": rec["wait_ms"],
        }
        if not math.isnan(rec["gpu_util"]):
            payload["live/gpu_util"] = rec["gpu_util"]
        self.wandb.log(payload, step=self.step)
        self.step += 1

    def finish(self, results: list[dict], best: dict | None, loader: dict) -> None:
        if self.run is None:
            return
        wandb = self.wandb
        done = [r for r in results if "ceiling" in r]
        columns = ["micro_batch", "grad_accum", "effective_batch", "peak_gb"]
        for phase in PHASES:
            columns += [f"{phase}_tokens_per_s", f"{phase}_gpu_util", f"{phase}_data_wait_pct"]
        table = wandb.Table(columns=columns)
        for r in done:
            row = [r["micro"], r["accum"], r["effective"], r["peak_gb"]]
            for phase in PHASES:
                p = r.get(phase)
                row += [p["tokens_per_s"], p["gpu_util"], p["wait_pct"]] if p else [None, None, None]
            table.add_data(*row)
        log: dict = {"summary/table": table}
        sizes = [r["micro"] for r in done]
        if sizes:
            for metric, title in (("tokens_per_s", "tokens/s vs micro-batch"), ("gpu_util", "GPU utilisation % vs micro-batch")):
                ys = [[r[p][metric] for r in done if p in r] for p in PHASES if all(p in r for r in done)]
                keys = [p for p in PHASES if all(p in r for r in done)]
                if ys:
                    log[f"summary/{metric}"] = wandb.plot.line_series(xs=sizes, ys=ys, keys=keys, title=title, xname="micro batch size")
            log["summary/peak_gb"] = wandb.plot.bar(
                wandb.Table(data=[[str(r["micro"]), r["peak_gb"]] for r in done], columns=["micro_batch", "peak_gb"]),
                "micro_batch", "peak_gb", title="peak GPU memory (GB)",
            )
            for phase in PHASES:
                runs = [r for r in done if phase in r]
                if not runs:
                    continue
                steps = list(range(len(runs[0][phase]["records"])))
                for metric, title in (("tokens_per_s", "tokens/s per step"), ("gpu_util", "GPU util % per step"), ("wait_ms", "data wait ms per step")):
                    ys = [[0.0 if math.isnan(x[metric]) else x[metric] for x in r[phase]["records"]] for r in runs]
                    log[f"curves_{phase}/{metric}"] = wandb.plot.line_series(
                        xs=steps, ys=ys, keys=[f"micro {r['micro']}" for r in runs], title=f"{title} ({phase})", xname="step",
                    )
        wandb.log(log, step=self.step)
        for key, value in loader.items():
            wandb.summary[f"loader/{key}"] = value
        if best:
            wandb.summary["best/micro_batch_size"] = best["micro"]
            wandb.summary["best/grad_accum_steps"] = best["accum"]
            wandb.summary["best/tokens_per_s"] = best["measured"]["tokens_per_s"]
        wandb.finish()


def fmt_util(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{value:5.1f}%"


def verdict(r: dict, total_gb: float, phases: tuple[str, ...]) -> tuple[str, str]:
    if r["peak_gb"] > MEM_LIMIT * total_gb:
        return "too tight", "memory above 90%, risk of OOM mid-run"
    real = [p for p in ("cold", "warm") if p in phases]
    if "ceiling" in phases and real:
        worst = min(100 * r[p]["tokens_per_s"] / r["ceiling"]["tokens_per_s"] for p in real)
        if worst < DATA_BOUND_BELOW:
            return "data-bound", f"only {worst:.0f}% of the GPU-only speed"
    return "OK", "fits and the GPU is not starved"


LINE = "=" * 100


def print_loader(loader: dict) -> None:
    line = LINE
    print(f"\n{line}\n 1. DATA LOADER (no GPU involved)\n{line}")
    print(f" file {loader['file_gb']:.2f} GB | {loader['windows']:,} windows of {loader['block_size']} tokens | workers={loader['workers']}")
    if "cold" in loader:
        print(f" cold cache : {loader['cold']:>10,.0f} samples/s   (first batch {loader['cold_first_s']:.2f}s)")
    else:
        print(" cold cache : not measurable here (page cache cannot be dropped on this OS)")
    print(f" warm cache : {loader['warm']:>10,.0f} samples/s   (first batch {loader['warm_first_s']:.2f}s)")


def print_report(results, total_gb, loader, phases, can_drop, util_err) -> dict | None:
    line = LINE
    print_loader(loader)
    done = [r for r in results if "ceiling" in r]
    print(f"\n{line}\n 2. GPU SPEED AND MEMORY (synthetic batch already on the GPU = the best the GPU can do)\n{line}")
    print(f" {'micro':>5} {'accum':>5} {'eff.':>5} {'GPU memory':>18} {'tokens/s':>10} {'GPU util':>9}  fit")
    for r in results:
        if "ceiling" not in r:
            print(f" {r['micro']:>5} {r['accum']:>5} {r['effective']:>5} {'OOM':>18}")
            continue
        mem = f"{r['peak_gb']:.1f} GB ({100 * r['peak_gb'] / total_gb:.0f}%)"
        fit = "ok" if r["peak_gb"] <= MEM_LIMIT * total_gb else "too tight"
        print(f" {r['micro']:>5} {r['accum']:>5} {r['effective']:>5} {mem:>18} {r['ceiling']['tokens_per_s']:>10,.0f} {fmt_util(r['ceiling']['gpu_util']):>9}  {fit}")

    real = [p for p in ("cold", "warm") if p in phases]
    if real:
        print(f"\n{line}\n 3. REAL TRAINING STEPS WITH THE DATA LOADER (is the GPU kept fed?)\n{line}")
        head = f" {'micro':>5}"
        for p in real:
            head += f" | {p + ' tok/s':>11} {'% of max':>8} {'GPU util':>9} {'data wait':>9}"
        print(head + " | verdict")
        for r in done:
            row = f" {r['micro']:>5}"
            for p in real:
                m = r[p]
                pct = 100 * m["tokens_per_s"] / r["ceiling"]["tokens_per_s"]
                row += f" | {m['tokens_per_s']:>11,.0f} {pct:>7.0f}% {fmt_util(m['gpu_util']):>9} {m['wait_pct']:>8.2f}%"
            name, why = verdict(r, total_gb, phases)
            print(f"{row} | {name}: {why}")
        if not can_drop:
            print(" note: page cache could not be dropped on this OS, so 'cold' rows are really warm")
        if util_err:
            print(f" note: GPU utilisation sampling stopped ({util_err}), showing n/a")

    candidates = [r for r in done if verdict(r, total_gb, phases)[0] == "OK"]
    print(f"\n{line}\n 4. RECOMMENDATION\n{line}")
    if not candidates:
        print(" No batch size was both memory-safe and fully fed. Raise data.num_workers or lower micro_batch_size.")
        return None
    key = "cold" if "cold" in phases else ("warm" if "warm" in phases else "ceiling")
    best = max(candidates, key=lambda r: r[key]["tokens_per_s"])
    best = {"micro": best["micro"], "accum": best["accum"], "effective": best["effective"], "measured": best[key]}
    print(f" training.micro_batch_size = {best['micro']}")
    print(f" training.grad_accum_steps = {best['accum']}   (effective batch {best['effective']})")
    print(f" expected {best['measured']['tokens_per_s']:,.0f} tokens/s | GPU util {fmt_util(best['measured']['gpu_util']).strip()} | data wait {best['measured']['wait_pct']:.2f}% of step time")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Find the best micro-batch size and check the data loader keeps the GPU fed")
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--loader-batches", type=int, default=300)
    parser.add_argument("--cache", choices=["cold", "warm", "both"], default="both")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("overrides", nargs="*", help="section.key=value config overrides")
    args = parser.parse_args()

    config = Config.load(args.config, args.overrides)
    configure_backends()
    seed_everything(config.project.seed)
    device = get_device()
    tokenizer = build_tokenizer(config)
    vocab = Vocab.from_tokenizer(tokenizer)
    target = config.training.micro_batch_size * config.training.grad_accum_steps

    paths = prepare_data(config.data, tokenizer)
    train_bin = paths["train"]
    meta = json.loads(train_bin.with_suffix(".json").read_text())
    probe = make_loader(config, tokenizer)
    windows = len(probe.dataset)
    del probe
    can_drop = drop_page_cache(train_bin)

    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"[bench] {gpu} | kind={config.diffusion.kind} | block_size={config.data.block_size} | target effective batch={target} | cache={args.cache}")

    loader = {
        "file_gb": os.path.getsize(train_bin) / 2**30,
        "tokens": meta["tokens"],
        "windows": windows,
        "block_size": config.data.block_size,
        "workers": config.data.num_workers,
    }
    if args.cache in ("cold", "both") and can_drop:
        drop_page_cache(train_bin)
        loader["cold"], loader["cold_first_s"] = bench_loader(config, tokenizer, args.loader_batches)
    warm_page_cache(train_bin)
    loader["warm"], loader["warm_first_s"] = bench_loader(config, tokenizer, args.loader_batches)

    if device.type != "cuda":
        print_loader(loader)
        print("[bench] no CUDA device: GPU benchmark skipped")
        return

    phases = ("ceiling",) + {"cold": ("cold",), "warm": ("warm",), "both": ("cold", "warm")}[args.cache]
    total_gb = torch.cuda.get_device_properties(device).total_memory / 2**30
    use_compile = config.training.compile and not args.no_compile and importlib.util.find_spec("triton") is not None
    print(f"[bench] GPU memory {total_gb:.1f} GB | torch.compile={use_compile} | warmup={args.warmup} steps={args.steps} per phase | sweeping {sorted(args.batch_sizes)}")

    use_wandb = config.logging.wandb if args.wandb is None else args.wandb
    reporter = Reporter(use_wandb, config, gpu, args.run_name)
    sampler = GpuSampler(device)
    sampler.start()
    results: list[dict] = []
    try:
        for micro in sorted(args.batch_sizes):
            accum = max(1, round(target / micro))
            print(f"[bench] micro_batch={micro} x accum={accum} ...", flush=True)
            try:
                results.append(bench_case(config, tokenizer, vocab, device, micro, accum, args, use_compile, train_bin, can_drop, phases, sampler, reporter))
            except torch.OutOfMemoryError:
                results.append({"micro": micro, "accum": accum, "effective": micro * accum})
                gc.collect()
                torch.cuda.empty_cache()
                break
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        sampler.stop()

    best = print_report(results, total_gb, loader, phases, can_drop, sampler.error or (None if sampler.available else "NVML unavailable"))
    print(f"[bench] gpu util samples collected: {len(sampler.samples)}")

    out = Path(args.out) if args.out else Path(config.project.output_dir) / "benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    slim = [{k: ({m: v for m, v in val.items() if m != "records"} if isinstance(val, dict) else val) for k, val in r.items()} for r in results]
    out.write_text(json.dumps({"gpu": gpu, "loader": loader, "results": slim, "best": best and {**{k: v for k, v in best.items() if k != "measured"}, "measured": {k: v for k, v in best["measured"].items() if k != "records"}}}, indent=2, default=float))
    print(f"\n[bench] results saved to {out}")
    reporter.finish(results, best, loader)


if __name__ == "__main__":
    main()
