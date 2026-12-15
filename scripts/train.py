from __future__ import annotations

import argparse
from pathlib import Path

from core.config import Config
from core.factory import build_trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a text diffusion / flow matching model")
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--resume", default=None, help="checkpoint to resume from (default: <checkpoint_dir>/ckpt_last.pt)")
    parser.add_argument("--fresh", action="store_true", help="start from scratch even if a checkpoint exists")
    parser.add_argument("overrides", nargs="*", help="section.key=value config overrides")
    args = parser.parse_args()

    config = Config.load(args.config, args.overrides)
    trainer = build_trainer(config)

    resume = None
    if not args.fresh:
        candidate = Path(args.resume) if args.resume else Path(config.project.checkpoint_dir) / "ckpt_last.pt"
        if candidate.exists():
            resume = candidate
        elif args.resume:
            raise FileNotFoundError(candidate)
    if resume is None:
        print("[train] starting fresh")
    trainer.fit(resume_from=resume)


if __name__ == "__main__":
    main()
