from __future__ import annotations

import argparse

from core.config import Config
from core.factory import build_tokenizer
from data.prepare import prepare_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Tokenise a text dataset into memmapped token files")
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--force", action="store_true", help="re-tokenise even if cached")
    parser.add_argument("overrides", nargs="*", help="section.key=value config overrides")
    args = parser.parse_args()
    config = Config.load(args.config, args.overrides)
    paths = prepare_data(config.data, build_tokenizer(config), force=args.force)
    for split, path in paths.items():
        print(f"[data] {split} -> {path}")


if __name__ == "__main__":
    main()
