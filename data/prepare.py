from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from tqdm import tqdm

from core.config import DataConfig

SPLITS = ("train", "val")
SPLIT_SEED = 1234

EXTENSIONS = {
    ".txt": "text",
    ".text": "text",
    ".md": "text",
    ".json": "json",
    ".jsonl": "json",
    ".csv": "csv",
    ".tsv": "csv",
    ".parquet": "parquet",
}

_MOJIBAKE = {
    "â€™": "'", "â€˜": "'", "â€œ": '"', "â€\x9d": '"', "â€": '"',
    "â€”": " - ", "â€“": " - ", "â€¦": "...", "Ã©": "é", "Â": "",
}
_MOJI_RE = re.compile("|".join(sorted(map(re.escape, _MOJIBAKE), key=len, reverse=True)))
_WS_RE = re.compile(r"[ \t]+")


def clean_text(text: str | None, fix_mojibake: bool = False) -> str:
    if not text:
        return ""
    if fix_mojibake:
        text = _MOJI_RE.sub(lambda m: _MOJIBAKE[m.group(0)], text)
    return _WS_RE.sub(" ", text).strip()


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:80]


def expand_files(patterns: list[str]) -> list[str]:
    files: list[str] = []
    for pattern in patterns:
        matches = sorted(m for m in glob.glob(pattern, recursive=True) if Path(m).is_file())
        if not matches:
            raise FileNotFoundError(f"No files match {pattern!r}")
        files.extend(matches)
    return files


def infer_format(cfg: DataConfig, files: list[str]) -> str:
    if cfg.format:
        return cfg.format
    kinds = {EXTENSIONS.get(Path(f).suffix.lower()) for f in files}
    if None in kinds or len(kinds) != 1:
        raise ValueError(f"Cannot infer one format from {files[:5]}; set data.format to text/json/csv/parquet")
    return kinds.pop()


def cache_root(cfg: DataConfig) -> Path:
    fields = cfg.model_dump(
        include={"dataset", "subset", "train_split", "val_split", "train_files", "val_files", "format",
                 "sample_by", "separator", "text_field", "val_fraction", "fix_mojibake", "tokenizer"}
    )
    if cfg.is_local:
        files = expand_files(cfg.train_files) + expand_files(cfg.val_files)
        fields["stats"] = [(str(Path(f).resolve()), os.path.getsize(f), int(os.path.getmtime(f))) for f in files]
        name = Path(files[0]).stem
    else:
        name = f"{cfg.dataset}_{cfg.subset or 'default'}"
    digest = hashlib.sha1(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:10]
    return Path(cfg.cache_dir) / f"{_slug(name)}_{_slug(Path(cfg.tokenizer).name)}_{digest}"


def split_paths(cfg: DataConfig) -> dict[str, Path]:
    root = cache_root(cfg)
    return {split: root / f"{split}.bin" for split in SPLITS}


def docs_path(bin_path: Path) -> Path:
    return bin_path.with_name(f"{bin_path.stem}_docs.npy")


def meta_path(bin_path: Path) -> Path:
    return bin_path.with_suffix(".json")


def token_dtype(vocab_size: int):
    return np.uint16 if vocab_size < 2**16 else np.uint32


def _is_complete(bin_path: Path) -> bool:
    return bin_path.exists() and docs_path(bin_path).exists() and meta_path(bin_path).exists()


def _split_on_separator(ds, field: str, separator: str):
    def split(batch):
        return {field: [part for text in batch[field] if text for part in text.split(separator)]}

    return ds.map(split, batched=True, remove_columns=ds.column_names, desc="Splitting documents")


def load_raw_splits(cfg: DataConfig):
    from datasets import get_dataset_split_names, load_dataset

    if cfg.is_local:
        files = {"train": expand_files(cfg.train_files)}
        if cfg.val_files:
            files["validation"] = expand_files(cfg.val_files)
        fmt = infer_format(cfg, [f for group in files.values() for f in group])
        kwargs = {}
        if fmt == "text":
            kwargs["sample_by"] = "document" if cfg.separator else cfg.sample_by
        if fmt == "csv" and all(f.lower().endswith(".tsv") for group in files.values() for f in group):
            kwargs["delimiter"] = "\t"
        ds = load_dataset(fmt, data_files=files, **kwargs)
        train = ds["train"]
        val = ds["validation"] if "validation" in ds else None
        field = "text" if fmt == "text" else cfg.text_field
    else:
        names = get_dataset_split_names(cfg.dataset, cfg.subset)
        if cfg.train_split not in names:
            raise ValueError(f"Split {cfg.train_split!r} not in {cfg.dataset}; available: {names}")
        train = load_dataset(cfg.dataset, cfg.subset, split=cfg.train_split)
        val = load_dataset(cfg.dataset, cfg.subset, split=cfg.val_split) if cfg.val_split in names else None
        field = cfg.text_field

    if field not in train.column_names:
        raise ValueError(f"Column {field!r} not found; available: {train.column_names}. Set data.text_field")

    if cfg.separator:
        train = _split_on_separator(train, field, cfg.separator)
        val = _split_on_separator(val, field, cfg.separator) if val is not None else None

    if val is None:
        if len(train) < 2:
            raise ValueError("Need at least 2 documents to carve out a validation split")
        n_val = min(len(train) - 1, max(1, round(len(train) * cfg.val_fraction)))
        parts = train.train_test_split(test_size=n_val, seed=SPLIT_SEED, shuffle=True)
        train, val = parts["train"], parts["test"]
    return {"train": train, "val": val}, field


def write_split(ds, field: str, bin_path: Path, tokenizer, cfg: DataConfig) -> None:
    eos = tokenizer.eos_token_id

    def tokenize(batch):
        texts = [clean_text(t, cfg.fix_mojibake) for t in batch[field]]
        texts = [t for t in texts if t]
        ids = tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"] if texts else []
        ids = [x + [eos] for x in ids if x]
        return {"ids": ids, "len": [len(x) for x in ids]}

    tok = ds.map(
        tokenize,
        batched=True,
        remove_columns=ds.column_names,
        num_proc=max(1, min(cfg.num_proc, len(ds) // 1000)),
        desc=f"Tokenising {bin_path.stem}",
    )
    lengths = np.asarray(tok["len"], dtype=np.int64)
    if len(lengths) == 0:
        raise ValueError(f"Split {bin_path.stem!r} has no non-empty documents")
    total = int(lengths.sum())
    dtype = token_dtype(len(tokenizer))

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = bin_path.with_suffix(".bin.tmp")
    arr = np.memmap(tmp, dtype=dtype, mode="w+", shape=(total,))
    pos = 0
    for batch in tqdm(tok.iter(batch_size=10_000), total=(len(tok) + 9_999) // 10_000, desc=f"Writing {bin_path.stem}"):
        flat = np.fromiter((i for ids in batch["ids"] for i in ids), dtype=dtype)
        arr[pos : pos + len(flat)] = flat
        pos += len(flat)
    arr.flush()
    del arr
    tmp.replace(bin_path)

    starts = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64)
    np.save(docs_path(bin_path), starts)
    meta = {"tokens": total, "docs": int(len(starts)), "dtype": np.dtype(dtype).name, "eos_id": eos,
            "tokenizer": cfg.tokenizer}
    meta_path(bin_path).write_text(json.dumps(meta, indent=2))
    print(f"[data] {bin_path.stem}: {len(starts):,} docs, {total:,} tokens -> {bin_path}")


def prepare_data(cfg: DataConfig, tokenizer, force: bool = False) -> dict[str, Path]:
    paths = split_paths(cfg)
    if not force and all(_is_complete(p) for p in paths.values()):
        return paths
    raw, field = load_raw_splits(cfg)
    for split, bin_path in paths.items():
        write_split(raw[split], field, bin_path, tokenizer, cfg)
    return paths
