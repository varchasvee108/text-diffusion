from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from core.config import Config
from data.prepare import docs_path, meta_path, prepare_data


def document_windows(doc_starts: np.ndarray, n_tokens: int, block_size: int) -> np.ndarray:
    doc_lens = np.diff(np.append(doc_starts, n_tokens))
    min_tail = max(1, block_size // 32)
    n_chunks = 1 + np.maximum(0, (doc_lens - min_tail) // block_size)
    first = np.cumsum(n_chunks) - n_chunks
    offsets = np.arange(int(n_chunks.sum())) - np.repeat(first, n_chunks)
    return np.repeat(doc_starts, n_chunks) + offsets * block_size


class TokenWindowDataset(Dataset):
    def __init__(self, bin_path: str | Path, block_size: int, packing: bool, eos_id: int):
        bin_path = Path(bin_path)
        meta = json.loads(meta_path(bin_path).read_text())
        self.bin_path = str(bin_path)
        self.dtype = np.dtype(meta["dtype"])
        self.n_tokens = int(meta["tokens"])
        self.block_size = block_size
        self.packing = packing
        self.eos_id = eos_id
        if packing:
            self.starts = np.arange(0, max(self.n_tokens - block_size, 1), block_size, dtype=np.int64)
        else:
            self.starts = document_windows(np.load(docs_path(bin_path)), self.n_tokens, block_size)
        if len(self.starts) == 0:
            raise ValueError(f"No samples in {bin_path}")
        self._data: np.memmap | None = None

    def __len__(self) -> int:
        return len(self.starts)

    def _tokens(self) -> np.memmap:
        if self._data is None:
            self._data = np.memmap(self.bin_path, dtype=self.dtype, mode="r", shape=(self.n_tokens,))
        return self._data

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = int(self.starts[idx])
        window = np.asarray(self._tokens()[start : start + self.block_size], dtype=np.int64)
        if len(window) < self.block_size:
            window = np.pad(window, (0, self.block_size - len(window)), constant_values=self.eos_id)
        if not self.packing:
            eos = np.flatnonzero(window == self.eos_id)
            if len(eos):
                window[eos[0] + 1 :] = self.eos_id
        return torch.from_numpy(window)


def build_dataloaders(config: Config, tokenizer) -> tuple[DataLoader, DataLoader]:
    dcfg, tcfg = config.data, config.training
    paths = prepare_data(dcfg, tokenizer)
    loaders = []
    for split, train in (("train", True), ("val", False)):
        ds = TokenWindowDataset(paths[split], dcfg.block_size, dcfg.packing, tokenizer.eos_token_id)
        print(f"[data] {split}: {len(ds):,} windows of {dcfg.block_size} tokens")
        workers = dcfg.num_workers
        loaders.append(
            DataLoader(
                ds,
                batch_size=tcfg.micro_batch_size,
                shuffle=train,
                drop_last=train and len(ds) >= tcfg.micro_batch_size,
                num_workers=workers,
                pin_memory=torch.cuda.is_available(),
                persistent_workers=workers > 0,
                prefetch_factor=4 if workers > 0 else None,
                generator=torch.Generator().manual_seed(config.project.seed) if train else None,
            )
        )
    return loaders[0], loaders[1]
