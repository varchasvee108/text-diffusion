import json

import numpy as np
import pytest
import torch

from core.config import Config, DataConfig, DiffusionConfig, ModelConfig
from core.vocab import Vocab
from data.dataloader import TokenWindowDataset, document_windows
from data.prepare import prepare_data
from diffusion import FlowMatching, build_diffusion
from model.model import DiffusionTransformer

VOCAB = Vocab(size=100, mask_id=100, eos_id=99, padded_size=128)


class CharTokenizer:
    eos_token_id = 0

    def __len__(self):
        return 256

    def __call__(self, texts, add_special_tokens=False, verbose=False):
        return {"input_ids": [[min(255, max(1, ord(c))) for c in t] for t in texts]}


def tiny_model(kind: str) -> DiffusionTransformer:
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4)
    return DiffusionTransformer(cfg, VOCAB.padded_size, max_len=32, embed_dim=16 if kind == "flow" else None)


@pytest.mark.parametrize("kind", ["flow", "masked"])
def test_loss_backward_and_sample(kind):
    torch.manual_seed(0)
    model = tiny_model(kind)
    diffusion = build_diffusion(DiffusionConfig(kind=kind, embed_dim=16), VOCAB)
    x = torch.randint(0, VOCAB.size, (4, 32))
    loss, metrics = diffusion.loss(model, x)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in metrics.values())
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    model.eval()
    prefix = torch.tensor([1, 2, 3])
    out = diffusion.sample(model, batch_size=2, length=32, steps=8, prefix=prefix, record=True)
    assert out.tokens.shape == (2, 32)
    assert (out.tokens < VOCAB.size).all()
    assert (out.tokens[:, :3] == prefix).all()
    assert len(out.trajectory) > 1


def test_flow_time_shift_and_path():
    fm = FlowMatching(VOCAB, t_eps=1e-3, time_shift=3.0)
    u = torch.tensor([0.0, 0.5, 1.0])
    assert torch.allclose(fm.shift(u), torch.tensor([0.0, 0.25, 1.0]))
    t = fm.sample_t(1000, torch.device("cpu"), torch.Generator().manual_seed(0))
    assert t.min() >= 0 and t.max() <= 1 - 1e-3
    assert t.median() < 0.4
    x0, x1 = torch.zeros(2, 3, 4), torch.ones(2, 3, 4)
    xt = fm.interpolate(x0, x1, torch.tensor([0.0, 1.0]))
    assert (xt[0] == 0).all() and (xt[1] == 1).all()


def test_flow_learns_to_memorise():
    torch.manual_seed(0)
    model = tiny_model("flow")
    diffusion = build_diffusion(DiffusionConfig(kind="flow", embed_dim=16, time_shift=1.0), VOCAB)
    x = torch.randint(0, VOCAB.size, (1, 32)).repeat(8, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        loss, _ = diffusion.loss(model, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.5 * first
    model.eval()
    out = diffusion.sample(model, batch_size=2, length=32, steps=20)
    assert (out.tokens == x[:2]).float().mean() > 0.8


def test_masked_eval_loss_is_deterministic_with_generator():
    model = tiny_model("masked").eval()
    diffusion = build_diffusion(DiffusionConfig(kind="masked"), VOCAB)
    x = torch.randint(0, VOCAB.size, (4, 32))
    a = diffusion.loss(model, x, generator=torch.Generator().manual_seed(1))[0]
    b = diffusion.loss(model, x, generator=torch.Generator().manual_seed(1))[0]
    assert torch.allclose(a, b)


def test_ancestral_sampler_unmasks_everything():
    model = tiny_model("masked").eval()
    diffusion = build_diffusion(DiffusionConfig(kind="masked"), VOCAB)
    out = diffusion.sample(model, batch_size=3, length=32, steps=5, sampler="ancestral")
    assert (out.tokens != VOCAB.mask_id).all()


def test_sampler_defaults_and_validation():
    assert DiffusionConfig(kind="flow").sampler == "euler"
    assert DiffusionConfig(kind="masked").sampler == "confidence"
    with pytest.raises(Exception):
        DiffusionConfig(kind="flow", sampler="confidence")


def _write_bin(tmp_path, docs):
    flat = np.array([t for d in docs for t in d], dtype=np.uint16)
    bin_path = tmp_path / "train.bin"
    flat.tofile(bin_path)
    np.save(tmp_path / "train_docs.npy", np.cumsum([0] + [len(d) for d in docs[:-1]]).astype(np.int64))
    bin_path.with_suffix(".json").write_text(json.dumps({"tokens": len(flat), "dtype": "uint16"}))
    return bin_path


def test_document_windows_are_eos_padded(tmp_path):
    bin_path = _write_bin(tmp_path, [[1, 2, 3, 99], [4, 5, 99], [6, 7, 8, 9, 10, 99]])
    ds = TokenWindowDataset(bin_path, block_size=8, packing=False, eos_id=99)
    assert len(ds) == 3
    assert ds[0].tolist() == [1, 2, 3, 99, 99, 99, 99, 99]
    assert ds[2].tolist() == [6, 7, 8, 9, 10, 99, 99, 99]
    packed = TokenWindowDataset(bin_path, block_size=4, packing=True, eos_id=99)
    assert packed[1].tolist() == [4, 5, 99, 6]


def test_long_documents_are_chunked(tmp_path):
    bin_path = _write_bin(tmp_path, [[1, 2, 99], list(range(10, 19)) + [99]])
    ds = TokenWindowDataset(bin_path, block_size=4, packing=False, eos_id=99)
    assert [ds[i].tolist() for i in range(len(ds))] == [
        [1, 2, 99, 99],
        [10, 11, 12, 13],
        [14, 15, 16, 17],
        [18, 99, 99, 99],
    ]
    starts = document_windows(np.array([0, 300]), 1000, 256)
    assert starts.tolist() == [0, 256, 300, 556, 812]


@pytest.mark.parametrize("fmt", ["txt", "jsonl", "csv"])
def test_prepare_local_files(tmp_path, fmt):
    docs = ["the cat sat on the mat", "a dog ran far away", "birds can fly high", "fish swim deep", "end of story"]
    if fmt == "txt":
        (tmp_path / "a.txt").write_text("\n\n".join(docs[:3]) + "\n", encoding="utf-8")
        (tmp_path / "b.txt").write_text("\n\n".join(docs[3:]) + "\n", encoding="utf-8")
        pattern = str(tmp_path / "*.txt")
    elif fmt == "jsonl":
        (tmp_path / "d.jsonl").write_text("\n".join(json.dumps({"body": d}) for d in docs), encoding="utf-8")
        pattern = str(tmp_path / "d.jsonl")
    else:
        (tmp_path / "d.csv").write_text("body\n" + "\n".join(docs), encoding="utf-8")
        pattern = str(tmp_path / "d.csv")

    cfg = DataConfig(
        train_files=pattern,
        text_field="body",
        sample_by="paragraph",
        val_fraction=0.2,
        tokenizer="char",
        cache_dir=str(tmp_path / "cache"),
        block_size=16,
    )
    tok = CharTokenizer()
    paths = prepare_data(cfg, tok)
    metas = {s: json.loads(p.with_suffix(".json").read_text()) for s, p in paths.items()}
    assert metas["train"]["docs"] + metas["val"]["docs"] == len(docs)
    assert metas["val"]["docs"] == 1
    assert metas["train"]["tokens"] + metas["val"]["tokens"] == sum(len(d) + 1 for d in docs)

    ds = TokenWindowDataset(paths["train"], block_size=16, packing=False, eos_id=0)
    assert all(ds[i].shape == (16,) for i in range(len(ds)))
    assert prepare_data(cfg, tok) == paths


def test_prepare_text_with_separator(tmp_path):
    (tmp_path / "s.txt").write_text("one story\n\nstill one<|endoftext|>\ntwo<|endoftext|>three\n", encoding="utf-8")
    cfg = DataConfig(train_files=str(tmp_path / "s.txt"), separator="<|endoftext|>", tokenizer="char",
                     cache_dir=str(tmp_path / "cache"), val_fraction=0.3, block_size=32)
    paths = prepare_data(cfg, CharTokenizer())
    metas = [json.loads(p.with_suffix(".json").read_text()) for p in paths.values()]
    assert sum(m["docs"] for m in metas) == 3


def test_prepare_requires_matching_files(tmp_path):
    cfg = DataConfig(train_files=str(tmp_path / "missing*.txt"), cache_dir=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        prepare_data(cfg, CharTokenizer())


def test_config_overrides():
    cfg = Config.load(
        "config/config.toml",
        ["training.micro_batch_size=7", "diffusion.kind=masked", "diffusion.sampler=ancestral", "data.train_files=data/raw/x.txt"],
    )
    assert cfg.training.micro_batch_size == 7
    assert cfg.diffusion.kind == "masked"
    assert cfg.data.train_files == ["data/raw/x.txt"]
    assert cfg.data.is_local
    with pytest.raises(Exception):
        Config.load("config/config.toml", ["model.not_a_field=1"])


@pytest.mark.parametrize("path", ["config/config.toml", "config/small.toml", "config/masked.toml", "config/text.toml"])
def test_shipped_configs_load(path):
    Config.load(path)


def test_visualize_helpers(tmp_path):
    from scripts.visualize import parse_setting, read_sample_files, repeated_ngram_rate, reveal_steps

    assert repeated_ngram_rate("a b c d e f") == 0.0
    assert repeated_ngram_rate("a b c d a b c d a b c d") > 0.5
    traj = [torch.tensor([[9, 9, 9]]), torch.tensor([[9, 4, 9]]), torch.tensor([[5, 4, 9]]), torch.tensor([[5, 4, 6]])]
    assert reveal_steps(traj, mask_id=9).tolist() == [[2, 1, 3]]
    s = parse_setting("confidence:0.8:0.9:0")
    assert (s["sampler"], s["temperature"], s["top_p"], s["block_length"]) == ("confidence", 0.8, 0.9, 0)
    assert parse_setting("ancestral")["block_length"] == 0
    (tmp_path / "step_0005000.md").write_text("# Samples @ step 5000\n\nOne two\nthree.\n\nNext.\n\n---\n\nother\n")
    assert read_sample_files([tmp_path]) == {5000: ["One two three.", "Next."]}
