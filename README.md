# Text Diffusion: Flow Matching for Language

A non-autoregressive language model. Instead of predicting the next word left to right, it
starts from pure noise and refines the **whole sequence in parallel** until text emerges.

Two generative processes share one bidirectional Diffusion Transformer backbone:

| `diffusion.kind` | Process | Training target | Sampler |
|---|---|---|---|
| `flow` (default) | Continuous flow matching in a learned, L2-normalised token-embedding space | cross-entropy on clean tokens (x1-prediction) | Euler ODE solver |
| `masked` | Discrete (masked / absorbing-state) flow matching, a.k.a. MDLM | `1/t`-weighted cross-entropy on masked tokens | confidence or ancestral |

## How flow matching works here

1. Every token `w` has a learned embedding `e_w` (normalised to norm `sqrt(embed_dim)`).
   A training sequence becomes `x1 = e[w_1..w_L]`.
2. Draw Gaussian noise `x0 ~ N(0, I)` and a time `t`; the straight (rectified-flow) path is
   `x_t = t * x1 + (1 - t) * x0`.
3. The transformer sees `x_t`, `t` and a self-conditioning estimate, and outputs token logits.
   The loss is cross-entropy against the clean tokens. The implied clean embedding
   `x1_hat = softmax(logits) @ e` defines the velocity `v = (x1_hat - x_t) / (1 - t)`.
4. Time is sampled with a shift toward the noisy end (`time_shift`, default 3), because once
   `t` is large a token is identifiable from its own embedding and the loss carries no signal.
5. Generation integrates `dx/dt = v` from `t = 0` (noise) to `t = 1` with Euler steps on the
   same shifted grid and reads off `argmax(logits)`. Prompts are held on their path
   (`x_t = t * e_prompt + (1 - t) * x0`) so the rest is generated around them.

## Project visuals

`scripts.infer` writes `outputs/denoising.gif`, showing a sequence settling from noise into
text. Below are the original (v0.1) visuals:

<img src="checkpoints/outputs/diffusion_output - Copy.gif" width="100%">

| Training Improvement | Validation Consistency |
|:---:|:---:|
| ![Training Loss](checkpoints/outputs/diffusion_train_loss.jpg) | ![Validation Loss](checkpoints/outputs/diffusion_val_loss.jpg) |

## Train on your own text

Drop files in `data/raw/` and point `config/text.toml` at them:

```toml
[data]
train_files = ["data/raw/*.txt"]
val_files = []
sample_by = "paragraph"
separator = "<|endoftext|>"
val_fraction = 0.02
```

- **Formats**: `.txt`/`.md` (plain text), `.json`/`.jsonl`, `.csv`/`.tsv`, `.parquet`. The format
  is inferred from the extension or set with `data.format`.
- **Documents in `.txt`**: `sample_by = "line" | "paragraph" | "document"`, or a custom
  `separator` string (overrides `sample_by`).
- **Structured files**: the text column is `data.text_field`.
- **Validation**: `val_files` if given, else `val_fraction` of the training documents.
- **Long documents** are split into consecutive `block_size` windows. With `packing = false`
  each window starts at a document boundary and is EOS-padded after the document ends.
- **HuggingFace datasets**: leave `train_files` empty and set `data.dataset` (and optionally
  `subset`, `train_split`, `val_split`, `text_field`).

Tokenised data is cached under `data/cache/` keyed by the data settings and the files' sizes
and timestamps, so editing a file triggers re-tokenisation automatically.

```bash
pip install -e ".[dev]"
python -m scripts.prepare_data --config config/text.toml
python -m scripts.train --config config/text.toml
python -m scripts.infer --config config/text.toml --num-samples 8
```

Any value can be overridden from the CLI as `section.key=value`:

```bash
python -m scripts.train --config config/text.toml data.train_files=data/raw/book.txt data.sample_by=document
python -m scripts.train --config config/text.toml diffusion.kind=masked diffusion.sampler=confidence
```

## Configs

| Config | Model | Data | Fits |
|---|---|---|---|
| `config/config.toml` | flow, 12 x 768 (~175M) | TinyStories | 16 GB+ (micro-batch 32 x 2) |
| `config/small.toml` | flow, 8 x 512 (~72M) | TinyStories | 6 GB (micro-batch 16 x 4) |
| `config/text.toml` | flow, 8 x 512 | your files in `data/raw/` | 6 GB |
| `config/masked.toml` | masked, 12 x 768 (~124M) | TinyStories | 16 GB+ |

The flow head predicts the full vocabulary at every position, so the `B x L x V` logits
dominate memory. Lower `training.micro_batch_size` and raise `grad_accum_steps` if you run out.

## Training and inference

- Precision is chosen automatically (`bf16` on Ampere+, `fp16` + GradScaler otherwise).
  `torch.compile` is used when Triton is available.
- Training auto-resumes from `<checkpoint_dir>/ckpt_last.pt` (`--fresh` to restart). `Ctrl+C`
  or `SIGTERM` finishes the step and saves atomically.
- Every `sample_interval` steps, samples and a denoising GIF are written to
  `<output_dir>/samples/`.
- `scripts.infer` rebuilds everything from the checkpoint (config and EMA weights are stored
  inside it). Options: `--prompt`, `--steps`, `--temperature`, `--top-p`, `--length`, `--raw`.

## Visuals

`scripts.visualize` turns a finished run into dark-theme images (1080 x 1350 by default) in
`<output_dir>/visuals/`:

| Command | Output |
|---|---|
| `curves` | `training_curves.png`: train/val loss and the LR schedule from `metrics.jsonl` |
| `progress` | `progress.png`: a sample from evenly spaced checkpoints |
| `noise` | `noise_recovery.png`: exact and top-5 recovery of held-out stories at 5-95% masked |
| `order` | `order_blocks.png`, `order_global.png` (skipped if it collapses), `order_tokens.png`: which tokens get written first |
| `samplers` | `samplers.png`, `samplers.md`: repetition vs GPT-2 perplexity across sampler settings |
| `all` | everything above |

```bash
python -m scripts.visualize all --config config/masked.toml
python -m scripts.visualize samplers --config config/masked.toml --grid confidence:0.8:0.9:32 ancestral:1.0:0.95
```

It takes the same `section.key=value` overrides as `scripts.train`, plus `--size square|wide` and
`--samples-dir` for sample folders from earlier runs.

## Project structure

- `config/`: TOML configs.
- `core/`: typed config, vocab bookkeeping, factory, decoding and GIF rendering.
- `data/`: `prepare.py` (local files or HF datasets to memmapped tokens) and `dataloader.py`.
- `diffusion/`: `flow.py` (flow matching) and `masked.py` (masked diffusion).
- `model/`: Diffusion Transformer (adaLN-Zero time conditioning, RoPE, QK-norm, SwiGLU, SDPA).
- `trainer/`: training loop and EMA.
- `scripts/`: `prepare_data`, `train`, `infer`, `benchmark`, `visualize`.
- `tests/`: fast CPU tests (`make test`).
