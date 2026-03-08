# autoresearch-m4max

Optimizing [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) for Apple Silicon — specifically the M4 Max with 128GB unified memory.

The original autoresearch lets an AI agent autonomously experiment with LLM training: it modifies code, trains for 5 minutes, checks if the result improved, keeps or discards, and repeats. Built for NVIDIA H100 GPUs. This repo tunes it for Mac.

## Why this exists

The [macOS port](https://github.com/miolini/autoresearch-macos) by [@miolini](https://github.com/miolini) made autoresearch run on Apple Silicon, but used conservative defaults to "just work." With an M4 Max and 128GB RAM, there's significant room to optimize. This repo explores that.

**Key differences from the GPU version:**
- No FlashAttention 3 — uses PyTorch SDPA with manual sliding window masking
- No `torch.compile` — MPS doesn't support it, all code runs uncompiled
- No autocast — runs float32 instead of bf16 mixed precision
- Smaller model by default — depth 4 (11.5M params) vs depth 8 (50.3M params) on GPU

## Quick start

```bash
# Install uv (if needed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync

# Download data + train tokenizer (one-time, ~2 min)
uv run prepare.py

# Run a single training experiment (~5 min)
uv run train.py
```

## Running autonomous research

Open your AI agent (Claude Code, etc.) in this repo and prompt:

```
Hi, have a look at program.md and let's kick off a new experiment!
```

The agent creates a branch, establishes a baseline, then loops indefinitely: tweak `train.py` → train 5 min → keep/discard → repeat. Each experiment takes ~6-7 min. Leave it overnight for ~70 experiments.

## Project structure

```
prepare.py      — constants, data prep, runtime utilities (do not modify)
train.py        — model, optimizer, training loop (agent modifies this)
program.md      — agent instructions
analysis.ipynb  — experiment visualization notebook
pyproject.toml  — dependencies
```

## Credits

- **[Andrej Karpathy](https://github.com/karpathy/autoresearch)** — original autoresearch concept and implementation
- **[Artem Andreenko (@miolini)](https://github.com/miolini/autoresearch-macos)** — macOS / MPS port
- **[@danpacary](https://x.com/danpacary)** — M4 Max optimization and hardware-specific tuning

## License

MIT
