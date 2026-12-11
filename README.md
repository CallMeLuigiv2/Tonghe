# Tonghe

An inference engine and server for one job: one person chatting with a big
mixture-of-experts model on one consumer GPU plus the CPU, as fast as that PC
allows, without changing the model.

**State (2026-12-11): research, no engine code yet.**

How it is built (decided 2026-12-11, details in Alexandria's `PROGRAM.md`):

- **Our own engine, not a fork** of llama.cpp: small enough to understand whole
  and to check with TLA+ and Lean.
- **Not from zero:** it reuses ggml's kernels (MIT) for the weight formats, so
  it reads the same GGUF file with the same math per operation.
- **llama.cpp, unchanged, is the reference and the baseline.** Outputs are
  compared with it; every speed claim is measured against it.
- **Lossless, in two levels:** the same tokens as llama.cpp where Tonghe runs
  ggml's kernels in ggml's order; next-token probabilities within a stated
  bound, with equal task scores, where it does not.

First model: Qwen4-35B-A3B (40 layers, 256 experts per layer with 8 active, a
shared expert, an MTP draft layer, Gated DeltaNet and full attention).

| Here | What |
|---|---|
| `docs/research/` | MoE offloading literature (R02), engines and their code (R03), routing (R08), each with its check |
| `docs/papers/` | 23 papers read from full text, one note each, each checked against the paper; `IDEAS.md` collects the lossless ideas and the rejected ones |

## Licence

MIT, see `LICENSE`. When ggml's kernels are brought in, they keep their own
MIT notice (ggml authors) next to the code.
