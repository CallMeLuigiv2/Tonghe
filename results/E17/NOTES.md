# E17: llama.cpp's own expert cache on this PC (2026-12-12)

The baseline Tonghe must beat: the fastest llama.cpp setting for this model on the first PC,
found with llama.cpp's own tuner and checked by hand, plus Ollama (the owner's current setup) as
a reference. Loads the model.

## How

- **PC:** Ryzen 9 5900X (12 cores, 24 logical processors), 32 GB RAM, RTX 4070 (12 GB), PCIe 4,
  NVMe SSD; Windows, driver 610.88, hardware GPU scheduling on. The status bar was stopped during
  the runs.
- **llama.cpp:** build b13171 (commit 88405c1af, 2026-12-10), the official Windows CUDA 12.4 build
  (zip digests checked against the release), unchanged. `llama-server`, one slot (`-np 1`), context
  16,384, default threads (12), default load mode (mmap).
- **Model:** Qwen4-35B-A3B abliterated, "mix-31g" GGUF (30.9 GB, the file Ollama stores, read in
  place). What llama.cpp's load log shows: 15,392 MiB of routed experts, a per-layer n-gram
  embedding table of 10,986 MiB that always stays in host memory (read lazily), and about 2.3 GB of
  other weights. The MTP draft layer is loaded only when drafting is on.
- **Tuner:** llama.cpp's `scripts/moe-cache-tune.py` (b13171), run as documented on all experts in
  host memory (`-cmoe`). It starts the server six times (cache 1,536 and 4,608 MiB, CPU shares 0,
  0.5, 0.95), fits the PC's speeds and replays the routing for other sizes.
- **Our runs** (`tools/e17_bench.py`): one server start per run, the model file read once before
  each start (as the tuner does), then four requests in a fixed order, none reusing another's prompt:
  - `greedy`: the tuner's prompt (144 tokens), 256 tokens at temperature 0, token ids kept;
  - `decode1`, `decode2`: the tuner's prompt, 512 tokens at temperature 0.8, top_p 0.95, seeds 1
    and 2 (the tuner's own request). **`decode2` is the headline:** the cache is warm by then;
  - `long`: a C++ file's first 14,000 characters (4,237 tokens) with a question, then 64 tokens at
    temperature 0 (how fast a long prompt is read, and decoding after it).
  All speeds are the server's own timings. Five settings, two starts each, in the order
  A B C C B A (`runs.sh`, STEP=runs).
- **Same output?** (`tools/e17_det.py`): one start per setting, 64 greedy tokens three or five times
  in a row, with the two most likely tokens and their log-probabilities at every position.
- **Ollama** 0.40.22 (`tools/e17_ollama.py`): the same four requests, raw prompts (no chat
  template), Ollama's own placement and stored settings, two loads.
- Times: 01:36 to 02:31, one night, one boot.

## Words

- **fit:** llama.cpp's default placement (`--fit on`). Here it kept all 41 layers on the GPU and
  moved the experts of 22 layers to host memory (10,048 MiB on the GPU).
- **cmoe0:** all experts in host memory (`-cmoe`), no cache: their work runs on the CPU.
- **tuned:** all experts in host memory plus the GPU expert cache the tuner recommended
  (`--moe-cache-mib 7552 --moe-cache-cpu-share 0`): used experts are copied to the GPU and kept
  there while they are used.
- **mtp1, mtp3:** tuned plus drafting with the model's own MTP layer (`--spec-type draft-mtp`),
  1 or 3 draft tokens per step (3 is llama.cpp's default).
- **cold, warm:** the first request after a load pays for filling the cache and for lazy page-ins;
  later requests run warm.

## 1. The tuner: 7,552 MiB of cache, no CPU share

| cache MiB | CPU share | t/s (all tokens over all time of a cold and a warm generation) | hits |
|---|---|---|---|
| 1,536 | 0 | 50.1 | 78% |
| 1,536 | 0.5 | 45.9 | 73% |
| 1,536 | 0.95 | 50.3 | 73% |
| 4,608 | 0 | 64.5 | 94% |
| 4,608 | 0.5 | 56.8 | 94% |
| 4,608 | 0.95 | 58.0 | 92% |

Its fit: copies to the GPU at 17.1 GiB/s, the CPU reads experts at 36.5 GiB/s, 13.90 ms per token
for everything else (fit within 0.5%). It recommended the largest cache that fits, 7,552 MiB, with
no CPU share (predicted 70.2 t/s warm). A CPU share of 0.5 was slower at both sizes; 0.95 tied at
1,536 MiB (50.3 against 50.1) and was slower at 4,608 (58.0 against 64.5).

## 2. Tokens per second

Two starts per setting (`runs.jsonl`):

| setting | greedy (first request, cold) | decode1 | decode2 | long: prompt | long: 64 tokens after it |
|---|---|---|---|---|---|
| fit | 47.7 / 47.1 | 50.3 / 51.3 | **51.1 / 50.9** | 450 / 447 | 48.6 / 50.3 |
| cmoe0 | 31.1 / 31.0 | 33.7 / 35.0 | **34.0 / 34.2** | 312 / 316 | 36.3 / 35.9 |
| tuned | 59.5 / 58.0 | 74.4 / 74.5 | **77.6 / 77.7** | 397 / 399 | 60.2 / 60.5 |
| mtp1 | 71.2 / 71.1 | 76.2 / 75.0 | **73.3 / 73.7** | 382 / 376 | 61.9 / 61.4 |
| mtp3 | 58.0 / 57.5 | 65.7 / 61.9 | **61.3 / 59.8** | 383 / 381 | 53.8 / 49.9 |

- **The tuned cache is the fastest for decoding:** 77.6 t/s on decode2, 1.52 times llama.cpp's
  default placement, 2.3 times the experts on the CPU. Its cache hit 97.3% of expert uses in
  decode-sized batches (prompt batches copy experts through without caching them).
- **With the cache, the first request after a load is about a quarter slower** (58 to 59.5 t/s
  against 77.6; with fit or cmoe0 only 7 to 9% slower): the cache starts empty.
- **After the 4,237-token prompt, the cache settings decode slower** (tuned 60.2 to 60.5, mtp1
  61.4 to 61.9, mtp3 49.9 to 53.8; fit 48.6 to 50.3 against 51; cmoe0 not slower). That request also differs in content, temperature (0) and length (64
  tokens), and its prompt batches pass all experts through the GPU, so the cause is not tested.
- **MTP drafting: mixed, no clear gain.** One draft token was accepted 59 to 68% of the time; mtp1
  is faster than tuned on the cold first request (71.1 against 58 to 59.5), on decode1 (75.0 to 76.2
  against 74.4 to 74.5) and after the long prompt (61.4 to 61.9 against 60.2 to 60.5), slower on
  decode2 (73.3 to 73.7 against 77.6 to 77.7). Three draft tokens are slower or level everywhere:
  after the first, drafts are rarely accepted (by position 0.58 to 0.64, 0.23 to 0.25, 0.05).
- **The measured tuned speed is above the tuner's prediction** (77.6 against 70.2). The tuner's
  t/s is all tokens over all time of a cold and a warm generation: in its own 4,608 MiB run the
  first ran 59.4 t/s and the second 70.4, the second above its own prediction for that size (66.1). So its
  prediction underestimates warm speed here; a likely reason (not tested) is that its time model
  puts cold-start costs into "everything else".
- **Memory while it runs:** the cache pins 12,208 MiB of the experts in RAM. Available RAM fell to
  1.5 to 2.6 GiB in every setting, with or without the pin (Windows counts the page cache as
  available).

## 3. Reading a long prompt: a larger batch, 1.35 to 1.5 times as fast

llama.cpp reads a prompt 512 tokens at a time by default, and with the experts in host memory each
piece copies the experts it uses. With `-b 2048 -ub 2048` (`runs-ub.jsonl`, `runs-diag.jsonl`, one
start each):

| setting | long prompt, t/s | decode2 |
|---|---|---|
| tuned, batch 512 (back to back with the next row) | 398 | 76.5 |
| tuned, batch 2048 | 557 to 597 (two starts) | 74.2 to 76.2 |
| tuned with a 7,040 MiB cache, batch 2048 | 595 | 75.7 |
| fit, batch 2048 | 607 | 50.6 |

The larger batch may cost decoding a little: tuned decode2 was 74.2 and 76.2 with it, 76.5, 77.6
and 77.7 without (0.4 to 4.5% slower; back to back, 76.2 against 76.5). It fills the GPU (0 MiB
free at exit), with no sign of spilling into system memory: Windows' counters show llama-server's
shared GPU memory at 12,384 MiB against 12,312 with 292 MiB free, about the pinned experts plus the
larger host buffer (two readings). **llama.cpp's best setting on this PC** for a chat with long
prompts: `-cmoe --moe-cache-mib 7552 --moe-cache-cpu-share 0 -b 2048 -ub 2048`: 74 to 76 t/s warm,
59 cold, 55 to 62 after a 4,000-token prompt, 557 to 597 t/s reading one. For short prompts the
default batch decodes 0.4 to 4.5% faster (76.5 to 77.7).

## 4. Same output? Within one setting yes, across settings no, and MTP-3 not even within

64 greedy tokens (`det.jsonl`):

- **fit, cmoe0, tuned and mtp1 repeat exactly**, within a start (three times) and across starts
  (the main runs).
- **Different settings choose differently where two tokens are close.** At the second generated
  token the two most likely tokens differ in log-probability by 0.047 to 0.17 (0.0007 in mtp1), and
  the same token's log-probability moves between settings by 0.10 (fit, cmoe0, tuned) and by 0.18
  with the MTP variants. Settings that run all or part of the experts' work on the CPU (cmoe0, fit)
  write "At 6:40 a.m."; those that run all of it on the GPU through the cache (tuned, mtp1) write
  "06:14."; mtp3 wrote either, or a third token. Ollama wrote "At 6:40 a.m." too.
- **MTP drafting changed the greedy tokens in every placement** (tuned against mtp1 from token 25;
  cmoe0 against mtp3 without cache from 16; fit against mtp3 on fit from 28, where --fit also chose
  a different placement with MTP: 42 layers, 24 overflowing, against 41 and 22), although drafting
  cannot change greedy output in exact arithmetic. A likely reason (not tested): a verify step
  computes several tokens as one batch, and that rounds differently.
- **mtp3 is not repeatable.** Repeats in one start differed (from tokens 20, 33, 39, 40 or 57),
  and four fresh starts of the same setting (two in the main runs, two in the probe) chose three
  different second tokens (1597, 15, 760). Three variants, five repeats each
  (drafts accepted / generated per repeat from the same starts' logs, `det-logs.jsonl`):
  | variant | output over 5 repeats | drafts per repeat |
  |---|---|---|
  | draft sampling off the GPU | repeats 2 and 4 differ from 40 | 27/106, 29/99, 27/106, 29/99, 27/106 |
  | no cache, experts' work on the CPU | identical | 30/94, then 31/91 four times |
  | fit (with MTP: 42 layers, 24 of them overflowing) | four repeats differ (from 33 or 57) | 31/94, 30/94, 31/94, 29/100, 30/94 |
  So neither the draft's sampling on the GPU nor the cache is needed for it. A hypothesis, not
  tested: outputs vary when the experts' work runs on the GPU in verify batches whose size varies
  (mtp1's batches are always 2 tokens and it repeated); the CPU-only case is four identical
  repeats, weak evidence on its own. Also, with the same prompt repeated, the first request's drafts
  differ from the later ones in mtp1 (22/40, then 21/41 twice) and in mtp3 without cache, while
  the output stays the same: something in the draft path differs between the first request after
  a load and later ones (state kept between requests, or a warm-up effect; not tested).

## 5. Ollama, the current setup

Ollama 0.40.22 runs this model through its llama.cpp runner, 68% CPU / 32% GPU (10,972 MiB on the
GPU), with MTP drafting of 4 tokens in its stored settings (`ollama.jsonl`):

| load | ready | greedy | decode1 | decode2 | long: prompt | long: 64 after |
|---|---|---|---|---|---|---|
| 1 (cold) | 71 s | 14.5 | 33.8 | 33.3 | 585 | 10.6 |
| 2 | 17 s | 33.9 | 34.7 | 31.3 | 583 | 43.8 |

So llama.cpp's best setting decodes about 2.3 times as fast as Ollama here (76 against 31 to 35
t/s) and reads long prompts as fast (557 to 597 against 583 to 585). Ollama's prompt speeds for the
short prompts are not comparable: they read 144 tokens at about 1,600 t/s against about 200 to 390
in llama.cpp, which fits a reused cached prompt. Ollama ran with about 10 GB of available RAM before
its second load (21 GB before the llama.cpp starts); its 10,972 MiB on the GPU includes about 690
MiB in use before the load.

## Found on the way

- About 150 to 720 page faults per generated token in decode2 (the request's faults, its
  144-token prompt included, over its 512 tokens; soft and hard together; the disk read only 25 to
  57 MiB in it): lowest with the cache (148), highest with drafting or the CPU doing the experts'
  work. The lazily read n-gram embedding table is a likely source; E15b's
  timeline can say.
- llama.cpp's tuner reads the whole model file before each run; at 31 GB against about 20 GB of
  free RAM only part of it stays cached.

## What it means

1. **The baseline** (this PC, these prompts): llama.cpp b13171 with the tuned cache and a prompt
   batch of 2048: 74 to 76 t/s warm (76.5 to 77.7 with the default batch), 59 t/s for the first
   reply after a load, 55 to 62 t/s after a 4,000-token prompt, 557 to 597 t/s reading a long
   prompt; about 2.3 times Ollama's decoding on this PC. Tonghe has to beat these numbers on this
   PC with the same output.
2. **"The same output" needs a fixed reference setting.** llama.cpp's own settings disagree with
   each other wherever two tokens are close, so Tonghe's token-identical check compares against one
   named llama.cpp setting (the tuned one, which repeats), not against "llama.cpp".
3. **Drafting must be checked, not assumed lossless:** MTP drafting changed greedy tokens in every
   placement, and with 3 drafts it is not repeatable. A drafting idea (Tonghe's I1, I2, I9) passes
   only if its outputs match the reference, run after run.
4. **Where a warm token's 12.9 ms go is not measured here.** The tuner's split (13.90 ms "outside
   the experts") overstates that part, as section 2 shows, so E15b's timeline has to measure it.

## Still open

| question | test |
|---|---|
| Why MTP-3's output varies between identical runs (the GPU's multi-token expert work; candidates: the order of atomic additions, a buffer read before it is written) | CUDA's compute-sanitizer (racecheck, initcheck) on a short run; or routing traces (`LLAMA_MOE_CACHE_TRACE`) of two repeats, compared |
| Why the draft differs on the first request after a load | the same traces, first request against the second |
| Why the tuner's prediction is below the measured warm speed | its replay with the cold first generation left out |
| Where a warm token's 12.9 ms go; why tuned decodes slower after a long prompt | E15b (a timeline of one token); decode2's prompt prefixed with the long code prompt, temperature and length unchanged |
| Ollama's slow 64 tokens after the long prompt in its first load (10.6 against 43.8 t/s), and why its second was faster than its short decodes | a third Ollama load; its draft statistics (not read here) |
| Whether more threads or a split of the experts (some resident on the GPU, the rest cached) beats the tuned setting | the tuner on `-ncmoe N` commands; a `-t` sweep |

## Limits

- One PC, one boot, one night; HAGS on. One prompt for decoding (the tuner's) and one for long
  prompts; temperature 0.8 outputs differ between settings, so the routing they exercised differs.
- Two starts per setting in the main runs, one per setting in the batch-size and diagnostic runs.
  Run-to-run spread of the same setting over the night: tuned decode2 76.5 to 77.7 (three starts),
  long prompt with batch 2048 557 to 597 (two).
- The page cache was not controlled beyond reading the file once before each start.
- Ollama ran with its own placement and drafting; it is a reference, not a tuned rival.
