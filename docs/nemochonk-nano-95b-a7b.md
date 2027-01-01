# NemoChonk-Nano-95B-A7B

Mistral's NemoChonk-Nano-95B-A7B is a 100.2B multimodal mixture-of-experts model (95.2B text MoE with 6.7B active parameters per token, a 1-layer sequential MTP speculation head, and a 30-layer Pixtral vision tower). TandemEngine serves it across up to 8 concurrent 1,048,576-token (1M) lanes with paged KV pooling on one NVIDIA DGX Spark (GB10, 128 GB unified memory) through three public EXL3 packs: two standalone ALL-EXL3 packs that need no separate 60 GB base download, and one 3.27 GB EXL3 quality overlay over the official MXFP4 base checkpoint.

## Architecture

| part | NemoChonk-Nano-95B-A7B |
|-|-|
| backbone | 40 hybrid decoder layers on 3-stream wide residuals (`ResidualWide`) |
| mixers | 32 Gated Delta-Product (GDP-3 rank-3 Householder) linear-attention layers + 8 sparse MQA layers with DSA top-2,048 indexer and FP8 group-128 KV cache |
| MLP | 4 dense non-gated clamped-ReLU2 layers + 28 dual-input shortcut latent MoE layers (512 routed experts, top-10 active, plus 1 shared dense expert) + 8 mixer-only layers |
| state a token | 5,280 bytes (4,224 B FP8 group-128 KV + 1,056 B DSA indexer keys across the 8 sparse MQA layers); GDP-3 linear state is constant per lane |
| context | 1,048,576 tokens (1M) in the checkpoint; shipped DGX Spark profiles default to the full 1,048,576-token window across 8 lanes with `QSE_KV_POOL=on` |
| speculation | native 1-layer sequential MTP head paired with a 49,152-vocabulary NVFP4 draft head and lookup drafter (`W=3` solo, `W=2` at 2 to 8 lanes) |
| tool calling | `bracket_args` (`[TOOL_CALLS]{fn}([CALL_ID]{id})?[ARGS]{json}`), supporting single, parallel, and streaming calls |
| images | 30-layer Pixtral vision tower + 2×2 patch merger (`engine/models/nemochonk/vision.py`) running in IEEE FP32 with TF32 off |

All shared engine additions live under `engine/methods/` and `tools/` without family-specific forks: `ResidualWide`, `MixGDP`, `IndexDSA`, `AttnSparseMQA`, `SequentialMTPHead`, `MXFP4MoEBank`, `Relu2Bank` with 1-CTA counting-sort grouping, split-V `dense_keyed_draws`, scalar-arg `Ptr8` multi-lane DSA/MQA kernels, and `bracket_args` tool-call parsing.

### Packed KV formats for the sparse MQA layers

`NEMOCHONK_SMQA_KV` (or `TANDEM_ENGINE_NEMOCHONK_SMQA_KV`) picks how the eight sparse MQA layers
keep their K/V rows; `NEMOCHONK_DSA_KV` picks how the DSA indexer keeps its own keys.

| knob | value | bytes a token (8 layers) | what |
|-|-|-|-|
| `NEMOCHONK_SMQA_KV` | `fp8` (default) | 4,224 | FP8 E4M3 per 128-group with fp32 scales |
| | `bf16` | 8,192 | exact; the draft head's format |
| | `phase2` | 1,056 | PhaseAttn-style: carrier subtraction, water-filling weights, randomized Hadamard, 2-bit 4-D Gaussian codebook, one fp16 scale a row |
| | `phase15` | 800 | the same with a 1.5-bit codebook |
| `NEMOCHONK_SMQA_KV_GAIN` | unset (default) | 0 | multiplies the logits on packed rows by 1 / the codebook's shrinkage (1.1099 for `phase2`, 1.2291 for `phase15`); unset means `auto` for a layer whose own format is `phase2` or `phase15` and off for the others; `auto`, `off` or a number applies to every layer |
| `NEMOCHONK_DSA_KV` | `fp8` (default) | 1,056 | the indexer's 128-wide keys in FP8 |
| | `phase3` | 400 | the same codec at 3 bits, the paper's threshold for the indexer |

`NEMOCHONK_SMQA_KV` may also name a format per layer: `phase15@3,7` gives layers 3 and 7 the
1.5-bit format and leaves the other sparse layers at FP8, and `phase15,phase2@22,27,32` is a mix
(every sparse layer at 1.5 bits, those three at 2 bits, 896 bytes a token). Each layer builds its
own codec and its own key gain. A value that names a layer the model does not have as a sparse MQA
layer, or that is none of these shapes, stops the engine with a message.

The phase formats follow PhaseAttn (https://github.com/jacksonjp0311-gif/phase-attn, MIT; see
NOTICE). The gauge (per-channel means and weights) is fitted on the first block of tokens of a
sequence and kept in a section of the state, so it travels with the rows through the prefix cache;
a prefill chunk reads its own rows exactly. The RoPE-unwinding step of the reference has no
counterpart here: these layers are NoPE.

The codebook shrinks the deviation from the gauge's mean, so the logits computed on packed rows come
out too small by 1 − NMSE of the codebook. `NEMOCHONK_SMQA_KV_GAIN` puts that scale back on the
packed rows only: a prefill chunk's own exact rows keep theirs, and the mean, which the decoder
adds back unscaled, is not scaled either.

Three Triton kernels serve the packed rows (`tools/k_phase_mqa.py`, `tools/k_dsa.py`):

- A prefill chunk decodes the rows its queries selected, once, in one fused kernel (gather,
  codebook lookup, row scale, Hadamard, weight and mean), and the ordinary kernel attends over them.
- Decode and verify decode the selected rows inside the attention. The kernel is split over rows
  (one program per query row and slice of 32 rows), scores the keys in their raw codebook frame
  with the query brought into that frame, accumulates the values raw and applies the value gauge
  once to the merged result. Every row is computed in the same operation order at any batch size,
  which the load-time self-check requires of a verify block.
- The indexer's scorer works the same way on packed keys for decode; a prompt chunk decodes its
  keys once into a transient FP8 buffer and scans that.

Measured on one DGX Spark (GB10) with `nemochonk-exl3-h2-mxfp4`: five passkeys planted in 255,535
and 508,517 tokens of filler, thinking off, greedy. The per-token figure is the growth of the KV
pool's peak committed bytes from the 256k run to the 512k run, over the 508,517 tokens of the 512k
run: the pool still holds the 256k run's state while the 512k one fills, so that growth is the 512k
run's own cache.

| format | 256k recall | 512k recall | KV a token | prefill 256k / 512k | decode at 256k, prose / code |
|-|-|-|-|-|-|
| `fp8` | 5/5 | 5/5 | 5.39 KB | 89.8 s / 190.7 s | 45.6 / 74.0 tok/s |
| `phase2` | 5/5 | 5/5 | 2.21 KB | 104.1 s / 233.2 s | 47.7 / 76.6 tok/s |
| `phase15` | 5/5 | 5/5 | 2.06 KB | 98.4 s / 207.0 s | 40.0 / 40.6 tok/s |
| `phase2` + `phase3` indexer | 5/5 | 5/5 | 1.49 KB | 142.9 s / 284.1 s | 35.9 / 58.6 tok/s |

With `phase2` decode runs at the FP8 path's speed and prefill costs 16–22 % more, the time spent
decoding the rows a chunk selects. The `phase15` row was measured with the decode-rows kernel and
the BF16 attention, before the decode-inside-attention kernel was added. The packed indexer is a
memory trade: 0.7 KB a token less, 20–35 % slower in this implementation.

The setup wizard offers these formats as **KV cache format** (the Methods step): FP8, BF16, the two
packed formats, and each of them with 3-bit indexer keys. Every option states its bytes a token (the
sparse layers' K and V plus the indexer keys, which the estimate then uses) and what it costs in
prefill and decode. Those costs were measured on the H2 + MXFP4 profile on one DGX Spark at 256k and
512k tokens; other models and quantisations will differ. The field belongs to this model's entry
alone, and an option may name the weight profiles it works with (`profiles`), which the wizard then
refuses with the others.

## Packs and collection

All three packs are public on Hugging Face with no token needed in [one Hugging Face collection](https://huggingface.co/collections/0xBakeer/nemochonk-nano-95b-a7b-exl3-for-tandemllm-6b255072b7c63ab4a5b0a106) (`NemoChonk-Nano-95B-A7B: EXL3 for TandemLLM`). Each standalone pack bundles the non-expert base trunk, MTP weights, 30-layer Pixtral vision tower, tokenizer, EXL3 trunk, 5-bit EXL3 output head, 48k NVFP4 draft head, and EXL3 routed experts so TandemEngine auto-detects and loads it directly from `--model`.

| profile | Hugging Face repository | packaging | GPU load / 64k peak | routed experts | mean 4-domain KL | 64k needles |
|-|-|-|-|-|-|-|
| `nemochonk-exl3-hybrid-3.14` (default) | `0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-Hybrid-3.14` | standalone ALL-EXL3 | 42.7 GB / 47.9 GB | 8 sensitive layers @ 3.5b + 20 @ 3.0b | 0.0437 | 4/4 |
| `nemochonk-exl3-3.0` | `0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-3.0` | standalone ALL-EXL3 | 41.1 GB / 46.3 GB | all 28 layers @ 3.0b | 0.0489 | 4/4 |
| `nemochonk-exl3-h2-mxfp4` | `0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-H2-MXFP4` + `mistralai/NemoChonk-Nano-95B-A7B-Preview` | 3.27 GB overlay + base | ~54.0 GB | native MXFP4 (4.25b) | 0.0182 | 4/4 |

Installing both standalone packs under `~/models` shares 35.6 GB of identical files via hard links in `ops/fetch_weights.py`.

## Benchmarks on DGX Spark GB10

Measured on one NVIDIA DGX Spark (GB10, 128 GB unified memory, 121.6 GiB usable) running live HTTP on port 8000 (`--max-len 131072 --parallel 8 --drafter mtp --vision on`, thinking on, `T=1.0`, `top_p=1.0`, `min_p=0.005`, prose 256 tokens unless noted, 627 of 627 requests with 0 errors, 35 of 35 load-time `self_check` cases bit-exact on every tier).

![NemoChonk-Nano-95B-A7B 3 EXL3 quant tiers overview](media/nemochonk-v0230-benchmarks.png)

### Decode and multi-lane concurrency

| profile | plain M=1 | verify M=32 | x1 Prose (A / B) | x1 Greedy | x1 Code | x2 | x3 | x4 Prose / Prose512 / Greedy | x8 Wall / Steady |
|-|-|-|-|-|-|-|-|-|-|
| `nemochonk-exl3-h2-mxfp4` | 48.9 tok/s | 65.6 ms | 70.8 / 69.4 | 70.5 | 78.9 | 103.3 | 125.2 | 142.2 / 138.7 / 147.7 | 180.6 / 226.1 |
| `nemochonk-exl3-hybrid-3.14` (default) | 50.9 tok/s | 43.2 ms | 72.3 / 71.4 | 77.0 | 80.2 | 107.9 | 137.3 | 151.5 / 157.6 / 160.5 | 208.4 / 247.9 |
| `nemochonk-exl3-3.0` | 51.4 tok/s | 42.7 ms | 74.9 / 78.2 | 81.4 | 78.8 | 109.9 | 137.5 (138.5 B) | 159.3 / 159.4 / 163.2 | 214.1 |

![Multi-lane decode scaling and verify latency](media/nemochonk-v0230-decode-scaling.png)

### Cold prefill and unified memory

`Relu2Bank` declares cut-invariant chunk batching (`Props(True, "R", False)`, verified 0-bit identical across `T=1..4096`), so `WindowJointServing` (`window=4`) processes 4,096 tokens per expert pass and holds 98.5 % of peak prefill throughput out to 65,536 tokens. Sequential `readinto` with `POSIX_FADV_SEQUENTIAL` and `POSIX_FADV_DONTNEED` replaces CPU `mmap` on unified memory, dropping cold 32 to 33 GiB expert load time from 214.8 s down to 13.7 to 17.1 s (12.6x faster).

| profile | prefill 512 | prefill 8,192 | prefill 32,768 | prefill 65,536 | GPU load | 64k peak | free unified RAM |
|-|-|-|-|-|-|-|-|
| `nemochonk-exl3-h2-mxfp4` | 2,106 tok/s | 3,431 tok/s | 3,447 tok/s | 3,376 tok/s | ~54.0 GB | ~59.2 GB | ~62.4 GB |
| `nemochonk-exl3-hybrid-3.14` (default) | 2,027 tok/s | 2,950 tok/s | 2,995 tok/s | 2,926 tok/s | 42.7 GB | 47.9 GB | 73.7 GB |
| `nemochonk-exl3-3.0` | 2,061 tok/s | 2,982 tok/s | 3,028 tok/s | 2,971 tok/s | 41.1 GB | 46.3 GB | 75.3 GB |

![Flat 64k prefill scaling and unified memory headroom](media/nemochonk-v0230-prefill-memory.png)

### Quality vs speed and per-layer sensitivity

Hessian-calibrated per-layer output NMSE across all 28 MoE layers shows eight layers (`L03`, `L04`, `L05`, `L07`, `L10`, `L12`, `L32`, `L33`) account for the sharpest 3.0-bit quantization error. Upgrading only those 8 layers to 3.5 bits cuts per-layer NMSE by 21 % to 50 % and reduces held-out code KL by 14.8 % (`0.0628` to `0.0535`) for 1.5 GiB of extra memory.

| profile | prose KL | code KL | think KL | multi KL | prose NLL delta | code NLL delta | think NLL delta | multi NLL delta | 64k needles |
|-|-|-|-|-|-|-|-|-|-|
| `nemochonk-exl3-h2-mxfp4` | 0.0165 | 0.0222 | 0.0218 | 0.0122 | +0.0052 | +0.0069 | +0.0063 | +0.0097 | 4/4 |
| `nemochonk-exl3-hybrid-3.14` (default) | 0.0437 | 0.0535 | 0.0447 | 0.0327 | +0.0225 | +0.0346 | +0.0201 | +0.0303 | 4/4 |
| `nemochonk-exl3-3.0` | 0.0469 | 0.0628 | 0.0492 | 0.0367 | +0.0238 | +0.0352 | +0.0154 | +0.0353 | 4/4 |

![Quality vs speed Pareto and all 28 MoE layers sensitivity](media/nemochonk-v0230-quality-sensitivity.png)

## Known limits

- Shipped profiles enable the checkpoint's full 1,048,576-token (1M) window across 8 pooled lanes (`5,280 B/tok`, `5.156 GiB` per full 1M lane); needle recall checks pass at 64k across all three tiers and past 210k live, while full 1M-token prompts remain untested.
- Structured JSON-schema output (`structured`) remains `false` on the model card until full live constrained-output verification completes.
- Standard `tools/parallel_card.py` (`card-v1`) JSON logs and a full 69-scenario `tool-eval-bench` run are not populated yet; the tables above and `models/nemochonk-nano-95b-a7b/model.yaml` record the live HTTP measurements.
