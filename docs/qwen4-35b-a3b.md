# Qwen4-35B-A3B

Qwen4-35B-A3B is a 35B-parameter hybrid sparse mixture-of-experts vision-language model with 3B active parameters per token. TandemEngine serves it on one NVIDIA DGX Spark (GB10, `sm_121a`) across up to 8 concurrent chats at a 262,144-token context window, paired with the 27-layer vision tower and the 5-layer causal DFlash2 block-diffusion drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`). On the default NVFP4 profile (`qwen4-35b-a3b-nvfp4`), all 8 lanes with GPU-resident FP8 PLE, FP32 ViT, and DFlash2 fit in 59.46 GiB of allocated GPU memory (60.68 GiB reserved, leaving about 53.26 GiB of free system memory, 17.0 s cold load). Cold HTTP prefill reaches 5,179 tok/s at 2k tokens (5,406 tok/s warm), 5,282 tok/s at 8k tokens, 5,148 tok/s at 32k tokens, 4,925-5,041 tok/s at 64k tokens, 4,735-4,868 tok/s at 128k tokens, and 4,294-4,361 tok/s at 248k tokens; single-stream code decode reaches 99.4 tok/s greedy (92.9 tok/s sampled), single-stream prose reaches 60.0 tok/s greedy (53.8 tok/s sampled), and 8 simultaneous prose streams reach 178.5 tok/s decode / 166.8 tok/s wall greedy (173.3 / 162.1 tok/s sampled).

## The model

| part | Qwen4-35B-A3B |
|-|-|
| layers | 40 hybrid decoder layers (`10 x [3 GDN + 1 QSA]`): 30 Gated DeltaNet layers and 10 QSA sparse-attention layers |
| residual stream | 4-stream Hyper-Connections (`hc_count` 4, `hc_lowrank` 256, grouped `(1 + w)` RMSNorm) |
| PLE | layer 1 pre-site Per-Layer N-Gram Embedding (16 n-gram heads, `row_dim` 128, ~19.07 GiB FP8 table kept GPU-resident on GB10 for full graph capture, dilated `K=4, dilation=3` causal depthwise conv) |
| linear attention (GDN) | 30 layers: 16 key heads, 32 value heads, `head_dim` 128, `K=4` depthwise conv, sigmoid output gate, FP32 recurrent state (60 MiB per lane across all 30 layers) |
| sparse attention (QSA) | 10 layers: 16 query heads, 2 KV heads (8:1 GQA), `head_dim` 256, interleaved sigmoid output gate, `(1 + w)` QK-norm, partial 64-dim RoPE / interleaved `[11, 11, 10]` 3D M-RoPE, block-4 QSA indexer with `budget` 2,048 tokens plus active tail |
| MLP | 256 routed experts per layer, top-8 per token (`intermediate_size` 512, FP32 normalized softmax router), plus 1 sigmoid-gated shared SwiGLU expert (`intermediate_size` 512) |
| KV state per token | 25,600 bytes (25 KiB) across the 10 QSA layers (`K`, `V`, raw indexer keys `ik`, and pooled block keys `pool`), plus 60 MiB fixed GDN recurrent state per lane |
| context | 262,144 native context window; 262,144 tokens per lane across 8 lanes on the shared paged KV pool in the shipped profile |
| reasoning | `<think>...</think>` blocks with native effort levels (`off`, `low`, `medium`, `high`, `xhigh`) |
| tool calls | Qwen XML format (`<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`, `--tool-format xml`) |
| drafter | 5-layer causal sliding-window DFlash2 block-diffusion drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.79 GB, `block_size` 8, `window` 2,048, `target_layer_ids` `[19, 23, 27, 31, 35]`, grouped 2-tap dynamic convs, rank-256 top-16 bilinear candidate selector) |
| vision | bundled 27-layer ViT (`patch_size` 16, `spatial_merge_size` 2, `out_hidden_size` 2,048, 333 tensors, run in FP32 with TF32 off on CUDA to avoid SM121a BF16 Conv3d/GELU NaN drift) |

*Qwen4-35B-A3B as the engine runs it (`engine/models/qwen4_moe`).*

## Profiles and quality

One verified public profile ships with TandemEngine and fetches `RadixArk/Qwen4-35B-A3B-Dflash2` (`0.79 GB`) automatically without a Hugging Face token. The loader (`engine/models/qwen4_moe/names.py`) also detects official BF16, block-128 FP8, mixed ModelOpt NVFP4 + MXFP8, and on-the-fly quantization checkpoints directly when passed via `--model`.

| profile | checkpoint | download | weights + drafter in memory | KL vs unmodified NVFP4 BF16-dense | top-1 agreement |
|-|-|-|-|-|-|
| `qwen4-35b-a3b-nvfp4` (default) | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 46.92 GB + 0.79 GB | 42.81 GiB + 1.57 GiB | 0.0208 | 96.9 % |

Quality numbers compare 96 teacher-forced assistant continuation positions across math, code, and prose on DGX Spark GB10 against the unmodified `RadixArk/Qwen4-35B-A3B-NVFP4` checkpoint with BF16 dense projections (`QWEN38_QWEN4_DENSE_FMT=bf16`, `QWEN38_QWEN4_HC_INT8=0`). Quantizing trunk dense projections and `lm_head` to per-channel FP8 (`QWEN38_QWEN4_DENSE_FMT=fp8`) while keeping the 81 Hyper-Connection mixers in native 16-bit floating point (`QWEN38_QWEN4_HC_INT8=0`) scores KL 0.02084 vs decode reference (96.88 % top-1) / 0.01645 vs chunk reference (95.83 % top-1) while lifting plain decode from 33.8 tok/s to 52.5 tok/s (+55 %). Quantizing HC mixers to int8 (`QWEN38_QWEN4_HC_INT8=1`) degraded KL by 3.5x (0.0777) and halved code DFlash2 acceptance length, so the shipped profile keeps HC mixers in 16-bit FP. Structured fidelity and long-context records sit in [`2026-12-04-long-context.json`](../models/qwen4-35b-a3b/measurements/2026-12-04-long-context.json).

## How the engine runs it

`engine/models/qwen4_moe` registers the family on TandemEngine's shared `engine/methods` runtime (`JointServing`, `Runtime`, `MixGDN`, `ImageRows`, `TapSink`, `MTPTreeDrafter`, `StairCut`) with zero edits to shared serving code, backed by model-isolated SM121a CUDA and Triton kernels (`engine/models/qwen4_moe/csrc/kernels/qwen4_sm121.cu` and `engine/models/qwen4_moe/kernels.py`).

- **Routed MoE, dense projections, and Hyper-Connections:** Routed NVFP4 experts use zero-SMEM `__ldg` SM121a hardware MMA kernels for decode/verify (`qwen4_nvfp4_moe_decode_cuda` with fused gated shared-expert reduction, reaching 95-99% of GB10 raw memcpy bandwidth across M=1..32) and FlashInfer NVFP4 grouped GEMM (`tile_n=64` for `M <= 2048`, `128` for `M > 2048`) with fused gated shared reduction for chunk prefill. Per-channel FP8 dense projections run row-invariant SM121a FP8 MMA kernels (`fp8_mma_prequant_cuda`, fused `qkv + index_qk` and `router + shared_gate`, pre-quantized activation reuse from `hc_open_mma`, and fused SiLU/gate-mul/GDN-norm FP8 output quantizers) for decode/verify (`M <= 64`) and `torch._scaled_mm` for prompt chunks (`M > 64`). Hyper-Connection mixers run native BF16 Tensor Core `qwen4_hc_down_mma` (4 warps/CTA, split-K=16) and `qwen4_hc_up_mma` on decode/verify, L2-resident 1024-row slabbed BF16 chunk opens (`hc_open_chunk_from_n`), and single-pass vectorized `qwen4_inject_norm` (in-place residual update with streaming `st_cs_u4` norm writes on chunks).
- **Fast flat prefill to 248k:** GDN prompt chunks (`M > 32`) run fused CUDA conv+gate+L2-norm (`qwen4_gdn_pre_chunk_cuda`) followed by a blocked-16x16 triangular-inversion Triton WY chunked gated delta rule (`_qwen4_gdn_intra_blocked16_kernel` + `_qwen4_gdn_scan_kernel`, `BV=64`, chained in-place `bf16x3` recurrent-state updates). Sparse QSA chunk suffixes run fused SM121a BF16 Tensor Core block scoring (`qwen4_qsa_score_prefill_cuda`, zero `[M, 8, b_new]` materialization), 2-pass radix top-512 block selection (`qwen4_qsa_topk_blocks_cuda`), and an adaptive L2-split block-4 Triton FlashAttention kernel (`_qsa_pf_blk4_split_kernel`, `NS=1,2,4,8,16` keeping each split's active KV slice <= 16 MiB inside GB10's 24 MiB L2 cache, with `DIRECT_OUT` when `NS=1`). Together these keep cold HTTP prefill above 4,735 tok/s at 128k and above 4,290 tok/s at 248k.
- **Graphed decode, verify, multi-lane joint pass, and fast commit:** Pooled QSA block keys (`pool.{li}`) are declared as a `View` (paged automatically with `kvpool` and copied verbatim by resident/disk/spill caches and `self_check` image restore). Multi-lane joint verify batches GDN (`gdn_pre_multi` + `gdn_rows_multi`), QSA (`attn_prep_multi` + `qwen4_qsa_scores_decode_cuda` + `attn_rows_multi`), and PLE (`ple_conv_multi`) through pre-allocated capture-safe entry pools (`_MultiEntPool`), paired with `_make_qwen4_fast_commit` (single batched `commit_multi` + `qsa_pool_multi`, ~0.27 ms/lane = 2.17 ms across 8 lanes). On CUDA with graphs on, load-time `self_check` passes all 35 cases across rows 1 to 32 (chains, trees, 2 lanes, image restore, plus sparse QSA border at `L=2,060`) with `first difference None`.
- **Causal DFlash2 speculation:** Five `Qwen4Tap` pre-site ops capture the 4-stream HC output at `target_layer_ids = [19, 23, 27, 31, 35]` (contracted via `hc_contract(h, 4)` mean across streams) into a graph-safe ring `TapSink`. `dflash2_head.py` runs fused SM121a dynamic-conv/RMSNorm/QK-RoPE/top-16 bilinear selector CUDA kernels, zero-copy causal sliding-window Triton GQA attention (`_qwen4_dflash2_gqa_attn_kernel`), FP8 draft projections, an NVFP4 `__ldg` draft `lm_head` (`3.0 ms` graphed `B=1`, `4.5 ms` packed `B=8`, bit-exact `0.0` max prob diff vs PyTorch), and batched single-call `m.context()` in `run_packed()`, governed by diverse-token calibrated `StairCut` prices (`ops/prices/qwen4-35b-a3b/qwen4-35b-a3b-nvfp4.dgx-spark.json`). Greedy verification matches plain decode with 0/128 diffs across math, code, and prose.
- **Tokenizer and vision:** `Qwen4TokenizerWrapper` (`engine/models/qwen4_moe/tokenizer.py`) prefers native `Qwen4Tokenizer` (falling back to `tokenizer-compat/` when `tiktoken` is absent), preserves `<think>`, `</think>`, `<tool_call>`, and `</tool_call>` under `skip_special_tokens=True`, normalizes OpenAI effort levels and JSON-string tool arguments, and strips unsupported extra kwargs before forwarding to strict `Qwen4Tokenizer.apply_chat_template`. `Qwen4ImageRows(ImageRows)` repeats vision embeddings across the 4 HC streams and stages 3D M-RoPE coordinates on chunk prefill.

## Speed

![Qwen4-35B-A3B cold HTTP prefill and 8-lane decode on one DGX Spark](media/qwen4-v0200-benchmarks.png)

### Served HTTP benchmarks (`qwen4-35b-a3b-nvfp4`)

Measured on one NVIDIA DGX Spark with `tools/parallel_card.py` against the live 8-lane server (`--max-len 262144`, `--vision on`, `--drafter mtp`, `QSE_KV_POOL=on`, `QSE_ROUND_RUNNER=1`, `QSE_RUNNER_PIPE=0`, `QSE_RUNNER_LANE_PLAIN=1`, `X-Tandem: raw`, `cache_prompt: false`, `suffix_store: off`, response cache off, thinking off, `bench/card-prompts-v1.json`, 256 output tokens, 3-run medians, 0 errors, 2026-12-04; captured on the `07f46fb5` working tree with parent commit `d5011b53` recorded in the raw JSON headers, and C8 / 128k / prose-to-code re-verified on certified commit `fb6c5b1f`). Raw JSON files: [`parallel-2026-12-04-nvfp4-greedy.json`](../models/qwen4-35b-a3b/measurements/parallel-2026-12-04-nvfp4-greedy.json), [`parallel-2026-12-04-nvfp4-sampled.json`](../models/qwen4-35b-a3b/measurements/parallel-2026-12-04-nvfp4-sampled.json), and [`2026-12-04-long-context.json`](../models/qwen4-35b-a3b/measurements/2026-12-04-long-context.json).

Cold HTTP prompt prefill (`cached=0`):

| context | prompt tokens | first token (TTFT) | prefill tok/s |
|-|-|-|-|
| 2k | 2,044 | 0.39 s *(0.38 s warm)* | 5,179 *(5,406 warm)* |
| 8k | 8,190 | 1.55 s | 5,282 |
| 32k | 32,763 | 6.36 s | 5,148 |
| 64k | 65,536 | 13.00-13.31 s | 4,925-5,041 |
| 128k | 131,072 | 26.93-27.68 s | 4,735-4,868 |
| 248k | 248,000 | 56.86-57.75 s | 4,294-4,361 |

Single-stream and concurrent `card-v1` decode (`at_once == N` verified via `/health`):

| workload | greedy (T=0.0) | sampled (T=0.7, top_k=20, top_p=0.95) |
|-|-|-|
| single stream, code | 99.4 tok/s *(peak 110.7)* | 92.9 tok/s |
| single stream, prose (`decode`) | 60.0 tok/s *(C1: 53.6)* | 53.8 tok/s *(C1: 50.9)* |
| 2 concurrent prose streams (`decode` / `wall`) | 77.9 / 75.5 tok/s | 76.4 / 74.2 tok/s |
| 4 concurrent prose streams (`decode` / `wall`) | 121.3 / 115.9 tok/s | 117.7 / 112.6 tok/s |
| 8 concurrent prose streams (`decode` / `wall`) | 178.5 / 166.8 tok/s | 173.3 / 162.1 tok/s |

Served long-context greedy decode (warm graphs, 128 output tokens):

| context | TTFT (prefill tok/s) | decode tok/s |
|-|-|-|
| 32k | 6.63 s (4,946 tok/s) | 48.1 tok/s |
| 64k | 13.28 s (4,936 tok/s) | 47.0 tok/s |
| 128k | 27.18 s (4,823 tok/s) | 44.7 tok/s |

### In-process benchmarks

Standalone benchmarks on DGX Spark GB10 (`dense_fmt=fp8`, `hc_int8=0`, DFlash2 `fp8/nvfp4`, 0/128 greedy diffs between plain decode and DFlash2):

- **Chunk prefill:** `5,943 tok/s` (`2k`), `5,754 tok/s` (`4k`), `5,118 tok/s` (`64k`), `4,815 tok/s` (`128k`), `4,223 tok/s` (`248k`).
- **Graphed decode:** `19.03-19.24 ms` (`52.0-52.5 tok/s`) at `L=256`, `19.64 ms` (`50.9 tok/s`) at `64k`, `20.19-20.36 ms` (`49.1-49.5 tok/s`) at `128k`; DFlash2 `89.2 tok/s` math (`AL 3.10`), `84.3 tok/s` code (`AL 2.82`); `B=1` graphed DFlash2 `3.00 ms`, `B=8` packed `4.52 ms`.

### Tool calling (`tool-eval-bench`)

Measured against live `qwen4-35b-a3b-nvfp4` on certified commit `fb6c5b1f` (`X-Tandem: raw`, `reasoning_effort: low`, seed 42, temperature 0, 2026-12-04; structured raw log in [`2026-12-04-tool-eval-bench.json`](../models/qwen4-35b-a3b/measurements/2026-12-04-tool-eval-bench.json)):

- **37-scenario subset across all 15 categories A to O (`--parallel 4`):** scored 96 / 100 (71 of 74 points, deployability 79, responsiveness 41, median turn latency 3,817.7 ms, 13 of 15 categories at 100 %, 35 full passes, 1 partial `TC-22`, 1 fail `TC-51`, 0 HTTP or parser errors).
- **Targeted `TC-45` (`tool_choice="required"` under `reasoning_effort="low"`, `--parallel 1`):** passed 2/2 (100 / 100) after adding `Constraint(ban_in_think=...)`.

## Functional verification

Verified live on the 8-lane 262k server (`0.19.0+qwen4-35b-a3b-nvfp4`, commit `fb6c5b1f`, 2026-12-04, 499 HTTP requests with 0 errors):

- **Reasoning efforts:** `none` (0 reasoning chars), `low` (14 reasoning chars), and `medium` (60 reasoning chars) all returned exact answers cleanly.
- **XML tool calling:** `/v1/chat/completions` with `tools` and `tool_choice="auto"` / `"required"` returned structured OpenAI `tool_calls` cleanly under both batch and streaming responses.
- **Multi-turn prefix cache past QSA boundary:** 2,594-token system prompt turn 1 (`cached=0`) resumed from the resident cache on turn 2 (`cached=2,596/2,621`) with exact codeword recall (`COBALT-7741`), and 128k NIAH (`131,115` tokens, `cached=0`) prefilled at 4,794.6 tok/s and decoded at 44.6 tok/s with exact recall.
- **Multimodal vision:** bundled 27-layer FP32 ViT + 3D M-RoPE verified across single-image, multi-image, and multi-turn cached vision requests with zero NaNs.

## HC-Cascade v4.0 standalone adapter (`hc-cascade-v40-qwen4-35b-a3b-nvfp4`)

[`0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B) ships as a standalone unquantized FP32 adapter (`72.83 MB`, 18.20M / `18,202,640` parameters, 200 tensors; BF16 variant `36.69 MB`) that attaches directly on top of unmodified `RadixArk/Qwen4-35B-A3B-NVFP4` (`${HOME}/models/qwen4-35b-a3b-nvfp4`) with zero duplicate 47 GB weight download. Keeping the adapter in a separate directory (`${HOME}/models/hc-cascade-v40-qwen4-35b-a3b`) and activating it via `QWEN38_HCCASCADE_ADAPTER_PATH` (set by `ops/profiles/hc-cascade-v40-qwen4-35b-a3b-nvfp4.env`, unset by `ops/profiles/_qwen4.env`) leaves stock `qwen4-35b-a3b-nvfp4` untouched whenever you switch back.

- **Architecture & runtime (`engine/models/hc_cascade_qwen4_moe`):** Preserves all 40 physical layers (`1.00x` QSA KV, `1.00x` GDN, `1.00x` prefix cache, shared DFlash2 drafter, and 27-layer ViT) while adding `FourStreamHCRouterRefine` on layers 12 to 39 and `StatelessTwoHopMoECascade` on layers 12 to 27 (injecting orthogonally into HC lanes 2 and 3). Dual-plan phase gating (`QWEN38_HCCASCADE_PHASE_GATED=1`) routes chunk prefill, non-thinking requests, and post-`</think>` answer tokens through the `stock` plan (`0.00 ms` cascade overhead, bitwise stock `T=1`) and activates the cascade only inside `<think>...</think>`.
- **Verified DGX Spark live measurements (2026-12-08, [`2026-12-08-spark-verification.json`](../models/hc-cascade-qwen4-35b-a3b/measurements/2026-12-08-spark-verification.json)):** `53.86 GiB` allocated / `54.12 GiB` reserved (`27.93 s` cold load), `35/35` bit-exact load-time `self_check`, cold prefill `5,440 tok/s` (`2k`) to `4,673 tok/s` (`221k`) and `4,369.1 tok/s` (`230k`), non-think decode `63.8 tok/s` prose / `91.4 tok/s` code, `xhigh` thinking decode `81.5–97.1 tok/s`, multi-lane aggregate `89.3–108.1` (`C=1`), `135.5` (`C=4`), and `205.2 tok/s` (`C=8`), `456/456` stress requests with `0` errors, and `91 / 100` (`126 / 138` points, `60/69` pass, `6` partial, `3` fail) on the full 69-scenario `tool-eval-bench` suite (`xhigh`, `--parallel 1`, [`2026-12-08-tool-eval-bench.json`](../models/hc-cascade-qwen4-35b-a3b/measurements/2026-12-08-tool-eval-bench.json)).
- **Trade-off note:** Under budget-capped `4k–6k` BF16 paired runs, HC-Cascade v4.0 reached `23/30` on `AIME 2024` (`+3.33 pp`), `18/30` on `AIME 2025` (`+6.67 pp`; combined `AIME 24/25` `41/60`, `+5.00 pp`), `33/60` on `LiveCodeBench v6 @ 4k` (`+1.67 pp`), and `80/80` (`100%`) on `BFCL` (`+3.34 pp` macro across 120 problems; non-thinking `IFEval` `72/120`, bitwise stock identity). Under uncapped `32,768`-token `xhigh` paired DGX Spark NVFP4 (`C=4`) runs, `AIME 24/25` tied stock at `56/60` (`93.3%`, `0.00 pp`, `+2/-2` flips), `LiveCodeBench v6` scored `43/60` (`71.7%`, `-5.00 pp` vs stock `46/60`), and `tool-eval-bench` scored `91/100` (`126/138`) vs stock `93/100` (`128/138`). Standard `tools/parallel_card.py` (`card-v1`) runs for `hc-cascade-v40-qwen4-35b-a3b-nvfp4` are pending.

## What is not measured yet

- **BF16 and FP8 official checkpoints:** `names.py` supports streaming `Qwen/Qwen4-35B-A3B` (BF16) and `Qwen/Qwen4-35B-A3B-FP8` (block-128 FP8), and CPU unit tests cover all formats, but only `RadixArk/Qwen4-35B-A3B-NVFP4` has been downloaded and benchmarked on DGX Spark so far.
- **`tool-eval-bench` full 69-scenario `--parallel 1` run:** 37 scenarios covering all 15 categories A to O (`96 / 100`) and targeted `TC-45` (`2/2`) are recorded in [`2026-12-04-tool-eval-bench.json`](../models/qwen4-35b-a3b/measurements/2026-12-04-tool-eval-bench.json); the remaining 32 scenarios at `--parallel 1` have not been run yet.
- **KV FP8 (`QWEN38_QWEN4_KV_FP8=1`) and embedded MTP (`QWEN38_QWEN4_MTP_DEPTH>0`):** Both paths are implemented and unit-tested, while the shipped profile uses BF16 QSA KV (25 KiB/tok) and standalone causal DFlash2.
