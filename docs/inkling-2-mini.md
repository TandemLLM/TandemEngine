# Inkling-2-Mini

Thinking Machines Lab's Inkling-2-Mini has 26.4B physical parameters across 24 layers, expanded at runtime to 48 logical visits by looping its 12 middle layers three times. About 3.4B parameters run per pass, or 5.4B effective parameters across the loop. The engine serves it natively on one NVIDIA DGX Spark (GB10, `sm_121a`) with zero re-quantization from the published NVFP4 and MXFP8 checkpoints, up to 8 concurrent chats at 262,144 tokens, with its bundled 23-layer vision tower and speculative drafting.

## The model

| part | Inkling-2-Mini |
|-|-|
| physical layers | 24 layers: Prelude (0..5), Core (6..17, looped 3 times), Coda (18..23), 48 logical visits |
| cross-pass routing | Block Attention Residuals (Block AttnRes) resetting to the post-Prelude state with rank-64 message gates |
| attention | 40 sliding-window visits (1,024-token ring) and 8 global full-attention visits with low-rank content-conditioned relative position bias and dynamic sinks |
| convolutions | 4 stateful k=4 short convolutions per visit |
| MLP | 128 routed experts per layer, top-8 per token, softcapped SwiGLU; native NVFP4 on layers 0..19 and MXFP8 on layers 20..23 |
| KV state per token | 32,768 bytes on the 8 global visits; sliding-window rings and convolution states are fixed per lane |
| context | 262,144 tokens across all 8 lanes on the shared KV pool |
| drafters | standalone 5-layer DFlash2 block-diffusion drafter (`incoai/Inkling-2-Mini-DFlash2`, block size 8) on both profiles, with fallback to the bundled 3-layer DSpark + RNN-Markov drafter (`mtp.safetensors`) |
| images | bundled 23-layer BF16 vision tower (`engine/models/inkling2/vision.py`), encoded in fp32 with TF32 off |

*Inkling-2-Mini as the engine runs it (`engine/models/inkling2`).*

Its reference forward follows the checkpoint math operation for operation on CPU. On CUDA `sm_121a`, the load-time self-check verifies 99 cases across batch sizes 1 to 96 (`chain` and `tree`) with `first_diff: None`, proving multi-row verify matches single-token decode.

## The profiles

Both profiles load public Hugging Face checkpoints directly with no re-quantization and no Hugging Face token.

| profile | repository | download | weights at load | drafter |
|-|-|-|-|-|
| `inkling2-mini-derisked-nvfp4` (default) | `Blackfrost-AI/Inkling-2-Mini-Derisked` | 20.19 GB + 0.99 GB drafter | 17.7 GiB | DFlash2 (`incoai/Inkling-2-Mini-DFlash2`) + lookup |
| `inkling2-mini-nvfp4` | `thinkingmachines/Inkling-2-Mini` | 20.19 GB + 0.99 GB drafter | 17.7 GiB | DFlash2 (`incoai/Inkling-2-Mini-DFlash2`) + lookup |

`inkling2-mini-derisked-nvfp4` is the default profile for Inkling-2-Mini, and `inkling2-mini-nvfp4` runs the upstream checkpoint with the exact same SM121a kernel flags and DFlash2 drafter. Both `ops/use-profile.sh` and the Setup Guide fetch the `inkling2-mini-dflash2` asset (`config.json` and `model.safetensors`, 0.99 GB) into `~/models/inkling-2-mini-dflash2` automatically and skip files already on disk. The two checkpoints share the same 1,244-tensor NVFP4 and MXFP8 layout, so prefill and decode throughput match across both profiles (only DFlash2 acceptance can shift slightly on prompts where the derisked weights differ).

## Kernels and serving

Inkling-2-Mini runs on custom CUDA `sm_121a` kernels written for GB10 (`tools/k_sm121_mma.py`, `tools/k_nvfp4_moe.py`, `tools/k_mxfp8_moe.py`, `tools/k_rel_sink_attn.py`, `tools/k_sconv_dyn.py`, `tools/k_attn_res.py`).

Expert layers use hardware MMA kernels (`tandem_sm121_mma_v24`) with unified single-launch big-first scheduling, fused Four-Over-Six NVFP4 SwiGLU quantization, and async MXFP8 scale prefetch. Dense prefill projections run in FP8 by default (`QWEN38_INKLING2_PREFILL_DENSE=fp8`, selectable between `fp8`, `nvfp4`, and `bf16`), while decode and verify dense projections run in NVFP4 (`QWEN38_INKLING2_DENSE_FP8=nvfp4`).

Chunk prefill splits long-context global attention into a FlashInfer HND prefix pass and an `ldmatrix`/`cp.async` tail and sliding-window kernel with a fused gate epilogue. Short convolutions, norms, and residual adds run in fused zero-copy kernels (`sconv+norm+add`, single-pass MsgGate RMSNorm, and direct slot-major `pass_reset`).

Multi-lane decode runs up to 8 chats at once (`--parallel 8`, `--max-len 262144`) on the shared KV pool. Concurrent lanes share one graphed joint verify pass with canonical slot ordering and batch-keyed CUDA-graphed DFlash2 drafting (batches 2 through 8 pre-captured, depth-1 branching tree specs via `QWEN38_INKLING2_DFLASH2_TREE=auto`, NVFP4 MMA drafter projections, and sync-free pinned staging).

Tool calls use the model's `channel_json` format (`<|message_model|><tool><|content_invoke_tool_json|>{...}<|end_message|>`), parsed by `server/api/toolformats/channel_json.py` with support for single, parallel, streaming, and back-to-back tool calls (`parallel_tool_calls: true`). Reasoning blocks open themselves and close with `<|end_message|><|message_model|><|content_text|>`. Vision loads the bundled 23-layer BF16 tower when `--vision on` is active and reports `vision: true` on `/v1/models`.

## Memory

On one DGX Spark (121.63 GiB `MemTotal`), both `inkling2-mini-derisked-nvfp4` and `inkling2-mini-nvfp4` load 17.7 GiB of target weights and 0.92 GiB of DFlash2 weights across 8 full-window 262,144-token lanes on the shared KV pool (`MEM_CEILING_GIB=64`, `MEM_PEAK_GIB=72`, `QSE_MEM_NEED_GIB=48`). Each token of global KV cache takes 32 KiB, or 8.0 GiB for a full 262,144-token conversation.

## Speed

Measured on one NVIDIA DGX Spark (`inkling2-mini-derisked-nvfp4`, `--max-len 262144`, 8 lanes, `X-Tandem: raw`, `cache_prompt: false`, cold prompts, 2026-11-29).

Cold HTTP prompt prefill (`QWEN38_INKLING2_PREFILL_DENSE=fp8`):

| context | prompt tokens | first token (TTFT) | prefill tok/s |
|-|-|-|-|
| 4k | 4,133 | 0.71 s | 6,028.4 |
| 8k | 8,225 | 1.28 s | 6,561.1 |
| 16k | 16,414 | 2.63 s | 6,354.1 |
| 32k | 32,800 | 5.47 s | 6,051.8 |
| 64k | 65,570 | 12.02 s | 5,480.4 |
| 128k | 131,106 | 28.18 s | 4,585.0 |

Concurrent prose decode with DFlash2 drafting (temperature 0.7, `top_k` 20, thinking on):

| concurrent streams | aggregate tok/s | per-stream tok/s |
|-|-|-|
| 1 | 74.0 | 74.0 |
| 2 | 103.0 | 53.2 |
| 4 | 137.4 | 36.1 |
| 8 | 200.6 | 26.5 |

## Loop count and variable looping

Inkling-2-Mini runs its 12 middle layers (`core_start: 6`, `core_end: 18`) for 3 passes (`num_passes: 3`, `is_varloop: false`), producing 48 logical visits. Training and post-training for `Blackfrost-AI/Inkling-2-Mini-Derisked` and `thinkingmachines/Inkling-2-Mini` used 3 passes only. Raising `num_passes` on those fixed-loop checkpoints is out-of-distribution and does not reliably improve output quality.

Thinking Machines Lab also published a companion research checkpoint, [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) (`is_varloop: true`), with the same 1,244-tensor NVFP4 and MXFP8 weight layout. Mid-training sampled 1 to 5 passes in a 1:2:6:2:1 ratio, followed by post-training at 3 passes. Published scores from the `TML-d24-varloop-research` model card compare standard Inkling-2-Mini (3 passes) against `TML-d24-varloop-research` at 1 through 5 passes:

| benchmark | Inkling-2-Mini (3p) | varloop 1p | varloop 2p | varloop 3p | varloop 4p | varloop 5p |
|-|-|-|-|-|-|-|
| SWEBench Verified | 79.2 % | 56.3 % | 76.5 % | 78.7 % | 79.3 % | 79.6 % |
| DeepSWE v1.1 | 48.2 % | 0.7 % | 28.3 % | 47.4 % | 46.9 % | 48.2 % |
| BrowseComp | 76.0 % | 29.4 % | 53.8 % | 65.7 % | 69.4 % | 71.0 % |
| GPQA Diamond | 86.6 % | 69.6 % | 79.2 % | 84.2 % | 81.9 % | 83.1 % |
| ARC-AGI-1 | 90.5 % | 29.5 % | 59.3 % | 71.5 % | 72.6 % | 75.3 % |
| ARC-AGI-2 | 51.3 % | 0.8 % | 12.2 % | 22.1 % | 20.3 % | 27.1 % |
| GraphWalks BFS 1M | 50.0 % | 5.7 % | 39.4 % | 52.1 % | 56.2 % | 57.8 % |
| MRCR v2 8-needle (512k to 1M) | 37.7 % | 20.6 % | 49.7 % | 72.3 % | 81.4 % | 79.9 % |

On `TML-d24-varloop-research`, moving from 3 passes to 4 or 5 passes helps on long-context retrieval (`MRCR v2`, `GraphWalks BFS 1M`), while standard Inkling-2-Mini at 3 passes still scores higher on most coding, search, and hard reasoning benchmarks. Thinking Machines Lab marks `TML-d24-varloop-research` as a research artifact and recommends Inkling-2-Mini (3 passes) for production serving.

In TandemEngine, the checkpoint layout indexes none of its 1,244 tensors by `pass_idx` (`engine/models/inkling2/names.py`). `Inkling2Config.visit_schedule()` in `engine/models/inkling2/config.py` builds the logical schedule directly from `loop_config["num_passes"]` (24, 36, 48, 60, or 72 visits for 1 through 5 passes), and `pass_reset` in `engine/methods/ops/residual_attn_blocks.py` resets Block AttnRes back to the saved post-Prelude state on each pass so the fused `sm_121a` kernels stay within their `len(states) <= 12` bound. Changing `num_passes` away from 3 carries three serving trade-offs:

- Drafters: `incoai/Inkling-2-Mini-DFlash2` and the bundled DSpark drafter (`mtp.safetensors`) tap visit indices `[5, 23, 41, 48]` trained for 48 visits (`num_passes: 3`). Other pass counts cannot reuse those drafters and fall back to plain decode plus lookup.
- Memory: each extra pass adds 12 visits (+2 global attention visits, or +8 KiB per token of global KV: 32 KiB/token at 3 passes, 40 KiB/token at 4 passes, 48 KiB/token at 5 passes), plus 10 sliding-window rings and 12 short-convolution states per lane.
- Throughput and load-time scope: each extra pass adds 25 % more visits over 48 (60 visits at 4 passes, 72 at 5 passes). Because compiled plans, KV pool layer counts, CUDA graphs, and disk cache fingerprints depend on `num_passes`, changing the loop count is a server load-time configuration choice rather than a per-request switch.

## What is not measured yet

The Setup Guide's `parallel` weight-card table (`tools/parallel_card.py` across code, prose, and fixed-seed levels) is not populated yet for Inkling-2-Mini. Long-context decode speed above 128k tokens and `tool-eval-bench` scores are not measured on this release.
