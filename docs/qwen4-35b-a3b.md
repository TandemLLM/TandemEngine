# Qwen4-35B-A3B

Qwen4-35B-A3B is a 35B-parameter hybrid sparse mixture-of-experts vision-language model with 3B active parameters per token. TandemEngine serves it on one NVIDIA DGX Spark (GB10, `sm_121a`) across up to 8 concurrent chats at a 262,144-token context window, paired with the 27-layer vision tower and the 5-layer causal DFlash2 block-diffusion drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`). On the default NVFP4 profile (`qwen4-35b-a3b-nvfp4`), all 8 lanes with GPU-resident FP8 PLE, FP32 ViT, and DFlash2 fit in 59.48 GiB of allocated GPU memory (60.82 GiB reserved, leaving about 51.67 GiB of free system memory). Cold HTTP prefill reaches 4,053 tok/s at 2k tokens, 3,719 tok/s at 8k tokens, 3,370 tok/s at 32k tokens, 3,049 tok/s at 64k tokens, and 2,743 tok/s at 128k tokens; single-stream code decode reaches 82.4 tok/s greedy (90.1 tok/s sampled) and 8 simultaneous prose streams reach 123.3 tok/s greedy (118.8 tok/s sampled).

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
| `qwen4-35b-a3b-nvfp4` (default) | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 46.92 GB + 0.79 GB | 42.81 GiB + 1.57 GiB | 0.0220 | 95.8 % |

Quality numbers compare 96 teacher-forced assistant continuation positions across math, code, and prose on DGX Spark GB10 against the unmodified `RadixArk/Qwen4-35B-A3B-NVFP4` checkpoint with BF16 dense projections (`QWEN38_QWEN4_DENSE_FMT=bf16`, `QWEN38_QWEN4_HC_INT8=0`). Quantizing trunk dense projections and `lm_head` to per-channel FP8 (`QWEN38_QWEN4_DENSE_FMT=fp8`) while keeping the 81 Hyper-Connection mixers in FP16 (`QWEN38_QWEN4_HC_INT8=0`) scores KL 0.02204 (95.8 % top-1) while lifting plain decode from 33.8 tok/s to 51.8 tok/s (+53 %). Quantizing HC mixers to int8 (`QWEN38_QWEN4_HC_INT8=1`) degraded KL by 3.5x (0.0777) and halved code DFlash2 acceptance length, so the shipped profile keeps HC mixers in FP16.

## How the engine runs it

`engine/models/qwen4_moe` registers the family on TandemEngine's shared `engine/methods` runtime (`JointServing`, `Runtime`, `MixGDN`, `ImageRows`, `TapSink`, `MTPTreeDrafter`, `StairCut`) with zero edits to shared serving code.

- **Routed MoE and dense projections:** Routed NVFP4 experts run on SM121a hardware MMA kernels (`tools/k_sm121_mma.py` `nvfp4_moe_sm121_decode` and `nvfp4_moe_sm121_prefill` with pre-swizzled FlashInfer scales). Per-channel FP8 dense projections run row-invariant SM121a FP8 MMA kernels for decode/verify (`M <= 32`) and `torch._scaled_mm` for prompt chunks (`M > 32`).
- **Fast prefill:** GDN prompt chunks (`M > 64`) run the two-kernel Triton WY chunked gated delta rule (`tools/gdn_prefill_kernels.py` `fused_chunk_prefill`, `bv=16`, native 16K/32V GQA without widening Q/K), cutting 2k GDN prefill by 4x (428 ms to 107 ms). Hyper-Connection chunk up-mixes run a fused Triton BF16 Tensor Core kernel (`_qwen4_hc_mix_up_kernel`, exact `0.0000` max diff vs PyTorch) that eliminates the `[M, 8192]` FP32 intermediate (278.9 ms to 27.7 ms across 80 sites at 2k). Sparse QSA chunk suffixes tile BF16 Tensor Core block scoring in 512-row slabs paired with CUDA bitonic/radix top-k selection (`tools/fn_seq_kernels.py` `qsa_select`), keeping prefill throughput above 2,700 tok/s all the way to 128k tokens.
- **Graphed decode, verify, and commit:** Pooled QSA block keys (`pool.{li}`) are declared as a `View` (paged automatically with `kvpool` and copied verbatim by resident/disk/spill caches and `self_check` image restore). `Qwen4QSAAttnOp.commit_step()` computes fixed `ceil(n / 4)` pool slots purely in GPU tensors with zero host reads, enabling `commit_graph = True` across all 46 stateful ops. On CUDA with graphs on, load-time `self_check` passes all 35 cases across rows 1 to 32 (chains, trees, 2 lanes, image restore, plus sparse QSA border at `L=2,060`) with `first difference None`.
- **Causal DFlash2 speculation:** Five `Qwen4Tap` pre-site ops capture the 4-stream HC output at `target_layer_ids = [19, 23, 27, 31, 35]` (contracted via `hc_contract(h, 4)` mean across streams) into a graph-safe ring `TapSink`. `dflash2_head.py` runs a zero-copy causal sliding-window Triton GQA attention kernel (`_qwen4_dflash2_gqa_attn_kernel`), FP8 draft projections, and an NVFP4 draft `lm_head` with rank-256 top-16 bilinear candidate selection, governed by calibrated `StairCut` prices (`ops/prices/qwen4-35b-a3b/qwen4-35b-a3b-nvfp4.dgx-spark.json`). Greedy verification matches plain decode with 0/128 diffs across math, code, prose, and tool prompts.
- **Tokenizer and vision:** `Qwen4TokenizerWrapper` (`engine/models/qwen4_moe/tokenizer.py`) prefers native `Qwen4Tokenizer` (falling back to `tokenizer-compat/` when `tiktoken` is absent), preserves `<think>`, `</think>`, `<tool_call>`, and `</tool_call>` under `skip_special_tokens=True`, normalizes OpenAI effort levels and JSON-string tool arguments, and strips unsupported extra kwargs before forwarding to strict `Qwen4Tokenizer.apply_chat_template`. `Qwen4ImageRows(ImageRows)` repeats vision embeddings across the 4 HC streams and stages 3D M-RoPE coordinates on chunk prefill.

## Speed

### Served HTTP benchmarks (`qwen4-35b-a3b-nvfp4`)

Measured on one NVIDIA DGX Spark with `tools/parallel_card.py` against the live 8-lane server (`--max-len 262144`, `--vision on`, `--drafter mtp`, `QSE_KV_POOL=on`, `QSE_ROUND_RUNNER=1`, `QSE_RUNNER_PIPE=0`, `QSE_RUNNER_LANE_PLAIN=1`, `X-Tandem: raw`, `cache_prompt: false`, response cache off, thinking off, `bench/card-prompts-v1.json`, 256 output tokens, 3-run medians, 0 errors, 2026-12-04). Raw logs sit in `models/qwen4-35b-a3b/measurements/`.

Cold HTTP prompt prefill (`cached=0`):

| context | prompt tokens | first token (TTFT) | prefill tok/s |
|-|-|-|-|
| 2k | 2,043 | 0.50 s | 4,053 |
| 8k | 8,188 | 2.20 s | 3,719 |
| 32k | 32,765 | 9.72 s | 3,370 |
| 64k | 65,538 | 21.49 s | 3,049 |
| 128k | 131,191 | 47.83 s | 2,743 |

Single-stream and concurrent `card-v1` decode (`at_once == N` verified via `/health`):

| workload | greedy (T=0.0) | sampled (T=0.7, top_k=20, top_p=0.95) |
|-|-|-|
| single stream, code | 82.4 tok/s | 90.1 tok/s |
| single stream, prose (`decode`) | 50.6 to 54.4 tok/s | 49.2 to 54.7 tok/s |
| 2 concurrent prose streams (`decode` / `wall`) | 71.1 / 68.7 tok/s | 71.9 / 69.7 tok/s |
| 4 concurrent prose streams (`decode` / `wall`) | 95.0 / 90.0 tok/s | 91.2 / 87.5 tok/s |
| 8 concurrent prose streams (`decode` / `wall`) | 123.3 / 116.7 tok/s | 118.8 / 112.6 tok/s |

### In-process benchmarks

Standalone single-stream benchmarks on DGX Spark GB10 (`reasoning_effort="low"`, 128 output tokens, 0/128 greedy diffs between plain decode and DFlash2):

| mode | plain decode | DFlash2 math | DFlash2 code | DFlash2 prose | DFlash2 tools |
|-|-|-|-|-|-|
| `dense_fmt=fp8`, `hc_int8=0`, DFlash2 `fp8/nvfp4` | 51.8 tok/s | 82.2 tok/s (AL 3.02) | 93.6 tok/s (AL 3.34) | 72.1 tok/s (AL 2.60) | 54.2 tok/s (AL 1.94) |
| `dense_fmt=fp8`, `hc_int8=0`, DFlash2 `fp8/fp8` | 51.8 tok/s | 76.9 tok/s (AL 2.89) | 95.8 tok/s (AL 3.53) | 69.0 tok/s (AL 2.55) | 53.7 tok/s (AL 1.94) |
| `dense_fmt=bf16`, `hc_int8=0`, DFlash2 `fp8/nvfp4` | 33.8 tok/s | 93.1 tok/s (AL 4.27) | 60.5 tok/s (AL 2.82) | 46.8 tok/s (AL 2.08) | 45.6 tok/s (AL 2.05) |

## Functional verification

Verified live on the 8-lane 262k server (`0.19.0+qwen4-35b-a3b-nvfp4`, 2026-12-04):

- **Reasoning efforts:** `none` (0 reasoning chars), `low` (14 reasoning chars), and `medium` (60 reasoning chars) all returned exact answers cleanly.
- **XML tool calling:** `/v1/chat/completions` with `tools` and `tool_choice="auto"` returned structured OpenAI `tool_calls` (`get_weather`, `{"city": "Tokyo", "unit": "celsius"}`).
- **Multi-turn prefix cache past QSA boundary:** 2,846-token system prompt turn 1 (1.21 s, `cached=0`) resumed from the resident cache on turn 2 (0.38 s, `cached=2,857`, `reread=19`) with exact codeword recall.
- **Multimodal vision:** 256x256 PNG image prompt (64 merged image tokens through the 27-layer FP32 ViT + 3D M-RoPE) produced exact visual description with zero NaNs.

## What is not measured yet

- **BF16 and FP8 official checkpoints:** `names.py` supports streaming `Qwen/Qwen4-35B-A3B` (BF16) and `Qwen/Qwen4-35B-A3B-FP8` (block-128 FP8), and CPU unit tests cover all formats, but only `RadixArk/Qwen4-35B-A3B-NVFP4` has been downloaded and benchmarked on DGX Spark so far.
- **`tool-eval-bench` full 69-scenario run:** Single-scenario XML tool calling is verified live; the full 69-scenario `tool-eval-bench` score has not been measured yet.
- **KV FP8 (`QWEN38_QWEN4_KV_FP8=1`) and embedded MTP (`QWEN38_QWEN4_MTP_DEPTH>0`):** Both paths are implemented and unit-tested, while the shipped profile uses BF16 QSA KV (25 KiB/tok) and standalone causal DFlash2.
