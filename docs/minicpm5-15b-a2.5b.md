# MiniCPM5-15B-A2.5B

OpenBMB's MiniCPM5-15B-A2.5B is a 15B-parameter sparse mixture-of-experts model with 2.5B active parameters per token. TandemEngine serves it on one NVIDIA DGX Spark (GB10, `sm_121a`) across up to 8 concurrent chats at a 262,144-token context window, paired with OpenBMB's official 5-layer DSpark drafter. On the default calibrated NVFP4 profile (`minicpm5-15b-a2.5b-nvfp4`), all 8 lanes fit in 13.96 GiB of allocated GPU memory (15.14 GiB reserved, leaving about 100.5 GiB of free system memory), cold HTTP prefill reaches 10,123 tok/s at 2k tokens and 8,491 tok/s at 8k tokens, single-stream code decode reaches 146.0 tok/s, and 8 simultaneous prose streams reach 263.7 tok/s.

## The model

| part | MiniCPM5-15B-A2.5B |
|-|-|
| layers | 28 decoder layers: layer 0 dense SwiGLU (`intermediate_size` 12,288), layers 1 to 27 sparse MoE |
| attention | 32 query heads, 2 KV heads (16:1 GQA), `head_dim` 128, sigmoid output gate, no QK-norm, full-head NeoX RoPE with YaRN |
| MLP | 160 routed experts per MoE layer, top-16 per token (`intermediate_size` 512), FP32 sigmoid-plus-bias router (scale 3.66), plus 1 shared expert (`intermediate_size` 1,024) |
| KV state per token | 28,672 bytes for the 28 target GQA layers, plus 5,120 bytes for the paged DSpark drafter KV cache (33,792 bytes total) |
| context | 524,288 native YaRN window; 262,144 tokens per lane across 8 lanes on the shared KV pool in shipped profiles |
| reasoning | `<think>...</think>` blocks opened by the chat template |
| tool calls | XML-attribute plus CDATA format (`<function name="..."><param name="...">...</param></function>`, `--tool-format xml_attr`) |
| drafter | official 5-layer non-causal DSpark drafter (`openbmb/MiniCPM5-15B-A2.5B-DSpark`, 0.86 GB, `block_size` 7, anchor-first depth 7, rank-256 Markov head with exact Cauchy-Schwarz top-1 pruning and confidence head) |
| vision | text only (`vision: false`) |

*MiniCPM5-15B-A2.5B as the engine runs it (`engine/models/minicpm5_moe`).*

## Profiles and quality

Three public profiles ship with TandemEngine, and all three fetch `openbmb/MiniCPM5-15B-A2.5B-DSpark` (`0.86 GB`) automatically without a Hugging Face token.

| profile | checkpoint | download | weights + drafter in memory | KL vs BF16 | top-1 vs BF16 |
|-|-|-|-|-|-|
| `minicpm5-15b-a2.5b-nvfp4` (default) | [`tuevuong/MiniCPM5-15B-A2.5B-NVFP4`](https://huggingface.co/tuevuong/MiniCPM5-15B-A2.5B-NVFP4) | 10.31 GB + 0.86 GB | 9.59 GiB + 2.09 GiB | 0.0353 | 96.9 % |
| `minicpm5-15b-a2.5b-mxfp8` | [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | 30.02 GB + 0.86 GB | 16.6 GiB + 2.09 GiB | 0.011 | 98.4 % |
| `minicpm5-15b-a2.5b-bf16` | [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | 30.02 GB + 0.86 GB | 29.8 GiB + 2.09 GiB | 0.0 | 100.0 % |

Quality numbers compare 96 teacher-forced positions across 3 domains against `openbmb/MiniCPM5-15B-A2.5B` in BF16 on DGX Spark GB10. On the default imatrix NVFP4 pack, math scores KL 0.0076 (100.0 % top-1), code scores KL 0.0189 (96.9 % top-1), and prose scores KL 0.0794 (93.8 % top-1).

`minicpm5-15b-a2.5b-nvfp4` reads the checkpoint's compressed-tensors NVFP4 experts directly and quantizes BF16 dense projections to FP8 (`torch._scaled_mm`) during streaming per-layer load, finishing a cold start in 7.6 s. `minicpm5-15b-a2.5b-mxfp8` streams the official BF16 checkpoint and quantizes routed experts on the fly to MXFP8 with FP8 dense projections. `minicpm5-15b-a2.5b-bf16` serves the full BF16 checkpoint as the quality reference.

## How the engine runs it

`engine/models/minicpm5_moe` registers the family on TandemEngine's shared `engine/methods` runtime without duplicating the serving loop.

Routed experts run on the SM121a NVFP4 and MXFP8 hardware MMA kernels (`tools/k_nvfp4_moe.py` and `tools/k_mxfp8_moe.py`), with row-invariant Triton kernels for the FP32 router and BF16 MoE fallback. NeoX rotary prep (`tools/k_rope_prep.py`) supports anchor widths up to 64 rows for multi-lane joint verify. On CUDA with graphs on, the load-time `self_check` passes all 67 cases across rows 1 to 64 with `first difference None`.

For speculation, the official drafter taps target outputs at layers `[1, 7, 13, 19, 25]` and proposes 7 tokens per round (`sample_from_anchor=True`, anchor plus 6 draft slots) using its rank-256 Markov head with exact Cauchy-Schwarz top-1 pruning (`tools/k_nvfp4_moe.py` `cs_prune_top1_fast`). `dspark_head.py` converts the drafter's cumulative confidence head into conditional survival ratios for StairCut (`ops/prices/minicpm5-15b-a2.5b/minicpm5-15b-a2.5b-nvfp4.dgx-spark.json`). A zero-launch GPU commit copies accepted KV slots in place with no graph capture warnings.

OpenBMB's `tokenizer.json` marks the XML tool tags (`<function`, `</function>`, `<param`, `</param>`, `<tool_call>`, `</tool_call>`) as special tokens. `MiniCPM5Tokenizer` (`engine/models/minicpm5_moe/tokenizer.py`) keeps those tags when `skip_special_tokens=True` while still stripping control tokens such as `<|im_end|>`. `server/api/toolformats/xml_attr.py` rewrites `<function name="..."><param name="...">...</param></function>` blocks and `<![CDATA[...]]>` payloads into TandemEngine's tool-call pipeline across both batch and streaming responses. Its `forced_regex` uses compact `avoiding("</param>")` matching so constrained decoding stays inside the 20,000-state DFA cap even when joined with a `response_format` JSON schema.

Up to 8 concurrent lanes share the paged KV pool (`QSE_KV_POOL=on`, `QSE_ROUND_RUNNER=1`, `QSE_RUNNER_PIPE=0`, `QSE_RUNNER_LANE_PLAIN=1`). A lone active lane drafts with DSpark; when 2 to 8 lanes decode together, `lane_plain` switches directly to graphed multi-lane joint decode so serial per-lane drafting does not cap aggregate throughput.

## Speed

### Served HTTP benchmarks (`minicpm5-15b-a2.5b-nvfp4`)

Measured on one NVIDIA DGX Spark with `tools/parallel_card.py` against the live 8-lane server (`--max-len 262144`, `X-Tandem: raw`, `cache_prompt: false`, suffix store off, response cache off, thinking off, `bench/card-prompts-v1.json`, 256 output tokens, 3-run medians, 149 of 149 requests served with 0 errors, 2026-12-03). Raw logs sit in `models/minicpm5-15b-a2.5b/measurements/`.

Cold HTTP prompt prefill (`cached=0`):

| context | prompt tokens | first token (TTFT) | prefill tok/s |
|-|-|-|-|
| 2k | 2,056 | 0.20 s | 10,123 |
| 8k | 8,200 | 0.97 s | 8,491 |
| 32k | 32,774 | 5.67 s | 5,784 |
| 64k | 65,544 | 17.38 s | 3,772 |
| 128k | 131,080 | 58.04 s | 2,258 |

Single-stream and concurrent `card-v1` decode (`at_once == N` verified via `/health`):

| workload | greedy (T=0.0) | sampled (T=0.7, top_k=20, top_p=0.95) |
|-|-|-|
| single stream, code | 146.0 tok/s | 134.3 tok/s |
| single stream, prose (`decode`) | 87.5 to 90.4 tok/s | 84.7 to 86.7 tok/s |
| 2 concurrent prose streams (`decode` / `wall`) | 132.6 / 124.9 tok/s | 127.7 / 121.0 tok/s |
| 4 concurrent prose streams (`decode` / `wall`) | 190.7 / 178.8 tok/s | 180.3 / 169.3 tok/s |
| 8 concurrent prose streams (`decode` / `wall`) | 263.7 / 241.4 tok/s | 255.7 / 234.7 tok/s |

### In-process profile comparison

Standalone single-stream benchmarks on DGX Spark GB10 (0 greedy token diffs out of 128 across all three profiles; in-process rates are separate from served HTTP rates):

| profile | plain decode | DSpark math | DSpark code | DSpark prose |
|-|-|-|-|-|
| `minicpm5-15b-a2.5b-nvfp4` | 94.4 to 95.9 tok/s | 250.3 tok/s (6.24 tok/round) | 230.8 tok/s (5.83 tok/round) | 95.7 tok/s (2.46 tok/round) |
| `minicpm5-15b-a2.5b-mxfp8` | 73.4 tok/s | 192.3 tok/s | 175.6 tok/s | 64.1 tok/s |
| `minicpm5-15b-a2.5b-bf16` | 40.2 tok/s | 99.6 tok/s | 106.9 tok/s | 40.3 tok/s |

### Tool calling (`tool-eval-bench`)

Measured against live `minicpm5-15b-a2.5b-nvfp4` (`--backend strata`, `X-Tandem: raw`, seed 42, temperature 0, parallel 1, 69 scenarios, 2026-12-03):

- Full 69-scenario run scored 89 / 100 (121 of 136 points, 10 of 15 categories at 90 to 100 %, median turn latency 1,094 ms).
- The 5 scenarios that initially returned HTTP 400 on a 20,000-state DFA overflow (`TC-45`, `TC-65`, `TC-66`, `TC-67`, `TC-69`) all passed 2/2 after compacting `xml_attr.py:forced_regex`, lifting the combined pass count to 61 of 69 full passes (127 of 138 points, 92.0 %).

## What is not measured yet

Served multi-lane `tools/parallel_card.py` tables for `minicpm5-15b-a2.5b-mxfp8` and `minicpm5-15b-a2.5b-bf16` are not populated yet; their numbers above come from standalone in-process runs. Full 524,288-token prefill and decode beyond 262,144 tokens are not tested on this release.
