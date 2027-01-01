# MiniCPM-o 5.5 in TandemEngine

TandemEngine serves [`openbmb/MiniCPM-o-5_5`](https://huggingface.co/openbmb/MiniCPM-o-5_5) (`minicpm_o` family) on one NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB unified memory) from two standalone EXL3 Full Omni packs: [`0xBakeer/TandemLLM-MiniCPM-o-5_5-EXL3-3.60`](https://huggingface.co/0xBakeer/TandemLLM-MiniCPM-o-5_5-EXL3-3.60) (`minicpm-o-5.5-exl3-3.60`, recommended) and [`0xBakeer/TandemLLM-MiniCPM-o-5_5-EXL3-2.65`](https://huggingface.co/0xBakeer/TandemLLM-MiniCPM-o-5_5-EXL3-2.65) (`minicpm-o-5.5-exl3-2.65`, compact). Both packs bundle the 40-layer hybrid GDN+GQA MoE trunk, all five canonical BF16 Omni towers, and the 24 kHz causal neural vocoder in one standalone repository with zero `trust_remote_code`.

## Architecture

MiniCPM-o 5.5 pairs a ~30B-total / ~3B-active hybrid decoder trunk with native vision, audio input, speech synthesis, and full-duplex conversation towers (~36B total parameters):

| Component | Specification | Precision in pack |
|-|-|-|
| Hybrid decoder trunk (`40` layers) | `30` Gated DeltaNet layers (`16` key heads, `32` value heads, `hd=128`, conv `k=4`) and `10` gated GQA layers (`16Q/2KV`, `hd=256`, `20 KiB/tok` BF16 KV) | Routed MoE (`256` experts, top-8): `3.5` bits (`kb=35`) or `2.5` bits (`kb=25`); `250` dense trunk + shared-expert projections: `6` bits (`kb=6`) |
| Embeddings, head, routers, norms | `vocab_size = 248,168`, untied `lm_head`, zero-centered `1+w` trunk RMSNorm | Canonical BF16 on disk (`lm_head` promoted to FP16 on load for `fn_kernels.gemv` at `254 GB/s`) |
| Vision tower (`vpm.*` + `resampler.*`) | 27-layer mid-merge SigLIP ViT + 16x resampler + 448px dynamic slicer + Canvas 3D M-RoPE (`[11, 11, 10]`) | Canonical BF16 (`1.11 GB`) |
| Audio input tower (`apm.*` + `audio_projection_layer.*`) | 24-layer Whisper-medium encoder (`d=1024`, `16` heads, 80-bin Slaney log-mel) + ReLU projector + `AvgPool1d(5)` + stateful 1 s streaming KV | Canonical BF16 (`627 MB`) |
| Causal TTS decoder (`tts.*`) | 20-layer Llama backbone (`d=768`, `12Q/12KV`, `hd=64`, folded `weight_norm` `head_code.0`, `6,562` speech codes @ `25 Hz`) | Canonical BF16 (`837 MB`) |
| 24 kHz causal neural vocoder | `CausalMaskedDiffWithXvec` (6+4 ESPnet RelPos Conformer + 16-layer causal-conv DiT ODE `cfg=0.7`) + `CausalHiFTGenerator` (`FP64` `SineGen2` + Snake ResBlocks + 16-pt Hann iSTFT) | Folded FP32 `.safetensors` (`706 MB` loaded, `2.02 GB` assets directory) |
| Full-duplex `/v1/realtime` engine | `FcDuplex` RFC 6455 WebSocket session (`16 kHz` PCM16 + JPEG binary units `tag=17`, `24 kHz` PCM16 output `tag=3`, barge-in `duplex.interrupt`, `duplex.text_inject`, `duplex.reset`, XML/JSON tool calling) | Shared GPU trunk + isolated per-session state |

## Standalone EXL3 packs and direct BF16 fidelity

Both profiles convert [`openbmb/MiniCPM-o-5_5`](https://huggingface.co/openbmb/MiniCPM-o-5_5) (`b2edea78`) with `exllamav3` 1.6.7 (`mul1` codebook, `--scaled_hessian --out_scales auto`) over a deterministic, eval-disjoint bilingual 7-domain calibration corpus (`1,024` rows, `1,797,985` active tokens, `0 / 10,240` zero-hit experts). Every pack passes `125,271 / 125,271` structural audit checks (`1,391 / 1,391` canonical BF16 tensors SHA-256 matched against the source checkpoint, `0` problems) and `10 / 10` end-of-turn checks.

Direct same-engine FP32 BF16-vs-EXL3 evaluation across `74,285` pooled held-out assistant tokens in 6 domains (`quality/kld_bf16_vs_exl3.json`):

| Profile | Hugging Face pack | Disk / GPU alloc | 6-domain assistant KL / BF16 top-1 (peaked) | Assistant PPL (BF16 `4.4431`) | XML tools / Think / Code top-1 |
|-|-|-|-|-|-|
| `minicpm-o-5.5-exl3-3.60` (recommended) | [`0xBakeer/TandemLLM-MiniCPM-o-5_5-EXL3-3.60`](https://huggingface.co/0xBakeer/TandemLLM-MiniCPM-o-5_5-EXL3-3.60) | `22.07 GB` / `21.00 GiB` | `0.009185` / `96.33 %` (`98.84 %`) | `4.4615` | `100.00 %` / `97.75 %` / `97.81 %` |
| `minicpm-o-5.5-exl3-2.65` (compact) | [`0xBakeer/TandemLLM-MiniCPM-o-5_5-EXL3-2.65`](https://huggingface.co/0xBakeer/TandemLLM-MiniCPM-o-5_5-EXL3-2.65) | `18.04 GB` / `17.00 GiB` | `0.029482` / `93.68 %` (`97.92 %`) | `4.5345` | `100.00 %` / `96.54 %` / `95.80 %` |

## DGX Spark GB10 measurements (2027-01-01)

Measured live on one NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB unified memory) with `--max-len 65536 --parallel 4 --kv-pool on --drafter mtp` (4 concurrent paged-KV slots + all 5 Omni towers + `/v1/realtime` active simultaneously):

| Metric | `minicpm-o-5.5-exl3-3.60` | `minicpm-o-5.5-exl3-2.65` |
|-|-|-|
| Trunk load / total boot time | `14.0 s` / `42.2 s` | `11.6 s` / `35.2 s` |
| Allocated VRAM / free `MemAvailable` | `21.00 GiB` / `92.4 GiB` | `17.00 GiB` / `94.9 GiB` |
| Cold prefill (`679` / `2,709` / `11,072` / `22,232` / `45,071` tok) | `2,577` / `3,454` / `3,468` / `3,221` / `3,011 tok/s` | `2,836` / `3,568` / `3,496` / `3,341` / `3,105 tok/s` |
| Single-lane decode `C1` (256 tok, greedy prose / code / sampled) | `69.8` / `73.3` / `69.4 tok/s` | `72.9` / `73.2` / `71.5 tok/s` |
| Multi-lane scaling `C1 -> C2 -> C4` (192 tok/lane, `joint_plain`) | `68.4 -> 90.0 -> 137.0 tok/s` (`2.23x`) | `67.5 -> 95.3 -> 149.5 tok/s` (`2.21x`) |
| Prefix cache hit (`8,263` tok, `cache_n = 8,192`) | `2,438 -> 139.5 ms` (`17.5x` TTFT) | `2,388 -> 103.8 ms` (`23.0x` TTFT) |
| Long-context needle retrieval (`22k`, `33k`, `45k`) | `3 / 3` exact | `3 / 3` exact |
| `/v1/audio/speech` WAV (`24 kHz` PCM16) | `0.24x` RTF (`1.13 s` for `4.68 s` audio) | `0.24x` RTF (`1.14 s` for `4.76 s` audio) |
| `/v1/audio/speech` `pcm_stream` TTFA | `249 ms` | `221 ms` |
| Closed-loop TTS -> Vocoder -> Whisper ASR | Exact verbatim transcript | Exact verbatim transcript |

Both packs passed an independent 9-category stress and edge-case certification covering irregular prompt boundaries (`1..33,024`), 3x bit-identical greedy determinism (text, vision, and Whisper ASR), cross-image and cross-audio prefix-cache isolation, abrupt mid-stream TCP RST abort recovery (SSE and `pcm_stream`), 11/11 malformed 4xx checks, 4-way concurrent mixed Omni waves, all 5 builtin voices plus custom voice cloning CRUD, `/v1/realtime` full-duplex torture testing (including post-video `duplex.reset` at `0.0 GB` delta and abrupt disconnect recovery), and 10-request mixed soak testing with zero errors and zero server tracebacks.

## Omni HTTP and WebSocket endpoints

- `POST /v1/chat/completions`: supports multimodal `image_url`, `input_audio` (base64 WAV or PCM16), native XML tool calling, and spoken replies via `modalities: ["text", "audio"]` + `audio: {"voice": "...", "format": "wav"|"pcm"}`.
- `POST /v1/audio/speech`: standalone text-to-speech returning `wav`, raw `pcm`, streaming `pcm_stream` (`24 kHz` mono PCM16), or JSON speech `codes`.
- `GET /v1/voices`, `POST /v1/voices`, `POST /v1/voices/preview`, `DELETE /v1/voices/{id}` (also aliased at `/v1/audio/voices*`): TVOC v1 voice preset registry with OpenAI voice aliases (`alloy`, `nova`, `echo`, `shimmer`) and persistent custom voice cloning.
- `GET /v1/realtime`: RFC 6455 WebSocket full-duplex audio/video conversation with binary `tag=17` media units, binary `tag=3` `24 kHz` PCM16 output, barge-in (`duplex.interrupt`), `duplex.text_inject`, `duplex.tool_result`, and `duplex.reset`.

## Running

Switch to `minicpm-o-5.5-exl3-3.60` (recommended) or `minicpm-o-5.5-exl3-2.65` with `ops/use-profile.sh <profile>`, or pick MiniCPM-o 5.5 in TandemApp's Setup Guide. Profiles set `--drafter mtp` (enabling `NoHead` + lookup `side_slot()` for `joint_plain` 4-lane batching), `MAX_LEN=65536`, `QSE_PARALLEL=4`, `QSE_KV_POOL=on`, `VISION=on`, `QSE_ENGINE_ALLOC_CONF=expandable_segments:True`, and all Omni towers enabled (`TANDEM_ENGINE_MINICPMO_{AUDIO,TTS,VOCODER,DUPLEX}=1`).

## License

The weights carry the Apache License 2.0 (`LICENSE` and `NOTICE` in the pack). TandemEngine itself is AGPL-3.0 or commercial.

## What is not measured

- Context lengths past `65,536` tokens. The checkpoint config lists `262,144`, while the default DGX Spark profiles serve `65,536` across 4 concurrent paged-KV lanes.
- Standard `tools/parallel_card.py` (`card-v1`) 3-run HTTP benchmark rows and full 69-scenario `tool-eval-bench` runs.
- `MINICPMO_KV_FP8=1` (E4M3 KV cache is wired and defaults to `0`, BF16 KV).
