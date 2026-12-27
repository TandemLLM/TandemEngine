# Qwen4-35B-A3B Kearuga FITQ 2.0 (5.70 bpw)

[0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)
is a clean-base `Qwen4-35B-A3B` quantized with FITQ 2.0 at 5.70 bpw: 20 shards, 63.8 GiB on disk,
24.82 GiB of text decoder weights (`gpu_vram_gib` 24.82) plus a 38.15 GiB exact-BF16 PLE n-gram
table that is host-mapped, not copied to the GPU.

This branch (`kearuga-fitq`) adds a native FITQ 1.0/2.0 loader to TandemEngine's `qwen4_moe` path.
The FITQ path is selected by the model directory contents alone — a folder with `fitq_manifest.json`
(and `model-*.safetensors`) or `model.fitq` dispatches to `engine/models/qwen4_moe/fitq_loader.py`
(`names.load`, `engine/models/qwen4_moe/names.py`).

## Fetch the pack

```bash
hf download 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --local-dir ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
```

The folder carries `fitq_manifest.json`, `model-00001..00020-of-00020.safetensors`,
`model.safetensors.index.json`, `config.json` and the tokenizer files
(`tokenization_qwen4.py`, `tiktoken.model`, `tokenizer_config.json`).

## Serve (direct process)

```bash
export TANDEM_ENGINE_QWEN4_PLE_MODE=warm      # PLE table mmap (auto is coerced to warm)
export TANDEM_ENGINE_QWEN4_EXPERTS_FMT=auto   # auto -> mxfp8 expert banks
export TANDEM_ENGINE_QWEN4_HC_INT8=0

python -u server/app.py \
  --model ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --drafter mtp \
  --vision off \
  --host 127.0.0.1 --port 8000 \
  --max-len 32768 --default-max-tokens 4096
```

Notes:

- **Experts.** The FITQ loader decodes the routed-expert matrices from FITQ codes and re-packs them
  on device into MXFP8 banks (`QWEN4_EXPERTS_FMT=auto` forces `mxfp8`). BF16 experts are ~64 GiB and
  do not fit the serving profile.
- **PLE table.** For `exact` records in a FITQ 2.0 pack the loader builds a
  `ShardedSafetensorsNGramTable` over the same shard files; `warm` mode mmaps them read-only, so the
  38.15 GiB table stays host-resident (page cache), not on the GPU. If a profile sets
  `QSE_PAGE_CACHE_DROP` for the weights dir, expect first-use page faults on the table.
- **MTP.** The loader decodes the pack's MTP layer-0 (`fitq_loader.py` → `load_fitq` MTP block). With
  `TANDEM_ENGINE_QWEN4_DFLASH2_CKPT` empty and `TANDEM_ENGINE_QWEN4_MTP_DEPTH=1`, `--drafter mtp`
  uses that MTP head; otherwise it degrades to the lookup drafter.
- **Vision.** Use `--vision off`. The FITQ loader skips `model.visual.*` records
  (`has_vision=False`), while `config.json` still carries a `vision_config`; enabling vision would
  scan the shards for a vision tower that is not served here.
- **No FITQ-specific env flags** are needed. Engine knobs use the `TANDEM_ENGINE_` prefix
  (`TANDEM_ENGINE_QWEN4_*`); `QWEN4_FITQ_TRACE=1` is the one raw-`os.environ` diagnostic.

### Serving through `ops/start.sh` (profile)

`ops/use-profile.sh`'s `weights_ok` checks `model.safetensors.index.json` / `model.safetensors`, so a
FITQ 2.0 folder needs the profile to list its files via `QSE_WEIGHTS_FILES`. A minimal profile
(`ops/profiles/qwen4-fitq2-5.7.env`):

```bash
QSE_WEIGHTS=qwen4-35b-a3b-fitq2-5.7bpw
QSE_WEIGHTS_HF=0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
QSE_WEIGHTS_DIR=/path/to/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
QSE_WEIGHTS_GB=24.82
QSE_WEIGHTS_FILES="fitq_manifest.json config.json tokenizer_config.json tiktoken.model"
QSE_MEM_NEED_GIB=<weights + PLE table + KV>
MEM_CEILING_GIB=<...>
MEM_PEAK_GIB=<...>
TANDEM_ENGINE_QWEN4_EXPERTS_FMT=auto
TANDEM_ENGINE_QWEN4_PLE_MODE=auto
TANDEM_ENGINE_QWEN4_HC_INT8=0
TANDEM_ENGINE_QWEN4_MTP_DEPTH=0
TANDEM_ENGINE_QWEN4_DFLASH2_CKPT=
. "${REPO}/ops/profiles/_qwen4.env"
QSE_ENGINE_FLAGS="--model ${QSE_WEIGHTS_DIR} --drafter mtp --vision off"
VISION=off
QSE_PACK_VISION=off
```

Then `QSE_PROFILE_OVERRIDE=qwen4-fitq2-5.7 bash ops/start.sh`. On a fresh FITQ start the load
(decode + MXFP8 repack) can exceed `start.sh`'s 600 s `/health` wait; the direct `server/app.py`
launch above has no such timeout.

## Tests

```bash
python -m pytest -q tests/test_qwen4_fitq_decode.py tests/test_qwen4_fitq2_decode.py
```

- `tests/test_qwen4_fitq_decode.py` — FITQ 1.0 golden vectors, FWHT/unrotate round-trip,
  `FitqInt8RowTable` decode.
- `tests/test_qwen4_fitq2_decode.py` — FITQ 2.0 conformance vectors (`tests/fixtures/fitq2_vectors/`),
  exact-bit checks for signs/exact/packed/plain8/int8row, sharded-vs-single equality, exact BF16 PLE
  → `ShardedSafetensorsNGramTable.fetch`, MTP key parsing.

## Status

- Branch adds `engine/models/qwen4_moe/fitq_loader.py` (FITQ 1.0 + 2.0 reader/decoder), the `names.py`
  dispatch, and golden-vector tests. `tests/test_qwen4_fitq_decode.py` and
  `tests/test_qwen4_fitq2_decode.py` pass (CPU).
- Full-model serving speed for this pack has not been measured yet; no throughput numbers are claimed.
- The upstream repository is `TandemLLM/TandemEngine`; the Kearuga fork is `0xWhiteMage/TandemLLM-kearuga`
  (this recipe was prepared on a private review copy).
