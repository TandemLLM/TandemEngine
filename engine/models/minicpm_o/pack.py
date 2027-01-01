"""EXL3 checkpoint index and inventory audit for MiniCPM-o 5.5 Full Omni packs.

Maps `llm.model.*` / `llm.lm_head.*` onto canonical trunk names (supporting both canonical
BF16 `llm.lm_head.weight` and quantized EXL3 `llm.lm_head.trellis`, plus any supported EXL3
bit rate such as `kb=35` (3.60 pack), `kb=25` (2.65 pack), and `kb=6` dense trunk), while
cataloging the lossless BF16 Omni towers (`vpm.*`, `resampler.*`, `apm.*`,
`audio_projection_layer.*`, `tts.*`) and sibling causal vocoder `.safetensors` assets.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

from engine.models.flashnext.pack import DSIZE, PackIndex, TensorInfo, kind_of
from engine.models.flashnext.ple import safetensors_index
from engine.models.minicpm_o.config import MiniCPMOConfig, config_from_dict

VISION_PREFIXES = ("vpm.", "resampler.")
AUDIO_PREFIXES = ("apm.", "audio_projection_layer.")
TTS_PREFIXES = ("tts.",)


def canonical_llm(raw_name: str) -> str | None:
    """Strip MiniCPM-o's `llm.model.` / `llm.` prefix; return None for side Omni towers."""
    if raw_name.startswith("llm.model."):
        return raw_name[len("llm.model."):]
    if raw_name.startswith("llm."):
        return raw_name[len("llm."):]
    if raw_name.startswith(("model.language_model.", "model.")):
        rest = raw_name[len("model.language_model."):] if raw_name.startswith("model.language_model.") else raw_name[len("model."):]
        if rest.startswith(("layers.", "embed_tokens.", "norm.", "lm_head.")):
            return rest
    if raw_name.startswith(("layers.", "embed_tokens.", "norm.", "lm_head.")):
        return raw_name
    return None


def expected_names(cfg: MiniCPMOConfig, has_exl3_head: bool) -> list[str]:
    out = [
        "embed_tokens.weight",
        "lm_head.trellis" if has_exl3_head else "lm_head.weight",
        "norm.weight",
    ]
    for li in range(cfg.num_hidden_layers):
        p = f"layers.{li}."
        out += [p + "input_layernorm.weight", p + "post_attention_layernorm.weight"]
        if cfg.is_linear(li):
            a = p + "linear_attn."
            out += [
                a + "A_log", a + "dt_bias", a + "conv1d.weight", a + "norm.weight",
                a + "in_proj_a.weight", a + "in_proj_b.weight",
                a + "in_proj_qkv.trellis", a + "in_proj_z.trellis", a + "out_proj.trellis",
            ]
        else:
            a = p + "self_attn."
            out += [a + "q_norm.weight", a + "k_norm.weight"] + [a + f"{x}_proj.trellis" for x in "qkvo"]
        m = p + "mlp."
        out += [m + "gate.weight", m + "shared_expert_gate.weight"]
        out += [m + f"shared_expert.{x}_proj.trellis" for x in ("gate", "up", "down")]
        out += [
            m + f"experts.{e}.{x}_proj.trellis"
            for e in range(cfg.num_experts)
            for x in ("gate", "up", "down")
        ]
    return out


class MiniCPMOPackIndex(PackIndex):

    def __init__(self, path, cfg, tensors, files, skipped, *,
                 vision: dict[str, TensorInfo], audio: dict[str, TensorInfo],
                 tts: dict[str, TensorInfo], vocoder_dir: str | None = None):
        super().__init__(path, cfg, tensors, files, None, None, skipped, vision=vision)
        self.audio = audio
        self.tts = tts
        self.vocoder_dir = vocoder_dir

    @classmethod
    def open(cls, path: str, table: bool = False) -> "MiniCPMOPackIndex":
        path = os.path.expanduser(path)
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            raw = json.load(f)
        gen = None
        gp = os.path.join(path, "generation_config.json")
        if os.path.isfile(gp):
            with open(gp, encoding="utf-8") as f:
                gen = json.load(f)
        pre = None
        pp = os.path.join(path, "preprocessor_config.json")
        if os.path.isfile(pp):
            with open(pp, encoding="utf-8") as f:
                pre = json.load(f)
        cfg = config_from_dict(raw, path, gen, pre)

        ip = os.path.join(path, "model.safetensors.index.json")
        if os.path.isfile(ip):
            with open(ip, encoding="utf-8") as f:
                wm = json.load(f)["weight_map"]
            by_file: dict[str, list[str]] = defaultdict(list)
            for k, fn in wm.items():
                by_file[fn].append(k)
        else:
            st_files = sorted(fn for fn in os.listdir(path) if fn.endswith(".safetensors"))
            if not st_files:
                raise FileNotFoundError(f"{path}: no safetensors index or weight files")
            by_file = {}
            for fn in st_files:
                _, hdr = safetensors_index(os.path.join(path, fn))
                by_file[fn] = list(hdr.keys())

        tensors: dict[str, TensorInfo] = {}
        files: dict[str, int] = {}
        skipped: list[str] = []
        vision: dict[str, TensorInfo] = {}
        audio: dict[str, TensorInfo] = {}
        tts: dict[str, TensorInfo] = {}

        for fn in sorted(by_file):
            fp = os.path.join(path, fn)
            if not os.path.isfile(fp):
                raise FileNotFoundError(f"{fp}: listed in index but missing on disk")
            start, hdr = safetensors_index(fp)
            files[fn] = os.path.getsize(fp)
            listed = set(by_file[fn])
            for k in listed:
                if k not in hdr:
                    raise ValueError(f"{fn}: index names {k} but file header does not have it")
            end = 0
            for k, t in hdr.items():
                b0, b1 = t["data_offsets"]
                end = max(end, b1)
                if k not in listed:
                    continue
                info = TensorInfo(k, k, fp, t["dtype"], tuple(t["shape"]), start + b0, b1 - b0)
                if info.nbytes != int(np.prod(info.shape)) * DSIZE[info.dtype]:
                    raise ValueError(f"{fn}: {k} has {info.nbytes} bytes for {info.shape} {info.dtype}")
                name = canonical_llm(k)
                if name is None:
                    skipped.append(k)
                    if k.startswith(VISION_PREFIXES):
                        vision[k] = info
                    elif k.startswith(AUDIO_PREFIXES):
                        audio[k] = info
                    elif k.startswith(TTS_PREFIXES):
                        tts[k] = info
                    continue
                if name in tensors:
                    raise ValueError(f"{name} appears in both {tensors[name].file} and {fn}")
                info.name = name
                info.kind = kind_of(name)
                tensors[name] = info
            if files[fn] != start + end:
                raise ValueError(f"{fp}: {files[fn]} bytes on disk vs {start + end} in header (truncated)")

        vdir = os.path.join(path, "assets", "token2wav_causal_vocoder")
        if not (os.path.isfile(os.path.join(vdir, "vocoder_flow.safetensors"))
                and os.path.isfile(os.path.join(vdir, "vocoder_hift.safetensors"))):
            vdir = None
        return cls(path, cfg, tensors, files, skipped, vision=vision, audio=audio, tts=tts, vocoder_dir=vdir)

    @property
    def has_exl3_head(self) -> bool:
        return "lm_head.trellis" in self.tensors

    def audit(self, mtp: bool = False) -> list[str]:
        c = self.cfg
        for name in expected_names(c, self.has_exl3_head):
            if name not in self.tensors:
                raise ValueError(f"{name} is missing from the pack")
            if name.endswith(".trellis"):
                base = name[:-len("trellis")]
                for sfx in ("suh", "svh"):
                    if base + sfx not in self.tensors:
                        raise ValueError(f"{base + sfx} is missing (trellis has no {sfx})")
                t = self.tensors[name].shape
                if (len(t) != 3 or t[2] % 8
                        or self.tensors[base + "suh"].shape != (t[0] * 16,)
                        or self.tensors[base + "svh"].shape != (t[1] * 16,)):
                    raise ValueError(f"{base}: trellis {t} does not match suh/svh")
        e0 = self.tensors.get("layers.0.mlp.experts.0.gate_proj.trellis")
        if e0 is not None and (e0.shape[0] * 16, e0.shape[1] * 16) != (c.hidden_size, c.moe_intermediate_size):
            raise ValueError(
                f"expert gate trellis {e0.shape} does not fit hidden {c.hidden_size}, moe {c.moe_intermediate_size}"
            )
        notes = [
            f"{sum(1 for n in self.tensors if n.endswith('.mul1'))} mul1 codebook tensors",
            f"head={'exl3' if self.has_exl3_head else 'bf16'}",
            f"omni tensors: vision={len(self.vision)} audio={len(self.audio)} tts={len(self.tts)} vocoder={bool(self.vocoder_dir)}",
        ]
        self.notes = notes
        return notes

    def decode_bytes(self, mixer_bytes: int = 1, context: int = 0) -> dict:
        return super().decode_bytes(mixer_bytes=2, context=context)
